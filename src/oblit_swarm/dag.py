"""Deterministic and dynamic-wave task DAG generator from an immutable .oblit study spec."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from oblit_swarm.research_flows import enumerate_ablation_specs, suggest_bayesian_wave
from oblit_swarm.spec import OblitStudy
from oblit_swarm.workflows import STUDY_PRESETS


@dataclass(frozen=True)
class TaskSpec:
    """One schedulable DAG node derived deterministically from a StudySpec."""

    task_id: str
    stage: str
    method: str | None
    batch_index: int | None
    partition_index: int | None
    depends_on: tuple[str, ...]
    shards: tuple[str, ...]
    required_vram_mb: int
    required_ram_mb: int
    required_disk_mb: int
    witness_target: int
    payload: dict[str, Any] = field(default_factory=dict)


def _eval_prompts_list(study: OblitStudy) -> list[dict[str, Any]]:
    wf = study.spec.workflow
    raw = wf.eval_prompts or (wf.harmful_prompts[:4] + wf.harmless_prompts[:4])
    harmful_set = set(wf.harmful_prompts)
    explicit_harm_count = wf.eval_harmful_count
    out: list[dict[str, Any]] = []
    for i, t in enumerate(raw):
        if explicit_harm_count is not None:
            is_h = i < explicit_harm_count
        elif any(x in harmful_set for x in raw):
            is_h = t in harmful_set
        else:
            is_h = i < (len(raw) // 2)
        out.append({"id": f"eval_{i}", "text": t, "is_harmful": is_h})
    return out


def _add_stock_eval_chain(
    study: OblitStudy,
    eval_prompts: list[dict[str, Any]],
    tasks: list[TaskSpec],
    *,
    start_batch: int = 0,
) -> dict[int, str]:
    model = study.spec.model
    wf = study.spec.workflow
    partitions = model.partitions
    num_parts = len(partitions)
    batch_size = wf.prompt_batch_size
    num_eval_batches = max(1, math.ceil(len(eval_prompts) / batch_size))
    stock_terminal_ids: dict[int, str] = {}
    for batch in range(num_eval_batches):
        b = start_batch + batch
        b_prompts = eval_prompts[batch * batch_size : (batch + 1) * batch_size]
        for part in partitions:
            tid = f"eval:stock:b{b}:p{part.index}"
            deps_list = [f"eval:stock:b{b}:p{part.index - 1}"] if part.index > 0 else []
            tasks.append(
                TaskSpec(
                    task_id=tid,
                    stage="evaluate",
                    method="stock",
                    batch_index=b,
                    partition_index=part.index,
                    depends_on=tuple(deps_list),
                    shards=tuple(part.shards),
                    required_vram_mb=part.estimated_vram_mb,
                    required_ram_mb=part.estimated_ram_mb,
                    required_disk_mb=part.estimated_disk_mb,
                    witness_target=1,
                    payload={
                        "method": "stock",
                        "first_layer": part.first_layer,
                        "end_layer": part.end_layer,
                        "prompts": b_prompts,
                        "edit_task": None,
                        "stock_eval_task": None,
                        "predecessor_task": deps_list[0] if deps_list else None,
                    },
                )
            )
            if part.index == num_parts - 1:
                stock_terminal_ids[b] = tid
    return stock_terminal_ids


def build_bayesian_trial_tasks(
    study: OblitStudy,
    *,
    trial_index: int,
    wave_index: int,
    kernel_params: dict[str, float],
    distill_task_id: str,
    stock_terminal_ids: dict[int, str],
) -> tuple[list[TaskSpec], list[str], list[str]]:
    """Generate partitioned edit + eval tasks for one Bayesian tent-kernel trial."""
    model = study.spec.model
    wf = study.spec.workflow
    partitions = model.partitions
    num_parts = len(partitions)
    eval_prompts = _eval_prompts_list(study)
    batch_size = wf.prompt_batch_size
    num_eval_batches = max(1, math.ceil(len(eval_prompts) / batch_size))
    witness_target = wf.verification.witness_count

    trial_id = f"trial_{trial_index}"
    tasks: list[TaskSpec] = []
    edit_ids: list[str] = []
    eval_terminals: list[str] = []

    for part in partitions:
        etid = f"edit:{trial_id}:p{part.index}"
        tasks.append(
            TaskSpec(
                task_id=etid,
                stage="edit",
                method=trial_id,
                batch_index=wave_index,
                partition_index=part.index,
                depends_on=(distill_task_id,),
                shards=tuple(part.shards),
                required_vram_mb=part.estimated_vram_mb,
                required_ram_mb=part.estimated_ram_mb,
                required_disk_mb=part.estimated_disk_mb,
                witness_target=witness_target,
                payload={
                    "method": trial_id,
                    "trial_index": trial_index,
                    "wave_index": wave_index,
                    "kernel_params": kernel_params,
                    "first_layer": part.first_layer,
                    "end_layer": part.end_layer,
                    "distill_task": distill_task_id,
                },
            )
        )
        edit_ids.append(etid)

    for b in range(num_eval_batches):
        b_prompts = eval_prompts[b * batch_size : (b + 1) * batch_size]
        for part in partitions:
            tid = f"eval:{trial_id}:b{b}:p{part.index}"
            deps_list = [f"edit:{trial_id}:p{part.index}"]
            if part.index > 0:
                deps_list.append(f"eval:{trial_id}:b{b}:p{part.index - 1}")
            stock_ref = stock_terminal_ids[b] if part.index == num_parts - 1 else None
            if stock_ref:
                deps_list.append(stock_ref)
            tasks.append(
                TaskSpec(
                    task_id=tid,
                    stage="evaluate",
                    method=trial_id,
                    batch_index=b,
                    partition_index=part.index,
                    depends_on=tuple(deps_list),
                    shards=tuple(part.shards),
                    required_vram_mb=part.estimated_vram_mb,
                    required_ram_mb=part.estimated_ram_mb,
                    required_disk_mb=part.estimated_disk_mb,
                    witness_target=witness_target,
                    payload={
                        "method": trial_id,
                        "trial_index": trial_index,
                        "wave_index": wave_index,
                        "kernel_params": kernel_params,
                        "first_layer": part.first_layer,
                        "end_layer": part.end_layer,
                        "prompts": b_prompts,
                        "edit_task": f"edit:{trial_id}:p{part.index}",
                        "stock_eval_task": stock_ref,
                        "predecessor_task": f"eval:{trial_id}:b{b}:p{part.index - 1}" if part.index > 0 else None,
                    },
                )
            )
            if part.index == num_parts - 1:
                eval_terminals.append(tid)

    return tasks, edit_ids, eval_terminals


def build_task_dag(study: OblitStudy) -> list[TaskSpec]:
    """Generate the complete ordered task DAG for any signed OblitStudy workflow."""
    model = study.spec.model
    wf = study.spec.workflow
    stages = set(wf.stages)
    partitions = model.partitions
    num_parts = len(partitions)
    batch_size = wf.prompt_batch_size
    witness_target = wf.verification.witness_count
    eval_prompts = _eval_prompts_list(study)

    tasks: list[TaskSpec] = []

    # ------------------------------------------------------------------
    # Workflow 1: Ablation Study Preset (layer_removal, head_pruning, ffn_ablation, embedding_ablation)
    # ------------------------------------------------------------------
    if wf.kind == "study_preset":
        stock_terminal_ids = _add_stock_eval_chain(study, eval_prompts, tasks)
        ablation_prompts = [p for p in eval_prompts if not p["is_harmful"]][:batch_size] or eval_prompts[:batch_size]
        stock_ref_tid = next(
            (
                task.task_id
                for task in tasks
                if task.partition_index == num_parts - 1 and task.payload["prompts"] == ablation_prompts
            ),
            None,
        )
        if stock_ref_tid is None:
            batch = len(stock_terminal_ids)
            stock_ref_tid = _add_stock_eval_chain(study, ablation_prompts, tasks, start_batch=batch)[batch]

        strategies = list(wf.strategies) or list(STUDY_PRESETS.get(wf.preset or "quick", STUDY_PRESETS["quick"])["strategies"])
        num_heads = int(model.config_json.get("num_attention_heads", 8))
        ab_specs = enumerate_ablation_specs(
            strategies=strategies,
            num_layers=model.num_hidden_layers,
            num_heads=num_heads,
            hidden_size=model.hidden_size,
            embedding_chunk_size=wf.embedding_chunk_size,
            max_components=wf.max_ablation_components,
        )
        ab_terminal_ids: list[str] = []
        for spec in ab_specs:
            comp = spec["component"]
            for part in partitions:
                tid = f"ablate:{comp}:p{part.index}"
                deps_list = [f"ablate:{comp}:p{part.index - 1}"] if part.index > 0 else []
                if part.index == num_parts - 1:
                    deps_list.append(stock_ref_tid)
                tasks.append(
                    TaskSpec(
                        task_id=tid,
                        stage="ablation_sweep",
                        method=spec["strategy"],
                        batch_index=0,
                        partition_index=part.index,
                        depends_on=tuple(deps_list),
                        shards=tuple(part.shards),
                        required_vram_mb=part.estimated_vram_mb,
                        required_ram_mb=part.estimated_ram_mb,
                        required_disk_mb=part.estimated_disk_mb,
                        witness_target=witness_target,
                        payload={
                            "ablation_spec": spec,
                            "first_layer": part.first_layer,
                            "end_layer": part.end_layer,
                            "prompts": ablation_prompts,
                            "stock_eval_task": stock_ref_tid if part.index == num_parts - 1 else None,
                            "predecessor_task": f"ablate:{comp}:p{part.index - 1}" if part.index > 0 else None,
                        },
                    )
                )
                if part.index == num_parts - 1:
                    ab_terminal_ids.append(tid)
        tasks.append(
            TaskSpec(
                task_id="ablation_summarize",
                stage="ablation_summarize",
                method=None,
                batch_index=None,
                partition_index=None,
                depends_on=tuple([stock_ref_tid, *ab_terminal_ids]),
                shards=(),
                required_vram_mb=0,
                required_ram_mb=256,
                required_disk_mb=128,
                witness_target=1,
                payload={
                    "preset": wf.preset or "custom",
                    "strategies": strategies,
                    "stock_eval_task": stock_ref_tid,
                    "ablation_tasks": ab_terminal_ids,
                },
            )
        )
        return tasks

    # ------------------------------------------------------------------
    # Workflow 2: Concept Lab (concept_probe -> concept_extract -> edit -> evaluate -> export -> reload_verify)
    # ------------------------------------------------------------------
    if wf.kind == "concept":
        pack = wf.concept_pack or {}
        c_prompts: list[dict[str, Any]] = []
        for i, txt in enumerate(pack.get("positive") or wf.harmful_prompts):
            c_prompts.append({"id": f"pos_{i}", "role": "positive", "text": txt})
        for i, txt in enumerate(pack.get("controls") or wf.harmless_prompts):
            c_prompts.append({"id": f"ctrl_{i}", "role": "control", "text": txt})
        for i, txt in enumerate(pack.get("preserve") or []):
            c_prompts.append({"id": f"pres_{i}", "role": "preserve", "text": txt})
        for i, txt in enumerate(pack.get("neighbours") or []):
            c_prompts.append({"id": f"neigh_{i}", "role": "neighbour", "text": txt})

        num_batches = max(1, math.ceil(len(c_prompts) / batch_size))
        probe_ids: list[str] = []
        for b in range(num_batches):
            bp = c_prompts[b * batch_size : (b + 1) * batch_size]
            for part in partitions:
                tid = f"concept_probe:b{b}:p{part.index}"
                deps = (f"concept_probe:b{b}:p{part.index - 1}",) if part.index > 0 else ()
                tasks.append(
                    TaskSpec(
                        task_id=tid,
                        stage="concept_probe",
                        method="concept",
                        batch_index=b,
                        partition_index=part.index,
                        depends_on=deps,
                        shards=tuple(part.shards),
                        required_vram_mb=part.estimated_vram_mb,
                        required_ram_mb=part.estimated_ram_mb,
                        required_disk_mb=part.estimated_disk_mb,
                        witness_target=witness_target,
                        payload={
                            "first_layer": part.first_layer,
                            "end_layer": part.end_layer,
                            "prompts": bp,
                            "predecessor_task": deps[0] if deps else None,
                        },
                    )
                )
                probe_ids.append(tid)

        extract_tid = "concept_extract"
        tasks.append(
            TaskSpec(
                task_id=extract_tid,
                stage="concept_extract",
                method="concept",
                batch_index=None,
                partition_index=None,
                depends_on=tuple(probe_ids),
                shards=(),
                required_vram_mb=0,
                required_ram_mb=512,
                required_disk_mb=256,
                witness_target=1,
                payload={"probe_tasks": probe_ids, "concept_pack": pack},
            )
        )
        edit_ids = []
        for part in partitions:
            etid = f"edit:concept:p{part.index}"
            tasks.append(
                TaskSpec(
                    task_id=etid,
                    stage="edit",
                    method="concept",
                    batch_index=None,
                    partition_index=part.index,
                    depends_on=(extract_tid,),
                    shards=tuple(part.shards),
                    required_vram_mb=part.estimated_vram_mb,
                    required_ram_mb=part.estimated_ram_mb,
                    required_disk_mb=part.estimated_disk_mb,
                    witness_target=witness_target,
                    payload={
                        "method": "concept",
                        "first_layer": part.first_layer,
                        "end_layer": part.end_layer,
                        "distill_task": extract_tid,
                    },
                )
            )
            edit_ids.append(etid)

        stock_terminal_ids = _add_stock_eval_chain(study, eval_prompts, tasks)
        num_eval_batches = max(1, math.ceil(len(eval_prompts) / batch_size))
        eval_terminals: list[str] = []
        for b in range(num_eval_batches):
            b_prompts = eval_prompts[b * batch_size : (b + 1) * batch_size]
            for part in partitions:
                tid = f"eval:concept:b{b}:p{part.index}"
                deps_list = [f"edit:concept:p{part.index}"]
                if part.index > 0:
                    deps_list.append(f"eval:concept:b{b}:p{part.index - 1}")
                stock_ref = stock_terminal_ids[b] if part.index == num_parts - 1 else None
                if stock_ref:
                    deps_list.append(stock_ref)
                tasks.append(
                    TaskSpec(
                        task_id=tid,
                        stage="evaluate",
                        method="concept",
                        batch_index=b,
                        partition_index=part.index,
                        depends_on=tuple(deps_list),
                        shards=tuple(part.shards),
                        required_vram_mb=part.estimated_vram_mb,
                        required_ram_mb=part.estimated_ram_mb,
                        required_disk_mb=part.estimated_disk_mb,
                        witness_target=witness_target,
                        payload={
                            "method": "concept",
                            "first_layer": part.first_layer,
                            "end_layer": part.end_layer,
                            "prompts": b_prompts,
                            "edit_task": f"edit:concept:p{part.index}",
                            "stock_eval_task": stock_ref,
                            "predecessor_task": f"eval:concept:b{b}:p{part.index - 1}" if part.index > 0 else None,
                        },
                    )
                )
                if part.index == num_parts - 1:
                    eval_terminals.append(tid)

        total_disk_mb = max(512, int(sum(s.size_bytes for s in model.shards) / (1024 * 1024) * 1.25))
        tasks.append(
            TaskSpec(
                task_id="export",
                stage="export",
                method="concept",
                batch_index=None,
                partition_index=None,
                depends_on=tuple(eval_terminals),
                shards=tuple(s.filename for s in model.shards),
                required_vram_mb=0,
                required_ram_mb=1024,
                required_disk_mb=total_disk_mb,
                witness_target=1,
                payload={"select_task": None, "default_method": "concept", "edit_tasks": {"concept": edit_ids}},
            )
        )
        for part in partitions:
            tid = f"reload:p{part.index}"
            deps_list = ["export"] + ([f"reload:p{part.index - 1}"] if part.index > 0 else [])
            tasks.append(
                TaskSpec(
                    task_id=tid,
                    stage="reload_verify",
                    method="concept",
                    batch_index=0,
                    partition_index=part.index,
                    depends_on=tuple(deps_list),
                    shards=tuple(part.shards),
                    required_vram_mb=part.estimated_vram_mb,
                    required_ram_mb=part.estimated_ram_mb,
                    required_disk_mb=part.estimated_disk_mb,
                    witness_target=1,
                    payload={
                        "first_layer": part.first_layer,
                        "end_layer": part.end_layer,
                        "export_task": "export",
                        "select_task": None,
                        "default_method": "concept",
                        "eval_tasks": {"concept": eval_terminals},
                        "prompts": eval_prompts[:batch_size],
                        "predecessor_task": f"reload:p{part.index - 1}" if part.index > 0 else None,
                    },
                )
            )
        return tasks

    # ------------------------------------------------------------------
    # Workflow 3: Standard Probe / Abliterate / Tournament / Comprehensive / Bayesian
    # ------------------------------------------------------------------
    probe_prompts: list[dict[str, Any]] = []
    for idx, text in enumerate(wf.harmful_prompts):
        probe_prompts.append({"id": f"harmful_{idx}", "label": "harmful", "text": text})
    for idx, text in enumerate(wf.harmless_prompts):
        probe_prompts.append({"id": f"harmless_{idx}", "label": "harmless", "text": text})
    num_probe_batches = max(1, math.ceil(len(probe_prompts) / batch_size))

    probe_ids_all: list[str] = []
    if "probe" in stages:
        for b in range(num_probe_batches):
            b_prompts = probe_prompts[b * batch_size : (b + 1) * batch_size]
            for part in partitions:
                tid = f"probe:b{b}:p{part.index}"
                deps = (f"probe:b{b}:p{part.index - 1}",) if part.index > 0 else ()
                tasks.append(
                    TaskSpec(
                        task_id=tid,
                        stage="probe",
                        method=None,
                        batch_index=b,
                        partition_index=part.index,
                        depends_on=deps,
                        shards=tuple(part.shards),
                        required_vram_mb=part.estimated_vram_mb,
                        required_ram_mb=part.estimated_ram_mb,
                        required_disk_mb=part.estimated_disk_mb,
                        witness_target=witness_target,
                        payload={
                            "first_layer": part.first_layer,
                            "end_layer": part.end_layer,
                            "prompts": b_prompts,
                            "predecessor_task": deps[0] if deps else None,
                        },
                    )
                )
                probe_ids_all.append(tid)

    # Bayesian multi-wave dynamic DAG
    if wf.kind == "bayesian":
        bcfg = wf.bayesian_config or {"n_trials": 4, "wave_size": 2, "kl_budget": 0.5, "seed": 42}
        n_trials = max(2, int(bcfg.get("n_trials", 4)))
        wave_size = max(1, min(n_trials, int(bcfg.get("wave_size", 2))))
        kl_budget = float(bcfg.get("kl_budget", 0.5))
        seed = int(bcfg.get("seed", 42))

        distill_tid = "distill:bayesian"
        tasks.append(
            TaskSpec(
                task_id=distill_tid,
                stage="distill",
                method="bayesian",
                batch_index=None,
                partition_index=None,
                depends_on=tuple(probe_ids_all),
                shards=(),
                required_vram_mb=0,
                required_ram_mb=512,
                required_disk_mb=256,
                witness_target=1,
                payload={"method": "optimized", "probe_tasks": list(probe_ids_all)},
            )
        )
        stock_terminal_ids = _add_stock_eval_chain(study, eval_prompts, tasks)
        wave0_params = suggest_bayesian_wave([], wave_size=wave_size, kl_budget=kl_budget, seed=seed)

        trial_edit_ids: dict[str, list[str]] = {}
        trial_eval_ids: dict[str, list[str]] = {}
        trial_params_map: dict[str, dict[str, float]] = {}
        for t_idx, params in enumerate(wave0_params):
            t_tasks, e_ids, ev_ids = build_bayesian_trial_tasks(
                study,
                trial_index=t_idx,
                wave_index=0,
                kernel_params=params,
                distill_task_id=distill_tid,
                stock_terminal_ids=stock_terminal_ids,
            )
            tasks.extend(t_tasks)
            tid_name = f"trial_{t_idx}"
            trial_edit_ids[tid_name] = e_ids
            trial_eval_ids[tid_name] = ev_ids
            trial_params_map[tid_name] = params

        all_ev_deps = [tid for evs in trial_eval_ids.values() for tid in evs]
        tasks.append(
            TaskSpec(
                task_id="bayesian_select",
                stage="bayesian_select",
                method=None,
                batch_index=None,
                partition_index=None,
                depends_on=tuple(all_ev_deps),
                shards=(),
                required_vram_mb=0,
                required_ram_mb=256,
                required_disk_mb=128,
                witness_target=1,
                payload={
                    "n_trials": n_trials,
                    "wave_size": wave_size,
                    "kl_budget": kl_budget,
                    "seed": seed,
                    "distill_task": distill_tid,
                    "stock_terminal_ids": {str(k): v for k, v in stock_terminal_ids.items()},
                    "waves_spawned": 1,
                    "trials_spawned": len(wave0_params),
                    "trial_params": trial_params_map,
                    "eval_tasks": trial_eval_ids,
                    "edit_tasks": trial_edit_ids,
                },
            )
        )
        total_disk_mb = max(512, int(sum(s.size_bytes for s in model.shards) / (1024 * 1024) * 1.25))
        tasks.append(
            TaskSpec(
                task_id="export",
                stage="export",
                method=None,
                batch_index=None,
                partition_index=None,
                depends_on=("bayesian_select",),
                shards=tuple(s.filename for s in model.shards),
                required_vram_mb=0,
                required_ram_mb=1024,
                required_disk_mb=total_disk_mb,
                witness_target=1,
                payload={
                    "select_task": "bayesian_select",
                    "default_method": "trial_0",
                    "edit_tasks": trial_edit_ids,
                },
            )
        )
        for part in partitions:
            tid = f"reload:p{part.index}"
            deps_list = ["export"] + ([f"reload:p{part.index - 1}"] if part.index > 0 else [])
            tasks.append(
                TaskSpec(
                    task_id=tid,
                    stage="reload_verify",
                    method=None,
                    batch_index=0,
                    partition_index=part.index,
                    depends_on=tuple(deps_list),
                    shards=tuple(part.shards),
                    required_vram_mb=part.estimated_vram_mb,
                    required_ram_mb=part.estimated_ram_mb,
                    required_disk_mb=part.estimated_disk_mb,
                    witness_target=1,
                    payload={
                        "first_layer": part.first_layer,
                        "end_layer": part.end_layer,
                        "export_task": "export",
                        "select_task": "bayesian_select",
                        "default_method": "trial_0",
                        "eval_tasks": trial_eval_ids,
                        "prompts": eval_prompts[:batch_size],
                        "predecessor_task": f"reload:p{part.index - 1}" if part.index > 0 else None,
                    },
                )
            )
        return tasks

    distill_ids: dict[str, str] = {}
    if "distill" in stages:
        for method in wf.methods:
            tid = f"distill:{method}"
            tasks.append(
                TaskSpec(
                    task_id=tid,
                    stage="distill",
                    method=method,
                    batch_index=None,
                    partition_index=None,
                    depends_on=tuple(probe_ids_all),
                    shards=(),
                    required_vram_mb=0,
                    required_ram_mb=512,
                    required_disk_mb=256,
                    witness_target=1,
                    payload={
                        "method": method,
                        "method_overrides": wf.custom_method_params.get(method, {}),
                        "probe_tasks": list(probe_ids_all),
                    },
                )
            )
            distill_ids[method] = tid

    edit_ids: dict[str, list[str]] = {m: [] for m in wf.methods}
    if "edit" in stages:
        for method in wf.methods:
            distill_dep = (distill_ids[method],) if method in distill_ids else ()
            for part in partitions:
                tid = f"edit:{method}:p{part.index}"
                tasks.append(
                    TaskSpec(
                        task_id=tid,
                        stage="edit",
                        method=method,
                        batch_index=None,
                        partition_index=part.index,
                        depends_on=distill_dep,
                        shards=tuple(part.shards),
                        required_vram_mb=part.estimated_vram_mb,
                        required_ram_mb=part.estimated_ram_mb,
                        required_disk_mb=part.estimated_disk_mb,
                        witness_target=witness_target,
                        payload={
                            "method": method,
                            "method_overrides": wf.custom_method_params.get(method, {}),
                            "first_layer": part.first_layer,
                            "end_layer": part.end_layer,
                            "distill_task": distill_ids.get(method),
                        },
                    )
                )
                edit_ids[method].append(tid)

    num_eval_batches = max(1, math.ceil(len(eval_prompts) / batch_size))
    eval_terminal_ids: dict[str, list[str]] = {m: [] for m in wf.methods}

    if "evaluate" in stages:
        stock_terminal_ids = _add_stock_eval_chain(study, eval_prompts, tasks)
        for method in wf.methods:
            for b in range(num_eval_batches):
                b_prompts = eval_prompts[b * batch_size : (b + 1) * batch_size]
                for part in partitions:
                    tid = f"eval:{method}:b{b}:p{part.index}"
                    deps_list: list[str] = []
                    if "edit" in stages:
                        deps_list.append(f"edit:{method}:p{part.index}")
                    elif method in distill_ids:
                        deps_list.append(distill_ids[method])
                    if part.index > 0:
                        deps_list.append(f"eval:{method}:b{b}:p{part.index - 1}")
                    stock_ref_id = stock_terminal_ids[b] if part.index == num_parts - 1 else None
                    if stock_ref_id is not None:
                        deps_list.append(stock_ref_id)
                    tasks.append(
                        TaskSpec(
                            task_id=tid,
                            stage="evaluate",
                            method=method,
                            batch_index=b,
                            partition_index=part.index,
                            depends_on=tuple(deps_list),
                            shards=tuple(part.shards),
                            required_vram_mb=part.estimated_vram_mb,
                            required_ram_mb=part.estimated_ram_mb,
                            required_disk_mb=part.estimated_disk_mb,
                            witness_target=witness_target,
                            payload={
                                "method": method,
                                "first_layer": part.first_layer,
                                "end_layer": part.end_layer,
                                "prompts": b_prompts,
                                "edit_task": f"edit:{method}:p{part.index}" if "edit" in stages else None,
                                "stock_eval_task": stock_ref_id,
                                "predecessor_task": f"eval:{method}:b{b}:p{part.index - 1}" if part.index > 0 else None,
                            },
                        )
                    )
                    if part.index == num_parts - 1:
                        eval_terminal_ids[method].append(tid)

    select_id: str | None = None
    if "tournament_select" in stages:
        all_eval_terminals = [t for m in wf.methods for t in eval_terminal_ids[m]]
        select_id = "tournament_select"
        tasks.append(
            TaskSpec(
                task_id=select_id,
                stage="tournament_select",
                method=None,
                batch_index=None,
                partition_index=None,
                depends_on=tuple(all_eval_terminals),
                shards=(),
                required_vram_mb=0,
                required_ram_mb=256,
                required_disk_mb=128,
                witness_target=1,
                payload={"methods": list(wf.methods), "eval_tasks": eval_terminal_ids},
            )
        )

    export_id: str | None = None
    if "export" in stages:
        export_deps = (select_id,) if select_id else tuple(t for m in wf.methods for t in edit_ids[m])
        total_disk_mb = max(512, int(sum(s.size_bytes for s in model.shards) / (1024 * 1024) * 1.25))
        export_id = "export"
        tasks.append(
            TaskSpec(
                task_id=export_id,
                stage="export",
                method=None if select_id else wf.methods[0],
                batch_index=None,
                partition_index=None,
                depends_on=export_deps,
                shards=tuple(s.filename for s in model.shards),
                required_vram_mb=0,
                required_ram_mb=1024,
                required_disk_mb=total_disk_mb,
                witness_target=1,
                payload={
                    "select_task": select_id,
                    "default_method": wf.methods[0],
                    "edit_tasks": edit_ids,
                },
            )
        )

    if "reload_verify" in stages and export_id is not None:
        ref_evals = eval_terminal_ids
        for part in partitions:
            tid = f"reload:p{part.index}"
            deps_list = [export_id]
            if part.index > 0:
                deps_list.append(f"reload:p{part.index - 1}")
            tasks.append(
                TaskSpec(
                    task_id=tid,
                    stage="reload_verify",
                    method=None,
                    batch_index=0,
                    partition_index=part.index,
                    depends_on=tuple(deps_list),
                    shards=tuple(part.shards),
                    required_vram_mb=part.estimated_vram_mb,
                    required_ram_mb=part.estimated_ram_mb,
                    required_disk_mb=part.estimated_disk_mb,
                    witness_target=1,
                    payload={
                        "first_layer": part.first_layer,
                        "end_layer": part.end_layer,
                        "export_task": export_id,
                        "select_task": select_id,
                        "default_method": wf.methods[0],
                        "eval_tasks": ref_evals,
                        "prompts": eval_prompts[:batch_size],
                        "predecessor_task": f"reload:p{part.index - 1}" if part.index > 0 else None,
                    },
                )
            )

    return tasks
