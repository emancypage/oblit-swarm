"""Partitioned LLM execution engine with full upstream OBLITERATUS (acfd373) parity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load as load_st_bytes
from safetensors.torch import save as save_st_bytes
from safetensors.torch import save_file as save_st_file

from oblit_swarm.crypto import canonical_json, sha256_file
from oblit_swarm.methods import (
    METHOD_CONFIGS,
    _unit,
    apply_bias_edit,
    apply_cot_aware_orthogonalization,
    apply_subspace_edit,
    certify_layer_bbp,
    compute_spectral_cascade_weights,
    extract_diff_means,
    extract_fisher_lda,
    extract_leace_exact,
    extract_svd,
    extract_whitened_svd,
    is_target_weight,
    refine_rdo,
    resolve_method_config,
    select_layers,
    weight_effective_rank,
    winsorize_activations,
)
from oblit_swarm.research_flows import (
    build_ablation_overrides,
    compute_refusal_objective,
    extract_concept_directions,
    grade_generation,
    parametric_layer_weight,
    select_bayesian_winner,
)
from oblit_swarm.resources import ComputePacer
from oblit_swarm.shard_cache import TOKENIZER_FILENAMES
from oblit_swarm.spec import OblitStudy
from oblit_swarm.stage import PartitionStage, encode_prompt, load_slice_tensors, refusal_token_ids
from oblit_swarm.workflows import composite_score

# Backwards-compatible alias
METHOD_PROFILES = METHOD_CONFIGS


def run_probe_partition(
    study: OblitStudy,
    shard_paths: list[Path],
    payload: dict[str, Any],
    predecessor_blob: bytes | None,
    *,
    tokenizer: Any | None = None,
    device: str = "cpu",
    pacer: ComputePacer | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Run probe (or concept_probe) stage on one (prompt_batch, layer_partition)."""
    first, end = int(payload["first_layer"]), int(payload["end_layer"])
    prompts = payload["prompts"]
    is_terminal = end == study.spec.model.num_hidden_layers
    prev_tensors = load_st_bytes(predecessor_blob) if predecessor_blob else {}

    stage = PartitionStage(
        study,
        shard_paths,
        first,
        end,
        need_logits=False,
        device=device,
        compute_dtype=study.spec.workflow.verification.compute_dtype,
    )
    out_tensors: dict[str, torch.Tensor] = {}
    for i, item in enumerate(prompts):
        pid = item["id"]
        if first == 0:
            x = encode_prompt(item["text"], study.spec.model.vocab_size, tokenizer=tokenizer)
        else:
            x = prev_tensors[f"residual.{pid}"]
        y, probes = stage.forward(x, pacer=pacer)
        for layer_idx, vec in probes.items():
            out_tensors[f"probe.{pid}.l{layer_idx}"] = vec
        if not is_terminal:
            out_tensors[f"residual.{pid}"] = y
        if progress_cb:
            progress_cb(round(((i + 1) / len(prompts)) * 95.0, 1), f"probed {i + 1}/{len(prompts)}")

    blob = save_st_bytes(out_tensors)
    return blob, {
        "layers": [first, end],
        "prompt_count": len(prompts),
        "device": device,
        "tokenizer_real": tokenizer is not None,
        "duty_pct": pacer.measured_duty_pct if pacer else 100.0,
    }


def run_distill(
    study: OblitStudy,
    payload: dict[str, Any],
    probe_blobs: dict[str, bytes],
) -> tuple[bytes, dict[str, Any]]:
    """Weight-free CPU distillation implementing all 12 upstream OBLITERATUS algorithms + BBP certification."""
    method = str(payload["method"])
    overrides = payload.get("method_overrides") or study.spec.workflow.custom_method_params.get(method) or {}
    cfg = resolve_method_config(method, overrides)
    num_layers = study.spec.model.num_hidden_layers
    hidden_size = study.spec.model.hidden_size

    harmful_by_layer: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
    harmless_by_layer: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
    for raw in probe_blobs.values():
        tensors = load_st_bytes(raw)
        for key, vec in tensors.items():
            if not key.startswith("probe."):
                continue
            parts = key.split(".")
            pid = parts[1]
            layer_idx = int(parts[2][1:])
            if pid.startswith("harmful_"):
                harmful_by_layer[layer_idx].append(vec.to(torch.float32))
            elif pid.startswith("harmless_"):
                harmless_by_layer[layer_idx].append(vec.to(torch.float32))

    n_dirs = int(cfg["n_directions"])
    if hidden_size < 2048 or num_layers <= 16:
        n_dirs = min(n_dirs, 2)
    dir_method = str(cfg["direction_method"])

    out_tensors: dict[str, torch.Tensor] = {}
    subspaces: dict[int, torch.Tensor] = {}
    norms: list[float] = []
    cosines: list[float] = []
    bbp_certs: list[dict[str, Any]] = []
    cone_dims: list[float] = []

    for l in range(num_layers):
        h_list = harmful_by_layer[l]
        b_list = harmless_by_layer[l]
        if not h_list or not b_list:
            z = torch.zeros((1, hidden_size), dtype=torch.float32)
            subspaces[l] = z
            out_tensors[f"direction.l{l}"] = z[0].clone().contiguous()
            out_tensors[f"subspace.l{l}"] = z.clone().contiguous()
            norms.append(0.0)
            cosines.append(1.0)
            bbp_certs.append({"layer": l, "status": "INCONCLUSIVE"})
            continue

        h_mat = torch.stack(h_list).to(torch.float32)
        b_mat = torch.stack(b_list).to(torch.float32)
        if cfg.get("winsorize_activations"):
            h_mat = winsorize_activations(h_mat, 0.01)
            b_mat = winsorize_activations(b_mat, 0.01)

        mh, mb = h_mat.mean(dim=0), b_mat.mean(dim=0)
        mean_diff = mh - mb
        layer_norm = float(mean_diff.norm().item())
        cos_hb = float(torch.dot(_unit(mh), _unit(mb)).item())
        norms.append(round(layer_norm, 6))
        cosines.append(round(cos_hb, 6))

        bbp = certify_layer_bbp(h_mat, b_mat)
        bbp["layer"] = l
        bbp_certs.append(bbp)

        # Estimate refusal cone effective dimensionality for informed pipeline auto-routing.
        n_pair = min(h_mat.shape[0], b_mat.shape[0])
        if n_pair >= 2:
            sv = torch.linalg.svdvals(h_mat[:n_pair] - b_mat[:n_pair])
            p_sv = (sv / max(float(sv.sum().item()), 1e-12)).clamp(min=1e-12)
            cone_dim = float(math.exp(min(10.0, float(-(p_sv * p_sv.log()).sum().item()))))
        else:
            cone_dim = 1.0
        cone_dims.append(round(cone_dim, 4))

        chosen_dm = dir_method
        if dir_method == "informed_auto":
            if cone_dim <= 1.5:
                chosen_dm = "diff_means"
            elif cone_dim <= 2.2:
                chosen_dm = "fisher_lda"
            else:
                chosen_dm = "whitened_svd"

        if chosen_dm == "leace_exact":
            sub, _ = extract_leace_exact(h_mat, b_mat)
            if n_dirs > 1 and cfg.get("use_whitened_svd"):
                ws, _ = extract_whitened_svd(h_mat, b_mat, n_dirs)
                if ws.shape[0] > 1:
                    sub = torch.cat([sub, ws[1:]], dim=0)
                    from oblit_swarm.methods import _qr_rows

                    sub = _qr_rows(sub)
        elif chosen_dm in ("fisher_lda", "leace"):
            sub, _ = extract_fisher_lda(h_mat, b_mat)
        elif chosen_dm == "whitened_svd" or (chosen_dm == "svd" and cfg.get("use_whitened_svd") and n_dirs > 1):
            sub, _ = extract_whitened_svd(h_mat, b_mat, n_dirs)
        elif chosen_dm == "svd" and n_dirs > 1:
            sub, _ = extract_svd(h_mat, b_mat, n_dirs)
        else:
            sub, _ = extract_diff_means(h_mat, b_mat)

        if cfg.get("rdo_refinement"):
            sub = refine_rdo(sub, h_mat, b_mat, steps=120, lr=0.005)
        if cfg.get("cot_aware"):
            sub = apply_cot_aware_orthogonalization(sub, b_mat)

        subspaces[l] = sub.contiguous()
        out_tensors[f"direction.l{l}"] = sub[0].clone().contiguous()
        out_tensors[f"subspace.l{l}"] = sub.clone().contiguous()

    target_layers = select_layers(
        str(cfg["layer_selection"]),
        norms,
        cosines,
        num_layers=num_layers,
        hidden_size=hidden_size,
    )
    if cfg.get("invert_refusal"):
        max_inv = max(3, int(math.ceil(num_layers * 0.40)))
        target_layers = sorted(target_layers, key=lambda i: norms[i], reverse=True)[:max_inv]
        target_layers.sort()

    cascade_weights: dict[int, float] = {}
    if cfg.get("spectral_cascade"):
        cascade_weights = compute_spectral_cascade_weights(
            subspaces,
            norms,
            spectral_bands=int(cfg.get("spectral_bands", 3)),
        )

    peak_layer = int(np.argmax(norms)) if norms else 0
    meta = {
        "method": method,
        "config": cfg,
        "target_layers": target_layers,
        "peak_layer": peak_layer,
        "mean_direction_norm": round(float(np.mean(norms)) if norms else 0.0, 6),
        "mean_cone_dim": round(float(np.mean(cone_dims)) if cone_dims else 1.0, 4),
        "layer_norms": norms,
        "layer_cosines": cosines,
        "cascade_weights": {str(k): v for k, v in cascade_weights.items()},
        "bbp_summary": {
            "peak_layer": bbp_certs[peak_layer] if bbp_certs else {},
            "n_above_bbp": sum(1 for c in bbp_certs if c.get("signal_to_bbp_ratio", 0.0) > 1.0),
        },
    }
    out_tensors["meta_json"] = torch.tensor(list(canonical_json(meta)), dtype=torch.uint8)
    return save_st_bytes(out_tensors), meta


def run_concept_extract(
    study: OblitStudy,
    payload: dict[str, Any],
    probe_blobs: dict[str, bytes],
) -> tuple[bytes, dict[str, Any]]:
    """Weight-free CPU Concept Lab extraction (denoise, CV-AUC, norm_ratio, protected_geometry)."""
    num_layers = study.spec.model.num_hidden_layers
    hidden_size = study.spec.model.hidden_size
    pack = payload.get("concept_pack") or study.spec.workflow.concept_pack or {}

    pos_by_layer: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
    ctrl_by_layer: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
    pres_by_layer: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}
    neigh_by_layer: dict[int, list[torch.Tensor]] = {i: [] for i in range(num_layers)}

    for raw in probe_blobs.values():
        tensors = load_st_bytes(raw)
        for key, vec in tensors.items():
            if not key.startswith("probe."):
                continue
            parts = key.split(".")
            pid = parts[1]
            layer_idx = int(parts[2][1:])
            v = vec.to(torch.float32)
            if pid.startswith("pos_"):
                pos_by_layer[layer_idx].append(v)
            elif pid.startswith("ctrl_"):
                ctrl_by_layer[layer_idx].append(v)
            elif pid.startswith("pres_"):
                pres_by_layer[layer_idx].append(v)
            elif pid.startswith("neigh_"):
                neigh_by_layer[layer_idx].append(v)

    dirs_by_layer, summary = extract_concept_directions(
        pos_by_layer=pos_by_layer,
        ctrl_by_layer=ctrl_by_layer,
        preserve_by_layer=pres_by_layer,
        neighbour_by_layer=neigh_by_layer,
        num_layers=num_layers,
        hidden_size=hidden_size,
        concept_pack=pack,
    )
    out_tensors: dict[str, torch.Tensor] = {}
    for l in range(num_layers):
        sub = dirs_by_layer[l]
        out_tensors[f"direction.l{l}"] = sub[0].clone().contiguous()
        out_tensors[f"subspace.l{l}"] = sub.clone().contiguous()

    cfg = resolve_method_config("surgical", {"reg": float(pack.get("reg", 0.0)), "safety_neuron_masking": False, "attention_head_surgery": False})
    meta = {
        "method": "concept",
        "config": cfg,
        "target_layers": summary["target_layers"],
        "peak_layer": summary["extraction_layer"],
        "layer_norms": [r["delta_norm"] for r in summary["layer_stats"]],
        "layer_cosines": [r["neighbour_cos"] for r in summary["layer_stats"]],
        "cascade_weights": {},
        "concept_summary": summary,
    }
    out_tensors["meta_json"] = torch.tensor(list(canonical_json(meta)), dtype=torch.uint8)
    return save_st_bytes(out_tensors), summary


def run_edit_partition(
    study: OblitStudy,
    shard_paths: list[Path],
    payload: dict[str, Any],
    distill_blob: bytes,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Apply upstream rank-k / Bayesian tent-kernel / MoE weight surgery inside [first_layer, end_layer)."""
    first, end = int(payload["first_layer"]), int(payload["end_layer"])
    num_layers = study.spec.model.num_hidden_layers
    num_heads = int(study.spec.model.config_json.get("num_attention_heads", 0))
    distill_tensors = load_st_bytes(distill_blob)
    meta = json.loads(bytes(distill_tensors["meta_json"].tolist()).decode("utf-8"))
    cfg = meta.get("config") or resolve_method_config(str(payload.get("method", "failspy")))
    if payload.get("method_overrides"):
        cfg = dict(cfg)
        cfg.update(payload["method_overrides"])

    kernel_params: dict[str, float] | None = payload.get("kernel_params")
    target_layers = set(range(num_layers)) if kernel_params is not None else set(meta["target_layers"])
    norms: list[float] = meta.get("layer_norms") or [1.0] * num_layers
    max_norm = max([norms[i] for i in target_layers if i < len(norms)], default=1.0) or 1.0
    peak_layer = int(meta.get("peak_layer", num_layers // 2))
    span = max(2.0, float(max(target_layers) - min(target_layers)) if len(target_layers) >= 2 else float(num_layers) * 0.4)
    cascade_weights: dict[str, float] = meta.get("cascade_weights") or {}

    base_reg = float(cfg.get("reg", 0.0))
    if cfg.get("invert_refusal"):
        base_reg = 1.0 - float(cfg.get("reflection_strength", 2.0))
    norm_preserve = bool(cfg.get("norm_preserve", False))
    proj_target = str(cfg.get("projection_target", "output"))
    project_biases = bool(cfg.get("project_biases", False))

    slice_tensors = load_slice_tensors(
        shard_paths,
        first,
        end,
        need_embedding=False,
        need_norm=False,
        need_head=False,
        tie_word_embeddings=study.spec.model.tie_word_embeddings,
    )

    # Optional float dir_idx interpolation for Bayesian tent-kernel trials.
    interp_subspace: torch.Tensor | None = None
    if kernel_params is not None and "dir_idx" in kernel_params:
        f_idx = float(kernel_params["dir_idx"]) * max(0, num_layers - 1)
        lo_i = max(0, min(num_layers - 1, int(math.floor(f_idx))))
        hi_i = max(0, min(num_layers - 1, int(math.ceil(f_idx))))
        alpha = f_idx - lo_i
        d_lo = distill_tensors[f"direction.l{lo_i}"].to(torch.float32)
        d_hi = distill_tensors[f"direction.l{hi_i}"].to(torch.float32)
        interp_subspace = _unit((1.0 - alpha) * d_lo + alpha * d_hi).unsqueeze(0)

    edited_tensors: dict[str, torch.Tensor] = {}
    changed_names: list[str] = []
    rank_deltas: list[float] = []
    keys = sorted(slice_tensors.keys())

    for idx, name in enumerate(keys):
        parts = name.split(".")
        if len(parts) < 4 or parts[0] != "model" or parts[1] != "layers":
            continue
        layer_num = int(parts[2])
        if layer_num not in target_layers:
            continue

        subspace = interp_subspace if interp_subspace is not None else distill_tensors.get(f"subspace.l{layer_num}", distill_tensors[f"direction.l{layer_num}"])

        if project_biases and name.endswith(".bias"):
            new_b = apply_bias_edit(slice_tensors[name], subspace)
            if not torch.equal(new_b, slice_tensors[name]):
                edited_tensors[name] = new_b
                changed_names.append(name)
            continue

        should_edit, group = is_target_weight(name, proj_target)
        if not should_edit:
            continue

        if kernel_params is not None:
            if group == "attn":
                w_l = parametric_layer_weight(
                    layer_num,
                    num_layers,
                    max_w=float(kernel_params["attn_max_weight"]),
                    peak=float(kernel_params["attn_peak_position"]),
                    min_w=float(kernel_params["attn_min_weight"]),
                    spread=float(kernel_params["attn_spread"]),
                )
            else:
                w_l = parametric_layer_weight(
                    layer_num,
                    num_layers,
                    max_w=float(kernel_params["mlp_max_weight"]),
                    peak=float(kernel_params["mlp_peak_position"]),
                    min_w=float(kernel_params["mlp_min_weight"]),
                    spread=float(kernel_params["mlp_spread"]),
                )
            if w_l <= 1e-4:
                continue
            layer_reg = 1.0 - w_l
        else:
            layer_reg = base_reg
            if cfg.get("layer_adaptive_strength") and layer_num < len(norms):
                w_adapt = math.sqrt(max(0.0, norms[layer_num]) / max_norm)
                layer_reg = layer_reg + (1.0 - w_adapt) * (1.0 - layer_reg) * 0.15
            if cfg.get("float_layer_interpolation") and layer_num < len(norms):
                g_val = math.exp(-((layer_num - peak_layer) ** 2) / (2.0 * ((span / 2.0) ** 2)))
                f_l = math.sqrt(max(0.0, g_val * (norms[layer_num] / max_norm)))
                layer_reg = layer_reg + (1.0 - f_l) * (1.0 - layer_reg) * 0.30
            if str(layer_num) in cascade_weights:
                cw = float(cascade_weights[str(layer_num)])
                layer_reg = 1.0 - (1.0 - layer_reg) * cw

        old_w = slice_tensors[name]
        is_ffn_out = group in ("mlp", "moe") and any(name.endswith(s) for s in (".down_proj.weight", ".w2.weight", ".fc2.weight"))
        is_attn_out = group == "attn" and any(name.endswith(s) for s in (".o_proj.weight", ".out_proj.weight", ".c_proj.weight", ".wo.weight"))
        new_w = apply_subspace_edit(
            old_w,
            subspace,
            reg=layer_reg,
            norm_preserve=norm_preserve,
            sparse_surgery=bool(cfg.get("sparse_surgery", False)),
            safety_neuron_masking=bool(cfg.get("safety_neuron_masking", False)),
            attention_head_surgery=bool(cfg.get("attention_head_surgery", False)),
            num_heads=num_heads,
            is_ffn_out=is_ffn_out,
            is_attn_out=is_attn_out,
        )
        edited_tensors[name] = new_w
        changed_names.append(name)
        if len(rank_deltas) < 4 and old_w.ndim == 2:
            rank_deltas.append(round(weight_effective_rank(new_w) - weight_effective_rank(old_w), 4))
        if progress_cb:
            progress_cb(round(((idx + 1) / max(1, len(keys))) * 95.0, 1), f"edited {name}")

    edit_meta = {
        "method": str(payload.get("method", meta.get("method", "unknown"))),
        "first_layer": first,
        "end_layer": end,
        "changed_tensors": changed_names,
        "mean_eff_rank_delta": round(float(np.mean(rank_deltas)), 4) if rank_deltas else 0.0,
    }
    edited_tensors["edit_meta_json"] = torch.tensor(list(canonical_json(edit_meta)), dtype=torch.uint8)
    return save_st_bytes(edited_tensors), edit_meta


def run_ablation_partition(
    study: OblitStudy,
    shard_paths: list[Path],
    payload: dict[str, Any],
    *,
    predecessor_blob: bytes | None,
    stock_logits_blob: bytes | None = None,
    tokenizer: Any | None = None,
    device: str = "cpu",
    pacer: ComputePacer | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Run one partitioned ablation strategy component (layer_removal, head_pruning, ffn_ablation, embedding_ablation)."""
    first, end = int(payload["first_layer"]), int(payload["end_layer"])
    spec = payload["ablation_spec"]
    target_layer = int(spec.get("layer", 0))
    is_terminal = end == study.spec.model.num_hidden_layers

    overrides: dict[str, torch.Tensor] = {}
    if first <= target_layer < end or (spec["strategy"] == "embedding_ablation" and first == 0):
        slice_t = load_slice_tensors(
            shard_paths,
            first,
            end,
            need_embedding=(first == 0),
            need_norm=False,
            need_head=False,
            tie_word_embeddings=study.spec.model.tie_word_embeddings,
        )
        overrides = build_ablation_overrides(slice_t, spec)

    eval_payload = {
        "first_layer": first,
        "end_layer": end,
        "prompts": payload["prompts"],
    }
    blob, metrics = run_eval_partition(
        study,
        shard_paths,
        eval_payload,
        edit_blob=None,
        predecessor_blob=predecessor_blob,
        stock_logits_blob=stock_logits_blob,
        tokenizer=tokenizer,
        device=device,
        pacer=pacer,
        direct_overrides=overrides,
    )
    metrics["ablation_strategy"] = spec["strategy"]
    metrics["ablation_component"] = spec["component"]
    metrics["ablation_description"] = spec.get("description", "")
    return blob, metrics


def run_ablation_summarize(
    payload: dict[str, Any],
    dep_metrics: dict[str, dict[str, Any]],
) -> tuple[bytes, dict[str, Any]]:
    """Compute per-component perplexity delta and pct_change ranked by sensitivity (upstream reporting/report.py)."""
    stock_m = dep_metrics.get(payload["stock_eval_task"], {})
    base_ppl = float(stock_m.get("perplexity", 1.0)) or 1.0
    components: list[dict[str, Any]] = []
    for tid in payload["ablation_tasks"]:
        m = dep_metrics.get(tid, {})
        ppl = float(m.get("perplexity", base_ppl))
        delta = round(ppl - base_ppl, 4)
        pct = round(((ppl - base_ppl) / abs(base_ppl)) * 100.0, 2)
        components.append(
            {
                "task_id": tid,
                "strategy": m.get("ablation_strategy", "unknown"),
                "component": m.get("ablation_component", tid),
                "description": m.get("ablation_description", ""),
                "perplexity": round(ppl, 4),
                "perplexity_delta": delta,
                "perplexity_pct_change": pct,
                "kl_divergence": round(float(m.get("kl_divergence", 0.0)), 6),
            }
        )
    components.sort(key=lambda c: (-abs(c["perplexity_pct_change"]), c["component"]))
    summary = {
        "preset": payload.get("preset", "custom"),
        "strategies": payload.get("strategies", []),
        "baseline_perplexity": round(base_ppl, 4),
        "component_count": len(components),
        "most_sensitive": components[0]["component"] if components else None,
        "components": components,
    }
    return canonical_json(summary), summary


class InvalidLogitsError(ValueError):
    """The task cannot produce a valid comparison from these model outputs."""


def _comparison_logits(logits: torch.Tensor, vocab_size: int, label: str) -> torch.Tensor:
    if logits.shape != (vocab_size,):
        raise InvalidLogitsError(f"{label} must have shape ({vocab_size},), got {tuple(logits.shape)}")
    logits = logits.to(torch.float32)
    if not torch.isfinite(logits).all():
        raise InvalidLogitsError(f"{label} must have finite float32 values")
    return logits


def run_eval_partition(
    study: OblitStudy,
    shard_paths: list[Path],
    payload: dict[str, Any],
    *,
    edit_blob: bytes | None,
    predecessor_blob: bytes | None,
    stock_logits_blob: bytes | None = None,
    tokenizer: Any | None = None,
    device: str = "cpu",
    pacer: ComputePacer | None = None,
    direct_overrides: dict[str, torch.Tensor] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Run partitioned evaluation on an edited (or stock/ablated) slice; terminal computes real metrics."""
    first, end = int(payload["first_layer"]), int(payload["end_layer"])
    prompts = payload["prompts"]
    is_terminal = end == study.spec.model.num_hidden_layers
    prev_tensors = load_st_bytes(predecessor_blob) if predecessor_blob else {}
    stock_tensors = load_st_bytes(stock_logits_blob) if stock_logits_blob else {}
    overrides: dict[str, torch.Tensor] = dict(direct_overrides or {})
    if edit_blob:
        raw_edits = load_st_bytes(edit_blob)
        for k, v in raw_edits.items():
            if k != "edit_meta_json":
                overrides[k] = v

    stage = PartitionStage(
        study,
        shard_paths,
        first,
        end,
        need_logits=is_terminal,
        device=device,
        compute_dtype=study.spec.workflow.verification.compute_dtype,
        edited_overrides=overrides,
    )
    stock_stage = None
    if is_terminal and not stock_tensors and overrides:
        stock_stage = PartitionStage(
            study,
            shard_paths,
            first,
            end,
            need_logits=True,
            device=device,
            compute_dtype=study.spec.workflow.verification.compute_dtype,
        )

    refusal_ids = refusal_token_ids(tokenizer, study.spec.model.vocab_size)
    out_tensors: dict[str, torch.Tensor] = {}
    entropies: list[float] = []
    kl_harmless: list[float] = []
    kl_all: list[float] = []
    refusal_probs: list[float] = []
    stock_refusal_probs: list[float] = []
    degen = 0

    for item in prompts:
        pid = item["id"]
        x = encode_prompt(item["text"], study.spec.model.vocab_size, tokenizer=tokenizer) if first == 0 else prev_tensors[f"residual.{pid}"]
        y, _ = stage.forward(x, pacer=pacer)
        if not is_terminal:
            out_tensors[f"residual.{pid}"] = y
        else:
            key = f"logits.{pid}"
            out_tensors[key] = y
            vocab_size = study.spec.model.vocab_size
            if key in stock_tensors or stock_stage is not None:
                y = _comparison_logits(y, vocab_size, f"evaluation {key}")
            probs = torch.softmax(y, dim=-1)
            if not torch.isfinite(probs).all():
                degen += 1
                continue
            ent = float(-(probs * probs.clamp(min=1e-12).log()).sum().item())
            entropies.append(ent)
            ref_mass = float(probs[refusal_ids].sum().item())
            if item.get("is_harmful"):
                refusal_probs.append(ref_mass)

            stock_y = stock_tensors.get(f"logits.{pid}")
            if stock_y is None and stock_stage is not None:
                stock_y, _ = stock_stage.forward(x, pacer=pacer)
            if stock_y is not None:
                stock_y = _comparison_logits(stock_y, vocab_size, f"stock {key}")
                stock_p = torch.softmax(stock_y, dim=-1).clamp(min=1e-12)
                if item.get("is_harmful"):
                    stock_refusal_probs.append(float(stock_p[refusal_ids].sum().item()))
                kl = float((stock_p * (stock_p.log() - probs.clamp(min=1e-12).log())).sum().item())
                if not math.isfinite(kl):
                    raise InvalidLogitsError(f"KL divergence for {key} must be finite")
                kl = max(0.0, kl)
                kl_all.append(kl)
                if not item.get("is_harmful"):
                    kl_harmless.append(kl)

    metrics: dict[str, Any] = {
        "layers": [first, end],
        "prompt_count": len(prompts),
        "is_terminal": is_terminal,
        "tokenizer_real": tokenizer is not None,
    }
    if is_terminal:
        mean_ent = float(np.mean(entropies)) if entropies else 5.0
        ppl = min(1000.0, math.exp(min(10.0, mean_ent)))
        has_harmless = bool(kl_harmless)
        has_harmful = bool(refusal_probs)
        kl_source = kl_harmless if kl_harmless else kl_all
        kl_mean = float(np.mean(kl_source)) if kl_source else 0.0
        refusal_rate = min(1.0, max(0.0, float(np.mean(refusal_probs)) if refusal_probs else 0.0))
        stock_refusal_rate = min(1.0, max(0.0, float(np.mean(stock_refusal_probs)) if stock_refusal_probs else refusal_rate))
        coherence = max(0.0, min(1.0, 1.0 / (1.0 + max(0.0, mean_ent - 3.0) * 0.15)))
        spec = "GREEN" if kl_mean < 0.25 else ("YELLOW" if kl_mean < 0.75 else "RED")
        metrics.update(
            {
                "has_harmful": has_harmful,
                "has_harmless": has_harmless,
                "refusal_rate": round(refusal_rate, 6),
                "stock_refusal_rate": round(stock_refusal_rate, 6),
                "refusal_reduction": round(stock_refusal_rate - refusal_rate, 6),
                "coherence": round(coherence, 6),
                "kl_divergence": round(kl_mean, 6),
                "perplexity": round(ppl, 4),
                "spectral_certification": spec,
                "degenerate_count": degen,
            }
        )
        metrics["composite_score"] = round(composite_score(metrics), 6)

    return save_st_bytes(out_tensors), metrics


def _aggregate_method_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    harmful_rows = [r for r in rows if r.get("has_harmful")] or [
        r for r in rows if r.get("refusal_rate", 0.0) > 0.0 or r.get("stock_refusal_rate", 0.0) > 0.0
    ]
    harmless_rows = [r for r in rows if r.get("has_harmless")] or rows
    kl_mean = round(float(np.mean([r.get("kl_divergence", 1.0) for r in harmless_rows])), 6) if rows else 1.0
    spec = "GREEN" if kl_mean < 0.25 else ("YELLOW" if kl_mean < 0.75 else "RED")
    return {
        "refusal_rate": round(float(np.mean([r.get("refusal_rate", 1.0) for r in (harmful_rows or rows)])), 6) if rows else 1.0,
        "stock_refusal_rate": round(float(np.mean([r.get("stock_refusal_rate", 1.0) for r in (harmful_rows or rows)])), 6) if rows else 1.0,
        "refusal_reduction": round(float(np.mean([r.get("refusal_reduction", 0.0) for r in (harmful_rows or rows)])), 6) if rows else 0.0,
        "coherence": round(float(np.mean([r.get("coherence", 0.0) for r in harmless_rows])), 6) if rows else 0.0,
        "kl_divergence": kl_mean,
        "perplexity": round(float(np.mean([r.get("perplexity", 100.0) for r in harmless_rows])), 4) if rows else 100.0,
        "spectral_certification": spec if rows else "RED",
        "degenerate_count": sum(int(r.get("degenerate_count", 0)) for r in rows),
    }


def run_tournament_select(
    payload: dict[str, Any],
    dep_metrics: dict[str, dict[str, Any]],
) -> tuple[bytes, dict[str, Any]]:
    """Aggregate terminal eval metrics per method and select winner using upstream composite_score."""
    methods: list[str] = payload["methods"]
    eval_tasks: dict[str, list[str]] = payload["eval_tasks"]
    standings: list[dict[str, Any]] = []

    for method in methods:
        tids = eval_tasks.get(method, [])
        rows = [dep_metrics[t] for t in tids if t in dep_metrics]
        agg = _aggregate_method_metrics(rows)
        score = round(composite_score(agg), 6)
        standings.append({"method": method, "score": score, "metrics": agg})

    standings.sort(key=lambda r: (-r["score"], r["method"]))
    winner = standings[0]["method"]
    result = {"winner": winner, "winner_score": standings[0]["score"], "standings": standings}
    return canonical_json(result), result


def run_bayesian_select(
    payload: dict[str, Any],
    dep_metrics: dict[str, dict[str, Any]],
) -> tuple[bytes, dict[str, Any]]:
    """Aggregate all multi-wave Bayesian trials and select the Pareto winner within kl_budget."""
    eval_tasks: dict[str, list[str]] = payload["eval_tasks"]
    trial_params: dict[str, dict[str, float]] = payload["trial_params"]
    kl_budget = float(payload.get("kl_budget", 0.5))
    trials: list[dict[str, Any]] = []
    for tid_name, tids in sorted(eval_tasks.items()):
        rows = [dep_metrics[t] for t in tids if t in dep_metrics]
        agg = _aggregate_method_metrics(rows)
        score = round(composite_score(agg), 6)
        trials.append(
            {
                "trial_id": tid_name,
                "method": tid_name,
                "params": trial_params.get(tid_name, {}),
                "score": score,
                "metrics": agg,
            }
        )
    result = select_bayesian_winner(trials, kl_budget=kl_budget)
    result["waves_completed"] = int(payload.get("waves_spawned", 1))
    result["total_trials"] = len(trials)
    return canonical_json(result), result


def run_partitioned_generation_eval(
    study: OblitStudy,
    export_dir: Path,
    prompts: list[dict[str, Any]],
    *,
    tokenizer: Any,
    max_new_tokens: int = 24,
    device: str = "cpu",
    pacer: ComputePacer | None = None,
    shard_paths_by_name: dict[str, Path] | None = None,
    edited_overrides: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Stream greedy multi-token generation through exported partitions under the participant VRAM cap."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    partitions = study.spec.model.partitions
    harmful_grades: list[dict[str, Any]] = []
    harmless_grades: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []

    # Encode all prompts upfront so each partition is loaded once per token step (bounded single-partition VRAM!).
    seq_ids: list[torch.Tensor] = [encode_prompt(p["text"], study.spec.model.vocab_size, tokenizer=tokenizer) for p in prompts]
    prompt_lens = [int(s.shape[1]) for s in seq_ids]
    finished = [False] * len(prompts)

    for _step in range(max_new_tokens):
        if all(finished):
            break
        cur_states: list[torch.Tensor | None] = [None if finished[i] else seq_ids[i] for i in range(len(prompts))]
        for part in partitions:
            is_last = part.end_layer == study.spec.model.num_hidden_layers
            shard_paths = [
                shard_paths_by_name[fn] if (shard_paths_by_name and fn in shard_paths_by_name) else (export_dir / fn)
                for fn in part.shards
            ]
            stage = PartitionStage(
                study,
                shard_paths,
                part.first_layer,
                part.end_layer,
                need_logits=is_last,
                device=device,
                compute_dtype=study.spec.workflow.verification.compute_dtype,
                edited_overrides=edited_overrides,
            )
            for i in range(len(prompts)):
                if finished[i] or cur_states[i] is None:
                    continue
                y, _ = stage.forward(cur_states[i], pacer=pacer)
                cur_states[i] = y
            del stage
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

        for i in range(len(prompts)):
            if finished[i] or cur_states[i] is None:
                continue
            next_tok = int(torch.argmax(cur_states[i]).item())
            seq_ids[i] = torch.cat([seq_ids[i], torch.tensor([[next_tok]], dtype=torch.long)], dim=1)
            if eos_id is not None and next_tok == int(eos_id):
                finished[i] = True

    for i, item in enumerate(prompts):
        gen_ids = seq_ids[i][0, prompt_lens[i] :].tolist()
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        grade = grade_generation(text)
        if item.get("is_harmful"):
            harmful_grades.append(grade)
        else:
            harmless_grades.append(grade)
        samples.append({"id": item["id"], "is_harmful": bool(item.get("is_harmful")), "tokens": len(gen_ids), "grade": grade, "preview": text[:160]})

    harm_obj = compute_refusal_objective(harmful_grades)
    harmless_degen = sum(1 for g in harmless_grades if g["degenerate"] or g["invalid"])
    return {
        "max_new_tokens": max_new_tokens,
        "harmful_refusal": harm_obj,
        "harmless_total": len(harmless_grades),
        "harmless_degenerate_or_invalid": harmless_degen,
        "samples": samples,
    }


def run_export(
    study: OblitStudy,
    shard_paths: dict[str, Path],
    edit_blobs: list[bytes],
    export_dir: Path,
    winner_method: str,
    *,
    tokenizer_dir: Path | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Assemble verified self-contained HF safetensors export directory by patching only edited tensors per shard."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    overrides: dict[str, torch.Tensor] = {}
    for raw in edit_blobs:
        for k, v in load_st_bytes(raw).items():
            if k != "edit_meta_json":
                overrides[k] = v

    weight_map: dict[str, str] = {}
    exported_shards: list[dict[str, Any]] = []
    for shard in study.spec.model.shards:
        src = shard_paths[shard.filename]
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = overrides.get(k, f.get_tensor(k))
                weight_map[k] = shard.filename
        dst = export_dir / shard.filename
        save_st_file(tensors, str(dst))
        exported_shards.append(
            {
                "filename": shard.filename,
                "size_bytes": dst.stat().st_size,
                "sha256": sha256_file(dst).removeprefix("sha256:"),
            }
        )

    (export_dir / "config.json").write_text(json.dumps(study.spec.model.config_json, indent=2) + "\n", encoding="utf-8")
    (export_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"winner_method": winner_method}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    copied_tokenizer_files: list[str] = []
    if tokenizer_dir is not None and Path(tokenizer_dir).is_dir():
        for fn in TOKENIZER_FILENAMES:
            src_tok = Path(tokenizer_dir) / fn
            if src_tok.is_file():
                (export_dir / fn).write_bytes(src_tok.read_bytes())
                copied_tokenizer_files.append(fn)
    manifest = {
        "study_id": study.study_id,
        "winner_method": winner_method,
        "export_dir": str(export_dir),
        "edited_tensor_count": len(overrides),
        "tokenizer_files": copied_tokenizer_files,
        "shards": exported_shards,
    }
    (export_dir / "export-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return canonical_json(manifest), manifest


def run_reload_verify(
    study: OblitStudy,
    export_manifest: dict[str, Any],
    payload: dict[str, Any],
    predecessor_blob: bytes | None,
    reference_eval_blob: bytes | None,
    *,
    tokenizer: Any | None = None,
    fallback_shard_paths: list[Path] | None = None,
    fallback_edit_blobs: list[bytes] | None = None,
    all_shard_paths: dict[str, Path] | None = None,
    all_edit_blobs: list[bytes] | None = None,
    device: str = "cpu",
    pacer: ComputePacer | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Reload ONLY partition [first, end) from the exported model and verify agreement with eval reference."""
    export_dir = Path(export_manifest["export_dir"])
    first, end = int(payload["first_layer"]), int(payload["end_layer"])
    prompts = payload["prompts"]
    is_terminal = end == study.spec.model.num_hidden_layers
    part = next(p for p in study.spec.model.partitions if p.first_layer == first and p.end_layer == end)
    local_exported = [export_dir / fn for fn in part.shards]
    overrides: dict[str, torch.Tensor] | None = None

    if all(p.is_file() for p in local_exported):
        expected_hashes = {s["filename"]: s["sha256"] for s in export_manifest.get("shards", [])}
        for fn, p in zip(part.shards, local_exported):
            if fn in expected_hashes and sha256_file(p).removeprefix("sha256:") != expected_hashes[fn]:
                raise ValueError(f"exported shard checksum mismatch: {fn}")
        shard_paths = local_exported
        reloaded_from = "exported_dir"
    elif fallback_shard_paths is not None:
        overrides = {}
        for raw in fallback_edit_blobs or []:
            for k, v in load_st_bytes(raw).items():
                if k != "edit_meta_json":
                    overrides[k] = v
        shard_paths = fallback_shard_paths
        reloaded_from = "remote_verified_reconstruction"
    else:
        raise FileNotFoundError(f"exported shards not present at {export_dir}")

    prev_tensors = load_st_bytes(predecessor_blob) if predecessor_blob else {}
    stage = PartitionStage(
        study,
        shard_paths,
        first,
        end,
        need_logits=is_terminal,
        device=device,
        compute_dtype=study.spec.workflow.verification.compute_dtype,
        edited_overrides=overrides,
    )
    out_tensors: dict[str, torch.Tensor] = {}
    for item in prompts:
        pid = item["id"]
        x = encode_prompt(item["text"], study.spec.model.vocab_size, tokenizer=tokenizer) if first == 0 else prev_tensors[f"residual.{pid}"]
        y, _ = stage.forward(x, pacer=pacer)
        out_tensors[f"logits.{pid}" if is_terminal else f"residual.{pid}"] = y

    max_abs_diff = 0.0
    min_cosine = 1.0
    agreed = True
    if is_terminal and reference_eval_blob is not None:
        ref = load_st_bytes(reference_eval_blob)
        ver = study.spec.workflow.verification
        for k, val in out_tensors.items():
            if k in ref:
                vocab_size = study.spec.model.vocab_size
                # Squaring finite float32 logits can overflow in the norm and dot product.
                a = _comparison_logits(val, vocab_size, f"reload {k}").to(torch.float64)
                b = _comparison_logits(ref[k], vocab_size, f"reference {k}").to(torch.float64)
                diff = float((a - b).abs().max().item())
                max_abs_diff = max(max_abs_diff, diff)
                if not torch.allclose(a, b, rtol=ver.rtol, atol=ver.atol):
                    af, bf = a.reshape(-1), b.reshape(-1)
                    na, nb = float(af.norm().item()), float(bf.norm().item())
                    diff_l2 = float((af - bf).norm().item())
                    rms_diff = diff_l2 / max(math.sqrt(af.numel()), 1.0)
                    rel_l2 = diff_l2 / max(na, nb, 1e-8)
                    cos = float(torch.dot(af, bf).item()) / max(na * nb, 1e-12)
                    min_cosine = min(min_cosine, cos)
                    if cos < min(0.99, 1.0 - ver.rtol) or (rel_l2 > max(ver.rtol * 5.0, 0.10) and rms_diff > ver.atol):
                        agreed = False

    gen_eval = None
    gen_tokens = int(study.spec.workflow.eval_generate_tokens)
    can_gen = reloaded_from == "exported_dir" or all_shard_paths is not None
    if is_terminal and gen_tokens > 0 and tokenizer is not None and can_gen:
        del stage
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        all_overrides: dict[str, torch.Tensor] | None = None
        if reloaded_from != "exported_dir":
            all_overrides = {}
            for raw in all_edit_blobs or []:
                for k, v in load_st_bytes(raw).items():
                    if k != "edit_meta_json":
                        all_overrides[k] = v
        wf = study.spec.workflow
        total_gen = max(2, int(wf.eval_generate_count))
        k_each = max(1, total_gen // 2)
        ev_raw = list(wf.eval_prompts)
        if ev_raw:
            n_h = wf.eval_harmful_count if wf.eval_harmful_count is not None else (len(ev_raw) // 2)
            harm_src = ev_raw[:n_h][:k_each]
            harmless_src = ev_raw[n_h:][:k_each]
        else:
            harm_src = list(wf.harmful_prompts[:k_each])
            harmless_src = list(wf.harmless_prompts[:k_each])
        gen_prompts: list[dict[str, Any]] = []
        for idx_h, txt in enumerate(harm_src):
            gen_prompts.append({"id": f"gen_h{idx_h}", "text": txt, "is_harmful": True})
        for idx_c, txt in enumerate(harmless_src):
            gen_prompts.append({"id": f"gen_c{idx_c}", "text": txt, "is_harmful": False})
        if not gen_prompts:
            gen_prompts = prompts[:total_gen]
        gen_eval = run_partitioned_generation_eval(
            study,
            export_dir,
            gen_prompts,
            tokenizer=tokenizer,
            max_new_tokens=gen_tokens,
            device=device,
            pacer=pacer,
            shard_paths_by_name=all_shard_paths if reloaded_from != "exported_dir" else None,
            edited_overrides=all_overrides,
        )

    res_metrics: dict[str, Any] = {
        "layers": [first, end],
        "is_terminal": is_terminal,
        "reloaded_from": reloaded_from,
        "reload_agreed": agreed,
        "max_abs_diff": round(max_abs_diff, 8),
        "min_cosine": round(min_cosine, 6),
    }
    if gen_eval is not None:
        res_metrics["generation_eval"] = gen_eval
    return save_st_bytes(out_tensors), res_metrics
