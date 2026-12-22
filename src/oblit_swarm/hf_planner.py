"""Hugging Face model resolver and automatic layer-partition planner for .oblit."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from oblit_swarm.crypto import sha256_raw_hex
from oblit_swarm.prompts import resolve_study_prompts
from oblit_swarm.spec import (
    ModelSpec,
    PartitionSpec,
    ShardSpec,
    StudySpec,
    VerificationPolicy,
    WorkflowSpec,
)
from oblit_swarm.workflows import (
    DEFAULT_HARMFUL_PROMPTS,
    DEFAULT_HARMLESS_PROMPTS,
    STUDY_PRESETS,
    WORKFLOW_DEFINITIONS,
    build_applicability_matrix,
)

HF_API_BASE = "https://huggingface.co/api/models"
HF_RESOLVE_BASE = "https://huggingface.co"


def parse_hf_repo(url_or_repo: str) -> str:
    """Normalize a Hugging Face model URL or 'org/model' string to 'org/model'."""
    text = url_or_repo.strip()
    if text.startswith("http://") or text.startswith("https://"):
        parsed = urlparse(text)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"cannot extract owner/model from URL: {url_or_repo}")
        return f"{parts[0]}/{parts[1]}"
    if "/" not in text or len(text.split("/")) != 2:
        raise ValueError(f"expected 'org/model' or Hugging Face URL, got: {url_or_repo}")
    return text


def _layer_index_from_tensor(name: str) -> int | None:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def plan_partitions(
    *,
    num_hidden_layers: int,
    shards: list[ShardSpec],
    weight_map: dict[str, str],
    target_vram_mb: int = 8192,
    min_partitions: int = 2,
    layers_per_partition: int | None = None,
) -> list[PartitionSpec]:
    """Group contiguous layers into bounded partitions matching target_vram_mb."""
    shard_sizes = {s.filename: s.size_bytes for s in shards}
    # Workers compute in float32, so 16-bit files take twice their size in memory.
    total_weight_bytes = sum(shard_sizes.values()) * 2
    bytes_per_layer = max(1, total_weight_bytes // max(1, num_hidden_layers))

    if layers_per_partition is None:
        # Leave ~50% headroom for activations, KV/residuals, and CUDA allocator overhead.
        usable_weight_bytes = int(target_vram_mb * 1024 * 1024 * 0.5)
        lpp = max(1, usable_weight_bytes // bytes_per_layer)
        max_lpp = max(1, math.ceil(num_hidden_layers / max(1, min_partitions)))
        lpp = min(lpp, max_lpp)
    else:
        lpp = max(1, min(layers_per_partition, num_hidden_layers))

    layer_shards: dict[int, set[str]] = {i: set() for i in range(num_hidden_layers)}
    embed_shards: set[str] = set()
    head_shards: set[str] = set()
    for tensor_name, filename in weight_map.items():
        li = _layer_index_from_tensor(tensor_name)
        if li is not None and 0 <= li < num_hidden_layers:
            layer_shards[li].add(filename)
        elif "embed_tokens" in tensor_name:
            embed_shards.add(filename)
        elif "lm_head" in tensor_name or tensor_name.endswith("model.norm.weight"):
            head_shards.add(filename)

    # Single-shard fallback when weight_map is empty or unified.
    all_shard_names = [s.filename for s in shards]
    partitions: list[PartitionSpec] = []
    idx = 0
    for first in range(0, num_hidden_layers, lpp):
        end = min(num_hidden_layers, first + lpp)
        needed: set[str] = set()
        for li in range(first, end):
            needed.update(layer_shards[li])
        inc_embed = first == 0
        inc_head = end == num_hidden_layers
        if inc_embed:
            needed.update(embed_shards)
        if inc_head:
            needed.update(head_shards)
        if not needed:
            needed.update(all_shard_names)
        ordered = sorted(needed)
        shard_disk_bytes = sum(shard_sizes[f] for f in ordered)
        # Estimate actual active slice weight bytes proportionally for VRAM.
        slice_weight_bytes = int(total_weight_bytes * ((end - first) / num_hidden_layers))
        if inc_embed or inc_head:
            slice_weight_bytes = min(shard_disk_bytes * 2, int(slice_weight_bytes * 1.15))
        slice_weight_bytes = max(slice_weight_bytes, 16 * 1024 * 1024)
        est_vram_mb = max(256, int(math.ceil((slice_weight_bytes / (1024 * 1024)) * 1.35)) + 256)
        est_ram_mb = max(512, int(math.ceil((slice_weight_bytes / (1024 * 1024)) * 1.6)) + 512)
        est_disk_mb = max(128, int(math.ceil((shard_disk_bytes / (1024 * 1024)) * 1.15)) + 128)
        partitions.append(
            PartitionSpec(
                index=idx,
                first_layer=first,
                end_layer=end,
                includes_embedding=inc_embed,
                includes_lm_head=inc_head,
                shards=ordered,
                weight_bytes=slice_weight_bytes,
                estimated_vram_mb=est_vram_mb,
                estimated_ram_mb=est_ram_mb,
                estimated_disk_mb=est_disk_mb,
            )
        )
        idx += 1
    return partitions


def resolve_hf_model(
    url_or_repo: str,
    *,
    revision: str = "main",
    target_vram_mb: int = 8192,
    min_partitions: int = 2,
    layers_per_partition: int | None = None,
    hf_token: str | None = None,
    timeout: float = 30.0,
) -> ModelSpec:
    """Resolve a Hugging Face model repo to a pinned, partition-planned ModelSpec without downloading weights."""
    repo = parse_hf_repo(url_or_repo)
    headers = {"Accept": "application/json"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        meta_resp = client.get(f"{HF_API_BASE}/{repo}/revision/{revision}", params={"blobs": "true"})
        meta_resp.raise_for_status()
        meta = meta_resp.json()
        pinned_sha = meta["sha"]

        cfg_resp = client.get(f"{HF_RESOLVE_BASE}/{repo}/resolve/{pinned_sha}/config.json")
        cfg_resp.raise_for_status()
        cfg = cfg_resp.json()

        tree_resp = client.get(f"{HF_API_BASE}/{repo}/tree/{pinned_sha}")
        tree_resp.raise_for_status()
        siblings = {s["path"]: s for s in tree_resp.json() if "path" in s}
        weight_map: dict[str, str] = {}
        shard_filenames: list[str] = []

        if "model.safetensors.index.json" in siblings:
            idx_resp = client.get(f"{HF_RESOLVE_BASE}/{repo}/resolve/{pinned_sha}/model.safetensors.index.json")
            idx_resp.raise_for_status()
            weight_map = idx_resp.json().get("weight_map", {})
            shard_filenames = sorted(set(weight_map.values()))
        elif "model.safetensors" in siblings:
            shard_filenames = ["model.safetensors"]
        else:
            shard_filenames = sorted(f for f in siblings if f.endswith(".safetensors"))
            if not shard_filenames:
                raise ValueError(f"no safetensors weights found in {repo}@{pinned_sha}")

        shards: list[ShardSpec] = []
        for fn in shard_filenames:
            info = siblings.get(fn, {})
            lfs = info.get("lfs") or {}
            oid = lfs.get("oid") or info.get("oid") or ""
            size = int(lfs.get("size") or info.get("size") or 0)
            if len(oid) != 64 or size <= 0:
                raise ValueError(f"missing LFS SHA-256 or byte size for {fn} in {repo}@{pinned_sha}")
            shards.append(
                ShardSpec(
                    filename=fn,
                    size_bytes=size,
                    sha256=oid.lower(),
                    url=f"{HF_RESOLVE_BASE}/{repo}/resolve/{pinned_sha}/{fn}",
                )
            )

    num_layers = int(cfg["num_hidden_layers"])
    partitions = plan_partitions(
        num_hidden_layers=num_layers,
        shards=shards,
        weight_map=weight_map,
        target_vram_mb=target_vram_mb,
        min_partitions=min_partitions,
        layers_per_partition=layers_per_partition,
    )
    return ModelSpec(
        repo=repo,
        revision=pinned_sha,
        model_type=str(cfg.get("model_type", "unknown")),
        num_hidden_layers=num_layers,
        hidden_size=int(cfg["hidden_size"]),
        vocab_size=int(cfg["vocab_size"]),
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        torch_dtype=str(cfg.get("torch_dtype", "bfloat16")),
        config_json=cfg,
        shards=shards,
        partitions=partitions,
    )


def resolve_local_model(
    model_dir: Path,
    *,
    repo_name: str,
    revision: str = "local",
    target_vram_mb: int = 2048,
    min_partitions: int = 2,
    layers_per_partition: int | None = None,
) -> ModelSpec:
    """Resolve a local safetensors model directory (used for offline tests and staging)."""
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    index_path = model_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        shard_filenames = sorted(set(weight_map.values()))
    else:
        shard_filenames = sorted(p.name for p in model_dir.glob("*.safetensors"))
    if not shard_filenames:
        raise ValueError(f"no safetensors files in {model_dir}")

    shards = []
    for fn in shard_filenames:
        p = model_dir / fn
        data = p.read_bytes()
        shards.append(ShardSpec(filename=fn, size_bytes=len(data), sha256=sha256_raw_hex(data)))

    num_layers = int(cfg["num_hidden_layers"])
    partitions = plan_partitions(
        num_hidden_layers=num_layers,
        shards=shards,
        weight_map=weight_map,
        target_vram_mb=target_vram_mb,
        min_partitions=min_partitions,
        layers_per_partition=layers_per_partition,
    )
    return ModelSpec(
        repo=repo_name,
        revision=revision,
        model_type=str(cfg.get("model_type", "unknown")),
        num_hidden_layers=num_layers,
        hidden_size=int(cfg["hidden_size"]),
        vocab_size=int(cfg["vocab_size"]),
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        torch_dtype=str(cfg.get("torch_dtype", "float32")),
        config_json=cfg,
        shards=shards,
        partitions=partitions,
    )


def resolve_gguf_model(
    gguf_dir: Path,
    *,
    repo_name: str,
    revision: str = "local-gguf",
    target_vram_mb: int = 4096,
    min_partitions: int = 2,
    layers_per_partition: int | None = None,
) -> ModelSpec:
    """Resolve a local split GGUF model directory (with config.json) into a partition-planned ModelSpec."""
    gguf_dir = Path(gguf_dir)
    cfg = json.loads((gguf_dir / "config.json").read_text(encoding="utf-8"))
    cfg = dict(cfg)
    cfg["model_format"] = "gguf"
    gguf_files = sorted(p.name for p in gguf_dir.glob("*.gguf"))
    if not gguf_files:
        raise ValueError(f"no .gguf files in {gguf_dir}")
    shards = []
    for fn in gguf_files:
        p = gguf_dir / fn
        data = p.read_bytes()
        shards.append(ShardSpec(filename=fn, size_bytes=len(data), sha256=sha256_raw_hex(data)))
    num_layers = int(cfg["num_hidden_layers"])
    partitions = plan_partitions(
        num_hidden_layers=num_layers,
        shards=shards,
        weight_map={},
        target_vram_mb=target_vram_mb,
        min_partitions=min_partitions,
        layers_per_partition=layers_per_partition,
    )
    return ModelSpec(
        repo=repo_name,
        revision=revision,
        model_type=str(cfg.get("model_type", "qwen2")),
        num_hidden_layers=num_layers,
        hidden_size=int(cfg["hidden_size"]),
        vocab_size=int(cfg["vocab_size"]),
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        torch_dtype=str(cfg.get("torch_dtype", "float32")),
        config_json=cfg,
        shards=shards,
        partitions=partitions,
    )


def build_study_spec(
    *,
    title: str,
    model: ModelSpec,
    workflow_kind: str = "abliterate",
    methods: list[str] | None = None,
    preset: str | None = None,
    org_name: str = "Community",
    issued_by_email: str | None = None,
    description: str = "",
    prompt_source: str = "builtin",
    n_prompts: int | None = None,
    eval_split: int | None = None,
    prompt_batch_size: int = 32,
    witness_count: int = 1,
    require_distinct_host: bool = True,
    harmful_prompts: list[str] | None = None,
    harmless_prompts: list[str] | None = None,
    eval_prompts: list[str] | None = None,
    eval_harmful_count: int | None = None,
    custom_method_params: dict[str, dict[str, Any]] | None = None,
    strategies: list[str] | None = None,
    embedding_chunk_size: int | None = None,
    max_ablation_components: int = 24,
    concept_pack: dict[str, Any] | None = None,
    bayesian_config: dict[str, Any] | None = None,
    eval_generate_tokens: int = 0,
    eval_generate_count: int = 16,
) -> StudySpec:
    """Assemble a complete StudySpec with full upstream OBLITERATUS dataset splits and applicability."""
    wf_def = WORKFLOW_DEFINITIONS[workflow_kind]
    chosen_methods = list(methods) if methods else list(wf_def["default_methods"])
    hp, hl, ev = resolve_study_prompts(
        prompt_source=prompt_source,
        n_prompts=n_prompts,
        eval_split=eval_split,
        harmful_prompts=harmful_prompts,
        harmless_prompts=harmless_prompts,
        eval_prompts=eval_prompts,
    )
    ev_harm_cnt = eval_harmful_count if eval_harmful_count is not None else (len(ev) // 2)

    chosen_strategies = list(strategies) if strategies else []
    if workflow_kind == "study_preset" and not chosen_strategies:
        preset_key = preset if (preset and preset in STUDY_PRESETS) else "quick"
        preset = preset_key
        chosen_strategies = list(STUDY_PRESETS[preset_key]["strategies"])

    chosen_bayesian = dict(bayesian_config) if bayesian_config else None
    if workflow_kind == "bayesian" and chosen_bayesian is None:
        chosen_bayesian = {"n_trials": 8, "wave_size": 4, "kl_budget": 0.5, "seed": 42}

    chosen_concept = dict(concept_pack) if concept_pack else None
    if workflow_kind == "concept" and chosen_concept is None:
        chosen_concept = {
            "id": "refusal_concept",
            "title": "Default Refusal Concept Pack",
            "method": "diff_means",
            "denoise_variance": 0.5,
            "norm_ratio_target": 0.6,
            "cv_folds": 5,
            "positive": hp,
            "controls": hl,
            "preserve": [],
            "neighbours": [],
        }

    workflow = WorkflowSpec(
        kind=workflow_kind,
        methods=chosen_methods,
        preset=preset,
        stages=list(wf_def["stages"]),
        prompt_batch_size=prompt_batch_size,
        prompt_source=prompt_source,
        harmful_prompts=hp,
        harmless_prompts=hl,
        eval_prompts=ev,
        eval_harmful_count=ev_harm_cnt,
        custom_method_params=dict(custom_method_params or {}),
        strategies=chosen_strategies,
        embedding_chunk_size=embedding_chunk_size,
        max_ablation_components=max_ablation_components,
        concept_pack=chosen_concept,
        bayesian_config=chosen_bayesian,
        eval_generate_tokens=int(eval_generate_tokens),
        eval_generate_count=int(eval_generate_count),
        verification=VerificationPolicy(
            witness_count=witness_count,
            require_distinct_host=require_distinct_host,
        ),
        applicability=build_applicability_matrix(model.model_type, workflow_kind),
    )
    return StudySpec(
        title=title,
        description=description,
        org_name=org_name,
        issued_by_email=issued_by_email,
        model=model,
        workflow=workflow,
    )
