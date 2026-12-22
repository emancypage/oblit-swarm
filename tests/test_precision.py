from __future__ import annotations

from oblit_swarm.hf_planner import plan_partitions
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.spec import ShardSpec, VerificationPolicy


def test_default_precision_is_float32_and_partitions_fit_a_default_worker() -> None:
    assert VerificationPolicy().compute_dtype == "float32"

    layer_bytes = 211 * 1024 * 1024
    shards = [ShardSpec(filename=f"m{i}.safetensors", size_bytes=layer_bytes, sha256="a" * 64) for i in range(36)]
    shards.append(ShardSpec(filename="e.safetensors", size_bytes=2 * layer_bytes, sha256="a" * 64))
    weight_map = {f"model.layers.{i}.x.weight": f"m{i}.safetensors" for i in range(36)}
    weight_map["model.embed_tokens.weight"] = "e.safetensors"
    limits = ResourceLimits()

    for part in plan_partitions(num_hidden_layers=36, shards=shards, weight_map=weight_map):
        float32_mb = 2 * 211 * (part.end_layer - part.first_layer)
        assert float32_mb < part.estimated_vram_mb <= limits.gpu_vram_gb * 1024
        assert part.estimated_ram_mb <= limits.ram_gb * 1024
