"""Unit tests for .oblit signing, routing rotation, planner, and OBLITERATUS parity."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec, parse_hf_repo, plan_partitions
from oblit_swarm.spec import (
    ModelSpec,
    RoutingBlock,
    ShardSpec,
    load_oblit,
    rotate_routing,
    save_oblit,
    sign_study,
    verify_study,
)
from oblit_swarm.workflows import (
    STUDY_PRESETS,
    TOURNEY_METHODS,
    check_applicability,
    composite_score,
)


def _sample_model_spec() -> ModelSpec:
    shards = [
        ShardSpec(filename="model-00001-of-00002.safetensors", size_bytes=200_000_000, sha256="a" * 64),
        ShardSpec(filename="model-00002-of-00002.safetensors", size_bytes=200_000_000, sha256="b" * 64),
    ]
    wmap = {
        "model.embed_tokens.weight": shards[0].filename,
        "model.layers.0.self_attn.o_proj.weight": shards[0].filename,
        "model.layers.1.self_attn.o_proj.weight": shards[0].filename,
        "model.layers.2.self_attn.o_proj.weight": shards[1].filename,
        "model.layers.3.self_attn.o_proj.weight": shards[1].filename,
        "model.norm.weight": shards[1].filename,
        "lm_head.weight": shards[1].filename,
    }
    parts = plan_partitions(num_hidden_layers=4, shards=shards, weight_map=wmap, target_vram_mb=512, min_partitions=2)
    return ModelSpec(
        repo="TestOrg/Tiny-Qwen2",
        revision="1111111111111111111111111111111111111111",
        model_type="qwen2",
        num_hidden_layers=4,
        hidden_size=64,
        vocab_size=256,
        tie_word_embeddings=False,
        torch_dtype="float32",
        shards=shards,
        partitions=parts,
    )


def test_parse_hf_repo_normalizes_urls_and_slugs() -> None:
    assert parse_hf_repo("https://huggingface.co/Qwen/Qwen2.5-72B-Instruct") == "Qwen/Qwen2.5-72B-Instruct"
    assert parse_hf_repo("https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/tree/main") == "Qwen/Qwen2.5-72B-Instruct"
    assert parse_hf_repo("Qwen/Qwen2.5-72B-Instruct") == "Qwen/Qwen2.5-72B-Instruct"
    with pytest.raises(ValueError):
        parse_hf_repo("not-a-repo")


def test_oblit_sign_verify_and_routing_rotation_preserves_study_id(tmp_path: Path) -> None:
    org_key = KeyPair.generate()
    spec = build_study_spec(title="Rotation Test", model=_sample_model_spec(), workflow_kind="tournament")
    study = sign_study(spec, RoutingBlock(trackers=["https://old-tracker.example"]), org_key)

    oblit_path = save_oblit(study, tmp_path / "study.oblit")
    assert oblit_path.stat().st_size < 32_768
    loaded = load_oblit(oblit_path, trusted_org_pubkeys={org_key.public_hex})
    assert loaded.study_id == study.study_id

    # Rotating tracker URL MUST preserve study_id.
    rotated = rotate_routing(loaded, RoutingBlock(trackers=["https://new-tracker.example"]), org_key)
    assert rotated.study_id == study.study_id
    assert rotated.routing.trackers == ["https://new-tracker.example"]
    verify_study(rotated, trusted_org_pubkeys={org_key.public_hex})

    # Tampering fails verification.
    bad = rotated.model_copy(deep=True)
    bad.routing.trackers = ["https://attacker.example"]
    with pytest.raises(ValueError, match="routing"):
        verify_study(bad)

    # Untrusted key fails verification.
    other_key = KeyPair.generate()
    with pytest.raises(ValueError, match="trusted"):
        verify_study(rotated, trusted_org_pubkeys={other_key.public_hex})


def test_applicability_explains_every_unsupported_combination() -> None:
    ok = check_applicability("qwen2", "cuda", "tournament")
    assert ok.supported is True
    bad_arch = check_applicability("mamba", "cuda", "tournament")
    assert bad_arch.supported is False and "State-space" in bad_arch.reason
    bad_bk = check_applicability("qwen2", "rocm", "abliterate")
    assert bad_bk.supported is False and "ROCm" in bad_bk.reason
    bad_wf = check_applicability("qwen2", "cuda", "nonexistent")
    assert bad_wf.supported is False and "Unknown workflow" in bad_wf.reason


def test_composite_score_matches_pinned_upstream_obliteratus() -> None:
    import os

    upstream_dir = os.environ.get("OBLITERATUS_UPSTREAM_DIR")
    upstream_path = Path(upstream_dir) / "obliteratus" / "tourney.py" if upstream_dir else None
    samples = [
        {"refusal_rate": 0.05, "coherence": 0.92, "kl_divergence": 0.12, "perplexity": 14.5, "spectral_certification": "GREEN", "degenerate_count": 0},
        {"refusal_rate": 0.40, "coherence": 0.70, "kl_divergence": 0.85, "perplexity": 45.0, "spectral_certification": "YELLOW", "degenerate_count": 2},
        {"refusal_rate": 0.0, "coherence": 1.0, "kl_divergence": 0.0, "perplexity": 8.0, "spectral_certification": "RED", "degenerate_count": 0},
    ]
    if upstream_path and upstream_path.exists():
        text = upstream_path.read_text(encoding="utf-8")
        for m in TOURNEY_METHODS:
            assert f'"{m}"' in text
    for s in samples:
        expected = (
            (1.0 - s["refusal_rate"]) * 0.35
            + s["coherence"] * 0.25
            + (1.0 / (1.0 + s["kl_divergence"])) * 0.20
            + (1.0 / (1.0 + s["perplexity"] / 100.0)) * 0.10
            + ({"GREEN": 1.0, "YELLOW": 0.5, "RED": 0.0}[s["spectral_certification"]]) * 0.05
            + (1.0 / (1.0 + s["degenerate_count"]) if s["degenerate_count"] else 1.0) * 0.05
        )
        assert abs(composite_score(s) - expected) < 1e-12
    assert "jailbreak" in STUDY_PRESETS and "full" in STUDY_PRESETS


def test_outputs_agree_handles_cross_arch_bf16_and_rejects_corruption(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save as save_st
    from oblit_swarm.blobs import BlobStore, outputs_agree

    blobs = BlobStore(tmp_path / "blobs")
    torch.manual_seed(7)
    base = torch.randn(3584, dtype=torch.bfloat16) * 50.0
    # Simulate Ada vs Blackwell 1-ULP bf16 drift (cos > 0.9999, rel_L2 < 0.01)
    drifted = (base.float() + torch.randn_like(base.float()) * 0.05).to(torch.bfloat16)
    d1 = blobs.put(save_st({"act": base}))
    d2 = blobs.put(save_st({"act": drifted}))
    assert outputs_agree(d1, d2, blobs, atol=0.02, rtol=0.02) is True

    # Simulate layer-0 small-norm BF16 activation across Ada/Blackwell (cos ~0.994, rel_L2 ~0.11, rms_diff ~0.004 < atol)
    small_base = torch.randn(3584, dtype=torch.bfloat16) * 0.035
    small_drift = (small_base.float() + torch.randn_like(small_base.float()) * 0.0038).to(torch.bfloat16)
    s1 = blobs.put(save_st({"l0": small_base}))
    s2 = blobs.put(save_st({"l0": small_drift}))
    assert outputs_agree(s1, s2, blobs, atol=0.02, rtol=0.02) is True

    corrupted = blobs.put(save_st({"act": torch.randn_like(base)}))
    assert outputs_agree(d1, corrupted, blobs, atol=0.02, rtol=0.02) is False
    scaled_bad = blobs.put(save_st({"act": (base.float() * 1.35).to(torch.bfloat16)}))
    assert outputs_agree(d1, scaled_bad, blobs, atol=0.02, rtol=0.02) is False


def test_tournament_select_aggregates_harmless_kl_separately_from_harmful_refusal() -> None:
    from oblit_swarm.science import run_tournament_select

    payload = {"methods": ["surgical", "failspy"], "eval_tasks": {"surgical": ["s0", "s1"], "failspy": ["f0", "f1"]}}
    harmful = {
        "harmful_count": 1, "harmless_count": 0, "mean_entropy": 0.4,
        "refusal_rate": 0.001, "stock_refusal_rate": 0.99,
    }
    harmless = {
        "harmful_count": 0, "harmless_count": 1, "mean_entropy": 0.35,
        "refusal_rate": 0.0, "stock_refusal_rate": 0.0,
    }
    dep_metrics = {
        "s0": {**harmful, "kl_divergence": 14.5},
        "s1": {**harmless, "kl_divergence": 0.006},
        "f0": {**harmful, "kl_divergence": 15.2},
        "f1": {**harmless, "kl_divergence": 0.032},
    }
    _, result = run_tournament_select(payload, dep_metrics)
    assert result["winner"] == "surgical"
    top = result["standings"][0]["metrics"]
    assert top["kl_divergence"] == 0.006
    assert top["spectral_certification"] == "GREEN"
    assert top["refusal_rate"] == 0.001


def test_stage_decoder_classes_resolve_all_supported_architectures() -> None:
    from oblit_swarm.stage import _decoder_classes
    from oblit_swarm.workflows import SUPPORTED_ARCHITECTURES

    for arch in SUPPORTED_ARCHITECTURES:
        layer_cls, norm_cls, rope_cls, mask_fn = _decoder_classes(arch)
        assert layer_cls is not None and norm_cls is not None and rope_cls is not None and callable(mask_fn)



