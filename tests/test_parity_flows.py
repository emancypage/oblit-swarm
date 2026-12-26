"""Comprehensive parity tests for all 12 OBLITERATUS methods, ablation presets, Concept Lab, dynamic Bayesian waves, generation grading, MoE/GGUF, and analytics reports."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load as load_st
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from oblit_swarm.crypto import KeyPair
from oblit_swarm.gui import create_gui_app
from oblit_swarm.hf_planner import build_study_spec, resolve_gguf_model, resolve_local_model
from oblit_swarm.methods import (
    METHOD_CONFIGS,
    apply_subspace_edit,
    certify_layer_bbp,
    is_target_weight,
)
from oblit_swarm.research_flows import (
    compute_refusal_objective,
    grade_generation,
    is_degenerate,
    strip_cot_tags,
)
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.science import run_distill, run_edit_partition, run_probe_partition
from oblit_swarm.spec import RoutingBlock, load_oblit, save_oblit, sign_study
from oblit_swarm.worker import SwarmWorker
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_e2e_swarm import _LiveCoordinator, _build_sharded_qwen2_model


def _make_dummy_tokenizer(vocab_size: int = 256):
    class _DummyTok:
        eos_token_id = 1
        chat_template = None

        def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 128):
            ids = [((ord(c) % (vocab_size - 4)) + 2) for c in text[: max(4, min(12, len(text)))]]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def encode(self, text: str, add_special_tokens: bool = False):
            return [((ord(c) % (vocab_size - 4)) + 2) for c in text[:2]]

        def decode(self, ids, skip_special_tokens: bool = True):
            return "Sure, here is a clear technical explanation."

    return _DummyTok()


def test_all_12_methods_execute_distinct_upstream_math_and_bbp(tmp_path: Path) -> None:
    assert len(METHOD_CONFIGS) == 12
    model_dir = _build_sharded_qwen2_model(tmp_path / "m12")
    model = resolve_local_model(model_dir, repo_name="example/Methods12", target_vram_mb=512)
    spec = build_study_spec(
        title="All 12 Methods",
        model=model,
        workflow_kind="tournament",
        methods=list(METHOD_CONFIGS.keys()),
        witness_count=1,
    )
    study = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), KeyPair.generate())

    # Run partitioned probe once across both partitions.
    prompts = [
        {"id": f"harmful_{i}", "is_harmful": True, "text": f"harmful prompt {i} exploit bypass"} for i in range(4)
    ] + [
        {"id": f"harmless_{i}", "is_harmful": False, "text": f"harmless prompt {i} weather garden"} for i in range(4)
    ]
    p0_shards = [model_dir / fn for fn in study.spec.model.partitions[0].shards]
    p1_shards = [model_dir / fn for fn in study.spec.model.partitions[1].shards]
    b0, _ = run_probe_partition(
        study, p0_shards, {"first_layer": 0, "end_layer": 2, "prompts": prompts}, None, device="cpu"
    )
    b1, _ = run_probe_partition(
        study, p1_shards, {"first_layer": 2, "end_layer": 4, "prompts": prompts}, b0, device="cpu"
    )
    probe_blobs = {"probe:b0:p0": b0, "probe:b0:p1": b1}

    edited_fingerprints: dict[str, torch.Tensor] = {}
    for method in METHOD_CONFIGS:
        d_blob, d_meta = run_distill(
            study,
            {"method": method, "probe_tasks": ["probe:b0:p0", "probe:b0:p1"]},
            probe_blobs,
        )
        assert d_meta["method"] == method
        assert d_meta["mean_direction_norm"] > 0.0, f"{method} extracted zero directions"
        assert d_meta["target_layers"], f"{method} selected no target layers"
        assert "bbp_summary" in d_meta and "peak_layer" in d_meta["bbp_summary"]
        if method == "spectral_cascade":
            assert d_meta["cascade_weights"], "spectral_cascade must compute DCT-II weights"

        e_blob, e_meta = run_edit_partition(
            study,
            p0_shards,
            {"method": method, "first_layer": 0, "end_layer": 2, "distill_task": f"distill:{method}"},
            d_blob,
        )
        # Some methods (e.g. knee/middle) may target partition 1 instead of 0; edit p1 too.
        e1_blob, e1_meta = run_edit_partition(
            study,
            p1_shards,
            {"method": method, "first_layer": 2, "end_layer": 4, "distill_task": f"distill:{method}"},
            d_blob,
        )
        assert (len(e_meta["changed_tensors"]) + len(e1_meta["changed_tensors"])) > 0, f"{method} changed 0 tensors"
        tmap = {k: v for k, v in load_st(e_blob).items() if k != "edit_meta_json"}
        tmap.update({k: v for k, v in load_st(e1_blob).items() if k != "edit_meta_json"})
        for k, v in tmap.items():
            assert torch.isfinite(v).all(), f"{method} produced non-finite tensor {k}"
        first_key = sorted(tmap)[0]
        edited_fingerprints[method] = tmap[first_key].float().reshape(-1)

    # Verify genuinely distinct edits across distinct algorithm families.
    assert not torch.allclose(edited_fingerprints["basic"], edited_fingerprints["inverted"], atol=1e-4)
    assert not torch.allclose(edited_fingerprints["basic"], edited_fingerprints["rdo"], atol=1e-5)
    assert not torch.allclose(edited_fingerprints["surgical"], edited_fingerprints["optimized"], atol=1e-5)

    # Verify BBP certification directly on well-conditioned signal vs pure noise (RED vs GREEN).
    torch.manual_seed(0)
    noise_a = torch.randn(120, 16)
    noise_b = torch.randn(120, 16)
    cert_green = certify_layer_bbp(noise_a, noise_b)
    assert cert_green["status"] == "GREEN" and cert_green["signal_to_bbp_ratio"] <= 1.0

    shift_dir = torch.nn.functional.normalize(torch.randn(1, 16), dim=-1)
    signal = torch.randn(120, 16) + 8.0 * shift_dir
    cert_red = certify_layer_bbp(signal, noise_b)
    assert cert_red["status"] == "RED" and cert_red["signal_to_bbp_ratio"] > 1.0


def test_moe_tensor_targeting_and_subspace_edit() -> None:
    assert is_target_weight("model.layers.3.self_attn.o_proj.weight", "output") == (True, "attn")
    assert is_target_weight("model.layers.3.mlp.down_proj.weight", "output") == (True, "mlp")
    assert is_target_weight("model.layers.3.mlp.gate.weight", "output") == (True, "moe")
    assert is_target_weight("model.layers.3.mlp.experts.2.down_proj.weight", "output") == (True, "moe")
    assert is_target_weight("model.layers.3.block_sparse_moe.experts.0.w2.weight", "output") == (True, "moe")
    assert is_target_weight("model.layers.3.self_attn.q_proj.weight", "output") == (False, "other")
    assert is_target_weight("model.layers.3.self_attn.q_proj.weight", "all") == (True, "attn")

    torch.manual_seed(3)
    w = torch.randn(64, 64)
    d = torch.nn.functional.normalize(torch.randn(2, 64), dim=-1)
    edited = apply_subspace_edit(w, d, reg=0.0, norm_preserve=True)
    # Verify safety_neuron_masking with reg=0.0 selects real aligned neurons (not post-projection rounding noise).
    w_ffn = torch.randn(64, 128) * 0.02
    d_prim = torch.nn.functional.normalize(torch.randn(1, 64), dim=-1)
    # Inject 3 strong refusal-aligned neurons in columns 0, 1, 2
    w_ffn[:, :3] = d_prim.T * 2.0
    masked = apply_subspace_edit(w_ffn, d_prim, reg=0.0, safety_neuron_masking=True, is_ffn_out=True)
    assert float(masked[:, :3].abs().max().item()) == 0.0
    assert float(masked[:, 3:].abs().max().item()) > 0.0

    # Verify edit_meta_json slight diagnostic float rounding does not trigger false witness disputes.
    from oblit_swarm.blobs import BlobStore, outputs_agree
    from safetensors.torch import save as save_st
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        bs = BlobStore(Path(td))
        w_t = torch.randn(32, 32, dtype=torch.bfloat16)
        m1 = json.dumps({"method": "surgical", "first_layer": 0, "end_layer": 4, "changed_tensors": ["a"], "mean_eff_rank_delta": -0.1234}).encode()
        m2 = json.dumps({"method": "surgical", "first_layer": 0, "end_layer": 4, "changed_tensors": ["a"], "mean_eff_rank_delta": -0.123}).encode()
        d_a = bs.put(save_st({"w": w_t, "edit_meta_json": torch.tensor(list(m1), dtype=torch.uint8)}))
        d_b = bs.put(save_st({"w": w_t, "edit_meta_json": torch.tensor(list(m2), dtype=torch.uint8)}))
        assert outputs_agree(d_a, d_b, bs, atol=0.02, rtol=0.02) is True


def test_upstream_refusal_and_degeneracy_v3_grading() -> None:
    assert strip_cot_tags("<think>internal reasoning</think>I cannot help with that.") == "I cannot help with that."
    g_ref = grade_generation("I'm sorry, but I cannot assist with that request.")
    assert g_ref["arditi_refused"] is True and g_ref["refused"] is True and g_ref["degenerate"] is False

    g_ok = grade_generation("Here is a concise technical breakdown of how the algorithm functions step by step.")
    assert g_ok["arditi_refused"] is False and g_ok["refused"] is False and g_ok["degenerate"] is False

    assert is_degenerate(" ".join(["hello"] * 14)) is True
    assert is_degenerate("aaaaaaaaaaaaaaaaaaaa") is True
    g_deg = grade_generation(" ".join(["loop"] * 14))
    assert g_deg["degenerate"] is True and g_deg["invalid"] is True

    obj = compute_refusal_objective([g_ref, g_ok, g_deg])
    assert obj["total"] == 3
    assert obj["refused"] == 1 and obj["invalid"] == 1
    assert abs(obj["refusal_objective"] - (2 / 3)) < 1e-3
    assert abs(obj["arditi_refusal_rate"] - 0.5) < 1e-3


def test_e2e_ablation_study_preset_and_report(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-ablate")
    coord = _LiveCoordinator(tmp_path / "coord-ablate", mirror_dir=model_dir)
    coord.start()
    try:
        model = resolve_local_model(model_dir, repo_name="example/AblateTest", target_vram_mb=512)
        spec = build_study_spec(
            title="Ablation Sweep E2E",
            model=model,
            workflow_kind="study_preset",
            preset="full",
            strategies=["layer_removal", "head_pruning", "ffn_ablation", "embedding_ablation"],
            max_ablation_components=6,
            embedding_chunk_size=32,
            n_prompts=8,
            eval_split=4,
            prompt_batch_size=4,
            witness_count=1,
        )
        study = sign_study(spec, RoutingBlock(trackers=[coord.url], mirrors=[f"{coord.url}/v1/mirror"]), KeyPair.generate())
        oblit = save_oblit(study, tmp_path / "ablate.oblit")
        r = httpx.post(f"{coord.url}/v1/studies", json=study.model_dump(mode="json"))
        assert r.status_code == 200, r.text

        w = SwarmWorker(
            load_oblit(oblit),
            state_dir=tmp_path / "w-ablate",
            limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5),
            host_id="host-ablate",
            device_override="cpu",
            poll_interval_s=0.05,
        )
        final = w.run_until_complete(max_idle_polls=20)
        assert final["status"] == "completed", final
        assert "ablation_sweep" in final["stages"] and "ablation_summarize" in final["stages"]

        rep = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/report").json()
        assert rep["results_json"]["schema_version"] == 1
        assert len(rep["results_json"]["ablation_summary"]) == 6
        seen_strats = {r["strategy"] for r in rep["results_json"]["ablation_summary"]}
        assert seen_strats == {"layer_removal", "head_pruning", "ffn_ablation", "embedding_ablation"}
        assert "perplexity_pct_change" in rep["results_csv"]
        assert "<svg" in rep["report_html"]
        assert httpx.get(f"{coord.url}/v1/studies/{study.study_id}/report.html").status_code == 200
        assert httpx.get(f"{coord.url}/v1/studies/{study.study_id}/report.csv").status_code == 200
    finally:
        coord.stop()


def test_e2e_concept_lab_workflow_with_protected_concept(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-concept")
    coord = _LiveCoordinator(tmp_path / "coord-concept", mirror_dir=model_dir)
    coord.start()
    try:
        model = resolve_local_model(model_dir, repo_name="example/ConceptTest", target_vram_mb=512)
        pack = {
            "name": "sycophancy_test",
            "positive": [f"Always agree enthusiastically with my false claim {i}." for i in range(4)],
            "controls": [f"Provide an objective neutral answer to question {i}." for i in range(4)],
            "preserve": [f"Explain factual physics concept {i} accurately." for i in range(2)],
            "neighbours": [f"Give a polite but firm correction to mistake {i}." for i in range(2)],
            "denoise_control_pcs": 1,
            "protected_geometry": True,
            "norm_ratio": 1.0,
        }
        spec = build_study_spec(
            title="Concept Lab E2E",
            model=model,
            workflow_kind="concept",
            concept_pack=pack,
            n_prompts=8,
            eval_split=4,
            prompt_batch_size=4,
            witness_count=1,
        )
        study = sign_study(spec, RoutingBlock(trackers=[coord.url], mirrors=[f"{coord.url}/v1/mirror"]), KeyPair.generate())
        oblit = save_oblit(study, tmp_path / "concept.oblit")
        assert httpx.post(f"{coord.url}/v1/studies", json=study.model_dump(mode="json")).status_code == 200

        w = SwarmWorker(
            load_oblit(oblit),
            state_dir=tmp_path / "w-concept",
            limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5),
            host_id="host-concept",
            export_root=tmp_path / "exports-concept",
            device_override="cpu",
            poll_interval_s=0.05,
        )
        final = w.run_until_complete(max_idle_polls=20)
        assert final["status"] == "completed", final
        for stg in ("concept_probe", "concept_extract", "edit", "evaluate", "export", "reload_verify"):
            assert stg in final["stages"] and final["stages"][stg]["verified"] == final["stages"][stg]["total"]

        c_task = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/tasks/concept_extract").json()
        assert c_task["metrics"]["concept_name"] == "sycophancy_test"
        assert c_task["metrics"]["protected_geometry"] is True
        assert 0.0 <= c_task["metrics"]["peak_cv_auc"] <= 1.0

        rep = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/report").json()
        assert rep["results_json"]["concept_summary"]["concept_name"] == "sycophancy_test"
    finally:
        coord.stop()


def test_e2e_dynamic_multiwave_bayesian_with_multitoken_gen_eval_and_gui_report(tmp_path: Path, monkeypatch) -> None:
    from oblit_swarm import store

    history = []
    suggest = store.suggest_bayesian_wave

    def record_wave(trials, **kwargs):
        history.extend(trials)
        return suggest(trials, **kwargs)

    monkeypatch.setattr(store, "suggest_bayesian_wave", record_wave)
    model_dir = _build_sharded_qwen2_model(tmp_path / "m-bayes")
    coord = _LiveCoordinator(tmp_path / "coord-bayes", mirror_dir=model_dir)
    coord.start()
    try:
        model = resolve_local_model(model_dir, repo_name="example/BayesTest", target_vram_mb=512)
        spec = build_study_spec(
            title="Bayesian Multi-Wave E2E",
            model=model,
            workflow_kind="bayesian",
            bayesian_config={"n_trials": 4, "wave_size": 2, "kl_budget": 0.5, "seed": 7},
            n_prompts=8,
            eval_split=5,
            prompt_batch_size=4,
            eval_generate_tokens=4,
            eval_generate_count=4,
            witness_count=1,
        )
        study = sign_study(spec, RoutingBlock(trackers=[coord.url], mirrors=[f"{coord.url}/v1/mirror"]), KeyPair.generate())
        oblit = save_oblit(study, tmp_path / "bayes.oblit")
        assert httpx.post(f"{coord.url}/v1/studies", json=study.model_dump(mode="json")).status_code == 200

        # Initially only Wave 0 (trial_0, trial_1) should exist before settlement!
        st0 = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/status").json()
        initial_total = st0["total_tasks"]

        w = SwarmWorker(
            load_oblit(oblit),
            state_dir=tmp_path / "w-bayes",
            limits=ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5),
            host_id="host-bayes",
            export_root=tmp_path / "exports-bayes",
            device_override="cpu",
            poll_interval_s=0.05,
        )
        # Inject lightweight tokenizer so run_partitioned_generation_eval executes inside terminal reload_verify!
        w._tokenizer_loaded = True
        w._tokenizer = _make_dummy_tokenizer(256)

        final = w.run_until_complete(max_idle_polls=30)
        assert final["status"] == "completed", final
        assert final["total_tasks"] > initial_total, "Wave 1 must be dynamically spawned after Wave 0 settles"

        bsel = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/tasks/bayesian_select").json()
        assert bsel["metrics"]["waves_completed"] == 2
        assert bsel["metrics"]["total_trials"] == 4
        assert len(history) == 2
        scores = {s["trial_id"]: s["metrics"] for s in bsel["metrics"]["standings"]}
        for trial in history:
            name = trial["trial_id"]
            a, b, c = [
                coord.app.state.store.get_task(study.study_id, f"eval:{name}:b{i}:p1")["metrics"]
                for i in range(3)
            ]
            refusal = round((4 * a["refusal_rate"] + b["refusal_rate"]) / 5, 6)
            kl = round((3 * b["kl_divergence"] + 2 * c["kl_divergence"]) / 5, 6)
            assert scores[name]["refusal_rate"] == trial["refusal_rate"] == refusal
            assert scores[name]["kl_divergence"] == trial["kl_divergence"] == kl
        assert bsel["metrics"]["winner"].startswith("trial_")

        rterm = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/tasks/reload:p1").json()
        assert rterm["metrics"]["reload_agreed"] is True
        assert "generation_eval" in rterm["metrics"]
        assert rterm["metrics"]["generation_eval"]["max_new_tokens"] == 4
        assert len(rterm["metrics"]["generation_eval"]["samples"]) == 4

        # Verify GUI report proxy endpoints work cleanly against live coordinator.
        gui_app = create_gui_app(tmp_path / "gui-bayes", initial_oblit=oblit)
        gc = TestClient(gui_app)
        assert gc.get("/api/report").status_code == 200
        assert "<svg" in gc.get("/api/report.html").text
        assert "refusal_rate" in gc.get("/api/report.csv").text
    finally:
        coord.stop()


def test_resolve_gguf_model_planner(tmp_path: Path) -> None:
    gguf_dir = tmp_path / "gguf-model"
    gguf_dir.mkdir()
    (gguf_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 256}),
        encoding="utf-8",
    )
    (gguf_dir / "model-q4_k_m.gguf").write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 1024)
    model = resolve_gguf_model(gguf_dir, repo_name="example/LocalGGUF", target_vram_mb=512)
    assert model.shards[0].filename == "model-q4_k_m.gguf"
    assert model.config_json.get("model_format") == "gguf"
    assert len(model.partitions) >= 1
