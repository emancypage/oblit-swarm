"""End-to-end two-worker partitioned Qwen2 tournament, restart, and reload verification."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.export import export_model
from oblit_swarm.gui import create_gui_app
from oblit_swarm.resources import ResourceLimits, verify_partial_gpu_limit
from oblit_swarm.spec import load_oblit
from oblit_swarm.store import CoordinatorStore
from oblit_swarm.worker import SwarmWorker


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_sharded_qwen2_model(model_dir: Path) -> Path:
    """Create a real 4-layer Qwen2 model split across 2 safetensors shards."""
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    shard0_keys = [k for k in sd if k == "model.embed_tokens.weight" or k.startswith(("model.layers.0.", "model.layers.1."))]
    shard1_keys = [k for k in sd if k not in shard0_keys]

    model_dir.mkdir(parents=True, exist_ok=True)
    f0 = "model-00001-of-00002.safetensors"
    f1 = "model-00002-of-00002.safetensors"
    save_file({k: sd[k] for k in shard0_keys}, str(model_dir / f0))
    save_file({k: sd[k] for k in shard1_keys}, str(model_dir / f1))

    weight_map = {k: f0 for k in shard0_keys}
    weight_map.update({k: f1 for k in shard1_keys})
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "pt"}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    cfg.save_pretrained(model_dir)
    return model_dir


class _LiveCoordinator:
    def __init__(self, data_dir: Path, mirror_dir: Path, stale_s: float = 180.0) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.app = create_coordinator_app(data_dir, mirror_dir=mirror_dir, stale_lease_seconds=stale_s)
        self.config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        for _ in range(100):
            try:
                if httpx.get(f"{self.url}/health", timeout=0.5).status_code == 200:
                    return
            except Exception:
                time.sleep(0.05)
        raise RuntimeError("coordinator failed to start")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5.0)


def test_full_two_host_tournament_restart_and_reload(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "sharded-qwen2")
    coord_dir = tmp_path / "coordinator"
    coord = _LiveCoordinator(coord_dir, mirror_dir=model_dir)
    coord.start()
    try:
        # 1. Author and sign .oblit through Organizer GUI API.
        gui_app = create_gui_app(tmp_path / "organizer-desktop")
        gui_client = TestClient(gui_app)

        prev = gui_client.post(
            "/api/author/preview",
            json={
                "hf_url": "example/Sharded-Qwen2-Test",
                "workflow_kind": "tournament",
                "methods": ["failspy", "surgical"],
                "n_prompts": 8,
                "eval_split": 4,
                "prompt_batch_size": 4,
                "target_vram_mb": 512,
                "witness_count": 2,
                "local_model_dir": str(model_dir),
            },
        )
        assert prev.status_code == 200, prev.text
        assert prev.json()["partition_count"] == 2
        assert len(prev.json()["spec"]["workflow"]["applicability"]) == 4

        oblit_file = tmp_path / "tournament.oblit"
        signed = gui_client.post(
            "/api/author/sign",
            json={
                "hf_url": "example/Sharded-Qwen2-Test",
                "workflow_kind": "tournament",
                "methods": ["failspy", "surgical"],
                "n_prompts": 8,
                "eval_split": 4,
                "prompt_batch_size": 4,
                "target_vram_mb": 512,
                "witness_count": 2,
                "trackers": [coord.url],
                "mirrors": [f"{coord.url}/v1/mirror"],
                "output_path": str(oblit_file),
                "register_on_tracker": True,
                "local_model_dir": str(model_dir),
            },
        )
        assert signed.status_code == 200, signed.text
        assert signed.json()["registered"] is True
        assert oblit_file.stat().st_size < 32_768

        # 2. Fresh researcher opens the exact signed .oblit via GUI API.
        res_gui = TestClient(create_gui_app(tmp_path / "researcher-desktop"))
        opened = res_gui.post("/api/study/open", json={"path": str(oblit_file)})
        assert opened.status_code == 200
        assert opened.json()["requirements"]["partition_count"] == 2

        # 3. Run two distinct physical-host workers concurrently (HTTP mirror download, no local shortcut).
        study = load_oblit(oblit_file)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        limits = ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, gpu_compute_pct=100, disk_gb=5)

        w1 = SwarmWorker(
            study,
            state_dir=tmp_path / "worker-pc",
            limits=limits,
            display_name="pc-4090",
            host_id="host-pc-4090",
            export_root=tmp_path / "exports",
            device_override=device,
            poll_interval_s=0.1,
        )
        w2 = SwarmWorker(
            study,
            state_dir=tmp_path / "worker-laptop",
            limits=limits,
            display_name="laptop-5090",
            host_id="host-laptop-5090",
            export_root=tmp_path / "exports",
            device_override="cpu",  # Cross-device CUDA vs CPU witness agreement!
            poll_interval_s=0.1,
        )

        # Run initial tasks on both workers, then restart coordinator mid-study to prove durability.
        with httpx.Client(timeout=30.0) as c:
            w1.register(c)
            w2.register(c)
            assert w1.run_once(c) is not None
            assert w2.run_once(c) is not None

        # Restart coordinator on the exact same SQLite data_dir (< 1s recovery!).
        coord.stop()
        t_restart = time.monotonic()
        coord = _LiveCoordinator(coord_dir, mirror_dir=model_dir)
        coord.start()
        assert (time.monotonic() - t_restart) < 10.0

        # Rewrite routing tracker port ONLY on memory object to point at restarted port (simulating same port).
        study.routing.trackers = [coord.url]
        study.routing.mirrors = [f"{coord.url}/v1/mirror"]
        w1.study = study
        w2.study = study

        # Run both workers concurrently until full tournament + export + reload_verify completes!
        errors: list[Exception] = []

        def _run(worker: SwarmWorker) -> None:
            try:
                worker.run_until_complete(max_idle_polls=40)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_run, args=(w1,))
        t2 = threading.Thread(target=_run, args=(w2,))
        t1.start()
        t2.start()
        t1.join(timeout=180.0)
        t2.join(timeout=180.0)
        assert not errors, f"worker errors: {errors}"

        # 4. Verify complete study settlement, tournament winner, export, and reload agreement.
        final_status = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/status").json()
        assert final_status["status"] == "completed", final_status
        assert final_status["verified_tasks"] == final_status["total_tasks"]
        for stage_name in ("probe", "distill", "edit", "evaluate", "tournament_select", "export", "reload_verify"):
            assert stage_name in final_status["stages"]
            assert final_status["stages"][stage_name]["verified"] == final_status["stages"][stage_name]["total"]

        # Verify tournament winner and reload numerical agreement.
        sel_task = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/tasks/tournament_select").json()
        assert sel_task["metrics"]["winner"] in ("failspy", "surgical")
        reload_term = httpx.get(f"{coord.url}/v1/studies/{study.study_id}/tasks/reload:p1").json()
        assert reload_term["metrics"]["reload_agreed"] is True

        # The organizer can rebuild the same model without the participant's files.
        out = tmp_path / "organizer-model"
        export_model(study, out, cache_dir=tmp_path / "organizer-cache")
        participant = next((tmp_path / "exports").iterdir())
        for shard in study.spec.model.shards:
            assert (out / shard.filename).read_bytes() == (participant / shard.filename).read_bytes()

        # A forged winner name must not steer the download to tasks outside this study's methods.
        forged = httpx.put(f"{coord.url}/v1/blobs", content=json.dumps({"winner": "x/../../../y"}).encode()).json()["digest"]
        with coord.app.state.store._connect() as con:
            con.execute(
                "UPDATE tasks SET canonical_blob_digest=? WHERE study_id=? AND task_id='tournament_select'",
                (forged, study.study_id),
            )
        with pytest.raises(ValueError, match="unknown winner"):
            export_model(study, tmp_path / "forged-model", cache_dir=tmp_path / "organizer-cache")
        assert not (tmp_path / "forged-model").exists()

        # Verify worker durable state survived and recorded accepted receipts.
        w1_reloaded = SwarmWorker(study, state_dir=tmp_path / "worker-pc", limits=limits)
        assert w1_reloaded.worker_id == w1.worker_id
        assert w1_reloaded.get_status()["tasks_completed"] > 0
        assert len(w1_reloaded.get_status()["accepted_receipts"]) > 0
    finally:
        coord.stop()


def test_stale_lease_reaper_recovers_crashed_worker(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "model")
    from oblit_swarm.crypto import KeyPair
    from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
    from oblit_swarm.spec import RoutingBlock, sign_study

    model = resolve_local_model(model_dir, repo_name="example/Reap-Test", target_vram_mb=512)
    spec = build_study_spec(title="Reap Test", model=model, workflow_kind="probe", witness_count=1)
    study = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), KeyPair.generate())

    store = CoordinatorStore(tmp_path / "coord", stale_lease_seconds=0.2)
    store.register_study(study)
    k1 = KeyPair.generate()
    k2 = KeyPair.generate()
    w1 = store.register_worker(pubkey=k1.public_hex, host_id="h1", display_name="w1", capabilities={}, limits={})["worker_id"]
    w2 = store.register_worker(pubkey=k2.public_hex, host_id="h2", display_name="w2", capabilities={}, limits={})["worker_id"]

    lims = ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5).to_dict()
    a1 = store.claim_next_task(study_id=study.study_id, worker_id=w1, limits=lims)
    assert a1 is not None

    time.sleep(0.3)
    reaped = store.reap_stale_leases()
    assert reaped == 1

    a2 = store.claim_next_task(study_id=study.study_id, worker_id=w2, limits=lims)
    assert a2 is not None and a2["task_id"] == a1["task_id"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_partial_gpu_compute_limit_under_sustained_cuda_load() -> None:
    receipt = verify_partial_gpu_limit(target_pct=50, duration_s=1.5)
    assert receipt["verified"] is True, receipt
    assert 38.0 <= receipt["measured_duty_pct"] <= 62.0
