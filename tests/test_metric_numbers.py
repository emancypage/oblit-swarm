"""The coordinator refuses receipt metrics that later code cannot calculate with."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.spec import RoutingBlock, sign_study
from oblit_swarm.store import RECEIPT_SIG_DOMAIN
from test_e2e_swarm import _build_sharded_qwen2_model


def test_bad_metric_number_is_refused_and_the_task_can_still_settle(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "model")
    model = resolve_local_model(model_dir, repo_name="example/Metric-Test", target_vram_mb=512)
    spec = build_study_spec(title="Metric Test", model=model, workflow_kind="study_preset", witness_count=1)
    study = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), KeyPair.generate())

    client = TestClient(create_coordinator_app(tmp_path / "coord"))
    store = client.app.state.store
    store.register_study(study)
    limits = ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5).to_dict()
    digest = store.blobs.put(b"output")

    def claim(host: str):
        key = KeyPair.generate()
        worker_id = store.register_worker(pubkey=key.public_hex, host_id=host, display_name=host, capabilities={}, limits={})["worker_id"]
        return key, store.claim_next_task(study_id=study.study_id, worker_id=worker_id, limits=limits)

    def submit(key: KeyPair, task: dict, metrics: dict):
        signed = {"study_id": study.study_id, "task_id": task["task_id"], "output_digest": digest, "metrics": metrics}
        body = {"worker_pubkey": key.public_hex, "output_digest": digest, "metrics": metrics}
        body["signature"] = key.sign_object(RECEIPT_SIG_DOMAIN, signed)
        return client.post(f"/v1/leases/{task['lease_id']}/submit", json=body)

    key, task = claim("h1")
    for value in ("12.5", None, [12.5], True, 10**400, 1.7e308, 5e-324):
        reply = submit(key, task, {"perplexity": value})
        assert reply.status_code == 400, value
        assert "perplexity" in reply.json()["detail"]
    store.release_lease(task["lease_id"])

    key, again = claim("h2")
    assert again["task_id"] == task["task_id"]
    reply = submit(key, again, {"perplexity": 12.5, "kl_divergence": 0.0, "refusal_reduction": -0.25, "degenerate_count": 0})
    assert reply.status_code == 200
    assert reply.json()["settled"]
