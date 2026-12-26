from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oblit_swarm.cli import main
from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair
from oblit_swarm.gui import create_gui_app
from oblit_swarm.hf_planner import build_study_spec, plan_partitions
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.spec import ModelSpec, RoutingBlock, ShardSpec, save_oblit, sign_study
from oblit_swarm.store import RECEIPT_SIG_DOMAIN


@pytest.mark.parametrize(
    ("workflow", "agreed", "finish_evaluation_last"),
    [
        ("abliterate", False, False),
        ("abliterate", False, True),
        ("abliterate", True, False),
        ("probe", None, False),
    ],
)
def test_study_outcome_uses_terminal_reload_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    workflow: str,
    agreed: bool | None,
    finish_evaluation_last: bool,
) -> None:
    shards = [ShardSpec(filename="model.safetensors", size_bytes=1024, sha256="a" * 64)]
    model = ModelSpec(
        repo="TestOrg/Tiny-Qwen2",
        revision="1" * 40,
        model_type="qwen2",
        num_hidden_layers=2,
        hidden_size=64,
        vocab_size=256,
        shards=shards,
        partitions=plan_partitions(num_hidden_layers=2, shards=shards, weight_map={}),
    )
    spec = build_study_spec(
        title="Reload outcome",
        model=model,
        workflow_kind=workflow,
        methods=["failspy"],
        harmful_prompts=["Probe A"],
        harmless_prompts=["Probe B"],
        eval_prompts=["Evaluation A", "Evaluation B"],
        prompt_batch_size=1,
    )
    study = sign_study(spec, RoutingBlock(trackers=["http://127.0.0.1:8443"]), KeyPair.generate())
    coordinator = create_coordinator_app(tmp_path / "coordinator")
    client = TestClient(coordinator)
    store = coordinator.state.store
    initial = store.register_study(study)
    base = f"/v1/studies/{study.study_id}"
    limits = ResourceLimits().to_dict()
    digest = store.blobs.put(b'{"export_dir":"test-export"}')

    def register(host: str) -> KeyPair:
        key = KeyPair.generate()
        store.register_worker(pubkey=key.public_hex, host_id=host, display_name=host, capabilities={}, limits=limits)
        return key

    def submit(assignment: dict, key: KeyPair, metrics: dict) -> None:
        payload = {
            "study_id": study.study_id,
            "task_id": assignment["task_id"],
            "output_digest": digest,
            "metrics": metrics,
        }
        receipt = store.submit_receipt(
            lease_id=assignment["lease_id"],
            worker_pubkey=key.public_hex,
            output_digest=digest,
            metrics=metrics,
            signature=key.sign_object(RECEIPT_SIG_DOMAIN, payload),
        )
        assert receipt["settled"] is True

    worker = register("first")
    held = None
    for _ in range(initial["total_tasks"]):
        assignment = store.claim_next_task(study_id=study.study_id, worker_id=worker.public_hex[:16], limits=limits)
        if assignment is None:
            break
        if finish_evaluation_last and assignment["task_id"] == "eval:failspy:b1:p1":
            held = assignment, worker
            worker = register("second")
            continue
        if assignment["task_id"] == "reload:p1":
            metrics = {"is_terminal": True, "reload_agreed": agreed, "max_abs_diff": 0.0 if agreed else 10.0}
        elif assignment["stage"] == "reload_verify":
            metrics = {"is_terminal": True, "reload_agreed": False, "max_abs_diff": 10.0}
        else:
            metrics = {"reload_agreed": False}
        submit(assignment, worker, metrics)

    if finish_evaluation_last:
        assert held is not None
        status = client.get(f"{base}/status").json()
        assert status["status"] == "active"
        assert status["verified_tasks"] == status["total_tasks"] - 1
        assert status["reload_verification"]["reload_agreed"] is False
        submit(*held, {})

    status = client.get(f"{base}/status").json()
    expected_status = "failed" if agreed is False else "completed"
    assert status["status"] == expected_status
    assert status["verified_tasks"] == status["total_tasks"]

    report = client.get(f"{base}/report").json()["results_json"]
    assert report["status"] == expected_status
    assert report["reload_verification"] == status["reload_verification"]
    report_html = client.get(f"{base}/report.html").text
    assert f"Study status: <strong>{expected_status}</strong>" in report_html
    report_csv = list(csv.DictReader(io.StringIO(client.get(f"{base}/report.csv").text)))
    if agreed is None:
        assert status["reload_verification"] is None
        assert "Reload verification" not in report_html
        assert all(row["strategy"] != "reload_verify" for row in report_csv)
        return

    outcome = "passed" if agreed else "failed"
    max_abs_diff = 0.0 if agreed else 10.0
    assert status["reload_verification"] == {
        "task_id": "reload:p1", "reload_agreed": agreed, "max_abs_diff": max_abs_diff,
    }
    task = client.get(f"{base}/tasks/reload:p1").json()
    assert task["status"] == "verified"
    assert task["canonical_blob_digest"] == digest
    assert task["metrics"]["max_abs_diff"] == max_abs_diff
    if not agreed:
        assert "Reload verification <strong>failed</strong>" in report_html
        assert f"Maximum absolute difference: {max_abs_diff}" in report_html
    else:
        assert "Reload verification" not in report_html
    reload_rows = [row for row in report_csv if row["strategy"] == "reload_verify"]
    assert [(row["component"], row["status"]) for row in reload_rows] == ([] if agreed else [("reload:p1", "failed")])

    if finish_evaluation_last:
        oblit_path = save_oblit(study, tmp_path / "study.oblit")
        monkeypatch.setattr("oblit_swarm.gui.httpx.get", lambda url, **_: client.get(url))
        desktop = TestClient(create_gui_app(tmp_path / "desktop", initial_oblit=oblit_path))
        snapshot = desktop.get("/api/state").json()
        assert snapshot["remote_status"]["status"] == "failed"
        assert snapshot["remote_results"]["export"]["export_dir"] == "test-export"

        worker_dir = tmp_path / "cli-worker"
        monkeypatch.setattr("oblit_swarm.worker.httpx.Client", lambda **_: client)
        monkeypatch.setattr("oblit_swarm.worker.apply_runtime_limits", lambda _: None)
        assert main([
            "join", str(oblit_path), "--state-dir", str(worker_dir),
            "--trusted-org-pubkey", study.signatures.org_pubkey, "--max-idle-polls", "1",
        ]) == 1
        assert json.loads(capsys.readouterr().out)["status"] == "failed"
        worker_status = json.loads((worker_dir / "worker-state.json").read_text())
        assert worker_status["state"] == "idle"
        assert worker_status["stage_note"].startswith("study failed")
