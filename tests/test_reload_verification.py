from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load, save

from oblit_swarm import science
from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.spec import RoutingBlock, sign_study
from oblit_swarm.worker import SwarmWorker

from test_e2e_swarm import _build_sharded_qwen2_model
from test_spec_and_workflows import _sample_model_spec


def test_terminal_reload_waits_for_first_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "model")
    model = resolve_local_model(model_dir, repo_name="example/Reload", target_vram_mb=512)
    spec = build_study_spec(
        title="Reload wait",
        model=model,
        workflow_kind="abliterate",
        n_prompts=8,
        eval_split=4,
        prompt_batch_size=2,
    )
    tracker = "http://127.0.0.1"
    study = sign_study(spec, RoutingBlock(trackers=[tracker]), KeyPair.generate())
    app = create_coordinator_app(tmp_path / "coordinator")
    limits = ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5)
    workers = [
        SwarmWorker(
            study,
            state_dir=tmp_path / host,
            limits=limits,
            host_id=host,
            local_source_dir=model_dir,
            export_root=tmp_path / "exports",
            device_override="cpu",
        )
        for host in ("evaluator", "reloader")
    ]
    evaluator, reloader = workers
    execute = evaluator._execute_assignment
    tasks_url = f"{tracker}/v1/studies/{study.study_id}/tasks"
    reference_task = "eval:failspy:b0:p1"

    def drain_ready_tasks(worker, client):
        for _ in range(50):
            if worker.run_once(client) is None:
                return
        pytest.fail("worker did not run out of ready tasks")

    def delay_reference(client, assignment, progress_cb):
        if assignment["task_id"] == "reload:p1":
            assert assignment["dependency_outputs"].keys() == {"export", "reload:p0", reference_task}
        output, metrics = execute(client, assignment, progress_cb)
        if assignment["task_id"] != reference_task:
            return output, metrics

        assert client.get(f"{tasks_url}/{reference_task}").json()["status"] == "leased"
        drain_ready_tasks(reloader, client)
        assert client.get(f"{tasks_url}/reload:p0").json()["status"] == "verified"
        assert client.get(f"{tasks_url}/reload:p1").json()["status"] == "blocked"

        tensors = load(output)
        tensors["logits.eval_0"] += 10.0
        return save(tensors), metrics

    monkeypatch.setattr(evaluator, "_execute_assignment", delay_reference)
    with TestClient(app) as client:
        client.post(f"{tracker}/v1/studies", json=study.model_dump(mode="json")).raise_for_status()
        for worker in workers:
            worker.register(client)
        drain_ready_tasks(evaluator, client)
        result = client.get(f"{tasks_url}/reload:p1").json()

    assert result["status"] == "verified"
    assert result["metrics"]["reload_agreed"] is False
    assert result["metrics"]["max_abs_diff"] > 1.0


@pytest.mark.parametrize("reference", ["missing", "partial", "wrong shape", "matching"])
def test_terminal_reload_requires_all_reference_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: str
) -> None:
    model = _sample_model_spec()
    spec = build_study_spec(title="Compare reload logits", model=model, workflow_kind="abliterate")
    study = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), KeyPair.generate())
    logits = torch.ones(1, 2)
    stage = SimpleNamespace(forward=lambda x, pacer: (logits.clone(), None))
    monkeypatch.setattr(science, "PartitionStage", lambda *args, **kwargs: stage)
    prompts = [{"id": "a", "text": "first"}, {"id": "b", "text": "second"}]
    payload = {"first_layer": model.partitions[-1].first_layer, "end_layer": model.num_hidden_layers, "prompts": prompts}
    predecessor = save({"residual.a": torch.zeros(1, 2), "residual.b": torch.zeros(1, 2)})
    reference_tensors = {"logits.a": logits}
    if reference == "matching":
        reference_tensors["logits.b"] = logits.clone()
    elif reference == "wrong shape":
        reference_tensors["logits.b"] = torch.ones(1, 1)
    ref_blob = None if reference == "missing" else save(reference_tensors)

    expectation = nullcontext() if reference == "matching" else pytest.raises(ValueError, match="evaluation reference")
    with expectation:
        _, metrics = science.run_reload_verify(
            study,
            {"export_dir": str(tmp_path / "export")},
            payload,
            predecessor,
            ref_blob,
            fallback_shard_paths=[],
        )
        assert metrics["reload_agreed"] is True
        assert metrics["max_abs_diff"] == 0.0
