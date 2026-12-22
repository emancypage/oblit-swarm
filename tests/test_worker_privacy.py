from __future__ import annotations

import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_e2e_swarm import _build_sharded_qwen2_model

from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.spec import RoutingBlock, sign_study
from oblit_swarm.worker import SwarmWorker


def test_registration_does_not_send_the_host_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "gethostname", lambda: "alice-laptop")
    model = resolve_local_model(_build_sharded_qwen2_model(tmp_path / "model"), repo_name="example/T")
    spec = build_study_spec(title="t", model=model, workflow_kind="probe")
    study = sign_study(spec, RoutingBlock(trackers=["http://testserver"]), KeyPair.generate())
    worker = SwarmWorker(study, state_dir=tmp_path / "w", display_name="nick", host_id="box")
    client = TestClient(create_coordinator_app(tmp_path / "coordinator"))
    sent: list[str] = []
    client.event_hooks = {"request": [lambda request: sent.append(request.content.decode())]}

    worker.register(client)

    assert "nick" in sent[-1]
    assert "alice-laptop" not in sent[-1]
