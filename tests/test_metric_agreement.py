"""Witnesses must agree on the reported metrics, not only on the output blob."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec
from oblit_swarm.spec import RoutingBlock, sign_study
from oblit_swarm.store import RECEIPT_SIG_DOMAIN, CoordinatorStore
from test_spec_and_workflows import _sample_model_spec


@pytest.mark.parametrize(
    ("name", "false", "honest", "also_honest"),
    [
        ("refusal_rate", 0.0, 0.9, 0.901),
        ("has_harmful", 0.01, False, False),
    ],
)
def test_a_false_metric_does_not_settle_a_task(
    tmp_path: Path, name: str, false: Any, honest: Any, also_honest: Any
) -> None:
    spec = build_study_spec(title="metrics", model=_sample_model_spec(), workflow_kind="probe", witness_count=2)
    study = sign_study(spec, RoutingBlock(trackers=["https://t.test"]), KeyPair.generate())
    store = CoordinatorStore(tmp_path / "coord")
    store.register_study(study)
    blob = store.blobs.put(b"{}")

    def submit(host: str, value: Any) -> dict[str, Any]:
        key = KeyPair.generate()
        worker_id = store.register_worker(
            pubkey=key.public_hex, host_id=host, display_name=host, capabilities={}, limits={}
        )["worker_id"]
        task = store.claim_next_task(
            study_id=study.study_id, worker_id=worker_id, limits={"gpu_vram_gb": 999, "ram_gb": 999, "disk_gb": 999}
        )
        metrics = {name: value, "device": host}
        payload = {"study_id": study.study_id, "task_id": task["task_id"], "output_digest": blob, "metrics": metrics}
        return store.submit_receipt(
            lease_id=task["lease_id"],
            worker_pubkey=key.public_hex,
            output_digest=blob,
            metrics=metrics,
            signature=key.sign_object(RECEIPT_SIG_DOMAIN, payload),
        )

    assert submit("a", false)["settled"] is False
    assert submit("b", honest)["settled"] is False
    result = submit("c", also_honest)
    assert result["settled"] is True
    assert store.get_task(study.study_id, result["task_id"])["metrics"][name] == honest
