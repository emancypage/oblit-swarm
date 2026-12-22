"""The coordinator deletes old uploads that no receipt names."""

from __future__ import annotations

import os
from pathlib import Path

from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.resources import ResourceLimits
from oblit_swarm.spec import RoutingBlock, sign_study
from oblit_swarm.store import RECEIPT_SIG_DOMAIN, CoordinatorStore
from test_e2e_swarm import _build_sharded_qwen2_model


def test_poll_deletes_only_old_blobs_without_a_receipt(tmp_path: Path) -> None:
    model_dir = _build_sharded_qwen2_model(tmp_path / "model")
    model = resolve_local_model(model_dir, repo_name="example/Cleanup-Test", target_vram_mb=512)
    spec = build_study_spec(title="Cleanup Test", model=model, workflow_kind="probe", witness_count=1)
    study = sign_study(spec, RoutingBlock(trackers=["https://local.test"]), KeyPair.generate())

    store = CoordinatorStore(tmp_path / "coord")
    store.register_study(study)
    key = KeyPair.generate()
    worker_id = store.register_worker(pubkey=key.public_hex, host_id="h1", display_name="w1", capabilities={}, limits={})["worker_id"]
    lims = ResourceLimits(cpu_cores=2, ram_gb=8, gpu_vram_gb=4, disk_gb=5).to_dict()
    task = store.claim_next_task(study_id=study.study_id, worker_id=worker_id, limits=lims)

    used = store.blobs.put(b"used")
    signed = {"study_id": study.study_id, "task_id": task["task_id"], "output_digest": used, "metrics": {}}
    store.submit_receipt(
        lease_id=task["lease_id"],
        worker_pubkey=key.public_hex,
        output_digest=used,
        metrics={},
        signature=key.sign_object(RECEIPT_SIG_DOMAIN, signed),
    )
    unused = store.blobs.put(b"unused")
    fresh = store.blobs.put(b"fresh")
    repeated = store.blobs.put(b"repeated")
    for digest in (used, unused, repeated):
        os.utime(store.blobs.path_for(digest), (0, 0))
    upload = tmp_path / "upload"
    upload.write_bytes(b"repeated")
    store.blobs.put_file(upload, repeated)

    store.CLEANUP_INTERVAL_SECONDS = 0.0
    store.claim_next_task(study_id=study.study_id, worker_id=worker_id, limits=lims)

    assert store.blobs.exists(used)
    assert store.blobs.exists(fresh)
    assert store.blobs.exists(repeated)
    assert not store.blobs.exists(unused)
