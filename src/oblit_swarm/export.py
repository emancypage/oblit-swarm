"""Rebuild a finished study's winning model on this machine."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx

from oblit_swarm.crypto import sha256_bytes
from oblit_swarm.dag import build_task_dag
from oblit_swarm.science import run_export
from oblit_swarm.shard_cache import ShardCache
from oblit_swarm.spec import OblitStudy


def export_model(
    study: OblitStudy,
    out_dir: Path,
    *,
    cache_dir: Path,
    local_source_dir: Path | None = None,
    hf_token: str | None = None,
    ca_cert: str | bool = True,
) -> dict[str, Any]:
    """Join the original weights with the verified edits of the winning method."""
    plan = next((t.payload for t in build_task_dag(study) if t.stage == "export"), None)
    if plan is None:
        raise ValueError("this study does not produce a model")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"output folder is not empty: {out_dir}")

    base = f"{study.routing.trackers[0].rstrip('/')}/v1"
    with httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), verify=ca_cert) as client:

        def get(path: str) -> httpx.Response:
            resp = client.get(f"{base}/{path}")
            resp.raise_for_status()
            return resp

        def task(task_id: str) -> dict[str, Any]:
            return get(f"studies/{study.study_id}/tasks/{task_id}").json()

        def blob(digest: str) -> bytes:
            data = get(f"blobs/{digest}").content
            if sha256_bytes(data) != digest:
                raise ValueError(f"download does not match its digest: {digest}")
            return data

        status = get(f"studies/{study.study_id}/status").json()
        if status["status"] != "completed":
            raise ValueError(f"study is not finished: {status['verified_tasks']}/{status['total_tasks']} tasks verified")
        winner = json.loads(blob(task(plan["select_task"])["canonical_blob_digest"]))["winner"] if plan["select_task"] else plan["default_method"]
        if winner not in plan["edit_tasks"] and not re.fullmatch(r"trial_[0-9]+", winner):
            raise ValueError(f"coordinator reported an unknown winner: {winner!r}")
        edits = []
        for part in study.spec.model.partitions:
            edits.append(blob(task(f"edit:{winner}:p{part.index}")["canonical_blob_digest"]))

    cache = ShardCache(cache_dir, max_bytes=sys.maxsize)
    source = {"local_source_dir": local_source_dir, "hf_token": hf_token, "ca_cert": ca_cert}
    tokenizer_dir = cache.ensure_tokenizer_dir(study, **source)
    if tokenizer_dir is None and study.spec.model.revision != "local":
        raise RuntimeError(f"no tokenizer files found for {study.spec.model.repo}")
    shards = {s.filename: cache.ensure_shard(study, s.filename, **source) for s in study.spec.model.shards}
    return run_export(study, shards, edits, out_dir, winner, tokenizer_dir=tokenizer_dir)[1]
