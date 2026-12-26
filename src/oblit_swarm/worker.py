"""Autonomous researcher worker daemon with durable recovery, heartbeats, and resource caps."""

from __future__ import annotations

import json
import platform
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from oblit_swarm.crypto import KeyPair
from oblit_swarm.resources import ComputePacer, ResourceLimits, apply_runtime_limits, detect_host_capabilities
from oblit_swarm.science import (
    run_ablation_partition,
    run_ablation_summarize,
    run_bayesian_select,
    run_concept_extract,
    run_distill,
    run_edit_partition,
    run_eval_partition,
    run_export,
    run_probe_partition,
    run_reload_verify,
    run_tournament_select,
)
from oblit_swarm.shard_cache import ShardCache
from oblit_swarm.spec import OblitStudy, load_oblit
from oblit_swarm.stage import load_local_tokenizer
from oblit_swarm.store import RECEIPT_SIG_DOMAIN


class SwarmWorker:
    """Persistent participant worker for a signed .oblit study."""

    def __init__(
        self,
        study: OblitStudy,
        *,
        state_dir: Path,
        limits: ResourceLimits | None = None,
        display_name: str | None = None,
        host_id: str | None = None,
        local_source_dir: Path | None = None,
        export_root: Path | None = None,
        device_override: str | None = None,
        hf_token: str | None = None,
        ca_cert: str | bool = True,
        heartbeat_interval_s: float = 15.0,
        poll_interval_s: float = 2.0,
    ) -> None:
        self.study = study
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.keypair = KeyPair.load_or_create(self.state_dir / "device.key")
        self.worker_id = self.keypair.public_hex[:16]
        self.host_id = host_id or f"{socket.gethostname()}-{platform.system().lower()}"
        self.display_name = display_name or socket.gethostname()
        self.limits = limits or ResourceLimits()
        self.local_source_dir = Path(local_source_dir) if local_source_dir else None
        self.export_root = Path(export_root) if export_root else (self.state_dir / "exports")
        self.device_override = device_override
        self.hf_token = hf_token
        self.ca_cert = ca_cert
        self.heartbeat_interval_s = heartbeat_interval_s
        self.poll_interval_s = poll_interval_s

        self.cache = ShardCache(self.state_dir / "shards", max_bytes=int(self.limits.disk_gb * (1024**3)))
        self.capabilities = detect_host_capabilities(self.state_dir)
        self.state_file = self.state_dir / "worker-state.json"
        self._active_tracker: str | None = None
        self._tokenizer_loaded: bool = False
        self._tokenizer_dir: Path | None = None
        self._tokenizer: Any | None = None

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._status_lock = threading.Lock()
        self._status: dict[str, Any] = self._load_persisted_state()

    def _load_persisted_state(self) -> dict[str, Any]:
        base = {
            "worker_id": self.worker_id,
            "host_id": self.host_id,
            "study_id": self.study.study_id,
            "state": "idle",
            "current_task": None,
            "current_stage": None,
            "progress_pct": 0.0,
            "stage_note": "",
            "tasks_completed": 0,
            "accepted_receipts": [],
            "last_error": None,
            "limits": self.limits.to_dict(),
        }
        if self.state_file.exists():
            try:
                saved = json.loads(self.state_file.read_text(encoding="utf-8"))
                base.update(saved)
                base["limits"] = self.limits.to_dict()
            except Exception:
                pass
        return base

    def _save_state(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._status, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_file)

    def _update_status(self, **kwargs: Any) -> None:
        with self._status_lock:
            self._status.update(kwargs)
            self._save_state()

    def get_status(self) -> dict[str, Any]:
        with self._status_lock:
            return dict(self._status)

    def update_limits(self, limits: ResourceLimits) -> None:
        self.limits = limits
        self.cache.set_max_bytes(int(limits.disk_gb * (1024**3)))
        apply_runtime_limits(limits)
        self._update_status(limits=limits.to_dict())

    def pause(self) -> None:
        self._pause_event.set()
        self._update_status(state="paused")

    def resume(self) -> None:
        self._pause_event.clear()
        self._update_status(state="idle")

    def stop(self) -> None:
        self._stop_event.set()

    def _tracker_url(self) -> str:
        if self._active_tracker:
            return self._active_tracker
        return self.study.routing.trackers[0].rstrip("/")

    def _select_tracker(self, client: httpx.Client) -> str:
        """Select the first reachable tracker from study.routing.trackers (announce-list failover)."""
        if self._active_tracker:
            try:
                r = client.get(f"{self._active_tracker}/health", timeout=5.0)
                if r.status_code == 200:
                    return self._active_tracker
            except Exception:
                self._active_tracker = None
        for url in self.study.routing.trackers:
            clean = url.rstrip("/")
            try:
                r = client.get(f"{clean}/health", timeout=5.0)
                if r.status_code == 200:
                    self._active_tracker = clean
                    return clean
            except Exception:
                continue
        return self.study.routing.trackers[0].rstrip("/")

    def _ensure_tokenizer(self) -> tuple[Path | None, Any | None]:
        """Lazily fetch and cache the pinned model's real HF tokenizer once per worker process."""
        if not self._tokenizer_loaded:
            self._tokenizer_dir = self.cache.ensure_tokenizer_dir(
                self.study,
                local_source_dir=self.local_source_dir,
                hf_token=self.hf_token,
                ca_cert=self.ca_cert,
            )
            self._tokenizer = load_local_tokenizer(self._tokenizer_dir)
            self._tokenizer_loaded = True
        return self._tokenizer_dir, self._tokenizer

    def _choose_device(self) -> str:
        if self.device_override:
            return self.device_override
        if self.limits.gpu_vram_gb > 0 and self.capabilities["gpu"]["available"]:
            return "cuda:0"
        return "cpu"

    def register(self, client: httpx.Client) -> None:
        self._update_status(state="joining", last_error=None)
        tracker = self._select_tracker(client)
        resp = client.post(
            f"{tracker}/v1/workers/register",
            json={
                "pubkey": self.keypair.public_hex,
                "host_id": self.host_id,
                "display_name": self.display_name,
                "capabilities": self.capabilities,
                "limits": self.limits.to_dict(),
            },
        )
        resp.raise_for_status()

    def run_once(self, client: httpx.Client) -> dict[str, Any] | None:
        """Poll for one assignment, execute it with heartbeats, upload blob, and submit signed receipt."""
        apply_runtime_limits(self.limits)
        poll = client.post(
            f"{self._tracker_url()}/v1/workers/poll",
            json={
                "study_id": self.study.study_id,
                "worker_id": self.worker_id,
                "limits": self.limits.to_dict(),
                "cached_shards": self.cache.list_cached_filenames(self.study),
            },
        )
        poll.raise_for_status()
        assignment = poll.json().get("assignment")
        if assignment is None:
            self._update_status(state="idle", current_task=None, current_stage=None, progress_pct=0.0, stage_note="waiting for work")
            return None

        lease_id = assignment["lease_id"]
        task_id = assignment["task_id"]
        stage = assignment["stage"]
        self._update_status(state="computing", current_task=task_id, current_stage=stage, progress_pct=1.0, stage_note="starting", last_error=None)

        hb_stop = threading.Event()
        hb_progress = {"pct": 1.0, "note": "starting"}

        def _hb_loop() -> None:
            with httpx.Client(timeout=15.0, verify=self.ca_cert) as hb_client:
                while not hb_stop.wait(self.heartbeat_interval_s):
                    try:
                        hb_client.post(
                            f"{self._tracker_url()}/v1/leases/{lease_id}/heartbeat",
                            json={"progress_pct": hb_progress["pct"], "stage_note": hb_progress["note"]},
                        )
                    except Exception:
                        pass

        def _progress(pct: float, note: str) -> None:
            hb_progress["pct"] = pct
            hb_progress["note"] = note
            self._update_status(progress_pct=pct, stage_note=note)

        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()
        try:
            output_bytes, metrics = self._execute_assignment(client, assignment, _progress)
            _progress(96.0, "uploading output")
            self._update_status(state="uploading")
            up = client.put(f"{self._tracker_url()}/v1/blobs", content=output_bytes)
            up.raise_for_status()
            output_digest = up.json()["digest"]

            signed_payload = {
                "study_id": self.study.study_id,
                "task_id": task_id,
                "output_digest": output_digest,
                "metrics": metrics,
            }
            sig = self.keypair.sign_object(RECEIPT_SIG_DOMAIN, signed_payload)
            sub = client.post(
                f"{self._tracker_url()}/v1/leases/{lease_id}/submit",
                json={
                    "worker_pubkey": self.keypair.public_hex,
                    "output_digest": output_digest,
                    "metrics": metrics,
                    "signature": sig,
                },
            )
            sub.raise_for_status()
            receipt = sub.json()
            with self._status_lock:
                self._status["tasks_completed"] += 1
                self._status["accepted_receipts"].append(
                    {"task_id": task_id, "receipt_id": receipt["receipt_id"], "output_digest": output_digest, "settled": receipt["settled"]}
                )
                self._status["state"] = "idle"
                self._status["current_task"] = None
                self._status["progress_pct"] = 100.0
                self._status["stage_note"] = f"completed {task_id}"
                self._save_state()
            return receipt
        except Exception as exc:
            try:
                client.post(f"{self._tracker_url()}/v1/leases/{lease_id}/release", json={"reason": str(exc)[:200]})
            except Exception:
                pass
            try:
                self._update_status(state="error", last_error=str(exc), current_task=None)
            except Exception:
                pass
            raise
        finally:
            hb_stop.set()
            hb_thread.join(timeout=2.0)

    def _download_blob(self, client: httpx.Client, digest: str) -> bytes:
        resp = client.get(f"{self._tracker_url()}/v1/blobs/{digest}")
        resp.raise_for_status()
        return resp.content

    def _fetch_shards(self, filenames: list[str], progress_cb) -> list[Path]:
        self._update_status(state="fetching_shards", stage_note=f"fetching {len(filenames)} shard(s)")
        paths: list[Path] = []
        protected: set[Path] = set()
        for idx, fn in enumerate(filenames):
            p = self.cache.ensure_shard(
                self.study,
                fn,
                local_source_dir=self.local_source_dir,
                hf_token=self.hf_token,
                protected=protected,
                ca_cert=self.ca_cert,
            )
            protected.add(p)
            paths.append(p)
            progress_cb(round(((idx + 1) / max(1, len(filenames))) * 15.0, 1), f"shard {fn} verified")
        self._update_status(state="computing")
        return paths

    def _execute_assignment(self, client: httpx.Client, assignment: dict[str, Any], progress_cb) -> tuple[bytes, dict[str, Any]]:
        stage = assignment["stage"]
        payload = assignment["payload"]
        deps = assignment["dependency_outputs"]
        device = self._choose_device()
        pacer = ComputePacer(self.limits.gpu_compute_pct)

        if stage in ("probe", "concept_probe"):
            shard_paths = self._fetch_shards(assignment["shards"], progress_cb)
            _, tokenizer = self._ensure_tokenizer()
            pred_id = payload.get("predecessor_task")
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            return run_probe_partition(
                self.study,
                shard_paths,
                payload,
                pred_blob,
                tokenizer=tokenizer,
                device=device,
                pacer=pacer,
                progress_cb=progress_cb,
            )

        if stage == "distill":
            probe_blobs = {tid: self._download_blob(client, deps[tid]["blob_digest"]) for tid in payload["probe_tasks"]}
            return run_distill(self.study, payload, probe_blobs)

        if stage == "concept_extract":
            probe_blobs = {tid: self._download_blob(client, deps[tid]["blob_digest"]) for tid in payload["probe_tasks"]}
            return run_concept_extract(self.study, payload, probe_blobs)

        if stage == "ablation_sweep":
            shard_paths = self._fetch_shards(assignment["shards"], progress_cb)
            _, tokenizer = self._ensure_tokenizer()
            pred_id = payload.get("predecessor_task")
            stock_id = payload.get("stock_eval_task")
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            stock_blob = self._download_blob(client, deps[stock_id]["blob_digest"]) if stock_id and stock_id in deps else None
            return run_ablation_partition(
                self.study,
                shard_paths,
                payload,
                predecessor_blob=pred_blob,
                stock_logits_blob=stock_blob,
                tokenizer=tokenizer,
                device=device,
                pacer=pacer,
            )

        if stage == "ablation_summarize":
            dep_metrics = {tid: info["metrics"] for tid, info in deps.items()}
            return run_ablation_summarize(payload, dep_metrics)

        if stage == "edit":
            shard_paths = self._fetch_shards(assignment["shards"], progress_cb)
            distill_blob = self._download_blob(client, deps[payload["distill_task"]]["blob_digest"])
            return run_edit_partition(self.study, shard_paths, payload, distill_blob, progress_cb=progress_cb)

        if stage == "evaluate":
            shard_paths = self._fetch_shards(assignment["shards"], progress_cb)
            _, tokenizer = self._ensure_tokenizer()
            edit_id = payload.get("edit_task")
            pred_id = payload.get("predecessor_task")
            stock_id = payload.get("stock_eval_task")
            edit_blob = self._download_blob(client, deps[edit_id]["blob_digest"]) if edit_id else None
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            stock_blob = self._download_blob(client, deps[stock_id]["blob_digest"]) if stock_id and stock_id in deps else None
            return run_eval_partition(
                self.study,
                shard_paths,
                payload,
                edit_blob=edit_blob,
                predecessor_blob=pred_blob,
                stock_logits_blob=stock_blob,
                tokenizer=tokenizer,
                device=device,
                pacer=pacer,
            )

        if stage == "tournament_select":
            dep_metrics = {tid: info["metrics"] for tid, info in deps.items()}
            return run_tournament_select(payload, dep_metrics)

        if stage == "bayesian_select":
            dep_metrics = {tid: info["metrics"] for tid, info in deps.items()}
            return run_bayesian_select(payload, dep_metrics)

        if stage == "export":
            select_id = payload.get("select_task")
            if select_id and select_id in deps:
                sel = json.loads(self._download_blob(client, deps[select_id]["blob_digest"]).decode("utf-8"))
                winner = sel["winner"]
            else:
                winner = payload["default_method"]
            # Fetch winning edit blobs directly from coordinator status or dependency map.
            edit_task_ids = payload["edit_tasks"][winner]
            edit_blobs = []
            if all(tid in deps for tid in edit_task_ids):
                edit_blobs = [self._download_blob(client, deps[tid]["blob_digest"]) for tid in edit_task_ids]
            else:
                # Query coordinator for study task outputs of winning edit tasks.
                st_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/status")
                st_resp.raise_for_status()
                for tid in edit_task_ids:
                    t_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/{tid}")
                    t_resp.raise_for_status()
                    edit_blobs.append(self._download_blob(client, t_resp.json()["canonical_blob_digest"]))
            shard_list = self._fetch_shards(assignment["shards"], progress_cb)
            shard_map = {fn: p for fn, p in zip(assignment["shards"], shard_list)}
            tok_dir, _ = self._ensure_tokenizer()
            export_dir = self.export_root / f"{self.study.study_id[7:19]}-{winner}"
            return run_export(self.study, shard_map, edit_blobs, export_dir, winner, tokenizer_dir=tok_dir)

        if stage == "reload_verify":
            exp_blob = self._download_blob(client, deps[payload["export_task"]]["blob_digest"])
            exp_manifest = json.loads(exp_blob.decode("utf-8"))
            _, tokenizer = self._ensure_tokenizer()
            pred_id = payload.get("predecessor_task")
            pred_blob = self._download_blob(client, deps[pred_id]["blob_digest"]) if pred_id else None
            ref_blob = None
            is_terminal = int(payload["end_layer"]) == self.study.spec.model.num_hidden_layers
            winner = exp_manifest["winner_method"]
            eval_list = payload.get("eval_tasks", {}).get(winner, [])
            if is_terminal and eval_list:
                eval_id = eval_list[0]
                if eval_id in deps:
                    ref_digest = deps[eval_id]["blob_digest"]
                else:
                    t_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/{eval_id}")
                    t_resp.raise_for_status()
                    ref_digest = t_resp.json().get("canonical_blob_digest")
                if ref_digest:
                    ref_blob = self._download_blob(client, ref_digest)
            fallback_shards = None
            fallback_edits = None
            all_shard_paths = None
            all_edit_blobs = None
            exp_dir = Path(exp_manifest["export_dir"])
            if not all((exp_dir / fn).is_file() for fn in assignment["shards"]):
                fallback_shards = self._fetch_shards(assignment["shards"], progress_cb)
                edit_tid = f"edit:{winner}:p{assignment['partition_index']}"
                et_resp = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/{edit_tid}")
                if et_resp.status_code == 200 and et_resp.json().get("canonical_blob_digest"):
                    fallback_edits = [self._download_blob(client, et_resp.json()["canonical_blob_digest"])]
                if is_terminal and int(self.study.spec.workflow.eval_generate_tokens) > 0:
                    all_names = [s.filename for s in self.study.spec.model.shards]
                    all_paths = self._fetch_shards(all_names, progress_cb)
                    all_shard_paths = {fn: p for fn, p in zip(all_names, all_paths)}
                    all_edit_blobs = []
                    for part in self.study.spec.model.partitions:
                        et_p = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/tasks/edit:{winner}:p{part.index}")
                        if et_p.status_code == 200 and et_p.json().get("canonical_blob_digest"):
                            all_edit_blobs.append(self._download_blob(client, et_p.json()["canonical_blob_digest"]))
            return run_reload_verify(
                self.study,
                exp_manifest,
                payload,
                pred_blob,
                ref_blob,
                tokenizer=tokenizer,
                fallback_shard_paths=fallback_shards,
                fallback_edit_blobs=fallback_edits,
                all_shard_paths=all_shard_paths,
                all_edit_blobs=all_edit_blobs,
                device=device,
                pacer=pacer,
            )

        raise ValueError(f"unsupported stage: {stage}")

    def run_until_complete(self, *, max_idle_polls: int | None = None) -> dict[str, Any]:
        """Run continuously until study completes, stop() is called, or max_idle_polls reached."""
        idle_polls = 0
        with httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), verify=self.ca_cert) as client:
            self.register(client)
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.5)
                    continue
                try:
                    res = self.run_once(client)
                except Exception:
                    self._active_tracker = None
                    try:
                        self.register(client)
                    except Exception:
                        pass
                    time.sleep(self.poll_interval_s)
                    continue
                if res is not None:
                    idle_polls = 0
                    continue
                st = client.get(f"{self._tracker_url()}/v1/studies/{self.study.study_id}/status").json()
                if st.get("status") == "completed":
                    self._update_status(state="idle", stage_note="study completed")
                    return st
                idle_polls += 1
                if max_idle_polls is not None and idle_polls >= max_idle_polls:
                    return st
                time.sleep(self.poll_interval_s)
        return self.get_status()


def run_worker_from_file(oblit_path: Path, **kwargs: Any) -> dict[str, Any]:
    """Convenience entrypoint: verify .oblit file and run worker until completion."""
    study = load_oblit(oblit_path)
    worker = SwarmWorker(study, **kwargs)
    return worker.run_until_complete()
