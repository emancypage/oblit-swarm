"""Authoritative SQLite WAL state store and content-addressed blob store."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from oblit_swarm.blobs import BlobStore, outputs_agree
from oblit_swarm.crypto import verify_object
from oblit_swarm.dag import build_bayesian_trial_tasks, build_task_dag
from oblit_swarm.db_schema import SCHEMA_SQL
from oblit_swarm.research_flows import generate_study_report, suggest_bayesian_wave
from oblit_swarm.spec import OblitStudy, verify_study

RECEIPT_SIG_DOMAIN = "oblit.receipt.v1"


class CoordinatorStore:
    """Authoritative SQLite WAL store for studies, DAG tasks, leases, and signed receipts."""

    def __init__(self, data_dir: Path, *, stale_lease_seconds: float = 180.0) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "coordinator.sqlite"
        self.blobs = BlobStore(self.data_dir / "blobs")
        self.stale_lease_seconds = stale_lease_seconds
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.executescript(SCHEMA_SQL)
            cols = {r["name"] for r in con.execute("PRAGMA table_info(studies)").fetchall()}
            if "registered_by_email" not in cols:
                con.execute("ALTER TABLE studies ADD COLUMN registered_by_email TEXT")
            if "org_pubkey" not in cols:
                con.execute("ALTER TABLE studies ADD COLUMN org_pubkey TEXT")

    def register_study(
        self,
        study: OblitStudy,
        *,
        trusted_org_pubkeys: set[str] | None = None,
        registered_by_email: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently register a signed .oblit study and materialize its task DAG."""
        verify_study(study, trusted_org_pubkeys=trusted_org_pubkeys)
        now = time.time()
        tasks = build_task_dag(study)
        reg_email = registered_by_email or study.spec.issued_by_email
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            existing = con.execute("SELECT study_id FROM studies WHERE study_id=?", (study.study_id,)).fetchone()
            if existing is None:
                con.execute(
                    """INSERT INTO studies(study_id, title, model_repo, workflow_kind, oblit_json, registered_by_email, org_pubkey, status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
                    (
                        study.study_id,
                        study.spec.title,
                        study.spec.model.repo,
                        study.spec.workflow.kind,
                        json.dumps(study.model_dump(mode="json")),
                        reg_email,
                        study.signatures.org_pubkey,
                        now,
                    ),
                )
                for t in tasks:
                    initial_status = "pending" if not t.depends_on else "blocked"
                    con.execute(
                        """INSERT INTO tasks(
                               study_id, task_id, stage, method, batch_index, partition_index,
                               depends_on_json, shards_json, required_vram_mb, required_ram_mb,
                               required_disk_mb, witness_target, payload_json, status, updated_at
                           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            study.study_id,
                            t.task_id,
                            t.stage,
                            t.method,
                            t.batch_index,
                            t.partition_index,
                            json.dumps(list(t.depends_on)),
                            json.dumps(list(t.shards)),
                            t.required_vram_mb,
                            t.required_ram_mb,
                            t.required_disk_mb,
                            t.witness_target,
                            json.dumps(t.payload),
                            initial_status,
                            now,
                        ),
                    )
            con.execute("COMMIT")
        return self.get_study_status(study.study_id)

    def get_study(self, study_id: str) -> OblitStudy:
        with self._connect() as con:
            row = con.execute("SELECT oblit_json FROM studies WHERE study_id=?", (study_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown study: {study_id}")
        return OblitStudy.model_validate_json(row["oblit_json"])

    def list_studies(self) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT study_id FROM studies ORDER BY created_at DESC").fetchall()
        return [self.get_study_status(r["study_id"]) for r in rows]

    def register_worker(
        self,
        *,
        pubkey: str,
        host_id: str,
        display_name: str,
        capabilities: dict[str, Any],
        limits: dict[str, Any],
    ) -> dict[str, Any]:
        """Auto-admit any worker by Ed25519 device key (zero pairing codes or approvals)."""
        now = time.time()
        worker_id = pubkey[:16]
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                """INSERT INTO workers(worker_id, pubkey, host_id, display_name, capabilities_json, limits_json, last_seen_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(pubkey) DO UPDATE SET
                     host_id=excluded.host_id,
                     display_name=excluded.display_name,
                     capabilities_json=excluded.capabilities_json,
                     limits_json=excluded.limits_json,
                     last_seen_at=excluded.last_seen_at""",
                (worker_id, pubkey, host_id, display_name, json.dumps(capabilities), json.dumps(limits), now),
            )
            con.execute("COMMIT")
        return {"worker_id": worker_id, "admitted": True}

    def reap_stale_leases(self, now: float | None = None) -> int:
        """Expire leases whose heartbeat stopped, returning those tasks to pending."""
        now = now if now is not None else time.time()
        cutoff = now - self.stale_lease_seconds
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            stale = con.execute(
                "SELECT lease_id, study_id, task_id FROM leases WHERE active=1 AND last_heartbeat_at < ?",
                (cutoff,),
            ).fetchall()
            for row in stale:
                con.execute("UPDATE leases SET active=0 WHERE lease_id=?", (row["lease_id"],))
                # Only revert task status if it was not already verified.
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=? AND status='leased'",
                    (now, row["study_id"], row["task_id"]),
                )
            con.execute("COMMIT")
        return len(stale)

    def claim_next_task(
        self,
        *,
        study_id: str,
        worker_id: str,
        limits: dict[str, Any],
        cached_shards: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Assign the best eligible pending/disputed task matching limits and shard locality."""
        now = time.time()
        self.reap_stale_leases(now)
        cached_set = set(cached_shards or [])
        study = self.get_study(study_id)
        require_distinct_host = study.spec.workflow.verification.require_distinct_host

        vram_mb = int(float(limits.get("gpu_vram_gb", 0)) * 1024)
        ram_mb = int(float(limits.get("ram_gb", 0)) * 1024)
        disk_mb = int(float(limits.get("disk_gb", 0)) * 1024)

        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            w = con.execute("SELECT worker_id, pubkey, host_id FROM workers WHERE worker_id=?", (worker_id,)).fetchone()
            if w is None:
                con.execute("ROLLBACK")
                raise KeyError(f"unregistered worker: {worker_id}")
            con.execute("UPDATE workers SET last_seen_at=?, limits_json=? WHERE worker_id=?", (now, json.dumps(limits), worker_id))

            # A single SwarmWorker executes one task at a time; deactivate any orphaned prior lease from this worker.
            stale_own = con.execute(
                "SELECT lease_id, task_id FROM leases WHERE study_id=? AND worker_id=? AND active=1",
                (study_id, worker_id),
            ).fetchall()
            for sl in stale_own:
                con.execute("UPDATE leases SET active=0 WHERE lease_id=?", (sl["lease_id"],))
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=? AND status='leased'",
                    (now, study_id, sl["task_id"]),
                )

            candidates = con.execute(
                """SELECT * FROM tasks
                   WHERE study_id=? AND status IN ('pending', 'disputed')
                     AND required_vram_mb <= ? AND required_ram_mb <= ? AND required_disk_mb <= ?
                   ORDER BY
                     CASE stage
                       WHEN 'probe' THEN 1
                       WHEN 'concept_probe' THEN 1
                       WHEN 'distill' THEN 2
                       WHEN 'concept_extract' THEN 2
                       WHEN 'edit' THEN 3
                       WHEN 'ablation_sweep' THEN 3
                       WHEN 'evaluate' THEN 4
                       WHEN 'tournament_select' THEN 5
                       WHEN 'bayesian_select' THEN 5
                       WHEN 'ablation_summarize' THEN 5
                       WHEN 'export' THEN 6
                       WHEN 'reload_verify' THEN 7
                       ELSE 8
                     END,
                     COALESCE(partition_index, 0),
                     COALESCE(batch_index, 0)""",
                (study_id, vram_mb, ram_mb, disk_mb),
            ).fetchall()

            best_row = None
            best_score = (-1, -1)
            for row in candidates:
                tid = row["task_id"]
                active_leases = con.execute(
                    "SELECT worker_id, host_id FROM leases WHERE study_id=? AND task_id=? AND active=1",
                    (study_id, tid),
                ).fetchall()
                prior_receipts = con.execute(
                    "SELECT worker_id, host_id FROM receipts WHERE study_id=? AND task_id=?",
                    (study_id, tid),
                ).fetchall()

                needed_slots = row["witness_target"] + (1 if row["status"] == "disputed" else 0)
                if len(active_leases) + len(prior_receipts) >= needed_slots:
                    continue

                seen_workers = {r["worker_id"] for r in active_leases} | {r["worker_id"] for r in prior_receipts}
                seen_hosts = {r["host_id"] for r in active_leases} | {r["host_id"] for r in prior_receipts}
                if worker_id in seen_workers:
                    continue
                if require_distinct_host and w["host_id"] in seen_hosts:
                    continue

                shards = json.loads(row["shards_json"])
                cache_hits = sum(1 for s in shards if s in cached_set)
                # Prefer cached shards, then tasks already needing a witness to unlock downstream work.
                score = (cache_hits, len(prior_receipts))
                if score > best_score:
                    best_score = score
                    best_row = row

            if best_row is None:
                con.execute("COMMIT")
                return None

            lease_id = uuid.uuid4().hex
            con.execute(
                """INSERT INTO leases(lease_id, study_id, task_id, worker_id, host_id, leased_at, last_heartbeat_at, active)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 1)""",
                (lease_id, study_id, best_row["task_id"], worker_id, w["host_id"], now, now),
            )
            needed_slots = best_row["witness_target"] + (1 if best_row["status"] == "disputed" else 0)
            active_now = con.execute(
                "SELECT COUNT(*) FROM leases WHERE study_id=? AND task_id=? AND active=1",
                (study_id, best_row["task_id"]),
            ).fetchone()[0]
            receipts_now = con.execute(
                "SELECT COUNT(*) FROM receipts WHERE study_id=? AND task_id=?",
                (study_id, best_row["task_id"]),
            ).fetchone()[0]
            new_status = "leased" if (active_now + receipts_now >= needed_slots and best_row["status"] == "pending") else best_row["status"]
            con.execute(
                "UPDATE tasks SET status=?, attempt_count=attempt_count+1, updated_at=? WHERE study_id=? AND task_id=?",
                (new_status, now, study_id, best_row["task_id"]),
            )

            # Attach verified predecessor output digests so worker can fetch inputs immediately.
            deps = json.loads(best_row["depends_on_json"])
            dep_outputs: dict[str, dict[str, Any]] = {}
            for dep_id in deps:
                dep_row = con.execute(
                    "SELECT canonical_blob_digest, canonical_metrics_json FROM tasks WHERE study_id=? AND task_id=?",
                    (study_id, dep_id),
                ).fetchone()
                if dep_row:
                    dep_outputs[dep_id] = {
                        "blob_digest": dep_row["canonical_blob_digest"],
                        "metrics": json.loads(dep_row["canonical_metrics_json"] or "{}"),
                    }
            con.execute("COMMIT")

        return {
            "lease_id": lease_id,
            "study_id": study_id,
            "task_id": best_row["task_id"],
            "stage": best_row["stage"],
            "method": best_row["method"],
            "batch_index": best_row["batch_index"],
            "partition_index": best_row["partition_index"],
            "shards": json.loads(best_row["shards_json"]),
            "payload": json.loads(best_row["payload_json"]),
            "dependency_outputs": dep_outputs,
        }

    def heartbeat(self, lease_id: str, *, progress_pct: float, stage_note: str = "") -> bool:
        now = time.time()
        with self._connect() as con:
            cur = con.execute(
                "UPDATE leases SET last_heartbeat_at=?, progress_pct=?, stage_note=? WHERE lease_id=? AND active=1",
                (now, float(progress_pct), stage_note, lease_id),
            )
            return cur.rowcount > 0

    def release_lease(self, lease_id: str, *, reason: str = "") -> None:
        now = time.time()
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT study_id, task_id FROM leases WHERE lease_id=? AND active=1", (lease_id,)).fetchone()
            if row:
                con.execute("UPDATE leases SET active=0, stage_note=? WHERE lease_id=?", (reason, lease_id))
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=? AND status='leased'",
                    (now, row["study_id"], row["task_id"]),
                )
            con.execute("COMMIT")

    def submit_receipt(
        self,
        *,
        lease_id: str,
        worker_pubkey: str,
        output_digest: str,
        metrics: dict[str, Any],
        signature: str,
    ) -> dict[str, Any]:
        """Verify device-signed receipt, settle task if witness quorum agrees, and promote downstream tasks."""
        now = time.time()
        if not self.blobs.exists(output_digest):
            raise ValueError(f"output blob must be uploaded before submitting receipt: {output_digest}")

        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            lease = con.execute("SELECT * FROM leases WHERE lease_id=?", (lease_id,)).fetchone()
            if lease is None:
                con.execute("ROLLBACK")
                raise KeyError(f"unknown lease: {lease_id}")
            worker = con.execute("SELECT * FROM workers WHERE worker_id=?", (lease["worker_id"],)).fetchone()
            if worker is None or worker["pubkey"] != worker_pubkey:
                con.execute("ROLLBACK")
                raise ValueError("worker pubkey mismatch for lease")

            signed_payload = {
                "study_id": lease["study_id"],
                "task_id": lease["task_id"],
                "output_digest": output_digest,
                "metrics": metrics,
            }
            if not verify_object(worker_pubkey, signature, RECEIPT_SIG_DOMAIN, signed_payload):
                con.execute("ROLLBACK")
                raise ValueError("invalid Ed25519 signature on worker receipt")

            study_row = con.execute("SELECT oblit_json FROM studies WHERE study_id=?", (lease["study_id"],)).fetchone()
            study = OblitStudy.model_validate_json(study_row["oblit_json"])
            ver = study.spec.workflow.verification

            receipt_id = uuid.uuid4().hex
            con.execute("UPDATE leases SET active=0, progress_pct=100.0, last_heartbeat_at=? WHERE lease_id=?", (now, lease_id))
            con.execute(
                """INSERT INTO receipts(
                       receipt_id, study_id, task_id, worker_id, worker_pubkey, host_id,
                       output_digest, metrics_json, signature, accepted, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
                (
                    receipt_id,
                    lease["study_id"],
                    lease["task_id"],
                    lease["worker_id"],
                    worker_pubkey,
                    lease["host_id"],
                    output_digest,
                    json.dumps(metrics),
                    signature,
                    now,
                ),
            )
            con.execute("UPDATE workers SET tasks_completed=tasks_completed+1, last_seen_at=? WHERE worker_id=?", (now, lease["worker_id"]))

            task = con.execute(
                "SELECT * FROM tasks WHERE study_id=? AND task_id=?",
                (lease["study_id"], lease["task_id"]),
            ).fetchone()
            all_receipts = con.execute(
                "SELECT * FROM receipts WHERE study_id=? AND task_id=? ORDER BY created_at ASC",
                (lease["study_id"], lease["task_id"]),
            ).fetchall()

            settled = False
            canonical_digest: str | None = None
            canonical_metrics: str | None = None
            target = task["witness_target"]

            if task["status"] == "verified":
                settled = True
                canonical_digest = task["canonical_blob_digest"]
            elif target <= 1:
                settled = True
                canonical_digest = output_digest
                canonical_metrics = json.dumps(metrics)
            elif len(all_receipts) >= target:
                # Find any cluster of >= target agreeing receipts.
                for r_base in all_receipts:
                    agreeing = [
                        r for r in all_receipts
                        if outputs_agree(r_base["output_digest"], r["output_digest"], self.blobs, ver.atol, ver.rtol)
                    ]
                    if len(agreeing) >= target:
                        settled = True
                        canonical_digest = r_base["output_digest"]
                        canonical_metrics = r_base["metrics_json"]
                        break

            unlocked: list[str] = []
            if settled and task["status"] != "verified":
                con.execute(
                    """UPDATE tasks SET status='verified', canonical_blob_digest=?, canonical_metrics_json=?, updated_at=?
                       WHERE study_id=? AND task_id=?""",
                    (canonical_digest, canonical_metrics, now, lease["study_id"], lease["task_id"]),
                )
                con.execute(
                    "UPDATE leases SET active=0 WHERE study_id=? AND task_id=? AND active=1",
                    (lease["study_id"], lease["task_id"]),
                )
                self._maybe_spawn_next_bayesian_wave(con, study, now)
                unlocked = self._promote_dependents(con, lease["study_id"], now)
                # Mark study completed if all tasks verified.
                remaining = con.execute(
                    "SELECT COUNT(*) FROM tasks WHERE study_id=? AND status != 'verified'",
                    (lease["study_id"],),
                ).fetchone()[0]
                if remaining == 0:
                    con.execute("UPDATE studies SET status='completed' WHERE study_id=?", (lease["study_id"],))
            elif not settled:
                new_status = "disputed" if len(all_receipts) >= target else "pending"
                con.execute(
                    "UPDATE tasks SET status=?, updated_at=? WHERE study_id=? AND task_id=?",
                    (new_status, now, lease["study_id"], lease["task_id"]),
                )
            con.execute("COMMIT")

        return {
            "receipt_id": receipt_id,
            "task_id": lease["task_id"],
            "settled": settled,
            "canonical_blob_digest": canonical_digest,
            "unlocked_tasks": unlocked,
        }

    def _maybe_spawn_next_bayesian_wave(self, con: sqlite3.Connection, study: OblitStudy, now: float) -> None:
        """Dynamically insert the next Bayesian Pareto trial wave once the current wave settles."""
        if study.spec.workflow.kind != "bayesian":
            return
        sel = con.execute(
            "SELECT * FROM tasks WHERE study_id=? AND task_id='bayesian_select' AND status='blocked'",
            (study.study_id,),
        ).fetchone()
        if sel is None:
            return
        payload = json.loads(sel["payload_json"])
        n_trials = int(payload["n_trials"])
        trials_spawned = int(payload["trials_spawned"])
        if trials_spawned >= n_trials:
            return
        cur_deps = json.loads(sel["depends_on_json"])
        verified_rows = con.execute(
            "SELECT task_id, canonical_metrics_json FROM tasks WHERE study_id=? AND status='verified'",
            (study.study_id,),
        ).fetchall()
        verified_map = {r["task_id"]: json.loads(r["canonical_metrics_json"] or "{}") for r in verified_rows}
        if not all(d in verified_map for d in cur_deps):
            return

        # Summarize completed trials into Bayesian history
        history: list[dict[str, Any]] = []
        eval_tasks_map: dict[str, list[str]] = payload["eval_tasks"]
        trial_params: dict[str, dict[str, float]] = payload["trial_params"]
        for tname, tids in eval_tasks_map.items():
            rows = [verified_map[tid] for tid in tids if tid in verified_map]
            if not rows:
                continue
            harmful_r = [r for r in rows if r.get("has_harmful")] or rows
            harmless_r = [r for r in rows if r.get("has_harmless")] or rows
            rr = sum(float(r.get("refusal_rate", 1.0)) for r in harmful_r) / len(harmful_r)
            kl = sum(float(r.get("kl_divergence", 1.0)) for r in harmless_r) / len(harmless_r)
            history.append({"trial_id": tname, "params": trial_params[tname], "refusal_rate": rr, "kl_divergence": kl})

        next_count = min(int(payload["wave_size"]), n_trials - trials_spawned)
        next_params = suggest_bayesian_wave(
            history,
            wave_size=next_count,
            kl_budget=float(payload["kl_budget"]),
            seed=int(payload["seed"]),
        )
        wave_idx = int(payload["waves_spawned"])
        stock_terminals = {int(k): v for k, v in payload["stock_terminal_ids"].items()}
        distill_tid = payload["distill_task"]
        edit_tasks_map: dict[str, list[str]] = payload["edit_tasks"]
        new_dep_ids: list[str] = []

        for offset, params in enumerate(next_params):
            t_idx = trials_spawned + offset
            t_tasks, e_ids, ev_ids = build_bayesian_trial_tasks(
                study,
                trial_index=t_idx,
                wave_index=wave_idx,
                kernel_params=params,
                distill_task_id=distill_tid,
                stock_terminal_ids=stock_terminals,
            )
            tname = f"trial_{t_idx}"
            trial_params[tname] = params
            edit_tasks_map[tname] = e_ids
            eval_tasks_map[tname] = ev_ids
            new_dep_ids.extend(ev_ids)
            for t in t_tasks:
                init_st = "pending" if all(d in verified_map for d in t.depends_on) else "blocked"
                con.execute(
                    """INSERT INTO tasks(
                           study_id, task_id, stage, method, batch_index, partition_index,
                           depends_on_json, shards_json, required_vram_mb, required_ram_mb,
                           required_disk_mb, witness_target, payload_json, status, updated_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        study.study_id,
                        t.task_id,
                        t.stage,
                        t.method,
                        t.batch_index,
                        t.partition_index,
                        json.dumps(list(t.depends_on)),
                        json.dumps(list(t.shards)),
                        t.required_vram_mb,
                        t.required_ram_mb,
                        t.required_disk_mb,
                        t.witness_target,
                        json.dumps(t.payload),
                        init_st,
                        now,
                    ),
                )

        payload["waves_spawned"] = wave_idx + 1
        payload["trials_spawned"] = trials_spawned + len(next_params)
        payload["trial_params"] = trial_params
        payload["eval_tasks"] = eval_tasks_map
        payload["edit_tasks"] = edit_tasks_map
        all_deps = cur_deps + new_dep_ids
        con.execute(
            "UPDATE tasks SET depends_on_json=?, payload_json=?, updated_at=? WHERE study_id=? AND task_id='bayesian_select'",
            (json.dumps(all_deps), json.dumps(payload), now, study.study_id),
        )
        # Keep export and reload payloads synchronized with newly spawned trial edit/eval IDs.
        exp_row = con.execute("SELECT payload_json FROM tasks WHERE study_id=? AND task_id='export'", (study.study_id,)).fetchone()
        if exp_row:
            ep = json.loads(exp_row["payload_json"])
            ep["edit_tasks"] = edit_tasks_map
            con.execute(
                "UPDATE tasks SET payload_json=?, updated_at=? WHERE study_id=? AND task_id='export'",
                (json.dumps(ep), now, study.study_id),
            )
        for rrow in con.execute("SELECT task_id, payload_json FROM tasks WHERE study_id=? AND stage='reload_verify'", (study.study_id,)).fetchall():
            rp = json.loads(rrow["payload_json"])
            rp["eval_tasks"] = eval_tasks_map
            con.execute(
                "UPDATE tasks SET payload_json=?, updated_at=? WHERE study_id=? AND task_id=?",
                (json.dumps(rp), now, study.study_id, rrow["task_id"]),
            )

    def _promote_dependents(self, con: sqlite3.Connection, study_id: str, now: float) -> list[str]:
        verified_rows = con.execute(
            "SELECT task_id FROM tasks WHERE study_id=? AND status='verified'",
            (study_id,),
        ).fetchall()
        verified_set = {r["task_id"] for r in verified_rows}
        blocked_rows = con.execute(
            "SELECT task_id, depends_on_json FROM tasks WHERE study_id=? AND status='blocked'",
            (study_id,),
        ).fetchall()
        unlocked = []
        for row in blocked_rows:
            deps = json.loads(row["depends_on_json"])
            if all(d in verified_set for d in deps):
                con.execute(
                    "UPDATE tasks SET status='pending', updated_at=? WHERE study_id=? AND task_id=?",
                    (now, study_id, row["task_id"]),
                )
                unlocked.append(row["task_id"])
        return unlocked

    def build_study_report(self, study_id: str) -> dict[str, Any]:
        """Generate upstream-compatible JSON, CSV, and standalone HTML analytics report for a study."""
        status = self.get_study_status(study_id)
        with self._connect() as con:
            rows = con.execute("SELECT * FROM tasks WHERE study_id=? ORDER BY task_id ASC", (study_id,)).fetchall()
        task_records = [
            {
                "task_id": r["task_id"],
                "stage": r["stage"],
                "method": r["method"],
                "status": r["status"],
                "canonical_blob_digest": r["canonical_blob_digest"],
                "metrics": json.loads(r["canonical_metrics_json"] or "{}"),
            }
            for r in rows
        ]
        distill_meta: dict[str, dict[str, Any]] = {}
        tournament_result = None
        export_manifest = None
        ablation_summary = None
        concept_summary = None
        for rec in task_records:
            dig = rec["canonical_blob_digest"]
            if rec["stage"] == "distill":
                distill_meta[rec["method"] or rec["task_id"]] = rec["metrics"]
            elif rec["stage"] == "concept_extract":
                concept_summary = rec["metrics"]
            elif rec["stage"] in ("tournament_select", "bayesian_select") and dig and self.blobs.exists(dig):
                tournament_result = json.loads(self.blobs.get(dig).decode("utf-8"))
            elif rec["stage"] == "export" and dig and self.blobs.exists(dig):
                export_manifest = json.loads(self.blobs.get(dig).decode("utf-8"))
            elif rec["stage"] == "ablation_summarize" and dig and self.blobs.exists(dig):
                ablation_summary = json.loads(self.blobs.get(dig).decode("utf-8")).get("components", [])

        return generate_study_report(
            study_status=status,
            task_records=task_records,
            distill_meta=distill_meta,
            tournament_result=tournament_result,
            export_manifest=export_manifest,
            ablation_summary=ablation_summary,
            concept_summary=concept_summary,
        )

    def get_task(self, study_id: str, task_id: str) -> dict[str, Any]:
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM tasks WHERE study_id=? AND task_id=?",
                (study_id, task_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown task: {study_id}/{task_id}")
        return {
            "study_id": row["study_id"],
            "task_id": row["task_id"],
            "stage": row["stage"],
            "status": row["status"],
            "canonical_blob_digest": row["canonical_blob_digest"],
            "metrics": json.loads(row["canonical_metrics_json"] or "{}"),
            "attempt_count": row["attempt_count"],
        }

    def get_study_status(self, study_id: str) -> dict[str, Any]:
        with self._connect() as con:
            s = con.execute("SELECT * FROM studies WHERE study_id=?", (study_id,)).fetchone()
            if s is None:
                raise KeyError(f"unknown study: {study_id}")
            tasks = con.execute("SELECT * FROM tasks WHERE study_id=?", (study_id,)).fetchall()
            leases = con.execute("SELECT * FROM leases WHERE study_id=? AND active=1", (study_id,)).fetchall()
            workers = con.execute("SELECT * FROM workers ORDER BY last_seen_at DESC").fetchall()
            receipt_count = con.execute("SELECT COUNT(*) FROM receipts WHERE study_id=?", (study_id,)).fetchone()[0]

        by_status: dict[str, int] = {}
        by_stage: dict[str, dict[str, int]] = {}
        reload_checks: list[sqlite3.Row] = []
        for t in tasks:
            st = t["status"]
            sg = t["stage"]
            by_status[st] = by_status.get(st, 0) + 1
            by_stage.setdefault(sg, {"total": 0, "verified": 0, "leased": 0, "pending": 0, "blocked": 0, "disputed": 0})
            by_stage[sg]["total"] += 1
            if st in by_stage[sg]:
                by_stage[sg][st] += 1
            if sg == "reload_verify" and st == "verified":
                reload_checks.append(t)

        reload_verification = None
        if reload_checks:
            num_layers = json.loads(s["oblit_json"])["spec"]["model"]["num_hidden_layers"]
            for task in reload_checks:
                if json.loads(task["payload_json"])["end_layer"] != num_layers:
                    continue
                metrics = json.loads(task["canonical_metrics_json"] or "{}")
                agreed = metrics.get("reload_agreed")
                if not isinstance(agreed, bool):
                    continue
                max_abs_diff = metrics.get("max_abs_diff")
                if type(max_abs_diff) not in (int, float) or not 0 <= max_abs_diff < float("inf"):
                    max_abs_diff = None
                reload_verification = {
                    "task_id": task["task_id"],
                    "reload_agreed": agreed,
                    "max_abs_diff": max_abs_diff,
                }
                break

        total = len(tasks)
        verified = by_status.get("verified", 0)
        status = s["status"]
        # A verified receipt can confirm a reload mismatch after all tasks have settled.
        if status == "completed" and reload_verification and not reload_verification["reload_agreed"]:
            status = "failed"
        return {
            "study_id": s["study_id"],
            "title": s["title"],
            "model_repo": s["model_repo"],
            "workflow_kind": s["workflow_kind"],
            "registered_by_email": s["registered_by_email"],
            "org_pubkey": s["org_pubkey"],
            "status": status,
            "reload_verification": reload_verification,
            "total_tasks": total,
            "verified_tasks": verified,
            "progress_pct": round((verified / total) * 100.0, 2) if total else 0.0,
            "counts_by_status": by_status,
            "stages": by_stage,
            "receipts": receipt_count,
            "active_leases": [
                {
                    "lease_id": l["lease_id"],
                    "task_id": l["task_id"],
                    "worker_id": l["worker_id"],
                    "host_id": l["host_id"],
                    "progress_pct": l["progress_pct"],
                    "stage_note": l["stage_note"],
                }
                for l in leases
            ],
            "workers": [
                {
                    "worker_id": w["worker_id"],
                    "host_id": w["host_id"],
                    "display_name": w["display_name"],
                    "tasks_completed": w["tasks_completed"],
                    "last_seen_at": w["last_seen_at"],
                    "limits": json.loads(w["limits_json"]),
                }
                for w in workers
            ],
        }
