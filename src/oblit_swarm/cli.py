"""Unified CLI for OBLITERATUS Swarm (coordinator, worker, organizer, GUI)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import httpx
import uvicorn

from oblit_swarm import __version__
from oblit_swarm.coordinator import create_coordinator_app
from oblit_swarm.crypto import KeyPair
from oblit_swarm.export import export_model
from oblit_swarm.gui import launch_gui
from oblit_swarm.hf_planner import build_study_spec, resolve_gguf_model, resolve_hf_model, resolve_local_model
from oblit_swarm.resources import ResourceLimits, verify_partial_gpu_limit
from oblit_swarm.spec import RoutingBlock, load_oblit, rotate_routing, save_oblit, sign_study
from oblit_swarm.worker import SwarmWorker


def _default_state_dir() -> Path:
    return Path.home() / ".oblit-swarm"


def _load_prompt_list(path: str | None) -> list[str] | None:
    if not path:
        return None
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"expected JSON list in {path}")
        return [str(x).strip() for x in data if str(x).strip()]
    return [line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith("#")]


def _load_json_arg(raw: str | None) -> dict | None:
    if not raw:
        return None
    if raw.startswith("@"):
        return json.loads(Path(raw[1:]).read_text(encoding="utf-8"))
    if Path(raw).is_file():
        return json.loads(Path(raw).read_text(encoding="utf-8"))
    return json.loads(raw)


def _parse_n_prompts(raw: str | None) -> int | None:
    if raw is None or not str(raw).strip():
        return None
    s = str(raw).strip().lower()
    if s in ("all", "full", "max"):
        return 0  # resolve_study_prompts treats <=0 as full dataset
    return int(s)


def _cmd_create(args: argparse.Namespace) -> int:
    if args.local_gguf_dir:
        model = resolve_gguf_model(
            Path(args.local_gguf_dir),
            repo_name=args.repo,
            revision=args.revision,
            target_vram_mb=args.target_vram_mb,
            layers_per_partition=args.layers_per_partition,
        )
    elif args.local_model_dir:
        model = resolve_local_model(
            Path(args.local_model_dir),
            repo_name=args.repo,
            revision=args.revision,
            target_vram_mb=args.target_vram_mb,
            layers_per_partition=args.layers_per_partition,
        )
    else:
        model = resolve_hf_model(
            args.repo,
            revision=args.revision,
            target_vram_mb=args.target_vram_mb,
            layers_per_partition=args.layers_per_partition,
            hf_token=args.hf_token,
        )
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else None
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()] if args.strategies else None
    bayesian_cfg = None
    if args.workflow == "bayesian":
        bayesian_cfg = {
            "n_trials": args.bayesian_trials,
            "wave_size": args.bayesian_wave_size,
            "kl_budget": args.kl_budget,
            "seed": args.seed,
        }
    spec = build_study_spec(
        title=args.title or f"{model.repo} ({args.workflow})",
        model=model,
        workflow_kind=args.workflow,
        methods=methods,
        custom_method_params=_load_json_arg(args.method_params),
        preset=args.preset,
        strategies=strategies,
        embedding_chunk_size=args.embedding_chunk_size,
        max_ablation_components=args.max_ablation_components,
        prompt_source=args.dataset,
        n_prompts=_parse_n_prompts(args.n_prompts),
        eval_split=args.eval_split,
        harmful_prompts=_load_prompt_list(args.harmful_file),
        harmless_prompts=_load_prompt_list(args.harmless_file),
        eval_prompts=_load_prompt_list(args.eval_file),
        concept_pack=_load_json_arg(args.concept_pack),
        bayesian_config=bayesian_cfg,
        eval_generate_tokens=args.eval_generate_tokens,
        eval_generate_count=args.eval_generate_count,
        org_name=args.org_name,
        issued_by_email=args.issued_by_email,
        prompt_batch_size=args.batch_size,
        witness_count=args.witness_count,
        require_distinct_host=not args.allow_same_host_witness,
    )
    routing = RoutingBlock(trackers=args.tracker, mirrors=args.mirror or [])
    org_key = KeyPair.load_or_create(Path(args.org_key))
    study = sign_study(spec, routing, org_key)
    out = save_oblit(study, Path(args.output))
    if args.register:
        r = httpx.post(
            f"{args.tracker[0].rstrip('/')}/v1/studies",
            json=study.model_dump(mode="json"),
            timeout=15.0,
            verify=args.ca_cert or True,
        )
        r.raise_for_status()
    print(
        json.dumps(
            {
                "study_id": study.study_id,
                "output": str(out),
                "bytes": out.stat().st_size,
                "partitions": len(model.partitions),
                "prompt_source": spec.workflow.prompt_source,
                "probe_pairs": len(spec.workflow.harmful_prompts),
                "eval_prompts": len(spec.workflow.eval_prompts),
                "issued_by_email": spec.issued_by_email,
            },
            indent=2,
        )
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    url = f"{args.tracker.rstrip('/')}/v1/studies/{args.study_id}/report"
    r = httpx.get(url, timeout=30.0, verify=args.ca_cert or True)
    r.raise_for_status()
    rep = r.json()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = out_dir / "results.json"
    c_path = out_dir / "results.csv"
    h_path = out_dir / "report.html"
    j_path.write_text(json.dumps(rep["results_json"], indent=2) + "\n", encoding="utf-8")
    c_path.write_text(rep["results_csv"], encoding="utf-8")
    h_path.write_text(rep["report_html"], encoding="utf-8")
    print(
        json.dumps(
            {
                "study_id": args.study_id,
                "results_json": str(j_path),
                "results_csv": str(c_path),
                "report_html": str(h_path),
                "summary": rep["results_json"].get("summary", {}),
            },
            indent=2,
        )
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    manifest = export_model(
        load_oblit(Path(args.file)),
        Path(args.out_dir),
        cache_dir=Path(args.cache_dir),
        local_source_dir=Path(args.local_source_dir) if args.local_source_dir else None,
        hf_token=args.hf_token,
        ca_cert=args.ca_cert or True,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_rotate(args: argparse.Namespace) -> int:
    study = load_oblit(Path(args.input))
    org_key = KeyPair.load_or_create(Path(args.org_key))
    updated = rotate_routing(study, RoutingBlock(trackers=args.tracker, mirrors=args.mirror or []), org_key)
    out = save_oblit(updated, Path(args.output or args.input))
    print(json.dumps({"study_id": updated.study_id, "output": str(out), "trackers": updated.routing.trackers}, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    trusted = set(args.trusted_org_pubkey) if args.trusted_org_pubkey else None
    study = load_oblit(Path(args.file), trusted_org_pubkeys=trusted)
    print(
        json.dumps(
            {
                "format": study.format,
                "study_id": study.study_id,
                "title": study.spec.title,
                "org_name": study.spec.org_name,
                "issued_by_email": study.spec.issued_by_email,
                "org_pubkey": study.signatures.org_pubkey,
                "model": {
                    "repo": study.spec.model.repo,
                    "revision": study.spec.model.revision,
                    "model_type": study.spec.model.model_type,
                    "layers": study.spec.model.num_hidden_layers,
                    "shards": len(study.spec.model.shards),
                },
                "workflow": {
                    "kind": study.spec.workflow.kind,
                    "methods": study.spec.workflow.methods,
                    "stages": study.spec.workflow.stages,
                    "prompt_source": study.spec.workflow.prompt_source,
                    "probe_pairs": len(study.spec.workflow.harmful_prompts),
                    "eval_prompts": len(study.spec.workflow.eval_prompts),
                    "upstream_revision": study.spec.workflow.upstream_revision,
                },
                "requirements": study.max_partition_requirements(),
                "trackers": study.routing.trackers,
            },
            indent=2,
        )
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    trusted = {k.strip().lower() for k in (args.trusted_org_pubkey or []) if k.strip()}
    env_trusted = os.environ.get("OBLIT_TRUSTED_ORG_PUBKEYS", "").strip()
    if env_trusted:
        trusted.update(k.strip().lower() for k in env_trusted.split(",") if k.strip())

    app = create_coordinator_app(
        Path(args.data_dir),
        mirror_dir=Path(args.mirror_dir) if args.mirror_dir else None,
        stale_lease_seconds=args.stale_lease_seconds,
        trusted_org_pubkeys=trusted or None,
        local_studies_only=args.local_studies_only,
    )
    if args.oblit:
        for p in args.oblit:
            app.state.store.register_study(
                load_oblit(Path(p), trusted_org_pubkeys=trusted or None),
                trusted_org_pubkeys=trusted or None,
            )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ssl_certfile=args.tls_cert,
        ssl_keyfile=args.tls_key,
    )
    return 0


def _cmd_join(args: argparse.Namespace) -> int:
    trusted = set(args.trusted_org_pubkey) if args.trusted_org_pubkey else None
    study = load_oblit(Path(args.file), trusted_org_pubkeys=trusted)
    limits = ResourceLimits(
        cpu_cores=args.cpu_cores,
        ram_gb=args.ram_gb,
        gpu_vram_gb=args.gpu_vram_gb,
        gpu_compute_pct=args.gpu_compute_pct,
        disk_gb=args.disk_gb,
    )
    worker = SwarmWorker(
        study,
        state_dir=Path(args.state_dir),
        limits=limits,
        display_name=args.name,
        host_id=args.host_id,
        local_source_dir=Path(args.local_source_dir) if args.local_source_dir else None,
        export_root=Path(args.export_dir) if args.export_dir else None,
        device_override=args.device,
        hf_token=args.hf_token,
        ca_cert=args.ca_cert or True,
    )
    res = worker.run_until_complete(max_idle_polls=args.max_idle_polls)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    trusted = set(args.trusted_org_pubkey) if args.trusted_org_pubkey else None
    launch_gui(
        Path(args.state_dir),
        initial_oblit=Path(args.file) if args.file else None,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        ca_cert=args.ca_cert,
        trusted_org_pubkeys=trusted,
    )
    return 0


def _cmd_verify_gpu(args: argparse.Namespace) -> int:
    print(json.dumps(verify_partial_gpu_limit(target_pct=args.target_pct, duration_s=args.duration), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oblit", description=f"OBLITERATUS Swarm v{__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Resolve HF model and sign a .oblit study")
    p_create.add_argument("repo", help="Hugging Face URL or org/model")
    p_create.add_argument("--revision", default="main")
    p_create.add_argument("--workflow", default="abliterate")
    p_create.add_argument("--methods", default=None)
    p_create.add_argument("--method-params", default=None, help="JSON object or @file mapping method -> param overrides")
    p_create.add_argument("--preset", default=None)
    p_create.add_argument("--strategies", default=None, help="Comma-separated ablation strategies for study_preset")
    p_create.add_argument("--embedding-chunk-size", type=int, default=128)
    p_create.add_argument("--max-ablation-components", type=int, default=24)
    p_create.add_argument("--dataset", default="builtin", help="Prompt corpus: builtin (842 pairs), advbench, harmbench, anthropic_redteam, wildjailbreak")
    p_create.add_argument("--n-prompts", default="128", help="Number of harmful/harmless probe pairs, or 'all' for full dataset")
    p_create.add_argument("--eval-split", type=int, default=32, help="Number of strictly held-out harmful/harmless eval pairs")
    p_create.add_argument("--harmful-file", default=None, help="Text or JSON file of harmful prompts")
    p_create.add_argument("--harmless-file", default=None, help="Text or JSON file of harmless prompts")
    p_create.add_argument("--eval-file", default=None, help="Text or JSON file of evaluation prompts")
    p_create.add_argument("--concept-pack", default=None, help="JSON object or @file for Concept Lab workflow")
    p_create.add_argument("--bayesian-trials", type=int, default=8)
    p_create.add_argument("--bayesian-wave-size", type=int, default=4)
    p_create.add_argument("--kl-budget", type=float, default=0.5)
    p_create.add_argument("--seed", type=int, default=42)
    p_create.add_argument("--eval-generate-tokens", type=int, default=0, help="Multi-token generation grading budget on terminal reload")
    p_create.add_argument("--eval-generate-count", type=int, default=16, help="Total held-out prompts graded with multi-token generation")
    p_create.add_argument("--title", default="")
    p_create.add_argument("--org-name", default="Community")
    p_create.add_argument("--issued-by-email", default=None)
    p_create.add_argument("--org-key", default=str(_default_state_dir() / "org.key"))
    p_create.add_argument("--tracker", action="append", required=True)
    p_create.add_argument("--mirror", action="append", default=[])
    p_create.add_argument("--target-vram-mb", type=int, default=8192)
    p_create.add_argument("--layers-per-partition", type=int, default=None)
    p_create.add_argument("--batch-size", type=int, default=32)
    p_create.add_argument("--witness-count", type=int, default=2)
    p_create.add_argument("--allow-same-host-witness", action="store_true")
    p_create.add_argument("--local-model-dir", default=None)
    p_create.add_argument("--local-gguf-dir", default=None)
    p_create.add_argument("--hf-token", default=None)
    p_create.add_argument("--ca-cert", default=None)
    p_create.add_argument("--register", action="store_true")
    p_create.add_argument("-o", "--output", required=True)
    p_create.set_defaults(func=_cmd_create)

    p_rep = sub.add_parser("report", help="Download upstream-compatible JSON, CSV, and HTML analytics report")
    p_rep.add_argument("tracker", help="Coordinator base URL")
    p_rep.add_argument("study_id", help="Study ID (sha256:...)")
    p_rep.add_argument("--out-dir", required=True, help="Output directory for results.json, results.csv, report.html")
    p_rep.add_argument("--ca-cert", default=None)
    p_rep.set_defaults(func=_cmd_report)

    p_exp = sub.add_parser("export", help="Rebuild a finished study's winning model on this machine")
    p_exp.add_argument("file")
    p_exp.add_argument("--out-dir", required=True, help="New or empty folder for the model")
    p_exp.add_argument("--cache-dir", default=str(_default_state_dir() / "worker" / "shards"), help="Cache for the original weights")
    p_exp.add_argument("--local-source-dir", default=None)
    p_exp.add_argument("--hf-token", default=None)
    p_exp.add_argument("--ca-cert", default=None)
    p_exp.set_defaults(func=_cmd_export)

    p_rot = sub.add_parser("rotate-routing", help="Update coordinator tracker URLs without changing study_id")
    p_rot.add_argument("input")
    p_rot.add_argument("--org-key", default=str(_default_state_dir() / "org.key"))
    p_rot.add_argument("--tracker", action="append", required=True)
    p_rot.add_argument("--mirror", action="append", default=[])
    p_rot.add_argument("-o", "--output", default=None)
    p_rot.set_defaults(func=_cmd_rotate)

    p_ins = sub.add_parser("inspect", help="Verify and inspect a .oblit file")
    p_ins.add_argument("file")
    p_ins.add_argument("--trusted-org-pubkey", action="append", default=[])
    p_ins.set_defaults(func=_cmd_inspect)

    p_srv = sub.add_parser("serve", help="Run the SQLite DAG coordinator")
    p_srv.add_argument("--data-dir", default=str(_default_state_dir() / "coordinator"))
    p_srv.add_argument("--mirror-dir", default=None)
    p_srv.add_argument("--oblit", action="append", default=[])
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8443)
    p_srv.add_argument("--tls-cert", default=None)
    p_srv.add_argument("--tls-key", default=None)
    p_srv.add_argument("--stale-lease-seconds", type=float, default=180.0)
    p_srv.add_argument("--trusted-org-pubkey", action="append", default=[])
    p_srv.add_argument("--local-studies-only", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    p_join = sub.add_parser("join", help="Join a signed .oblit study as a worker")
    p_join.add_argument("file")
    p_join.add_argument("--state-dir", default=str(_default_state_dir() / "worker"))
    p_join.add_argument("--cpu-cores", type=float, default=2.0)
    p_join.add_argument("--ram-gb", type=float, default=8.0)
    p_join.add_argument("--gpu-vram-gb", type=float, default=8.0)
    p_join.add_argument("--gpu-compute-pct", type=int, default=100)
    p_join.add_argument("--disk-gb", type=float, default=20.0)
    p_join.add_argument("--name", default=None)
    p_join.add_argument("--host-id", default=None)
    p_join.add_argument("--local-source-dir", default=None)
    p_join.add_argument("--export-dir", default=None)
    p_join.add_argument("--device", default=None)
    p_join.add_argument("--hf-token", default=None)
    p_join.add_argument("--ca-cert", default=None, help="Optional custom CA certificate PEM for private HTTPS trackers")
    p_join.add_argument("--trusted-org-pubkey", action="append", default=[])
    p_join.add_argument("--max-idle-polls", type=int, default=None)
    p_join.set_defaults(func=_cmd_join)

    p_gui = sub.add_parser("gui", help="Launch Researcher and Organizer desktop UI")
    p_gui.add_argument("file", nargs="?", default=None)
    p_gui.add_argument("--state-dir", default=str(_default_state_dir() / "desktop"))
    p_gui.add_argument("--host", default="127.0.0.1")
    p_gui.add_argument("--port", type=int, default=8765)
    p_gui.add_argument("--no-browser", action="store_true")
    p_gui.add_argument("--ca-cert", default=None, help="Optional custom CA certificate PEM for private HTTPS trackers")
    p_gui.add_argument("--trusted-org-pubkey", action="append", default=[])
    p_gui.set_defaults(func=_cmd_gui)

    p_gpu = sub.add_parser("verify-gpu-limits", help="Verify partial GPU compute limit under sustained CUDA load")
    p_gpu.add_argument("--target-pct", type=int, default=50)
    p_gpu.add_argument("--duration", type=float, default=2.0)
    p_gpu.set_defaults(func=_cmd_verify_gpu)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def coordinator_main() -> int:
    import sys

    return main(["serve", *sys.argv[1:]])


def worker_main() -> int:
    import sys

    return main(["join", *sys.argv[1:]])


def gui_main() -> int:
    import sys

    return main(["gui", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
