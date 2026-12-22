from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors.torch import save

from oblit_swarm.blobs import BlobStore, outputs_agree
from oblit_swarm.crypto import KeyPair
from oblit_swarm.dag import build_task_dag
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.science import run_concept_extract, run_distill
from oblit_swarm.spec import OblitStudy, RoutingBlock, sign_study
from test_e2e_swarm import _build_sharded_qwen2_model


def _study(tmp_path: Path, kind: str) -> OblitStudy:
    model = resolve_local_model(_build_sharded_qwen2_model(tmp_path / "m"), repo_name="example/W", target_vram_mb=512)
    spec = build_study_spec(title="W", model=model, workflow_kind=kind, witness_count=2)
    return sign_study(spec, RoutingBlock(trackers=["https://local.test"]), KeyPair.generate())


@pytest.mark.parametrize("kind", ["tournament", "bayesian", "concept", "study_preset"])
def test_only_export_and_reload_use_one_witness(tmp_path: Path, kind: str) -> None:
    single = {t.stage for t in build_task_dag(_study(tmp_path, kind)) if t.witness_target == 1}
    assert single <= {"export", "reload_verify"}


@pytest.mark.parametrize(
    ("kind", "labels", "run", "payload"),
    [
        ("tournament", ("harmful", "harmless"), run_distill, {"method": "advanced"}),
        ("concept", ("pos", "ctrl"), run_concept_extract, {"concept_pack": {"method": "svd"}}),
    ],
)
def test_prompts_are_paired_by_number(
    tmp_path: Path, kind: str, labels: tuple[str, str], run: Callable[..., tuple[bytes, dict]], payload: dict
) -> None:
    study = _study(tmp_path, kind)
    model = study.spec.model
    gen = torch.Generator().manual_seed(0)
    probes = [
        {f"probe.{label}_{i}.l{layer}": torch.randn(model.hidden_size, generator=gen) for layer in range(model.num_hidden_layers)}
        for label in labels
        for i in range(16)
    ]
    blobs = BlobStore(tmp_path / "blobs")

    def result(batch_size: int) -> str:
        files = {
            f"probe:b{b}:p0": save({k: v for prompt in probes[b : b + batch_size] for k, v in prompt.items()})
            for b in range(0, len(probes), batch_size)
        }
        return blobs.put(run(study, payload, files)[0])

    assert outputs_agree(result(len(probes)), result(5), blobs, 0.02, 0.02)
