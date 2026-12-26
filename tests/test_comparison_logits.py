from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save as save_st_bytes

from oblit_swarm import science
from oblit_swarm.spec import VerificationPolicy
from oblit_swarm.worker import SwarmWorker


@pytest.fixture
def measure_comparison(monkeypatch, tmp_path):
    shard = tmp_path / "model.safetensors"
    partition = SimpleNamespace(first_layer=0, end_layer=1, shards=[shard.name])
    study = SimpleNamespace(
        spec=SimpleNamespace(
            model=SimpleNamespace(num_hidden_layers=1, vocab_size=3, partitions=[partition]),
            workflow=SimpleNamespace(verification=VerificationPolicy(), eval_generate_tokens=0),
        )
    )
    payload = {
        "first_layer": 0,
        "end_layer": 1,
        "prompts": [{"id": "p0", "text": "A short prompt", "is_harmful": False}],
    }

    def measure(stage, candidate, reference, *, local_stock=False):
        class FakePartitionStage:
            def __init__(self, *args, **kwargs):
                self.logits = candidate
                if local_stock and "edited_overrides" not in kwargs:
                    self.logits = reference

            def forward(self, *args, **kwargs):
                return self.logits, {}

        monkeypatch.setattr(science, "PartitionStage", FakePartitionStage)
        reference_blob = None
        if reference is not None and not local_stock:
            reference_blob = save_st_bytes({"logits.p0": reference})
        if stage == "reload":
            _, metrics = science.run_reload_verify(
                study, {"export_dir": str(tmp_path)}, payload, None, reference_blob, fallback_shard_paths=[]
            )
        else:
            _, metrics = science.run_eval_partition(
                study,
                [shard],
                payload,
                edit_blob=None,
                predecessor_blob=None,
                stock_logits_blob=reference_blob,
                direct_overrides={"weight": torch.zeros(1)} if local_stock else None,
            )
        return metrics

    return measure


@pytest.mark.parametrize("stage", ["evaluate", "reload"])
@pytest.mark.parametrize("invalid_side", ["candidate", "reference"])
@pytest.mark.parametrize(
    "invalid_logits",
    [
        pytest.param(torch.tensor([0.0, float("nan"), 2.0]), id="nan"),
        pytest.param(torch.tensor([0.0, float("inf"), 2.0]), id="positive-infinity"),
        pytest.param(torch.tensor([0.0, float("-inf"), 2.0]), id="negative-infinity"),
        pytest.param(torch.tensor([0.0]), id="broadcastable"),
        pytest.param(torch.tensor([[0.0, 1.0, 2.0]]), id="extra-dimension"),
        pytest.param(torch.tensor([0.0, 1.0, 1e100], dtype=torch.float64), id="float32-overflow"),
    ],
)
def test_invalid_logits_are_rejected(measure_comparison, stage, invalid_side, invalid_logits):
    candidate = reference = torch.tensor([0.0, 1.0, 2.0])
    if invalid_side == "candidate":
        candidate = invalid_logits
    else:
        reference = invalid_logits
    with pytest.raises(ValueError, match=r"logits\.p0.*must have (shape|finite)"):
        measure_comparison(stage, candidate, reference)


def test_local_stock_logits_are_validated(measure_comparison):
    candidate = torch.tensor([0.0, 1.0, 2.0])
    reference = torch.tensor([0.0, float("nan"), 2.0])
    with pytest.raises(ValueError, match=r"stock logits\.p0 must have finite"):
        measure_comparison("evaluate", candidate, reference, local_stock=True)


def test_evaluation_without_reference_counts_degenerate_output(measure_comparison):
    candidate = torch.tensor([0.0, float("nan"), 2.0])
    metrics = measure_comparison("evaluate", candidate, None)
    assert metrics["degenerate_count"] == 1


def test_identical_logits_agree(measure_comparison):
    logits = torch.tensor([0.0, 1.0, 2.0])
    reload_metrics = measure_comparison("reload", logits, logits)
    assert reload_metrics["reload_agreed"] is True
    assert reload_metrics["max_abs_diff"] == 0.0
    eval_metrics = measure_comparison("evaluate", logits, logits)
    assert eval_metrics["kl_divergence"] == 0.0
    assert eval_metrics["spectral_certification"] == "GREEN"


@pytest.mark.parametrize("magnitude", [5.0, torch.finfo(torch.float32).max])
def test_mismatching_logits_produce_finite_metrics(measure_comparison, magnitude):
    candidate = torch.tensor([magnitude, 0.0, 0.0])
    reference = -candidate
    reload_metrics = measure_comparison("reload", candidate, reference)
    assert reload_metrics["reload_agreed"] is False
    assert reload_metrics["max_abs_diff"] == pytest.approx(2 * magnitude)
    assert reload_metrics["min_cosine"] == pytest.approx(-1.0)
    eval_metrics = measure_comparison("evaluate", candidate, reference)
    assert 0.75 < eval_metrics["kl_divergence"] < 30.0
    assert eval_metrics["spectral_certification"] == "RED"


def test_invalid_comparison_does_not_retry_the_same_task(monkeypatch, measure_comparison):
    def invalid_task(client):
        if worker.run_once.call_count > 1:
            pytest.fail("worker retried invalid model output")
        measure_comparison("reload", torch.zeros(3), torch.full((3,), float("nan")))

    worker = SimpleNamespace(
        ca_cert=True,
        register=Mock(),
        run_once=Mock(side_effect=invalid_task),
        _stop_event=Event(),
        _pause_event=Event(),
        poll_interval_s=0,
    )
    monkeypatch.setattr("oblit_swarm.worker.httpx.Client", lambda **kwargs: nullcontext())
    with pytest.raises(science.InvalidLogitsError, match="finite"):
        SwarmWorker.run_until_complete(worker)
    worker.run_once.assert_called_once()
