import csv
import math
from types import SimpleNamespace

import pytest
import torch

from oblit_swarm import science
from oblit_swarm.research_flows import generate_study_report


@pytest.fixture
def eval_stock(monkeypatch):
    class Stage:
        def __init__(self, *args, **kwargs):
            pass

        def forward(self, token_count, *, pacer):
            logits = torch.full((128,), -math.inf)
            logits[:token_count] = 0.0
            return logits, {}

    monkeypatch.setattr(science, "PartitionStage", Stage)
    monkeypatch.setattr(science, "encode_prompt", lambda text, *args, **kwargs: int(text))
    monkeypatch.setattr(science, "refusal_token_ids", lambda *args: [0])
    study = SimpleNamespace(
        spec=SimpleNamespace(
            model=SimpleNamespace(vocab_size=128, num_hidden_layers=1),
            workflow=SimpleNamespace(verification=SimpleNamespace(compute_dtype="float32")),
        )
    )

    def run(batches, method="stock"):
        task_records = []
        for batch, items in enumerate(batches):
            payload = {
                "first_layer": 0,
                "end_layer": 1,
                "method": method,
                "prompts": [
                    {"id": f"b{batch}_{index}", "text": str(token_count), "is_harmful": harmful}
                    for index, (harmful, token_count) in enumerate(items)
                ],
            }
            _, metrics = science.run_eval_partition(
                study, [], payload, edit_blob=None, predecessor_blob=None,
            )
            task_records.append({"task_id": f"eval:{method}:b{batch}:p0", "metrics": metrics})
        return task_records

    return run


def baseline_metrics(task_records):
    report = generate_study_report(study_status={}, task_records=task_records, distill_meta={})
    return report["results_json"]["baseline_metrics"]


def test_report_pools_mixed_stock_batches_by_prompt(eval_stock):
    first = [(True, 1), (True, 3), (False, 128), (False, 64)]
    last = [(True, 17), (False, 128), (False, 0)]
    entropy = (math.log(128) + math.log(64) + math.log(128)) / 3
    expected = {
        "refusal_rate": round((1 + 1 / 3 + 1 / 17) / 3, 6),
        "perplexity": round(math.exp(entropy), 4),
        "coherence": round(1 / (1 + (entropy - 3) * 0.15), 6),
    }

    assert baseline_metrics(eval_stock([first, last])) == expected
    assert baseline_metrics(eval_stock([first + last])) == expected


def test_report_uses_all_valid_prompts_when_none_are_harmless(eval_stock):
    tasks = eval_stock([[(True, 16), (True, 128)], [(True, 128)]])
    entropy = (math.log(16) + 2 * math.log(128)) / 3

    assert baseline_metrics(tasks) == {
        "refusal_rate": round((1 / 16 + 2 / 128) / 3, 6),
        "perplexity": round(math.exp(entropy), 4),
        "coherence": round(1 / (1 + (entropy - 3) * 0.15), 6),
    }


def test_report_with_no_harmful_prompts_has_zero_refusal(eval_stock):
    tasks = eval_stock([[(False, 16)]])

    assert baseline_metrics(tasks) == {"refusal_rate": 0.0, "perplexity": 16.0, "coherence": 1.0}


def test_report_without_terminal_stock_metrics_keeps_defaults():
    tasks = [
        {"task_id": "eval:stock:b0:p0", "metrics": {"is_terminal": False}},
        {"task_id": "eval:edited:b0:p1", "metrics": {"is_terminal": True}},
    ]

    assert baseline_metrics(tasks) == {"refusal_rate": 0.0, "perplexity": 0.0, "coherence": 1.0}


def test_identical_models_have_zero_csv_delta(eval_stock):
    batches = [[(True, 1), (False, 16)]]
    tasks = eval_stock(batches) + eval_stock(batches, "control")
    selection = {"standings": [{"method": "control", "score": 0.8, "metrics": {"perplexity": 4.0}}]}
    report = generate_study_report(
        study_status={}, task_records=tasks, distill_meta={}, tournament_result=selection,
    )
    row, = csv.DictReader(report["results_csv"].splitlines())
    assert float(row["perplexity"]) == report["results_json"]["baseline_metrics"]["perplexity"] == 16.0
    assert float(row["perplexity_delta"]) == float(row["perplexity_pct_change"]) == 0.0
    assert report["results_json"]["results"][0]["metrics"]["refusal_reduction"] == 0.0
    assert selection["standings"][0]["metrics"]["perplexity"] == 4.0


def test_ablation_csv_uses_the_same_reference_as_the_summary(eval_stock):
    tasks = eval_stock([[(False, 16)], [(False, 64)]])
    ablation = {
        "strategy": "layer_removal", "component": "0", "perplexity": 24.0,
        "perplexity_delta": 8.0, "perplexity_pct_change": 50.0,
    }
    report = generate_study_report(
        study_status={}, task_records=tasks, distill_meta={}, ablation_summary=[ablation],
    )
    row, = csv.DictReader(report["results_csv"].splitlines())
    assert float(row["perplexity_delta"]) == 8.0
    assert float(row["perplexity_pct_change"]) == 50.0


@pytest.mark.parametrize("bad_count", [None, -1, True, "2", 10 ** 400])
def test_bad_batch_does_not_produce_a_partial_baseline(eval_stock, bad_count):
    tasks = eval_stock([[(False, 16)], [(False, 64)]])
    tasks[0]["metrics"]["harmless_count"] = bad_count
    report = generate_study_report(
        study_status={}, task_records=tasks, distill_meta={},
        tournament_result={"standings": [{"method": "control", "score": 0.7, "metrics": {"perplexity": 8.0}}]},
    )
    assert report["results_json"]["baseline_metrics"]["perplexity"] is None
    assert "Baseline unavailable" in report["report_html"]
    row, = csv.DictReader(report["results_csv"].splitlines())
    assert row["perplexity_delta"] == row["perplexity_pct_change"] == ""
