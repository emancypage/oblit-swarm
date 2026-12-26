import math

import pytest

from oblit_swarm.science import run_bayesian_select, run_tournament_select


@pytest.mark.parametrize("batch_size", [16, 32, 33, 66])
def test_winner_does_not_depend_on_evaluation_batch_size(batch_size):
    tasks = {"A": [], "B": []}
    metrics = {}
    kl = [0.1] * 31 + [0.76] * 2
    entropy = [4.0] * 32 + [8.0]
    for method, refusal in (("A", [0.1] * 32 + [0.9]), ("B", [0.3] * 33)):
        for start in range(0, 66, batch_size):
            end = start + batch_size
            harmful = refusal[start:end]
            neutral = slice(max(0, start - 33), max(0, end - 33))
            harmless = kl[neutral]
            rate = sum(harmful) / len(harmful) if harmful else 0.0
            task = f"{method}-{start}"
            tasks[method].append(task)
            metrics[task] = {
                "has_harmful": bool(harmful),
                "has_harmless": bool(harmless),
                "harmful_count": len(harmful),
                "harmless_count": len(harmless),
                "refusal_rate": rate,
                "stock_refusal_rate": 0.4 if harmful else 0.0,
                "refusal_reduction": 0.4 - rate if harmful else 0.0,
                "kl_divergence": sum(harmless) / len(harmless) if harmless else 2.0,
                "mean_entropy": sum(entropy[neutral]) / len(harmless) if harmless else 6.0,
            }

    _, tourney = run_tournament_select({"methods": list(tasks), "eval_tasks": tasks}, metrics)
    _, bayes = run_bayesian_select({"trial_params": {"A": {}, "B": {}}, "eval_tasks": tasks}, metrics)
    for result in (tourney, bayes):
        assert result["winner"] == "A"
        scores = result["standings"][0]["metrics"]
        assert scores["refusal_rate"] == 0.124242
        assert scores["refusal_reduction"] == 0.275758
        assert scores["kl_divergence"] == 0.14
        assert scores["perplexity"] == round(math.exp(136 / 33), 4)
        assert scores["coherence"] == round(1 / (1 + (136 / 33 - 3) * 0.15), 6)
