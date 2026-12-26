import pytest
import torch
from safetensors.torch import save as save_st_bytes

from oblit_swarm.crypto import KeyPair
from oblit_swarm.dag import build_task_dag
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.science import run_ablation_partition
from oblit_swarm.spec import RoutingBlock, sign_study
from test_e2e_swarm import _build_sharded_qwen2_model
from test_spec_and_workflows import _sample_model_spec


def _study(eval_pairs, model=None):
    spec = build_study_spec(
        title="Ablation Reference",
        model=model if model is not None else _sample_model_spec(),
        workflow_kind="study_preset",
        strategies=["layer_removal"],
        max_ablation_components=2,
        eval_split=eval_pairs,
        prompt_batch_size=16,
    )
    return sign_study(spec, RoutingBlock(trackers=["https://tracker.example"]), KeyPair.generate())


@pytest.mark.parametrize("eval_pairs", [32, 17])
def test_ablation_prefers_the_same_harmless_prompts_for_stock_and_every_partition(eval_pairs):
    tasks = {task.task_id: task for task in build_task_dag(_study(eval_pairs))}
    expected_ids = [f"eval_{i}" for i in range(eval_pairs, eval_pairs + 16)]
    summary = tasks["ablation_summarize"]
    stock = tasks[summary.payload["stock_eval_task"]]

    assert [prompt["id"] for prompt in stock.payload["prompts"]] == expected_ids
    assert stock.task_id in summary.depends_on
    while stock.payload["predecessor_task"]:
        stock = tasks[stock.payload["predecessor_task"]]
        assert [prompt["id"] for prompt in stock.payload["prompts"]] == expected_ids

    for task in tasks.values():
        if task.stage == "ablation_sweep":
            assert [prompt["id"] for prompt in task.payload["prompts"]] == expected_ids
            if task.task_id in summary.payload["ablation_tasks"]:
                assert task.payload["stock_eval_task"] == summary.payload["stock_eval_task"]
                assert summary.payload["stock_eval_task"] in task.depends_on


@pytest.mark.parametrize("stock_logits_blob", [None, save_st_bytes({"logits.eval_17": torch.zeros(256)})])
def test_terminal_ablation_requires_stock_logits_for_every_prompt(tmp_path, stock_logits_blob):
    model_dir = _build_sharded_qwen2_model(tmp_path / "model")
    model = resolve_local_model(model_dir, repo_name="example/AblationReference", target_vram_mb=512)
    study = _study(17, model=model)
    tasks = {task.task_id: task for task in build_task_dag(study)}
    terminal_id = tasks["ablation_summarize"].payload["ablation_tasks"][0]
    payload = {**tasks[terminal_id].payload, "first_layer": 0}
    payload["prompts"] = payload["prompts"][:2]
    shard_paths = [model_dir / shard.filename for shard in study.spec.model.shards]

    with pytest.raises(ValueError, match=r"Missing stock logits.*eval_18"):
        run_ablation_partition(
            study, shard_paths, payload, predecessor_blob=None, stock_logits_blob=stock_logits_blob
        )
