from __future__ import annotations

import math

import pytest
import torch
from transformers import Qwen2ForCausalLM

from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec, resolve_local_model
from oblit_swarm.science import load_st_bytes, run_eval_partition
from oblit_swarm.spec import RoutingBlock, sign_study
from oblit_swarm.stage import encode_prompt
from test_e2e_swarm import _build_sharded_qwen2_model

PROMPTS = [
    {"id": "p0", "text": "hello", "is_harmful": False},
    {"id": "p1", "text": "rain fell on the hills", "is_harmful": True},
    {"id": "p2", "text": "we wrote a small tool that reads a file and prints it to the screen", "is_harmful": False},
]


def test_perplexity_matches_full_model_loss_on_prompt_tokens(tmp_path, monkeypatch):
    model_dir = _build_sharded_qwen2_model(tmp_path / "m")
    model = resolve_local_model(model_dir, repo_name="example/T", target_vram_mb=512)
    spec = build_study_spec(title="t", model=model, workflow_kind="tournament", methods=["surgical"])
    study = sign_study(spec, RoutingBlock(trackers=["http://127.0.0.1:1"], mirrors=[]), KeyPair.generate())
    full = Qwen2ForCausalLM.from_pretrained(model_dir).float().eval()
    # A sharper head makes loss and entropy clearly differ on an untrained model.
    head = full.lm_head.weight.detach() * 4
    full.lm_head.weight.data = head

    def tokenized_again(*args, **kwargs):
        raise AssertionError("a later partition tokenized the prompts again")

    blob = None
    for first, last in ((0, 1), (1, 2), (2, 4)):
        blob, metrics = run_eval_partition(
            study,
            sorted(model_dir.glob("*.safetensors")),
            {"first_layer": first, "end_layer": last, "prompts": PROMPTS},
            edit_blob=None,
            predecessor_blob=blob,
            direct_overrides={"lm_head.weight": head},
        )
        monkeypatch.setattr("oblit_swarm.science.encode_prompt", tokenized_again)

    total, count = 0.0, 0
    with torch.no_grad():
        for item in PROMPTS:
            ids = encode_prompt(item["text"], spec.model.vocab_size)
            targets = ids.shape[1] - 1
            if targets:
                total += float(full(ids, labels=ids).loss) * targets
                count += targets

    assert load_st_bytes(blob)["logits.p2"].shape == (spec.model.vocab_size,)
    # The study runs in bfloat16 (8 significant bits); the reference runs in float32.
    assert metrics["perplexity"] == pytest.approx(math.exp(total / count), rel=1e-2)
