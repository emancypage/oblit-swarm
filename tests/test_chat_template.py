"""A chat template kept only in chat_template.jinja must reach the worker's tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

from oblit_swarm.crypto import KeyPair
from oblit_swarm.hf_planner import build_study_spec
from oblit_swarm.shard_cache import ShardCache
from oblit_swarm.spec import RoutingBlock, sign_study
from oblit_swarm.stage import encode_prompt, load_local_tokenizer
from test_spec_and_workflows import _sample_model_spec


def test_chat_template_file_is_fetched_and_applied(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    words = Tokenizer(models.WordLevel({"[UNK]": 0, "USER": 1, "hello": 2}, unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    words.save(str(source / "tokenizer.json"))
    (source / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    (source / "chat_template.jinja").write_text("USER {{ messages[0]['content'] }}", encoding="utf-8")

    model = _sample_model_spec().model_copy(update={"revision": "local"})
    spec = build_study_spec(title="Template", model=model, workflow_kind="tournament")
    study = sign_study(spec, RoutingBlock(trackers=["https://tracker.example"]), KeyPair.generate())
    tok_dir = ShardCache(tmp_path / "cache", max_bytes=1 << 26).ensure_tokenizer_dir(study, local_source_dir=source)

    ids = encode_prompt("hello", 3, tokenizer=load_local_tokenizer(tok_dir))

    assert ids.tolist() == [[1, 2]]
