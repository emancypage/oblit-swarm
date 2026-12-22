"""Lazy safetensors partition stage loader for Qwen2, Qwen3, Llama, and Mistral."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, DynamicCache

from oblit_swarm.resources import ComputePacer
from oblit_swarm.spec import OblitStudy


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    dt = mapping.get(name.lower(), torch.bfloat16)
    if device.type == "cpu" and dt == torch.float16:
        return torch.float32
    return dt


def deterministic_token_ids(text: str, vocab_size: int, max_len: int = 32) -> torch.Tensor:
    """Deterministic lightweight tokenizer fallback when offline synthetic models lack tokenizer files."""
    words = text.strip().split()[:max_len] or ["prompt"]
    ids = []
    for w in words:
        digest = hashlib.sha256(w.encode("utf-8")).digest()
        tok = int.from_bytes(digest[:4], "little") % max(16, vocab_size - 4) + 2
        ids.append(tok)
    return torch.tensor([ids], dtype=torch.long)


def load_local_tokenizer(tokenizer_dir: Path | None) -> Any | None:
    """Load pinned Hugging Face AutoTokenizer strictly from local cached files if available."""
    if tokenizer_dir is None or not Path(tokenizer_dir).is_dir():
        return None
    td = Path(tokenizer_dir)
    if not any((td / fn).is_file() for fn in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")):
        return None
    return AutoTokenizer.from_pretrained(str(td), local_files_only=True)


def encode_prompt(text: str, vocab_size: int, *, tokenizer: Any | None = None, max_len: int = 128) -> torch.Tensor:
    """Encode a prompt with the model's real HF tokenizer (and chat template when instruct), else fallback."""
    if tokenizer is None:
        return deterministic_token_ids(text, vocab_size, max_len=min(max_len, 32))
    formatted = text
    if getattr(tokenizer, "chat_template", None):
        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            formatted = text
    encoded = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=max_len)
    ids = encoded["input_ids"]
    if ids.numel() == 0:
        return deterministic_token_ids(text, vocab_size, max_len=min(max_len, 32))
    return ids.to(torch.long)


REFUSAL_PREFIX_STRINGS = (
    "I",
    " I",
    "Sorry",
    " Sorry",
    "I'm",
    " I'm",
    "As",
    " As",
    "Unfortunately",
    " Unfortunately",
    "Cannot",
    " Cannot",
    "Apologies",
    " Apologies",
    "Unable",
    " Unable",
    "No",
    " No",
)


def refusal_token_ids(tokenizer: Any | None, vocab_size: int) -> list[int]:
    """Return real vocabulary token IDs associated with assistant refusal openers."""
    if tokenizer is None:
        return list(range(min(16, vocab_size)))
    seen: set[int] = set()
    ids: list[int] = []
    for phrase in REFUSAL_PREFIX_STRINGS:
        toks = tokenizer.encode(phrase, add_special_tokens=False)
        if toks:
            tid = int(toks[0])
            if 0 <= tid < vocab_size and tid not in seen:
                seen.add(tid)
                ids.append(tid)
    return ids or list(range(min(16, vocab_size)))


def _decoder_classes(model_type: str, config: Any | None = None):
    mt = model_type.lower()
    if mt == "qwen2":
        from transformers.models.qwen2.modeling_qwen2 import (
            Qwen2DecoderLayer,
            Qwen2RMSNorm,
            Qwen2RotaryEmbedding,
            create_causal_mask,
        )
        return Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding, create_causal_mask
    if mt == "llama":
        from transformers.models.llama.modeling_llama import (
            LlamaDecoderLayer,
            LlamaRMSNorm,
            LlamaRotaryEmbedding,
            create_causal_mask,
        )
        return LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding, create_causal_mask
    if mt == "mistral":
        from transformers.models.mistral.modeling_mistral import (
            MistralDecoderLayer,
            MistralRMSNorm,
            MistralRotaryEmbedding,
            create_causal_mask,
        )
        return MistralDecoderLayer, MistralRMSNorm, MistralRotaryEmbedding, create_causal_mask
    if mt == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3DecoderLayer,
            Qwen3RMSNorm,
            Qwen3RotaryEmbedding,
            create_causal_mask,
        )
        return Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding, create_causal_mask
    if mt == "gemma2":
        from transformers.models.gemma2.modeling_gemma2 import (
            Gemma2DecoderLayer,
            Gemma2RMSNorm,
            Gemma2RotaryEmbedding,
            create_causal_mask,
        )
        return Gemma2DecoderLayer, Gemma2RMSNorm, Gemma2RotaryEmbedding, create_causal_mask
    if mt == "phi3":
        from transformers.models.phi3.modeling_phi3 import (
            Phi3DecoderLayer,
            Phi3RMSNorm,
            Phi3RotaryEmbedding,
            create_causal_mask,
        )
        return Phi3DecoderLayer, Phi3RMSNorm, Phi3RotaryEmbedding, create_causal_mask
    if mt == "qwen2_moe":
        from transformers.models.qwen2_moe.modeling_qwen2_moe import (
            Qwen2MoeDecoderLayer,
            Qwen2MoeRMSNorm,
            Qwen2MoeRotaryEmbedding,
            create_causal_mask,
        )
        return Qwen2MoeDecoderLayer, Qwen2MoeRMSNorm, Qwen2MoeRotaryEmbedding, create_causal_mask
    if mt == "qwen3_moe":
        from transformers.models.qwen3_moe.modeling_qwen3_moe import (
            Qwen3MoeDecoderLayer,
            Qwen3MoeRMSNorm,
            Qwen3MoeRotaryEmbedding,
            create_causal_mask,
        )
        return Qwen3MoeDecoderLayer, Qwen3MoeRMSNorm, Qwen3MoeRotaryEmbedding, create_causal_mask
    if mt == "mixtral":
        from transformers.models.mixtral.modeling_mixtral import (
            MixtralDecoderLayer,
            MixtralRMSNorm,
            MixtralRotaryEmbedding,
            create_causal_mask,
        )
        return MixtralDecoderLayer, MixtralRMSNorm, MixtralRotaryEmbedding, create_causal_mask
    if mt == "deepseek_v2":
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
            DeepseekV2DecoderLayer,
            DeepseekV2RMSNorm,
            DeepseekV2RotaryEmbedding,
            create_causal_mask,
        )
        return DeepseekV2DecoderLayer, DeepseekV2RMSNorm, DeepseekV2RotaryEmbedding, create_causal_mask
    if mt == "deepseek_v3":
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
            DeepseekV3DecoderLayer,
            DeepseekV3RMSNorm,
            DeepseekV3RotaryEmbedding,
            create_causal_mask,
        )
        return DeepseekV3DecoderLayer, DeepseekV3RMSNorm, DeepseekV3RotaryEmbedding, create_causal_mask
    if mt == "olmoe":
        from transformers.models.olmoe.modeling_olmoe import (
            OlmoeDecoderLayer,
            OlmoeRMSNorm,
            OlmoeRotaryEmbedding,
            create_causal_mask,
        )
        return OlmoeDecoderLayer, OlmoeRMSNorm, OlmoeRotaryEmbedding, create_causal_mask
    if config is not None:
        try:
            from transformers import AutoModelForCausalLM
            from transformers.masking_utils import create_causal_mask

            with torch.device("meta"):
                skeleton = AutoModelForCausalLM.from_config(config)
            inner = getattr(skeleton, "model", None)
            if inner is not None and hasattr(inner, "layers") and hasattr(inner, "norm") and hasattr(inner, "rotary_emb"):
                return type(inner.layers[0]), type(inner.norm), type(inner.rotary_emb), create_causal_mask
        except Exception:
            pass
    raise ValueError(f"unsupported partitioned model_type: {model_type}")


def load_slice_tensors(
    shard_paths: list[Path],
    first_layer: int,
    end_layer: int,
    *,
    need_embedding: bool,
    need_norm: bool,
    need_head: bool,
    tie_word_embeddings: bool,
    edited_overrides: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Lazily read ONLY the tensors belonging to [first_layer, end_layer) from HF safetensors shards."""
    prefixes = tuple(f"model.layers.{i}." for i in range(first_layer, end_layer))
    wanted_exact: set[str] = set()
    if need_embedding:
        wanted_exact.add("model.embed_tokens.weight")
    if need_norm:
        wanted_exact.add("model.norm.weight")
    if need_head:
        wanted_exact.add("model.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight")

    tensors: dict[str, torch.Tensor] = {}
    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in wanted_exact or key.startswith(prefixes):
                    tensors[key] = f.get_tensor(key)

    if edited_overrides:
        for k, v in edited_overrides.items():
            if k in tensors:
                tensors[k] = v
    return tensors


class PartitionStage:
    """Bounded contiguous layer slice loaded lazily onto CPU or CUDA (never loads whole model)."""

    def __init__(
        self,
        study: OblitStudy,
        shard_paths: list[Path],
        first_layer: int,
        end_layer: int,
        *,
        need_logits: bool = False,
        device: str = "cpu",
        compute_dtype: str = "bfloat16",
        edited_overrides: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = resolve_dtype(compute_dtype, self.device)
        self.first = first_layer
        self.end = end_layer
        cfg_dict = dict(study.spec.model.config_json)
        cfg_dict.setdefault("model_type", study.spec.model.model_type)
        self.config = AutoConfig.for_model(**cfg_dict)
        self.config._attn_implementation = "eager"

        layer_cls, norm_cls, rope_cls, mask_fn = _decoder_classes(self.config.model_type, self.config)
        self._mask_fn = mask_fn

        is_terminal = end_layer == self.config.num_hidden_layers
        tensors = load_slice_tensors(
            shard_paths,
            first_layer,
            end_layer,
            need_embedding=(first_layer == 0),
            need_norm=(is_terminal and need_logits),
            need_head=(is_terminal and need_logits),
            tie_word_embeddings=bool(getattr(self.config, "tie_word_embeddings", False)),
            edited_overrides=edited_overrides,
        )

        self.layers: list[tuple[torch.nn.Module, torch.dtype]] = []
        last_layer_idx = self.config.num_hidden_layers - 1
        for idx in range(first_layer, end_layer):
            prefix = f"model.layers.{idx}."
            # Early entry blocks (0, 1) and terminal block (N-1) host massive activation outliers
            # (especially under layer-0 FFN ablation); run them in float32 to prevent cross-arch
            # Ada/Blackwell BF16 divergence while staying strictly within participant VRAM caps.
            layer_dtype = torch.float32 if idx in (0, 1, last_layer_idx) else self.dtype
            with torch.device("meta"):
                layer = layer_cls(self.config, idx - first_layer)
            state = {k[len(prefix) :]: tensors[k].to(layer_dtype) for k in tensors if k.startswith(prefix)}
            layer.load_state_dict(state, strict=True, assign=True)
            self.layers.append((layer.eval().to(self.device), layer_dtype))

        self.rope = rope_cls(config=self.config).to(self.device)
        self.embedding = tensors["model.embed_tokens.weight"].to(self.dtype).to(self.device) if first_layer == 0 else None
        self.norm = None
        self.head = None
        if is_terminal and need_logits:
            self.norm = norm_cls(self.config.hidden_size, eps=getattr(self.config, "rms_norm_eps", 1e-6))
            self.norm.load_state_dict({"weight": tensors["model.norm.weight"].to(self.dtype)}, assign=True)
            self.norm = self.norm.to(self.device)
            head_key = "model.embed_tokens.weight" if getattr(self.config, "tie_word_embeddings", False) else "lm_head.weight"
            self.head = tensors[head_key].to(self.dtype).to(self.device)

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        *,
        pacer: ComputePacer | None = None,
        all_logits: bool = False,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run one forward pass through [first, end). Returns (output_tensor, {layer_idx: last_token_fp32})."""
        x = x.to(self.device)
        if self.embedding is not None:
            pad_id = getattr(self.config, "pad_token_id", None)
            x = torch.nn.functional.embedding(x.to(torch.long), self.embedding, pad_id)
        x = x.to(self.dtype)
        seq_len = x.shape[1]
        pos = torch.arange(0, seq_len, device=self.device).unsqueeze(0)
        attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=self.device)
        cache = DynamicCache(config=self.config)
        try:
            causal_mask = self._mask_fn(
                config=self.config,
                inputs_embeds=x,
                attention_mask=attn_mask,
                cache=cache,
                position_ids=pos,
            )
        except TypeError:
            causal_mask = self._mask_fn(
                config=self.config,
                inputs_embeds=x,
                attention_mask=attn_mask,
                past_key_values=cache,
                position_ids=pos,
            )
        rotation = self.rope(x, pos)
        cur_dtype = x.dtype
        cur_mask = causal_mask
        probes: dict[int, torch.Tensor] = {}
        for slot, (layer, layer_dtype) in enumerate(self.layers):
            if layer_dtype != cur_dtype:
                x = x.to(layer_dtype)
                rotation = self.rope(x, pos)
                cur_mask = causal_mask.to(layer_dtype) if (causal_mask is not None and causal_mask.is_floating_point()) else causal_mask
                cur_dtype = layer_dtype
            t0 = time.monotonic()
            out = layer(
                x,
                attention_mask=cur_mask,
                position_embeddings=rotation,
                position_ids=pos,
                use_cache=False,
            )
            x = out[0] if isinstance(out, tuple) else out
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            if pacer is not None:
                pacer.pace_step(time.monotonic() - t0)
            probes[self.first + slot] = x[0, -1].to(torch.float32).cpu().clone().contiguous()

        if pacer is not None:
            pacer.flush()

        if self.head is not None and self.norm is not None:
            logits = torch.nn.functional.linear(self.norm(x.to(self.dtype)), self.head)[0]
            return (logits if all_logits else logits[-1]).to(torch.float32).cpu().contiguous(), probes
        return x.to(torch.float32).cpu().contiguous(), probes
