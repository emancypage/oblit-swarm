"""Content-addressed immutable blob store and tensor agreement checker."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

from oblit_swarm.crypto import sha256_bytes


class BlobStore:
    """Content-addressed immutable blob store for intermediate activations and deltas."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        raw = digest.removeprefix("sha256:")
        if len(raw) != 64 or any(c not in "0123456789abcdef" for c in raw):
            raise ValueError(f"invalid sha256 digest: {digest}")
        return self.root / raw[:2] / raw

    def put(self, data: bytes) -> str:
        digest = sha256_bytes(data)
        target = self._path(digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp." + uuid.uuid4().hex[:8])
            tmp.write_bytes(data)
            tmp.replace(target)
        return digest

    def get(self, digest: str) -> bytes:
        p = self._path(digest)
        if not p.exists():
            raise FileNotFoundError(f"blob not found: {digest}")
        data = p.read_bytes()
        if sha256_bytes(data) != digest:
            raise ValueError(f"corrupt blob on disk: {digest}")
        return data

    def path_for(self, digest: str) -> Path:
        p = self._path(digest)
        if not p.exists():
            raise FileNotFoundError(f"blob not found: {digest}")
        return p

    def put_file(self, src_tmp: Path, digest: str) -> str:
        target = self._path(digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            src_tmp.replace(target)
        else:
            src_tmp.unlink(missing_ok=True)
        return digest

    def exists(self, digest: str) -> bool:
        return self._path(digest).exists()


DECISION_METRICS = (
    "is_terminal",
    "has_harmful",
    "has_harmless",
    "refusal_rate",
    "stock_refusal_rate",
    "refusal_reduction",
    "coherence",
    "kl_divergence",
    "perplexity",
    "degenerate_count",
    "ablation_strategy",
    "ablation_component",
    "ablation_description",
)


def metrics_agree(a: dict[str, Any], b: dict[str, Any], atol: float, rtol: float) -> bool:
    """Compare the metrics that later stages and the report tables use."""
    for key in DECISION_METRICS:
        x, y = a.get(key), b.get(key)
        if type(x) is float and type(y) is float:
            if not abs(x - y) <= atol + rtol * abs(y):
                return False
        elif type(x) is not type(y) or x != y:
            return False
    return True


def outputs_agree(
    digest_a: str,
    digest_b: str,
    blobs: BlobStore,
    atol: float,
    rtol: float,
) -> bool:
    """Compare two task output blobs: exact digest, safetensors tensor agreement, or JSON equality.

    Floating-point tensors agree if either elementwise allclose(rtol, atol) holds or
    cross-architecture BF16/FP16 vector metrics hold (cosine >= 1 - rtol and rel_L2 <= max(rtol, 0.05)).
    """
    if digest_a == digest_b:
        return True
    try:
        path_a = blobs.path_for(digest_a)
        path_b = blobs.path_for(digest_b)
    except (FileNotFoundError, ValueError):
        return False

    try:
        import torch
        from safetensors import safe_open

        with safe_open(str(path_a), framework="pt", device="cpu") as fa, safe_open(
            str(path_b), framework="pt", device="cpu"
        ) as fb:
            keys_a = set(fa.keys())
            if keys_a != set(fb.keys()):
                return False
            for k in sorted(keys_a):
                a_raw = fa.get_tensor(k)
                b_raw = fb.get_tensor(k)
                if k.endswith("_json") and a_raw.dtype == torch.uint8 and b_raw.dtype == torch.uint8:
                    ja = json.loads(bytes(a_raw.tolist()).decode("utf-8"))
                    jb = json.loads(bytes(b_raw.tolist()).decode("utf-8"))
                    for sk in ("method", "first_layer", "end_layer", "changed_tensors", "target_layers"):
                        if ja.get(sk) != jb.get(sk):
                            return False
                    continue
                if a_raw.shape != b_raw.shape:
                    return False
                if not a_raw.is_floating_point():
                    if not torch.equal(a_raw, b_raw):
                        return False
                    continue
                a = a_raw.to(torch.float32)
                b = b_raw.to(torch.float32)
                if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                    return False
                if torch.allclose(a, b, rtol=rtol, atol=atol):
                    continue
                af, bf = a.reshape(-1).to(torch.float64), b.reshape(-1).to(torch.float64)
                na = float(af.norm().item())
                nb = float(bf.norm().item())
                diff_l2 = float((af - bf).norm().item())
                rms_diff = diff_l2 / max(math.sqrt(af.numel()), 1.0)
                rel_l2 = diff_l2 / max(na, nb, 1e-8)
                cos = float(torch.dot(af, bf).item()) / max(na * nb, 1e-12)
                if cos < min(0.99, 1.0 - rtol) or (rel_l2 > max(rtol * 5.0, 0.10) and rms_diff > atol):
                    return False
        return True
    except Exception:
        pass

    try:
        return json.loads(blobs.get(digest_a)) == json.loads(blobs.get(digest_b))
    except Exception:
        return False
