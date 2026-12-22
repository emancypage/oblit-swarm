"""Direct Hugging Face / HTTP mirror safetensors shard cache with LRU disk cap."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import httpx

from oblit_swarm.spec import OblitStudy, ShardSpec

HF_RESOLVE_BASE = "https://huggingface.co"

TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.model",
    "generation_config.json",
    "chat_template.jinja",
)


class ShardCache:
    """Content-verified LRU cache for model shards enforcing participant disk_gb limit."""

    def __init__(self, root: Path, *, max_bytes: int) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(64 * 1024 * 1024, int(max_bytes))

    def set_max_bytes(self, max_bytes: int) -> None:
        self.max_bytes = max(64 * 1024 * 1024, int(max_bytes))
        self.enforce_budget(0)

    def _model_dir(self, study: OblitStudy) -> Path:
        safe_repo = study.spec.model.repo.replace("/", "__")
        return self.root / f"{safe_repo}@{study.spec.model.revision[:12]}"

    def _shard_path(self, study: OblitStudy, filename: str) -> Path:
        return self._model_dir(study) / filename

    def ensure_tokenizer_dir(
        self,
        study: OblitStudy,
        *,
        local_source_dir: Path | None = None,
        hf_token: str | None = None,
        ca_cert: str | bool = True,
    ) -> Path | None:
        """Fetch and cache the model's tokenizer files from local_source_dir, mirrors, or HF Hub."""
        tok_dir = self._model_dir(study) / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        if any((tok_dir / fn).is_file() for fn in ("tokenizer.json", "tokenizer.model", "vocab.json")):
            return tok_dir

        headers: dict[str, str] = {}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

        fetched_any = False
        for fn in TOKENIZER_FILENAMES:
            dst = tok_dir / fn
            if dst.is_file():
                fetched_any = True
                continue
            if local_source_dir is not None:
                src = Path(local_source_dir) / fn
                if src.is_file():
                    dst.write_bytes(src.read_bytes())
                    fetched_any = True
                    continue
            urls = [f"{m.rstrip('/')}/{fn}" for m in study.routing.mirrors]
            if study.spec.model.revision != "local":
                urls.append(f"{HF_RESOLVE_BASE}/{study.spec.model.repo}/resolve/{study.spec.model.revision}/{fn}")
            for url in urls:
                try:
                    with httpx.Client(timeout=httpx.Timeout(10.0, read=30.0), follow_redirects=True, verify=ca_cert) as client:
                        resp = client.get(url, headers=headers)
                        if resp.status_code == 200 and resp.content:
                            dst.write_bytes(resp.content)
                            fetched_any = True
                            break
                except Exception:
                    continue

        if fetched_any and any((tok_dir / fn).is_file() for fn in ("tokenizer.json", "tokenizer.model", "vocab.json")):
            return tok_dir
        return None

    def list_cached_filenames(self, study: OblitStudy) -> list[str]:
        """Return filenames of verified shards currently on disk for locality-aware polling."""
        hits: list[str] = []
        for shard in study.spec.model.shards:
            p = self._shard_path(study, shard.filename)
            if p.is_file() and p.stat().st_size == shard.size_bytes:
                hits.append(shard.filename)
        return hits

    def total_bytes(self) -> int:
        total = 0
        for p in self.root.rglob("*.safetensors"):
            if p.is_file():
                total += p.stat().st_size
        return total

    def enforce_budget(self, incoming_bytes: int, *, protected: set[Path] | None = None) -> None:
        """Evict least-recently-used shards until total_bytes + incoming_bytes <= max_bytes."""
        protected = protected or set()
        files = [p for p in self.root.rglob("*.safetensors") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        if total + incoming_bytes <= self.max_bytes:
            return
        files.sort(key=lambda p: p.stat().st_atime)
        for p in files:
            if total + incoming_bytes <= self.max_bytes:
                break
            if p in protected:
                continue
            sz = p.stat().st_size
            try:
                p.unlink()
                total -= sz
            except OSError:
                pass

    def _candidate_urls(self, study: OblitStudy, shard: ShardSpec) -> list[str]:
        urls: list[str] = []
        for mirror in study.routing.mirrors:
            urls.append(f"{mirror.rstrip('/')}/{shard.filename}")
        if shard.url:
            urls.append(shard.url)
        else:
            urls.append(
                f"{HF_RESOLVE_BASE}/{study.spec.model.repo}/resolve/{study.spec.model.revision}/{shard.filename}"
            )
        return urls

    def ensure_shard(
        self,
        study: OblitStudy,
        filename: str,
        *,
        local_source_dir: Path | None = None,
        hf_token: str | None = None,
        protected: set[Path] | None = None,
        ca_cert: str | bool = True,
    ) -> Path:
        """Return local path to a SHA-256 verified safetensors shard, downloading with resume if needed."""
        shard = study.shard_by_name(filename)
        target = self._shard_path(study, filename)
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.is_file() and target.stat().st_size == shard.size_bytes:
            if _verify_sha256(target, shard.sha256):
                os.utime(target, None)
                return target
            target.unlink(missing_ok=True)

        self.enforce_budget(shard.size_bytes, protected=protected)

        # Optional local mirror directory shortcut (offline tests or pre-seeded cache).
        if local_source_dir is not None:
            src = Path(local_source_dir) / filename
            if src.is_file() and _verify_sha256(src, shard.sha256):
                target.write_bytes(src.read_bytes())
                return target

        part = target.with_suffix(target.suffix + ".part")
        headers: dict[str, str] = {}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

        last_err: Exception | None = None
        for url in self._candidate_urls(study, shard):
            try:
                _download_with_resume(url, part, shard.size_bytes, headers=headers, ca_cert=ca_cert)
                if not _verify_sha256(part, shard.sha256):
                    part.unlink(missing_ok=True)
                    raise ValueError(f"SHA-256 mismatch for {filename} from {url}")
                part.replace(target)
                os.utime(target, None)
                return target
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"failed to fetch verified shard {filename}: {last_err}") from last_err


def _verify_sha256(path: Path, expected_hex: str) -> bool:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower() == expected_hex.lower()


def _download_with_resume(
    url: str,
    dest: Path,
    expected_size: int,
    *,
    headers: dict[str, str],
    ca_cert: str | bool = True,
) -> None:
    existing = dest.stat().st_size if dest.exists() else 0
    if existing > expected_size:
        dest.unlink(missing_ok=True)
        existing = 0
    if existing == expected_size:
        return

    req_headers = dict(headers)
    mode = "wb"
    if existing > 0:
        req_headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    with httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True, verify=ca_cert) as client:
        with client.stream("GET", url, headers=req_headers) as resp:
            if resp.status_code == 200 and existing > 0:
                mode = "wb"
                existing = 0
            elif resp.status_code not in (200, 206):
                resp.raise_for_status()
            with dest.open(mode) as f:
                for chunk in resp.iter_bytes(chunk_size=1 << 20):
                    f.write(chunk)
                    if time.monotonic() < 0:
                        break
