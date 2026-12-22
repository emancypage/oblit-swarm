"""Lean .oblit manifest schema, signing, routing rotation, and verification."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from oblit_swarm import OBLIT_FORMAT, UPSTREAM_OBLITERATUS_REVISION
from oblit_swarm.crypto import KeyPair, canonical_json, sha256_bytes, verify_object
from oblit_swarm.workflows import WORKFLOW_DEFINITIONS

SPEC_SIG_DOMAIN = "oblit.study.v1.spec"
ROUTING_SIG_DOMAIN = "oblit.study.v1.routing"


class ShardSpec(BaseModel):
    """One immutable Hugging Face safetensors shard pinned by SHA-256."""

    filename: str
    size_bytes: int = Field(gt=0)
    sha256: str = Field(min_length=64, max_length=64)
    url: str | None = None


class PartitionSpec(BaseModel):
    """Contiguous transformer layer slice assigned as an atomic compute unit."""

    index: int = Field(ge=0)
    first_layer: int = Field(ge=0)
    end_layer: int = Field(gt=0)
    includes_embedding: bool = False
    includes_lm_head: bool = False
    shards: list[str] = Field(min_length=1)
    weight_bytes: int = Field(gt=0)
    estimated_vram_mb: int = Field(gt=0)
    estimated_ram_mb: int = Field(gt=0)
    estimated_disk_mb: int = Field(gt=0)


class ModelSpec(BaseModel):
    """Immutable pinned Hugging Face model identity and partition layout."""

    repo: str
    revision: str
    model_type: str
    num_hidden_layers: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    tie_word_embeddings: bool = False
    torch_dtype: str = "bfloat16"
    config_json: dict[str, Any] = Field(default_factory=dict)
    shards: list[ShardSpec] = Field(min_length=1)
    partitions: list[PartitionSpec] = Field(min_length=1)


class VerificationPolicy(BaseModel):
    """Numerical and witness agreement rules for task settlement."""

    witness_count: int = Field(default=1, ge=1, le=5)
    require_distinct_host: bool = True
    atol: float = Field(default=0.02, gt=0.0)
    rtol: float = Field(default=0.02, gt=0.0)
    compute_dtype: str = "float32"


class WorkflowSpec(BaseModel):
    """OBLITERATUS workflow selection, prompts, and applicability metadata."""

    upstream_repo: str = "OBLITERATUS"
    upstream_revision: str = UPSTREAM_OBLITERATUS_REVISION
    kind: str = "abliterate"
    methods: list[str] = Field(default_factory=lambda: ["failspy"], min_length=1)
    preset: str | None = None
    stages: list[str] = Field(default_factory=lambda: ["probe", "distill", "edit", "evaluate", "export", "reload_verify"])
    prompt_batch_size: int = Field(default=32, ge=1, le=256)
    max_new_tokens: int = Field(default=32, ge=1, le=512)
    prompt_source: str = "builtin"
    harmful_prompts: list[str] = Field(min_length=1)
    harmless_prompts: list[str] = Field(min_length=1)
    eval_prompts: list[str] = Field(default_factory=list)
    eval_harmful_count: int | None = None
    custom_method_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    strategies: list[str] = Field(default_factory=list)
    embedding_chunk_size: int | None = None
    max_ablation_components: int = Field(default=24, ge=1, le=256)
    concept_pack: dict[str, Any] | None = None
    bayesian_config: dict[str, Any] | None = None
    eval_generate_tokens: int = Field(default=0, ge=0, le=256)
    eval_generate_count: int = Field(default=16, ge=1, le=256)
    verification: VerificationPolicy = Field(default_factory=VerificationPolicy)
    applicability: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("kind")
    @classmethod
    def _validate_kind(cls, v: str) -> str:
        if v not in WORKFLOW_DEFINITIONS:
            raise ValueError(f"unsupported workflow kind: {v}")
        return v


class StudySpec(BaseModel):
    """Immutable content-addressed study definition (hashed into study_id)."""

    title: str
    description: str = ""
    org_name: str = "Community"
    issued_by_email: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model: ModelSpec
    workflow: WorkflowSpec


class RoutingBlock(BaseModel):
    """Mutable coordinator tracker list and weight mirrors (signed separately from spec)."""

    trackers: list[str] = Field(min_length=1)
    mirrors: list[str] = Field(default_factory=list)
    issued_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    expires_at: str | None = None


class StudySignatures(BaseModel):
    """Organization Ed25519 signatures over immutable spec and rotatable routing."""

    org_pubkey: str
    spec_sig: str
    routing_sig: str


class OblitStudy(BaseModel):
    """Complete .oblit file."""

    format: str = OBLIT_FORMAT
    study_id: str
    spec: StudySpec
    routing: RoutingBlock
    signatures: StudySignatures

    def max_partition_requirements(self) -> dict[str, int]:
        """Return peak single-partition VRAM, RAM, and disk estimates for UI display."""
        parts = self.spec.model.partitions
        return {
            "vram_mb": max(p.estimated_vram_mb for p in parts),
            "ram_mb": max(p.estimated_ram_mb for p in parts),
            "disk_mb": max(p.estimated_disk_mb for p in parts),
            "partition_count": len(parts),
            "total_weight_mb": sum(s.size_bytes for s in self.spec.model.shards) // (1024 * 1024),
        }

    def shard_by_name(self, filename: str) -> ShardSpec:
        for shard in self.spec.model.shards:
            if shard.filename == filename:
                return shard
        raise KeyError(f"unknown shard {filename!r}")


def compute_study_id(spec: StudySpec) -> str:
    """Compute immutable content-addressed study_id (like BitTorrent infohash)."""
    return sha256_bytes(canonical_json(spec.model_dump(mode="json")))


def sign_study(spec: StudySpec, routing: RoutingBlock, org_key: KeyPair) -> OblitStudy:
    """Sign an immutable StudySpec and initial RoutingBlock into a runnable OblitStudy."""
    spec_dict = spec.model_dump(mode="json")
    study_id = sha256_bytes(canonical_json(spec_dict))
    routing_dict = routing.model_dump(mode="json")
    spec_sig = org_key.sign_object(SPEC_SIG_DOMAIN, spec_dict)
    routing_sig = org_key.sign_object(ROUTING_SIG_DOMAIN, {"study_id": study_id, "routing": routing_dict})
    return OblitStudy(
        format=OBLIT_FORMAT,
        study_id=study_id,
        spec=spec,
        routing=routing,
        signatures=StudySignatures(
            org_pubkey=org_key.public_hex,
            spec_sig=spec_sig,
            routing_sig=routing_sig,
        ),
    )


def rotate_routing(study: OblitStudy, new_routing: RoutingBlock, org_key: KeyPair) -> OblitStudy:
    """Update tracker URLs or mirrors without changing study_id or invalidating completed work."""
    if org_key.public_hex != study.signatures.org_pubkey:
        raise ValueError("org key does not match study signer")
    verify_study(study)
    routing_dict = new_routing.model_dump(mode="json")
    new_routing_sig = org_key.sign_object(
        ROUTING_SIG_DOMAIN,
        {"study_id": study.study_id, "routing": routing_dict},
    )
    return OblitStudy(
        format=study.format,
        study_id=study.study_id,
        spec=study.spec,
        routing=new_routing,
        signatures=StudySignatures(
            org_pubkey=study.signatures.org_pubkey,
            spec_sig=study.signatures.spec_sig,
            routing_sig=new_routing_sig,
        ),
    )


def verify_study(study: OblitStudy, *, trusted_org_pubkeys: set[str] | None = None) -> None:
    """Verify format, content hash, org signatures, and optional expiry."""
    if study.format != OBLIT_FORMAT:
        raise ValueError(f"unsupported .oblit format: {study.format}")
    spec_dict = study.spec.model_dump(mode="json")
    expected_id = sha256_bytes(canonical_json(spec_dict))
    if study.study_id != expected_id:
        raise ValueError("study_id does not match canonical spec digest")
    if trusted_org_pubkeys is not None and study.signatures.org_pubkey not in trusted_org_pubkeys:
        raise ValueError("study signer is not in trusted organization keys")
    if not verify_object(study.signatures.org_pubkey, study.signatures.spec_sig, SPEC_SIG_DOMAIN, spec_dict):
        raise ValueError("invalid organization signature on study spec")
    routing_payload = {"study_id": study.study_id, "routing": study.routing.model_dump(mode="json")}
    if not verify_object(study.signatures.org_pubkey, study.signatures.routing_sig, ROUTING_SIG_DOMAIN, routing_payload):
        raise ValueError("invalid organization signature on routing block")
    if study.routing.expires_at:
        exp = datetime.fromisoformat(study.routing.expires_at.replace("Z", "+00:00"))
        if datetime.now(timezone.utc) > exp:
            raise ValueError(f"study routing expired at {study.routing.expires_at}")


def save_oblit(study: OblitStudy, path: Path) -> Path:
    """Write a verified .oblit file atomically."""
    verify_study(study)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(study.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_oblit(path: Path, *, trusted_org_pubkeys: set[str] | None = None) -> OblitStudy:
    """Load and cryptographically verify a .oblit file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    study = OblitStudy.model_validate(raw)
    verify_study(study, trusted_org_pubkeys=trusted_org_pubkeys)
    return study
