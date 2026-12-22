# oblit-swarm

Distributed partitioned LLM research platform for OBLITERATUS (`acfd373`).

Studies ship as Ed25519-signed `.oblit` manifests. Anyone can author, sign, and register a study on a coordinator (no login required), or open a `.oblit`, cap concurrent hardware use, fetch pinned safetensors shards directly from Hugging Face or mirrors, compute bounded contiguous layer partitions, and submit signed receipts.

## Roles

- **Researcher:** opens `.oblit`, verifies the signer Ed25519 signature (optional `--trusted-org-pubkey` pinning), sets concurrent limits (CPU cores, RAM, GPU VRAM, GPU compute %, shard disk cap), joins, contributes compute, views live progress and reports.
- **Organizer:** configures model/workflow/dataset/methods/prompts in Organizer Studio or via `oblit create`, signs `.oblit` with a local Ed25519 key, registers on a coordinator, distributes `.oblit`, downloads JSON/CSV/HTML reports.
- **Coordinator:** runs `oblit serve` (HTTPS + SQLite WAL + content-addressed blob store), accepts any valid Ed25519-signed study (or restricts via optional `--trusted-org-pubkey` / `--local-studies-only`), schedules partition DAGs and dynamic Bayesian waves, verifies cross-host witness agreement, serves analytics reports.

## Workflows and Methods

Pinned to upstream OBLITERATUS (`acfd373`):

- **Workflows:** `probe`, `abliterate`, `tournament`, `bayesian` (dynamic multi-wave 9-parameter tent-kernel Pareto search), `study_preset` (10 presets across `layer_removal`, `ffn_ablation`, `head_pruning`, `embedding_ablation`), `concept` (Concept Lab: control-PC denoising, CV-AUC layer selection, `norm_ratio`, Gram-Schmidt protected-concept geometry), `full_study`, `custom`.
- **Methods (12):** `basic`, `advanced`, `aggressive`, `spectral_cascade`, `informed`, `surgical`, `inverted`, `failspy`, `gabliteration`, `heretic`, `rdo`, `optimized`.
- **Prompt datasets:** bundled 842-pair OBLITERATUS corpus (`builtin`) plus Hugging Face loaders (`advbench`, `harmbench`, `anthropic_redteam`, `wildjailbreak`) and custom prompt files, with configurable `n_prompts` (up to full corpus) and strictly held-out `eval_split`.
- **Evaluation and reporting:** partitioned next-token refusal mass, harmless KL, perplexity, Marchenko-Pastur BBP spectral certification, streaming multi-token generation grading (Arditi + extended refusal + degeneracy v3), self-contained HF safetensors export, reload verification, and `results.json` (`schema_version=1`), `results.csv`, and standalone `report.html`.
- **Architectures:** `qwen2`, `qwen3`, `llama`, `mistral`, `gemma2`, `phi3`, `qwen2_moe`, `qwen3_moe`, `mixtral`, `deepseek_v2`, `deepseek_v3`, `olmoe`, plus meta-device `AutoModelForCausalLM` fallback.

## Install

### Windows x64 (native CUDA)

1. Verify `OBLITERATUS-Swarm-Setup-x64.exe` against `SHA256SUMS`.
2. Run `OBLITERATUS-Swarm-Setup-x64.exe`. Registers `.oblit` file association and provisions Python 3.12 via `uv` on first run (`torch==2.14.1+cu130` for Blackwell, `cu126` for Ada/Ampere/Turing, or `cpu`).
3. Double-click a signed `.oblit`, set concurrent resource limits, click **Join Study**. Open **Organizer Studio** to author and issue new studies.

### Debian / Ubuntu amd64

1. Verify `oblit-swarm_0.1.0_amd64.deb` against `SHA256SUMS`.
2. Install: `sudo dpkg -i oblit-swarm_0.1.0_amd64.deb`.
3. Open a signed `.oblit` or run `oblit-swarm gui study.oblit`.

## Researcher CLI

```sh
# Inspect and verify study signature (optional signer pubkey pinning)
oblit inspect study.oblit --trusted-org-pubkey <org-pubkey-hex>

# Verify sustained partial GPU pacing before using <100% GPU share
oblit verify-gpu-limits --target-pct 75

# Join headlessly
oblit join study.oblit \
  --trusted-org-pubkey <org-pubkey-hex> \
  --cpu-cores 4 --ram-gb 16 --gpu-vram-gb 6 --gpu-compute-pct 90 --disk-gb 30
```

## Organizer / Coordinator CLI

```sh
# Start coordinator (open to valid signed studies; add --trusted-org-pubkey to restrict)
oblit serve --host 0.0.0.0 --port 8443 --data-dir ./coord-data \
  --tls-cert server.crt --tls-key server.key

# Author, sign, and register a full-corpus tournament study
oblit create https://huggingface.co/Qwen/Qwen2.5-7B-Instruct \
  --workflow tournament \
  --methods optimized,rdo,surgical,spectral_cascade \
  --dataset builtin --n-prompts all --eval-split 64 --batch-size 64 \
  --eval-generate-tokens 32 --eval-generate-count 16 \
  --tracker https://swarm.example --target-vram-mb 5000 --witness-count 2 \
  --register -o study.oblit

# Author a dynamic multi-wave Bayesian Pareto study
oblit create https://huggingface.co/Qwen/Qwen2.5-7B-Instruct \
  --workflow bayesian --bayesian-trials 8 --bayesian-wave-size 4 --kl-budget 0.5 \
  --dataset builtin --n-prompts 256 --eval-split 64 --batch-size 32 \
  --tracker https://swarm.example --target-vram-mb 5000 --witness-count 2 \
  --register -o bayesian.oblit

# Rotate coordinator tracker URLs without changing study_id
oblit rotate-routing study.oblit --tracker https://new-swarm.example

# Download JSON, CSV, and HTML analytics bundle
oblit report https://swarm.example <study_id> --out-dir ./report

# Rebuild the winning model from the original weights and the verified edits
oblit export study.oblit --out-dir ./model
```

## Build and Test

```sh
pytest -v tests
python packaging/build_release.py --out ./dist/v0.1.0 --version 0.1.0
```

Pass `--iscc path/to/ISCC.exe` to compile `OBLITERATUS-Swarm-Setup-x64.exe` alongside the wheel, `.deb`, and `SHA256SUMS`. The builder secret-scans source and staged artifacts before writing outputs.

## Layout

- `src/oblit_swarm/`: `.oblit` spec, Ed25519 crypto, 842-pair prompt corpus and dataset loaders, 12 OBLITERATUS methods, BBP certification, ablation/Concept Lab/Bayesian flows, HF partition planner, SQLite WAL coordinator, partitioned worker, desktop GUI, CLI.
- `packaging/`: secret-scanned wheel, `.deb`, and Windows installer builder.
- `tests/`: dataset, open registration, 12-method parity, workflow E2E, packaging, and GUI tests.
- `docs/OBLIT-SPEC.md`: `.oblit` schema, trust model, and state machines.
