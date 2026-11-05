# tpu-support-tracker

A live indicator of how long new-architecture open-weight models wait for their **first platform-specific upstream support** on **Google TPU** and **Huawei Ascend**, relative to **CUDA**.

- Site: https://aadhavr.github.io/tpu-support-tracker/ (embed: `/embed.html`)
- Runs entirely on GitHub Actions (daily cron + manual dispatch). Uses only the built-in `GITHUB_TOKEN`.
- Candidate events are found automatically. A human verifies each one by labelling its issue `verified` or `rejected`. Only verified events enter the numbers.

## Method and definitions

These are copied from the frozen claims file of 2026-11-05 (`publishable_claims.md`, "FINAL (frozen 2026-11-05)"). The tracker applies them unchanged.

- **Scope:** measures first platform-specific support; models may run earlier via shared model code (vllm-ascend, ROCm/HIP, vLLM torch_xla TPU), which this method cannot detect. Upstream vLLM/SGLang only (plus vllm-ascend, tpu-inference, sglang-jax). Vendor forks, Docker images and untagged feature branches are excluded.
- **Gap** = support time − T0, in hours. **Relative gap** = platform gap − CUDA gap for the same release. The relative gap does not depend on T0.
- **Support time** = merge of the first PR that enables the model for that platform, verified by a human reviewer. Reused architectures follow the rule "the PR that first enables the shared architecture counts; later features/fixes do not".
- **Dating rule:** the earlier of (merge to main) or (the first tagged release containing the commit).
- **T0** = max(HF repo creation, first weight commit).
  - Exception: Kimi K2.5 uses its first public evidence, 2026-01-27T06:31:35Z. Its weights were committed 2026-01-01; the release was announced 2026-01-27.
- **New architecture:** the release's `config.json` `architectures` class name had not been seen before. The frozen set has 13 new-architecture releases among 20.
- **Upper bound** (hollow markers): an earlier model-specific fix or test shows the model ran on that platform before this date.
- **ROCm is not reported:** it mostly runs shared model code through HIP, and most hand-checked ROCm deciding events were wrong or only upper bounds.
- **Statistics:**
  - Medians over verified new-architecture events.
  - Trend: Spearman ρ between release date (T0) and days to first TPU-specific support, with a 90% percentile bootstrap CI (10,000 resamples of pairs, seed 20261104; pairs in release-id order). n is always shown.

The seeded data reproduce the frozen numbers exactly. Tests check this:
- TPU − CUDA median 2,428.9 h (n = 10).
- Ascend − CUDA median 693.3 h (n = 12).
- TPU trend ρ = −0.588, 90% CI [−0.868, −0.113] (n = 10).

## Daily workflow (`.github/workflows/daily.yml`)

1. **Reviews:** read the labels on open candidate issues. `verified` → event recorded (earliest verified candidate wins); `rejected` → the release stays open. An optional `upper-bound` label marks the event as an upper bound.
2. **Releases:**
   - List new Hugging Face repos (created on or after `discover_created_since`) from deepseek-ai, Qwen, zai-org, moonshotai, MiniMaxAI, google, mistralai, openai and meta-llama.
   - Keep repos whose weight files total more than `min_weight_gb` (10 GB).
   - Read `config.json` `architectures`. `new_arch` = the class name is not in `data/known_architectures.json`.
   - Record T0 and `first_seen_by_tracker`. Gated repos (HTTP 401/403) are skipped and logged.
3. **Candidates:** for each open (new-architecture, unverified) release × platform, scan commits since the last run on the default branch of vllm-project/vllm, sgl-project/sglang, vllm-project/tpu-inference, sgl-project/sglang-jax and vllm-project/vllm-ascend. A commit is a candidate if:
   - (a) a changed file path, split on `/ _ - . = ,` and spaces, contains a **whole token** for the platform (TPU: `tpu`, `jax`, `pallas`; Ascend: `ascend`, `npu`). CUDA: any file under the repo's model directories. Substring matching is never used: `output` contains "tpu" and `input` contains "npu".
   - **and** (b) the diff or commit message contains the release's architectures class name or its HF repo name.

   Commits are mapped to merged PRs and dated with the dating rule. Each new candidate gets an issue labelled `candidate` + platform.
4. **Signal:** if a non-Google lab's release gets a **verified** TPU event with gap below `threshold_days` (14), an issue labelled `signal` is opened. Releases under 30 days are also reported in `summary.json`.
5. Rebuild `docs/`, commit `data/` and `docs/`, and deploy to GitHub Pages. The daily commit also keeps the repo active, so scheduled runs are not disabled.

Dry run: `python -m tracker.run --dry-run` prints every action without opening issues or writing files. `python -m tracker.run --no-network` rebuilds the summary and site from `data/`.

Tests: `python -m unittest discover -s tests -t .`

## Data files (stable URLs, schema version 1)

Column names are stable. A breaking change bumps `schema_version` in `summary.json`.

### `/data/events.csv`
One row per release × platform (CUDA, TPU, Ascend).

| column | meaning |
|---|---|
| release_id | `R01`–`R22` (frozen seed) or `T001`… (found by the tracker) |
| model, lab, hf_repo, architecture | release identity; architecture = first `config.json` architectures class |
| new_arch | `True` if the architecture class was new at release |
| t0_utc | T0 (ISO 8601, UTC) |
| platform | `CUDA`, `TPU` or `Ascend` |
| status | `verified`, `candidate`, `none`, or `not tracked (reused architecture)` |
| event_url, event_repo | deciding PR/commit and its repository |
| event_at | support time under the dating rule (UTC) |
| dating_basis | `main merge`, `first tag`, or `frozen 2026-11-05 (...)` for seeded events |
| gap_h, gap_days | event_at − T0 |
| relative_gap_h, relative_gap_days | platform gap − CUDA gap (blank for CUDA or if CUDA is unverified) |
| upper_bound | `True` if the event only bounds the support date from above |
| issue | verification issue number in this repo (blank for seeded events) |

### `/data/releases.csv`
`release_id, model, lab, hf_repo, architecture, new_arch, t0_utc, t0_note, first_seen_by_tracker, source`

### `/data/summary.json`
`schema_version`, `last_updated`, `basis`, `scope`, `n_new_arch_releases`, `tpu_minus_cuda` and `ascend_minus_cuda` (`median_h`, `median_days`, `n`, `n_upper_bound`, `gt_24h`), `absolute` (per platform `median_h`, `median_days`, `n`), `tpu_trend` (`n`, `rho`, `ci90`, `resamples`, `seed`), `threshold_days`, `non_google_tpu_below_threshold` (release ids under 14 and 30 days).

### `/data/snapshots/<YYYY-MM-DD>.json`
Same schema as `summary.json`. `2026-11-05.json` is the frozen snapshot of the claims file. A new dated snapshot is written whenever the headline numbers change, and existing snapshots are never overwritten, so a post can cite fixed numbers while the embed stays live.

## Embedding
`/embed.html` is self-contained (no external dependencies), sized for a ~760 px column and readable on mobile. Query options:
- `?view=chart1`: days behind CUDA per release
- `?view=chart2`: days to first TPU support by release date, with threshold and ρ
- `?view=table`: open releases
- `?view=headline`: the two medians

Every view keeps the "as of" line and the "verified events only" note.

## Data sources and privacy
Hugging Face public API and GitHub REST API (with `GITHUB_TOKEN`). Requests carry the User-Agent `tpu-support-tracker (+repo URL)` and no personal data.
