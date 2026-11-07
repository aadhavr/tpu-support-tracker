# tpu-support-tracker

A live indicator of how long new-architecture open-weight models wait for their **first platform-specific upstream support** on **Google TPU** and **Huawei Ascend**, relative to **CUDA**.

- Site: https://www.aadhavrajesh.com/tpu-support-tracker/ (embed: `/embed.html`)
- Runs entirely on GitHub Actions (daily cron + manual dispatch). Uses only the built-in `GITHUB_TOKEN`.
- Candidate events are found automatically. A human verifies each one by labelling its issue `verified` or `rejected`. Only verified events enter the numbers.
- Views: headline medians, per-release charts, open releases, TPU events with author labels, a scorecard for non-Google releases since 2026-10-20, and a demand-weighted coverage index (`nov4/coverage_index/`).

## Method and definitions

These are copied from the frozen claims file of 2026-11-05 (`publishable_claims.md`, "FINAL (frozen 2026-11-05)"). The tracker applies them unchanged.

- **Scope:** measures first platform-specific support; models may run earlier via shared model code (vllm-ascend, ROCm/HIP, vLLM torch_xla TPU), which this method cannot detect. Upstream vLLM/SGLang (plus vllm-ascend, tpu-inference, sglang-jax). From 2026-11-07 the scan also covers the TorchTPU engines and torch_tpu (see Rule changes); other vendor forks, Docker images and untagged feature branches are excluded.
- **Gap** = support time − T0, in hours. **Relative gap** = platform gap − CUDA gap for the same release. The relative gap does not depend on T0.
- **Support time** = merge of the first PR that enables the model for that platform, verified by a human reviewer. Reused architectures follow the rule "the PR that first enables the shared architecture counts; later features/fixes do not".
- **Dating rule:** the earlier of (merge to main) or (the first tagged release containing the commit).
- **T0** = max(HF repo creation, first weight commit).
  - Exception: Kimi K2.5 uses its first public evidence, 2026-01-27T06:31:35Z. Its weights were committed 2026-01-01; the release was announced 2026-01-27.
- **New architecture:** the release's `config.json` `architectures` class name had not been seen before. The frozen set has 13 new-architecture releases among 20. Since 2026-11-07 the tracker detects a new release by the **first appearance of a new class with weights** (T0 on or after `new_arch_since`, 2026-10-20), whatever the HF repo's creation date. A class string can be new while engines implement it as an existing class plus a component (Kimi K3.1 = Kimi K3 + a DSA indexer); such releases carry an `arch_note`. The frozen split treated comparable point releases (GLM-5.3, Qwen 3.8) as reused.
- **TPU event kinds** (2026-11-07), recorded beside the first TPU-specific event, which is kept unchanged so the frozen series stays comparable. Each kind has its own date, link, relative gap and author label, set by a reviewer label on the candidate issue:
  - `runs`: the model loads and serves on TPU on main or a tagged release (an enabling PR, a supported-models doc entry, or a CI/validation pass);
  - `optimized`: model-specific TPU kernels or layers are merged.
- **Author labels** (TPU events): Google / model lab / Inferact / RadixArk / other (evidence) / unknown, per person (PR author, commit authors, co-author trailers; never committers or mergers), from the commit email domain, public GitHub org membership (project orgs such as sgl-project do not count), or a profile that states the employer, plus the same-account link (an account that commits with an identifying email on the same PR). Anything else is unknown. The event label joins the distinct known labels. Names, blog acknowledgments and similar-named accounts go only to a separate context-only list (`author_context`) and never set a label. Frozen events carry the labels of `nov4/semi_test/tpu_authorship.csv`.
- **Upper bound** (hollow markers): an earlier model-specific fix or test shows the model ran on that platform before this date.
- **ROCm is not reported:** it mostly runs shared model code through HIP, and most hand-checked ROCm deciding events were wrong or only upper bounds.
- **Statistics:**
  - Medians over verified new-architecture events.
  - Trend: Spearman ρ between release date (T0) and days to first TPU-specific support, with a 90% percentile bootstrap CI (10,000 resamples of pairs, seed 20261104; pairs in release-id order). n is always shown.

The seeded data reproduce the frozen numbers exactly. Tests check this:
- TPU − CUDA median 2,428.9 h (n = 10).
- Ascend − CUDA median 693.3 h (n = 12).
- TPU trend ρ = −0.588, 90% CI [−0.868, −0.113] (n = 10).

### Rule changes

The candidate rule (step 3 below) changes only by dated entries here. Each was tested on history first (`tests/backtest_report_rules.md`).

- **2026-11-05, P-B3 adopted: platform tag in the PR title (shared repos only).** In vllm and sglang, a whole-token `tpu`/`jax` or `npu`/`ascend` in the PR title counts as a platform match, even when no changed path has one. This mirrors the frozen P2 rule (`triage4/notes/kill_criteria.md`), under which a PR in vllm/sglang is attributed to a platform if its title or GitHub labels name the platform, or if its diff touches a platform path. The tracker uses the title only (not labels) and whole-token matching, as with paths. Backtest: no recall change alone; +1 TPU and +14 Ascend candidates over 19 months; max candidates before the verified PR unchanged (5 TPU, 6 Ascend).
- **2026-11-05, P-B4 adopted: vllm-ascend release branches.** Commits on vllm-ascend `releases/` branches are scanned and dated by the first tag containing them. Untagged ones are marked "provisional: commit date". This mirrors the frozen dating rule (the earlier of the main merge and the first tagged release containing the commit). Backtest: Ascend exact-PR recall 6 → 7 of 12 (DeepSeek V4, vllm-ascend#8648); +192 Ascend candidates; max before the verified PR unchanged (6).
- **2026-11-05, P-B1 rejected: match on `config.json` `model_type`.** Ascend recall +2 alone, but TPU DeepSeek V4 would have had 12 candidates before the verified PR (baseline 2), above the limit of 10.
- **2026-11-05, P-B2 rejected: match on the model family name** (e.g. "Qwen3.5"). TPU +1 and Ascend +3 alone, but the same TPU DeepSeek V4 cell would have had 12 candidates before the verified PR.
- **Acceptance rule used:** a change is kept only if, on every platform, the maximum number of candidates in a cell before the verified PR stays at or below 10.
- **2026-11-07, repos added: vllm-project/vllm-torchtpu, sgl-project/sglang-torchtpu, google-pytorch/torch_tpu (TPU).** Their inherited history is excluded: a commit counts only if its id does not exist in the upstream parent (vllm-torchtpu → tpu-inference; sglang-torchtpu → sglang; these are history copies, not GitHub forks) and its title is not an upstream sync (`[Sync] …`), and nothing is dated before 2026-10-20 (the public launch; earlier commits were probably not public). `torchtpu` is added as a TPU path token (`src/vllm_torchtpu/...`). Release support that existed before launch therefore dates to the 2026-10-20 floor and should be labelled `upper-bound`. Backtest (`tests/backtest_report_v3.md`): every outcome on the 35 verified events unchanged; +59 TPU candidates (sglang-torchtpu 54, vllm-torchtpu 5), all after the verified events or in the open Kimi K3 cell.
- **2026-11-07, discovery window fixed.** The old rule skipped HF repos created before `discover_created_since`, so Mistral Large 4 (repo created 2026-09-30, weights 2026-10-29) was never seen. Releases are now detected by the first appearance of a new `architectures` class with weights (see New architecture). Mistral Large 4 and Kimi K3.1 were backfilled.
- **2026-11-07, TPU event kinds and author labels added** (definitions above). No change to the first-event rule or to any frozen number.

## How reliable is this tracker?

Before going live, the candidate rule was run over 2025-04-01 to 2026-11-04 on the 13 new-architecture releases. It used the same code as the daily run, with GitHub answered from local clones. Its candidates were compared with the 35 hand-verified events. Final rule (with P-B3 and P-B4), re-run on 2026-11-07 with the TorchTPU repos added (`tests/backtest_report_v3.md`): every per-event outcome is unchanged; the new repos add 59 TPU candidates, all dated 2026-10-20 or later, which lowers TPU precision over all flagged candidates from 5.6% (9 / 161) to 4.1% (9 / 220).

| Platform | Exact PR flagged | Later PR instead | Missed | Precision, all flagged | Precision, reviewer view | Candidates per cell up to and including the verified PR (median / max) |
|---|---|---|---|---|---|---|
| CUDA | 13 / 13 | 0 | 0 | 1.6% (13 / 811) | 76.5% (13 / 17) | 1 / 3 |
| TPU | 9 / 10 | 1 | 0 | 4.1% (9 / 220) | 34.6% (9 / 26) | 2.5 / 6 |
| Ascend | 7 / 12 | 4 | 1 | 0.7% (7 / 1,040) | 25.9% (7 / 27) | 1.5 / 7 |

**In-sample: rule tuned on these misses.** P-B1 to P-B4 were proposed after looking at the first backtest's misses, and the kept changes were chosen on the same history. These figures are therefore optimistic. Only future releases test the rule out of sample.

- **Later PR instead:** the verified PR was not flagged, but a later PR in the same cell was. A reviewer who accepts it without looking back records a date that is too late. This happens in 4 of 12 Ascend cells (Qwen 3, Qwen 3.5, GLM-4.5, GLM-5) and 1 of 10 TPU cells (Qwen 3.5). Reviewers should check for earlier PRs before marking `verified`.
- **Missed:** Ascend gpt-oss (sglang#14197) matched neither the class name nor the repo name.
- **Precision, all flagged:** the share of all candidates that are the verified PR. It is low because each cell keeps drawing follow-up PRs after support lands.
- **Precision, reviewer view:** the same share among the candidates a reviewer sees up to and including the verified PR, since review of a cell stops there.

The numbers are in `data/reliability.json`, which the site also reads. The full report, with per-variant results and per-event outcomes, is in `tests/backtest_report_rules.md`. The first (baseline) backtest is in `tests/backtest_report.md`.

## Daily workflow (`.github/workflows/daily.yml`)

1. **Reviews:** read the labels on open candidate issues. `verified` → event recorded (earliest verified candidate wins); `rejected` → the release stays open. An optional `upper-bound` label marks the event as an upper bound. `runs` / `optimized` (TPU) set the kind events, each the earliest candidate with that label; a candidate can be `rejected` as the first event and still carry a kind.
2. **Releases:**
   - List each org's Hugging Face repos twice, newest-created and most-recently-modified (with `config` expanded), from deepseek-ai, Qwen, zai-org, moonshotai, MiniMaxAI, google, mistralai, openai and meta-llama.
   - Keep repos whose weight files total more than `min_weight_gb` (10 GB).
   - Read `config.json` `architectures`. A class not in `data/known_architectures.json` is a new-architecture release if its T0 is on or after `new_arch_since`; an older class is just added to the known list. A repo with a known class is a reused release only if created on or after `discover_created_since`.
   - Record T0 and `first_seen_by_tracker`. Gated repos (HTTP 401/403) are skipped and logged.
3. **Candidates:** for each open (new-architecture, unverified) release × platform, scan commits since the last run on the default branch of vllm-project/vllm, sgl-project/sglang, vllm-project/tpu-inference, sgl-project/sglang-jax, vllm-project/vllm-ascend, vllm-project/vllm-torchtpu, sgl-project/sglang-torchtpu and google-pytorch/torch_tpu (the last three with inherited history excluded). TPU cells stay open until the first event and both kinds are verified. A commit is a candidate if:
   - (a) a changed file path, split on `/ _ - . = ,` and spaces, contains a **whole token** for the platform (TPU: `tpu`, `jax`, `pallas`; Ascend: `ascend`, `npu`). CUDA: any file under the repo's model directories. Substring matching is never used: `output` contains "tpu" and `input` contains "npu".
   - **and** (b) the diff or commit message contains the release's architectures class name or its HF repo name.
   - In the shared repos (vllm, sglang), a PR whose **title** carries a whole-token platform tag (TPU: `tpu`, `jax`; Ascend: `npu`, `ascend`) also satisfies (a) (rule change P-B3).
   - vllm-ascend's `releases/` branches are scanned as well as main; such commits are dated by the first tag containing them (rule change P-B4).

   Commits are mapped to merged PRs and dated with the dating rule. Each new candidate gets an issue labelled `candidate` + platform. TPU issues also ask for the `runs` / `optimized` labels (with automatic path hints) and list the authors with their evidence. Candidates still without an issue (backfill) are opened on the next run.
4. **Signal:** if a non-Google lab's release gets a **verified** TPU event with gap below `threshold_days` (14), an issue labelled `signal` is opened. Releases under 30 days are also reported in `summary.json`.
5. Rebuild `docs/`, commit `data/` and `docs/`, and deploy to GitHub Pages. The daily commit also keeps the repo active, so scheduled runs are not disabled.

Dry run: `python -m tracker.run --dry-run` prints every action without opening issues or writing files. `python -m tracker.run --no-network` rebuilds the summary and site from `data/`.

Tests: `python -m unittest discover -s tests -t .`

## Data files (stable URLs, schema version 2)

Column names are stable. A breaking change bumps `schema_version` in `summary.json`. Schema 2 (2026-11-07) only adds columns and files; nothing was renamed.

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
| author_label | TPU only: event author label (see Author labels) |
| runs_status, runs_url, runs_at, runs_relative_gap_h, runs_author_label | TPU only: the `runs` kind |
| optimized_status, optimized_url, optimized_at, optimized_relative_gap_h, optimized_author_label | TPU only: the `optimized` kind |
| note | out-of-scope support seen (Docker images, branches, guides) and similar remarks; the cell stays open |

### `/data/scorecard.json`, `/data/scorecard.csv`
Every new-architecture release from a non-Google lab with T0 on or after 2026-10-20: CUDA, TPU (first event), TPU runs, TPU optimized and Ascend (state `verified` / `provisional` / `none`, date, link), the TPU author label, and `within_window` (TPU first event within 14 days of CUDA: `yes`, `no`, `pending`). Counts toward the prediction "of the next five, at most two within 14 days": only rows whose CUDA and TPU cells are reviewer-verified (or whose TPU cell is still empty after the window) are decided; provisional rows (`*`, pre-checked candidates) are shown but not counted. Dated copies: `data/snapshots/scorecard/<date>.json`.

### `/data/coverage_index.csv`, `/data/coverage_index.json`
Weekly demand-weighted coverage index, built in `nov4/coverage_index/` (method and caveats in its README). Dated copies: `data/snapshots/coverage_index/<date>.json`.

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
- `?view=authors`: TPU events with author labels and the two kinds
- `?view=scorecard`: non-Google new architectures since 2026-10-20 and the prediction tally
- `?view=coverage`: weekly TPU and Ascend coverage lines with the TorchTPU launch marker

Every view keeps the "as of" line and the "verified events only" note.

## Data sources and privacy
Hugging Face public API and GitHub REST API (with `GITHUB_TOKEN`). Requests carry the User-Agent `tpu-support-tracker (+repo URL)` and no personal data.
