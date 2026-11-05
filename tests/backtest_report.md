# Backtest of the candidate rule (2025-04-01 to 2026-11-04)

Same code path as the daily run: `tracker.pipeline.scan_candidates` with the committed `config.json`.
GitHub API calls are answered from local git clones by `scripts/backtest.py:LocalGit`, which implements the API subset the scan uses.
No issues were opened and data/ was not modified. The rule was not changed.

## Setup

- **Window:** commits on each repo's default branch with commit date in [2025-04-01, 2026-11-04].
- **Targets:** all 13 new-architecture releases × CUDA/TPU/Ascend, open from the start (no verified events, no stop after verification).
- **Clones:** fetched 2026-11-04/05. sglang-jax was last fetched 2026-10-20, so its final two weeks are missing.
- **Differences from the live API path:**
  - PR numbers come from the `(#N)` squash-merge subject, and merged_at = the commit's committer date.
  - Local diffs are complete; the GitHub API truncates very large patches, so live matching can miss text the backtest sees.
  - Commit listing is not capped by `max_commit_pages`.

  - sgl-project/sglang-jax: 803 adapter calls, 67 candidates.
  - sgl-project/sglang: 19632 adapter calls, 621 candidates.
  - vllm-project/tpu-inference: 4291 adapter calls, 64 candidates.
  - vllm-project/vllm-ascend: 6901 adapter calls, 588 candidates.
  - vllm-project/vllm: 19535 adapter calls, 465 candidates.

## Recall (verified events whose exact PR was flagged)

**Overall: 28 of 35** verified events. Flagged a later PR instead (and nothing earlier): 6.

| Platform | Verified events | Exact PR flagged | Flagged a later PR instead | Other miss |
|---|---|---|---|---|
| CUDA | 13 | 13 | 0 | 0 |
| TPU | 10 | 9 | 1 | 0 |
| Ascend | 12 | 6 | 5 | 1 |

## Precision (flagged candidates that match a verified event)

| Platform | All flagged in window | Matching a verified event | Precision (all) | Reviewer view: flagged up to the verified PR | Matching | Precision (reviewer view) |
|---|---|---|---|---|---|---|
| CUDA | 811 | 13 | 1.6% | 17 | 13 | 76.5% |
| TPU | 160 | 9 | 5.6% | 26 | 9 | 34.6% |
| Ascend | 834 | 6 | 0.7% | 23 | 6 | 26.1% |

**Definitions:**
- **All flagged:** every candidate the rule raised over the 19-month window for the 13 releases, including later bugfixes and features that mention the class name. In the live tracker a cell stops being scanned once it is verified, so this view overstates the live review load.
- **Reviewer view:** candidates for cells that have a verified event, dated at or before that event. These are the issues a reviewer would have had to triage before reaching the verified PR, plus the verified PR itself.

Open cells (no verified event) that drew candidates: CUDA: none; TPU: Kimi K3; Ascend: Mistral Large 3.

## Per verified event

| Platform | Model | Verified PR | Outcome | Flagged (cell) | Flagged before event | First flagged | Why missed |
|---|---|---|---|---|---|---|---|
| Ascend | DeepSeek V4 | https://github.com/vllm-project/vllm-ascend/pull/8648 | miss: flagged a later PR instead | 50 | 0 | https://github.com/vllm-project/vllm-ascend/pull/9270 @ 2026-05-20 | not on the default branch (release-branch commit; the rule scans default branches only) |
| Ascend | DeepSeek V4.1 | https://github.com/vllm-project/vllm-ascend/pull/16925 | hit | 32 | 3 | https://github.com/vllm-project/vllm-ascend/pull/16544 @ 2026-09-18 |  |
| Ascend | Qwen 3 | https://github.com/vllm-project/vllm-ascend/pull/717 | miss: flagged a later PR instead | 94 | 0 | https://github.com/vllm-project/vllm-ascend/pull/925 @ 2025-05-23 | path tokens not matched (tests/singlecard/test_offline_inference.py); no class name (Qwen3MoeForCausalLM) or HF repo name (Qwen3-235B-A22B) in diff/message |
| Ascend | Qwen 3.5 | https://github.com/sgl-project/sglang/pull/18544 | miss: flagged a later PR instead | 58 | 0 | https://github.com/vllm-project/vllm-ascend/pull/7109 @ 2026-03-10 | path tokens not matched (python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py; python/sglang/srt/layers/quantization/modelslim/modelslim.py; python/sglang/srt/models/qwen3_5.py); no class name (Qwen3_5MoeForConditionalGeneration) or HF repo name (Qwen3.5-397B-A17B) in diff/message |
| Ascend | Kimi K2.5 | https://github.com/vllm-project/vllm-ascend/pull/6755 | hit | 52 | 0 | https://github.com/vllm-project/vllm-ascend/pull/6755 @ 2026-02-25 |  |
| Ascend | Kimi K3 | https://github.com/vllm-project/vllm-ascend/pull/14454 | hit | 47 | 3 | https://github.com/sgl-project/sglang/pull/33465 @ 2026-08-12 |  |
| Ascend | GLM-4.5 | https://github.com/vllm-project/vllm-ascend/pull/2601 | miss: flagged a later PR instead | 34 | 0 | https://github.com/vllm-project/vllm-ascend/pull/3270 @ 2025-09-29 | no class name (Glm4MoeForCausalLM) or HF repo name (GLM-4.5) in diff/message |
| Ascend | GLM-5 | https://github.com/vllm-project/vllm-ascend/pull/6642 | miss: flagged a later PR instead | 264 | 0 | https://github.com/sgl-project/sglang/pull/18655 @ 2026-02-12 | no class name (GlmMoeDsaForCausalLM) or HF repo name (GLM-5) in diff/message |
| Ascend | MiniMax-M2 | https://github.com/vllm-project/vllm-ascend/pull/7105 | hit | 84 | 2 | https://github.com/sgl-project/sglang/pull/17888 @ 2026-02-06 |  |
| Ascend | MiniMax-M3 | https://github.com/vllm-project/vllm-ascend/pull/13009 | hit | 74 | 2 | https://github.com/sgl-project/sglang/pull/32045 @ 2026-07-22 |  |
| Ascend | gpt-oss | https://github.com/sgl-project/sglang/pull/14197 | miss: flagged other PRs (earlier and later) | 29 | 6 | https://github.com/sgl-project/sglang/pull/8983 @ 2025-08-09 | no class name (GptOssForCausalLM) or HF repo name (gpt-oss-120b) in diff/message |
| Ascend | Gemma 4 | https://github.com/sgl-project/sglang/pull/26147 | hit | 12 | 1 | https://github.com/sgl-project/sglang/pull/23001 @ 2026-04-20 |  |
| CUDA | DeepSeek V4 | https://github.com/vllm-project/vllm/pull/40860 | hit | 80 | 0 | https://github.com/vllm-project/vllm/pull/40860 @ 2026-04-27 |  |
| CUDA | DeepSeek V4.1 | https://github.com/vllm-project/vllm/pull/56228 | hit | 35 | 1 | https://github.com/vllm-project/vllm/pull/56208 @ 2026-09-10 |  |
| CUDA | Qwen 3 | https://github.com/vllm-project/vllm/pull/15289 | hit | 44 | 0 | https://github.com/vllm-project/vllm/pull/15289 @ 2025-04-07 |  |
| CUDA | Qwen 3.5 | https://github.com/vllm-project/vllm/pull/34110 | hit | 33 | 0 | https://github.com/vllm-project/vllm/pull/34110 @ 2026-02-09 |  |
| CUDA | Kimi K2.5 | https://github.com/sgl-project/sglang/pull/17789 | hit | 53 | 0 | https://github.com/sgl-project/sglang/pull/17789 @ 2026-01-27 |  |
| CUDA | Kimi K3 | https://github.com/vllm-project/vllm/pull/50000 | hit | 156 | 2 | https://github.com/vllm-project/vllm/pull/50090 @ 2026-07-28 |  |
| CUDA | GLM-4.5 | https://github.com/vllm-project/vllm/pull/20736 | hit | 61 | 0 | https://github.com/vllm-project/vllm/pull/20736 @ 2025-07-19 |  |
| CUDA | GLM-5 | https://github.com/vllm-project/vllm/pull/34124 | hit | 145 | 1 | https://github.com/sgl-project/sglang/pull/15333 @ 2025-12-20 |  |
| CUDA | MiniMax-M2 | https://github.com/vllm-project/vllm/pull/27535 | hit | 26 | 0 | https://github.com/vllm-project/vllm/pull/27535 @ 2025-10-26 |  |
| CUDA | MiniMax-M3 | https://github.com/vllm-project/vllm/pull/45381 | hit | 84 | 0 | https://github.com/vllm-project/vllm/pull/45381 @ 2026-06-15 |  |
| CUDA | gpt-oss | https://github.com/sgl-project/sglang/pull/8824 | hit | 43 | 0 | https://github.com/sgl-project/sglang/pull/8824 @ 2025-08-05 |  |
| CUDA | Gemma 4 | https://github.com/vllm-project/vllm/pull/38826 | hit | 31 | 0 | https://github.com/vllm-project/vllm/pull/38826 @ 2026-04-02 |  |
| CUDA | Mistral Large 3 | https://github.com/vllm-project/vllm/pull/29757 | hit | 20 | 0 | https://github.com/vllm-project/vllm/pull/29757 @ 2025-12-02 |  |
| TPU | DeepSeek V4 | https://github.com/vllm-project/tpu-inference/pull/3065 | hit | 3 | 2 | https://github.com/vllm-project/tpu-inference/pull/2792 @ 2026-06-04 |  |
| TPU | Qwen 3 | https://github.com/sgl-project/sglang-jax/commit/82500e0a3704e3b006b6c6e2ce1aebebd8e0af11 | hit | 17 | 1 | https://github.com/vllm-project/vllm/pull/18145 @ 2025-05-23 |  |
| TPU | Qwen 3.5 | https://github.com/vllm-project/tpu-inference/pull/2004 | miss: flagged a later PR instead | 20 | 0 | https://github.com/vllm-project/tpu-inference/pull/2086 @ 2026-04-06 | no class name (Qwen3_5MoeForConditionalGeneration) or HF repo name (Qwen3.5-397B-A17B) in diff/message |
| TPU | Kimi K2.5 | https://github.com/sgl-project/sglang-jax/pull/1331 | hit | 10 | 3 | https://github.com/sgl-project/sglang/pull/23001 @ 2026-04-20 |  |
| TPU | GLM-4.5 | https://github.com/sgl-project/sglang-jax/pull/907 | hit | 12 | 2 | https://github.com/vllm-project/vllm/pull/26251 @ 2025-10-05 |  |
| TPU | GLM-5 | https://github.com/sgl-project/sglang-jax/pull/1037 | hit | 41 | 4 | https://github.com/sgl-project/sglang/pull/23001 @ 2026-04-20 |  |
| TPU | MiniMax-M2 | https://github.com/sgl-project/sglang-jax/pull/1278 | hit | 8 | 5 | https://github.com/vllm-project/tpu-inference/pull/1388 @ 2026-01-08 |  |
| TPU | MiniMax-M3 | https://github.com/sgl-project/sglang-jax/pull/1706 | hit | 1 | 0 | https://github.com/sgl-project/sglang-jax/pull/1706 @ 2026-09-30 |  |
| TPU | gpt-oss | https://github.com/vllm-project/tpu-inference/pull/861 | hit | 22 | 0 | https://github.com/vllm-project/tpu-inference/pull/861 @ 2025-10-27 |  |
| TPU | Gemma 4 | https://github.com/vllm-project/tpu-inference/pull/2130 | hit | 23 | 0 | https://github.com/vllm-project/tpu-inference/pull/2130 @ 2026-04-03 |  |

## Reading the misses (7 of 35)

| Verified event | Kind | Why missed |
|---|---|---|
| DeepSeek V4 / Ascend, vllm-ascend#8648 | release-branch commit (releases/v0.13.0), dated by tag | The rule scans default branches only. |
| Qwen 3 / Ascend, vllm-ascend#717 | user-set **upper bound** (a CI test) | Not an enabling PR. Its diff has no class name and no ascend/npu path token. A miss here is expected. |
| GLM-4.5 / Ascend, vllm-ascend#2601 | user-set **upper bound** (a bugfix) | Not an enabling PR. Its diff says "glm4" but not `Glm4MoeForCausalLM` or "GLM-4.5". Expected. |
| GLM-5 / Ascend, vllm-ascend#6642 | enabling PR | The diff uses the model type `glm_moe_dsa`, not the class `GlmMoeDsaForCausalLM` or "GLM-5". |
| gpt-oss / Ascend, sglang#14197 | enabling PR | The sglang NPU code lives in files without an npu/ascend path token. The diff uses `gpt_oss`, not `GptOssForCausalLM` or "gpt-oss-120b". |
| Qwen 3.5 / Ascend, sglang#18544 | enabling PR | Same sglang path problem (`hybrid_linear_attn_backend.py`, `modelslim.py`). The diff uses `qwen3_5`, not the class or "Qwen3.5-397B-A17B". |
| Qwen 3.5 / TPU, tpu-inference#2004 | enabling PR (also an upper bound) | The message says "Qwen3.5". The rule looks for the full repo name "Qwen3.5-397B-A17B" or the class `Qwen3_5MoeForConditionalGeneration`. |

**Excluding the two user-set upper bounds,** which are fixes and tests rather than enabling PRs, recall is **28 of 33**. Ascend is weak at **6 of 10** enabling events; TPU is **9 of 10** and CUDA **13 of 13**.

## Proposed changes (NOT applied; the rule is unchanged)

Checked only against the 7 missed events. Their effect on precision is not measured.
1. **P-B1: also match `config.json` `model_type`** (e.g. `glm_moe_dsa`, `gpt_oss`, `qwen3_5_moe`) in the diff or message.
   - Recovers vllm-ascend#6642 and sglang#14197 (both have the exact model_type in the diff).
2. **P-B2: also match a release "family" name**, i.e. the HF repo name with the size/variant suffix removed (e.g. "Qwen3.5" from "Qwen3.5-397B-A17B"). Case-insensitive, whole-token.
   - Recovers tpu-inference#2004 ("Add initial support for Qwen3.5").
   - Risk: broad family names (e.g. "Qwen3") would raise many more candidates. Whole-token matching and the platform path test keep this bounded.
3. **P-B3: accept a platform tag in the PR/commit title as an alternative to path tokens,** in the shared repos only (vllm, sglang). Whole-token `[NPU]`, `[Ascend]`, `[TPU]`, `[JAX]`. This mirrors the frozen method's P2 rule (title/labels or path).
   - Recovers the path part for sglang#18544 and #14197.
   - Combined with P-B1 or P-B2: #14197 (P-B1) and #18544 (P-B2: title "Support qwen3.5").
4. **P-B4: also scan vllm-ascend release branches** (`releases/*`) and date them with the first tag containing the commit.
   - Recovers vllm-ascend#8648.
   - Costs extra API calls per run.

Upper-bound events (#717, #2601) are not targets for the rule. They enter the data only by reviewer decision.
