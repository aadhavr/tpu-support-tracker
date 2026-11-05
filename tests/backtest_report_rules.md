# Backtest of the candidate rule, with rule changes P-B1 to P-B4 (2025-04-01 to 2026-11-04)

**In-sample: the rule was tuned on these misses.** P-B1 to P-B4 were proposed after the first backtest, from its 7 misses. Their recall gains on this history are therefore optimistic; only future releases test them out of sample.

Same code path as the daily run: `tracker.pipeline.scan_candidates` with `config.json` and the `rule` block switched per variant.
GitHub API calls are answered from local git clones by `scripts/backtest.py:LocalGit`. No issues were opened; data/ was not modified.

- **Clones:** fetched 2026-11-04/05; sglang-jax only up to 2026-10-20.
- **Release branches (P-B4):** the clones hold vllm-ascend tags, not its release branches, so the release-branch scan sees the tag-reachable commits that are not on main. That is the subset P-B4 can date anyway, since the dating rule needs a tag.
- **Dating:** tag dates in the backtest are the tagged commit's date (the GitHub tags API does not expose tag-object dates).
- **Targets:** 13 new-architecture releases × CUDA/TPU/Ascend, all open from the start; 35 verified events as the reference.

## Summary by variant

Review load = candidates in a cell dated before the verified PR, plus the verified PR if flagged (i.e. up to and including it). "Before" = candidates strictly before the verified PR (acceptance metric).

### CUDA

| Variant | Exact PR flagged | Later PR instead | Miss | All flagged | Precision (all) | Precision (reviewer view) | Review load median / max | Before verified: median / max |
|---|---|---|---|---|---|---|---|---|
| baseline | 13 / 13 | 0 | 0 | 811 | 1.6% | 76.5% | 1 / 3 | 0 / 2 |
| +B1 | 13 / 13 | 0 | 0 | 1667 | 0.8% | 68.4% | 1 / 5 | 0 / 4 |
| +B2 | 13 / 13 | 0 | 0 | 2467 | 0.5% | 68.4% | 1 / 5 | 0 / 4 |
| +B3 | 13 / 13 | 0 | 0 | 811 | 1.6% | 76.5% | 1 / 3 | 0 / 2 |
| +B4 | 13 / 13 | 0 | 0 | 811 | 1.6% | 76.5% | 1 / 3 | 0 / 2 |
| all | 13 / 13 | 0 | 0 | 2511 | 0.5% | 68.4% | 1 / 5 | 0 / 4 |
| all-B1 | 13 / 13 | 0 | 0 | 2467 | 0.5% | 68.4% | 1 / 5 | 0 / 4 |
| all-B2 | 13 / 13 | 0 | 0 | 1667 | 0.8% | 68.4% | 1 / 5 | 0 / 4 |
| all-B3 | 13 / 13 | 0 | 0 | 2511 | 0.5% | 68.4% | 1 / 5 | 0 / 4 |
| all-B4 | 13 / 13 | 0 | 0 | 2511 | 0.5% | 68.4% | 1 / 5 | 0 / 4 |
| +B3+B4 | 13 / 13 | 0 | 0 | 811 | 1.6% | 76.5% | 1 / 3 | 0 / 2 |

### TPU

| Variant | Exact PR flagged | Later PR instead | Miss | All flagged | Precision (all) | Precision (reviewer view) | Review load median / max | Before verified: median / max |
|---|---|---|---|---|---|---|---|---|
| baseline | 9 / 10 | 1 | 0 | 160 | 5.6% | 34.6% | 2.5 / 6 | 1.5 / 5 |
| +B1 | 9 / 10 | 1 | 0 | 307 | 2.9% | 22.0% | 4.0 / 13 | 3.0 / 12 |
| +B2 | 10 / 10 | 0 | 0 | 566 | 1.8% | 20.4% | 5.0 / 13 | 4.0 / 12 |
| +B3 | 9 / 10 | 1 | 0 | 161 | 5.6% | 34.6% | 2.5 / 6 | 1.5 / 5 |
| +B4 | 9 / 10 | 1 | 0 | 160 | 5.6% | 34.6% | 2.5 / 6 | 1.5 / 5 |
| all | 10 / 10 | 0 | 0 | 572 | 1.7% | 20.0% | 5.0 / 13 | 4.0 / 12 |
| all-B1 | 10 / 10 | 0 | 0 | 568 | 1.8% | 20.0% | 5.0 / 13 | 4.0 / 12 |
| all-B2 | 9 / 10 | 1 | 0 | 308 | 2.9% | 22.0% | 4.0 / 13 | 3.0 / 12 |
| all-B3 | 10 / 10 | 0 | 0 | 570 | 1.8% | 20.4% | 5.0 / 13 | 4.0 / 12 |
| all-B4 | 10 / 10 | 0 | 0 | 572 | 1.7% | 20.0% | 5.0 / 13 | 4.0 / 12 |
| +B3+B4 | 9 / 10 | 1 | 0 | 161 | 5.6% | 34.6% | 2.5 / 6 | 1.5 / 5 |

### Ascend

| Variant | Exact PR flagged | Later PR instead | Miss | All flagged | Precision (all) | Precision (reviewer view) | Review load median / max | Before verified: median / max |
|---|---|---|---|---|---|---|---|---|
| baseline | 6 / 12 | 5 | 1 | 834 | 0.7% | 26.1% | 1.5 / 6 | 0.5 / 6 |
| +B1 | 8 / 12 | 3 | 1 | 1540 | 0.5% | 20.5% | 2.5 / 11 | 2.0 / 10 |
| +B2 | 9 / 12 | 2 | 1 | 2477 | 0.4% | 22.0% | 2.0 / 11 | 1.5 / 10 |
| +B3 | 6 / 12 | 5 | 1 | 848 | 0.7% | 25.0% | 1.5 / 6 | 0.5 / 6 |
| +B4 | 7 / 12 | 4 | 1 | 1026 | 0.7% | 26.9% | 1.5 / 6 | 0.5 / 6 |
| all | 11 / 12 | 0 | 1 | 2974 | 0.4% | 22.9% | 2.5 / 11 | 2.0 / 10 |
| all-B1 | 11 / 12 | 0 | 1 | 2953 | 0.4% | 23.4% | 2.0 / 11 | 1.5 / 10 |
| all-B2 | 9 / 12 | 2 | 1 | 1884 | 0.5% | 20.9% | 2.5 / 11 | 2.0 / 10 |
| all-B3 | 10 / 12 | 1 | 1 | 2935 | 0.3% | 22.2% | 2.5 / 11 | 2.0 / 10 |
| all-B4 | 10 / 12 | 1 | 1 | 2536 | 0.4% | 22.2% | 2.5 / 11 | 2.0 / 10 |
| +B3+B4 | 7 / 12 | 4 | 1 | 1040 | 0.7% | 25.9% | 1.5 / 7 | 0.5 / 6 |

## Marginal effect of each change

Added alone to the baseline (Δ vs baseline), and removed from the full set (Δ = all − all-without-it). Recall = exact PR flagged; candidates = all flagged in the window.

| Change | Platform | Recall Δ (added alone) | Candidates Δ (added alone) | Recall Δ (removed from all) | Candidates Δ (removed from all) | Max before-verified with it (alone / in all) |
|---|---|---|---|---|---|---|
| P-B1 | CUDA | +0 | +856 | +0 | +44 | 4 / 4 |
| P-B1 | TPU | +0 | +147 | +0 | +4 | 12 / 12 |
| P-B1 | Ascend | +2 | +706 | +0 | +21 | 10 / 10 |
| P-B2 | CUDA | +0 | +1656 | +0 | +844 | 4 / 4 |
| P-B2 | TPU | +1 | +406 | +1 | +264 | 12 / 12 |
| P-B2 | Ascend | +3 | +1643 | +2 | +1090 | 10 / 10 |
| P-B3 | CUDA | +0 | +0 | +0 | +0 | 2 / 4 |
| P-B3 | TPU | +0 | +1 | +0 | +2 | 5 / 12 |
| P-B3 | Ascend | +0 | +14 | +1 | +39 | 6 / 10 |
| P-B4 | CUDA | +0 | +0 | +0 | +0 | 2 / 4 |
| P-B4 | TPU | +0 | +0 | +0 | +0 | 5 / 12 |
| P-B4 | Ascend | +1 | +192 | +1 | +438 | 6 / 10 |

## Acceptance rule

Keep a change only if the max candidates-per-cell before the verified PR stays ≤ 10 on every platform.

- P-B1 alone: max before-verified CUDA 4, TPU 12, Ascend 10 → FAILS.
- P-B2 alone: max before-verified CUDA 4, TPU 12, Ascend 10 → FAILS.
- P-B3 alone: max before-verified CUDA 2, TPU 5, Ascend 6 → passes.
- P-B4 alone: max before-verified CUDA 2, TPU 5, Ascend 6 → passes.
  - P-B1 breaks the rule in: TPU DeepSeek V4 (12 candidates before the verified PR; baseline 2).
  - P-B2 breaks the rule in: TPU DeepSeek V4 (12 candidates before the verified PR; baseline 2).

**Decision:** drop P-B1, P-B2; keep P-B3, P-B4. The full set (`all`) is reported above for comparison only.

- Final rule (`+B3+B4`): max before-verified CUDA 2, TPU 5, Ascend 6 → passes.

## Per verified event (final rule `+B3+B4` vs baseline)

| Platform | Model | Verified PR | Baseline | Final | Before verified (final) | First flagged (final) |
|---|---|---|---|---|---|---|
| Ascend | DeepSeek V4 | https://github.com/vllm-project/vllm-ascend/pull/8648 | later PR instead | hit | 0 | https://github.com/vllm-project/vllm-ascend/pull/8648 |
| Ascend | DeepSeek V4.1 | https://github.com/vllm-project/vllm-ascend/pull/16925 | hit | hit | 3 | https://github.com/vllm-project/vllm-ascend/pull/16544 |
| Ascend | Qwen 3 | https://github.com/vllm-project/vllm-ascend/pull/717 | later PR instead | later PR instead | 0 | https://github.com/vllm-project/vllm-ascend/pull/925 |
| Ascend | Qwen 3.5 | https://github.com/sgl-project/sglang/pull/18544 | later PR instead | later PR instead | 0 | https://github.com/vllm-project/vllm-ascend/pull/7109 |
| Ascend | Kimi K2.5 | https://github.com/vllm-project/vllm-ascend/pull/6755 | hit | hit | 0 | https://github.com/vllm-project/vllm-ascend/pull/6755 |
| Ascend | Kimi K3 | https://github.com/vllm-project/vllm-ascend/pull/14454 | hit | hit | 6 | https://github.com/sgl-project/sglang/pull/33465 |
| Ascend | GLM-4.5 | https://github.com/vllm-project/vllm-ascend/pull/2601 | later PR instead | later PR instead | 0 | https://github.com/vllm-project/vllm-ascend/pull/3270 |
| Ascend | GLM-5 | https://github.com/vllm-project/vllm-ascend/pull/6642 | later PR instead | later PR instead | 0 | https://github.com/sgl-project/sglang/pull/18655 |
| Ascend | MiniMax-M2 | https://github.com/vllm-project/vllm-ascend/pull/7105 | hit | hit | 2 | https://github.com/sgl-project/sglang/pull/17888 |
| Ascend | MiniMax-M3 | https://github.com/vllm-project/vllm-ascend/pull/13009 | hit | hit | 2 | https://github.com/sgl-project/sglang/pull/32045 |
| Ascend | gpt-oss | https://github.com/sgl-project/sglang/pull/14197 | miss (other PRs flagged) | miss (other PRs flagged) | 6 | https://github.com/sgl-project/sglang/pull/8983 |
| Ascend | Gemma 4 | https://github.com/sgl-project/sglang/pull/26147 | hit | hit | 1 | https://github.com/sgl-project/sglang/pull/23001 |
| CUDA | DeepSeek V4 | https://github.com/vllm-project/vllm/pull/40860 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/40860 |
| CUDA | DeepSeek V4.1 | https://github.com/vllm-project/vllm/pull/56228 | hit | hit | 1 | https://github.com/vllm-project/vllm/pull/56208 |
| CUDA | Qwen 3 | https://github.com/vllm-project/vllm/pull/15289 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/15289 |
| CUDA | Qwen 3.5 | https://github.com/vllm-project/vllm/pull/34110 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/34110 |
| CUDA | Kimi K2.5 | https://github.com/sgl-project/sglang/pull/17789 | hit | hit | 0 | https://github.com/sgl-project/sglang/pull/17789 |
| CUDA | Kimi K3 | https://github.com/vllm-project/vllm/pull/50000 | hit | hit | 2 | https://github.com/vllm-project/vllm/pull/50090 |
| CUDA | GLM-4.5 | https://github.com/vllm-project/vllm/pull/20736 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/20736 |
| CUDA | GLM-5 | https://github.com/vllm-project/vllm/pull/34124 | hit | hit | 1 | https://github.com/sgl-project/sglang/pull/15333 |
| CUDA | MiniMax-M2 | https://github.com/vllm-project/vllm/pull/27535 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/27535 |
| CUDA | MiniMax-M3 | https://github.com/vllm-project/vllm/pull/45381 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/45381 |
| CUDA | gpt-oss | https://github.com/sgl-project/sglang/pull/8824 | hit | hit | 0 | https://github.com/sgl-project/sglang/pull/8824 |
| CUDA | Gemma 4 | https://github.com/vllm-project/vllm/pull/38826 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/38826 |
| CUDA | Mistral Large 3 | https://github.com/vllm-project/vllm/pull/29757 | hit | hit | 0 | https://github.com/vllm-project/vllm/pull/29757 |
| TPU | DeepSeek V4 | https://github.com/vllm-project/tpu-inference/pull/3065 | hit | hit | 2 | https://github.com/vllm-project/tpu-inference/pull/2792 |
| TPU | Qwen 3 | https://github.com/sgl-project/sglang-jax/commit/82500e0a3704e3b006b6c6e2ce1aebebd8e0af11 | hit | hit | 1 | https://github.com/vllm-project/vllm/pull/18145 |
| TPU | Qwen 3.5 | https://github.com/vllm-project/tpu-inference/pull/2004 | later PR instead | later PR instead | 0 | https://github.com/vllm-project/tpu-inference/pull/2086 |
| TPU | Kimi K2.5 | https://github.com/sgl-project/sglang-jax/pull/1331 | hit | hit | 3 | https://github.com/sgl-project/sglang/pull/23001 |
| TPU | GLM-4.5 | https://github.com/sgl-project/sglang-jax/pull/907 | hit | hit | 2 | https://github.com/vllm-project/vllm/pull/26251 |
| TPU | GLM-5 | https://github.com/sgl-project/sglang-jax/pull/1037 | hit | hit | 4 | https://github.com/sgl-project/sglang/pull/23001 |
| TPU | MiniMax-M2 | https://github.com/sgl-project/sglang-jax/pull/1278 | hit | hit | 5 | https://github.com/vllm-project/tpu-inference/pull/1388 |
| TPU | MiniMax-M3 | https://github.com/sgl-project/sglang-jax/pull/1706 | hit | hit | 0 | https://github.com/sgl-project/sglang-jax/pull/1706 |
| TPU | gpt-oss | https://github.com/vllm-project/tpu-inference/pull/861 | hit | hit | 0 | https://github.com/vllm-project/tpu-inference/pull/861 |
| TPU | Gemma 4 | https://github.com/vllm-project/tpu-inference/pull/2130 | hit | hit | 0 | https://github.com/vllm-project/tpu-inference/pull/2130 |

Open cells (no verified event) drawing candidates under the final rule: CUDA: none; TPU: Kimi K3; Ascend: Mistral Large 3.
