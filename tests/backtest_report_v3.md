# Backtest after the 2026-11-07 changes (TorchTPU repos, `torchtpu` path token, fork-history exclusion)

Same method as `tests/backtest_report_rules.md`: final rule (+B3+B4), 2025-04-01 to 2026-11-04, the 13 frozen new-architecture releases, 35 verified events, `tracker.pipeline.scan_candidates` answered from local clones (`scripts/backtest.py:LocalGit`). Run 2026-11-07.

- Clones: the five original repos as in the earlier report (fetched 2026-11-04/05); vllm-torchtpu, sglang-torchtpu and torch_tpu fetched 2026-11-07.
- Fork repos: a commit counts only if it is not reachable from the upstream clone's branches (vllm-torchtpu → tpu-inference, sglang-torchtpu → sglang), its title is not an upstream sync, and it is dated on or after 2026-10-20. So these repos contribute only 2026-10-20..2026-11-04 to this window.
- Releases added to the tracker after the freeze (Mistral Large 4, Kimi K3.1) are not targets here: they have no verified reference events.

| Platform | | Verified | Exact PR flagged | Later PR instead | Miss | All flagged | Exact among all | Reviewer view | Exact in view | Load median | Load max | Before median | Before max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CUDA | before | 13 | 13 | 0 | 0 | 811 | 13 | 17 | 13 | 1 | 3 | 0 | 2 |
| CUDA | after | 13 | 13 | 0 | 0 | 811 | 13 | 17 | 13 | 1 | 3 | 0 | 2 |
| TPU | before | 10 | 9 | 1 | 0 | 161 | 9 | 26 | 9 | 2.5 | 6 | 1.5 | 5 |
| TPU | after | 10 | 9 | 1 | 0 | 220 | 9 | 26 | 9 | 2.5 | 6 | 1.5 | 5 |
| Ascend | before | 12 | 7 | 4 | 1 | 1040 | 7 | 27 | 7 | 1.5 | 7 | 0.5 | 6 |
| Ascend | after | 12 | 7 | 4 | 1 | 1040 | 7 | 27 | 7 | 1.5 | 7 | 0.5 | 6 |

**Result:** every per-event outcome is unchanged (same exact hits, later-PR cells and miss on all three platforms; same review load). The only change is +59 TPU candidates, all from the new repos (sglang-torchtpu 54, vllm-torchtpu 5, torch_tpu 0), all dated 2026-10-20 or later: after every verified TPU event, or in the open cells (Kimi K3 15, DeepSeek V4.1 0). TPU precision over all flagged candidates falls from 5.6% (9/161) to 4.1% (9/220).

Candidates by repo and platform (after): sgl-project/sglang-jax|TPU 67, sgl-project/sglang-torchtpu|TPU 54, sgl-project/sglang|Ascend 257, sgl-project/sglang|CUDA 350, sgl-project/sglang|TPU 26, vllm-project/tpu-inference|TPU 64, vllm-project/vllm-ascend|Ascend 780, vllm-project/vllm-torchtpu|TPU 5, vllm-project/vllm|Ascend 3, vllm-project/vllm|CUDA 461, vllm-project/vllm|TPU 4.

**Not testable on this history:** whether the fork rule finds future TorchTPU events. Kimi K3.1 (sglang-torchtpu#1943) is outside this window and was pre-checked by hand instead (`nov4/semi_test/v3/k31_handcheck.md`).
