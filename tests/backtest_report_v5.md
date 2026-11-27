# Org-list backtest (2026-11-27)

Releases with T0 on or after 2026-09-01 in data/releases.json, and whether their HF org was in the org list before and after the change.

| Release | HF repo | T0 | Org | In old list | In new list |
|---|---|---|---|---|---|
| DeepSeek V4.1 | deepseek-ai/DeepSeek-V4.1-Flash | 2026-09-10T03:11:52Z | deepseek-ai | yes | yes |
| Step-5 Preview | stepfun-ai/Step-5-Preview | 2026-09-20T03:51:34Z | stepfun-ai | **no** | yes |
| Mistral Large 4 | mistralai/Mistral-Large-4-1T-A52B | 2026-10-29T14:11:16Z | mistralai | yes | yes |
| ERNIE-5.5-Flash | baidu/ERNIE-5.5-Flash-Base-BF16 | 2026-10-30T04:54:13Z | baidu | **no** | yes |
| Kimi K3.1 | moonshotai/Kimi-K3.1-Pro | 2026-11-02T04:13:51Z | moonshotai | yes | yes |
| Inkling-2-Small | thinkingmachines/Inkling-2-Small | 2026-11-12T19:53:15Z | thinkingmachines | **no** | **no** |
| Hy4-flash | tencent/Hy4-flash | 2026-11-17T13:19:30Z | tencent | **no** | yes |
| Inkling-2-Mini | thinkingmachines/Inkling-2-Mini | 2026-11-20T22:02:14Z | thinkingmachines | **no** | **no** |

Under the old list 5 of 8 releases would never have been discovered by the daily run. Orgs absent from the new list (e.g. thinkingmachines) are not in the visible OpenRouter top 20, so the org watch has no evidence for them; they were added to the release table by hand (scripts/seed_v5.py).
