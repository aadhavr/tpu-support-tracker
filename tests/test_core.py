import json
import os
import unittest

from tracker.core import (gap_hours, median, path_matches_platform, path_tokens, relative_gap_hours,
                          spearman, spearman_bootstrap_ci, support_date)
from tracker.pipeline import text_matches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PathTokenizer(unittest.TestCase):
    def test_split_chars(self):
        self.assertEqual(path_tokens("a/b_c-d.e=f,g h"), ["a", "b", "c", "d", "e", "f", "g", "h"])

    def test_output_is_not_tpu(self):  # known bug: substring 'tpu' inside 'output'
        self.assertFalse(path_matches_platform("python/sglang/srt/layers/mla_output_gate.py", "TPU"))

    def test_input_is_not_npu(self):  # known bug: substring 'npu' inside 'input'
        self.assertFalse(path_matches_platform("vllm/inputs/input_processor.py", "Ascend"))

    def test_chip_is_not_hip(self):
        self.assertFalse(path_matches_platform("csrc/chip/ship.cu", "TPU"))

    def test_whole_tokens(self):
        self.assertTrue(path_matches_platform("tpu_inference/models/jax/gpt_oss.py", "TPU"))
        self.assertTrue(path_matches_platform("python/sgl_jax/srt/models/qwen3.py", "TPU"))
        self.assertTrue(path_matches_platform("vllm/attention/ops/pallas_kv.py", "TPU"))
        self.assertTrue(path_matches_platform("vllm_ascend/models/deepseek_v4.py", "Ascend"))
        self.assertTrue(path_matches_platform("python/sglang/srt/layers/attention/npu_backend.py", "Ascend"))
        self.assertTrue(path_matches_platform("configs/E=256,device_name=TPU_v6e.json", "TPU"))

    def test_case_insensitive(self):
        self.assertTrue(path_matches_platform("docs/TPU/README.md", "TPU"))

    def test_cuda_model_dirs(self):
        dirs = ("vllm/model_executor/models", "vllm/models")
        self.assertTrue(path_matches_platform("vllm/model_executor/models/qwen3.py", "CUDA", dirs))
        self.assertTrue(path_matches_platform("vllm/models/kimi_k3/nvidia/model.py", "CUDA", dirs))
        self.assertFalse(path_matches_platform("vllm/model_executor/layers/fused_moe.py", "CUDA", dirs))
        self.assertFalse(path_matches_platform("vllm/models_extra/x.py", "CUDA", dirs))


class DatingRule(unittest.TestCase):
    def test_main_earlier(self):
        d, b = support_date("2026-08-28T01:29:11Z", "2026-09-03T15:36:49Z")
        self.assertEqual((d.isoformat(), b), ("2026-08-28T01:29:11+00:00", "main merge"))

    def test_tag_earlier(self):  # vllm-ascend #88: tag v0.7.1rc1 before main cherry-pick #127
        d, b = support_date("2025-02-21T09:07:37Z", "2025-02-19T09:11:58Z")
        self.assertEqual((d.isoformat(), b), ("2025-02-19T09:11:58+00:00", "first tag"))

    def test_release_branch_only(self):
        d, b = support_date(None, "2026-04-24T03:29:33Z")
        self.assertEqual(b, "first tag")

    def test_none(self):
        self.assertEqual(support_date(None, None), (None, "none"))

    def test_offsets(self):
        d, _ = support_date("2026-02-11T22:22:22+08:00", None)
        self.assertEqual(d.isoformat(), "2026-02-11T14:22:22+00:00")


class Gaps(unittest.TestCase):
    def test_gap(self):
        self.assertEqual(gap_hours("2026-07-07T22:00:40Z", "2026-04-23T09:08:15Z"), 1812.9)  # DeepSeek V4 TPU (frozen)

    def test_negative_gap(self):
        self.assertEqual(gap_hours("2025-04-07T11:06:42Z", "2025-04-28T09:09:23Z"), -502.0)  # Qwen3 CUDA (frozen)

    def test_relative(self):
        self.assertEqual(relative_gap_hours(1812.9, 88.4), 1724.5)
        self.assertIsNone(relative_gap_hours(None, 3.0))


class Stats(unittest.TestCase):
    def test_median(self):
        self.assertEqual(median([3, 1, 2]), 2)
        self.assertEqual(median([4, 1, 2, 3]), 2.5)
        self.assertIsNone(median([]))

    def test_spearman_perfect_and_ties(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [1, 1, 2, 2]), 0.894427, places=5)

    def test_ci_small_n(self):
        self.assertEqual(spearman_bootstrap_ci([1, 2, 3], [1, 2, 3])[1], None)

    def test_frozen_reproduced(self):
        """The seeded data must reproduce the frozen 2026-11-05 numbers exactly."""
        with open(os.path.join(ROOT, "data", "snapshots", "2026-11-05.json")) as f:
            snap = json.load(f)
        self.assertEqual(snap["tpu_minus_cuda"]["median_h"], 2428.9)
        self.assertEqual(snap["tpu_minus_cuda"]["n"], 10)
        self.assertEqual(snap["ascend_minus_cuda"]["median_h"], 693.3)
        self.assertEqual(snap["ascend_minus_cuda"]["n"], 12)
        self.assertEqual(snap["tpu_trend"]["rho"], -0.588)
        self.assertEqual(snap["tpu_trend"]["ci90"], [-0.868, -0.113])
        self.assertEqual(snap["absolute"]["CUDA"]["median_h"], 7.3)
        self.assertEqual(snap["absolute"]["TPU"]["median_h"], 2444.7)
        self.assertEqual(snap["absolute"]["Ascend"]["median_h"], 726.1)

    def test_summary_recomputes_frozen(self):
        from tracker import store
        from tracker.summary import build_summary
        releases = [r for r in store.load("releases") if r.get("source") == "frozen seed 2026-11-05"]
        ids = {r["release_id"] for r in releases}
        # Only frozen-seeded verified events; anything verified later by the tracker is reset.
        events = [dict(e, status=e["status"] if (e.get("dating_basis") or "").startswith("frozen") else "none")
                  for e in store.load("events") if e["release_id"] in ids]
        s = build_summary(releases, events, as_of="x")
        self.assertEqual(s["tpu_minus_cuda"]["median_h"], 2428.9)
        self.assertEqual(s["tpu_trend"]["ci90"], [-0.868, -0.113])


class Matching(unittest.TestCase):
    rel = dict(architecture="DeepseekV41ForCausalLM", hf_repo="deepseek-ai/DeepSeek-V4.1-Flash")

    def test_class_name(self):
        self.assertEqual(text_matches(self.rel, "", ["+class DeepseekV41ForCausalLM(nn.Module):"]), "DeepseekV41ForCausalLM")

    def test_repo_name_case_insensitive(self):
        self.assertEqual(text_matches(self.rel, "Add deepseek-v4.1-flash on TPU", []), "DeepSeek-V4.1-Flash")

    def test_no_match(self):
        self.assertIsNone(text_matches(self.rel, "Refactor MoE", ["+x = 1"]))


if __name__ == "__main__":
    unittest.main()


class RuleChanges(unittest.TestCase):
    """P-B1..P-B4 (adopted 2026-11-05)."""
    rule = dict(model_type=True, family_name=True, title_tags=True)

    def test_family_name(self):
        from tracker.pipeline import family_name
        self.assertEqual(family_name("Qwen/Qwen3.5-397B-A17B"), "Qwen3.5")
        self.assertEqual(family_name("openai/gpt-oss-120b"), "gpt-oss")
        self.assertEqual(family_name("deepseek-ai/DeepSeek-V4-Pro"), "DeepSeek-V4")
        self.assertEqual(family_name("mistralai/Mistral-Large-3-675B-Instruct-2512"), "Mistral-Large-3")
        self.assertEqual(family_name("google/gemma-4-31B-it"), "gemma-4")
        self.assertEqual(family_name("moonshotai/Kimi-K2.5"), "Kimi-K2.5")

    def test_family_whole_token_and_version_guard(self):
        from tracker.pipeline import _token_regex
        rx = _token_regex("DeepSeek-V4")
        self.assertTrue(rx.search("[Model] DeepSeek V4 support"))
        self.assertTrue(rx.search("models/deepseek_v4.py"))
        self.assertFalse(rx.search("DeepSeek-V4.1-Flash"))
        self.assertFalse(rx.search("DeepSeek-V41"))
        rx = _token_regex("Qwen3.5")
        self.assertTrue(rx.search("Add initial support for Qwen3.5, Mamba"))
        self.assertTrue(rx.search("qwen3_5.py"))
        self.assertFalse(rx.search("Qwen3.6"))

    def test_model_type_match(self):
        rel = dict(architecture="GlmMoeDsaForCausalLM", hf_repo="zai-org/GLM-5", model_type="glm_moe_dsa")
        self.assertIsNone(text_matches(rel, "", ["+from .glm_moe_dsa import X"]))  # base rule: no match
        self.assertEqual(text_matches(rel, "", ["+from .glm_moe_dsa import X"], dict(model_type=True)), "model_type:glm_moe_dsa")

    def test_title_tags_shared_repos_only(self):
        from tracker.pipeline import platform_matches
        shared = dict(shared=True, cuda_model_dirs=("python/sglang/srt/models",))
        paths = ["python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py"]
        self.assertIsNone(platform_matches("Ascend", paths, "[Ascend]Support qwen3.5", shared))  # base rule
        self.assertEqual(platform_matches("Ascend", paths, "[Ascend]Support qwen3.5", shared, self.rule), "title")
        self.assertIsNone(platform_matches("Ascend", paths, "[Ascend]Support qwen3.5", dict(shared=False), self.rule))
        self.assertIsNone(platform_matches("TPU", paths, "Fix output shape", shared, self.rule))  # no substring 'tpu'
        self.assertIsNone(platform_matches("Ascend", paths, "Refactor input pipeline", shared, self.rule))  # no 'npu'
