"""Tests for the 2026-11-27 changes: org list, org watch, v5 releases/events, scorecard."""
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone

from tracker import orgwatch, store
from tracker.scorecard import build_scorecard

CFG = json.load(open(os.path.join(store.ROOT, "config.json")))
MODELS = [dict(canonical_slug="a/x-1", hugging_face_id="NewLab/X-1"), dict(canonical_slug="b/y-1", hugging_face_id="Qwen/Y"),
          dict(canonical_slug="c/closed", hugging_face_id=None)]


class OrgList(unittest.TestCase):
    def test_meta_models_and_stepfun_in_config(self):
        self.assertIn("meta-models", CFG["orgs"]); self.assertIn("stepfun-ai", CFG["orgs"])
        self.assertEqual(CFG["lab_names"]["meta-models"], "Meta")

    def test_org_watch_adds_only_new_open_orgs_and_logs(self):
        cfg = dict(orgs=["Qwen"], lab_names={})
        with tempfile.TemporaryDirectory() as d:
            old = store.DATA; store.DATA = d
            try:
                ch = orgwatch.update_orgs(cfg, ["c/closed", "a/x-1", "b/y-1", "a/x-1"], MODELS, "2026-11-27", log=lambda *_: None)
                self.assertEqual([c["org"] for c in ch], ["NewLab"])
                self.assertEqual(cfg["orgs"], ["Qwen", "NewLab"])
                self.assertEqual(json.load(open(os.path.join(d, "org_changes.json")))[0]["rank_seen"], 2)
                self.assertEqual(orgwatch.update_orgs(cfg, ["a/x-1"], MODELS, "2026-11-28", log=lambda *_: None), [])  # no repeat
            finally:
                store.DATA = old

    def test_top_n_cut_and_ranking_parse(self):
        self.assertEqual(orgwatch.open_orgs(["c/closed", "a/x-1"], MODELS, top_n=1), [])
        html = ('{"model_permaslug":"a/x-1","total_prompt_tokens":5,"total_completion_tokens":1}'
                '{"model_permaslug":"b/y-1","total_prompt_tokens":50,"total_completion_tokens":1}')
        self.assertEqual(orgwatch.ranked_slugs_from_html(html), ["b/y-1", "a/x-1"])

    def test_data_org_log_matches_config(self):
        logged = {c["org"] for c in store.load("org_changes", [])}
        self.assertTrue(logged <= set(CFG["orgs"]))
        self.assertTrue({"tencent", "baidu"} <= logged)


class V5Data(unittest.TestCase):
    def setUp(self):
        self.rel = {r["release_id"]: r for r in store.load("releases")}
        self.ev = {(e["release_id"], e["platform"]): e for e in store.load("events")}

    def test_new_releases(self):
        for rid in ("T003", "T004", "T005", "T006", "T007"):
            self.assertTrue(self.rel[rid]["new_arch"])
        self.assertEqual(self.rel["T005"]["t0_utc"], "2026-11-17T13:19:30Z")

    def test_dsv41_tpu_verified(self):
        ev = self.ev[("R04", "TPU")]
        self.assertEqual(ev["status"], "verified")
        self.assertEqual(ev["event_at"], "2026-11-16T17:07:58Z")
        self.assertTrue(ev["url"].endswith("/sglang-torchtpu/pull/2101"))
        self.assertIn("Google", ev["author_label"])

    def test_frozen_snapshot_unchanged(self):
        snap = json.load(open(os.path.join(store.SNAP, "2026-11-05.json"), encoding="utf-8"))
        self.assertEqual(snap["tpu_minus_cuda"]["median_h"], 2428.9)

    def test_scorecard_since_window(self):
        cfg = json.loads(json.dumps(CFG)); cfg["scorecard"]["PUBLISH_DATE"] = "2026-10-20T00:00:00Z"
        card = build_scorecard(store.load("releases"), store.load("events"), cfg, datetime(2026, 12, 24, 3, 0, tzinfo=timezone.utc))
        ids = [r["release_id"] for r in card["rows"]]
        self.assertIn("T001", ids)
        self.assertIn("T010", ids)  # Amazon Ergo
        self.assertIn("T012", ids)  # Mistral 5
        self.assertNotIn("T007", ids)  # Step-5 (T0 2026-09-20) excluded
        self.assertNotIn("T002", ids)  # Kimi K3.1 reused arch excluded
        row = {r["release_id"]: r for r in card["rows"]}
        self.assertEqual(row["T003"]["within_window"], "no")
        self.assertEqual(row["T010"]["within_window"], "yes")
        self.assertTrue(row["T001"]["cuda"]["date"].startswith("2026-11-13"))


if __name__ == "__main__":
    unittest.main()
