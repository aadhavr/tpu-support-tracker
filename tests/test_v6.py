"""Tests for the forward-test start (PUBLISH_DATE) and the fixed baseline table."""
import json
import os
import unittest
from datetime import datetime, timezone

from tracker import site, store
from tracker.scorecard import build_scorecard

CFG = json.load(open(os.path.join(store.ROOT, "config.json")))
NOW = datetime(2026, 11, 28, tzinfo=timezone.utc)


class ForwardTest(unittest.TestCase):
    def test_config_ships_set(self):
        self.assertIn("PUBLISH_DATE", CFG["scorecard"])
        self.assertEqual(CFG["scorecard"]["PUBLISH_DATE"], "2026-12-26T08:23:00Z")

    def test_not_started_counts_nothing(self):
        cfg = json.loads(json.dumps(CFG)); cfg["scorecard"]["PUBLISH_DATE"] = None
        card = build_scorecard(store.load("releases"), store.load("events"), cfg, NOW)
        self.assertFalse(card["started"])
        self.assertEqual((card["counted"], card["decided"], card["rows"]), (0, 0, []))
        self.assertEqual(card["prediction_status"], "not_started")
        html = site.scorecard_view(card, embed_mode=True)
        self.assertIn("starts at publication", html)

    def test_started_counts_from_publish_date(self):
        cfg = json.loads(json.dumps(CFG)); cfg["scorecard"]["PUBLISH_DATE"] = "2026-11-12T00:00:00Z"
        card = build_scorecard(store.load("releases"), store.load("events"), cfg, NOW)
        self.assertTrue(card["started"])
        self.assertTrue(all(r["t0_utc"] >= "2026-11-12" for r in card["rows"]))
        self.assertEqual(card["since"], "2026-11-12T00:00:00Z")


class Baseline(unittest.TestCase):
    def test_baseline_table(self):
        h = site.baseline_table()
        self.assertIn("Mistral Large 4", h)
        self.assertIn("Ergo", h)
        self.assertIn("GLM-5.4", h)
        self.assertIn("3 of 9", h)
        self.assertIn("2 of 12", h)

    def test_baseline_in_both_states(self):
        started = {"started": True, "since": "2026-12-01T00:00:00Z", "window_days": 14, "prediction": "p", "counted": 0,
                   "decided": 0, "within_decided": 0, "within_provisional": 0, "prediction_status": "open", "rows": [], "note": "n"}
        self.assertIn("Ergo", site.scorecard_view(started))
        self.assertIn("1 of 7 new non-Google models", site.scorecard_view(started, embed_mode=True))


if __name__ == "__main__":
    unittest.main()
