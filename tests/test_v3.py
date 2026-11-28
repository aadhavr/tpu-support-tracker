"""Tests for the 2026-11-07 changes: TorchTPU repos, event kinds, author labels, discovery, scorecard."""
import unittest
import urllib.error
from datetime import datetime, timezone

from tracker import authors as A
from tracker.core import path_matches_platform
from tracker.pipeline import (apply_kinds, discover_releases, fork_skip_reason, kind_hints, relative_gaps, _empty_event)
from tracker.scorecard import build_scorecard, within


class Authors(unittest.TestCase):
    def test_email_domain(self):
        self.assertEqual(A.classify_identity("a@google.com")[0], "Google")
        self.assertEqual(A.classify_identity("x@inferact.ai")[0], "Inferact")
        self.assertEqual(A.classify_identity("w@radixark.ai")[0], "RadixArk")
        self.assertEqual(A.classify_identity("b@primatrix.ai")[0], "other (primatrix.ai)")
        self.assertEqual(A.classify_identity("n@mistral.ai")[0], "model lab")

    def test_generic_domains_are_unknown(self):
        for em in ("1639206518@qq.com", "x@gmail.com", "42087078+u@users.noreply.github.com", "xl@xldeMacBook-Pro.local",
                   "t1v-n@x.c.cloud-tpu-inference-test.internal"):
            self.assertEqual(A.classify_identity(em)[0], "unknown", em)

    def test_org_and_profile(self):
        self.assertEqual(A.classify_identity("x@gmail.com", orgs=["google"])[0], "Google")
        self.assertEqual(A.classify_identity(None, orgs=["sgl-project"])[0], "unknown")  # project org, not an employer
        self.assertEqual(A.classify_identity(None, company="Google")[0], "Google")
        self.assertEqual(A.classify_identity(None, company="RadixArk")[0], "RadixArk")
        self.assertEqual(A.classify_identity(None, company=None, bio=None)[0], "unknown")

    def test_bot(self):
        self.assertEqual(A.classify_identity("sglangbot@gmail.com", orgs=["sgl-project"], login="sglang-bot")[0], "unknown")
        self.assertIn("bot", A.classify_identity(None, login="dependabot[bot]")[1])

    def test_event_label_and_same_account(self):
        ppl = [dict(role="PR author", login="zorrofox", label="Google", evidence="profile"),
               dict(role="commit author", login="Iamleos", label="other (primatrix.ai)", evidence="email"),
               dict(role="commit author", login="bzgoogle", label="unknown", evidence="no rule applies"),
               dict(role="commit author", login="bzgoogle", label="Google", evidence="email domain google.com")]
        A.same_account_link(ppl)
        self.assertEqual(ppl[2]["label"], "Google")
        self.assertEqual(A.event_label(ppl), "Google + other (primatrix.ai)")
        self.assertEqual(A.event_label([dict(label="unknown")]), "unknown")


class _GH:
    def __init__(self, upstream_has=()):
        self.has = set(upstream_has)

    def get(self, path, params=None):
        sha = path.rsplit("/", 1)[1]
        if sha in self.has:
            return {"sha": sha}
        raise urllib.error.HTTPError(path, 404, "nf", {}, None)


class ForkRepos(unittest.TestCase):
    rc = dict(platforms=["TPU"], upstream=["sgl-project/sglang"], not_before="2026-10-20T00:00:00Z")

    def test_not_before(self):
        self.assertEqual(fork_skip_reason(_GH(), "r", self.rc, "a1", "x", "2026-10-19T23:00:00Z"), "dated before 2026-10-20T00:00:00Z")

    def test_sync_title(self):
        self.assertEqual(fork_skip_reason(_GH(), "r", self.rc, "a1", "[Sync] upstream 2026-11-01", "2026-11-01T00:00:00Z"),
                         "upstream sync commit")

    def test_upstream_reachable(self):
        self.assertIn("reachable from upstream", fork_skip_reason(_GH({"a1"}), "r", self.rc, "a1", "x", "2026-11-01T00:00:00Z"))

    def test_counted(self):
        self.assertIsNone(fork_skip_reason(_GH(), "r", self.rc, "b2", "[TPU] Kimi K3.1 Pro support", "2026-11-05T02:58:02Z"))

    def test_torchtpu_paths(self):
        self.assertTrue(path_matches_platform("src/vllm_torchtpu/models/vllm/kimi_k3/model.py", "TPU"))
        self.assertTrue(path_matches_platform("torch_tpu/csrc/ops.cpp", "TPU"))
        self.assertFalse(path_matches_platform("python/sglang/srt/models/kimi_k3.py", "TPU"))

    def test_kind_hints(self):
        self.assertEqual(kind_hints(["sglang_tpu/attention/pallas/dsa_key_store.py", "test/registered/unit/test_x.py"], "TPU"),
                         ["optimized", "runs"])
        self.assertEqual(kind_hints(["docs/supported_models.md"], "TPU"), ["runs"])
        self.assertEqual(kind_hints(["x.py"], "CUDA"), [])


class _HF:
    """Org listing: an old repo first getting weights now (Mistral Large 4 case), an old class, a reused class."""
    models = [
        dict(id="m/Large-4", createdAt="2026-09-30T18:35:13Z", config=dict(architectures=["MistralLarge4X"], model_type="ml4")),
        dict(id="m/Old-Model", createdAt="2025-01-01T00:00:00Z", config=dict(architectures=["OldClass"])),
        dict(id="m/Old-Known", createdAt="2025-02-01T00:00:00Z", config=dict(architectures=["KnownClass"])),
        dict(id="m/New-Reuse", createdAt="2026-11-03T00:00:00Z", config=dict(architectures=["KnownClass"])),
    ]
    t0 = {"m/Large-4": "2026-10-29T14:11:16Z", "m/Old-Model": "2025-01-02T00:00:00Z", "m/New-Reuse": "2026-11-03T01:00:00Z"}

    def list_models(self, org, sort="createdAt"):
        return list(self.models)

    def model_info(self, repo):
        return dict(siblings=[dict(rfilename="model.safetensors", size=50e9)])

    def config_arch_and_type(self, repo):
        return [], None

    def commits(self, repo):
        return [dict(id="c1", date=self.t0[repo])]

    def tree(self, repo, rev):
        return [dict(path="model.safetensors")]


class Discovery(unittest.TestCase):
    cfg = dict(orgs=["m"], lab_names={"m": "M"}, min_weight_gb=10, discover_created_since="2026-11-01T00:00:00Z",
               new_arch_since="2026-10-20T00:00:00Z")

    def test_class_first_appearance(self):
        releases, events, known = [], [], {"KnownClass"}
        added = discover_releases(_HF(), self.cfg, releases, known, events, "2026-11-07", log=lambda *a: None)
        got = {r["hf_repo"]: r["new_arch"] for r in added}
        self.assertEqual(got, {"m/Large-4": True, "m/New-Reuse": False})  # repo created before the window is found
        self.assertIn("OldClass", known)  # pre-window class: marked known, no release
        self.assertEqual([r["t0_utc"] for r in added if r["hf_repo"] == "m/Large-4"], ["2026-10-29T14:11:16Z"])
        tpu = [e for e in events if e["platform"] == "TPU"]
        self.assertTrue(all("kinds" in e and "author_label" in e for e in tpu))


def _cand(url, at, kinds=(), status="candidate", hints=(), pre=None, label=None):
    return dict(url=url, repo="r", merged_at=at, dating_basis="main merge", issue=1, status=status, kinds=list(kinds),
                kind_hints=list(hints), prechecked=pre, author_label=label, authors=[])


class Kinds(unittest.TestCase):
    def test_earliest_labelled_kind_and_relative_gap(self):
        rel = dict(release_id="T9", t0_utc="2026-11-02T00:00:00Z")
        tpu = _empty_event("T9", "TPU", True)
        tpu["candidates"] = [_cand("u2", "2026-11-06T00:00:00Z", ["optimized"]), _cand("u1", "2026-11-05T00:00:00Z", ["runs", "optimized"])]
        apply_kinds(tpu, rel)
        self.assertEqual(tpu["kinds"]["runs"]["url"], "u1")
        self.assertEqual(tpu["kinds"]["optimized"]["url"], "u1")
        self.assertEqual(tpu["kinds"]["runs"]["gap_h"], 72.0)
        self.assertEqual(tpu["status"], "none")  # the frozen first-specific event is not set by kind labels
        cuda = _empty_event("T9", "CUDA", True)
        cuda.update(status="verified", gap_h=48.0)
        relative_gaps([cuda, tpu])
        self.assertEqual(tpu["kinds"]["runs"]["relative_gap_h"], 24.0)


class Scorecard(unittest.TestCase):
    now = datetime(2026, 11, 30, tzinfo=timezone.utc)
    cfg = dict(scorecard=dict(PUBLISH_DATE="2026-10-20T00:00:00Z", since="2026-10-20T00:00:00Z", window_days=14, prediction="p", prediction_n=5,
                              prediction_max_within=2, exclude_labs=["Google"]))

    def test_within(self):
        c = dict(date="2026-11-04T18:27:25Z")
        self.assertEqual(within(c, dict(date="2026-11-05T02:58:02Z"), self.now, 14), "yes")
        self.assertEqual(within(c, dict(date="2026-11-20T00:00:00Z"), self.now, 14), "no")
        self.assertEqual(within(c, dict(date=None), self.now, 14), "no")
        self.assertEqual(within(c, dict(date=None), datetime(2026, 11, 10, tzinfo=timezone.utc), 14), "pending")
        self.assertEqual(within(dict(date=None), dict(date=None), self.now, 14), "pending (no CUDA event)")

    def _data(self, verified):
        rels = [dict(release_id="T%d" % i, model="M%d" % i, lab=lab, hf_repo="x/y", architecture="A%d" % i, new_arch=True,
                     t0_utc=f"2026-11-0{i}T00:00:00Z") for i, lab in enumerate(["L", "L", "Google", "L"], 1)]
        evs = []
        for r in rels:
            for p in ("CUDA", "TPU", "Ascend"):
                evs.append(_empty_event(r["release_id"], p, True))
        for e in evs:
            if e["platform"] == "CUDA":
                e.update(status="verified", event_at="2026-11-09T00:00:00Z", url="c", gap_h=1.0)
            if e["platform"] == "TPU" and e["release_id"] in ("T1", "T2"):
                if verified:
                    e.update(status="verified", event_at="2026-11-10T00:00:00Z", url="t", gap_h=2.0, author_label="Google")
                else:
                    e["candidates"] = [_cand("t", "2026-11-10T00:00:00Z", pre="x", label="unknown")]
        return rels, evs

    def test_google_excluded_and_counts(self):
        card = build_scorecard(*self._data(True), self.cfg, self.now)
        self.assertEqual([x["release_id"] for x in card["rows"]], ["T1", "T2", "T4"])
        self.assertEqual((card["decided"], card["within_decided"]), (3, 2))  # T4: no TPU 21 d after CUDA -> decided "no"
        self.assertEqual(card["prediction_status"], "open")
        self.assertEqual(card["rows"][0]["tpu_author_label"], "Google")

    def test_provisional_not_counted(self):
        card = build_scorecard(*self._data(False), self.cfg, self.now)
        self.assertEqual((card["within_decided"], card["within_provisional"]), (0, 2))
        self.assertEqual(card["rows"][0]["tpu_author_label"], "unknown*")


if __name__ == "__main__":
    unittest.main()
