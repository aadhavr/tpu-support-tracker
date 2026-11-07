"""Backtest the candidate rule on history with the SAME code path as the daily run (tracker.pipeline.scan_candidates).

GitHub API calls are answered from local git clones by LocalGit, which implements the subset of the GitHub client used by
scan_candidates. No issues are opened and data/ is not modified.

Usage:
  python -m scripts.backtest scan <clones_dir> <repo> <out.json> [since] [until]
  python -m scripts.backtest report <out_dir> <clones_dir> <report.md>
"""
import copy
import json
import os
import re
import subprocess
import sys

from tracker import store
from tracker.core import median, parse_ts, path_matches_platform
from tracker.pipeline import PLATFORMS, scan_candidates, text_matches

SINCE, UNTIL = "2025-04-01T00:00:00Z", "2026-11-04T23:59:59Z"


class LocalGit:
    """Answers the GitHub REST calls used by scan_candidates from a local clone (read-only git commands)."""

    def __init__(self, clones_dir, until=UNTIL, cache_dir=None):
        self.dir = clones_dir
        self.until = until
        self.calls = 0
        self.dry_run = True
        self.cache_dir = cache_dir  # optional on-disk cache of commit details (speed only; not part of the rule)
        self.exist_only = set()  # upstream repos of a scanned fork: /commits/<sha> answers only "exists upstream?"

    def _d(self, repo):
        return os.path.join(self.dir, repo.replace("/", "_", 1))

    def _git(self, repo, *args):
        return subprocess.run(["git", "-C", self._d(repo)] + list(args), capture_output=True, text=True,
                              errors="replace").stdout

    def _ref(self, repo):
        r = subprocess.run(["git", "-C", self._d(repo), "rev-parse", "-q", "--verify", "origin/main"], capture_output=True)
        return "origin/main" if r.returncode == 0 else "HEAD"

    def get(self, path, params=None):
        self.calls += 1
        params = params or {}
        m = re.match(r"/repos/([^/]+/[^/]+)(/.*)?$", path)
        repo, rest = m.group(1), m.group(2) or ""
        if rest == "":
            return {"default_branch": "main"}
        if rest == "/branches":
            # Release branches are not in the local clones; their tagged commits are (tags were fetched).
            # One pseudo-branch stands for "tag-reachable commits not on main".
            return [{"name": "releases/__tagged__"}] if repo == "vllm-project/vllm-ascend" else []
        if rest == "/tags":
            out = self._git(repo, "for-each-ref", "--sort=-creatordate", "--format=%(refname:short) %(objectname) %(*objectname)", "refs/tags")
            tags = []
            for line in out.splitlines():
                name, obj, peeled = (line.split() + [""])[:3]
                tags.append({"name": name, "commit": {"sha": peeled or obj}})
            return tags
        m2 = re.match(r"/compare/([0-9a-f]{7,40})\.\.\.([0-9a-f]{7,40})$", rest)
        if m2:
            base, head = m2.groups()
            r = subprocess.run(["git", "-C", self._d(repo), "merge-base", "--is-ancestor", head, base], capture_output=True)
            return {"status": "behind" if r.returncode == 0 else "diverged"}
        if rest == "/commits" and params.get("sha") == "releases/__tagged__":
            args = ["log", "--format=%H", f"--since={params['since']}", f"--until={self.until}", "--tags", "--not", self._ref(repo)]
            return [{"sha": s} for s in self._git(repo, *args).split()]
        if rest == "/commits":
            args = ["log", "--format=%H", f"--since={params['since']}", f"--until={self.until}", self._ref(repo)]
            if params.get("path"):
                args += ["--", params["path"]]
            return [{"sha": s} for s in self._git(repo, *args).split()]
        m = re.match(r"/commits/([0-9a-f]{7,40})(/pulls)?$", rest)
        if m and not m.group(2) and repo in self.exist_only:
            # Upstream reachability for fork repos: the commit must be reachable from the upstream clone's own refs
            # (origin/* branches), not from fork refs or tags that a shared clone may also hold.
            out = self._git(repo, "for-each-ref", "--count=1", "--contains", m.group(1), "refs/remotes/origin")
            if out.strip():
                return {"sha": m.group(1)}
            import urllib.error
            raise urllib.error.HTTPError(path, 404, "not in upstream", {}, None)
        if m and not m.group(2):
            sha = m.group(1)
            if self.cache_dir:
                import gzip
                cf = os.path.join(self.cache_dir, repo.replace("/", "_"), sha + ".json.gz")
                if os.path.exists(cf):
                    with gzip.open(cf, "rt") as f:
                        return json.load(f)
            res = self._detail(repo, sha)
            if self.cache_dir:
                os.makedirs(os.path.dirname(cf), exist_ok=True)
                with gzip.open(cf, "wt") as f:
                    json.dump(res, f)
            return res
        if m and m.group(2):
            sha = m.group(1)
            subj = self._git(repo, "show", "-s", "--format=%s%x00%cI", sha)
            s, date = subj.split("\x00")
            pr = re.search(r"\(#(\d+)\)\s*$", s) or re.search(r"Merge pull request #(\d+)", s)
            if not pr:
                return []
            n = int(pr.group(1))
            on_main = subprocess.run(["git", "-C", self._d(repo), "merge-base", "--is-ancestor", sha, self._ref(repo)],
                                     capture_output=True).returncode == 0
            return [{"number": n, "merged_at": date.strip(), "base": {"ref": "main" if on_main else "releases/__tagged__"},
                     "html_url": f"https://github.com/{repo}/pull/{n}"}]
        raise ValueError(path)

    def _detail(self, repo, sha):
        if True:  # noqa: SIM108 - kept as a block for readability
            head = self._git(repo, "show", "-s", "--format=%cI%x00%B", sha)
            date, msg = head.split("\x00", 1)
            files = []
            out = self._git(repo, "show", "--format=", "--no-color", "-p", "--first-parent", sha)
            cur = None
            for line in out.splitlines():
                if line.startswith("diff --git "):
                    mm = re.match(r"diff --git a/(\S+) b/(\S+)", line)
                    cur = {"filename": mm.group(2) if mm else line, "patch": []}
                    files.append(cur)
                elif cur is not None and (line.startswith("+") or line.startswith("-")) and not line.startswith(("+++", "---")):
                    cur["patch"].append(line)
            for f in files:
                f["patch"] = "\n".join(f["patch"])
            return {"sha": sha, "commit": {"message": msg, "committer": {"date": date.strip()}}, "files": files}

    def get_paged(self, path, params=None, max_pages=10):
        return self.get(path, params)  # local listing is complete (no page cap)


VARIANTS = {
    "baseline": {},
    "+B1": {"model_type": True},
    "+B2": {"family_name": True},
    "+B3": {"title_tags": True},
    "+B4": {"release_branches": {"vllm-project/vllm-ascend": "releases/"}},
}


def variant_rule(name):
    if name == "all":
        r = {}
        for v in VARIANTS.values():
            r.update(v)
        return r
    if name.startswith("all-"):  # all except one, e.g. all-B2
        r = variant_rule("all")
        for k in VARIANTS["+" + name[4:]]:
            r.pop(k, None)
        return r
    if name.count("+") > 1:  # combination, e.g. +B3+B4
        r = {}
        for part in name.split("+")[1:]:
            r.update(VARIANTS["+" + part])
        return r
    return dict(VARIANTS[name])


def scan(clones_dir, repo, out, variant="baseline", cache_dir=None, since=SINCE, until=UNTIL):
    cfg = json.load(open(os.path.join(store.ROOT, "config.json")))
    cfg = copy.deepcopy(cfg)
    cfg["rule"] = variant_rule(variant)
    cfg["scan_repos"] = {repo: cfg["scan_repos"][repo]}
    cfg["max_commit_details_per_repo"] = 10 ** 9
    # The 13 frozen new-architecture releases only (releases added later have no verified reference events).
    releases = [r for r in store.load("releases") if r["new_arch"] and r.get("source", "").startswith("frozen")]
    events = []
    for r in releases:  # all 13 x 3 open, no candidates (backtest starts blank)
        for p in PLATFORMS:
            events.append(dict(release_id=r["release_id"], platform=p, status="none", url=None, repo=None, event_at=None,
                               dating_basis=None, gap_h=None, relative_gap_h=None, upper_bound=False, issue=None, candidates=[]))
    gh = LocalGit(clones_dir, until, cache_dir=cache_dir)
    gh.exist_only = set(cfg["scan_repos"][repo].get("upstream", []))
    found = scan_candidates(gh, cfg, releases, events, since, log=lambda *a: None)
    rows = [dict(release_id=r["release_id"], platform=p, **{k: c[k] for k in ("repo", "pr", "url", "sha", "merged_at", "matched", "files")})
            for r, p, c in found]
    json.dump(dict(repo=repo, variant=variant, rule=cfg["rule"], since=since, until=until, calls=gh.calls, candidates=rows),
              open(out, "w"), indent=1)
    print(repo, "candidates", len(rows), "calls", gh.calls)


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        scan(*sys.argv[2:])


# ---------------------------------------------------------------- report
def _find_sha(gh, repo, url):
    m = re.search(r"/commit/([0-9a-f]{7,40})", url)
    if m:
        return m.group(1), "main"
    n = re.search(r"/pull/(\d+)", url).group(1)
    out = gh._git(repo, "log", "--format=%H", "-E", "--grep", rf"\(#{n}\)$|Merge pull request #{n}( |$)", gh._ref(repo)).split()
    if out:
        return out[-1], "main"
    out = gh._git(repo, "log", "--all", "--format=%H", "-E", "--grep", rf"\(#{n}\)$").split()
    return (out[-1], "not on default branch") if out else (None, "not in clone")


def report(out_dir, clones_dir, report_path):
    cfg = json.load(open(os.path.join(store.ROOT, "config.json")))
    rel = {r["release_id"]: r for r in store.load("releases") if r["new_arch"] and r.get("source", "").startswith("frozen")}
    ver = [e for e in store.load("events") if e["status"] == "verified" and e["release_id"] in rel]
    cands, meta = [], {}
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith(".json"):
            d = json.load(open(os.path.join(out_dir, fn)))
            meta[d["repo"]] = d
            cands += d["candidates"]
    gh = LocalGit(clones_dir)
    key = lambda c: (c["release_id"], c["platform"])
    by = {}
    for c in cands:
        by.setdefault(key(c), []).append(c)
    rows, outcome = [], {}
    for e in sorted(ver, key=lambda e: (e["platform"], e["release_id"])):
        r = rel[e["release_id"]]
        cs = sorted(by.get(key(e), []), key=lambda c: parse_ts(c["merged_at"]))
        exact = [c for c in cs if c["url"] == e["url"] or (c["sha"] and c["sha"] in e["url"])]
        evt = parse_ts(e["event_at"])
        later = [c for c in cs if parse_ts(c["merged_at"]) > evt and c not in exact]
        earlier = [c for c in cs if parse_ts(c["merged_at"]) < evt and c not in exact]
        if exact:
            o = "hit"
        elif later and not earlier:
            o = "miss: flagged a later PR instead"
        elif earlier:
            o = "miss: flagged other (earlier) PRs only" if not later else "miss: flagged other PRs (earlier and later)"
        else:
            o = "miss: no candidate"
        why = []
        if not exact:
            sha, where = _find_sha(gh, e["repo"], e["url"])
            if sha is None:
                why.append("commit not in local clone")
            else:
                if where != "main":
                    why.append("not on the default branch (release-branch commit; the rule scans default branches only)")
                d = gh.get(f"/repos/{e['repo']}/commits/{sha}")
                when = parse_ts(d["commit"]["committer"]["date"])
                if when < parse_ts(SINCE) or when > parse_ts(UNTIL):
                    why.append(f"outside backtest window (commit date {d['commit']['committer']['date']})")
                rc = cfg["scan_repos"].get(e["repo"])
                if rc is None or e["platform"] not in rc["platforms"]:
                    why.append(f"repo {e['repo']} not scanned for {e['platform']}")
                paths = [f["filename"] for f in d["files"]]
                pm = [x for x in paths if path_matches_platform(x, e["platform"], (rc or {}).get("cuda_model_dirs", ()))]
                if not pm:
                    why.append("path tokens not matched (" + ("; ".join(paths[:6]) + (" ..." if len(paths) > 6 else "")) + ")")
                tm = text_matches(r, d["commit"]["message"], [f["patch"] for f in d["files"]])
                if not tm:
                    why.append(f"no class name ({r['architecture']}) or HF repo name ({r['hf_repo'].split('/')[1]}) in diff/message")
                if pm and tm and not why:
                    why.append("both parts match in a re-check; candidate lost elsewhere (check PR mapping / window)")
        outcome[key(e)] = o
        rows.append(dict(platform=e["platform"], model=r["model"], pr=e["url"], event_at=e["event_at"], outcome=o,
                         n_flagged=len(cs), n_before=len(earlier), first_flagged=(cs[0]["url"] + " @ " + cs[0]["merged_at"][:10]) if cs else "",
                         why="; ".join(why)))
    # precision
    vurl = {(e["release_id"], e["platform"]): e["url"] for e in ver}
    prec = {}
    for p in PLATFORMS:
        allc = [c for c in cands if c["platform"] == p]
        match = [c for c in allc if vurl.get(key(c)) == c["url"]]
        # reviewer view: candidates up to and including the verified event, for cells with a verified event
        # exact verified PR always included (frozen event_at carries +-3 min rounding from T0 + gap)
        rv = [c for c in allc if key(c) in vurl and (vurl[key(c)] == c["url"] or parse_ts(c["merged_at"]) < parse_ts(next(
            e["event_at"] for e in ver if (e["release_id"], e["platform"]) == key(c))))]
        rvm = [c for c in rv if vurl.get(key(c)) == c["url"]]
        prec[p] = dict(all=len(allc), match=len(match), rv=len(rv), rvm=len(rvm),
                       open_cells=sorted({rel[c["release_id"]]["model"] for c in allc if key(c) not in vurl}))
    # write
    L = ["# Backtest of the candidate rule (2025-04-01 to 2026-11-04)", "",
         "Same code path as the daily run: `tracker.pipeline.scan_candidates` with the committed `config.json`.",
         "GitHub API calls are answered from local git clones by `scripts/backtest.py:LocalGit`, which implements the API subset the scan uses.",
         "No issues were opened and data/ was not modified. The rule was not changed.", "",
         "## Setup", "",
         "- **Window:** commits on each repo's default branch with commit date in [2025-04-01, 2026-11-04].",
         "- **Targets:** all 13 new-architecture releases × CUDA/TPU/Ascend, open from the start (no verified events, no stop after verification).",
         "- **Clones:** fetched 2026-11-04/05. sglang-jax was last fetched 2026-10-20, so its final two weeks are missing.",
         "- **Differences from the live API path:**",
         "  - PR numbers come from the `(#N)` squash-merge subject, and merged_at = the commit's committer date.",
         "  - Local diffs are complete; the GitHub API truncates very large patches, so live matching can miss text the backtest sees.",
         "  - Commit listing is not capped by `max_commit_pages`.",
         ""]
    for repo, d in meta.items():
        L.append(f"  - {repo}: {d['calls']} adapter calls, {len(d['candidates'])} candidates.")
    hits = sum(1 for r in rows if r["outcome"] == "hit")
    later = sum(1 for r in rows if r["outcome"] == "miss: flagged a later PR instead")
    L += ["", "## Recall (verified events whose exact PR was flagged)", "",
          f"**Overall: {hits} of {len(rows)}** verified events. Flagged a later PR instead (and nothing earlier): {later}.", "",
          "| Platform | Verified events | Exact PR flagged | Flagged a later PR instead | Other miss |", "|---|---|---|---|---|"]
    for p in PLATFORMS:
        rr = [r for r in rows if r["platform"] == p]
        h = sum(r["outcome"] == "hit" for r in rr); lt = sum(r["outcome"] == "miss: flagged a later PR instead" for r in rr)
        L.append(f"| {p} | {len(rr)} | {h} | {lt} | {len(rr) - h - lt} |")
    L += ["", "## Precision (flagged candidates that match a verified event)", "",
          "| Platform | All flagged in window | Matching a verified event | Precision (all) | Reviewer view: flagged up to the verified PR | Matching | Precision (reviewer view) |",
          "|---|---|---|---|---|---|---|"]
    for p in PLATFORMS:
        q = prec[p]
        f = lambda a, b: f"{a / b:.1%}" if b else "n/a"
        L.append(f"| {p} | {q['all']} | {q['match']} | {f(q['match'], q['all'])} | {q['rv']} | {q['rvm']} | {f(q['rvm'], q['rv'])} |")
    L += ["", "**Definitions:**",
          "- **All flagged:** every candidate the rule raised over the 19-month window for the 13 releases, including later bugfixes and features that mention the class name. In the live tracker a cell stops being scanned once it is verified, so this view overstates the live review load.",
          "- **Reviewer view:** candidates for cells that have a verified event, dated at or before that event. These are the issues a reviewer would have had to triage before reaching the verified PR, plus the verified PR itself.", "",
          "Open cells (no verified event) that drew candidates: " + "; ".join(f"{p}: {', '.join(prec[p]['open_cells']) or 'none'}" for p in PLATFORMS) + ".",
          "", "## Per verified event", "",
          "| Platform | Model | Verified PR | Outcome | Flagged (cell) | Flagged before event | First flagged | Why missed |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['platform']} | {r['model']} | {r['pr']} | {r['outcome']} | {r['n_flagged']} | {r['n_before']} | {r['first_flagged']} | {r['why']} |")
    open(report_path, "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__" and sys.argv[1] == "report":
    report(*sys.argv[2:])


# ---------------------------------------------------------------- multi-variant evaluation (rule changes P-B1..P-B4)
def load_variant(d):
    cands, meta = [], {}
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            x = json.load(open(os.path.join(d, fn)))
            meta[x["repo"]] = x
            cands += x["candidates"]
    return cands, meta


def metrics(cands):
    rel = {r["release_id"]: r for r in store.load("releases") if r["new_arch"] and r.get("source", "").startswith("frozen")}
    ver = {(e["release_id"], e["platform"]): e for e in store.load("events") if e["status"] == "verified" and e["release_id"] in rel}
    by = {}
    for c in cands:
        by.setdefault((c["release_id"], c["platform"]), []).append(c)
    out = {}
    for p in PLATFORMS:
        cells = [k for k in ver if k[1] == p]
        hit = later = miss = 0
        load_incl, load_before, rvm = [], [], 0
        per = {}
        for k in cells:
            e = ver[k]
            cs = by.get(k, [])
            evt = parse_ts(e["event_at"])
            exact = [c for c in cs if c["url"] == e["url"] or (c["sha"] and c["sha"] in e["url"])]
            before = [c for c in cs if c not in exact and parse_ts(c["merged_at"]) < evt]
            after = [c for c in cs if c not in exact and parse_ts(c["merged_at"]) >= evt]
            if exact:
                hit += 1; o = "hit"
            elif after and not before:
                later += 1; o = "later PR instead"
            else:
                miss += 1; o = "miss" + (" (other PRs flagged)" if cs else " (no candidate)")
            load_before.append(len(before))
            load_incl.append(len(before) + (1 if exact else 0))
            rvm += 1 if exact else 0
            per[k] = dict(outcome=o, before=len(before), n=len(cs), first=(min(cs, key=lambda c: parse_ts(c["merged_at"]))["url"] if cs else ""))
        allc = [c for c in cands if c["platform"] == p]
        match = sum(1 for c in allc if (c["release_id"], p) in ver and ver[(c["release_id"], p)]["url"] == c["url"])
        out[p] = dict(n=len(cells), hit=hit, later=later, miss=miss, all=len(allc), match=match,
                      rv=sum(load_incl), rvm=rvm, load_med=median(load_incl), load_max=max(load_incl) if load_incl else 0,
                      before_med=median(load_before), before_max=max(load_before) if load_before else 0, per=per,
                      open_cells=sorted({rel[c["release_id"]]["model"] for c in allc if (c["release_id"], p) not in ver}))
    return out


def report_multi(base_dir, clones_dir, report_path, final_variant):
    from tracker.core import median as _m  # noqa: F401
    names = [n for n in ["baseline", "+B1", "+B2", "+B3", "+B4", "all", "all-B1", "all-B2", "all-B3", "all-B4", "+B3+B4"]
             if os.path.isdir(os.path.join(base_dir, n))]
    M, META = {}, {}
    for n in names:
        c, meta = load_variant(os.path.join(base_dir, n))
        M[n], META[n] = metrics(c), meta
    f = lambda a, b: f"{a / b:.1%}" if b else "n/a"
    L = ["# Backtest of the candidate rule, with rule changes P-B1 to P-B4 (2025-04-01 to 2026-11-04)", "",
         "**In-sample: the rule was tuned on these misses.** P-B1 to P-B4 were proposed after the first backtest, from its 7 misses. "
         "Their recall gains on this history are therefore optimistic; only future releases test them out of sample.", "",
         "Same code path as the daily run: `tracker.pipeline.scan_candidates` with `config.json` and the `rule` block switched per variant.",
         "GitHub API calls are answered from local git clones by `scripts/backtest.py:LocalGit`. No issues were opened; data/ was not modified.",
         "",
         "- **Clones:** fetched 2026-11-04/05; sglang-jax only up to 2026-10-20.",
         "- **Release branches (P-B4):** the clones hold vllm-ascend tags, not its release branches, so the release-branch scan sees the tag-reachable commits that are not on main. That is the subset P-B4 can date anyway, since the dating rule needs a tag.",
         "- **Dating:** tag dates in the backtest are the tagged commit's date (the GitHub tags API does not expose tag-object dates).",
         "- **Targets:** 13 new-architecture releases × CUDA/TPU/Ascend, all open from the start; 35 verified events as the reference.", ""]
    L += ["## Summary by variant", "",
          "Review load = candidates in a cell dated before the verified PR, plus the verified PR if flagged (i.e. up to and including it). "
          "\"Before\" = candidates strictly before the verified PR (acceptance metric).", ""]
    for p in PLATFORMS:
        L += [f"### {p}", "", "| Variant | Exact PR flagged | Later PR instead | Miss | All flagged | Precision (all) | Precision (reviewer view) | Review load median / max | Before verified: median / max |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            q = M[n][p]
            L.append(f"| {n} | {q['hit']} / {q['n']} | {q['later']} | {q['miss']} | {q['all']} | {f(q['match'], q['all'])} | {f(q['rvm'], q['rv'])} | "
                     f"{q['load_med']} / {q['load_max']} | {q['before_med']} / {q['before_max']} |")
        L.append("")
    # marginal effects
    L += ["## Marginal effect of each change", "",
          "Added alone to the baseline (Δ vs baseline), and removed from the full set (Δ = all − all-without-it). Recall = exact PR flagged; candidates = all flagged in the window.", "",
          "| Change | Platform | Recall Δ (added alone) | Candidates Δ (added alone) | Recall Δ (removed from all) | Candidates Δ (removed from all) | Max before-verified with it (alone / in all) |",
          "|---|---|---|---|---|---|---|"]
    for ch in ["B1", "B2", "B3", "B4"]:
        for p in PLATFORMS:
            b, a1 = M["baseline"][p], M.get("+" + ch, {}).get(p)
            al, am = M.get("all", {}).get(p), M.get("all-" + ch, {}).get(p)
            d1 = (f"{a1['hit'] - b['hit']:+d}", f"{a1['all'] - b['all']:+d}") if a1 else ("n/a", "n/a")
            d2 = (f"{al['hit'] - am['hit']:+d}", f"{al['all'] - am['all']:+d}") if al and am else ("n/a", "n/a")
            mx = f"{a1['before_max'] if a1 else 'n/a'} / {al['before_max'] if al else 'n/a'}"
            L.append(f"| P-{ch} | {p} | {d1[0]} | {d1[1]} | {d2[0]} | {d2[1]} | {mx} |")
    L.append("")
    # acceptance
    L += ["## Acceptance rule", "", "Keep a change only if the max candidates-per-cell before the verified PR stays ≤ 10 on every platform.", ""]
    for ch in ["B1", "B2", "B3", "B4"]:
        a1 = M.get("+" + ch)
        ok = a1 and all(a1[p]["before_max"] <= 10 for p in PLATFORMS)
        L.append(f"- P-{ch} alone: max before-verified CUDA {a1['CUDA']['before_max']}, TPU {a1['TPU']['before_max']}, Ascend {a1['Ascend']['before_max']} → "
                 f"{'passes' if ok else 'FAILS'}.")
    rel_ = {r["release_id"]: r for r in store.load("releases")}
    dropped = []
    for ch in ["B1", "B2", "B3", "B4"]:
        a1 = M.get("+" + ch)
        bad = [(p, k, v) for p in PLATFORMS for k, v in a1[p]["per"].items() if v["before"] > 10]
        if bad:
            dropped.append(ch)
            L.append(f"  - P-{ch} breaks the rule in: " + "; ".join(
                f"{p} {rel_[k[0]]['model']} ({v['before']} candidates before the verified PR; baseline {M['baseline'][p]['per'][k]['before']})" for p, k, v in bad) + ".")
    L += ["", f"**Decision:** drop {', '.join('P-' + d for d in dropped) or 'none'}; keep "
          f"{', '.join('P-' + c for c in ['B1', 'B2', 'B3', 'B4'] if c not in dropped)}. "
          f"The full set (`all`) is reported above for comparison only."]
    fv = M[final_variant]
    okf = all(fv[p]["before_max"] <= 10 for p in PLATFORMS)
    L += ["", f"- Final rule (`{final_variant}`): max before-verified CUDA {fv['CUDA']['before_max']}, TPU {fv['TPU']['before_max']}, Ascend {fv['Ascend']['before_max']} → "
          f"{'passes' if okf else 'FAILS'}.", ""]
    # per event, final
    rel = {r["release_id"]: r for r in store.load("releases")}
    ver = {(e["release_id"], e["platform"]): e for e in store.load("events") if e["status"] == "verified" and rel[e["release_id"]]["new_arch"]}
    L += [f"## Per verified event (final rule `{final_variant}` vs baseline)", "",
          "| Platform | Model | Verified PR | Baseline | Final | Before verified (final) | First flagged (final) |", "|---|---|---|---|---|---|---|"]
    for k in sorted(ver, key=lambda k: (k[1], k[0])):
        b, fnl = M["baseline"][k[1]]["per"][k], fv[k[1]]["per"][k]
        L.append(f"| {k[1]} | {rel[k[0]]['model']} | {ver[k]['url']} | {b['outcome']} | {fnl['outcome']} | {fnl['before']} | {fnl['first']} |")
    L += ["", "Open cells (no verified event) drawing candidates under the final rule: " +
          "; ".join(f"{p}: {', '.join(fv[p]['open_cells']) or 'none'}" for p in PLATFORMS) + "."]
    open(report_path, "w").write("\n".join(L) + "\n")
    return M


if __name__ == "__main__" and sys.argv[1] == "multi":
    report_multi(*sys.argv[2:])


def export_reliability(base_dir, final_variant, out_path):
    """Write the final rule's backtest numbers to data/reliability.json (read by the site)."""
    c, _ = load_variant(os.path.join(base_dir, final_variant))
    m = metrics(c)
    out = dict(window=f"{SINCE[:10]} to {UNTIL[:10]}", rule=variant_rule(final_variant), variant=final_variant,
               in_sample=True, report="tests/backtest_report_rules.md", platforms={})
    for p in PLATFORMS:
        q = m[p]
        out["platforms"][p] = dict(verified=q["n"], exact=q["hit"], later=q["later"], miss=q["miss"],
                                   flagged=q["all"], flagged_true=q["match"], reviewer_view=q["rv"], reviewer_view_true=q["rvm"],
                                   load_median=q["load_med"], load_max=q["load_max"],
                                   before_median=q["before_med"], before_max=q["before_max"])
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__" and sys.argv[1] == "export":
    export_reliability(*sys.argv[2:])
