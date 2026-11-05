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
from tracker.core import parse_ts, path_matches_platform
from tracker.pipeline import PLATFORMS, scan_candidates, text_matches

SINCE, UNTIL = "2025-04-01T00:00:00Z", "2026-11-04T23:59:59Z"


class LocalGit:
    """Answers the GitHub REST calls used by scan_candidates from a local clone (read-only git commands)."""

    def __init__(self, clones_dir, until=UNTIL):
        self.dir = clones_dir
        self.until = until
        self.calls = 0
        self.dry_run = True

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
        if rest == "/commits":
            args = ["log", "--format=%H", f"--since={params['since']}", f"--until={self.until}", self._ref(repo)]
            if params.get("path"):
                args += ["--", params["path"]]
            return [{"sha": s} for s in self._git(repo, *args).split()]
        m = re.match(r"/commits/([0-9a-f]{7,40})(/pulls)?$", rest)
        if m and not m.group(2):
            sha = m.group(1)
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
        if m and m.group(2):
            sha = m.group(1)
            subj = self._git(repo, "show", "-s", "--format=%s%x00%cI", sha)
            s, date = subj.split("\x00")
            pr = re.search(r"\(#(\d+)\)\s*$", s) or re.search(r"Merge pull request #(\d+)", s)
            if not pr:
                return []
            n = int(pr.group(1))
            return [{"number": n, "merged_at": date.strip(), "base": {"ref": "main"},
                     "html_url": f"https://github.com/{repo}/pull/{n}"}]
        if rest == "/tags":
            return []
        raise ValueError(path)

    def get_paged(self, path, params=None, max_pages=10):
        return self.get(path, params)  # local listing is complete (no page cap)


def scan(clones_dir, repo, out, since=SINCE, until=UNTIL):
    cfg = json.load(open(os.path.join(store.ROOT, "config.json")))
    cfg = copy.deepcopy(cfg)
    cfg["scan_repos"] = {repo: cfg["scan_repos"][repo]}
    cfg["max_commit_details_per_repo"] = 10 ** 9
    releases = [r for r in store.load("releases") if r["new_arch"]]
    events = []
    for r in releases:  # all 13 x 3 open, no candidates (backtest starts blank)
        for p in PLATFORMS:
            events.append(dict(release_id=r["release_id"], platform=p, status="none", url=None, repo=None, event_at=None,
                               dating_basis=None, gap_h=None, relative_gap_h=None, upper_bound=False, issue=None, candidates=[]))
    gh = LocalGit(clones_dir, until)
    found = scan_candidates(gh, cfg, releases, events, since, log=lambda *a: None)
    rows = [dict(release_id=r["release_id"], platform=p, **{k: c[k] for k in ("repo", "pr", "url", "sha", "merged_at", "matched", "files")})
            for r, p, c in found]
    json.dump(dict(repo=repo, since=since, until=until, calls=gh.calls, candidates=rows), open(out, "w"), indent=1)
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
    rel = {r["release_id"]: r for r in store.load("releases") if r["new_arch"]}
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
