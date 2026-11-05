"""Daily pipeline steps: releases, candidates, verification, signals."""
import re
import urllib.error
from datetime import datetime, timedelta, timezone

from .core import gap_hours, iso, parse_ts, path_matches_platform, relative_gap_hours, support_date

WEIGHT_RE = re.compile(r"\.(safetensors|bin|pt|gguf)$")
PLATFORMS = ("CUDA", "TPU", "Ascend")
LABELS = {
    "candidate": ("fbca04", "Candidate support event awaiting human review"),
    "verified": ("0e8a16", "Reviewer confirmed: enables this model on this platform"),
    "rejected": ("b60205", "Reviewer rejected: does not enable this model specifically"),
    "upper-bound": ("c5def5", "Optional: event only bounds the support date from above"),
    "signal": ("5319e7", "Non-Google lab got verified TPU support below the threshold"),
    "CUDA": ("76b900", "Platform: CUDA"),
    "TPU": ("4285f4", "Platform: TPU"),
    "Ascend": ("c7000b", "Platform: Ascend"),
}


def now_utc():
    return datetime.now(timezone.utc).replace(microsecond=0)


def _next_release_id(releases):
    n = [int(r["release_id"][1:]) for r in releases if re.fullmatch(r"T\d{3,}", r["release_id"])]
    return "T%03d" % ((max(n) + 1) if n else 1)


# ---------------------------------------------------------------- 1. releases
def weight_bytes(info):
    return sum((s.get("size") or 0) for s in info.get("siblings", []) if WEIGHT_RE.search(s.get("rfilename", "")))


def compute_t0(hf, repo, created_at, max_commits=15):
    """T0 = max(HF repo creation, first commit whose tree contains a weight file)."""
    commits = sorted(hf.commits(repo), key=lambda c: c["date"])
    for c in commits[:max_commits]:
        tree = hf.tree(repo, c["id"])
        if any(WEIGHT_RE.search(x.get("path", "")) for x in tree):
            return iso(max(parse_ts(created_at), parse_ts(c["date"]))), iso(parse_ts(c["date"]))
    return None, None


def discover_releases(hf, cfg, releases, known, events, today, log):
    tracked = {r["hf_repo"] for r in releases}
    since = parse_ts(cfg["discover_created_since"])
    min_bytes = cfg["min_weight_gb"] * 1e9
    added = []
    for org in cfg["orgs"]:
        try:
            models = hf.list_models(org)
        except Exception as e:  # noqa: BLE001 - keep the daily run going
            log(f"[releases] {org}: list failed ({e})")
            continue
        for m in sorted(models, key=lambda m: m.get("createdAt", "")):
            repo, created = m["id"], m.get("createdAt")
            if repo in tracked or not created or parse_ts(created) < since:
                continue
            try:
                info = hf.model_info(repo)
            except urllib.error.HTTPError as e:
                log(f"[releases] {repo}: skipped (HTTP {e.code}; gated or private)")
                continue
            wb = weight_bytes(info)
            if wb < min_bytes:
                continue
            archs = hf.config_architectures(repo)
            if not archs:
                log(f"[releases] {repo}: skipped (no config.json architectures)")
                continue
            t0, wc = compute_t0(hf, repo, created)
            if t0 is None:
                log(f"[releases] {repo}: skipped (no weight-file commit found)")
                continue
            new_arch = archs[0] not in known
            r = dict(release_id=_next_release_id(releases + added), model=repo.split("/")[1], lab=cfg["lab_names"].get(org, org),
                     hf_repo=repo, architecture=archs[0], new_arch=new_arch, t0_utc=t0,
                     t0_note="max(HF repo creation, first weight-file commit)", hf_created=iso(parse_ts(created)),
                     first_weight_commit=wc, first_seen_by_tracker=today, weight_gb=round(wb / 1e9, 1), source="tracker")
            added.append(r)
            known.update(archs)
            tracked.add(repo)
            for p in PLATFORMS:
                events.append(dict(release_id=r["release_id"], platform=p,
                                   status="none" if new_arch else "not tracked (reused architecture)", url=None, repo=None,
                                   event_at=None, dating_basis=None, gap_h=None, relative_gap_h=None, upper_bound=False,
                                   issue=None, candidates=[]))
            log(f"[releases] new release {r['release_id']} {repo} arch={archs[0]} new_arch={new_arch} T0={t0}")
    releases.extend(added)
    return added


# ---------------------------------------------------------------- 2. candidates
def _ev(events, rid, p):
    for e in events:
        if e["release_id"] == rid and e["platform"] == p:
            return e
    return None


def open_targets(releases, events):
    """(release, platform) pairs still open: new-arch, no verified event."""
    out = []
    for r in releases:
        if not r["new_arch"]:
            continue
        for p in PLATFORMS:
            e = _ev(events, r["release_id"], p)
            if e and e["status"] != "verified":
                out.append((r, p))
    return out


def text_matches(release, message, patches):
    """Match the architectures class name (exact) or the HF repo name (case-insensitive) in message or diff lines."""
    cls = release["architecture"]
    name = release["hf_repo"].split("/")[1].lower()
    hay = [message or ""] + [p or "" for p in patches]
    for h in hay:
        if cls and cls in h:
            return cls
        if name and name in h.lower():
            return release["hf_repo"].split("/")[1]
    return None


def first_tag_containing(gh, repo, sha, max_tags=30):
    """Best effort: earliest-dated tag (among the newest max_tags) whose history contains sha."""
    best = None
    try:
        tags = gh.get(f"/repos/{repo}/tags", dict(per_page=max_tags))
    except Exception:  # noqa: BLE001
        return None
    for t in tags:
        try:
            cmp = gh.get(f"/repos/{repo}/compare/{t['commit']['sha']}...{sha}")
        except Exception:  # noqa: BLE001
            continue
        if cmp.get("status") in ("behind", "identical"):
            c = gh.get(f"/repos/{repo}/commits/{t['commit']['sha']}")
            d = c["commit"]["committer"]["date"]
            if best is None or parse_ts(d) < parse_ts(best):
                best = d
    return best


def scan_candidates(gh, cfg, releases, events, since, log):
    targets = open_targets(releases, events)
    if not targets:
        log("[candidates] no open new-architecture targets")
        return []
    found = []
    seen = {(e["release_id"], e["platform"], c["repo"], c.get("pr") or c["sha"])
            for e in events for c in e["candidates"]}
    for repo, rc in cfg["scan_repos"].items():
        plats = [p for p in rc["platforms"] if any(tp == p for _, tp in targets)]
        if not plats:
            continue
        try:
            meta = gh.get(f"/repos/{repo}")
            branch = meta["default_branch"]
            if "CUDA" in plats and plats == ["CUDA"]:
                commits = []
                for d in rc.get("cuda_model_dirs", []):
                    commits += gh.get_paged(f"/repos/{repo}/commits", dict(sha=branch, since=since, path=d), max_pages=5)
            else:
                commits = gh.get_paged(f"/repos/{repo}/commits", dict(sha=branch, since=since), max_pages=cfg["max_commit_pages"])
        except Exception as e:  # noqa: BLE001
            log(f"[candidates] {repo}: listing failed ({e})")
            continue
        uniq = {c["sha"]: c for c in commits}
        log(f"[candidates] {repo}: {len(uniq)} commits since {since} (platforms {plats})")
        for sha in list(uniq)[: cfg["max_commit_details_per_repo"]]:
            try:
                d = gh.get(f"/repos/{repo}/commits/{sha}")
            except Exception as e:  # noqa: BLE001
                log(f"[candidates] {repo}@{sha[:10]}: detail failed ({e})")
                continue
            files = d.get("files", [])
            paths = [f["filename"] for f in files]
            patches = [f.get("patch", "") for f in files]
            msg = d["commit"]["message"]
            for r, p in targets:
                if p not in plats:
                    continue
                if not any(path_matches_platform(x, p, rc.get("cuda_model_dirs", ())) for x in paths):
                    continue
                hit = text_matches(r, msg, patches)
                if not hit:
                    continue
                pr = None
                try:
                    prs = gh.get(f"/repos/{repo}/commits/{sha}/pulls")
                    prs = [x for x in prs if x.get("merged_at")]
                    pr = prs[0] if prs else None
                except Exception:  # noqa: BLE001
                    pass
                key = (r["release_id"], p, repo, pr["number"] if pr else sha)
                if key in seen:
                    continue
                seen.add(key)
                main_merge = pr["merged_at"] if pr and pr["base"]["ref"] == branch else (
                    d["commit"]["committer"]["date"] if not pr else None)
                tag_at = None if main_merge else first_tag_containing(gh, repo, sha)
                ev_at, basis = support_date(main_merge, tag_at)
                cand = dict(repo=repo, pr=pr["number"] if pr else None,
                            url=pr["html_url"] if pr else f"https://github.com/{repo}/commit/{sha}", sha=sha,
                            merged_at=iso(ev_at), dating_basis=basis, files_changed=len(paths),
                            files=[x for x in paths if path_matches_platform(x, p, rc.get("cuda_model_dirs", ()))][:30],
                            matched=hit, issue=None, status="candidate", found=iso(now_utc()))
                _ev(events, r["release_id"], p)["candidates"].append(cand)
                if _ev(events, r["release_id"], p)["status"] == "none":
                    _ev(events, r["release_id"], p)["status"] = "candidate"
                found.append((r, p, cand))
                log(f"[candidates] {r['model']} / {p}: {cand['url']} (matched {hit})")
    return found


def open_candidate_issues(gh, found):
    for r, p, c in found:
        ref = f"{c['repo']}#{c['pr']}" if c["pr"] else f"{c['repo']}@{c['sha'][:10]}"
        title = f"Candidate: {r['model']} on {p} — {ref}"
        body = "\n".join([
            f"**Release:** {r['model']} ({r['hf_repo']}), architecture `{r['architecture']}`, T0 {r['t0_utc']}",
            f"**Platform:** {p}",
            f"**Change:** {c['url']}",
            f"**Support date (dating rule):** {c['merged_at']} ({c['dating_basis']})",
            f"**Files changed:** {c['files_changed']}; platform-matching files: " + (", ".join(f"`{x}`" for x in c["files"]) or "(none listed)"),
            f"**Matched:** `{c['matched']}`",
            "",
            f"**Question:** Does this PR enable {r['model']} specifically (not only a shared component, test or feature) on {p}? "
            "Label 'verified' or 'rejected'. (Optional: add 'upper-bound' if it only shows the model already ran.)",
        ])
        res = gh.create_issue(title, body, ["candidate", p])
        c["issue"] = res.get("number")


# ---------------------------------------------------------------- 3. verification
def apply_reviews(gh, releases, events, log):
    rel = {r["release_id"]: r for r in releases}
    changed = False
    for e in events:
        for c in e["candidates"]:
            if not c.get("issue") or c["status"] in ("verified", "rejected"):
                continue
            try:
                labels = {lb["name"] for lb in gh.issue(c["issue"]).get("labels", [])}
            except Exception as ex:  # noqa: BLE001
                log(f"[verify] issue #{c['issue']}: read failed ({ex})")
                continue
            if "verified" in labels:
                c["status"] = "verified"
                c["upper_bound"] = "upper-bound" in labels
                changed = True
            elif "rejected" in labels:
                c["status"] = "rejected"
                changed = True
        ver = [c for c in e["candidates"] if c["status"] == "verified"]
        if ver and e["status"] != "verified":
            best = min(ver, key=lambda c: parse_ts(c["merged_at"]))
            e.update(status="verified", url=best["url"], repo=best["repo"], event_at=best["merged_at"],
                     dating_basis=best["dating_basis"], upper_bound=bool(best.get("upper_bound")), issue=best["issue"],
                     gap_h=gap_hours(best["merged_at"], rel[e["release_id"]]["t0_utc"]))
            log(f"[verify] {rel[e['release_id']]['model']} / {e['platform']} verified: {best['url']} gap {e['gap_h']} h")
        elif e["status"] == "candidate" and not any(c["status"] == "candidate" for c in e["candidates"]):
            e["status"] = "none"  # all rejected: stays open for later candidates
    # relative gaps (T0-independent)
    for e in events:
        if e["platform"] != "CUDA" and e["status"] == "verified":
            cu = _ev(events, e["release_id"], "CUDA")
            e["relative_gap_h"] = relative_gap_hours(e["gap_h"], cu["gap_h"]) if cu and cu["status"] == "verified" else None
    return changed


# ---------------------------------------------------------------- 4. signal
def signals(gh, cfg, releases, events, state, log):
    rel = {r["release_id"]: r for r in releases}
    sent = set(state.get("signals_sent", []))
    out = []
    for e in events:
        r = rel[e["release_id"]]
        if e["platform"] != "TPU" or e["status"] != "verified" or r["lab"] == "Google" or not r["new_arch"]:
            continue
        if e["gap_h"] is None or e["gap_h"] >= cfg["threshold_days"] * 24:
            continue
        key = f"{e['release_id']}:TPU"
        if key in sent:
            continue
        days = round(e["gap_h"] / 24, 1)
        rel_d = round(e["relative_gap_h"] / 24, 1) if e.get("relative_gap_h") is not None else None
        body = (f"{r['model']} ({r['lab']}, {r['hf_repo']}) got verified first TPU-specific support {days} days after T0 "
                f"(threshold {cfg['threshold_days']} d; also reported: {cfg['also_report_days']} d).\n\n"
                f"- T0: {r['t0_utc']}\n- TPU event: {e['url']} at {e['event_at']}\n- Gap: {e['gap_h']} h ({days} d)\n"
                f"- Relative to CUDA: {e.get('relative_gap_h')} h ({rel_d} d)\n- Upper bound: {e['upper_bound']}\n")
        res = gh.create_issue(f"Signal: {r['model']} first TPU support {days} d after release", body, ["signal", "TPU"])
        if res.get("number") is not None:
            sent.add(key)
        out.append(key)
        log(f"[signal] {key} gap {days} d")
    state["signals_sent"] = sorted(sent)
    return out
