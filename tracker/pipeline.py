"""Daily pipeline steps: releases, candidates, verification, signals."""
import re
import urllib.error
from datetime import datetime, timedelta, timezone

from .core import gap_hours, iso, parse_ts, path_matches_platform, relative_gap_hours, support_date

WEIGHT_RE = re.compile(r"\.(safetensors|bin|pt|gguf)$")
PLATFORMS = ("CUDA", "TPU", "Ascend")
# Separate TPU event kinds (reviewer-labelled), kept beside the frozen first-platform-specific event.
KINDS = ("runs", "optimized")
KIND_TEXT = {"runs": "the model loads and serves on TPU on main or a tagged release (enabling PR, supported-models doc "
                     "entry, or CI/validation pass)",
             "optimized": "model-specific TPU kernels or layers merged"}


def _empty_kind():
    return dict(status="none", url=None, repo=None, event_at=None, dating_basis=None, gap_h=None, relative_gap_h=None,
                evidence=None, issue=None, author_label=None, authors=[])
LABELS = {
    "candidate": ("fbca04", "Candidate support event awaiting human review"),
    "verified": ("0e8a16", "Reviewer confirmed: enables this model on this platform"),
    "rejected": ("b60205", "Reviewer rejected: does not enable this model specifically"),
    "upper-bound": ("c5def5", "Optional: event only bounds the support date from above"),
    "signal": ("5319e7", "Non-Google lab got verified TPU support below the threshold"),
    "CUDA": ("76b900", "Platform: CUDA"),
    "TPU": ("4285f4", "Platform: TPU"),
    "Ascend": ("c7000b", "Platform: Ascend"),
    "runs": ("1d76db", "TPU kind: model loads and serves on TPU (enabling PR, supported-models doc, CI/validation pass)"),
    "optimized": ("0052cc", "TPU kind: model-specific TPU kernels or layers merged"),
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


def _empty_event(rid, p, new_arch):
    ev = dict(release_id=rid, platform=p, status="none" if new_arch else "not tracked (reused architecture)", url=None,
              repo=None, event_at=None, dating_basis=None, gap_h=None, relative_gap_h=None, upper_bound=False, issue=None,
              candidates=[])
    if p == "TPU":
        ev["kinds"] = {k: _empty_kind() for k in KINDS}
        ev["author_label"] = None
        ev["authors"] = []
    return ev


def discover_releases(hf, cfg, releases, known, events, today, log):
    """New releases, detected by the FIRST APPEARANCE OF A NEW `architectures` CLASS, whatever the repo creation date.

    Each org's model list is read twice (newest-created and most-recently-modified, with config expanded), so a repo
    created long ago that first receives weights now is still seen (the Mistral Large 4 case: repo created 2026-09-30,
    weights 2026-10-29). A class not in `known` becomes a new-architecture release if its T0 (max(repo creation, first
    weight commit)) is on or after cfg["new_arch_since"]; a class whose first T0 is older is added to `known` silently
    (it predates the tracker). Repos with an already-known class are tracked as reused releases only if created after
    cfg["discover_created_since"].
    """
    tracked = {r["hf_repo"] for r in releases}
    arch_since = parse_ts(cfg.get("new_arch_since") or cfg["discover_created_since"])
    reuse_since = parse_ts(cfg["discover_created_since"])
    min_bytes = cfg["min_weight_gb"] * 1e9
    added = []
    for org in cfg["orgs"]:
        try:
            models = hf.list_models(org, sort="createdAt") + hf.list_models(org, sort="lastModified")
        except Exception as e:  # noqa: BLE001 - keep the daily run going
            log(f"[releases] {org}: list failed ({e})")
            continue
        uniq = {}
        for m in models:
            uniq.setdefault(m["id"], m)
        for m in sorted(uniq.values(), key=lambda m: m.get("createdAt") or ""):
            repo, created = m["id"], m.get("createdAt")
            if repo in tracked or not created:
                continue
            archs = ((m.get("config") or {}).get("architectures") or [])
            model_type = (m.get("config") or {}).get("model_type")
            if not archs:  # listing without config (or no config.json): fall back to the raw file
                if parse_ts(created) < reuse_since:
                    continue
                archs, model_type = hf.config_arch_and_type(repo)
                if not archs:
                    continue
            new_arch = archs[0] not in known
            if not new_arch and parse_ts(created) < reuse_since:
                continue
            try:
                info = hf.model_info(repo)
            except urllib.error.HTTPError as e:
                log(f"[releases] {repo}: skipped (HTTP {e.code}; gated or private)")
                continue
            wb = weight_bytes(info)
            if wb < min_bytes:
                continue
            t0, wc = compute_t0(hf, repo, created)
            if t0 is None:
                log(f"[releases] {repo}: skipped (no weight-file commit found yet)")
                continue
            if new_arch and parse_ts(t0) < arch_since:
                known.update(archs)  # class predates the tracker window: record it as known, no release
                log(f"[releases] {repo}: class {archs[0]} first seen with T0 {t0}, before {iso(arch_since)}; marked known")
                continue
            r = dict(release_id=_next_release_id(releases + added), model=repo.split("/")[1], lab=cfg["lab_names"].get(org, org),
                     hf_repo=repo, architecture=archs[0], model_type=model_type, new_arch=new_arch, t0_utc=t0,
                     t0_note="max(HF repo creation, first weight-file commit)", hf_created=iso(parse_ts(created)),
                     first_weight_commit=wc, first_seen_by_tracker=today, weight_gb=round(wb / 1e9, 1), source="tracker")
            added.append(r)
            known.update(archs)
            tracked.add(repo)
            for p in PLATFORMS:
                events.append(_empty_event(r["release_id"], p, new_arch))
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
            kinds_open = p == "TPU" and e is not None and any(k["status"] != "verified" for k in (e.get("kinds") or {}).values())
            if e and (e["status"] != "verified" or kinds_open):
                out.append((r, p))
    return out


# ---------------------------------------------------------------- fork repos (TorchTPU engines, torch_tpu)
SYNC_TITLE = re.compile(r"^\s*\[sync\]|^merge (branch|remote-tracking branch) .*upstream|^sync (with )?upstream", re.I)


def fork_skip_reason(gh, repo, rc, sha, title, committed_at):
    """Why a commit in a repo with inherited history is not counted (None = counted).

    Only commits that are NOT reachable from the upstream parent count, and nothing is dated before rc["not_before"]
    (pre-launch commits were probably not public). Upstream reachability: the commit id exists in the upstream repo
    (these repos are history copies, not GitHub forks, so a shared id means inherited history). Squash-synced upstream
    changes ("[Sync] ..." titles) get new ids, so they are excluded by title."""
    nb = rc.get("not_before")
    if nb and parse_ts(committed_at) < parse_ts(nb):
        return f"dated before {nb}"
    if SYNC_TITLE.search(title or ""):
        return "upstream sync commit"
    for up in rc.get("upstream", []):
        try:
            gh.get(f"/repos/{up}/commits/{sha}")
            return f"reachable from upstream {up}"
        except urllib.error.HTTPError as e:
            if e.code not in (404, 422):
                raise
        except LookupError:
            pass
    return None


_KERNEL_TOK = {"pallas", "kernel", "kernels", "megakernel", "mosaic", "ops", "sparsecore"}
_RUNS_TOK = {"supported", "test", "tests", "ci", "recipe", "recipes", "registry", "workflows", "validated", "cookbook"}


def kind_hints(paths, platform):
    """Automatic hints for the reviewer (not a rule): 'optimized' if a platform path has a kernel token,
    'runs' if a changed path is a supported-models doc, test, CI or recipe file."""
    if platform != "TPU":
        return []
    from .core import path_tokens
    out = []
    if any(path_matches_platform(x, "TPU") and set(path_tokens(x)) & _KERNEL_TOK for x in paths):
        out.append("optimized")
    if any(set(path_tokens(x)) & _RUNS_TOK for x in paths):
        out.append("runs")
    return out


# Variant / size words that end a release "family" name (P-B2). Sizes like 235B, 2.4T, A22B, 120b and
# 4-digit dates (2512) also end it.
_VARIANT = {"instruct", "base", "thinking", "chat", "it", "pro", "flash", "air", "lite", "mini", "fp8", "bf16", "hf", "preview"}
_SIZE = re.compile(r"^a?\d+(\.\d+)?[bmt]$|^\d{4}$", re.I)


def family_name(hf_repo):
    """HF repo name with the size/variant suffix removed, e.g. Qwen3.5-397B-A17B -> Qwen3.5, gpt-oss-120b -> gpt-oss."""
    parts = hf_repo.split("/")[-1].split("-")
    keep = []
    for i, t in enumerate(parts):
        if i > 0 and (_SIZE.match(t) or t.lower() in _VARIANT):
            break
        keep.append(t)
    return "-".join(keep)


def _token_regex(name):
    """Whole-token, case-insensitive pattern for a name; '-', '_' or space between parts; '.' may be '.', '_' or absent.

    Not followed by a further version digit (so 'DeepSeek-V4' does not match 'DeepSeek-V4.1')."""
    parts = [re.escape(p).replace(r"\.", "[._]?") for p in re.split(r"[-_ ]+", name) if p]
    body = r"[-_ ]?".join(parts)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9]|[._]\d)", re.I)


def text_matches(release, message, patches, rule=None):
    """Part (b) of the rule. Base rule: the architectures class name (exact) or the HF repo name (case-insensitive)
    appears in the commit message or diff lines. P-B1 adds config.json model_type (whole token); P-B2 adds the
    release family name (whole token)."""
    rule = rule or {}
    cls = release["architecture"]
    name = release["hf_repo"].split("/")[1]
    hay = [message or ""] + [p or "" for p in patches]
    for h in hay:
        if cls and cls in h:
            return cls
        if name and name.lower() in h.lower():
            return name
    if rule.get("model_type") and release.get("model_type"):
        rx = _token_regex(release["model_type"])
        if any(rx.search(h) for h in hay):
            return "model_type:" + release["model_type"]
    if rule.get("family_name"):
        fam = family_name(release["hf_repo"])
        rx = _token_regex(fam)
        if any(rx.search(h) for h in hay):
            return "family:" + fam
    return None


_TITLE_TAG = {"TPU": re.compile(r"(?<![a-z0-9])(tpu|jax)(?![a-z0-9])", re.I),
              "Ascend": re.compile(r"(?<![a-z0-9])(npu|ascend)(?![a-z0-9])", re.I)}


def platform_matches(platform, paths, title, repo_cfg, rule=None):
    """Part (a) of the rule. Base: a changed path has a whole platform token (CUDA: a file under the model dirs).
    P-B3 (shared repos only): a whole-token platform tag in the PR/commit title also counts (mirrors the frozen P2 rule)."""
    rule = rule or {}
    if any(path_matches_platform(x, platform, repo_cfg.get("cuda_model_dirs", ())) for x in paths):
        return "path"
    if rule.get("title_tags") and repo_cfg.get("shared") and platform in _TITLE_TAG and _TITLE_TAG[platform].search(title or ""):
        return "title"
    return None


def first_tag_containing(gh, repo, sha, max_tags=100):
    """Earliest-dated tag (among up to max_tags) whose history contains sha (dating rule for release branches)."""
    best = None
    try:
        tags = gh.get(f"/repos/{repo}/tags", dict(per_page=max_tags))
    except Exception:  # noqa: BLE001
        return None
    for t in tags[:max_tags]:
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


def _list_commits(gh, repo, rc, branch, plats, since, cfg):
    """Commits to inspect: default branch, plus release branches when P-B4 is on. Returns [(sha, on_default_branch)]."""
    if plats == ["CUDA"]:
        shas = []
        for d in rc.get("cuda_model_dirs", []):
            shas += [c["sha"] for c in gh.get_paged(f"/repos/{repo}/commits", dict(sha=branch, since=since, path=d), max_pages=5)]
    else:
        shas = [c["sha"] for c in gh.get_paged(f"/repos/{repo}/commits", dict(sha=branch, since=since),
                                                max_pages=cfg["max_commit_pages"])]
    out = [(s, True) for s in dict.fromkeys(shas)]
    prefix = (cfg.get("rule") or {}).get("release_branches", {}).get(repo)
    if prefix:
        main = set(shas)
        brs = [b["name"] for b in gh.get_paged(f"/repos/{repo}/branches", {}, max_pages=5) if b["name"].startswith(prefix)]
        for b in brs:
            for c in gh.get_paged(f"/repos/{repo}/commits", dict(sha=b, since=since), max_pages=cfg["max_commit_pages"]):
                if c["sha"] not in main:
                    main.add(c["sha"])
                    out.append((c["sha"], False))
    return out


def scan_candidates(gh, cfg, releases, events, since, log):
    rule = cfg.get("rule") or {}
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
            branch = gh.get(f"/repos/{repo}")["default_branch"]
            rsince = since
            if rc.get("not_before") and parse_ts(rc["not_before"]) > parse_ts(since):
                rsince = iso(parse_ts(rc["not_before"]))
            commits = _list_commits(gh, repo, rc, branch, plats, rsince, cfg)
        except Exception as e:  # noqa: BLE001
            log(f"[candidates] {repo}: listing failed ({e})")
            continue
        log(f"[candidates] {repo}: {len(commits)} commits since {since} (platforms {plats})")
        for sha, on_main in commits[: cfg["max_commit_details_per_repo"]]:
            try:
                d = gh.get(f"/repos/{repo}/commits/{sha}")
            except Exception as e:  # noqa: BLE001
                log(f"[candidates] {repo}@{sha[:10]}: detail failed ({e})")
                continue
            files = d.get("files", [])
            paths = [f["filename"] for f in files]
            patches = [f.get("patch", "") for f in files]
            msg = d["commit"]["message"]
            title = msg.splitlines()[0] if msg else ""
            if rc.get("upstream") or rc.get("not_before"):
                why = fork_skip_reason(gh, repo, rc, sha, title, d["commit"]["committer"]["date"])
                if why:
                    continue
            for r, p in targets:
                if p not in plats:
                    continue
                how = platform_matches(p, paths, title, rc, rule)
                if not how:
                    continue
                hit = text_matches(r, msg, patches, rule)
                if not hit:
                    continue
                pr = None
                try:
                    prs = [x for x in gh.get(f"/repos/{repo}/commits/{sha}/pulls") if x.get("merged_at")]
                    pr = prs[0] if prs else None
                except Exception:  # noqa: BLE001
                    pass
                key = (r["release_id"], p, repo, pr["number"] if pr else sha)
                if key in seen:
                    continue
                seen.add(key)
                if on_main:
                    main_merge = pr["merged_at"] if pr and pr["base"]["ref"] == branch else d["commit"]["committer"]["date"]
                    tag_at = None
                else:  # P-B4: release-branch commit, dated by the first tag containing it
                    main_merge = None
                    tag_at = first_tag_containing(gh, repo, sha, cfg.get("max_tags", 100))
                ev_at, basis = support_date(main_merge, tag_at)
                if ev_at is None:
                    basis = "release branch, not yet tagged (provisional: commit date)"
                    ev_at = parse_ts(d["commit"]["committer"]["date"])
                cand = dict(repo=repo, pr=pr["number"] if pr else None,
                            url=pr["html_url"] if pr else f"https://github.com/{repo}/commit/{sha}", sha=sha,
                            merged_at=iso(ev_at), dating_basis=basis, on_default_branch=on_main, files_changed=len(paths),
                            files=[x for x in paths if path_matches_platform(x, p, rc.get("cuda_model_dirs", ()))][:30],
                            matched=hit, platform_match=how, issue=None, status="candidate", found=iso(now_utc()),
                            kind_hints=kind_hints(paths, p), kinds=[])
                ev = _ev(events, r["release_id"], p)
                ev["candidates"].append(cand)
                if ev["status"] == "none":
                    ev["status"] = "candidate"
                found.append((r, p, cand))
                log(f"[candidates] {r['model']} / {p}: {cand['url']} (matched {hit}; platform by {how})")
    return found


def _authors_md(people):
    if not people:
        return "(not computed)"
    rows = [f"- {x['role']}: `{x['login'] or x['name'] or '?'}` ({x['email_domain'] or 'no email'}) -> **{x['label']}** — {x['evidence']}"
            for x in people]
    return "\n".join(rows)


def open_candidate_issues(gh, found, with_authors=True):
    from . import authors as A
    for r, p, c in found:
        if with_authors and p == "TPU" and not c.get("authors"):
            try:
                c["authors"] = A.fetch_people(gh, c["repo"], pr=c["pr"], sha=None if c["pr"] else c["sha"])
                c["author_label"] = A.event_label(c["authors"])
            except Exception:  # noqa: BLE001
                c["authors"], c["author_label"] = [], None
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
        ] + ([
            "",
            "**TPU event kinds (separate from the question above; add either label, both, or neither):**",
            f"- `runs`: {KIND_TEXT['runs']}.",
            f"- `optimized`: {KIND_TEXT['optimized']}.",
            f"Automatic hints (not a rule): {', '.join(c.get('kind_hints') or []) or 'none'}.",
            "",
            f"**Authors (evidence rules: commit email domain, public org, stated employer; else unknown):** "
            f"{c.get('author_label') or 'not computed'}",
            _authors_md(c.get("authors")),
        ] if p == "TPU" else []))
        res = gh.create_issue(title, body, ["candidate", p])
        c["issue"] = res.get("number")


# ---------------------------------------------------------------- 3. verification
def apply_reviews(gh, releases, events, log):
    rel = {r["release_id"]: r for r in releases}
    changed = False
    for e in events:
        kinds_open = e["platform"] == "TPU" and any(k["status"] != "verified" for k in (e.get("kinds") or {}).values())
        for c in e["candidates"]:
            if not c.get("issue") or (c["status"] in ("verified", "rejected", "kind only") and not kinds_open):
                continue
            try:
                labels = {lb["name"] for lb in gh.issue(c["issue"]).get("labels", [])}
            except Exception as ex:  # noqa: BLE001
                log(f"[verify] issue #{c['issue']}: read failed ({ex})")
                continue
            kinds = sorted(labels & set(KINDS))
            if kinds != sorted(c.get("kinds") or []):
                c["kinds"] = kinds
                changed = True
            if "verified" in labels:
                c["status"] = "verified"
                c["upper_bound"] = "upper-bound" in labels
                changed = True
            elif "rejected" in labels and not kinds:
                c["status"] = "rejected"
                changed = True
            elif "rejected" in labels:  # not the first enabling event, but a reviewer-confirmed kind
                c["status"] = "kind only"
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
        if e["platform"] == "TPU":
            apply_kinds(e, rel[e["release_id"]])
        if e["platform"] == "TPU" and e["status"] == "verified" and e.get("author_label") is None:
            best = next((c for c in e["candidates"] if c["url"] == e["url"]), None)
            if best is not None and best.get("author_label"):
                e["author_label"], e["authors"] = best["author_label"], best.get("authors", [])
    relative_gaps(events)
    return changed


def apply_kinds(e, release):
    """Each TPU kind = the earliest candidate a reviewer labelled with that kind (its own date, link and authors)."""
    e.setdefault("kinds", {k: _empty_kind() for k in KINDS})
    for k in KINDS:
        ks = [c for c in e["candidates"] if k in (c.get("kinds") or [])]
        cur = e["kinds"].setdefault(k, _empty_kind())
        if not ks:
            continue
        best = min(ks, key=lambda c: parse_ts(c["merged_at"]))
        if cur["status"] == "verified" and cur["url"] == best["url"]:
            continue
        cur.update(status="verified", url=best["url"], repo=best["repo"], event_at=best["merged_at"],
                   dating_basis=best["dating_basis"], issue=best.get("issue"), evidence=f"reviewer label '{k}'",
                   gap_h=gap_hours(best["merged_at"], release["t0_utc"]), author_label=best.get("author_label"),
                   authors=best.get("authors", []))


def relative_gaps(events):
    """Relative gaps (T0-independent) for the first-platform-specific events and the TPU kinds."""
    for e in events:
        cu = _ev(events, e["release_id"], "CUDA")
        cu_gap = cu["gap_h"] if cu and cu["status"] == "verified" else None
        if e["platform"] != "CUDA" and e["status"] == "verified":
            e["relative_gap_h"] = relative_gap_hours(e["gap_h"], cu_gap)
        for k in (e.get("kinds") or {}).values():
            if k["status"] == "verified":
                k["relative_gap_h"] = relative_gap_hours(k["gap_h"], cu_gap)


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


def backlog_candidates(releases, events):
    """Candidates still without an issue (backfill / pre-checked ones), oldest first."""
    rel = {r["release_id"]: r for r in releases}
    out = []
    for e in events:
        for c in e["candidates"]:
            if c["status"] == "candidate" and not c.get("issue"):
                out.append((rel[e["release_id"]], e["platform"], c))
    return sorted(out, key=lambda x: x[2]["merged_at"])
