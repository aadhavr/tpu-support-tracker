"""Daily run. Usage: python -m tracker.run [--dry-run] [--no-network]

--dry-run     print every action (issues, labels) without performing it, and do not write data/ or docs/.
--no-network  skip Hugging Face and GitHub calls; only rebuild summary and site from data/.
"""
import argparse
import json
import os
from datetime import timedelta

from . import orgwatch, pipeline, site, store
from .clients import HF, GitHub
from .core import iso, parse_ts
from .summary import build_summary
from .scorecard import build_scorecard

ROOT = store.ROOT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-network", action="store_true")
    a = ap.parse_args(argv)
    log = print
    cfg = json.load(open(os.path.join(ROOT, "config.json")))
    releases, events = store.load("releases"), store.load("events")
    known = set(store.load("known_architectures", []))
    state = store.load("state", {})
    start = pipeline.now_utc()
    today = start.strftime("%Y-%m-%d")
    since = state.get("last_run") or iso(start - timedelta(days=cfg["first_run_lookback_days"]))
    log(f"run start {iso(start)}; dry_run={a.dry_run}; scanning commits since {since}")

    if not a.no_network:
        gh = GitHub(dry_run=a.dry_run, log=log)
        if not a.dry_run and gh.repo:
            for name, (color, desc) in pipeline.LABELS.items():
                gh.ensure_label(name, color, desc)
        # 0. org watch: labs entering OpenRouter's top open-weight models (free ranking page + model list)
        try:
            from .clients import _get_json
            import urllib.request
            ormods = _get_json("https://openrouter.ai/api/v1/models")[0]["data"]
            cdx = urllib.request.urlopen("https://web.archive.org/cdx/search/cdx?url=openrouter.ai/rankings&output=txt&fl=timestamp&filter=statuscode:200&limit=-1", timeout=60).read().decode().split()
            html = urllib.request.urlopen(f"https://web.archive.org/web/{cdx[-1]}id_/https://openrouter.ai/rankings", timeout=90).read().decode("utf-8", "replace")
            ch = orgwatch.update_orgs(cfg, orgwatch.ranked_slugs_from_html(html), ormods, today, log, cfg.get("org_watch", {}).get("top_n", 50), save=not a.dry_run)
            if ch and not a.dry_run:
                json.dump(cfg, open(os.path.join(ROOT, "config.json"), "w"), indent=1)
        except Exception as e:  # noqa: BLE001 - never block the daily run
            log(f"[orgwatch] skipped ({e})")
        # 3. verification first (labels set by reviewers since the last run)
        pipeline.apply_reviews(gh, releases, events, log)
        # 1. releases
        pipeline.discover_releases(HF(), cfg, releases, known, events, today, log)
        # 2. candidates (+ issues)
        found = pipeline.scan_candidates(gh, cfg, releases, events, since, log)
        # backlog: candidates without an issue (pre-checked backfill candidates, or earlier failed openings)
        listed = {id(c) for _, _, c in found}
        found += [x for x in pipeline.backlog_candidates(releases, events) if id(x[2]) not in listed]
        pipeline.open_candidate_issues(gh, found)
        # 4. signals
        pipeline.signals(gh, cfg, releases, events, state, log)
        log(f"GitHub API calls this run: {gh.calls}")

    summary = build_summary(releases, events, as_of=iso(start), threshold_days=cfg["threshold_days"],
                            also_days=cfg["also_report_days"])
    log("summary: " + json.dumps({k: summary[k] for k in ("tpu_minus_cuda", "ascend_minus_cuda", "tpu_trend")}))
    card = build_scorecard(releases, events, cfg, start)
    log(f"scorecard: {card['counted']} counted, {card['decided']} decided, {card['within_decided']} within "
        f"{card['window_days']} d; prediction {card['prediction_status']}")
    if a.dry_run:
        log("[dry-run] not writing data/ or docs/")
        return 0
    if not a.no_network:
        state["last_run"] = iso(start)
    if store.write_snapshot(today, summary):
        log(f"new snapshot data/snapshots/{today}.json")
    store.save("releases", releases)
    store.save("events", events)
    store.save("known_architectures", sorted(known))
    store.save("state", state)
    store.save("scorecard", card)
    store.write_dated("scorecard", today, card)
    site.build(releases, events, summary, now=start, scorecard=card, coverage=store.load("coverage_index", None))
    log("site rebuilt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
