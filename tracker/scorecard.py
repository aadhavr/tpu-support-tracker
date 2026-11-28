"""Scorecard: every new-architecture release from a non-Google lab since cfg["scorecard"]["since"].

Per release: CUDA, TPU (first platform-specific; frozen definition), TPU-runs, TPU-optimized and Ascend dates, the TPU author
label, and whether TPU came within window_days of CUDA. Only reviewer-verified events decide a row; pre-checked
candidates are shown as provisional (marked *) and do not count toward the prediction.
"""
from datetime import timedelta

from .core import iso, parse_ts


def _cell(ev):
    """(state, date, link, gap_h) for a first-platform-specific event: verified, else the earliest pending candidate."""
    if ev is None:
        return dict(state="none", date=None, url=None, gap_h=None)
    if ev["status"] == "verified":
        return dict(state="verified", date=ev["event_at"], url=ev["url"], gap_h=ev["gap_h"])
    pend = sorted((c for c in ev["candidates"] if c["status"] == "candidate"), key=lambda c: parse_ts(c["merged_at"]))
    if pend:
        return dict(state="provisional", date=pend[0]["merged_at"], url=pend[0]["url"], gap_h=None)
    return dict(state="none", date=None, url=None, gap_h=None)


def _kind(ev, k):
    if ev is None:
        return dict(state="none", date=None, url=None)
    kk = (ev.get("kinds") or {}).get(k) or {}
    if kk.get("status") == "verified":
        return dict(state="verified", date=kk["event_at"], url=kk["url"])
    pend = sorted((c for c in ev["candidates"] if c["status"] == "candidate" and k in (c.get("kind_hints") or [])
                   and c.get("prechecked")), key=lambda c: parse_ts(c["merged_at"]))
    if pend:
        return dict(state="provisional", date=pend[0]["merged_at"], url=pend[0]["url"])
    return dict(state="none", date=None, url=None)


def within(cuda, tpu, now, days):
    """'yes' / 'no' / 'pending ...' from dates; 'provisional' rows are computed the same way and flagged by the caller."""
    if cuda["date"] is None:
        return "pending (no CUDA event)"
    c = parse_ts(cuda["date"])
    if tpu["date"] is not None:
        return "yes" if parse_ts(tpu["date"]) - c <= timedelta(days=days) else "no"
    return "no" if now - c > timedelta(days=days) else "pending"


def build_scorecard(releases, events, cfg, now):
    sc = cfg["scorecard"]
    days = sc["window_days"]
    if not sc.get("PUBLISH_DATE"):  # forward test starts on publication; nothing is counted before then
        return dict(as_of=iso(now), since=None, started=False, window_days=days, prediction=sc["prediction"], counted=0,
                    decided=0, within_decided=0, within_provisional=0, prediction_status="not_started", rows=[],
                    note="Forward test starts on publication (PUBLISH_DATE in config.json is not set).")
    since = parse_ts(sc["PUBLISH_DATE"])
    ev = {(e["release_id"], e["platform"]): e for e in events}
    rows = []
    for r in sorted(releases, key=lambda r: r["t0_utc"]):
        if not r["new_arch"] or r["lab"] in sc.get("exclude_labs", []) or parse_ts(r["t0_utc"]) < since:
            continue
        cu, tp, asc = (_cell(ev.get((r["release_id"], p))) for p in ("CUDA", "TPU", "Ascend"))
        tpu_ev = ev.get((r["release_id"], "TPU")) or {}
        runs, opt = _kind(tpu_ev, "runs"), _kind(tpu_ev, "optimized")
        decided = cu["state"] == "verified" and tp["state"] in ("verified", "none")
        w = within(cu if cu["state"] != "none" else dict(date=None), tp if tp["state"] != "none" else dict(date=None), now, days)
        if tp["state"] == "verified":
            label = tpu_ev.get("author_label") or "not computed"
        else:
            pend = [c for c in tpu_ev.get("candidates", []) if c["status"] == "candidate"]
            label = (pend[0].get("author_label") + "*") if pend and pend[0].get("author_label") else "—"
        rows.append(dict(release_id=r["release_id"], model=r["model"], lab=r["lab"], hf_repo=r["hf_repo"], t0_utc=r["t0_utc"],
                         architecture=r["architecture"], arch_note=r.get("arch_note"),
                         cuda=cu, tpu=tp, tpu_runs=runs, tpu_optimized=opt, ascend=asc, tpu_author_label=label,
                         within_window=w, decided=decided and not w.startswith("pending"),
                         provisional=not (decided and not w.startswith("pending")) and w in ("yes", "no")))
    first = rows[: sc["prediction_n"]]
    dec = [x for x in first if x["decided"]]
    yes = sum(1 for x in dec if x["within_window"] == "yes")
    prov_yes = sum(1 for x in first if x["provisional"] and x["within_window"] == "yes")
    if yes > sc["prediction_max_within"]:
        status = "broken"
    elif len(dec) == sc["prediction_n"]:
        status = "held"
    else:
        status = "open"
    return dict(as_of=iso(now), since=sc["PUBLISH_DATE"], started=True, window_days=days, prediction=sc["prediction"],
                counted=len(first), decided=len(dec), within_decided=yes, within_provisional=prov_yes,
                prediction_status=status, rows=rows,
                note=("Decided = CUDA and TPU cells reviewer-verified (or TPU still absent after the window). "
                      "* = pre-checked candidate awaiting a reviewer label; not counted."))
