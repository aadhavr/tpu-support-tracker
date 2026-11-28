"""Static site (docs/): index.html, embed.html, stable data files. Plain HTML + inline SVG, no build step."""
import csv
import html
import json
import os
import shutil
from datetime import datetime, timezone

from .core import parse_ts
from . import store
from .store import ROOT, SNAP

DOCS = os.path.join(ROOT, "docs")
REPO_URL = "https://github.com/aadhavr/tpu-support-tracker"
COL = {"TPU": "#2f6fdb", "Ascend": "#c0392b", "CUDA": "#5a8f00"}
FONT = "'IBM Plex Sans', 'Helvetica Neue', Arial, system-ui, sans-serif"

EVENT_COLUMNS = ["release_id", "model", "lab", "hf_repo", "architecture", "new_arch", "t0_utc", "platform", "status",
                 "event_url", "event_repo", "event_at", "dating_basis", "gap_h", "gap_days", "relative_gap_h",
                 "relative_gap_days", "upper_bound", "issue", "author_label",
                 "runs_status", "runs_url", "runs_at", "runs_relative_gap_h", "runs_author_label",
                 "optimized_status", "optimized_url", "optimized_at", "optimized_relative_gap_h", "optimized_author_label",
                 "note"]
SCORECARD_COLUMNS = ["release_id", "model", "lab", "t0_utc", "architecture", "cuda_state", "cuda_at", "cuda_url",
                     "tpu_state", "tpu_at", "tpu_url", "tpu_runs_state", "tpu_runs_at", "tpu_runs_url",
                     "tpu_optimized_state", "tpu_optimized_at", "tpu_optimized_url", "ascend_state", "ascend_at",
                     "ascend_url", "tpu_author_label", "within_window", "decided", "arch_note"]
RELEASE_COLUMNS = ["release_id", "model", "lab", "hf_repo", "architecture", "new_arch", "t0_utc", "t0_note",
                   "first_seen_by_tracker", "source"]


def e(s):
    return html.escape("" if s is None else str(s))


def _days(h):
    return None if h is None else round(h / 24, 1)


# ---------------------------------------------------------------- data files
def _kind_cols(ev):
    out = {}
    for k in ("runs", "optimized"):
        kk = (ev.get("kinds") or {}).get(k) or {}
        out[k + "_status"] = kk.get("status") or ("" if ev["platform"] != "TPU" else "none")
        out[k + "_url"] = kk.get("url") or ""
        out[k + "_at"] = kk.get("event_at") or ""
        out[k + "_relative_gap_h"] = "" if kk.get("relative_gap_h") is None else kk["relative_gap_h"]
        out[k + "_author_label"] = kk.get("author_label") or ""
    return out


def write_data_files(releases, events, summary, scorecard=None):
    d = os.path.join(DOCS, "data")
    os.makedirs(d, exist_ok=True)
    rel = {r["release_id"]: r for r in releases}
    with open(os.path.join(d, "events.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS)
        w.writeheader()
        for ev in events:
            r = rel[ev["release_id"]]
            w.writerow(dict(release_id=r["release_id"], model=r["model"], lab=r["lab"], hf_repo=r["hf_repo"],
                            architecture=r["architecture"], new_arch=r["new_arch"], t0_utc=r["t0_utc"], platform=ev["platform"],
                            status=ev["status"], event_url=ev["url"] or "", event_repo=ev["repo"] or "", event_at=ev["event_at"] or "",
                            dating_basis=ev["dating_basis"] or "", gap_h="" if ev["gap_h"] is None else ev["gap_h"],
                            gap_days="" if ev["gap_h"] is None else _days(ev["gap_h"]),
                            relative_gap_h="" if ev.get("relative_gap_h") is None else ev["relative_gap_h"],
                            relative_gap_days="" if ev.get("relative_gap_h") is None else _days(ev["relative_gap_h"]),
                            upper_bound=ev["upper_bound"], issue=ev["issue"] or "", author_label=ev.get("author_label") or "",
                            note=ev.get("note") or "", **_kind_cols(ev)))
    with open(os.path.join(d, "releases.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RELEASE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in releases:
            w.writerow(r)
    with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
        f.write("\n")
    if scorecard is not None:
        with open(os.path.join(d, "scorecard.json"), "w", encoding="utf-8") as f:
            json.dump(scorecard, f, indent=1, ensure_ascii=False)
            f.write("\n")
        with open(os.path.join(d, "scorecard.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SCORECARD_COLUMNS)
            w.writeheader()
            for x in scorecard["rows"]:
                row = dict(release_id=x["release_id"], model=x["model"], lab=x["lab"], t0_utc=x["t0_utc"],
                           architecture=x["architecture"], tpu_author_label=x["tpu_author_label"],
                           within_window=x["within_window"], decided=x["decided"], arch_note=x.get("arch_note") or "")
                for k in ("cuda", "tpu", "tpu_runs", "tpu_optimized", "ascend"):
                    row[k + "_state"], row[k + "_at"], row[k + "_url"] = x[k]["state"], x[k]["date"] or "", x[k]["url"] or ""
                w.writerow(row)
    for name in ("coverage_index",):
        for ext in (".json", ".csv"):
            src = os.path.join(store.DATA, name + ext)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(d, name + ext))
    sd = os.path.join(d, "snapshots")
    if os.path.isdir(SNAP):
        shutil.copytree(SNAP, sd, dirs_exist_ok=True)


# ---------------------------------------------------------------- charts (inline SVG)
def chart_relative(releases, events, width=720):
    rel = {r["release_id"]: r for r in releases}
    rows = []
    for r in sorted((r for r in releases if r["new_arch"]), key=lambda r: r["t0_utc"]):
        pts = [ev for ev in events if ev["release_id"] == r["release_id"] and ev["platform"] in ("TPU", "Ascend")
               and ev["status"] == "verified" and ev.get("relative_gap_h") is not None]
        if pts:
            rows.append((r, pts))
    if not rows:
        return "<p>No verified relative gaps yet.</p>"
    vals = [_days(p["relative_gap_h"]) for _, ps in rows for p in ps]
    lo, hi = min(0, min(vals)), max(vals)
    hi = (int(hi / 50) + 1) * 50
    left, right, top, rowh = 150, 20, 30, 24
    h = top + rowh * len(rows) + 40
    x = lambda v: left + (v - lo) / (hi - lo) * (width - left - right)
    s = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="Days behind CUDA per release" '
         f'style="font-family:{FONT};font-size:12px">']
    for t in range(int(lo // 50) * 50, hi + 1, 50):
        if t < lo:
            continue
        s.append(f'<line x1="{x(t):.1f}" y1="{top - 8}" x2="{x(t):.1f}" y2="{h - 34}" stroke="#e3e3e3"/>'
                 f'<text x="{x(t):.1f}" y="{h - 20}" text-anchor="middle" fill="#555">{t}</text>')
    s.append(f'<line x1="{x(0):.1f}" y1="{top - 8}" x2="{x(0):.1f}" y2="{h - 34}" stroke="#888"/>')
    s.append(f'<text x="{(left + width - right) / 2:.0f}" y="{h - 4}" text-anchor="middle" fill="#333">'
             'days behind CUDA (platform gap − CUDA gap)</text>')
    for i, (r, ps) in enumerate(rows):
        y = top + i * rowh + rowh / 2
        s.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#222">{e(r["model"])}</text>')
        s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#f3f3f3"/>')
        for p in ps:
            v = _days(p["relative_gap_h"])
            c = COL[p["platform"]]
            fill = "white" if p["upper_bound"] else c
            tip = f'{r["model"]} {p["platform"]}: {v} d behind CUDA' + (" (upper bound)" if p["upper_bound"] else "")
            s.append(f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="5.5" fill="{fill}" stroke="{c}" stroke-width="2">'
                     f'<title>{e(tip)}</title></circle>')
    s.append("</svg>")
    legend = (f'<div class="legend"><span style="color:{COL["TPU"]}">●</span> TPU &nbsp; '
              f'<span style="color:{COL["Ascend"]}">●</span> Ascend &nbsp; ○ hollow = upper bound</div>')
    return legend + "".join(s)


def chart_tpu_trend(releases, events, summary, width=720):
    rel = {r["release_id"]: r for r in releases}
    pts = [(parse_ts(rel[ev["release_id"]]["t0_utc"]), _days(ev["gap_h"]), ev["upper_bound"], rel[ev["release_id"]]["model"])
           for ev in events if ev["platform"] == "TPU" and ev["status"] == "verified" and rel[ev["release_id"]]["new_arch"]]
    if not pts:
        return "<p>No verified TPU events yet.</p>"
    thr = summary["threshold_days"]
    t_lo = min(p[0] for p in pts).timestamp() - 30 * 86400
    t_hi = max(max(p[0] for p in pts).timestamp(), datetime.now(timezone.utc).timestamp()) + 15 * 86400
    y_hi = (int(max(p[1] for p in pts) / 50) + 1) * 50
    left, right, top, bottom, h = 50, 20, 20, 40, 340
    x = lambda t: left + (t - t_lo) / (t_hi - t_lo) * (width - left - right)
    y = lambda v: top + (1 - v / y_hi) * (h - top - bottom)
    s = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="Days to first TPU support by release date" '
         f'style="font-family:{FONT};font-size:12px">']
    for v in range(0, y_hi + 1, 50):
        s.append(f'<line x1="{left}" y1="{y(v):.1f}" x2="{width - right}" y2="{y(v):.1f}" stroke="#eee"/>'
                 f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#555">{v}</text>')
    yr0 = datetime.fromtimestamp(t_lo, timezone.utc)
    m = datetime(yr0.year, yr0.month, 1, tzinfo=timezone.utc)
    while m.timestamp() <= t_hi:
        if m.timestamp() >= t_lo and m.month in (1, 4, 7, 10):
            s.append(f'<line x1="{x(m.timestamp()):.1f}" y1="{top}" x2="{x(m.timestamp()):.1f}" y2="{h - bottom}" stroke="#f1f1f1"/>'
                     f'<text x="{x(m.timestamp()):.1f}" y="{h - bottom + 16}" text-anchor="middle" fill="#555">{m:%b %Y}</text>')
        m = datetime(m.year + (m.month // 12), m.month % 12 + 1, 1, tzinfo=timezone.utc)
    s.append(f'<line x1="{left}" y1="{y(thr):.1f}" x2="{width - right}" y2="{y(thr):.1f}" stroke="#7d3c98" stroke-dasharray="5,4"/>'
             f'<text x="{width - right}" y="{y(thr) - 5:.1f}" text-anchor="end" fill="#7d3c98">{thr}-day threshold</text>')
    for t, v, ub, name in pts:
        fill = "white" if ub else COL["TPU"]
        s.append(f'<circle cx="{x(t.timestamp()):.1f}" cy="{y(v):.1f}" r="5.5" fill="{fill}" stroke="{COL["TPU"]}" stroke-width="2">'
                 f'<title>{e(name)}: {v} d after T0{" (upper bound)" if ub else ""}</title></circle>')
    tr = summary["tpu_trend"]
    txt = (f"Spearman ρ = {tr['rho']}, 90% bootstrap CI [{tr['ci90'][0]}, {tr['ci90'][1]}], n = {tr['n']}"
           if tr["rho"] is not None else f"n = {tr['n']} (too few for ρ)")
    s.append(f'<text x="14" y="{(h - bottom) / 2:.0f}" transform="rotate(-90 14 {(h - bottom) / 2:.0f})" text-anchor="middle" '
             f'fill="#333">days from T0 to first TPU-specific support</text>')
    s.append("</svg>")
    return "".join(s) + f'<p class="note">{e(txt)} (verified new-architecture TPU events; hollow = upper bound).</p>'


def status_table(releases, events, now):
    rows = []
    for r in sorted((r for r in releases if r["new_arch"]), key=lambda r: r["t0_utc"], reverse=True):
        evs = {ev["platform"]: ev for ev in events if ev["release_id"] == r["release_id"]}
        if all(evs[p]["status"] == "verified" for p in ("CUDA", "TPU", "Ascend")):
            continue
        cells = []
        for p in ("CUDA", "TPU", "Ascend"):
            ev = evs[p]
            if ev["status"] == "verified":
                cells.append(f'<td class="ok">verified ({_days(ev["gap_h"])} d)</td>')
            else:
                pend = [c for c in ev["candidates"] if c["status"] == "candidate"]
                if pend:
                    links = ", ".join(f'<a href="{REPO_URL}/issues/{c["issue"]}">#{c["issue"]}</a>' if c.get("issue") else "issue pending"
                                      for c in pend)
                    cells.append(f"<td>candidate pending ({links})</td>")
                else:
                    cells.append('<td class="none">none yet</td>')
        days = round((now - parse_ts(r["t0_utc"])).total_seconds() / 86400, 1)
        rows.append(f"<tr><td>{e(r['model'])}<br><small>{e(r['hf_repo'])}</small></td><td>{e(r['t0_utc'][:10])}</td>"
                    f"<td>{days}</td>{''.join(cells)}</tr>")
    if not rows:
        return "<p>No open releases.</p>"
    return ('<table><thead><tr><th>Release</th><th>T0</th><th>Days since T0</th><th>CUDA</th><th>TPU</th><th>Ascend</th>'
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def pending_list(releases, events):
    rel = {r["release_id"]: r for r in releases}
    items = []
    for ev in events:
        for c in ev["candidates"]:
            if c["status"] == "candidate":
                link = f'<a href="{REPO_URL}/issues/{c["issue"]}">issue #{c["issue"]}</a>' if c.get("issue") else "issue not yet opened"
                items.append(f'<li>{e(rel[ev["release_id"]]["model"])} on {e(ev["platform"])}: '
                             f'<a href="{e(c["url"])}">{e(c["repo"])}{"#" + str(c["pr"]) if c["pr"] else ""}</a> — {link}</li>')
    return "<ul>" + "".join(items) + "</ul>" if items else "<p>None.</p>"


def headline(summary):
    t, a = summary["tpu_minus_cuda"], summary["ascend_minus_cuda"]
    f = lambda b: f"{b['median_days']} days" if b["median_days"] is not None else "n/a"
    return (f'<div class="headline"><div><span class="big" style="color:{COL["TPU"]}">{f(t)}</span><br>'
            f'median TPU − CUDA lag (n = {t["n"]})</div><div><span class="big" style="color:{COL["Ascend"]}">{f(a)}</span><br>'
            f'median Ascend − CUDA lag (n = {a["n"]})</div></div>')


CSS = f"""
body{{font-family:{FONT};color:#1d1d1d;max-width:760px;margin:0 auto;padding:16px;line-height:1.45}}
h1{{font-size:1.5rem;margin:.2em 0}} h2{{font-size:1.1rem;margin-top:1.6em}}
.headline{{display:flex;gap:28px;flex-wrap:wrap;margin:12px 0}} .big{{font-size:2rem;font-weight:600}}
.asof{{color:#555;font-size:.85rem}} .legend{{font-size:.85rem;color:#444;margin:4px 0}}
table{{border-collapse:collapse;width:100%;font-size:.85rem}} th,td{{border-bottom:1px solid #e5e5e5;padding:4px 6px;text-align:left;vertical-align:top}}
td.ok{{color:#2e7d32}} td.none{{color:#888}} small{{color:#777}} .note{{font-size:.85rem;color:#444}} .muted{{color:#888}}
@media (max-width:520px){{.big{{font-size:1.5rem}} table{{font-size:.75rem}}}}
"""

METHOD = """<div class="note">
<p><b>Scope.</b> Measures first platform-specific support; models may run earlier via shared model code (vllm-ascend, ROCm/HIP, vLLM torch_xla TPU), which this method cannot detect. Upstream vLLM/SGLang (plus vllm-ascend, tpu-inference, sglang-jax) and, from 2026-11-07, the TorchTPU engines (vllm-torchtpu, sglang-torchtpu) and torch_tpu. In those three only commits not reachable from the upstream parent count, nothing is dated before 2026-10-20, and upstream sync commits are excluded. Other vendor forks, Docker images and untagged feature branches are excluded.</p>
<p><b>Event kinds (TPU).</b> Besides the first TPU-specific event (unchanged, so the frozen series stays comparable), two reviewer-labelled kinds have their own date and link: <i>runs</i> (the model loads and serves on TPU on main or a tagged release: an enabling PR, a supported-models doc entry, or a CI/validation pass) and <i>optimized</i> (model-specific TPU kernels or layers merged).</p>
<p><b>New releases</b> are detected by the first appearance of a new <code>architectures</code> class with weights (T0 on or after 2026-10-20), whatever the repo creation date.</p>
<p><b>Definitions.</b> Gap = support time − T0, in hours. Relative gap = platform gap − CUDA gap for the same release (does not depend on T0). Support time = merge of the first PR that enables the model for that platform, verified by a human reviewer; reused architectures: the PR that first enables the shared architecture counts. Dating rule: the earlier of (merge to main) or (the first tagged release containing the commit). T0 = max(HF repo creation, first weight commit); Kimi K2.5 uses its first public evidence (2026-01-27T06:31:35Z). Upper bound (hollow): an earlier model-specific fix or test shows the model ran on that platform before this date.</p>
<p><b>ROCm is excluded:</b> it mostly runs shared model code through HIP, and most hand-checked ROCm deciding events were wrong or only upper bounds.</p>
<p>Verified events only; new architectures only. Candidates are found automatically and verified by hand in this repo's issues.</p>
</div>"""


def reliability(rel):
    """'How reliable is this tracker?' from data/reliability.json (written by scripts/backtest.py export)."""
    if not rel:
        return '<p class="note">No backtest available.</p>'
    pct = lambda a, b: f"{100 * a / b:.1f}% <small>({a:,} / {b:,})</small>" if b else "n/a"
    rows = ""
    for p in ("CUDA", "TPU", "Ascend"):
        q = rel["platforms"][p]
        rows += (f"<tr><td>{p}</td><td>{q['exact']} / {q['verified']}</td><td>{q['later']}</td><td>{q['miss']}</td>"
                 f"<td>{pct(q['flagged_true'], q['flagged'])}</td><td>{pct(q['reviewer_view_true'], q['reviewer_view'])}</td>"
                 f"<td>{q['load_median']:g} / {q['load_max']}</td></tr>")
    return f"""<div class="note">
<p>Before going live, the candidate rule was run over {e(rel['window'])} on the 13 new-architecture releases and compared with the {sum(q['verified'] for q in rel['platforms'].values())} hand-verified events. Same code as the daily run; GitHub answered from local clones.</p>
<p><b>In-sample: rule tuned on these misses.</b> Four rule changes were proposed from the first backtest's misses; two were kept (see the rule log in the <a href="{REPO_URL}#rule-changes">README</a>). These recall figures are therefore optimistic; only future releases test the rule out of sample.</p>
</div>
<table><thead><tr><th>Platform</th><th>Exact PR flagged</th><th>Later PR instead</th><th>Missed</th><th>Precision, all flagged</th><th>Precision, reviewer view</th><th>Candidates per cell up to and including the verified PR (median / max)</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note"><b>Exact PR flagged:</b> the verified PR was a candidate. <b>Later PR instead:</b> it was not, but a later PR in the same cell was, so a reviewer would record a too-late date unless they look back. <b>Precision, all flagged:</b> share of all candidates in all cells that are the verified PR (most cells get many follow-up PRs after support lands). <b>Precision, reviewer view:</b> the same share counting only candidates a reviewer sees up to and including the verified PR, since review stops there. Full report: <a href="{REPO_URL}/blob/main/{e(rel['report'])}">{e(rel['report'])}</a>.</p>"""


def _d10(x):
    return x[:10] if x else ""


def tpu_authors_table(releases, events):
    """Verified TPU events with their author label (frozen first-platform-specific event, plus the two kinds)."""
    rel = {r["release_id"]: r for r in releases}
    rows = []
    for ev in sorted((x for x in events if x["platform"] == "TPU" and rel[x["release_id"]]["new_arch"]),
                     key=lambda x: rel[x["release_id"]]["t0_utc"]):
        r = rel[ev["release_id"]]
        kinds = ev.get("kinds") or {}
        cells = []
        for k in ("runs", "optimized"):
            kk = kinds.get(k) or {}
            cells.append(f'<a href="{e(kk["url"])}">{_d10(kk["event_at"])}</a>' if kk.get("status") == "verified" else "—")
        if ev["status"] == "verified":
            first = f'<a href="{e(ev["url"])}">{_d10(ev["event_at"])}</a> ({_days(ev.get("relative_gap_h"))} d)'
        else:
            first = '<span class="muted">none verified</span>'
        rows.append(f"<tr><td>{e(r['model'])}</td><td>{e(r['lab'])}</td><td>{first}</td>"
                    f"<td>{e(ev.get('author_label') or '—')}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
    return ('<table><thead><tr><th>Release</th><th>Lab</th><th>First TPU-specific (days behind CUDA)</th>'
            '<th>TPU author label</th><th>TPU runs</th><th>TPU optimized</th></tr></thead><tbody>' + "".join(rows) +
            '</tbody></table><p class="note">Author label: Google / model lab / Inferact / RadixArk / other / unknown, from '
            'commit email domain, public GitHub org, or a profile that states the employer only. Names and acknowledgments '
            'never set a label.</p>')


BASELINE_LABEL = "Baseline since SemiAnalysis\u2019s 2026-09-07 prediction"
BASELINE_NOTE = "author\u2019s checks, not reviewer-verified"


def baseline_table(path=None):
    """Fixed baseline from data/scorecard_v5c.csv (never recomputed): 11 scored new-architecture releases, three views."""
    path = path or os.path.join(ROOT, "data", "scorecard_v5c.csv")
    try:
        rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["order_by_T0"] != "\u2014"]
    except OSError:
        return ""
    st = "status_2026-11-28T02:18Z"
    def tally(sel):
        s = [r for r in rows if sel(r)]
        d = [r for r in s if r[st].startswith("decided")]
        return len(d), len(s), sum(1 for r in d if "YES" in r[st])
    views = [("Since the prediction", lambda r: r["in_view_since_prediction"] == "yes"),
             ("First five by T0", lambda r: r["in_first_five_by_T0"] == "yes"),
             ("Top-20 labs only", lambda r: r["in_top20_labs_view"] == "yes")]
    vs = "".join(f"<li>{e(n)}: {y} of {d} decided within 14 d ({n_ - d} undecided)</li>" for n, (d, n_, y) in ((n, tally(f)) for n, f in views))
    body = "".join(
        f"<tr><td>{e(r['release'])}<br><small>{e(r['lab'])} \u00b7 T0 {_d10(r['T0_utc'])}</small></td>"
        f"<td>{_d10(r['cuda_main_utc'])}</td><td>{e(r['tpu_first_in_window'])}</td>"
        f"<td>{e(r[st].split(' (')[0].split(' no TPU')[0])}</td></tr>" for r in rows)
    return (f'<h3>{BASELINE_LABEL} (as of 2026-11-28)</h3><p class="note"><b>{BASELINE_NOTE[0].upper() + BASELINE_NOTE[1:]}.</b> Fixed table, '
            f'status as of 2026-11-28T02:18Z; new architectures only.</p><ul class="note">{vs}</ul>'
            '<table><thead><tr><th>Release</th><th>CUDA on main</th><th>First TPU in window</th><th>Status</th></tr></thead>'
            f'<tbody>{body}</tbody></table>')


def scorecard_view(card):
    if not card:
        return "<p>No scorecard.</p>"
    if not card.get("started", True):
        return (f'<p class="note"><b>Forward test:</b> \u201c{e(card["prediction"])}.\u201d <b>Starts on publication.</b> '
                'Nothing is counted until then.</p>' + baseline_table())

    def c(x):
        if x["state"] == "verified":
            return f'<a href="{e(x["url"])}">{_d10(x["date"])}</a>'
        if x["state"] == "provisional":
            return f'<a href="{e(x["url"])}">{_d10(x["date"])}</a>*'
        return '<span class="muted">none</span>'
    rows = []
    for x in card["rows"]:
        w = x["within_window"] + ("" if x["decided"] else ("*" if x["provisional"] else ""))
        note = f'<br><small>{e(x["arch_note"])}</small>' if x.get("arch_note") else ""
        rows.append(f"<tr><td>{e(x['model'])}<br><small>{e(x['lab'])} · T0 {_d10(x['t0_utc'])}</small>{note}</td>"
                    f"<td>{c(x['cuda'])}</td><td>{c(x['tpu_runs'])}</td><td>{c(x['tpu_optimized'])}</td>"
                    f"<td>{c(x['ascend'])}</td><td>{e(x['tpu_author_label'])}</td><td>{e(w)}</td></tr>")
    st = {"open": "open", "held": "held", "broken": "broken"}[card["prediction_status"]]
    head = (f'<p class="note"><b>Prediction:</b> “{e(card["prediction"])}.” Counted so far: {card["counted"]} of 5; decided '
            f'{card["decided"]}; within {card["window_days"]} days (decided): {card["within_decided"]}; provisional within: '
            f'{card["within_provisional"]}. Status: <b>{st}</b>.</p>')
    return (head + '<table><thead><tr><th>Release (non-Google, new architecture, since ' + e(_d10(card["since"])) +
            ')</th><th>CUDA</th><th>TPU runs</th><th>TPU optimized</th><th>Ascend</th><th>TPU author</th>'
            f'<th>TPU within {card["window_days"]} d of CUDA</th></tr></thead><tbody>' + "".join(rows) +
            f'</tbody></table><p class="note">{e(card["note"])} “Within” uses the first TPU-specific event (frozen '
            'definition).</p>' + baseline_table())


def chart_coverage(cov, width=720):
    """Weekly demand-weighted coverage, TPU and Ascend lines on a time axis (lines break across gaps in the archived
    data, which are shaded), TorchTPU launch marker, per-week hover tooltips."""
    if not cov or not cov.get("weeks"):
        return "<p>No coverage index yet.</p>"
    W = cov["weeks"]
    ts = [datetime.strptime(w["week"], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() for w in W]
    left, right, top, bottom, h = 46, 96, 16, 40, 300
    t0, t1 = ts[0], ts[-1]
    x = lambda t: left + (t - t0) / max(t1 - t0, 1) * (width - left - right)
    y = lambda v: top + (1 - v) * (h - top - bottom)
    s = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="Share of open-model token demand '
         f'servable on TPU and Ascend, weekly" style="font-family:{FONT};font-size:12px">']
    for v in (0, .25, .5, .75, 1):
        s.append(f'<line x1="{left}" y1="{y(v):.1f}" x2="{width - right}" y2="{y(v):.1f}" stroke="#eee"/>'
                 f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#555">{int(v * 100)}%</text>')
    m = datetime.fromtimestamp(t0, timezone.utc).replace(day=1)
    while m.timestamp() <= t1:
        if m.timestamp() >= t0 and m.month in (1, 4, 7, 10):
            s.append(f'<text x="{x(m.timestamp()):.1f}" y="{h - bottom + 16}" text-anchor="middle" fill="#555">{m:%b %Y}</text>')
        m = datetime(m.year + (m.month // 12), m.month % 12 + 1, 1, tzinfo=timezone.utc)
    segs, cur, gaps = [], [0], []
    for i in range(1, len(W)):
        if ts[i] - ts[i - 1] > 14 * 86400:
            segs.append(cur)
            cur = []
            gx0, gx1 = x(ts[i - 1]), x(ts[i])
            s.append(f'<rect x="{gx0:.1f}" y="{top}" width="{gx1 - gx0:.1f}" height="{h - top - bottom}" fill="#f4f4f4"/>')
            gaps.append((gx0, gx1))
        cur.append(i)
    segs.append(cur)
    if gaps:  # one label over the span of adjacent gaps
        g0, g1 = gaps[0][0], max(b for _, b in gaps if _ - gaps[0][1] < 150 or _ == gaps[0][0])
        s.append(f'<text x="{(g0 + g1) / 2:.1f}" y="{h - bottom - 6}" text-anchor="middle" fill="#777">gap in archived rankings</text>')
    mk = cov.get("launch_marker")
    if mk:
        mt = datetime.strptime(mk, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
        if t0 <= mt <= t1:
            s.append(f'<line x1="{x(mt):.1f}" y1="{top}" x2="{x(mt):.1f}" y2="{h - bottom}" stroke="#777" stroke-dasharray="4,3"/>'
                     f'<text x="{x(mt) - 4:.1f}" y="{top + 10}" text-anchor="end" fill="#444">TorchTPU launch ({e(mk)})</text>')
    for key, plat in (("tpu", "TPU"), ("ascend", "Ascend")):
        for seg in segs:
            pts = [(x(ts[i]), y(W[i][key])) for i in seg if W[i].get(key) is not None]
            if len(pts) == 1:
                s.append(f'<circle cx="{pts[0][0]:.1f}" cy="{pts[0][1]:.1f}" r="4" fill="{COL[plat]}"/>')
            elif pts:
                s.append(f'<polyline fill="none" stroke="{COL[plat]}" stroke-width="2" points="' +
                         " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        s.append(f'<text x="{x(t1) + 6:.1f}" y="{y(W[-1][key]) + 4:.1f}" fill="#222">{plat} {W[-1][key] * 100:.0f}%</text>')
    for i, wk in enumerate(W):  # hover targets
        lo = x((ts[i - 1] + ts[i]) / 2) if i and ts[i] - ts[i - 1] <= 14 * 86400 else x(ts[i]) - 6
        hi = x((ts[i] + ts[i + 1]) / 2) if i + 1 < len(W) and ts[i + 1] - ts[i] <= 14 * 86400 else x(ts[i]) + 6
        tip = (f'Week ending {wk["week"]}: TPU {wk["tpu"] * 100:.1f}%, Ascend {wk["ascend"] * 100:.1f}% of mapped open-weight '
               f'tokens in the top {wk.get("top_n")}; TPU without TorchTPU engines {(wk.get("tpu_without_torchtpu") or 0) * 100:.1f}%')
        s.append(f'<rect x="{lo:.1f}" y="{top}" width="{max(hi - lo, 2):.1f}" height="{h - top - bottom}" fill="transparent">'
                 f'<title>{e(tip)}</title></rect>')
    s.append("</svg>")
    legend = (f'<div class="legend"><span style="color:{COL["TPU"]}">━</span> TPU &nbsp; '
              f'<span style="color:{COL["Ascend"]}">━</span> Ascend &nbsp; dashed = TorchTPU launch &nbsp; top-20 basis</div>')
    cav = "".join(f"<li>{e(c)}</li>" for c in cov.get("caveats", []))
    lastw = W[-1]
    sub = (f'<p class="note">Latest week (ending {e(lastw["week"])}): TPU {lastw["tpu"] * 100:.1f}% (without the TorchTPU '
           f'engines {(lastw.get("tpu_without_torchtpu") or 0) * 100:.1f}%; excluding Google models '
           f'{(lastw.get("tpu_ex_google") or 0) * 100:.1f}%; Chinese-lab models {(lastw.get("tpu_chinese") or 0) * 100:.1f}%), '
           f'Ascend {lastw["ascend"] * 100:.1f}%. Data: <a href="data/coverage_index.csv">coverage_index.csv</a>.</p>')
    return legend + "".join(s) + sub + f'<ul class="note">{cav}</ul>'


def build(releases, events, summary, now=None, scorecard=None, coverage=None):
    now = now or datetime.now(timezone.utc)
    os.makedirs(DOCS, exist_ok=True)
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    write_data_files(releases, events, summary, scorecard)
    asof = f'<p class="asof">As of {e(summary["last_updated"])} UTC · verified events only · new architectures</p>'
    c1, c2 = chart_relative(releases, events), chart_tpu_trend(releases, events, summary)
    tbl, pend = status_table(releases, events, now), pending_list(releases, events)
    index = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TPU / Ascend support tracker</title><style>{CSS}</style></head><body>
<h1>How long do new open models wait for TPU and Ascend support?</h1>{asof}
{headline(summary)}
<h2>Days behind CUDA, per release</h2><p class="note">Oldest release at top. One dot per platform.</p>{c1}
<h2>Days to first TPU-specific support, by release date</h2>{c2}
<h2>Open releases</h2>{tbl}
<h2>TPU events and authors</h2>{tpu_authors_table(releases, events)}
<h2>Scorecard: forward test (non-Google new architectures{(" since " + e(_d10(scorecard["since"]))) if (scorecard or {}).get("since") else ", starts on publication"})</h2>{scorecard_view(scorecard)}
<h2>Demand-weighted coverage</h2><p class="note">Share of open-weight OpenRouter token demand (top 50, mapped models) whose architecture a TPU or Ascend engine could run upstream that week.</p>{chart_coverage(coverage)}
<h2>Pending candidates</h2>{pend}
<h2>Method</h2>{METHOD}
<h2>How reliable is this tracker?</h2>{reliability(store.load("reliability", None))}
<p class="note">Data: <a href="data/events.csv">events.csv</a> · <a href="data/releases.csv">releases.csv</a> ·
<a href="data/summary.json">summary.json</a> · <a href="data/snapshots/">snapshots</a> · <a href="{REPO_URL}">source</a> ·
<a href="embed.html">embed</a></p>
</body></html>"""
    embed = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TPU / Ascend support tracker (embed)</title><style>{CSS} body{{padding:8px}} section{{margin-bottom:14px}}</style></head><body>
<section data-view="headline">{headline(summary)}</section>
<section data-view="chart1"><h2>Days behind CUDA, per release</h2>{c1}</section>
<section data-view="chart2"><h2>Days to first TPU-specific support</h2>{c2}</section>
<section data-view="table"><h2>Open releases</h2>{tbl}</section>
<section data-view="authors"><h2>TPU events and authors</h2>{tpu_authors_table(releases, events)}</section>
<section data-view="scorecard"><h2>Scorecard</h2>{scorecard_view(scorecard)}</section>
<section data-view="coverage"><h2>Share of open-model token demand servable on TPU / Ascend</h2>{chart_coverage(coverage)}</section>
<section data-view="always">{asof}<p class="note">Source: <a href="{REPO_URL}" target="_blank" rel="noopener">tpu-support-tracker</a></p></section>
<script>
(function(){{var v=new URLSearchParams(location.search).get('view');
if(!v)return;document.querySelectorAll('section[data-view]').forEach(function(s){{
var k=s.getAttribute('data-view');if(k!==v&&k!=='always')s.style.display='none';}});}})();
</script></body></html>"""
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(index)
    with open(os.path.join(DOCS, "embed.html"), "w", encoding="utf-8") as f:
        f.write(embed)
    # snapshot index for the directory link
    snaps = sorted(os.listdir(os.path.join(DOCS, "data", "snapshots")))
    with open(os.path.join(DOCS, "data", "snapshots", "index.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>snapshots</title><ul>" +
                "".join(f'<li><a href="{s}">{s}</a></li>' for s in snaps if s.endswith(".json")) + "</ul>")
