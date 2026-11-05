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
                 "relative_gap_days", "upper_bound", "issue"]
RELEASE_COLUMNS = ["release_id", "model", "lab", "hf_repo", "architecture", "new_arch", "t0_utc", "t0_note",
                   "first_seen_by_tracker", "source"]


def e(s):
    return html.escape("" if s is None else str(s))


def _days(h):
    return None if h is None else round(h / 24, 1)


# ---------------------------------------------------------------- data files
def write_data_files(releases, events, summary):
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
                            upper_bound=ev["upper_bound"], issue=ev["issue"] or ""))
    with open(os.path.join(d, "releases.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RELEASE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in releases:
            w.writerow(r)
    with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
        f.write("\n")
    sd = os.path.join(d, "snapshots")
    os.makedirs(sd, exist_ok=True)
    if os.path.isdir(SNAP):
        for fn in os.listdir(SNAP):
            shutil.copyfile(os.path.join(SNAP, fn), os.path.join(sd, fn))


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
td.ok{{color:#2e7d32}} td.none{{color:#888}} small{{color:#777}} .note{{font-size:.85rem;color:#444}}
@media (max-width:520px){{.big{{font-size:1.5rem}} table{{font-size:.75rem}}}}
"""

METHOD = """<div class="note">
<p><b>Scope.</b> Measures first platform-specific support; models may run earlier via shared model code (vllm-ascend, ROCm/HIP, vLLM torch_xla TPU), which this method cannot detect. Upstream vLLM/SGLang only (plus vllm-ascend, tpu-inference, sglang-jax). Vendor forks, Docker images and untagged feature branches are excluded.</p>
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


def build(releases, events, summary, now=None):
    now = now or datetime.now(timezone.utc)
    os.makedirs(DOCS, exist_ok=True)
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    write_data_files(releases, events, summary)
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
