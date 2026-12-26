"""Static site (docs/): index.html, embed.html, stable data files.
Matches the aadhavrajesh.com house style (IBM Plex Sans, TPU orange #d4621a, Ascend blue #1c5ea8,
Plotly coverage chart, clean status chips, zero internal pipeline clutter, zero em dashes).
"""
import csv
import html
import json
import os
import shutil
from datetime import datetime, timezone

from . import store
from .store import ROOT, SNAP

DOCS = os.path.join(ROOT, "docs")
REPO_URL = "https://github.com/aadhavr/tpu-support-tracker"
BLOG_URL = "https://www.aadhavrajesh.com"
COL = {"TPU": "#d4621a", "Ascend": "#1c5ea8", "CUDA": "#334155"}
FONT = "'IBM Plex Sans', 'Helvetica Neue', Helvetica, Arial, system-ui, sans-serif"

EVENT_COLUMNS = [
    "release_id", "model", "lab", "hf_repo", "architecture", "new_arch", "t0_utc", "platform", "status",
    "event_url", "event_repo", "event_at", "dating_basis", "verified_by", "gap_h", "gap_days",
    "relative_gap_h", "relative_gap_days", "upper_bound", "issue", "author_label", "note",
]
SCORECARD_COLUMNS = [
    "release_id", "model", "lab", "t0_utc", "architecture", "cuda_state", "cuda_at", "cuda_url",
    "tpu_state", "tpu_at", "tpu_url", "ascend_state", "ascend_at", "ascend_url",
    "tpu_author_label", "within_window", "decided", "arch_note",
]
RELEASE_COLUMNS = [
    "release_id", "model", "lab", "hf_repo", "architecture", "new_arch", "t0_utc", "t0_note",
    "first_seen_by_tracker", "source",
]


def e(s):
    return html.escape("" if s is None else str(s))


def _days(h):
    return None if h is None else round(h / 24.0, 1)


def _d10(x):
    return x[:10] if x else ""


# ---------------------------------------------------------------- data files
def write_data_files(releases, events, summary, scorecard=None):
    d = os.path.join(DOCS, "data")
    os.makedirs(d, exist_ok=True)
    rel = {r["release_id"]: r for r in releases}
    with open(os.path.join(d, "events.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS)
        w.writeheader()
        for ev in events:
            r = rel[ev["release_id"]]
            w.writerow(dict(
                release_id=r["release_id"], model=r["model"], lab=r["lab"], hf_repo=r["hf_repo"],
                architecture=r["architecture"], new_arch=r["new_arch"], t0_utc=r["t0_utc"],
                platform=ev["platform"], status=ev["status"], event_url=ev.get("url") or "",
                event_repo=ev.get("repo") or "", event_at=ev.get("event_at") or "",
                dating_basis=ev.get("dating_basis") or "", verified_by=ev.get("verified_by") or "",
                gap_h="" if ev.get("gap_h") is None else ev["gap_h"],
                gap_days="" if ev.get("gap_h") is None else _days(ev["gap_h"]),
                relative_gap_h="" if ev.get("relative_gap_h") is None else ev["relative_gap_h"],
                relative_gap_days="" if ev.get("relative_gap_h") is None else _days(ev["relative_gap_h"]),
                upper_bound=ev.get("upper_bound", False), issue=ev.get("issue") or "",
                author_label=ev.get("author_label") or "", note=ev.get("note") or "",
            ))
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
    for fname in ("coverage_index.json", "coverage_index.csv", "scorecard_v7.csv", "coverage_v5b.csv"):
        src = os.path.join(store.DATA, fname)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(d, fname))
    sd = os.path.join(d, "snapshots")
    if os.path.isdir(SNAP):
        shutil.copytree(SNAP, sd, dirs_exist_ok=True)


# ---------------------------------------------------------------- scorecard (v7)
def _load_v7_scorecard_rows():
    path = os.path.join(store.DATA, "scorecard_v7.csv")
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path, encoding="utf-8")))


def _status_chip(label, kind):
    return f'<span class="chip chip-{kind}">{e(label)}</span>'


def _format_tpu_cell(r):
    raw = r.get("tpu_first_in_window", "")
    if "sglang-torchtpu#2779" in raw:
        return '<a href="https://github.com/sgl-project/sglang-torchtpu/pull/2779" target="_blank" rel="noopener">2026-12-15</a> (+10.8 d)'
    if "sglang-torchtpu#2674" in raw:
        return '<a href="https://github.com/sgl-project/sglang-torchtpu/pull/2674" target="_blank" rel="noopener">2026-12-08</a> (+20.1 d, late)'
    if "sglang-torchtpu#1943" in raw:
        return '<a href="https://github.com/sgl-project/sglang-torchtpu/pull/1943" target="_blank" rel="noopener">2026-11-05</a> (+8.5 h)'
    if "vllm-torchtpu#4178" in raw:
        return '<a href="https://github.com/vllm-project/vllm-torchtpu/pull/4178" target="_blank" rel="noopener">2026-12-05</a> (+12.9 h)'
    return '<span class="muted">None on main</span>'


def _scorecard_stats_and_table():
    rows = _load_v7_scorecard_rows()
    post_new = [r for r in rows if r["in_view4_T0_ge_1020"] == "yes"]
    glm54 = [r for r in rows if r["release"] == "GLM-5.4"]
    reused = [r for r in rows if r["release"] in ("Kimi K3.1", "Qwen4-35B-A3B")]

    decided = [r for r in post_new if r["decided"] == "decided"]
    hits = [r for r in decided if r["result_14d"].startswith("YES")]
    pending = [r for r in post_new if r["decided"] != "decided"] + glm54

    # Alternative view counts for note
    v1_dec = [r for r in rows if r["in_view1_since_prediction"] == "yes" and r["decided"] == "decided"]
    v1_hits = [r for r in v1_dec if r["result_14d"].startswith("YES")]

    status_line = (
        f'<b>Post-TorchTPU scorecard (T0 &ge; Oct 20, non-Google new architectures):</b> '
        f'<b>{len(hits)} of {len(decided)}</b> decided within 14 days of CUDA '
        f'(Amazon Ergo, Google-authored); {len(pending)} pending (Mistral 5, GLM-5.4).'
    )

    display_rows = list(reversed(post_new + glm54)) + reused
    tbody = []
    for r in display_rows:
        rel_name = r["release"]
        lab = r["lab"]
        t0 = _d10(r["T0_utc"])
        cuda_raw = r["cuda_main_utc"]
        cuda_disp = _d10(cuda_raw) if cuda_raw and cuda_raw[0].isdigit() else '<span class="muted">Pending</span>'
        tpu_disp = _format_tpu_cell(r)
        auth = r.get("tpu_author_label") or ""
        if "Google" in auth:
            auth_disp = "<b>Google</b>"
        elif "Carnegie Mellon" in auth:
            auth_disp = "Other (CMU)"
        elif auth:
            auth_disp = e(auth.capitalize())
        else:
            auth_disp = '<span class="muted">-</span>'

        if rel_name in ("Kimi K3.1", "Qwen4-35B-A3B"):
            chip = _status_chip("Reused", "reused")
            sub = f"{e(lab)} &middot; T0 {t0} &middot; reused arch"
        elif r["decided"] == "decided" and r["result_14d"].startswith("YES"):
            chip = _status_chip("Hit (\u226414d)", "hit")
            sub = f"{e(lab)} &middot; T0 {t0}"
        elif r["decided"] == "decided":
            chip = _status_chip("Miss", "miss")
            sub = f"{e(lab)} &middot; T0 {t0}"
        else:
            chip = _status_chip("Pending", "pending")
            win = _d10(r["window_14d_ends_utc"])
            sub = f"{e(lab)} &middot; T0 {t0}" + (f" &middot; window ends {win}" if win else " &middot; CUDA open")

        tbody.append(
            f"<tr><td><b>{e(rel_name)}</b><br><small>{sub}</small></td>"
            f"<td>{cuda_disp}</td><td>{tpu_disp}</td><td>{auth_disp}</td><td>{chip}</td></tr>"
        )

    alt_note = (
        f'<p class="note">Alternative views: <b>{len(hits) + len(reused)} of {len(decided) + len(reused)}</b> '
        f'including reused-architecture follow-ups (Kimi K3.1, Qwen4, authors unattributed); '
        f'<b>{len(v1_hits)} of {len(v1_dec)}</b> since SemiAnalysis\'s Sept 2026 prediction '
        f'(adds Muse Spark Open launch model).</p>'
    )
    table_html = (
        '<table><thead><tr><th>Release</th><th>CUDA on main</th><th>First TPU on main</th>'
        '<th>TPU author</th><th>14d status</th></tr></thead><tbody>'
        + "".join(tbody) + "</tbody></table>" + alt_note
    )
    return {
        "n_hits": len(hits),
        "n_decided": len(decided),
        "n_pending": len(pending),
        "status_line": status_line,
        "table_html": table_html,
    }


def scorecard_view(card, embed_mode=False):
    sc = _scorecard_stats_and_table()
    fwd = ""
    if card and not card.get("started", True):
        fwd = ' <span class="muted">(Live 5-release forward clock starts on post publication.)</span>'
    elif card and card.get("started"):
        fwd = f' <b>Forward test since {_d10(card["since"])}:</b> {card["within_decided"]} of {card["decided"]} decided within 14d.'
    return f'<p class="status-line">{sc["status_line"]}{fwd}</p>' + sc["table_html"]


def baseline_table(path=None):
    return _scorecard_stats_and_table()["table_html"]


# ---------------------------------------------------------------- Plotly coverage chart
def plotly_coverage_div(cov):
    if not cov or not cov.get("weeks"):
        return "<p>No coverage index available.</p>"
    # Load full coverage_v5b.csv so gap rows remain explicit nulls for Plotly connectgaps: false
    csv_path = os.path.join(store.DATA, "coverage_v5b.csv")
    series = {"TPU": [], "Ascend": []}
    if os.path.exists(csv_path):
        for r in csv.DictReader(open(csv_path, encoding="utf-8")):
            if r["variant"] != "all" or r["platform"] not in series:
                continue
            dstr = r["week_end"] or r["week"]
            val = round(float(r["index"]) * 100.0, 1) if r["index"] else None
            lo = round(float(r["index_low"]) * 100.0, 1) if r["index_low"] else None
            hi = round(float(r["index_high"]) * 100.0, 1) if r["index_high"] else None
            series[r["platform"]].append((dstr, val, lo, hi))
        for k in series:
            series[k].sort(key=lambda x: x[0])
    else:
        for w in cov["weeks"]:
            series["TPU"].append((w["week"], round(w["tpu"] * 100, 1), round(w["tpu_low"] * 100, 1), round(w["tpu_high"] * 100, 1)))
            series["Ascend"].append((w["week"], round(w["ascend"] * 100, 1), round(w["ascend_low"] * 100, 1), round(w["ascend_high"] * 100, 1)))

    tpu_x = [x[0] for x in series["TPU"]]
    tpu_y = [x[1] for x in series["TPU"]]
    asc_x = [x[0] for x in series["Ascend"]]
    asc_y = [x[1] for x in series["Ascend"]]
    post_tpu = [x for x in series["TPU"] if x[0] >= "2026-08-22" and x[1] is not None]

    data = [
        {"type": "scatter", "mode": "lines", "x": [x[0] for x in post_tpu], "y": [x[3] for x in post_tpu],
         "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False, "legendgroup": "bounds"},
        {"type": "scatter", "mode": "lines", "x": [x[0] for x in post_tpu], "y": [x[2] for x in post_tpu],
         "line": {"width": 0}, "fill": "tonexty", "fillcolor": "rgba(212,98,26,0.14)",
         "hoverinfo": "skip", "name": "TPU missing-model bounds (click to toggle)", "legendgroup": "bounds"},
        {"type": "scatter", "mode": "lines", "x": asc_x, "y": asc_y, "name": "Huawei Ascend",
         "line": {"color": COL["Ascend"], "width": 2.4}, "hovertemplate": "%{y:.1f}%<extra>Ascend</extra>", "connectgaps": False},
        {"type": "scatter", "mode": "lines", "x": tpu_x, "y": tpu_y, "name": "Google TPU",
         "line": {"color": COL["TPU"], "width": 3.0}, "hovertemplate": "%{y:.1f}%<extra>TPU</extra>", "connectgaps": False},
    ]
    layout = {
        "font": {"family": FONT, "size": 12.5, "color": "#111827"},
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 52, "r": 36, "t": 16, "b": 78},
        "hovermode": "x unified",
        "xaxis": {"showgrid": False, "tickformat": "%b '%y", "hoverformat": "Week ending %b %d, %Y", "range": ["2025-09-25", "2027-02-05"]},
        "yaxis": {"title": {"text": "Share of top-20 open-model tokens", "font": {"size": 11.5}}, "range": [0, 110], "ticksuffix": "%", "gridcolor": "#e2e8f0"},
        "legend": {"orientation": "h", "y": -0.18, "x": 0, "font": {"size": 11.5}},
        "shapes": [{"type": "line", "xref": "x", "yref": "paper", "x0": "2026-10-20", "x1": "2026-10-20", "y0": 0, "y1": 1, "line": {"color": "#64748b", "width": 1.3, "dash": "dash"}}],
        "annotations": [
            {"x": "2026-10-16", "y": 58, "xref": "x", "yref": "y", "text": "<b>TorchTPU<br>Oct 20</b>", "showarrow": False, "xanchor": "right", "font": {"size": 11, "color": "#4b5563"}},
            {"x": "2026-07-15", "y": 48, "xref": "x", "yref": "y", "text": "<i>13-week<br>archive gap</i>", "showarrow": False, "font": {"size": 11, "color": "#94a3b8"}},
            {"x": "2026-11-11", "y": 25.3, "ax": -52, "ay": 26, "text": "<b>Nov 11: 25.3%</b>", "showarrow": True, "arrowhead": 2, "arrowcolor": COL["TPU"], "font": {"size": 11, "color": COL["TPU"]}},
            {"x": "2026-11-21", "y": 87.0, "ax": 52, "ay": -34, "text": "<b>DeepSeek V4.1<br>port -> 87.0%</b>", "showarrow": True, "arrowhead": 2, "arrowcolor": COL["TPU"], "font": {"size": 10.5, "color": COL["TPU"]}, "bgcolor": "rgba(255,255,255,0.85)"},
            {"x": "2026-11-24", "y": 77.3, "ax": 58, "ay": 26, "text": "<b>Both 77.3%</b><br>(Hy4-flash surge)", "showarrow": True, "arrowhead": 2, "arrowcolor": "#111827", "font": {"size": 10.5, "color": "#111827"}, "bgcolor": "rgba(255,255,255,0.85)"},
        ],
    }
    return (
        '<div id="cov-chart" style="width:100%;height:390px"></div>'
        f'<script>Plotly.newPlot("cov-chart",{json.dumps(data)},{json.dumps(layout)},{{responsive:true,displayModeBar:false}});</script>'
        '<p class="note">Latest week (Nov 24, 2026): TPU <b>77.3%</b> [70.2%, 79.4%], Ascend <b>77.3%</b>. '
        '13-week May to August archive gap left uninterpolated. Data: <a href="data/coverage_index.csv">coverage_index.csv</a>.</p>'
    )


# ---------------------------------------------------------------- recent TPU merges + baseline chart
def recent_tpu_merges_table(releases, events):
    rel = {r["release_id"]: r for r in releases}
    verified_tpu = [
        ev for ev in events
        if ev["platform"] == "TPU" and ev["status"] == "verified" and ev.get("event_at")
    ]
    verified_tpu.sort(key=lambda ev: ev["event_at"], reverse=True)
    rows = []
    for ev in verified_tpu:
        r = rel[ev["release_id"]]
        tag = "" if r["new_arch"] else ' <span class="chip chip-reused">reused</span>'
        lag_h = ev.get("relative_gap_h")
        if lag_h is None:
            lag_s = "-"
        elif abs(lag_h) < 48:
            lag_s = f"+{lag_h:.1f} h" if lag_h >= 0 else f"{lag_h:.1f} h"
        else:
            lag_s = f"+{lag_h / 24.0:.1f} d"
        url = ev.get("url") or "#"
        date_link = f'<a href="{e(url)}" target="_blank" rel="noopener">{_d10(ev["event_at"])}</a>'
        auth = ev.get("author_label") or "unattributed"
        auth_html = f"<b>{e(auth)}</b>" if "Google" in auth else e(auth)
        rows.append(
            f"<tr><td><b>{e(r['model'])}</b>{tag}<br><small>{e(r['lab'])}</small></td>"
            f"<td>{date_link}</td><td>{lag_s}</td><td>{auth_html}</td></tr>"
        )
    return (
        '<table><thead><tr><th>Model</th><th>First TPU merge</th><th>Lag vs. CUDA</th><th>TPU author</th></tr></thead>'
        '<tbody>' + "".join(rows) + '</tbody></table>'
        '<p class="note">Verified upstream merges only (sorted newest first). Author labels use commit email domains, '
        'public GitHub orgs, or explicit profile employers.</p>'
    )


def chart_relative_baseline(releases, events, width=720):
    rows = []
    for r in sorted((r for r in releases if r["new_arch"] and r["release_id"].startswith("R")), key=lambda r: r["t0_utc"]):
        pts = [ev for ev in events if ev["release_id"] == r["release_id"] and ev["platform"] in ("TPU", "Ascend")
               and ev["status"] == "verified" and ev.get("relative_gap_h") is not None]
        if pts:
            rows.append((r, pts))
    if not rows:
        return ""
    vals = [_days(p["relative_gap_h"]) for _, ps in rows for p in ps]
    lo, hi = min(0, min(vals)), (int(max(vals) / 50) + 1) * 50
    left, right, top, rowh = 148, 20, 26, 24
    h = top + rowh * len(rows) + 38
    x = lambda v: left + (v - lo) / (hi - lo) * (width - left - right)
    s = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="Baseline days behind CUDA" '
         f'style="font-family:{FONT};font-size:12px">']
    for t in range(int(lo // 50) * 50, hi + 1, 50):
        if t < lo:
            continue
        s.append(f'<line x1="{x(t):.1f}" y1="{top - 8}" x2="{x(t):.1f}" y2="{h - 32}" stroke="#e2e8f0"/>'
                 f'<text x="{x(t):.1f}" y="{h - 18}" text-anchor="middle" fill="#64748b">{t}</text>')
    s.append(f'<line x1="{x(0):.1f}" y1="{top - 8}" x2="{x(0):.1f}" y2="{h - 32}" stroke="#64748b"/>')
    s.append(f'<text x="{(left + width - right) / 2:.0f}" y="{h - 3}" text-anchor="middle" fill="#4b5563">'
             'Days behind CUDA (platform gap - CUDA gap)</text>')
    for i, (r, ps) in enumerate(rows):
        y = top + i * rowh + rowh / 2
        s.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#111827">{e(r["model"])}</text>')
        s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#f1f5f9"/>')
        for p in ps:
            v = _days(p["relative_gap_h"])
            c = COL[p["platform"]]
            fill = "white" if p.get("upper_bound") else c
            tip = f'{r["model"]} {p["platform"]}: {v} d behind CUDA' + (" (upper bound)" if p.get("upper_bound") else "")
            s.append(f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="5.2" fill="{fill}" stroke="{c}" stroke-width="2">'
                     f'<title>{e(tip)}</title></circle>')
    s.append("</svg>")
    legend = (f'<div class="legend"><span style="color:{COL["TPU"]}">&#9679;</span> TPU &nbsp;&nbsp; '
              f'<span style="color:{COL["Ascend"]}">&#9679;</span> Ascend &nbsp;&nbsp; &#9675; hollow = upper bound</div>')
    return legend + "".join(s)


def reliability(rel):
    if not rel:
        return ""
    pct = lambda a, b: f"{100 * a / b:.1f}% <small>({a:,}/{b:,})</small>" if b else "n/a"
    rows = ""
    for p in ("CUDA", "TPU", "Ascend"):
        q = rel["platforms"][p]
        rows += (f"<tr><td>{p}</td><td>{q['exact']} / {q['verified']}</td><td>{q['later']}</td><td>{q['miss']}</td>"
                 f"<td>{pct(q['reviewer_view_true'], q['reviewer_view'])}</td><td>{q['load_median']:g} / {q['load_max']}</td></tr>")
    return (
        '<table><thead><tr><th>Platform</th><th>Exact PR flagged</th><th>Later PR</th><th>Missed</th>'
        '<th>Reviewer precision</th><th>Candidates / cell (med / max)</th></tr></thead><tbody>' + rows + '</tbody></table>'
        f'<p class="note">In-sample backtest over {e(rel["window"])} (13 baseline new-architecture releases). '
        f'Full report: <a href="{REPO_URL}/blob/main/{e(rel["report"])}" target="_blank" rel="noopener">{e(rel["report"])}</a>.</p>'
    )


CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,600;0,700;1,400&display=swap');
*{{box-sizing:border-box}}
body{{font-family:{FONT};color:#111827;background:#ffffff;max-width:820px;margin:0 auto;padding:24px 18px 40px;line-height:1.5}}
a{{color:#1c5ea8;text-decoration:none}} a:hover{{text-decoration:underline}}
h1{{font-size:1.75rem;font-weight:700;margin:0 0 6px;letter-spacing:-0.015em}}
h2{{font-size:1.15rem;font-weight:700;margin:28px 0 8px;border-bottom:1px solid #e2e8f0;padding-bottom:6px}}
.sub{{color:#4b5563;font-size:.95rem;margin:0 0 6px}}
.meta{{color:#64748b;font-size:.82rem;margin:0 0 18px}}
.tiles{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:14px 0 22px}}
.tile{{border:1px solid #e2e8f0;border-radius:6px;padding:12px 14px;background:#f8fafc}}
.tile-k{{font-size:.76rem;text-transform:uppercase;letter-spacing:.04em;color:#64748b;font-weight:600}}
.tile-v{{font-size:1.45rem;font-weight:700;margin:4px 0 2px;color:#111827}}
.tile-s{{font-size:.80rem;color:#4b5563;line-height:1.35}}
.status-line{{font-size:.88rem;color:#334155;margin:0 0 10px}}
table{{border-collapse:collapse;width:100%;font-size:.86rem;margin:8px 0 10px}}
th{{font-weight:600;color:#4b5563;border-bottom:1.5px solid #cbd5e1;padding:6px 8px;text-align:left}}
td{{border-bottom:1px solid #e2e8f0;padding:7px 8px;text-align:left;vertical-align:top}}
small{{color:#64748b;font-size:.78rem}} .note{{font-size:.82rem;color:#4b5563;margin:8px 0}} .muted{{color:#94a3b8}}
.chip{{display:inline-block;padding:2px 7px;border-radius:10px;font-size:.74rem;font-weight:600;white-space:nowrap}}
.chip-hit{{background:#fff7ed;color:#c2410c;border:1px solid #fdba74}}
.chip-miss{{background:#f1f5f9;color:#475569;border:1px solid #cbd5e1}}
.chip-pending{{background:#eff6ff;color:#1c5ea8;border:1px solid #bfdbfe}}
.chip-reused{{background:#f8fafc;color:#64748b;border:1px solid #e2e8f0}}
details{{border:1px solid #e2e8f0;border-radius:6px;padding:10px 14px;margin:14px 0;background:#ffffff}}
summary{{cursor:pointer;font-weight:600;font-size:.95rem;color:#111827}}
.legend{{font-size:.82rem;color:#4b5563;margin:8px 0 4px}}
.footer{{margin-top:28px;padding-top:14px;border-top:1px solid #e2e8f0;font-size:.82rem;color:#64748b}}
@media (max-width:640px){{.tiles{{grid-template-columns:1fr}} body{{padding:16px 12px}} table{{font-size:.78rem}} th,td{{padding:5px 4px}}}}
"""


def build(releases, events, summary, now=None, scorecard=None, coverage=None):
    now = now or datetime.now(timezone.utc)
    os.makedirs(DOCS, exist_ok=True)
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    write_data_files(releases, events, summary, scorecard)

    sc = _scorecard_stats_and_table()
    cov_weeks = (coverage or {}).get("weeks") or []
    last_cov = cov_weeks[-1] if cov_weeks else {"week": "2026-11-24", "tpu": 0.773, "ascend": 0.773}
    n_pending_cands = sum(
        1 for ev in events for c in ev.get("candidates", []) if c.get("status") == "candidate"
    )
    cand_note = f"{n_pending_cands} unreviewed candidate PRs in queue." if n_pending_cands else "0 unreviewed candidates in queue."

    # Frozen baseline snapshot (2026-11-05) for folded baseline section
    frozen_path = os.path.join(SNAP, "2026-11-05.json")
    frozen = json.loads(open(frozen_path, encoding="utf-8").read()) if os.path.exists(frozen_path) else summary
    f_tpu = frozen["tpu_minus_cuda"]["median_days"]
    f_asc = frozen["ascend_minus_cuda"]["median_days"]

    updated = _d10(summary["last_updated"])
    cov_div = plotly_coverage_div(coverage)
    merges_tbl = recent_tpu_merges_table(releases, events)
    base_chart = chart_relative_baseline(releases, events)
    rel_tbl = reliability(store.load("reliability", None))

    index = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TPU Support Tracker | aadhavrajesh.com</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS}</style></head><body>
<h1>Is TPU on the day-0 list yet?</h1>
<p class="sub">Tracking upstream TPU and Ascend model support relative to CUDA for open-weight releases (&ge; 10 GB).</p>
<p class="meta">Updated {e(updated)} &middot; <a href="{BLOG_URL}/posts/tpu-day-0/">Read the post</a> &middot; <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a></p>

<div class="tiles">
  <div class="tile">
    <div class="tile-k">Post-TorchTPU (14d)</div>
    <div class="tile-v" style="color:{COL['TPU']}">{sc['n_hits']} of {sc['n_decided']}</div>
    <div class="tile-s">Non-Google new archs within 14d of CUDA (Amazon Ergo, Google-authored).</div>
  </div>
  <div class="tile">
    <div class="tile-k">Token coverage ({e(last_cov['week'][5:])})</div>
    <div class="tile-v"><span style="color:{COL['TPU']}">{last_cov['tpu']*100:.1f}%</span> <span class="muted">/</span> <span style="color:{COL['Ascend']}">{last_cov['ascend']*100:.1f}%</span></div>
    <div class="tile-s">TPU vs. Ascend share of top-20 OpenRouter open-model tokens.</div>
  </div>
  <div class="tile">
    <div class="tile-k">Latest new architectures</div>
    <div class="tile-v" style="color:{COL['Ascend']}">2 pending</div>
    <div class="tile-s">Mistral 5 (window ends Jan 1) &amp; GLM-5.4 (Dec 23, CUDA open). 0 TPU PRs.</div>
  </div>
</div>

<h2>Post-TorchTPU scorecard</h2>
{scorecard_view(scorecard)}

<h2>Demand-weighted token coverage</h2>
{cov_div}

<h2>Recent verified TPU merges and authors</h2>
{merges_tbl}

<details>
  <summary>Frozen pre-TorchTPU baseline (Apr 2025 to Sep 2026): {f_tpu}d TPU vs. {f_asc}d Ascend lag</summary>
  <p class="note">Across 13 pre-TorchTPU new-architecture releases (frozen Nov 5, 2026), median TPU lag behind CUDA was <b>{f_tpu} days</b> (n = 10) and median Ascend lag was <b>{f_asc} days</b> (n = 12). Google wrote 8 of 10 first TPU ports and co-wrote a 9th.</p>
  {base_chart}
</details>

<details>
  <summary>Method, trend sensitivity, and tracker reliability</summary>
  <p class="note"><b>Definitions.</b> T0 is max(HF repo creation, first weight commit). Support time is the earlier of merge to <code>main</code> or first tagged release containing the enabling commit. Relative gap = platform gap - CUDA gap. Vendor Docker images, forks, and unmerged PRs are excluded from upstream <code>main</code> counts. AMD/ROCm is excluded due to shared HIP code.</p>
  <p class="note"><b>Trend sensitivity.</b> Baseline TPU lag shows no robust downward time trend once later upper bounds are applied (Spearman rho = -0.588, 90% CI [-0.868, -0.113], n = 10 on frozen dates; -0.224, 90% CI [-0.796, 0.434] with two later upper bounds).</p>
  <p class="note"><b>Review queue.</b> {e(cand_note)} Only human-verified PRs enter the tables above.</p>
  {rel_tbl}
</details>

<div class="footer">
  Data: <a href="data/scorecard_v7.csv">scorecard_v7.csv</a> &middot;
  <a href="data/events.csv">events.csv</a> &middot;
  <a href="data/releases.csv">releases.csv</a> &middot;
  <a href="data/coverage_index.csv">coverage_index.csv</a> &middot;
  <a href="data/summary.json">summary.json</a> &middot;
  <a href="data/snapshots/">snapshots</a> &middot;
  <a href="{BLOG_URL}">aadhavrajesh.com</a>
</div>
</body></html>"""

    embed = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TPU Support Scorecard</title>
<style>{CSS}
body{{background:transparent;max-width:none;padding:4px 2px;margin:0}}
table{{font-size:.83rem}} th,td{{padding:5px 6px}}
.status-line{{font-size:.84rem;margin:0 0 8px}}
</style></head><body>
<section data-view="scorecard">{scorecard_view(scorecard, embed_mode=True)}</section>
<script>
(function(){{
  var v=new URLSearchParams(location.search).get('view');
  if(!v)return;
  document.querySelectorAll('section[data-view]').forEach(function(s){{
    if(s.getAttribute('data-view')!==v)s.style.display='none';
  }});
}})();
</script></body></html>"""

    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(index)
    with open(os.path.join(DOCS, "embed.html"), "w", encoding="utf-8") as f:
        f.write(embed)

    snaps = sorted(os.listdir(os.path.join(DOCS, "data", "snapshots")))
    with open(os.path.join(DOCS, "data", "snapshots", "index.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>snapshots</title><ul>" +
                "".join(f'<li><a href="{s}">{s}</a></li>' for s in snaps if s.endswith(".json")) + "</ul>")
