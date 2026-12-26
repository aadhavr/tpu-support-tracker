"""Barebones static tracker (docs/): index.html, embed.html, stable data files.
Matches aadhavrajesh.com style (IBM Plex Sans, TPU orange #d4621a, Ascend blue #1c5ea8).
No bold lead-ins, no filler text, zero em dashes.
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


def _load_v7_scorecard_rows():
    path = os.path.join(store.DATA, "scorecard_v7.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _status_chip(label, kind):
    return f'<span class="st st-{kind}">{e(label)}</span>'


def _format_tpu_cell(r):
    raw = r.get("tpu_first_in_window", "")
    if "sglang-torchtpu#2779" in raw:
        return '<a href="https://github.com/sgl-project/sglang-torchtpu/pull/2779" target="_blank" rel="noopener">Dec 15</a> (+10.8d)', "259.2"
    if "sglang-torchtpu#2674" in raw:
        return '<a href="https://github.com/sgl-project/sglang-torchtpu/pull/2674" target="_blank" rel="noopener">Dec 08</a> (+20.1d)', "482.4"
    if "sglang-torchtpu#1943" in raw:
        return '<a href="https://github.com/sgl-project/sglang-torchtpu/pull/1943" target="_blank" rel="noopener">Nov 05</a> (+8.5h)', "8.5"
    if "vllm-torchtpu#4178" in raw:
        return '<a href="https://github.com/vllm-project/vllm-torchtpu/pull/4178" target="_blank" rel="noopener">Dec 05</a> (+12.9h)', "12.9"
    return '<span class="muted">None</span>', ""


def _short_date(iso):
    if not iso or not iso[0].isdigit():
        return '<span class="muted">Open</span>'
    dt = datetime.strptime(iso[:10], "%Y-%m-%d")
    return dt.strftime("%b %d")


def _norm_author(auth):
    if not auth:
        return ""
    a = auth.strip()
    lo = a.lower()
    if "primatrix" in lo:
        return "Google + Primatrix"
    if "google" in lo:
        return "Google"
    if "carnegie mellon" in lo or lo == "cmu":
        return "CMU"
    if "launch model" in lo:
        return "Unattributed (launch model)"
    if lo in ("unknown", "unattributed"):
        return "Unattributed"
    return a[0].upper() + a[1:]


def _scorecard_stats_and_table():
    rows = _load_v7_scorecard_rows()
    post_new = [r for r in rows if r["in_view4_T0_ge_1020"] == "yes"]
    glm54 = [r for r in rows if r["release"] == "GLM-5.4"]
    reused = [r for r in rows if r["release"] in ("Kimi K3.1", "Qwen4-35B-A3B")]

    decided = [r for r in post_new if r["decided"] == "decided"]
    hits = [r for r in decided if r["result_14d"].startswith("YES")]
    pending = [r for r in post_new if r["decided"] != "decided"] + glm54

    v1_dec = [r for r in rows if r["in_view1_since_prediction"] == "yes" and r["decided"] == "decided"]
    v1_hits = [r for r in v1_dec if r["result_14d"].startswith("YES")]

    status_line = (
        f'{len(hits)} of {len(decided)} new non-Google models got TPU support within 2 weeks of Nvidia CUDA since Oct 20 '
        f'({len(hits) + len(reused)} of {len(decided) + len(reused)} incl. reused; '
        f'{len(v1_hits)} of {len(v1_dec)} since Sep).'
    )

    display_rows = list(reversed(post_new + glm54)) + reused
    tbody = []
    for r in display_rows:
        rel_name = "Mistral 5" if r["release"].startswith("Mistral 5") else r["release"]
        lab = r["lab"].split(" (")[0]
        t0 = _short_date(r["T0_utc"])
        cuda_iso = r["cuda_main_utc"][:10] if r.get("cuda_main_utc") and r["cuda_main_utc"][0].isdigit() else ""
        cuda_disp = _short_date(r["cuda_main_utc"])
        tpu_disp, tpu_sort = _format_tpu_cell(r)
        norm_a = _norm_author(r.get("tpu_author_label") or "")
        if norm_a:
            auth_disp, auth_sort = e(norm_a), norm_a.lower()
        else:
            auth_disp, auth_sort = '<span class="muted">-</span>', ""

        sub = f"{e(lab)}, {t0}"
        row_cls = ""
        if rel_name in ("Kimi K3.1", "Qwen4-35B-A3B"):
            chip, st_sort = _status_chip("REUSED", "reused"), "4"
        elif r["decided"] == "decided" and r["result_14d"].startswith("YES"):
            chip, st_sort = _status_chip("YES", "hit"), "1"
        elif r["decided"] == "decided":
            chip, st_sort = _status_chip("NO", "miss"), "3"
        else:
            chip, st_sort = '<span class="st st-pending"><span class="live-dot live-dot-wait"></span>PENDING</span>', "2"
            row_cls = " class='row-pending'"

        tbody.append(
            f"<tr{row_cls}><td data-sort='{e(rel_name.lower())}'><span class='mname'>{e(rel_name)}</span> <small>{sub}</small></td>"
            f"<td class='num' data-sort='{e(cuda_iso)}'>{cuda_disp}</td>"
            f"<td class='num' data-sort='{tpu_sort}'>{tpu_disp}</td>"
            f"<td data-sort='{e(auth_sort)}'>{auth_disp}</td>"
            f"<td class='num' data-sort='{st_sort}'>{chip}</td></tr>"
        )

    table_html = (
        '<div class="tbl-wrap"><table class="sortable"><thead><tr>'
        '<th data-type="str">Model</th>'
        '<th class="num" data-type="str">Nvidia CUDA</th>'
        '<th class="num" data-type="num">Google TPU</th>'
        '<th data-type="str">Ported by</th>'
        '<th class="num" data-type="num">&lt; 2 weeks</th>'
        '</tr></thead><tbody>'
        + "".join(tbody) + "</tbody></table></div>"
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
    if embed_mode:
        fwd = ""
        if card and not card.get("started", True):
            fwd = ' <span class="muted">Live forward test starts at publication.</span>'
        elif card and card.get("started"):
            fwd = f' Forward test since {_d10(card["since"])}: {card["within_decided"]}/{card["decided"]}.'
        return f'<p class="status-line">{sc["status_line"]}{fwd}</p>' + sc["table_html"]
    return sc["table_html"]


def baseline_table(path=None):
    sc = _scorecard_stats_and_table()
    return f'<p class="status-line">{sc["status_line"]}</p>' + sc["table_html"]


def plotly_coverage_div(cov):
    if not cov or not cov.get("weeks"):
        return ""
    csv_path = os.path.join(store.DATA, "coverage_v5b.csv")
    series = {"TPU": [], "Ascend": []}
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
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
         "hoverinfo": "skip", "name": "TPU missing-model bounds", "legendgroup": "bounds"},
        {"type": "scatter", "mode": "lines+markers", "x": asc_x, "y": asc_y, "name": "Huawei Ascend",
         "line": {"color": COL["Ascend"], "width": 2.4}, "marker": {"size": 4.5, "color": COL["Ascend"]},
         "hovertemplate": "%{y:.1f}%<extra>Ascend</extra>", "connectgaps": False},
        {"type": "scatter", "mode": "lines+markers", "x": tpu_x, "y": tpu_y, "name": "Google TPU",
         "line": {"color": COL["TPU"], "width": 3.0}, "marker": {"size": 4.5, "color": COL["TPU"]},
         "hovertemplate": "%{y:.1f}%<extra>TPU</extra>", "connectgaps": False},
    ]
    layout = {
        "font": {"family": FONT, "size": 12.5, "color": "#111827"},
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 50, "r": 24, "t": 14, "b": 74},
        "hovermode": "x unified",
        "xaxis": {"showgrid": False, "tickformat": "%b '%y", "hoverformat": "Week ending %b %d, %Y", "range": ["2025-09-25", "2026-12-28"]},
        "yaxis": {"title": {"text": "Top-20 open-model token share", "font": {"size": 11.5}}, "range": [0, 110], "ticksuffix": "%", "gridcolor": "#e2e8f0"},
        "legend": {"orientation": "h", "y": -0.18, "x": 0, "font": {"size": 11.5}},
        "shapes": [{"type": "line", "xref": "x", "yref": "paper", "x0": "2026-10-20", "x1": "2026-10-20", "y0": 0, "y1": 1, "line": {"color": "#64748b", "width": 1.3, "dash": "dash"}}],
        "annotations": [
            {"x": "2026-10-16", "y": 58, "xref": "x", "yref": "y", "text": "TorchTPU<br>Oct 20", "showarrow": False, "xanchor": "right", "font": {"size": 11, "color": "#4b5563"}},
            {"x": "2026-07-15", "y": 48, "xref": "x", "yref": "y", "text": "<i>13-week gap</i>", "showarrow": False, "font": {"size": 11, "color": "#94a3b8"}},
            {"x": "2026-11-11", "y": 25.3, "ax": -52, "ay": 26, "text": "Nov 11: 25.3%", "showarrow": True, "arrowhead": 2, "arrowcolor": COL["TPU"], "font": {"size": 11, "color": COL["TPU"]}},
            {"x": "2026-11-21", "y": 87.0, "ax": -70, "ay": 12, "text": "DeepSeek V4.1<br>87.0%", "showarrow": True, "arrowhead": 2, "arrowcolor": COL["TPU"], "font": {"size": 10.5, "color": COL["TPU"]}, "bgcolor": "rgba(255,255,255,0.85)"},
            {"x": "2026-11-24", "y": 77.3, "ax": -8, "ay": 36, "text": "Both 77.3%<br>(Hy4-flash)", "showarrow": True, "arrowhead": 2, "arrowcolor": "#111827", "font": {"size": 10.5, "color": "#111827"}, "bgcolor": "rgba(255,255,255,0.85)"},
        ],
    }
    return (
        '<div id="cov-chart" style="width:100%;height:380px"></div>'
        f'<script>Plotly.newPlot("cov-chart",{json.dumps(data)},{json.dumps(layout)},{{responsive:true,displayModeBar:false}});</script>'
        '<p class="note">OpenRouter top-20 open-weight models (tokens, not dollars). From Aug 22 the archive keeps only the overall top 20; the shaded band bounds missing models.</p>'
    )


def recent_tpu_merges_table(releases, events):
    rel = {r["release_id"]: r for r in releases}
    verified_tpu = [
        ev for ev in events
        if ev["platform"] == "TPU" and ev["status"] == "verified" and ev.get("event_at")
    ]
    verified_tpu.sort(key=lambda ev: ev["event_at"], reverse=True)
    max_lag_h = max((ev.get("relative_gap_h") or 0.0) for ev in verified_tpu) or 1.0
    rows = []
    for ev in verified_tpu:
        r = rel[ev["release_id"]]
        tag = "" if r["new_arch"] else ' <span class="st st-reused">REUSED</span>'
        ub_mark = "&dagger;" if ev.get("upper_bound") else ""
        lag_h = ev.get("relative_gap_h")
        if lag_h is None:
            lag_s = "-"
            bar_pct = 0.0
        elif abs(lag_h) < 48:
            lag_s = f"+{lag_h:.1f}h" if lag_h >= 0 else f"{lag_h:.1f}h"
            bar_pct = max(2.0, min(100.0, max(0.0, lag_h) / max_lag_h * 100.0))
        else:
            lag_s = f"+{lag_h / 24.0:.1f}d"
            bar_pct = max(2.0, min(100.0, max(0.0, lag_h) / max_lag_h * 100.0))
        if ub_mark and lag_s != "-":
            lag_s += ub_mark
        lag_cell = (
            f'<span class="lag-cell"><span class="lag-bar" style="width:{bar_pct:.1f}%"></span><span class="lag-txt">{lag_s}</span></span>'
            if lag_s != "-" else lag_s
        )
        url = ev.get("url") or "#"
        date_link = f'<a href="{e(url)}" target="_blank" rel="noopener">{_d10(ev["event_at"])}</a>'
        auth = _norm_author(ev.get("author_label") or "unattributed")
        rows.append(
            f"<tr><td data-sort='{e(r['model'].lower())}'><span class='mname'>{e(r['model'])}</span>{tag} <small>{e(r['lab'].split(' (')[0])}</small></td>"
            f"<td class='num' data-sort='{e(ev['event_at'])}'>{date_link}</td>"
            f"<td class='num' data-sort='{'' if lag_h is None else f'{lag_h:.2f}'}'>{lag_cell}</td>"
            f"<td data-sort='{e(auth.lower())}'>{e(auth)}</td></tr>"
        )
    return (
        '<div class="tbl-wrap"><table class="sortable"><thead><tr>'
        '<th data-type="str">Model</th>'
        '<th class="num" data-type="str">TPU date</th>'
        '<th class="num" data-type="num">Lag vs. Nvidia</th>'
        '<th data-type="str">Ported by</th>'
        '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
        '<p class="note">&dagger; Upper bound on first TPU support.</p>'
    )


def chart_relative_baseline(releases, events, width=720):
    rows = []
    for r in sorted((r for r in releases if r["new_arch"] and r["release_id"].startswith("R")), key=lambda r: r["t0_utc"]):
        pts = [ev for ev in events if ev["release_id"] == r["release_id"] and ev["platform"] in ("TPU", "Ascend")
               and ev["status"] == "verified" and ev.get("relative_gap_h") is not None
               and (ev.get("event_at") or "") <= "2026-11-05T23:59:59Z"]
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
             'Days behind CUDA</text>')
    for i, (r, ps) in enumerate(rows):
        y = top + i * rowh + rowh / 2
        s.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#111827">{e(r["model"])}</text>')
        s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#f1f5f9"/>')
        for p in ps:
            v = _days(p["relative_gap_h"])
            c = COL[p["platform"]]
            fill = "white" if p.get("upper_bound") else c
            tip = f'{r["model"]} {p["platform"]}: {v}d behind CUDA' + (" (upper bound)" if p.get("upper_bound") else "")
            s.append(f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="5.2" fill="{fill}" stroke="{c}" stroke-width="2">'
                     f'<title>{e(tip)}</title></circle>')
    s.append("</svg>")
    legend = (f'<div class="legend"><span style="color:{COL["TPU"]}">&#9679;</span> TPU &nbsp;&nbsp; '
              f'<span style="color:{COL["Ascend"]}">&#9679;</span> Ascend &nbsp;&nbsp; &#9675; upper bound</div>')
    return legend + "".join(s)


def reliability(rel):
    if not rel:
        return ""
    pct = lambda a, b: f"{100 * a / b:.1f}% ({a}/{b})" if b else "n/a"
    rows = ""
    for p in ("CUDA", "TPU", "Ascend"):
        q = rel["platforms"][p]
        prec = f"{q['reviewer_view_true'] / q['reviewer_view']:.6f}" if q["reviewer_view"] else ""
        rows += (
            f"<tr><td data-sort='{p.lower()}'>{p}</td>"
            f"<td class='num' data-sort='{q['exact']}'>{q['exact']}/{q['verified']}</td>"
            f"<td class='num' data-sort='{q['later']}'>{q['later']}</td>"
            f"<td class='num' data-sort='{q['miss']}'>{q['miss']}</td>"
            f"<td class='num' data-sort='{prec}'>{pct(q['reviewer_view_true'], q['reviewer_view'])}</td>"
            f"<td class='num' data-sort='{q['load_median']}'>{q['load_median']:g} / {q['load_max']}</td></tr>"
        )
    return (
        '<div class="tbl-wrap"><table class="sortable"><thead><tr>'
        '<th data-type="str">Platform</th><th class="num" data-type="num">Exact PR</th>'
        '<th class="num" data-type="num">Later</th><th class="num" data-type="num">Missed</th>'
        '<th class="num" data-type="num">Precision</th><th class="num" data-type="num">Med / max load</th>'
        '</tr></thead><tbody>' + rows + '</tbody></table></div>'
    )


CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');
*{{box-sizing:border-box}}
body{{font-family:{FONT};color:#111827;background:#ffffff;max-width:960px;margin:0 auto;padding:18px 20px 36px;line-height:1.4;font-variant-numeric:tabular-nums}}
a{{color:#1c5ea8;text-decoration:none}} a:hover{{text-decoration:underline}}
.topbar{{display:flex;justify-content:space-between;align-items:baseline;border-bottom:2px solid #111827;padding-bottom:8px;margin-bottom:0;gap:12px;flex-wrap:wrap}}
.brand{{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}}
.ticker{{font-size:.74rem;font-weight:700;letter-spacing:.06em;color:#ffffff;background:#111827;padding:2px 6px}}
h1{{font-size:1.35rem;font-weight:700;margin:0;letter-spacing:-0.01em}}
.meta{{color:#64748b;font-size:.78rem;margin:0}}
.qstrip{{display:grid;grid-template-columns:repeat(3,1fr);background:#f8fafc;border:1px solid #e2e8f0;margin:14px 0 22px}}
.qcell{{padding:14px 16px;border-right:1px solid #e2e8f0}}
.qcell:last-child{{border-right:none}}
.qk{{font-size:.70rem;text-transform:uppercase;letter-spacing:.05em;color:#64748b;font-weight:600}}
.qv{{font-size:1.65rem;font-weight:700;margin:3px 0 6px;color:#0f4c81;line-height:1.1;letter-spacing:-0.02em}}
.qbar{{height:3px;background:#e2e8f0;width:100%;margin:0 0 7px;overflow:hidden}}
.qbar-fill{{height:100%;background:#0f4c81}}
.qs{{font-size:.75rem;color:#64748b}}
.qs a{{color:#64748b;text-decoration:underline;text-decoration-color:#cbd5e1;text-underline-offset:2px}}
.qs a:hover{{color:#0f4c81;text-decoration-color:#0f4c81}}
tr.row-pending td:first-child{{border-left:2px solid #1c5ea8;padding-left:8px}}
.lag-cell{{position:relative;display:inline-flex;align-items:center;justify-content:flex-end;min-width:84px;padding:1px 4px}}
.lag-bar{{position:absolute;right:0;top:1px;bottom:1px;background:rgba(212,98,26,0.16);z-index:0}}
.lag-txt{{position:relative;z-index:1}}
h2{{font-size:.82rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#111827;margin:24px 0 8px;padding-top:10px;border-top:2px solid #111827}}
h3{{font-size:.80rem;font-weight:700;text-transform:uppercase;letter-spacing:.04em;margin:14px 0 4px;color:#475569}}
.status-line{{font-size:.82rem;color:#475569;margin:0 0 8px}}
.tbl-wrap{{overflow-x:auto;-webkit-overflow-scrolling:touch}}
table{{border-collapse:collapse;width:100%;font-size:.83rem;margin:4px 0 8px}}
th{{font-size:.71rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#64748b;border-bottom:1px solid #111827;padding:5px 8px 5px 0;text-align:left}}
table.sortable th{{cursor:pointer;user-select:none;white-space:nowrap}}
table.sortable th:hover{{color:#111827}}
table.sortable th::after{{content:' \\2195';font-size:.66rem;color:#cbd5e1;margin-left:2px}}
table.sortable th[aria-sort="ascending"]{{color:#111827}}
table.sortable th[aria-sort="ascending"]::after{{content:' \\25B2';color:#d4621a}}
table.sortable th[aria-sort="descending"]{{color:#111827}}
table.sortable th[aria-sort="descending"]::after{{content:' \\25BC';color:#d4621a}}
td{{border-bottom:1px solid #e5e7eb;padding:6px 8px 6px 0;text-align:left;vertical-align:middle}}
tbody tr:hover{{background:#f8fafc}}
.num{{text-align:right;white-space:nowrap}}
.mname{{font-weight:600;color:#111827}}
small{{color:#64748b;font-size:.75rem}} .note{{font-size:.78rem;color:#64748b;margin:6px 0}} .muted{{color:#94a3b8}}
.st{{font-size:.71rem;font-weight:700;letter-spacing:.04em}}
.st-hit{{color:#d4621a}}
.st-miss{{color:#64748b}}
.st-pending{{color:#1c5ea8}}
.st-reused{{color:#94a3b8;font-weight:600}}
.live-dot{{display:inline-block;width:6px;height:6px;border-radius:50%;vertical-align:middle;margin-right:5px;animation:pulse 2s ease-in-out infinite}}
.live-dot-on{{background:#16a34a}}
.live-dot-wait{{background:#1c5ea8}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:.22}}}}
details{{border-top:1px solid #cbd5e1;padding:10px 0;margin:14px 0 0}}
summary{{cursor:pointer;font-size:.80rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#334155}}
summary:hover{{color:#111827}}
.legend{{font-size:.78rem;color:#4b5563;margin:8px 0 4px}}
.footer{{margin-top:24px;padding-top:10px;border-top:1px solid #cbd5e1;font-size:.76rem;color:#64748b;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}}
.footer-links{{display:flex;flex-wrap:wrap;gap:12px}}
@media (max-width:700px){{.qstrip{{grid-template-columns:1fr}} .qcell{{padding:10px 0;border-right:none;border-bottom:1px solid #e2e8f0}} .qcell:not(:first-child){{padding-left:0}} .qcell:last-child{{border-bottom:none}} .tbl-wrap table{{min-width:560px}} body{{padding:14px 12px}} table{{font-size:.76rem}} td small{{display:block}}}}
"""


SORT_JS = """<script>
(function(){
  document.querySelectorAll('table.sortable').forEach(function(tbl){
    var ths=tbl.querySelectorAll('thead th');
    ths.forEach(function(th,idx){
      th.tabIndex=0;
      function doSort(){
        var cur=th.getAttribute('aria-sort');
        var asc=cur!=='ascending';
        ths.forEach(function(h){h.removeAttribute('aria-sort');});
        th.setAttribute('aria-sort',asc?'ascending':'descending');
        var isNum=th.getAttribute('data-type')==='num';
        var tb=tbl.tBodies[0];
        var rows=Array.prototype.slice.call(tb.rows);
        rows.sort(function(a,b){
          var av=a.cells[idx].getAttribute('data-sort')||'';
          var bv=b.cells[idx].getAttribute('data-sort')||'';
          if(av===''&&bv==='')return 0;
          if(av==='')return 1;
          if(bv==='')return -1;
          if(isNum){
            var d=parseFloat(av)-parseFloat(bv);
            return asc?d:-d;
          }
          return asc?av.localeCompare(bv):bv.localeCompare(av);
        });
        rows.forEach(function(r){tb.appendChild(r);});
      }
      th.addEventListener('click',doSort);
      th.addEventListener('keydown',function(ev){
        if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();doSort();}
      });
    });
  });
})();
</script>"""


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

    frozen_path = os.path.join(SNAP, "2026-11-05.json")
    with open(frozen_path, encoding="utf-8") as f:
        frozen = json.load(f) if os.path.exists(frozen_path) else summary
    f_tpu = frozen["tpu_minus_cuda"]["median_days"]
    f_asc = frozen["ascend_minus_cuda"]["median_days"]

    updated_short = datetime.strptime(_d10(summary["last_updated"]), "%Y-%m-%d").strftime("%b %d, %Y")
    cov_div = plotly_coverage_div(coverage)
    merges_tbl = recent_tpu_merges_table(releases, events)
    base_chart = chart_relative_baseline(releases, events)
    rel_tbl = reliability(store.load("reliability", None))

    index = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TPU Support Tracker | aadhavrajesh.com</title>
<link href="{BLOG_URL}/profile.jpg" rel="icon" type="image/jpeg">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS}</style></head><body>
<div class="topbar">
  <div class="brand">
    <h1>Google TPU: Model Support Tracker</h1>
  </div>
  <p class="meta"><span class="live-dot live-dot-on"></span>Live (Updated {e(updated_short)})</p>
</div>

<div class="qstrip">
  <div class="qcell">
    <div class="qk">TPU Support (&lt; 2 Weeks)</div>
    <div class="qv">{sc['n_hits']} / {sc['n_decided']}</div>
    <div class="qbar"><div class="qbar-fill" style="width:{(sc['n_hits']/sc['n_decided']*100) if sc['n_decided'] else 0:.1f}%"></div></div>
    <div class="qs"><a href="data/scorecard_v7.csv">New non-Google models since Oct 20</a></div>
  </div>
  <div class="qcell">
    <div class="qk">Google Share of TPU Commits</div>
    <div class="qv">60.8%+</div>
    <div class="qbar"><div class="qbar-fill" style="width:60.8%"></div></div>
    <div class="qs"><a href="{BLOG_URL}/posts/tpu-day-0/">110+ of 181 commits since Oct 20</a></div>
  </div>
  <div class="qcell">
    <div class="qk">TPU Demand Coverage</div>
    <div class="qv">{last_cov['tpu']*100:.1f}%</div>
    <div class="qbar"><div class="qbar-fill" style="width:{last_cov['tpu']*100:.1f}%"></div></div>
    <div class="qs"><a href="data/coverage_index.csv">Share of top-20 open-model usage (Nov 24)</a></div>
  </div>
</div>

<h2>Post-TorchTPU Scorecard</h2>
{scorecard_view(scorecard)}

<h2>Share of Open-Model Demand Supported</h2>
{cov_div}

<h2>All Verified TPU Model Ports</h2>
{merges_tbl}

<details>
  <summary>Pre-TorchTPU Baseline (Apr 2025 to Sep 2026): {f_tpu}d TPU lag vs. {f_asc}d Huawei Ascend</summary>
  <p class="note">13 new models before TorchTPU (frozen Nov 5; Mistral Large 3 has no TPU or Ascend port). Median wait behind Nvidia CUDA: {f_tpu} days on TPU (n = 10; 9 of 10 written by Google), {f_asc} days on Huawei Ascend (n = 12).</p>
  {base_chart}
</details>

<details>
  <summary>Method &amp; Backtest</summary>
  <h3>Definitions</h3>
  <p class="note">Release date = when weights go public on Hugging Face. Support date = first merge to <code>main</code> (or first tagged release) in an upstream serving repo: vLLM, SGLang, tpu-inference, sglang-jax, vllm-torchtpu, sglang-torchtpu, or vllm-ascend. Docker images, vendor forks, and open PRs excluded. Lag = days behind Nvidia CUDA. AMD excluded due to shared CUDA code.</p>
  <h3>Trend</h3>
  <p class="note">Baseline TPU lag has no robust downward trend (Spearman rho = -0.588, 90% CI [-0.868, -0.113], n = 10 frozen; -0.224, 90% CI [-0.796, 0.434] with upper bounds).</p>
  <h3>Backtest</h3>
  <p class="note">In-sample check over 13 baseline releases.</p>
  {rel_tbl}
</details>

<div class="footer">
  <div class="footer-links">
    <a href="data/scorecard_v7.csv">scorecard_v7.csv</a>
    <a href="data/events.csv">events.csv</a>
    <a href="data/releases.csv">releases.csv</a>
    <a href="data/coverage_index.csv">coverage_index.csv</a>
    <a href="data/summary.json">summary.json</a>
    <a href="data/snapshots/">snapshots</a>
  </div>
  <div class="footer-links"><a href="{BLOG_URL}/posts/tpu-day-0/">Post</a><a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a><a href="{BLOG_URL}">aadhavrajesh.com</a></div>
</div>
{SORT_JS}
</body></html>"""

    embed = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TPU Support Scorecard</title>
<link href="{BLOG_URL}/profile.jpg" rel="icon" type="image/jpeg">
<style>{CSS}
body{{background:transparent;max-width:none;padding:4px 2px;margin:0}}
table{{font-size:.82rem}} th,td{{padding:5px 6px}}
.status-line{{font-size:.83rem;margin:0 0 8px}}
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
</script>
{SORT_JS}
</body></html>"""

    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(index)
    with open(os.path.join(DOCS, "embed.html"), "w", encoding="utf-8") as f:
        f.write(embed)

    snaps = sorted(os.listdir(os.path.join(DOCS, "data", "snapshots")))
    with open(os.path.join(DOCS, "data", "snapshots", "index.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>snapshots</title><ul>" +
                "".join(f'<li><a href="{s}">{s}</a></li>' for s in snaps if s.endswith(".json")) + "</ul>")
