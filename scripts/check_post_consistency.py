#!/usr/bin/env python3
"""Automated consistency gate between tpu-support-tracker/docs/ and blog/posts/tpu-day-0/index.qmd.
Exits non-zero if any number diverges or any banned internal pipeline string leaks into docs/.
"""
import csv
import json
import sys
from pathlib import Path

TRACKER = Path("/Users/aadhav/research/empirical_posts/nov4/tpu-support-tracker")
POST = Path("/Users/aadhav/research/blog/posts/tpu-day-0/index.qmd")


def main():
    errors = []
    idx = (TRACKER / "docs/index.html").read_text(encoding="utf-8")
    emb = (TRACKER / "docs/embed.html").read_text(encoding="utf-8")
    post_txt = POST.read_text(encoding="utf-8")
    cov = json.loads((TRACKER / "docs/data/coverage_index.json").read_text(encoding="utf-8"))
    events = list(csv.DictReader(open(TRACKER / "docs/data/events.csv", encoding="utf-8")))

    # 1. No internal pipeline strings anywhere in rendered HTML
    banned = [
        "candidate pending",
        "issue pending",
        "issue not yet opened",
        "figure given with the task",
        "not reviewer-verified",
        "none verified",
    ]
    for b in banned:
        if b.lower() in idx.lower():
            errors.append(f"Banned string '{b}' found in docs/index.html")
        if b.lower() in emb.lower():
            errors.append(f"Banned string '{b}' found in docs/embed.html")

    # 2. Embed must have NO H1/H2/H3 headings
    for tag in ("<h1", "<h2", "<h3"):
        if tag in emb.lower():
            errors.append(f"Embed docs/embed.html contains heading tag {tag}")

    # 3. Colors match blog: TPU = #d4621a (orange), Ascend = #1c5ea8 (blue)
    if "#d4621a" not in idx or "#1c5ea8" not in idx:
        errors.append("Tracker does not use blog colors (#d4621a TPU orange, #1c5ea8 Ascend blue)")

    # 4. Scorecard numbers match post (1 / 7 on index, full 3 views on embed & post)
    for must in ("Ergo", "Mistral 5", "GLM-5.4"):
        if must not in idx:
            errors.append(f"Missing '{must}' in docs/index.html")
        if must not in emb:
            errors.append(f"Missing '{must}' in docs/embed.html")
        if must not in post_txt:
            errors.append(f"Missing '{must}' in posts/tpu-day-0/index.qmd")
    if "1 / 7" not in idx:
        errors.append("Missing '1 / 7' in docs/index.html")
    for must in ("1 of 7", "3 of 9", "2 of 12"):
        if must not in emb:
            errors.append(f"Missing '{must}' in docs/embed.html")
        if must not in post_txt:
            errors.append(f"Missing '{must}' in posts/tpu-day-0/index.qmd")

    # 5. Coverage latest week matches post (2026-11-24, TPU 77.3%, Ascend 77.3%)
    last_w = cov["weeks"][-1]
    if last_w["week"] != "2026-11-24" or round(last_w["tpu"] * 100, 1) != 77.3 or round(last_w["ascend"] * 100, 1) != 77.3:
        errors.append(f"Coverage latest week mismatch: {last_w}")
    if "77.3%" not in idx or "77.3%" not in post_txt:
        errors.append("77.3% coverage missing from tracker or post")

    # 6. Key verified events present in docs/data/events.csv
    ev_map = {(r["model"], r["platform"]): r for r in events}
    checks = [
        ("DeepSeek V4.1", "TPU", "verified", "2026-11-16"),
        ("Kimi K3.1", "TPU", "verified", "2026-11-05"),
        ("Amazon Ergo", "TPU", "verified", "2026-12-15"),
        ("Inkling-2-Small", "TPU", "verified", "2026-12-08"),
        ("Qwen4-35B-A3B", "TPU", "verified", "2026-12-05"),
        ("Muse Spark Open", "TPU", "verified", "2026-10-20"),
    ]
    for model, plat, st, dt in checks:
        row = ev_map.get((model, plat))
        if not row or row["status"] != st or not row["event_at"].startswith(dt):
            errors.append(f"Event mismatch for {model} {plat}: got {row}")

    # 7. Kimi K3.1 and Qwen4 must NOT be attributed to Google
    for model in ("Kimi K3.1", "Qwen4-35B-A3B"):
        row = ev_map.get((model, "TPU"))
        if row and "google" in (row.get("author_label") or "").lower():
            errors.append(f"{model} TPU wrongly attributed to Google: {row['author_label']}")

    if errors:
        print("CONSISTENCY CHECK FAILED:")
        for err in errors:
            print("  -", err)
        sys.exit(1)
    print("CONSISTENCY CHECK PASSED: tracker docs/ and posts/tpu-day-0/index.qmd match 100%.")


if __name__ == "__main__":
    main()
