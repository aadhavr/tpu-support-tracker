"""Backtest of the org-list change (2026-11-27): which tracked new-architecture releases since 2026-10-20 would the daily
discovery have seen with the OLD org list (9 orgs) vs the NEW list? Reads data/releases.json and config.json only (no git, no network).
The candidate-matching rule is unchanged, so the git-clone backtests (tests/backtest_report*.md) are not re-run."""
import json
import os
import subprocess  # noqa: F401  (not used; kept out of the rule path)

from tracker import store

OLD = ["deepseek-ai", "Qwen", "zai-org", "moonshotai", "MiniMaxAI", "google", "mistralai", "openai", "meta-llama"]


def main(out=os.path.join(store.ROOT, "tests", "backtest_report_v5.md")):
    cfg = json.load(open(os.path.join(store.ROOT, "config.json")))
    rows = [r for r in store.load("releases") if r["t0_utc"] >= "2026-09-01"]
    lines = ["# Org-list backtest (2026-11-27)", "",
             "Releases with T0 on or after 2026-09-01 in data/releases.json, and whether their HF org was in the org list before and after the change.", "",
             "| Release | HF repo | T0 | Org | In old list | In new list |", "|---|---|---|---|---|---|"]
    miss_old = 0
    for r in sorted(rows, key=lambda r: r["t0_utc"]):
        org = r["hf_repo"].split("/")[0]
        o, n = org in OLD, org.lower() in {x.lower() for x in cfg["orgs"]}
        miss_old += (not o)
        lines.append(f"| {r['model']} | {r['hf_repo']} | {r['t0_utc']} | {org} | {'yes' if o else '**no**'} | {'yes' if n else '**no**'} |")
    lines += ["", f"Under the old list {miss_old} of {len(rows)} releases would never have been discovered by the daily run. "
              "Orgs absent from the new list (e.g. thinkingmachines) are not in the visible OpenRouter top 20, so the org watch has no evidence for them; "
              "they were added to the release table by hand (scripts/seed_v5.py).", ""]
    open(out, "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
