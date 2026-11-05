"""One-time seed of data/ from the frozen claims file (2026-11-05) and HF metadata.

Usage: python -m scripts.seed_frozen <path to publishable_claims.md> <path to seed_raw/hf_seed.json>
The frozen file itself is not committed; its definitions are copied into README.md.
"""
import json
import re
import sys
from datetime import timedelta

from tracker.core import parse_ts, iso, relative_gap_hours
from tracker import store, summary as summ

LAB = {"deepseek-ai": "DeepSeek", "Qwen": "Qwen (Alibaba)", "zai-org": "Zhipu (Z.ai)", "moonshotai": "Moonshot",
       "MiniMaxAI": "MiniMax", "openai": "OpenAI", "google": "Google", "mistralai": "Mistral", "meta-llama": "Meta"}
NAMES = {"R01": "DeepSeek R1", "R02": "DeepSeek V3.1", "R03": "DeepSeek V4", "R04": "DeepSeek V4.1", "R05": "Qwen 3",
         "R06": "Qwen 3.5", "R07": "Qwen 3.6", "R08": "Qwen 3.8", "R09": "Kimi K2", "R10": "Kimi K2.5", "R11": "Kimi K2.6",
         "R12": "Kimi K3", "R13": "GLM-4.5", "R14": "GLM-5", "R15": "GLM-5.3", "R16": "MiniMax-M2", "R17": "MiniMax-M3",
         "R19": "gpt-oss", "R21": "Gemma 4", "R22": "Mistral Large 3"}
REUSED = {"R01", "R02", "R07", "R08", "R09", "R11", "R15"}  # frozen P3 split (13 new / 7 reused)
K25_T0 = "2026-01-27T06:31:35Z"  # frozen footnote [T0]: first public evidence
ARCH_OVERRIDE = {"R22": ["MistralLarge3ForCausalLM"]}  # no config.json on HF (params.json); class from the verified vLLM registration


def parse_cells(text):
    sec = text.split("## Source cells")[1].split("Not covered")[0]
    cells, plat = [], None
    for line in sec.splitlines():
        m = re.match(r"\*\*(CUDA|TPU|Ascend) cells", line)
        if m:
            plat = m.group(1)
            continue
        m = re.match(r"- (.+?) \((R\d+)\) (−?-?[\d,]+\.\d) h( †)? — (\S+)", line)
        if m:
            cells.append(dict(platform=plat, release_id=m.group(2),
                              gap_h=float(m.group(3).replace("−", "-").replace(",", "")),
                              upper_bound=bool(m.group(4)), url=m.group(5)))
    return cells


def main(frozen_path, hf_path):
    text = open(frozen_path, encoding="utf-8").read()
    hf = json.load(open(hf_path))
    cells = parse_cells(text)
    assert len(cells) == 35, len(cells)
    releases, known = [], set()
    for rid in sorted(hf):
        h = hf[rid]
        arch = ARCH_OVERRIDE.get(rid, h["architectures"])
        t0 = K25_T0 if rid == "R10" else iso(parse_ts(h["t0"]))
        releases.append(dict(
            release_id=rid, model=NAMES[rid], lab=LAB[h["hf_repo"].split("/")[0]], hf_repo=h["hf_repo"],
            architecture=arch[0], new_arch=rid not in REUSED, t0_utc=t0,
            t0_note=("frozen [T0] correction: first public evidence (weights committed 2026-01-01)" if rid == "R10"
                     else "max(HF repo creation, first weight-file commit)"),
            hf_created=iso(parse_ts(h["created"])), first_weight_commit=iso(parse_ts(h["first_weight_commit"])),
            first_seen_by_tracker="2026-11-05", source="frozen seed 2026-11-05"))
        known.update(arch)
    t0 = {r["release_id"]: r["t0_utc"] for r in releases}
    gaps = {(c["release_id"], c["platform"]): c for c in cells}
    events = []
    for r in releases:
        for p in ("CUDA", "TPU", "Ascend"):
            c = gaps.get((r["release_id"], p))
            ev = dict(release_id=r["release_id"], platform=p, status="none", url=None, repo=None, event_at=None,
                      dating_basis=None, gap_h=None, relative_gap_h=None, upper_bound=False, issue=None, candidates=[])
            if c:
                m = re.search(r"github\.com/([^/]+/[^/]+)/", c["url"])
                ev.update(status="verified", url=c["url"], repo=m.group(1), gap_h=c["gap_h"], upper_bound=c["upper_bound"],
                          event_at=iso(parse_ts(t0[r["release_id"]]) + timedelta(hours=c["gap_h"])),
                          dating_basis="frozen 2026-11-05 (T0 + frozen gap; dating rule applied upstream)")
            elif not r["new_arch"]:
                ev["status"] = "not tracked (reused architecture)"
            events.append(ev)
    by = {(e["release_id"], e["platform"]): e for e in events}
    for e in events:
        if e["platform"] != "CUDA" and e["status"] == "verified":
            cu = by[(e["release_id"], "CUDA")]
            if cu["status"] == "verified":
                e["relative_gap_h"] = relative_gap_hours(e["gap_h"], cu["gap_h"])
    store.save("releases", releases)
    store.save("events", events)
    store.save("known_architectures", sorted(known))
    store.save("state", dict(last_run="2026-11-04T00:00:00Z", signals_sent=[], snapshots=[]))
    s = summ.build_summary(releases, events, as_of="2026-11-05T00:00:00Z")
    s["note"] = "Frozen snapshot of nov4 publishable_claims.md (2026-11-05). Verified events only."
    store.write_snapshot("2026-11-05", s, force=True)
    print(json.dumps({k: s[k] for k in ("tpu_minus_cuda", "ascend_minus_cuda", "tpu_trend")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
