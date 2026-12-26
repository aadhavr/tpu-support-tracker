#!/usr/bin/env python3
"""Sync all hand-verified v4-v7 events, scorecard_v7.csv, and coverage_v5b.csv
into tpu-support-tracker/data/ so the tracker matches posts/tpu-day-0/index.qmd 100%.
"""
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

NOV4 = Path("/Users/aadhav/research/empirical_posts/nov4")
TRACKER = NOV4 / "tpu-support-tracker"
DATA = TRACKER / "data"


def parse_iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def hours_between(t0, t1):
    return round((parse_iso(t1) - parse_iso(t0)).total_seconds() / 3600.0, 1)


def sync_files():
    shutil.copyfile(NOV4 / "semi_test/v7/scorecard_v7.csv", DATA / "scorecard_v7.csv")
    shutil.copyfile(NOV4 / "semi_test/v5/coverage_v5b.csv", DATA / "coverage_v5b.csv")

    # Rebuild coverage_index.json from coverage_v5b.csv (all variant, through 2026-11-24)
    rows = list(csv.DictReader(open(DATA / "coverage_v5b.csv", encoding="utf-8")))
    by_we = {}
    for r in rows:
        if r["variant"] != "all":
            continue
        we = r["week_end"] or r["week"]
        if not r["index"]:
            continue
        rec = by_we.setdefault(we, {"week": we, "tpu": None, "tpu_low": None, "tpu_high": None,
                                    "ascend": None, "ascend_low": None, "ascend_high": None,
                                    "top_model_share": float(r["top_model_share"]) if r["top_model_share"] else None,
                                    "status": r["status"]})
        p = r["platform"].lower()
        rec[p] = float(r["index"])
        rec[p + "_low"] = float(r["index_low"]) if r["index_low"] else rec[p]
        rec[p + "_high"] = float(r["index_high"]) if r["index_high"] else rec[p]

    weeks = [by_we[k] for k in sorted(by_we)]
    cov_json = {
        "as_of": "2026-12-24",
        "basis": "top 20 open-weight models on OpenRouter (Hy4 mapped)",
        "launch_marker": "2026-10-20",
        "weeks": weeks,
        "caveats": [
            "OpenRouter is a selected developer sample; tokens do not convert to revenue.",
            "13 archived weeks (May 11 to Aug 10, 2026, except June 15) are missing and left uninterpolated.",
            "Post-August 2026 archives expose only the overall top 20 models; shaded band shows missing-model bounds.",
        ],
    }
    (DATA / "coverage_index.json").write_text(json.dumps(cov_json, indent=1) + "\n", encoding="utf-8")
    shutil.copyfile(DATA / "coverage_v5b.csv", DATA / "coverage_index.csv")
    print(f"Synced coverage_index.json ({len(weeks)} observed weeks, latest={weeks[-1]['week']}, TPU={weeks[-1]['tpu']*100:.1f}%, Ascend={weeks[-1]['ascend']*100:.1f}%)")


def sync_releases_and_events():
    rels = json.loads((DATA / "releases.json").read_text(encoding="utf-8"))
    evs = json.loads((DATA / "events.json").read_text(encoding="utf-8"))

    rel_by_id = {r["release_id"]: r for r in rels}
    ev_by_key = {(e["release_id"], e["platform"]): e for e in evs}

    def ensure_release(rid, model, lab, hf_repo, arch, new_arch, t0_utc, source="hand check v7"):
        if rid in rel_by_id:
            rel_by_id[rid]["new_arch"] = new_arch
            return
        r = {
            "release_id": rid,
            "model": model,
            "lab": lab,
            "hf_repo": hf_repo,
            "architecture": arch,
            "new_arch": new_arch,
            "t0_utc": t0_utc,
            "t0_note": "",
            "first_seen_by_tracker": t0_utc,
            "source": source,
        }
        rels.append(r)
        rel_by_id[rid] = r
        for plat in ("CUDA", "TPU", "Ascend"):
            ev = {
                "release_id": rid,
                "platform": plat,
                "status": "none",
                "url": None,
                "repo": None,
                "event_at": None,
                "dating_basis": None,
                "gap_h": None,
                "relative_gap_h": None,
                "upper_bound": False,
                "issue": None,
                "author_label": "",
                "verified_by": "",
                "note": "",
                "candidates": [],
            }
            evs.append(ev)
            ev_by_key[(rid, plat)] = ev

    def set_verified(rid, plat, event_at, url, repo, author_label="", verified_by="hand check v7", upper_bound=False, note=""):
        r = rel_by_id[rid]
        ev = ev_by_key[(rid, plat)]
        ev["status"] = "verified"
        ev["event_at"] = event_at
        ev["url"] = url
        ev["repo"] = repo
        ev["dating_basis"] = f"{verified_by} (main merge)"
        ev["gap_h"] = hours_between(r["t0_utc"], event_at)
        ev["upper_bound"] = upper_bound
        ev["author_label"] = author_label
        ev["verified_by"] = verified_by
        if note:
            ev["note"] = note
        # Clear stale pending candidates on verified cells
        for c in ev.get("candidates", []):
            if c.get("status") == "candidate":
                c["status"] = "superseded"

    # Ensure post-TorchTPU releases exist
    ensure_release("T008", "Muse Spark Open", "Meta", "meta-models/Muse-Spark-Open", "MuseSparkForConditionalGeneration", True, "2026-10-15T15:46:43Z", "hand check v5")
    ensure_release("T009", "flint", "RecursiveSI", "RecursiveSI/flint", "FlintForCausalLM", True, "2026-10-21T14:24:03Z", "hand check v5")
    ensure_release("T010", "Amazon Ergo", "Amazon", "Amazon-FMR/Ergo", "ErgoForCausalLM", True, "2026-12-01T17:33:36Z", "hand check v7")
    ensure_release("T011", "Qwen4-35B-A3B", "Qwen (Alibaba)", "Qwen/Qwen4-35B-A3B", "Qwen4MoeForConditionalGeneration", False, "2026-12-03T15:29:25Z", "hand check v6")
    ensure_release("T012", "Mistral 5 NemoChonk", "Mistral", "mistralai/NemoChonk-Flash-422B-A24B-Preview", "Mistral5 (params.json)", True, "2026-12-17T16:29:35Z", "hand check v7")
    ensure_release("T013", "GLM-5.4", "Zhipu (Z.ai)", "zai-org/GLM-5.4", "GlmLoopForConditionalGeneration", True, "2026-12-23T11:21:22Z", "hand check v7")

    # Mark Kimi K3.1 as reused (new_arch=False) per post & scorecard_v7
    rel_by_id["T002"]["new_arch"] = False
    rel_by_id["T003"]["lab"] = "Baidu"
    rel_by_id["T004"]["lab"] = "Thinking Machines"
    rel_by_id["T006"]["lab"] = "Thinking Machines"

    # Set all hand-verified v4-v7 events
    set_verified("R04", "TPU", "2026-11-16T17:07:58Z", "https://github.com/sgl-project/sglang-torchtpu/pull/2101", "sgl-project/sglang-torchtpu", "Google + other (primatrix.ai)", "hand check v5")
    set_verified("T001", "CUDA", "2026-11-13T15:05:05Z", "https://github.com/vllm-project/vllm", "vllm-project/vllm", "", "hand check v5")
    set_verified("T002", "CUDA", "2026-11-04T18:27:25Z", "https://github.com/sgl-project/sglang/pull/48415", "sgl-project/sglang", "unknown", "hand check v5")
    set_verified("T002", "TPU", "2026-11-05T02:58:02Z", "https://github.com/sgl-project/sglang-torchtpu/pull/1943", "sgl-project/sglang-torchtpu", "unattributed", "hand check v5")
    set_verified("T003", "CUDA", "2026-11-06T08:22:25Z", "https://github.com/vllm-project/vllm", "vllm-project/vllm", "", "hand check v5")
    set_verified("T004", "CUDA", "2026-11-18T17:14:32Z", "https://github.com/vllm-project/vllm/pull/67325", "vllm-project/vllm", "", "hand check v6")
    set_verified("T004", "TPU", "2026-12-08T19:30:54Z", "https://github.com/sgl-project/sglang-torchtpu/pull/2674", "sgl-project/sglang-torchtpu", "other (Carnegie Mellon University)", "hand check v7")
    set_verified("T005", "CUDA", "2026-11-19T01:22:17Z", "https://github.com/vllm-project/vllm/pull/68296", "vllm-project/vllm", "", "hand check v6")
    set_verified("T006", "CUDA", "2026-11-21T16:19:33Z", "https://github.com/vllm-project/vllm/pull/69028", "vllm-project/vllm", "", "hand check v6")
    set_verified("T007", "CUDA", "2026-10-19T10:35:32Z", "https://github.com/vllm-project/vllm", "vllm-project/vllm", "", "hand check v5")
    set_verified("T008", "CUDA", "2026-10-18T08:00:24Z", "https://github.com/sgl-project/sglang", "sgl-project/sglang", "", "hand check v5")
    set_verified("T008", "TPU", "2026-10-20T17:47:08Z", "https://github.com/sgl-project/sglang-torchtpu", "sgl-project/sglang-torchtpu", "unattributed (launch model)", "hand check v5", upper_bound=True)
    set_verified("T009", "CUDA", "2026-10-22T21:56:35Z", "https://github.com/vllm-project/vllm", "vllm-project/vllm", "", "hand check v5")
    set_verified("T010", "CUDA", "2026-12-04T07:02:37Z", "https://github.com/vllm-project/vllm/pull/71117", "vllm-project/vllm", "", "hand check v6")
    set_verified("T010", "TPU", "2026-12-15T02:23:13Z", "https://github.com/sgl-project/sglang-torchtpu/pull/2779", "sgl-project/sglang-torchtpu", "Google", "hand check v7")
    set_verified("T011", "CUDA", "2026-12-04T17:23:16Z", "https://github.com/vllm-project/vllm/pull/71659", "vllm-project/vllm", "", "hand check v6")
    set_verified("T011", "TPU", "2026-12-05T06:16:35Z", "https://github.com/vllm-project/vllm-torchtpu/pull/4178", "vllm-project/vllm-torchtpu", "unattributed", "hand check v6")
    set_verified("T012", "CUDA", "2026-12-18T17:29:55Z", "https://github.com/vllm-project/vllm/pull/75326", "vllm-project/vllm", "", "hand check v7")

    # Recompute relative_gap_h for all verified TPU/Ascend events
    for rid in rel_by_id:
        cuda_ev = ev_by_key.get((rid, "CUDA"))
        if cuda_ev and cuda_ev["status"] == "verified" and cuda_ev["gap_h"] is not None:
            for plat in ("TPU", "Ascend"):
                ev = ev_by_key.get((rid, plat))
                if ev and ev["status"] == "verified" and ev["gap_h"] is not None:
                    ev["relative_gap_h"] = round(ev["gap_h"] - cuda_ev["gap_h"], 1)

    (DATA / "releases.json").write_text(json.dumps(rels, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (DATA / "events.json").write_text(json.dumps(evs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Synced releases ({len(rels)}) and events ({len(evs)}) with verified v4-v7 hand checks.")


if __name__ == "__main__":
    sync_files()
    sync_releases_and_events()
