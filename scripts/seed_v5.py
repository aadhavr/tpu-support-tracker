"""One-time data migration of 2026-11-27 (schema unchanged): org watch result, releases and events found by nov4/semi_test/v5.

Run once: python -m scripts.seed_v5. Idempotent. Every value cites its source; nothing here is a reviewer label, so all new
events stay "candidate" (shown as provisional) until a reviewer labels their issues. Evidence: nov4/semi_test/v5/ (files named per entry).
"""
import json
import os

from tracker import orgwatch, store
from tracker.pipeline import _empty_event, relative_gaps
from scripts.seed_v3 import cand, migrate_event

V5 = "nov4/semi_test/v5/"
TOP20_SLUGS = ["deepseek/deepseek-v4.1-flash-20261017", "tencent/hy4-20261104", "z-ai/glm-5.3-flash-20260826", "stepfun/step-5-preview-20261008",
               "moonshotai/kimi-k3.1-pro-20261023", "minimax/minimax-m3.1-flash-20261019", "xiaomi/mimo-v2.6-flash-20260921",
               "nvidia/nemotron-3-ultra-550b-a55b-20260604", "baidu/ernie-5.5-flash-preview-20261110", "tencent/hy4-flash-20261116"]
OR_STUB = [dict(canonical_slug=s, hugging_face_id=h) for s, h in [
    ("deepseek/deepseek-v4.1-flash-20261017", "deepseek-ai/DeepSeek-V4.1-Flash"), ("tencent/hy4-20261104", "tencent/Hy4"),
    ("z-ai/glm-5.3-flash-20260826", "zai-org/GLM-5.3-Flash"), ("stepfun/step-5-preview-20261008", "stepfun-ai/Step-5-Preview"),
    ("moonshotai/kimi-k3.1-pro-20261023", "moonshotai/Kimi-K3.1-Pro"), ("minimax/minimax-m3.1-flash-20261019", "MiniMaxAI/MiniMax-M3.1-Flash"),
    ("xiaomi/mimo-v2.6-flash-20260921", "XiaomiMiMo/MiMo-V2.6-Flash"), ("nvidia/nemotron-3-ultra-550b-a55b-20260604", "nvidia/Nemotron-3-Ultra"),
    ("baidu/ernie-5.5-flash-preview-20261110", "baidu/ERNIE-5.5-Flash-Preview"), ("tencent/hy4-flash-20261116", "tencent/Hy4-flash")]]

REL = [
    dict(release_id="T003", model="ERNIE-5.5-Flash", lab="baidu", hf_repo="baidu/ERNIE-5.5-Flash-Base-BF16", architecture="Ernie5_5_MoeForCausalLM",
         model_type="ernie5_5_moe", new_arch=True, t0_utc="2026-10-30T04:54:13Z",
         t0_note="first weight upload (repo created 2026-10-21T05:04:01Z with an 'initial commit'); Preview repos 2026-11-23", hf_created="2026-10-21T05:04:01Z",
         first_weight_commit="2026-10-30T04:54:13Z", first_seen_by_tracker="2026-11-27", weight_gb=286.0, source="v5 backfill (baidu not in the org list before)"),
    dict(release_id="T004", model="Inkling-2-Small", lab="thinkingmachines", hf_repo="thinkingmachines/Inkling-2-Small", architecture="Inkling2ForConditionalGeneration",
         model_type="inkling2", new_arch=True, t0_utc="2026-11-12T19:53:15Z",
         t0_note="first public commit 'upload model' (repo created 2026-11-04T19:51:05Z, private until then)", hf_created="2026-11-04T19:51:05Z",
         first_weight_commit="2026-11-12T19:53:15Z", first_seen_by_tracker="2026-11-27", weight_gb=594.0, source="v5 backfill"),
    dict(release_id="T005", model="Hy4-flash", lab="Tencent", hf_repo="tencent/Hy4-flash", architecture="HYV4FlashForConditionalGeneration",
         model_type="hy_v4_flash", new_arch=True, t0_utc="2026-11-17T13:19:30Z",
         t0_note="oldest commit in the public commit list (repo created 2026-11-17T03:44:46Z)", hf_created="2026-11-17T03:44:46Z",
         first_weight_commit="2026-11-17T13:19:30Z", first_seen_by_tracker="2026-11-27", weight_gb=220.0, source="v5 backfill"),
    dict(release_id="T006", model="Inkling-2-Mini", lab="thinkingmachines", hf_repo="thinkingmachines/Inkling-2-Mini", architecture="Inkling2LoopForConditionalGeneration",
         model_type="inkling2_loop", new_arch=True, t0_utc="2026-11-20T22:02:14Z",
         t0_note="first public commit 'upload model' (repo created 2026-11-17T00:26:57Z)", hf_created="2026-11-17T00:26:57Z",
         first_weight_commit="2026-11-20T22:02:14Z", first_seen_by_tracker="2026-11-27", weight_gb=26.0, source="v5 backfill"),
    dict(release_id="T007", model="Step-5 Preview", lab="StepFun", hf_repo="stepfun-ai/Step-5-Preview", architecture="Step5ForConditionalGeneration",
         model_type="step5_vl", new_arch=True, t0_utc="2026-09-20T03:51:34Z", t0_note="v4 t3_screen.csv (discussion #1 same day)",
         hf_created="2026-09-20T03:51:34Z", first_weight_commit="2026-09-20T03:51:34Z", first_seen_by_tracker="2026-11-27", weight_gb=1200.0,
         source="v5 backfill; T0 is before new_arch_since, so it is outside the scorecard"),
]
CAND = {  # (release, platform): (repo, pr, sha, merged_at, matched, files, kinds, note, label, authors)
    ("T001", "CUDA"): ("vllm-project/vllm", 64534, "25e9f7b3f2", "2026-11-13T15:05:05Z", "mistral_large4", ["vllm/models/mistral/mistral_large4/"], [],
                       "[Model] Add Mistral Large 4; GitHub commit search (v5/raw/search_cuda_commits.json); earlier vllm#64527 is a docs recipe only", "unknown", []),
    ("T003", "CUDA"): ("sgl-project/sglang", 48547, "ed61eca15f", "2026-11-06T08:22:25Z", "Ernie5_5_MoeForCausalLM", ["python/sglang/srt/models/ernie55.py"], [],
                       "[Feat] model: Support ERNIE 5.5 Flash; v5/raw/search_cuda_commits.json", "unknown", []),
    ("T004", "CUDA"): ("vllm-project/vllm", 67325, "abb8194dc3", "2026-11-18T17:14:32Z", "Inkling2ForConditionalGeneration", ["vllm/models/inkling2/"], [],
                       "[Model] Add Inkling 2 Small for Blackwell; v5/raw/search_cuda_commits.json (recipe #67319 of 2026-11-12 is docs only; SGLang#50186 merged 2026-11-19T15:35:20Z)", "other", []),
    ("T005", "CUDA"): ("vllm-project/vllm", 68296, "b067b6f6fa", "2026-11-19T01:22:17Z", "HYV4FlashForConditionalGeneration", ["vllm/models/hy_v4_flash/"], [],
                       "[Model] Add HY4 Flash and multimodal support; v5/raw/search_round2.json", "unknown", []),
    ("T006", "CUDA"): ("vllm-project/vllm", 69028, "ab18334a4f", "2026-11-21T16:19:33Z", "Inkling2LoopForConditionalGeneration", ["vllm/models/inkling2/"], [],
                       "[Model] Add Inkling 2 Mini; v5/raw/search_round2.json", "other", []),
    ("T007", "CUDA"): ("vllm-project/vllm", 61727, None, "2026-10-19T10:35:32Z", "Step5ForConditionalGeneration", ["vllm/models/step5/"], [],
                       "v4 t3_screen.csv (assistant check)", "unknown", []),
    ("T007", "Ascend"): ("vllm-project/vllm-ascend", 20946, "4c83031626", "2026-11-18T12:20:42Z", "Step5ForConditionalGeneration",
                         ["vllm_ascend/models/step5/model.py", "vllm_ascend/models/step5/vl.py"], [],
                         "[Feature][Model] Support Step-5-Preview on Ascend (950DT only); v5/raw/ascend_step5_paths.json", "other (huawei.com)",
                         [dict(role="commit author", login=None, name="yulinfeng2", email_domain="huawei.com", label="other (huawei.com)", evidence="email domain huawei.com")]),
    ("R04", "TPU"): ("sgl-project/sglang-torchtpu", 2101, "1788e200c6d8f0e41f7a490336f339c980df3576", "2026-11-16T17:07:58Z", "deepseek_v41 (model, recipe, nightly gate)",
                     ["sglang_tpu/models/deepseek_v41/", "benchmark/tpu/recipe/configs/deepseek_v41_flash.py", "test/registered/tpu/nightly-accuracy/test_tpu_deepseek_v41_flash_gsm8k.py",
                      ".github/workflows/accuracy-test-tpu.yml"], ["runs", "optimized"],
                     "[TPU] DeepSeek-V4.1 Flash text model (PR1); read in full (34 files): model code, launch recipe, nightly GSM8K gate (baseline 0.971 'measured on TPU'); "
                     "v5/raw/patches/sgl-project_sglang-torchtpu_1788e200c6d8.patch. Self-merged by JamesBrianD.",
                     "Google + other (primatrix.ai)",
                     [dict(role="commit author", login="JamesBrianD", name="Brian", email_domain="primatrix.ai", label="other (primatrix.ai)", evidence="email domain primatrix.ai")]
                     + [dict(role="co-author", login=None, name=n, email_domain="google.com", label="Google", evidence="email domain google.com")
                        for n in ("Jimmy Tsai", "Richard Liu", "sixiang-google", "Weida Hong", "Wenqin Yang", "yuyanpeng-google")]),
}
NOTES = {
    ("T001", "TPU"): "Open, unmerged: vllm-torchtpu#2581 '[Model][Mistral Large 4] Add Mistral Large 4' (author gnovack; gmail address, no org, no employer on profile = unknown), opened 2026-10-29; none on any main as of 2026-11-27.",
    ("T004", "TPU"): "No TPU code on main. Cookbook config names Docker image lmsysorg/sglang:dev-inkling-2-small-tpu (excluded). Open: sglang-torchtpu#2162 (Bob-Chen222, label other: Carnegie Mellon University), vllm-torchtpu#3651-3653 (hashkanna, unknown).",
    ("T005", "TPU"): "No TPU PR or code found for Hy4-flash in the four TPU repos as of 2026-11-27.",
    ("T003", "TPU"): "None. sglang-torchtpu carries ernie55.py only through the upstream sync (not a TPU path); no TPU recipe, test or PR.",
    ("T006", "TPU"): "No TPU code on main; open PRs vllm-torchtpu#3652/#3653 (hashkanna) add Inkling2Loop ops and a reference model.",
    ("T007", "TPU"): "None on any TPU engine's main or in any PR found as of 2026-11-27.",
    ("R04", "CUDA"): None,
}


def main():
    cfg = json.load(open(os.path.join(store.ROOT, "config.json")))
    changes = orgwatch.update_orgs(cfg, TOP20_SLUGS, OR_STUB, "2026-11-27", save=False)
    done = {c["org"] for c in (store.load("org_changes", []) or [])}
    changes = [c for c in changes if c["org"] not in done]
    if changes:
        store.save("org_changes", (store.load("org_changes", []) or []) + changes)
    json.dump(cfg, open(os.path.join(store.ROOT, "config.json"), "w"), indent=1)
    open(os.path.join(store.ROOT, "config.json"), "a").write("\n")
    releases, events = store.load("releases"), store.load("events")
    known = set(store.load("known_architectures", []))
    have = {r["release_id"] for r in releases}
    for r in REL:
        if r["release_id"] in have:
            continue
        releases.append(dict(r)); known.add(r["architecture"])
        for p in ("CUDA", "TPU", "Ascend"):
            e = _empty_event(r["release_id"], p, True); migrate_event(e); events.append(e)
    ev = {(e["release_id"], e["platform"]): e for e in events}
    for (rid, p), (repo, pr, sha, at, matched, files, kinds, note, label, authors) in CAND.items():
        e = ev[(rid, p)]
        if any(c["url"].endswith(f"/pull/{pr}") for c in e["candidates"]):
            continue
        c = cand(repo, pr, sha, at, matched, files, kinds, V5 + " (assistant check, not reviewer-labelled): " + note, label, authors)
        e["candidates"].append(c)
        if e["status"] == "none":
            e["status"] = "candidate"
    for k, n in NOTES.items():
        if n and not ev[k].get("note"):
            ev[k]["note"] = n
    relative_gaps(events)
    store.save("releases", releases); store.save("events", events); store.save("known_architectures", sorted(known))
    print("orgs", len(cfg["orgs"]), "releases", len(releases), "events", len(events), "org changes", len(changes))


if __name__ == "__main__":
    main()
