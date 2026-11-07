"""One-time data migration of 2026-11-07 (schema 2): TPU event kinds, author labels, and the two releases since 2026-10-20.

Run once: python -m scripts.seed_v3. Idempotent (re-running changes nothing). Sources are cited per value; nothing here is a
reviewer label. Pre-checked candidates stay "candidate" until a reviewer labels the issue the first run opens for them.
"""
from tracker import store
from tracker.core import gap_hours
from tracker.pipeline import KINDS, _empty_event, _empty_kind, relative_gaps

SRC_A = "nov4/semi_test/tpu_authorship.csv (analysis A, 2026-11-06; evidence rules: email domain, public org, stated employer)"
# Event author labels for the 10 verified TPU events (frozen series), from analysis A.
AUTHOR_LABELS = {
    "R03": "Google", "R05": "unknown", "R06": "Google", "R10": "Google", "R13": "Google", "R14": "Google",
    "R16": "Google + other (primatrix.ai)", "R17": "Google", "R19": "Google", "R21": "Google",
}
K31_CHECK = "nov4/semi_test/v3/k31_handcheck.md (round 6, assistant check; not reviewer-labelled)"

NEW_RELEASES = [
    dict(release_id="T001", model="Mistral Large 4", lab="Mistral", hf_repo="mistralai/Mistral-Large-4-1T-A52B",
         architecture="MistralLarge4ForConditionalGeneration", model_type="mistral_large4", new_arch=True,
         t0_utc="2026-10-29T14:11:16Z", t0_note="max(HF repo creation 2026-09-30T18:35:13Z, first weight-file commit)",
         hf_created="2026-09-30T18:35:13Z", first_weight_commit="2026-10-29T14:11:16Z", first_seen_by_tracker="2026-11-07",
         weight_gb=1060.6, source="backfill 2026-11-07 (missed by the old created-since window)",
         note="Support so far only in Docker images and docs recipes (vllm#64527); none on main or in a tag as of 2026-11-07."),
    dict(release_id="T002", model="Kimi K3.1", lab="Moonshot", hf_repo="moonshotai/Kimi-K3.1-Pro",
         architecture="KimiK31ForConditionalGeneration", model_type="kimi_k31", new_arch=True,
         t0_utc="2026-11-02T04:13:51Z",
         t0_note=("max(HF repo creation, first weight-file commit). T0 footnote: first public evidence 2026-11-04T15:33:58Z "
                  "(sglang#48413), 59.3 h later; HF discussion #1 absent"),
         hf_created="2026-11-02T04:13:51Z", first_weight_commit="2026-11-02T04:13:51Z", first_seen_by_tracker="2026-11-07",
         weight_gb=1561.3, source="backfill 2026-11-07",
         arch_note=("New `architectures` class, but engines implement it as Kimi K3 + a DSA indexer (SGLang: empty subclass; "
                    "vLLM registry maps it to the K3 class). Reused under the frozen GLM-5.3 / Qwen 3.8 precedent.")),
]


def cand(repo, pr, sha, merged_at, matched, files, kinds_hint, note, author_label=None, authors=()):
    return dict(repo=repo, pr=pr, url=f"https://github.com/{repo}/pull/{pr}", sha=sha, merged_at=merged_at,
                dating_basis="main merge", on_default_branch=True, files_changed=len(files), files=list(files),
                matched=matched, platform_match="path", issue=None, status="candidate", found="2026-11-07T00:00:00Z",
                kind_hints=list(kinds_hint), kinds=[], prechecked=note, author_label=author_label, authors=list(authors))


K31_TPU_AUTHORS = [
    dict(role="PR author", login="niehen6174", name=None, email_domain=None, label="unknown",
         evidence="no rule applies: no public org; profile states no employer"),
    dict(role="commit author", login="niehen6174", name="niehen6174", email_domain="qq.com", label="unknown",
         evidence="email domain qq.com is generic"),
]
K31_CUDA_AUTHORS = [dict(role="PR author", login="sglang-bot", name=None, email_domain="gmail.com", label="unknown",
                         evidence="bot account (no human author)")]
K31_CONTEXT = [
    "niehen6174 also commits as 42087078+niehen6174@users.noreply.github.com ('WenhaoZhang'); trailers use gmail.com addresses",
    "a 'leowhzhang' commit with a radixark.ai email resolves to a different GitHub account (wenhaozhang-netizen): no link",
    "LMSYS TorchTPU blog acknowledgments list 'Wenhao Zhang' under RadixArk (section added 2026-10-21): name match only",
    "sglang#48415 was merged by ispobock (profile: RadixArk); mergers are not authors",
]
DSV41_1741_AUTHORS = [dict(role="commit author", login=None, name="Brian", email_domain="primatrix.ai",
                           label="other (primatrix.ai)", evidence="email domain primatrix.ai")]


def migrate_event(ev):
    if ev["platform"] == "TPU":
        ev.setdefault("kinds", {k: _empty_kind() for k in KINDS})
        ev.setdefault("author_label", None)
        ev.setdefault("authors", [])
        ev.setdefault("author_context", [])
        ev.setdefault("author_source", None)
    ev.setdefault("note", None)
    for c in ev["candidates"]:
        c.setdefault("kind_hints", [])
        c.setdefault("kinds", [])


def main():
    releases, events = store.load("releases"), store.load("events")
    known = set(store.load("known_architectures", []))
    for ev in events:
        migrate_event(ev)
        if ev["platform"] == "TPU" and ev["status"] == "verified" and ev["release_id"] in AUTHOR_LABELS and not ev["author_label"]:
            ev["author_label"], ev["author_source"] = AUTHOR_LABELS[ev["release_id"]], SRC_A
    have = {r["release_id"] for r in releases}
    for r in NEW_RELEASES:
        if r["release_id"] in have:
            continue
        releases.append(dict(r))
        known.add(r["architecture"])
        for p in ("CUDA", "TPU", "Ascend"):
            ev = _empty_event(r["release_id"], p, True)
            migrate_event(ev)
            events.append(ev)
    ev = {(e["release_id"], e["platform"]): e for e in events}
    # Kimi K3.1 (T002): pre-checked candidates; the first run opens their issues for a reviewer
    k31_cuda, k31_tpu, k31_asc = ev[("T002", "CUDA")], ev[("T002", "TPU")], ev[("T002", "Ascend")]
    if not k31_cuda["candidates"]:
        k31_cuda["candidates"].append(cand("sgl-project/sglang", 48415, "61a3c7f2a45f6cfd5fdcec90fd5019d2334c2f0e",
                                           "2026-11-04T18:27:25Z", "KimiK31ForConditionalGeneration",
                                           ["python/sglang/srt/models/kimi_k3.py"], [], K31_CHECK, "unknown", K31_CUDA_AUTHORS))
        k31_cuda["status"] = "candidate"
    if not k31_tpu["candidates"]:
        k31_tpu["candidates"].append(cand(
            "sgl-project/sglang-torchtpu", 1943, "76958c608aca84c787b4962b4870bf18aa2da9ed", "2026-11-05T02:58:02Z",
            "KimiK31ForConditionalGeneration",
            ["sglang_tpu/tpu_platform.py", "sglang_tpu/attention/pallas/dsa_key_store.py",
             "sglang_tpu/attention/pallas/dsa_select_bits.py", "sglang_tpu/attention/pallas/mla_sparse_qblock_tokens.py",
             "sglang_tpu/k3_megakernel/kernel/stages/dsa.py", "test/registered/unit/test_tpu_kimi_k3_1_server.py"],
            ["optimized", "runs"], K31_CHECK + ": enables K3.1 (runs: server test + CI pass) and adds K3.1 Pallas kernels "
                                              "(optimized)", "unknown", K31_TPU_AUTHORS))
        k31_tpu["status"] = "candidate"
        k31_tpu["author_context"] = K31_CONTEXT
    k31_asc["note"] = k31_asc["note"] or ("Out of scope: vllm-ascend#20988 (2026-11-04T16:09:19Z) is a deployment guide "
                                          "using Docker images; vLLM-Ascend v0.30.0 has no K3.1 code.")
    # DeepSeek V4.1 (R04) TPU: first DSV4.1-specific TPU kernels on sglang-torchtpu main (optimized candidate)
    dsv = ev[("R04", "TPU")]
    if not any(c["url"].endswith("/pull/1741") for c in dsv["candidates"]):
        dsv["candidates"].append(cand(
            "sgl-project/sglang-torchtpu", 1741, "d43bf98191a83e96e8aada882a7c6a0972e7fea1", "2026-11-06T00:30:52Z",
            "deepseek_v41 (path)", ["sglang_tpu/.../deepseek_v41/index_selection/*", "test/registered/tpu/unit/test_dsv41_fp8_selection.py"],
            ["optimized"], "nov4/semi_test/v2/summary.md claim f (assistant check): DSV4.1-specific TPU indexer kernels; "
                           "does not enable the model (no runs evidence)", "other (primatrix.ai)", DSV41_1741_AUTHORS))
        if dsv["status"] == "none":
            dsv["status"] = "candidate"
        dsv["note"] = dsv["note"] or ("Out of scope: a full DSV4.1 model exists only in vllm-torchtpu tag "
                                      "xonboard/dsv41-flash/v2 (an onboarding tag, not a release).")
    # Kimi K3 (R12) TPU: validated in sglang-torchtpu at its public launch. Fork history before 2026-10-20 is not counted,
    # so the date is the launch commit (the scope floor) and the cell is an upper bound (the model ran before launch).
    k3 = ev[("R12", "TPU")]
    if not any(c["sha"] == "9a6eef1c8b560375a427e4ea3265c21474be6a49" for c in k3["candidates"]):
        c = cand("sgl-project/sglang-torchtpu", None, "9a6eef1c8b560375a427e4ea3265c21474be6a49", "2026-10-20T17:47:08Z",
                 "Kimi-K3 (validated-models table at launch)", ["sglang_tpu/kimi_k3/", "sglang_tpu/hooks/kda_weights.py",
                                                                 "sglang_tpu/attention_kda_pallas.py"],
                 ["runs", "optimized"], "nov4/semi_test/torchtpu_models.csv (analysis D, assistant check): Kimi-K3 validated "
                 "(CI) at the launch commit with custom TPU code; dated at the 2026-10-20 scope floor; upper bound")
        c["url"] = "https://github.com/sgl-project/sglang-torchtpu/tree/9a6eef1c8b560375a427e4ea3265c21474be6a49"
        c["dating_basis"] = "public launch commit (scope floor 2026-10-20; earlier fork history not counted)"
        c["upper_bound_hint"] = True
        k3["candidates"].append(c)
        if k3["status"] == "none":
            k3["status"] = "candidate"
    ml4 = ev[("T001", "CUDA")]
    ml4["note"] = ml4["note"] or "Out of scope: Docker images and docs recipes only (vllm#64527); no model code on main."
    for e in events:  # gaps of pre-filled kinds (none verified yet) and relative gaps
        r = next(x for x in releases if x["release_id"] == e["release_id"])
        for k in (e.get("kinds") or {}).values():
            if k["status"] == "verified" and k["gap_h"] is None:
                k["gap_h"] = gap_hours(k["event_at"], r["t0_utc"])
    relative_gaps(events)
    store.save("releases", releases)
    store.save("events", events)
    store.save("known_architectures", sorted(known))
    print("releases", len(releases), "events", len(events))


if __name__ == "__main__":
    main()
