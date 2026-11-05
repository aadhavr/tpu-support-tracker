"""Headline numbers from verified events only."""
from .core import median, parse_ts, spearman_bootstrap_ci

SCOPE = ("Measures first platform-specific support; models may run earlier via shared model code "
         "(vllm-ascend, ROCm/HIP, vLLM torch_xla TPU), which this method cannot detect.")
SCHEMA_VERSION = 1


def _r(x, d=1):
    return None if x is None else round(x, d)


def build_summary(releases, events, as_of, threshold_days=14, also_days=30, resamples=10000, seed=20261104):
    rel = {r["release_id"]: r for r in releases}
    new = {k for k, r in rel.items() if r["new_arch"]}
    ver = {(e["release_id"], e["platform"]): e for e in events if e["status"] == "verified"}

    def rel_block(p):
        vals = [(rid, ver[(rid, p)]["relative_gap_h"], ver[(rid, p)]["upper_bound"])
                for rid in sorted(new) if (rid, p) in ver and ver[(rid, p)].get("relative_gap_h") is not None]
        m = median([v for _, v, _ in vals])
        return dict(median_h=_r(m), median_days=_r(m / 24 if m is not None else None), n=len(vals),
                    n_upper_bound=sum(1 for _, _, u in vals if u),
                    gt_24h=sum(1 for _, v, _ in vals if v > 24))

    absolute = {}
    for p in ("CUDA", "TPU", "Ascend"):
        vals = [ver[(rid, p)]["gap_h"] for rid in sorted(new) if (rid, p) in ver]
        m = median(vals)
        absolute[p] = dict(median_h=_r(m), median_days=_r(m / 24 if m is not None else None), n=len(vals))

    # Pairs in release-id order (the frozen method's order; the bootstrap draw depends on it).
    pts = [(parse_ts(rel[rid]["t0_utc"]).timestamp(), ver[(rid, "TPU")]["gap_h"])
           for rid in sorted(new) if (rid, "TPU") in ver]
    n, rho, lo, hi = spearman_bootstrap_ci([a for a, _ in pts], [b for _, b in pts], resamples=resamples, seed=seed)

    fast = {}
    for d in (threshold_days, also_days):
        fast[str(d)] = sorted(rid for rid in new if (rid, "TPU") in ver and rel[rid]["lab"] != "Google"
                              and ver[(rid, "TPU")]["gap_h"] is not None and ver[(rid, "TPU")]["gap_h"] < d * 24)
    return dict(
        schema_version=SCHEMA_VERSION,
        last_updated=as_of,
        basis="verified events only; new-architecture releases",
        scope=SCOPE,
        n_new_arch_releases=len(new),
        tpu_minus_cuda=rel_block("TPU"),
        ascend_minus_cuda=rel_block("Ascend"),
        absolute=absolute,
        tpu_trend=dict(metric="Spearman rho, release date (T0) vs days to first TPU-specific support",
                       n=n, rho=rho, ci90=[lo, hi], resamples=resamples, seed=seed),
        threshold_days=threshold_days,
        non_google_tpu_below_threshold={k: v for k, v in fast.items()},
    )
