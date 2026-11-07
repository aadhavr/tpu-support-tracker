"""Pure helpers: path tokenizer, dating rule, gaps, statistics. Standard library only."""
import math
import random
import re
from datetime import datetime, timezone

# ---------------------------------------------------------------- path tokens
# Paths are split on / _ - . = , and space; a platform matches only on a WHOLE token.
# Substring matching is a known bug: 'output' contains 'tpu', 'input' contains 'npu'.
_SPLIT = re.compile(r"[/_\-.=, ]+")
PLATFORM_TOKENS = {
    "TPU": {"tpu", "jax", "pallas", "torchtpu"},
    "Ascend": {"ascend", "npu"},
}


def path_tokens(path):
    """Lower-cased tokens of a file path."""
    return [t for t in _SPLIT.split(path.lower()) if t]


def path_matches_platform(path, platform, cuda_model_dirs=()):
    """True if the path counts for the platform.

    TPU / Ascend: a whole path token must be one of the platform tokens.
    CUDA: any file under one of the repo's model directories.
    """
    if platform == "CUDA":
        p = path.lstrip("/")
        return any(p == d or p.startswith(d.rstrip("/") + "/") for d in cuda_model_dirs)
    toks = set(path_tokens(path))
    return bool(toks & PLATFORM_TOKENS[platform])


# ---------------------------------------------------------------- time
def parse_ts(s):
    """Parse an ISO-8601 timestamp to an aware UTC datetime (None passes through)."""
    if s is None or s == "":
        return None
    if isinstance(s, datetime):
        return s.astimezone(timezone.utc)
    s = s.strip().replace("Z", "+00:00")
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def support_date(main_merge_at=None, first_tag_at=None):
    """Dating rule: the earlier of (merge to main) or (first tagged release containing the commit).

    Either input may be None (e.g. a release-branch commit never merged to main, or no tag yet).
    Returns (datetime or None, basis string)."""
    m, t = parse_ts(main_merge_at), parse_ts(first_tag_at)
    if m is None and t is None:
        return None, "none"
    if t is None or (m is not None and m <= t):
        return m, "main merge"
    return t, "first tag"


def gap_hours(event_at, t0):
    """Gap = support time - T0, in hours, rounded to 0.1 h. Negative = support before release."""
    e, z = parse_ts(event_at), parse_ts(t0)
    if e is None or z is None:
        return None
    return round((e - z).total_seconds() / 3600.0, 1)


def relative_gap_hours(platform_gap_h, cuda_gap_h):
    """Relative gap = platform gap - CUDA gap for the same release (independent of T0)."""
    if platform_gap_h is None or cuda_gap_h is None:
        return None
    return round(platform_gap_h - cuda_gap_h, 1)


# ---------------------------------------------------------------- statistics
def median(xs):
    xs = sorted(x for x in xs if x is not None)
    n = len(xs)
    if n == 0:
        return None
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _ranks(a):
    order = sorted(range(len(a)), key=lambda i: a[i])
    r = [0.0] * len(a)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties; NaN if undefined."""
    n = len(x)
    if n < 2:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def spearman_bootstrap_ci(x, y, resamples=10000, seed=20261104, level=0.90):
    """Spearman rho and a percentile bootstrap CI (pairs resampled with replacement).

    Matches the frozen method: random.Random(seed); undefined resamples dropped;
    lower = sorted[int(0.05*B)], upper = sorted[int(0.95*B) - 1] for level 0.90.
    Returns (n, rho, lo, hi), rounded to 3 decimals; None values if n < 4."""
    n = len(x)
    if n < 4:
        return n, None, None, None
    rng = random.Random(seed)
    bs = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        v = spearman([x[i] for i in idx], [y[i] for i in idx])
        if v == v:
            bs.append(v)
    bs.sort()
    a = (1 - level) / 2
    lo = bs[int(a * len(bs))]
    hi = bs[int((1 - a) * len(bs)) - 1]
    return n, round(spearman(x, y), 3), round(lo, 3), round(hi, 3)
