"""JSON data files under data/ and dated summary snapshots under data/snapshots/."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SNAP = os.path.join(DATA, "snapshots")

# Fields compared to decide whether a new dated snapshot is needed.
CORE_KEYS = ("tpu_minus_cuda", "ascend_minus_cuda", "absolute", "tpu_trend")


def path(name):
    return os.path.join(DATA, name + ".json")


def load(name, default=None):
    p = path(name)
    if not os.path.exists(p):
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(name, obj):
    os.makedirs(DATA, exist_ok=True)
    with open(path(name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, sort_keys=False)
        f.write("\n")


def list_snapshots():
    if not os.path.isdir(SNAP):
        return []
    return sorted(f for f in os.listdir(SNAP) if f.endswith(".json") and os.path.isfile(os.path.join(SNAP, f)))


def latest_snapshot():
    s = list_snapshots()
    if not s:
        return None
    with open(os.path.join(SNAP, s[-1]), encoding="utf-8") as f:
        return json.load(f)


def write_snapshot(date, summary, force=False):
    """Write data/snapshots/<date>.json if forced or if the core numbers differ from the latest snapshot.

    Existing snapshot files are never overwritten (they are citable fixed numbers)."""
    os.makedirs(SNAP, exist_ok=True)
    target = os.path.join(SNAP, date + ".json")
    if os.path.exists(target):
        return False
    prev = latest_snapshot()
    if not force and prev is not None and all(prev.get(k) == summary.get(k) for k in CORE_KEYS):
        return False
    with open(target, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return True


def write_dated(name, date, obj):
    """data/snapshots/<name>/<date>.json (a subdirectory, so the summary snapshot list is unaffected);
    never overwrites an existing dated file."""
    d = os.path.join(SNAP, name)
    os.makedirs(d, exist_ok=True)
    target = os.path.join(d, f"{date}.json")
    if os.path.exists(target):
        return False
    with open(target, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return True
