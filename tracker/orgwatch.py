"""Org watch: add the Hugging Face org of any lab that enters OpenRouter's top open-weight models, and log the change.

OpenRouter publishes no usage ranking through a free API; the only free source is the ranking page (archived or live), which
exposes the overall top 20. So the check reads the ranked model slugs it can see (top `top_n`, here at most 20 of the overall
list), keeps the open-weight ones (the live /api/v1/models listing gives `hugging_face_id`), and adds each HF org that is not
in cfg["orgs"]. Every change is appended to data/org_changes.json: date, org, evidence slug and rank. Orgs are never removed.
"""
import re

from . import store


def open_orgs(ranked_slugs, or_models, top_n=50):
    """[(org, slug, rank)] for the open-weight models among the first top_n ranked slugs (first rank per org)."""
    hf = {}
    for m in or_models:
        if m.get("hugging_face_id"):
            hf[m.get("canonical_slug") or m.get("id")] = m["hugging_face_id"]
            hf.setdefault(m.get("id"), m["hugging_face_id"])
    seen, out = set(), []
    for rank, slug in enumerate(ranked_slugs[:top_n], 1):
        repo = hf.get(slug)
        if not repo:
            continue
        org = repo.split("/")[0]
        if org.lower() not in seen:
            seen.add(org.lower())
            out.append((org, slug, rank))
    return out


def update_orgs(cfg, ranked_slugs, or_models, today, log=print, top_n=50, save=True):
    """Adds new orgs to cfg["orgs"] and cfg["lab_names"]; returns the list of change records (also persisted)."""
    have = {o.lower() for o in cfg["orgs"]}
    changes = []
    for org, slug, rank in open_orgs(ranked_slugs, or_models, top_n):
        if org.lower() in have:
            continue
        cfg["orgs"].append(org)
        cfg.setdefault("lab_names", {}).setdefault(org, org)
        have.add(org.lower())
        changes.append(dict(date=today, action="add_org", org=org, evidence_slug=slug, rank_seen=rank, source="openrouter ranking (top 20 visible)"))
        log(f"[orgwatch] added org {org} (slug {slug}, rank {rank})")
    if changes and save:
        store.save("org_changes", (store.load("org_changes", []) or []) + changes)
    return changes


_SLUG = re.compile(r'"model_permaslug"\s*:\s*"([^"]+)"')


def ranked_slugs_from_html(html):
    """Slugs in order of total tokens when the page embeds token rows; otherwise in order of first appearance."""
    tok = {}
    for m in re.finditer(r'\{[^{}]*"model_permaslug"\s*:\s*"([^"]+)"[^{}]*\}', html):
        blob = m.group(0)
        n = sum(int(x) for x in re.findall(r'"total_(?:prompt|completion)_tokens"\s*:\s*(\d+)', blob))
        tok[m.group(1)] = tok.get(m.group(1), 0) + n
    if tok and any(tok.values()):
        return [s for s, _ in sorted(tok.items(), key=lambda x: -x[1])]
    out = []
    for s in _SLUG.findall(html):
        if s not in out:
            out.append(s)
    return out
