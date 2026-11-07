"""Author labels for support events, from the frozen evidence rules only.

Allowed evidence, per person (PR author and commit authors, plus Co-authored-by trailers; committers and mergers are NOT authors):
  1. commit email domain;
  2. public GitHub org membership;
  3. a GitHub profile that states the employer (company field or bio);
  plus the same-account link: a GitHub account that commits with an identifying email on the same PR carries that label.
Anything else is "unknown". Names, blog acknowledgments, other accounts with a similar name and mergers go to a separate
context-only list and never set a label.

Labels: Google / model lab / Inferact / RadixArk / other (<evidence>) / unknown. Event label = the distinct known labels of
its authors joined with " + " (unknown authors are listed per person but do not add to the event label), or "unknown".
"""
import re

GENERIC_DOMAINS = {"gmail.com", "googlemail.com", "qq.com", "163.com", "126.com", "outlook.com", "hotmail.com", "live.com",
                   "yahoo.com", "icloud.com", "me.com", "foxmail.com", "proton.me", "protonmail.com", "sina.com", "aliyun.com",
                   "users.noreply.github.com", "noreply.github.com"}

# employer -> (email domains, public GitHub orgs, profile words)
EMPLOYERS = {
    "Google": ({"google.com"}, {"google", "googlecloudplatform", "google-deepmind", "google-research"}, {"google", "deepmind"}),
    "Inferact": ({"inferact.ai"}, {"inferact"}, {"inferact"}),
    "RadixArk": ({"radixark.ai"}, {"radixark"}, {"radixark"}),
}
# model labs (label "model lab"); the release's own lab is noted in the evidence
LABS = {
    "DeepSeek": ({"deepseek.com"}, {"deepseek-ai"}, {"deepseek"}),
    "Qwen (Alibaba)": ({"alibaba-inc.com", "alibaba.com", "taobao.com"}, {"qwenlm", "alibaba"}, {"alibaba", "qwen"}),
    "Zhipu (Z.ai)": ({"z.ai", "zhipuai.cn", "zhipu.ai"}, {"zai-org", "thudm"}, {"zhipu", "z.ai"}),
    "Moonshot": ({"moonshot.cn", "moonshot.ai", "msh.team"}, {"moonshotai"}, {"moonshot"}),
    "MiniMax": ({"minimaxi.com", "minimax.io", "minimax.chat"}, {"minimax-ai"}, {"minimax"}),
    "Mistral": ({"mistral.ai"}, {"mistralai"}, {"mistral"}),
    "OpenAI": ({"openai.com"}, {"openai"}, {"openai"}),
    "Meta": ({"meta.com", "fb.com"}, {"meta-llama", "facebookresearch"}, {"meta"}),
}
# Orgs that are open-source projects, not employers: membership says nothing about who pays the author.
PROJECT_ORGS = {"sgl-project", "vllm-project", "pytorch", "huggingface", "lm-sys", "google-pytorch"}
BOT = re.compile(r"(\[bot\]$|-bot$|^bot-|^github-actions|^dependabot)", re.I)


def _domain(email):
    if not email or "@" not in email:
        return None
    d = email.rsplit("@", 1)[1].lower().strip(">")
    return d


def _words(text):
    return set(re.findall(r"[a-z0-9.]+", (text or "").lower().replace("@", " ")))


def classify_identity(email=None, orgs=(), company=None, bio=None, login=None, is_bot=False):
    """One person. Returns (label, evidence). Order: bot, email domain, public org, stated employer."""
    if is_bot or (login and BOT.search(login)):
        return "unknown", "bot account (no human author)"
    d = _domain(email)
    groups = [("model lab", k, v) for k, v in LABS.items()] + [(k, k, v) for k, v in EMPLOYERS.items()]
    if d and d not in GENERIC_DOMAINS and not d.endswith(".internal") and not d.endswith(".local"):
        for label, name, (doms, _, _) in groups:
            if d in doms or any(d.endswith("." + x) for x in doms):
                return label, f"email domain {d}" + (f" ({name})" if label == "model lab" else "")
        return f"other ({d})", f"email domain {d}"
    lo = {o.lower() for o in orgs or ()} - PROJECT_ORGS
    for label, name, (_, ors, _) in groups:
        if lo & ors:
            return label, f"public org {sorted(lo & ors)[0]}" + (f" ({name})" if label == "model lab" else "")
    stated = _words(company) | _words(bio)
    if company or bio:
        for label, name, (_, _, words) in groups:
            if stated & words:
                return label, f'profile states employer: "{(company or bio).strip()}"'
    return "unknown", "no rule applies" + (f" (email domain {d} is generic or local)" if d else "")


def event_label(people):
    """people: list of dicts with 'label'. Distinct known labels, Google first, else 'unknown'."""
    known = sorted({p["label"] for p in people if p["label"] != "unknown"}, key=lambda x: (x != "Google", x))
    return " + ".join(known) if known else "unknown"


def same_account_link(people):
    """Same-account rule: an account (login) labelled from one commit email carries that label to its other rows."""
    by_login = {}
    for p in people:
        if p.get("login") and p["label"] != "unknown":
            by_login.setdefault(p["login"], p)
    for p in people:
        q = by_login.get(p.get("login"))
        if p["label"] == "unknown" and q is not None and "bot" not in p["evidence"]:
            p["label"], p["evidence"] = q["label"], f"same GitHub account ({p['login']}) commits with {q['evidence']}"
    return people


def fetch_people(gh, repo, pr=None, sha=None):
    """Authors of a PR (author + commit authors + co-author trailers) or of a single commit. Network: GitHub REST."""
    rows, profiles = [], {}

    def prof(login):
        if login not in profiles:
            try:
                u = gh.get(f"/users/{login}")
                o = [x["login"] for x in gh.get(f"/users/{login}/orgs")]
                profiles[login] = (u.get("company"), u.get("bio"), o, u.get("type") == "Bot")
            except Exception:  # noqa: BLE001
                profiles[login] = (None, None, [], False)
        return profiles[login]

    def add(role, login, name, email):
        company, bio, orgs, bot = prof(login) if login else (None, None, [], False)
        label, ev = classify_identity(email, orgs, company, bio, login, bot)
        rows.append(dict(role=role, login=login, name=name, email_domain=_domain(email), label=label, evidence=ev))

    commits = []
    if pr:
        p = gh.get(f"/repos/{repo}/pulls/{pr}")
        add("PR author", p["user"]["login"], None, None)
        commits = gh.get_paged(f"/repos/{repo}/pulls/{pr}/commits", {}, max_pages=3)
    elif sha:
        commits = [gh.get(f"/repos/{repo}/commits/{sha}")]
    for c in commits:
        a = c["commit"]["author"]
        add("commit author", (c.get("author") or {}).get("login"), a.get("name"), a.get("email"))
        for m in re.finditer(r"^Co-authored-by:\s*(.+?)\s*<([^>]+)>", c["commit"].get("message", ""), re.M | re.I):
            add("co-author (trailer)", None, m.group(1), m.group(2))
    rows = same_account_link(rows)
    # de-duplicate identical rows
    seen, out = set(), []
    for r in rows:
        k = (r["role"], r["login"], r["email_domain"], r["label"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out
