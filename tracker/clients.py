"""Minimal Hugging Face and GitHub REST clients (standard library only).

No personal data is sent: the User-Agent is a fixed project string and GitHub calls use GITHUB_TOKEN only."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "tpu-support-tracker (+https://github.com/aadhavr/tpu-support-tracker)"


def _get_json(url, headers=None, retries=3):
    h = {"User-Agent": UA, "Accept": "application/json"}
    h.update(headers or {})
    last = None
    for a in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return json.load(r), dict(r.headers)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 410, 422):
                raise
            last = e
        except Exception as e:  # network hiccup
            last = e
        time.sleep(3 * (a + 1))
    raise last


# ---------------------------------------------------------------- Hugging Face
class HF:
    BASE = "https://huggingface.co"

    def list_models(self, author, limit=100, sort="createdAt"):
        """Newest first by `sort` (createdAt or lastModified), with config (architectures, model_type) expanded."""
        q = urllib.parse.urlencode([("author", author), ("sort", sort), ("direction", -1), ("limit", limit),
                                    ("expand[]", "config"), ("expand[]", "createdAt"), ("expand[]", "lastModified")])
        data, _ = _get_json(f"{self.BASE}/api/models?{q}")
        return data

    def model_info(self, repo):
        data, _ = _get_json(f"{self.BASE}/api/models/{repo}?blobs=true")
        return data

    def config_architectures(self, repo):
        try:
            data, _ = _get_json(f"{self.BASE}/{repo}/raw/main/config.json")
            return data.get("architectures") or []
        except urllib.error.HTTPError:
            return []

    def config_arch_and_type(self, repo):
        try:
            data, _ = _get_json(f"{self.BASE}/{repo}/raw/main/config.json")
            return data.get("architectures") or [], data.get("model_type")
        except urllib.error.HTTPError:
            return [], None

    def commits(self, repo):
        data, _ = _get_json(f"{self.BASE}/api/models/{repo}/commits/main")
        return data

    def tree(self, repo, rev):
        data, _ = _get_json(f"{self.BASE}/api/models/{repo}/tree/{rev}?recursive=true")
        return data


# ---------------------------------------------------------------- GitHub
class GitHub:
    API = "https://api.github.com"

    def __init__(self, token=None, repo=None, dry_run=False, log=print):
        self.token = token or os.environ.get("GITHUB_TOKEN")
        self.repo = repo or os.environ.get("GITHUB_REPOSITORY")
        self.dry_run = dry_run
        self.log = log
        self.calls = 0

    def _h(self):
        h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def get(self, path, params=None):
        url = path if path.startswith("http") else self.API + path
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        self.calls += 1
        data, _ = _get_json(url, self._h())
        return data

    def get_paged(self, path, params=None, max_pages=10):
        params = dict(params or {}, per_page=100)
        out = []
        for page in range(1, max_pages + 1):
            params["page"] = page
            chunk = self.get(path, params)
            out.extend(chunk)
            if len(chunk) < 100:
                break
        return out

    def _send(self, method, path, body):
        if self.dry_run:
            self.log(f"[dry-run] {method} {path} {json.dumps(body)[:300]}")
            return {"number": None, "dry_run": True}
        req = urllib.request.Request(self.API + path, data=json.dumps(body).encode(), method=method,
                                     headers=dict(self._h(), **{"User-Agent": UA, "Content-Type": "application/json"}))
        self.calls += 1
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)

    # repo-scoped helpers (the tracker's own repo)
    def ensure_label(self, name, color, description=""):
        try:
            self.get(f"/repos/{self.repo}/labels/{urllib.parse.quote(name)}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            self._send("POST", f"/repos/{self.repo}/labels", dict(name=name, color=color, description=description))

    def create_issue(self, title, body, labels):
        return self._send("POST", f"/repos/{self.repo}/issues", dict(title=title, body=body, labels=labels))

    def issue(self, number):
        return self.get(f"/repos/{self.repo}/issues/{number}")
