"""Polite, cached HTTP GET for scholarly APIs (OpenAlex, Crossref).

Every response is stored as JSON in a cache folder, keyed by URL + query
parameters, so reruns cost no requests and give the same answers.
No name, email or other contact details are sent.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = REPO_ROOT / "data" / "lit_bench" / "cache"
USER_AGENT = "research-skills-lit/0.1"
RETRY_STATUS = {429, 500, 502, 503, 504}


class RateLimited(RuntimeError):
    """The server asked us to wait longer than we are willing to (e.g. a daily quota)."""

    def __init__(self, msg, wait_seconds):
        super().__init__(msg)
        self.wait_seconds = wait_seconds


def _retry_after(resp):
    headers = getattr(resp, "headers", None) or {}
    try:
        return float(headers.get("Retry-After"))
    except (TypeError, ValueError):
        return None


def _secret_params(url):
    """Optional OpenAlex API key from the environment (OPENALEX_API_KEY)."""
    key = os.environ.get("OPENALEX_API_KEY")
    return {"api_key": key} if key and "api.openalex.org" in url else {}


def cache_key(url, params=None):
    """Stable hash of a request: same URL + params (any order) -> same key."""
    blob = json.dumps({"url": url, "params": params or {}}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachedClient:
    """GET JSON with a disk cache, a rate limit, retries with backoff and a timeout.

    A 404 is cached as None (for example a DOI Crossref does not know).
    offline=True never touches the network and raises LookupError on a cache miss.
    getter is injectable so tests can run without the network.
    """

    def __init__(self, cache_dir=DEFAULT_CACHE, max_per_sec=5.0, timeout=20, retries=4,
                 backoff=1.0, getter=None, offline=False, sleep=time.sleep, max_retry_after=60):
        self.cache_dir = Path(cache_dir)
        self.min_interval = 1.0 / max_per_sec
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.getter = getter or requests.get
        self.offline = offline
        self.sleep = sleep
        self.max_retry_after = max_retry_after
        self._last = 0.0
        self.n_network = 0   # requests actually sent (for reporting cost)

    def _path(self, url, params):
        return self.cache_dir / f"{cache_key(url, params)}.json"

    def _wait_turn(self):
        gap = time.monotonic() - self._last
        if gap < self.min_interval:
            self.sleep(self.min_interval - gap)
        self._last = time.monotonic()

    def get_json(self, url, params=None):
        params = dict(params or {})
        path = self._path(url, params)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        if self.offline:
            raise LookupError(f"not cached: {url} {params}")
        sent = {**params, **_secret_params(url)}   # never part of the cache key or file
        last_err = None
        for attempt in range(self.retries + 1):
            if attempt:
                self.sleep(self.backoff * 2 ** (attempt - 1))
            self._wait_turn()
            self.n_network += 1
            try:
                r = self.getter(url, params=sent, timeout=self.timeout,
                                headers={"User-Agent": USER_AGENT})
            except requests.RequestException as e:
                last_err = e
                continue
            if r.status_code == 404:
                data = None
            elif r.status_code in RETRY_STATUS:
                wait = _retry_after(r)
                if wait is not None and wait > self.max_retry_after:
                    raise RateLimited(f"{url}: HTTP {r.status_code}, server asks to wait "
                                      f"{wait:.0f}s (quota exhausted?)", wait)
                last_err = RuntimeError(f"HTTP {r.status_code}")
                continue
            else:
                r.raise_for_status()
                data = r.json()
            self._store(path, url, params, data)
            return data
        raise RuntimeError(f"giving up on {url} {params}: {last_err}")

    def _store(self, path, url, params, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"url": url, "params": params, "response": data},
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
