import json

import pytest
import requests

from research_skills.lit.fetch import USER_AGENT, CachedClient, cache_key


class Resp:
    def __init__(self, status, data=None):
        self.status_code = status
        self._data = data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def make(tmp_path, replies, **kw):
    """Client whose getter returns the queued replies in order and records calls."""
    calls = []
    queue = list(replies)

    def getter(url, params=None, timeout=None, headers=None):
        calls.append({"url": url, "params": params, "timeout": timeout, "headers": headers})
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    sleeps = []
    c = CachedClient(cache_dir=tmp_path, getter=getter, sleep=sleeps.append, **kw)
    return c, calls, sleeps


def test_cache_key_ignores_param_order():
    assert cache_key("u", {"a": 1, "b": 2}) == cache_key("u", {"b": 2, "a": 1})
    assert cache_key("u", {"a": 1}) != cache_key("u", {"a": 2})
    assert cache_key("u", None) == cache_key("u", {})


def test_second_call_is_served_from_cache(tmp_path):
    c, calls, _ = make(tmp_path, [Resp(200, {"x": 1})])
    assert c.get_json("https://api.example/w", {"q": "t"}) == {"x": 1}
    assert c.get_json("https://api.example/w", {"q": "t"}) == {"x": 1}
    assert len(calls) == 1 and c.n_network == 1
    stored = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert stored["params"] == {"q": "t"} and stored["response"] == {"x": 1}


def test_sends_timeout_and_generic_user_agent(tmp_path):
    c, calls, _ = make(tmp_path, [Resp(200, {})])
    c.get_json("https://api.example/w")
    assert calls[0]["timeout"] == 20
    assert calls[0]["headers"] == {"User-Agent": USER_AGENT}
    assert "@" not in USER_AGENT and "mailto" not in USER_AGENT


def test_404_is_cached_as_none(tmp_path):
    c, calls, _ = make(tmp_path, [Resp(404)])
    assert c.get_json("https://api.example/w/missing") is None
    assert c.get_json("https://api.example/w/missing") is None
    assert len(calls) == 1


def test_retries_with_backoff_then_succeeds(tmp_path):
    c, calls, sleeps = make(tmp_path, [Resp(503), requests.ConnectionError("x"), Resp(200, {"ok": 1})],
                            backoff=1.0)
    assert c.get_json("https://api.example/w") == {"ok": 1}
    assert len(calls) == 3
    assert 1.0 in sleeps and 2.0 in sleeps   # exponential backoff between attempts


def test_gives_up_after_retries(tmp_path):
    c, calls, _ = make(tmp_path, [Resp(429)] * 3, retries=2)
    with pytest.raises(RuntimeError):
        c.get_json("https://api.example/w")
    assert len(calls) == 3
    assert not list(tmp_path.glob("*.json"))   # failures are not cached


def test_offline_raises_on_cache_miss(tmp_path):
    c, calls, _ = make(tmp_path, [], offline=True)
    with pytest.raises(LookupError):
        c.get_json("https://api.example/w")
    assert calls == []


def test_rate_limit_waits_between_requests(tmp_path):
    c, _, sleeps = make(tmp_path, [Resp(200, {}), Resp(200, {})], max_per_sec=5)
    c.get_json("https://api.example/a")
    c.get_json("https://api.example/b")
    assert sleeps and 0 < max(sleeps) <= 0.2
