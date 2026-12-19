"""Shared helpers for the lit tests: saved fixtures and a fake API client (no network)."""
import json
from pathlib import Path

DATA = Path(__file__).parent / "data" / "lit"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class FakeClient:
    """Stands in for CachedClient: answers get_json from a function and logs the calls."""

    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    def get_json(self, url, params=None):
        self.calls.append((url, dict(params or {})))
        return self.respond(url, params or {})
