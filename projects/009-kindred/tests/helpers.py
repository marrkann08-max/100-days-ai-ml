"""Shared test helpers."""

from __future__ import annotations

import os
import tempfile
import uuid
from functools import lru_cache

from kindred.config import Settings


def test_settings(**overrides) -> Settings:
    key_file = os.path.join(tempfile.gettempdir(), "kindred-test.key")
    return Settings.from_env(database=f"kindred_test_{uuid.uuid4().hex[:8]}", key_file=key_file,
                             llm_backend="offline", **overrides)


@lru_cache(maxsize=1)
def mongo_available() -> bool:
    from kindred.storage.store import MongoStore

    store = MongoStore(test_settings())
    try:
        return store.ping()
    finally:
        store.close()


def fresh_store():
    """A MongoStore on a new, empty database (drop it in tearDown)."""
    from kindred.storage.store import MongoStore

    store = MongoStore(test_settings())
    store.init()
    return store
