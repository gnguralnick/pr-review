"""The Claude models the app's agents (ask-an-agent, rich-types setup) can run on.

The list is the chat app's model picker, read live from its catalog endpoint
(``GET /api/harnesses`` on the chat app, the ``claude`` harness's ``in_picker``
options), so a model the chat starts offering shows up here with no change to this
app. Each option's ``harness_reported_model_id`` (``claude-opus-5-5``) is the id
used here rather than its switch alias (``opus[1m]``): these are short headless
``claude -p`` runs that never need the 1M window, and the full id is what a run
reports back, so the stored record names the model exactly.

When the chat app does not answer (stopped, restarting), the built-in list below is
used instead; it is the chat's picker as of when it was last copied.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from collections.abc import Callable

CHAT_URL = os.environ.get("PR_REVIEW_CHAT_URL", "http://localhost:8010")

# (id, label): the chat picker's four models at the time of copying, in its order.
BUILT_IN_MODELS: tuple[tuple[str, str], ...] = (
    ("claude-fable-5-1", "Fable 5.1"),
    ("claude-opus-5-5", "Opus 5.5"),
    ("claude-sonnet-5", "Sonnet 5"),
    ("claude-haiku-4-5", "Haiku 4.5"),
)
# The preferred default; when the chat stops offering it, the first offered model is.
PREFERRED_DEFAULT = "claude-sonnet-5"
DEFAULT_MODEL = PREFERRED_DEFAULT

_FRESH_S = 300.0  # how long a list read from the chat is reused
_RETRY_S = 30.0  # how long the built-in list stands in before the chat is asked again
_FETCH_TIMEOUT_S = 3.0

Fetcher = Callable[[], dict]


class ChatCatalogError(ValueError):
    """The chat's catalog answered but offers no usable claude models."""


_lock = threading.Lock()
_cached: tuple[tuple[tuple[str, str], ...], str] | None = None  # (models, source)
_cached_until = 0.0


def _fetch_chat_catalog() -> dict:
    with urllib.request.urlopen(f"{CHAT_URL}/api/harnesses", timeout=_FETCH_TIMEOUT_S) as response:
        return json.loads(response.read())


def parse_chat_catalog(catalog: dict) -> tuple[tuple[str, str], ...]:
    """The claude harness's offered models as (id, label), in picker order."""
    models = []
    for option in catalog["claude"]["options"]:
        if not option.get("in_picker", True):
            continue
        model_id = option.get("harness_reported_model_id") or option["id"]
        models.append((model_id, option["label"]))
    if not models:
        raise ChatCatalogError("the chat's claude catalog offers no models")
    return tuple(models)


def agent_models(fetch: Fetcher | None = None, now: Callable[[], float] = time.monotonic) -> dict:
    """The models to offer: ``{"models": [{id, label}], "default": id, "source": ...}``.

    ``source`` is ``"chat"`` when the list came from the chat app, ``"built-in"`` when
    the chat did not answer and the copied list stood in.
    """
    global _cached, _cached_until
    with _lock:
        if _cached is None or now() >= _cached_until:
            try:
                _cached = (parse_chat_catalog((fetch or _fetch_chat_catalog)()), "chat")
                _cached_until = now() + _FRESH_S
            except (OSError, ValueError, KeyError, TypeError):
                # The chat down or slow (OSError), a body that isn't JSON or offers
                # nothing (ValueError), or a reshaped catalog (KeyError, TypeError):
                # fall back rather than break the pickers; the chat is asked again soon.
                _cached = (BUILT_IN_MODELS, "built-in")
                _cached_until = now() + _RETRY_S
        models, source = _cached
    ids = [model_id for model_id, _label in models]
    default = PREFERRED_DEFAULT if PREFERRED_DEFAULT in ids else ids[0]
    return {
        "models": [{"id": model_id, "label": label} for model_id, label in models],
        "default": default,
        "source": source,
    }


def reset_cache() -> None:
    """Forget the cached list (tests)."""
    global _cached, _cached_until
    with _lock:
        _cached = None
        _cached_until = 0.0


def normalize_model(model: str | None, fetch: Fetcher | None = None) -> str:
    """The requested model if it is one currently offered, else the default."""
    offered = agent_models(fetch)
    if model is not None and model in {m["id"] for m in offered["models"]}:
        return model
    return offered["default"]
