"""The few things this app needs to know about its user that no account says.

Which Slack channel PRs are shared in, and whose informal "lgtm" counts as a
review, differ from one person to the next, so neither is written into the
code. Each is read from ``settings.json`` in the app's data directory, and an
environment variable of the same meaning overrides the file (a throwaway
instance, a test). A setting that is set in neither place is empty, and the
feature it drives stays off.

``settings.json`` looks like::

    {
      "slack_channel": "eng-reviews",
      "slack_channel_id": "C0123456789",
      "slack_author": "me",
      "lgtm_reviewer": "octocat"
    }

The values are read once, when the app starts: restart it after a change.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# The same data directory ``github.DATA_DIR`` names; read here on its own so this
# module imports nothing of the app's.
SETTINGS_PATH = Path(os.environ.get("PR_REVIEW_DATA_DIR", "data/.apps/pr-review")) / "settings.json"


def _from_file(path: Path) -> dict:
    try:
        loaded = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def value(key: str, env: str, default: str = "", path: Path | None = None) -> str:
    """The setting ``key``: ``env`` when set, else the settings file's, else ``default``."""
    from_env = os.environ.get(env)
    if from_env is not None:
        return from_env.strip()
    stored = _from_file(path or SETTINGS_PATH).get(key)
    return stored.strip() if isinstance(stored, str) and stored.strip() else default
