"""Review comments written but not yet submitted, kept per PR on disk.

A draft lives only in the page until "Submit review" sends it to GitHub, so a
reload, an app restart, or a refused submit used to lose it. The page saves the
whole list after every change; this keeps it at ``drafts/<owner>__<name>__<n>.json``
under the app's data dir, and drops the file once the list is empty (submitted
or discarded).
"""

import json
import os
import threading
from pathlib import Path

from pr_review import github

DRAFTS_DIR = github.DATA_DIR / "drafts"
SIDES = ("LEFT", "RIGHT")

_LOCK = threading.Lock()


class DraftError(Exception):
    """A draft list that is not a list of well-formed comments."""


def _path(repo: str, number: int) -> Path:
    return DRAFTS_DIR / f"{repo.replace('/', '__')}__{number}.json"


def load(repo: str, number: int) -> list[dict]:
    """The PR's saved drafts, oldest first. Empty if none (or the file is unreadable)."""
    try:
        data = json.loads(_path(repo, number).read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _clean(comment: object) -> dict:
    if not isinstance(comment, dict):
        raise DraftError("each draft must be an object")
    path, line, side, body = (comment.get(k) for k in ("path", "line", "side", "body"))
    if not isinstance(path, str) or not path:
        raise DraftError("a draft needs a path")
    if not isinstance(line, int) or isinstance(line, bool) or line < 1:
        raise DraftError("a draft needs a line number")
    if side not in SIDES:
        raise DraftError("a draft's side must be LEFT or RIGHT")
    if not isinstance(body, str) or not body.strip():
        raise DraftError("a draft needs some text")
    return {"path": path, "line": line, "side": side, "body": body}


def save(repo: str, number: int, comments: object) -> list[dict]:
    """Replace the PR's drafts with ``comments``; an empty list removes the file."""
    if not isinstance(comments, list):
        raise DraftError("drafts must be a list")
    cleaned = [_clean(c) for c in comments]
    path = _path(repo, number)
    with _LOCK:
        if not cleaned:
            path.unlink(missing_ok=True)
            return []
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cleaned, indent=1))
        os.replace(tmp, path)
    return cleaned
