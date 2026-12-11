"""Your PRs, as one answer shared by this app's page and the work list.

The work list used to ask GitHub and Slack for the same PRs itself, on its own
clock, so the two apps could disagree for a while about a PR's checks or whether
it is in review. Now it asks this app (``GET /api/feed``), and both read the same
list fetch, the same Slack share table, and the same marks.

The list fetch is kept for :data:`MAX_AGE_SECONDS`: a page load here always
fetches fresh and replaces it, and the work list's polling reuses it while it is
young, fetching (and replacing it) only once it has aged out.
"""

import copy
import os
import threading
import time

from pr_review import github, slack

MAX_AGE_SECONDS = float(os.environ.get("PR_REVIEW_FEED_MAX_AGE_SECONDS", "60"))

# One fetch at a time: the page and the work list can ask together, and they
# should share one GitHub request rather than each making their own.
_FETCH_LOCK = threading.Lock()
_LIST: dict = {"at": 0.0, "payload": None}
_MERGED: dict[str, tuple[float, list[dict]]] = {}
_VIEWER: dict = {"login": None}


def _viewer(curl: github.CurlFn) -> str:
    if not _VIEWER["login"]:
        _VIEWER["login"] = github.get_viewer(curl)
    return _VIEWER["login"]


def _fetch_list(curl: github.CurlFn, now: float) -> dict:
    payload = github.list_prs(_viewer(curl), curl)
    _VIEWER["login"] = payload.get("viewer") or _VIEWER["login"]
    _LIST.update(at=now, payload=payload)
    return copy.deepcopy(payload)


def fresh_list(curl: github.CurlFn = github._curl, now: float | None = None) -> dict:
    """Fetch the PR list now, keep it as the shared answer, and return a copy."""
    with _FETCH_LOCK:
        return _fetch_list(curl, time.time() if now is None else now)


def current_list(curl: github.CurlFn = github._curl, now: float | None = None) -> dict:
    """The shared PR list, fetched again only once it is older than :data:`MAX_AGE_SECONDS`."""
    now = time.time() if now is None else now
    with _FETCH_LOCK:
        if _LIST["payload"] is not None and 0 <= now - _LIST["at"] < MAX_AGE_SECONDS:
            return copy.deepcopy(_LIST["payload"])
        return _fetch_list(curl, now)


def list_fetched_at() -> float:
    return _LIST["at"]


def merged_since(since: str, curl: github.CurlFn = github._curl, now: float | None = None,
                 force: bool = False) -> list[dict]:
    """Your PRs merged on or after ``since``, kept for as long as the list is (refetched now with ``force``)."""
    now = time.time() if now is None else now
    with _FETCH_LOCK:
        cached = _MERGED.get(since)
        if cached and not force and 0 <= now - cached[0] < MAX_AGE_SECONDS:
            return copy.deepcopy(cached[1])
        rows = github.list_merged(_viewer(curl), since, curl)
        _MERGED.clear()  # only the latest standup date is ever asked about
        _MERGED[since] = (now, rows)
        return copy.deepcopy(rows)


def feed(since: str, curl: github.CurlFn = github._curl, fresh: bool = False) -> dict:
    """Your open PRs and those merged since ``since``, each row carrying its status
    and the post that has it in review (``slack_share``, after any "take out of
    review"). ``slack_known`` is False when Slack has never answered: then no PR
    can be said to be out of review. ``fresh`` fetches all of it now (the work list's
    refresh button) instead of reusing a young answer."""
    listing = fresh_list(curl) if fresh else current_list(curl)
    merged = merged_since(since, curl, force=fresh)
    found = slack.shares(curl, force=fresh)
    own = listing.get("authored") or []
    slack.annotate_rows(own, found)
    slack.annotate_rows(merged, found)
    return {
        "viewer": listing.get("viewer"),
        "open": own,
        "merged": merged,
        "since": since,
        "slack_known": found.known,
        "channel": slack.CHANNEL,
        "list_fetched_at": list_fetched_at(),
    }
