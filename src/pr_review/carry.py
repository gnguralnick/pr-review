"""Keep a "code reviewed" mark current across commits that only bring in the base branch.

A mark is for the head commit it was made at, so merging main into a PR makes it
stale and puts the PR back in front of you, although nothing in the PR's own work
changed. After each list fetch this checks, in the background, every stale mark
against what the PR itself changed since (the same measure as the detail page's
"since" view); when that is nothing, the mark moves onto the new head. The page
and the work list both read the marks file, so both stop asking for another look.

Only "reviewed" is carried: a test run covers the running code, which the base
branch's changes can break even when the PR's files are untouched.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor

from pr_review import github, marks

logger = logging.getLogger(__name__)

CARRIED_KINDS = ("reviewed",)

_running = threading.Lock()
# (key, kind, from, to) already found to hold real changes, so they are not checked again.
_checked: set[tuple[str, str, str, str]] = set()

ChangedFn = Callable[[str, int, str, str], list]


def stale_marks(payload: dict, entries: dict) -> list[tuple[str, int, str, str, str]]:
    """``(repo, number, kind, mark_sha, head_sha)`` for each carried mark made at an older head."""
    out = []
    # Every PR list in the answer (the page's sections, or the feed's open list); merged ones are past review.
    rows = [r for v in payload.values() if isinstance(v, list) for r in v if isinstance(r, dict) and "number" in r]
    for row in rows:
        head = (row.get("status") or {}).get("head_sha")
        if row.get("state") in ("merged", "closed"):
            continue
        entry = entries.get(f"{row['repo']}#{row['number']}") or {}
        for kind in CARRIED_KINDS:
            mark = entry.get(kind)
            if head and isinstance(mark, dict) and mark.get("sha") and mark["sha"] != head:
                out.append((row["repo"], row["number"], kind, mark["sha"], head))
    return sorted(set(out))


def carry(stale: Iterable[tuple[str, int, str, str, str]], changed: ChangedFn = github.pr_changed_since) -> list[str]:
    """Carry each stale mark whose PR changed nothing of its own; answers the PRs carried."""
    carried = []
    for repo, number, kind, old, head in stale:
        memo = (f"{repo}#{number}", kind, old, head)
        if memo in _checked:
            continue
        # Run as a future so any failure, of whatever kind, costs only this PR's check.
        with ThreadPoolExecutor(max_workers=1) as pool:
            check = pool.submit(changed, repo, number, old, head)
        if check.exception() is not None:
            logger.warning("could not check %s#%s since %s: %s", repo, number, old[:8], check.exception())
            continue
        files = check.result()
        if files:
            _checked.add(memo)
        elif marks.carry_forward(repo, number, kind, old, head):
            logger.info("carried the %s mark on %s#%s from %s to %s: only the base branch came in", kind, repo, number, old[:8], head[:8])
            carried.append(f"{repo}#{number}")
    return carried


def carry_soon(payload: dict) -> None:
    """Run :func:`carry` for the list just fetched, in the background; one pass at a time."""
    stale = [s for s in stale_marks(payload, marks.load_all()) if (f"{s[0]}#{s[1]}", s[2], s[3], s[4]) not in _checked]
    if not stale or not _running.acquire(blocking=False):
        return

    # The pass runs as a future, so a failure is logged and the lock freed for the next list fetch.
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="carry-marks")
    future = pool.submit(carry, stale)

    def finished(f: Future) -> None:
        _running.release()
        if f.exception() is not None:
            logger.error("carrying review marks failed: %r", f.exception())

    future.add_done_callback(finished)
    pool.shutdown(wait=False)
