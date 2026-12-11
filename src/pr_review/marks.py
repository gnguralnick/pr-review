"""The viewer's own review progress on a PR, kept locally.

Two marks the viewer sets by hand before sending a PR out -- ``reviewed`` (read
the code and happy with it) and ``tested`` (tried the change out enough) -- and
the head commits the viewer has opened the PR at (``visits``). Nothing here is
GitHub state: it is the viewer's private bookkeeping, so it lives in the app's
data dir rather than anywhere on the PR.

Every mark records the head commit it was made at. A mark only counts for that
commit: once new commits land, the dashboard treats it as "changed since", and
the recorded commit is what the "changes since" diff is taken from. Visits are
recorded the same way, one per distinct head commit, so the detail page can
offer "since you last looked" without the viewer having marked anything.

``back_to_work`` takes a PR back out of review: a review often turns up changes,
and the PR is worked on again before it is posted a second time. It records
when, and a post in the review channel only puts the PR in review if it came
after that (see ``slack.current_share``). The work list reads it from this file
too, so taking a PR out of review in either app shows in both.
"""

import json
import threading
from datetime import datetime, timezone

from pr_review import github

MARKS_PATH = github.DATA_DIR / "marks.json"
MARK_KINDS = ("reviewed", "tested")
# Enough history to reach back past a few rounds of pushes; older visits are
# never offered as a baseline anyway.
_MAX_VISITS = 20
# Every PR ever opened gets an entry, so the file keeps only the PRs touched
# most recently -- far more than are ever open at once. One that ages out has
# long since merged or been closed; were it opened again it would start afresh.
_MAX_PRS = 500


class MarkError(Exception):
    """A mark that does not exist was asked for."""


# The server is threaded, and every write is a read-modify-write of one file.
_LOCK = threading.Lock()


def _key(repo: str, number: int) -> str:
    return f"{repo}#{number}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_all() -> dict[str, dict]:
    """Every PR's entry, keyed ``owner/name#number``. Empty if nothing is stored."""
    try:
        raw = json.loads(MARKS_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _last_touched(entry: object) -> str:
    """The newest time anything was recorded on a PR's entry (ISO, UTC)."""
    if not isinstance(entry, dict):
        return ""
    stamps = [v.get("at") or "" for v in entry.get("visits") or [] if isinstance(v, dict)]
    stamps += [(entry.get(kind) or {}).get("at") or "" for kind in (*MARK_KINDS, "back_to_work") if isinstance(entry.get(kind), dict)]
    return max(stamps, default="")


def _save(entries: dict[str, dict]) -> None:
    if len(entries) > _MAX_PRS:
        newest = sorted(entries, key=lambda key: _last_touched(entries[key]), reverse=True)[:_MAX_PRS]
        entries = {key: entries[key] for key in newest}
    MARKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Written aside and renamed into place, so a crash mid-write never leaves a
    # truncated file that would read back as "no marks at all".
    tmp = MARKS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2, sort_keys=True))
    tmp.replace(MARKS_PATH)


def _empty() -> dict:
    return {"reviewed": None, "tested": None, "visits": []}


def set_mark(repo: str, number: int, kind: str, sha: str | None) -> dict:
    """Set ``kind`` at head commit ``sha``, or clear it when ``sha`` is None."""
    if kind not in MARK_KINDS:
        raise MarkError(f"unknown mark {kind!r}")
    with _LOCK:
        entries = load_all()
        entry = {**_empty(), **entries.get(_key(repo, number), {})}
        entry[kind] = {"sha": sha, "at": _now()} if sha else None
        entries[_key(repo, number)] = entry
        _save(entries)
    return entry


def carry_forward(repo: str, number: int, kind: str, from_sha: str, to_sha: str) -> bool:
    """Move a mark made at ``from_sha`` onto ``to_sha``, keeping when it was made.

    For new commits that changed nothing in the PR's own work (only the base branch
    came in): the mark still describes the code, so it should not ask for another
    look. Does nothing (and answers False) when the mark has moved on meanwhile.
    """
    with _LOCK:
        entries = load_all()
        entry = {**_empty(), **entries.get(_key(repo, number), {})}
        mark = entry.get(kind)
        if not isinstance(mark, dict) or mark.get("sha") != from_sha:
            return False
        entry[kind] = {**mark, "sha": to_sha, "carried_from": [*(mark.get("carried_from") or []), from_sha][-_MAX_VISITS:]}
        entries[_key(repo, number)] = entry
        _save(entries)
    return True


def set_back_to_work(repo: str, number: int, on: bool) -> dict:
    """Take the PR out of review now (``on``), or undo that (put it back in review)."""
    with _LOCK:
        entries = load_all()
        entry = {**_empty(), **entries.get(_key(repo, number), {})}
        entry["back_to_work"] = {"at": _now()} if on else None
        entries[_key(repo, number)] = entry
        _save(entries)
    return entry


def back_to_work_at(entry: object) -> str | None:
    """When the PR was last taken out of review (ISO, UTC), or None."""
    mark = entry.get("back_to_work") if isinstance(entry, dict) else None
    return mark.get("at") if isinstance(mark, dict) else None


def record_visit(repo: str, number: int, sha: str) -> dict:
    """Note that the viewer opened the PR at head commit ``sha``.

    Only a new head commit adds a visit -- reopening at the same commit keeps the
    first time it was seen, which is the moment that version was first in front
    of the viewer.
    """
    with _LOCK:
        entries = load_all()
        entry = {**_empty(), **entries.get(_key(repo, number), {})}
        visits = [v for v in entry.get("visits") or [] if isinstance(v, dict) and v.get("sha")]
        if not visits or visits[-1]["sha"] != sha:
            visits = [v for v in visits if v["sha"] != sha]
            visits.append({"sha": sha, "at": _now()})
            entry["visits"] = visits[-_MAX_VISITS:]
            entries[_key(repo, number)] = entry
            _save(entries)
    return entry
