"""Which PRs have already been shared in the team's review channel.

Posting a PR's link in the review channel is what actually puts it in front of a
reviewer: until then the PR is open but nobody has been asked to look at it. The
work dashboard places its "In review" stage on exactly that signal, and this
module reads the same one so a PR-review dashboard row can say it too.

The read is a Slack ``search.messages`` for the viewer's own posts in the channel
(authed as the viewer, so search works), through the same ``latchkey curl``
transport the GitHub side uses -- no token ever lives in this process. Each post
may batch several PR links, and the earliest post mentioning a PR is the one kept:
that is when it was first sent out.

Slack is a side signal, never the dashboard's reason to fail. A fetch that errors
or comes back malformed leaves the previous answer in place (or no answer at all)
and the dashboard renders exactly as it did before this module existed. The raw
search response is kept on disk alongside the derived table, so the record the
badge was built from stays inspectable without refetching.
"""

import json
import os
import re
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from typing import NamedTuple

from loguru import logger

from pr_review import github, marks, settings

# The channel PRs are shared in, and whose posts count as a share, from the app's
# settings (``settings.json`` in its data directory, or the environment; see
# ``settings.py``). With no channel set the Slack signal is off: nothing is asked
# of Slack and every lookup answers :data:`UNKNOWN`. Search only takes a channel's
# name, which changes when the channel is renamed; CHANNEL_ID (optional) never
# does, so a search that finds nothing asks Slack for the channel's current name
# and, when it moved, searches again under it (see :func:`fetch_raw`). AUTHOR
# defaults to ``me``, Slack search's name for whoever is signed in.
CHANNEL = settings.value("slack_channel", "PR_REVIEW_SLACK_CHANNEL").lstrip("#")
CHANNEL_ID = settings.value("slack_channel_id", "PR_REVIEW_SLACK_CHANNEL_ID")
AUTHOR = settings.value("slack_author", "PR_REVIEW_SLACK_AUTHOR", default="me")

# Derived table + the raw search response it was built from, under the app's own
# data dir (so the throwaway-instance data override covers them too).
CACHE_PATH = github.DATA_DIR / "slack_shares.json"
RAW_PATH = github.DATA_DIR / "slack_search_raw.json"

# How long a fetched table is served before Slack is asked again. A share is a
# once-per-PR event, so minutes of staleness costs nothing, while a search on
# every dashboard paint would add a network round trip to every load.
TTL_SECONDS = int(os.environ.get("PR_REVIEW_SLACK_TTL_SECONDS", "300"))
# Short on purpose: someone is waiting on the dashboard, and a slow Slack is
# worth giving up on rather than holding the whole list behind.
_TIMEOUT_SECONDS = os.environ.get("PR_REVIEW_SLACK_TIMEOUT_SECONDS", "15")
_SEARCH_COUNT = 100

_PR_URL = re.compile(r"github\.com/([^/|>\s]+/[^/|>\s]+)/pull/(\d+)")
# One fetch at a time: several dashboard requests can land together on a cold
# cache, and they should share one search rather than each making their own.
_LOCK = threading.Lock()


class SlackError(RuntimeError):
    """A Slack call through latchkey failed or came back unusable."""


def key(repo: str, number: int | str) -> str:
    """The share table's key for a PR: ``owner/repo#number``."""
    return f"{repo}#{number}"


def query() -> str:
    """The ``search.messages`` query: my posts in the channel that link a PR."""
    return f"in:#{CHANNEL} from:{AUTHOR} github.com"


def _posted_at(ts: str | None) -> str | None:
    """Slack's ``ts`` ('1785527225.712129', unix seconds) as ISO-8601 UTC."""
    if not ts:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None


def fetch_raw(curl: github.CurlFn = github._curl) -> dict:
    """The raw ``search.messages`` response for :func:`query`.

    A search that finds nothing may mean the channel was renamed: then the
    channel's current name is looked up by :data:`CHANNEL_ID` and, when it
    differs, :data:`CHANNEL` follows it and the search runs again under it.

    Raises :class:`SlackError` on a transport failure, a non-JSON body, or a
    response Slack itself marked unsuccessful.
    """
    global CHANNEL
    raw = _search(curl)
    if not ((raw.get("messages") or {}).get("matches")) and CHANNEL_ID:
        name = _current_channel_name(curl)
        if name and name != CHANNEL:
            logger.info(f"Slack channel {CHANNEL_ID} is now #{name} (was #{CHANNEL}); searching under the new name")
            CHANNEL = name
            raw = _search(curl)
    return raw


def _current_channel_name(curl: github.CurlFn) -> str | None:
    """The current name of the channel :data:`CHANNEL_ID`, or None when Slack can't say."""
    url = f"https://slack.com/api/conversations.info?channel={urllib.parse.quote(CHANNEL_ID)}"
    try:
        info = json.loads(curl(["--max-time", _TIMEOUT_SECONDS, url]))
    except (github.GitHubError, json.JSONDecodeError) as exc:
        logger.info(f"couldn't look up Slack channel {CHANNEL_ID}: {exc}")
        return None
    name = ((info.get("channel") or {}).get("name")) if isinstance(info, dict) and info.get("ok") else None
    return name if isinstance(name, str) and name else None


def _search(curl: github.CurlFn) -> dict:
    url = (
        "https://slack.com/api/search.messages"
        f"?query={urllib.parse.quote(query())}&count={_SEARCH_COUNT}&sort=timestamp"
    )
    try:
        body = curl(["--max-time", _TIMEOUT_SECONDS, url])
    except github.GitHubError as exc:  # the shared latchkey transport's failure type
        raise SlackError(f"Slack search failed: {exc}") from exc
    try:
        raw = json.loads(body)
    except json.JSONDecodeError as exc:
        raise SlackError(f"non-JSON response from Slack search: {body[:200]!r}") from exc
    if not isinstance(raw, dict):
        raise SlackError(f"unexpected Slack search response: {body[:200]!r}")
    if not raw.get("ok"):
        raise SlackError(f"Slack search rejected: {raw.get('error') or 'not ok'}")
    return raw


def parse_shares(raw: dict) -> dict[str, dict]:
    """Map every PR linked in the searched posts to the post that shared it.

    A post can link several PRs, and a PR can be linked by several posts; the
    earliest post wins, because that is when the PR was first put in front of a
    reviewer. Each value carries the permalink and the time, so the badge can
    link back to the message itself rather than just asserting it exists.
    """
    return {k: posts[0] for k, posts in parse_posts(raw).items()}


def parse_posts(raw: dict) -> dict[str, list[dict]]:
    """Every post that linked each PR, earliest first.

    The later ones matter once a PR is taken back out of review: posting it
    again is what puts it back (see :func:`current_share`).
    """
    matches = ((raw.get("messages") or {}).get("matches")) or []
    table: dict[str, list[dict]] = {}
    for message in matches:
        if not isinstance(message, dict):
            continue
        text = message.get("text") or ""
        ts = message.get("ts")
        share = {
            "permalink": message.get("permalink"),
            "ts": ts,
            "posted_at": _posted_at(ts),
            "channel": CHANNEL,
            "text": text,
        }
        for repo, number in _PR_URL.findall(text):
            posts = table.setdefault(key(repo, number), [])
            if share not in posts:  # a post linking the same PR twice is one post
                posts.append(share)
    for posts in table.values():
        # String compare is safe: Slack ts values are fixed-shape unix seconds,
        # so lexical and numeric order agree.
        posts.sort(key=lambda p: p["ts"] or "9")
    return table


def _epoch(iso: str) -> float | None:
    try:
        return datetime.fromisoformat(iso).timestamp()
    except (TypeError, ValueError):
        return None


def current_share(found: "Shares", pr_key: str, back_to_work_at: str | None) -> dict | None:
    """The post that has the PR in review now, or None.

    That is its first post, unless the PR was taken back out of review: then
    only a post made after that counts, so posting it again puts it back.
    """
    cutoff = _epoch(back_to_work_at) if back_to_work_at else None
    if cutoff is None:
        return found.table.get(pr_key)
    for post in (found.posts or {}).get(pr_key) or []:
        try:
            if float(post.get("ts") or 0) > cutoff:
                return post
        except ValueError:
            continue
    return None


def _read_cache() -> dict:
    try:
        cached = json.loads(CACHE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return cached if isinstance(cached, dict) else {}


def _write_cache(table: dict[str, dict], posts: dict[str, list[dict]], raw: dict, now: float) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    for path, payload in (
        (RAW_PATH, raw),
        (CACHE_PATH, {"fetched_at": now, "query": query(), "shares": table, "posts": posts}),
    ):
        # Write-then-rename so a concurrent reader never sees a half-written file.
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(path)


class Shares(NamedTuple):
    """A share lookup's result, and whether it is an answer at all.

    ``known`` is the difference between "Slack says this PR has not been shared"
    and "we could not ask Slack". Only the first supports the *negative* claim
    the dashboard makes -- that a PR still needs sending -- so the flag rides
    along with the table rather than being inferred from its emptiness. Without
    it, a Slack outage would mark every PR as unsent.
    """

    table: dict[str, dict]
    known: bool
    # Every post of each PR, earliest first (``table`` holds just the first).
    posts: dict[str, list[dict]] | None = None


def shares(curl: github.CurlFn = github._curl, now: float | None = None, force: bool = False) -> Shares:
    """The share table, fetched at most once per :data:`TTL_SECONDS` (or now, with ``force``).

    Never raises: a failed or unusable fetch falls back to the last table on
    disk, and to :data:`UNKNOWN` if there has never been a successful one -- so a
    Slack outage costs the dashboard a badge, not a load. With no channel set it
    is :data:`UNKNOWN` without asking Slack at all.
    """
    if not CHANNEL:
        return UNKNOWN
    now = time.time() if now is None else now
    with _LOCK:
        cached = _read_cache()
        fetched_at = cached.get("fetched_at")
        table = cached.get("shares")
        fresh = (
            isinstance(fetched_at, (int, float))
            and isinstance(table, dict)
            and cached.get("query") == query()
            and 0 <= now - fetched_at < TTL_SECONDS
        )
        posts = cached.get("posts") if isinstance(cached.get("posts"), dict) else None
        if fresh and posts is not None and not force:
            return Shares(table, True, posts)
        try:
            raw = fetch_raw(curl)
        except SlackError as exc:
            logger.warning(f"Slack share lookup failed, keeping the last answer: {exc}")
            # A stale table is still an answer; nothing on disk is not.
            return Shares(table, True, posts) if isinstance(table, dict) else UNKNOWN
        posts = parse_posts(raw)
        table = {k: v[0] for k, v in posts.items()}
        try:
            _write_cache(table, posts, raw, now)
        except OSError as exc:
            logger.warning(f"could not cache the Slack share table: {exc}")
        return Shares(table, True, posts)


UNKNOWN = Shares({}, False)


def _share_of(found: Shares, repo: str | None, number: int | str | None, entries: dict) -> dict | None:
    if not repo or not number:
        return None
    return current_share(found, key(repo, number), marks.back_to_work_at(entries.get(key(repo, number))))


def annotate_status(status: dict, found: Shares) -> dict:
    """Attach the share (or ``None``) and whether Slack was reachable at all."""
    status["slack_share"] = _share_of(found, status.get("repo"), status.get("number"), marks.load_all())
    status["slack_known"] = found.known
    return status


def annotate_rows(rows: list, found: Shares) -> None:
    """Attach ``slack_share`` / ``slack_known`` to each row and its status, in place.

    A row's status is what the frontend caches and renders from, but a manually
    tracked row arrives without one (its status is fetched per entry afterwards),
    so the share also rides on the row itself.
    """
    entries = marks.load_all()
    for row in rows:
        if not isinstance(row, dict):
            continue
        share = _share_of(found, row.get("repo"), row.get("number"), entries)
        row["slack_share"] = share
        row["slack_known"] = found.known
        if isinstance(row.get("status"), dict):
            row["status"]["slack_share"] = share
            row["status"]["slack_known"] = found.known


def annotate_list(payload: dict, found: Shares) -> dict:
    """Attach the share fields across every bucket of a ``list_prs`` payload."""
    for bucket in ("authored", "review_requested", "tracked"):
        rows = payload.get(bucket)
        if isinstance(rows, list):
            annotate_rows(rows, found)
    return payload
