"""GitHub access for the PR-review service.

All GitHub calls go through ``latchkey curl`` so the user's stored credentials
are injected transparently -- there is never a token in this process. The
service fetches the authenticated viewer's open PRs (authored + review-requested)
with the status signals shown in the list, and lazily fetches+caches each PR's
full source tree (at the PR head commit) on disk so the diff view can render
files in full context and let the user open any file in the repo.
"""

import base64
import difflib
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypeVar

from loguru import logger

from pr_review import settings

API = "https://api.github.com"
# All persistent state lives under DATA_DIR; the env override lets a throwaway
# instance run against a copied store on a spare port without touching the live
# one (see the update-app skill's data-isolation flow).
DATA_DIR = Path(os.environ.get("PR_REVIEW_DATA_DIR", "data/.apps/pr-review"))
REPO_CACHE = DATA_DIR / "repos"

# The repo cache holds one full extracted source tree per (repo, sha). With no
# bound it grew until it filled the workspace volume, which broke uploads and
# other writes workspace-wide. When a newly-extracted tree pushes the cache over
# this cap, the least-recently-used trees are evicted (LRU by access time) until
# it fits again. The cap is small because an evicted tree comes back from the
# repo's git store (``GIT_STORE``) in about a second, with no download.
# Overridable via env for workspaces with more or less disk.
_REPO_CACHE_MAX_BYTES = int(os.environ.get("PR_REVIEW_REPO_CACHE_MAX_BYTES", str(2 * 1024**3)))

# One bare git repository per repo, holding every commit's files once. A tree is
# written out of it with ``git archive`` instead of downloading a full tarball
# per commit, so the cache above only ever holds the trees in use.
GIT_STORE = DATA_DIR / "git"

# The transport seam: a callable that runs ``latchkey curl`` with the given
# argument list and returns stdout bytes. Every network function takes one as an
# injectable parameter defaulting to the real ``_curl`` -- production callers use
# the default, while tests pass a fake so no real GitHub call or write ever runs.
CurlFn = Callable[[list[str]], bytes]
T = TypeVar("T")


class GitHubError(RuntimeError):
    """A GitHub call through latchkey failed."""


class TransientGitHubError(GitHubError):
    """A failure that says nothing about the request itself, so the same request
    can simply be sent again: GitHub's front end timing out (it cuts a request off
    at about ten seconds and answers with an HTML 502/504 page), a brief outage,
    or the credential gateway / its tunnel dropping the connection."""


# curl exits that mean the connection, not the request, failed: could not
# connect (7), timed out (28), empty reply (52), send / receive failure (55, 56).
_TRANSIENT_CURL_EXITS = frozenset({7, 28, 52, 55, 56})
_TRANSIENT_STATUSES = frozenset({502, 503, 504})

# Read requests are retried this many extra times, after these pauses. The PR
# list is one large GraphQL search that GitHub answers in 6-8 seconds, close
# enough to its ten-second cut-off that a slow moment on its side tips it over;
# a second try almost always lands. Writes are never retried: a timed-out write
# may have gone through.
_RETRY_DELAYS_S = (1.0, 3.0)
# The pause between attempts. An Event that is never set is a plain wait, kept
# as a seam so tests do not actually wait.
_retry_wait: Callable[[float], object] = threading.Event().wait


def _with_retries(label: str, attempt: Callable[[], "T"]) -> "T":
    """Run ``attempt``, re-running it after a transient failure (reads only)."""
    for delay in _RETRY_DELAYS_S:
        try:
            return attempt()
        except TransientGitHubError as exc:
            logger.info("{} failed transiently ({}); retrying in {}s", label, str(exc)[:200], delay)
            _retry_wait(delay)
    return attempt()


def _gateway_unreachable(data: object) -> bool:
    """The desktop credential gateway could not be reached: its own JSON error,
    never a GitHub answer. Transient -- the tunnel to it reconnects."""
    return isinstance(data, dict) and "unreachable" in str(data.get("error", "")) and set(data) <= {"error", "latchkeyError"}


def _curl(args: list[str]) -> bytes:
    result = subprocess.run(
        ["latchkey", "curl", "-s", *args],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        error = TransientGitHubError if result.returncode in _TRANSIENT_CURL_EXITS else GitHubError
        raise error(f"latchkey curl failed ({result.returncode}): {result.stderr.decode(errors='replace')[:500]}")
    return result.stdout


def gh_json(path: str, curl: CurlFn = _curl) -> dict | list:
    """GET a GitHub REST endpoint and parse JSON. ``path`` is relative to the API root.

    A read, so a transient failure is retried (see ``_with_retries``).
    """
    url = path if path.startswith("http") else f"{API}/{path.lstrip('/')}"

    def attempt() -> dict | list:
        raw = curl([url])
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            # GitHub's REST API answers in JSON whenever it answers at all; an
            # HTML body is a proxy's error page (a 502/504 from its front end).
            raise TransientGitHubError(f"non-JSON response from {url}: {raw[:300]!r}") from exc
        if _gateway_unreachable(data):
            raise TransientGitHubError(f"credential gateway unreachable for {url}: {data.get('error')}")
        return data

    return _with_retries(f"GET {url}", attempt)


_STATUS_MARKER = "\n__HTTP_STATUS__"


def gh_request(method: str, path: str, payload: dict | None = None, curl: CurlFn = _curl) -> dict:
    """Make a write request (POST/PATCH/DELETE) and return the parsed JSON body.

    Raises GitHubError with the API message on any non-2xx status.
    """
    url = path if path.startswith("http") else f"{API}/{path.lstrip('/')}"
    args = ["-sS", "-w", _STATUS_MARKER + "%{http_code}", "-X", method, "-H", "Content-Type: application/json", url]
    if payload is not None:
        args = ["-d", json.dumps(payload), *args]
    out = curl(args).decode(errors="replace")
    idx = out.rfind(_STATUS_MARKER)
    status = int(out[idx + len(_STATUS_MARKER):]) if idx >= 0 else 0
    body_text = out[:idx] if idx >= 0 else out
    data = json.loads(body_text) if body_text.strip() else {}
    if status >= 300:
        message = data.get("message") if isinstance(data, dict) else None
        detail = message or body_text[:200]
        # A 422 carries the real reason in a field-level ``errors`` array; the
        # top-level ``message`` alone is just "Unprocessable Entity". Append the
        # specifics so the surfaced error is actionable.
        errors = data.get("errors") if isinstance(data, dict) else None
        if isinstance(errors, list) and errors:
            specifics = "; ".join(
                (e.get("message") or f"{e.get('field', '')} {e.get('code', '')}".strip()) if isinstance(e, dict) else str(e)
                for e in errors
            )
            if specifics:
                detail = f"{detail} ({specifics})"
        raise GitHubError(f"GitHub {method} {path} -> {status}: {detail}")
    return data if isinstance(data, dict) else {"result": data}


def gh_graphql(query: str, variables: dict | None = None, curl: CurlFn = _curl, partial: bool = False) -> dict:
    """POST a GraphQL query/mutation to the ``/graphql`` endpoint and return its
    ``data`` object.

    Reuses the same ``curl`` transport as the REST helpers. Raises GitHubError on
    a transport failure, a non-2xx HTTP status, a non-JSON body, or a non-empty
    top-level ``errors`` array (the GraphQL error messages are included). A query
    is retried after a transient failure; a mutation never is. ``partial`` keeps
    the ``data`` that did come back when only some fields failed (one PR among
    many that GitHub no longer has).
    """
    if query.lstrip().startswith("mutation"):
        return _gh_graphql_once(query, variables, curl, partial)
    return _with_retries("GraphQL query", lambda: _gh_graphql_once(query, variables, curl, partial))


def _gh_graphql_once(query: str, variables: dict | None, curl: CurlFn, partial: bool = False) -> dict:
    url = f"{API}/graphql"
    payload = {"query": query, "variables": variables or {}}
    args = ["-sS", "-w", _STATUS_MARKER + "%{http_code}", "-X", "POST", "-H", "Content-Type: application/json", url]
    args = ["-d", json.dumps(payload), *args]
    out = curl(args).decode(errors="replace")
    idx = out.rfind(_STATUS_MARKER)
    status = int(out[idx + len(_STATUS_MARKER):]) if idx >= 0 else 0
    body_text = out[:idx] if idx >= 0 else out
    try:
        body = json.loads(body_text) if body_text.strip() else {}
    except json.JSONDecodeError as exc:
        # An HTML page in place of JSON is a proxy's error page -- GitHub's front
        # end giving up on a slow query (502/504) -- not an answer to the query.
        error = TransientGitHubError if status in _TRANSIENT_STATUSES or status == 0 else GitHubError
        raise error(f"non-JSON GraphQL response ({status}): {body_text[:300]!r}") from exc
    if _gateway_unreachable(body):
        raise TransientGitHubError(f"credential gateway unreachable: {body.get('error')}")
    # A refusal by the credential gateway never reaches GitHub, so it carries no
    # GraphQL error array -- just latchkey's own body. Named rather than shown
    # raw, because the whole dashboard is read over GraphQL now: a denied scope
    # is an empty app, and what the person has to do about it is install a newer
    # latchkey, which a bare 403 does not say.
    if isinstance(body, dict) and body.get("latchkeyError"):
        raise GitHubError(
            f"the credential gateway refused this GraphQL request: {body.get('error') or body_text[:200]}. "
            "The PR list is read over GraphQL, so latchkey needs its github-graphql-api scope (2.20.2 or later)."
        )
    if status >= 300:
        error = TransientGitHubError if status in _TRANSIENT_STATUSES else GitHubError
        raise error(f"GitHub GraphQL -> {status}: {body_text[:200]}")
    errors = body.get("errors") if isinstance(body, dict) else None
    if errors and not (partial and isinstance(body.get("data"), dict)):
        messages = "; ".join(str(e.get("message", e)) for e in errors)
        raise GitHubError(f"GraphQL errors: {messages}")
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, dict):
        raise GitHubError(f"GraphQL response missing data: {body_text[:200]}")
    return data


def get_viewer(curl: CurlFn = _curl) -> str:
    """The authenticated user's login."""
    me = gh_json("user", curl)
    assert isinstance(me, dict)
    login = me.get("login")
    if not login:
        raise GitHubError(f"could not resolve viewer login: {me}")
    return login


# ---------------------------------------------------------------------------
# PR list + status enrichment
# ---------------------------------------------------------------------------


def _ci_verdict(check_runs: dict, combined: dict) -> dict:
    counts = {"success": 0, "failure": 0, "pending": 0, "neutral": 0}
    for run in check_runs.get("check_runs", []):
        if run.get("status") != "completed":
            counts["pending"] += 1
        elif run.get("conclusion") == "success":
            counts["success"] += 1
        elif run.get("conclusion") in ("failure", "timed_out", "cancelled"):
            counts["failure"] += 1
        else:
            counts["neutral"] += 1
    # Legacy combined commit status only counts when statuses actually exist --
    # the endpoint defaults to "pending" with zero statuses, which would wrongly
    # override a clean check-runs result.
    overall = combined.get("state") if combined.get("total_count", 0) > 0 else None
    if counts["failure"] or overall == "failure":
        verdict = "failing"
    elif counts["pending"] or overall == "pending":
        verdict = "pending"
    elif counts["success"] or overall == "success":
        verdict = "passing"
    else:
        verdict = "none"
    return {"verdict": verdict, "counts": counts}


def _review_decision(reviews: list) -> str:
    by_user: dict[str, str] = {}
    for review in reviews:
        state = review.get("state")
        login = (review.get("user") or {}).get("login")
        if login and state in ("APPROVED", "CHANGES_REQUESTED"):
            by_user[login] = state
    states = set(by_user.values())
    if "CHANGES_REQUESTED" in states:
        return "changes requested"
    if "APPROVED" in states:
        return "approved"
    if reviews:
        return "commented"
    return "none"


# The person whose informal "lgtm" in a comment or review body counts as a review
# (see :func:`_reviewer_lgtm`): a GitHub login, from the app's settings. Empty, the
# badge is off and the list asks GitHub for no reviews at all.
LGTM_REVIEWER = settings.value("lgtm_reviewer", "PR_REVIEW_LGTM_REVIEWER")
_REVIEWER_REVIEWS_FIELD = (
    f"reviews(last: 100, author: {json.dumps(LGTM_REVIEWER)}) "
    "{ totalCount nodes { author { login } body url createdAt state } }"
    if LGTM_REVIEWER
    else ""
)

# The fields a list row needs, fetched in bulk. The REST path costs four calls
# per PR (the pull, its check runs, its combined status, its reviews) -- a minute
# for a few dozen PRs, with the branch names, which pairing and the stack walk
# are blocked on, arriving last. GraphQL returns all of it for every PR in one
# request, so the list paints complete.
_LIST_ROW_FIELDS = f"""
        number title isDraft createdAt updatedAt url
        headRefName baseRefName headRefOid
        additions deletions changedFiles
        reviewDecision mergeable
        author {{ login }}
        repository {{ nameWithOwner }}
        comments(last: 100) {{ totalCount nodes {{ author {{ login }} body url createdAt }} }}
        {_REVIEWER_REVIEWS_FIELD}
        latestReviews(first: 20) {{ nodes {{ state }} }}
        commits(last: 1) {{ nodes {{ commit {{ statusCheckRollup {{ state }} }} }} }}
"""

# What the work list also reads off your own PRs (see ``feed.py``): the node id it
# closes a PR by, when it merged, and how many review threads are still open. Only
# asked of your own PRs, to keep the one big list request well inside GitHub's
# ten-second cut-off.
_OWN_ROW_FIELDS = _LIST_ROW_FIELDS + """
        id mergedAt
        reviewThreads(first: 100) { nodes { isResolved } }
"""

# The list loads in two steps. One search finds which PRs are on it (ids only, fast);
# their rows are then fetched by id in batches, in parallel. A single request carrying
# every row's fields took over ten seconds for ~90 open PRs, and GitHub cuts a GraphQL
# request off at ten (a 502), so the list failed more often than it loaded.
_LIST_IDS_QUERY = """
query($authored: String!, $requested: String!, $n: Int!) {
  viewer { login }
  authored: search(query: $authored, type: ISSUE, first: $n) {
    nodes { ... on PullRequest { id } }
  }
  requested: search(query: $requested, type: ISSUE, first: $n) {
    nodes { ... on PullRequest { id } }
  }
}
"""

# Rows by id: your own PRs carry the extra fields (``_OWN_ROW_FIELDS``), others' do not.
_OWN_ROWS_QUERY = """
query($ids: [ID!]!) { ownRows: nodes(ids: $ids) { ... on PullRequest { %s } } }
""" % _OWN_ROW_FIELDS
_OTHER_ROWS_QUERY = """
query($ids: [ID!]!) { otherRows: nodes(ids: $ids) { ... on PullRequest { %s } } }
""" % _LIST_ROW_FIELDS

# Rows per batch: about three seconds each, well inside the cut-off.
_ROWS_BATCH = 20

_MERGED_IDS_QUERY = """
query($q: String!, $n: Int!) {
  viewer { login }
  merged: search(query: $q, type: ISSUE, first: $n) {
    nodes { ... on PullRequest { id } }
  }
}
"""

# GraphQL reports one rolled-up check state per commit rather than REST's
# per-check breakdown, so the verdict is read straight off it.
_ROLLUP_VERDICT = {
    "SUCCESS": "passing",
    "FAILURE": "failing",
    "ERROR": "failing",
    "PENDING": "pending",
    "EXPECTED": "pending",
}


def _rollup_verdict(node: dict) -> str:
    commits = (node.get("commits") or {}).get("nodes") or []
    rollup = ((commits[0] or {}).get("commit") or {}).get("statusCheckRollup") if commits else None
    state = (rollup or {}).get("state")
    return _ROLLUP_VERDICT.get(state, "none")


def _graphql_review_decision(node: dict) -> str:
    """The same four values ``_review_decision`` produces, from GraphQL's fields.

    ``reviewDecision`` covers approved and changes-requested but has no value for
    "someone commented without deciding" -- it is simply null, exactly as it is
    when nobody has looked at all. ``latestReviews`` is what tells those apart.
    """
    decision = node.get("reviewDecision")
    if decision == "CHANGES_REQUESTED":
        return "changes requested"
    if decision == "APPROVED":
        return "approved"
    reviews = ((node.get("latestReviews") or {}).get("nodes")) or []
    if any(review.get("state") in ("COMMENTED", "APPROVED", "CHANGES_REQUESTED") for review in reviews):
        return "commented"
    return "none"


def _all_comments(path: str, curl: CurlFn) -> list[dict]:
    """Read a REST comment/review collection without dropping older pages."""
    result = []
    page = 1
    more = True
    while more:
        batch = gh_json(f"{path}?per_page=100&page={page}", curl)
        if not isinstance(batch, list):
            raise GitHubError(f"could not read comments from {path}: {batch}")
        result.extend(batch)
        more = len(batch) == 100
        page += 1
    return result


def _reviewer_lgtm(comments: list[dict]) -> dict | None:
    """Literal, case-insensitive heuristic; never a formal review decision.

    Keep the full comment and source URL so qualifications remain accessible.
    Both REST and GraphQL comment shapes are accepted.
    """
    reviewer = LGTM_REVIEWER.lower()
    if not reviewer:
        return None
    matches = [
        comment for comment in comments
        if ((comment.get("author") or comment.get("user") or {}).get("login") or "").lower() == reviewer
        and "lgtm" in (comment.get("body") or "").lower()
        and comment.get("state") not in ("PENDING", "DISMISSED")
    ]
    if not matches:
        return None
    comment = max(matches, key=lambda c: c.get("createdAt") or c.get("submitted_at") or c.get("created_at") or "")
    return {"body": comment["body"], "url": comment.get("html_url") or comment.get("url"), "reviewer": LGTM_REVIEWER}


def _graphql_reviewer_lgtm(node: dict, curl: CurlFn) -> dict | None:
    if not LGTM_REVIEWER:
        return None
    comments = []
    repo = (node.get("repository") or {}).get("nameWithOwner", "")
    for field, path in (
        ("comments", f"repos/{repo}/issues/{node['number']}/comments"),
        ("reviews", f"repos/{repo}/pulls/{node['number']}/reviews"),
    ):
        connection = node.get(field) or {}
        nodes = connection.get("nodes") or []
        comments.extend(_all_comments(path, curl) if connection.get("totalCount", 0) > 100 else nodes)
    return _reviewer_lgtm(comments)


def _row_from_node(node: dict, viewer: str, curl: CurlFn = _curl) -> dict:
    """A list row from a GraphQL PullRequest node, carrying its own status.

    The ``status`` block is the subset of :func:`enrich_status` the list renders
    (the rest of that shape -- body, node id, shas, comment counts -- is only
    needed once a PR is opened, and is still fetched then).
    """
    repo = (node.get("repository") or {}).get("nameWithOwner", "")
    author = (node.get("author") or {}).get("login")
    state = "draft" if node.get("isDraft") else "ready"
    mergeable = node.get("mergeable")
    return {
        "repo": repo,
        "number": node["number"],
        "title": node["title"],
        "author": author,
        "is_mine": author == viewer,
        "state": state,
        "created_at": node.get("createdAt"),
        "updated_at": node.get("updatedAt"),
        "comments": (node.get("comments") or {}).get("totalCount", 0),
        "url": node.get("url"),
        "status": {
            "repo": repo,
            "number": node["number"],
            "title": node["title"],
            "author": author,
            "state": state,
            "head": node.get("headRefName"),
            "base": node.get("baseRefName"),
            # The head commit, so a mark made at an older one reads as stale.
            "head_sha": node.get("headRefOid"),
            "ci": {"verdict": _rollup_verdict(node)},
            "review_decision": _graphql_review_decision(node),
            "reviewer_lgtm": _graphql_reviewer_lgtm(node, curl),
            # GitHub computes mergeability lazily; UNKNOWN means "not worked out
            # yet", which is not the same claim as "no conflicts" -- the raw
            # value rides along so the difference stays visible.
            "has_conflicts": mergeable == "CONFLICTING",
            "mergeable_state": (mergeable or "").lower() or None,
            "diffstat": {
                "additions": node.get("additions", 0),
                "deletions": node.get("deletions", 0),
                "changed_files": node.get("changedFiles", 0),
            },
            "updated_at": node.get("updatedAt"),
            "url": node.get("url"),
            # Only asked of your own PRs (``_OWN_ROW_FIELDS``); absent otherwise.
            "node_id": node.get("id"),
            "merged_at": node.get("mergedAt"),
            "unresolved": (
                sum(1 for t in (node["reviewThreads"].get("nodes") or []) if t and not t.get("isResolved"))
                if isinstance(node.get("reviewThreads"), dict)
                else None
            ),
        },
    }


def merged_bases(pairs: set[tuple[str, str]], curl: CurlFn = _curl) -> dict[tuple[str, str], dict]:
    """Which of these ``(repo, base branch)`` pairs name a branch that has already merged.

    A stacked PR keeps pointing at its parent's branch after the parent merges, unless that
    branch is deleted (GitHub then retargets it on its own). Such a PR wants retargeting to
    where the parent went. Answers ``{(repo, base): {"number", "into", "merged_at"}}`` for
    each base whose newest PR from it merged, ``into`` being where it merged. Left out: the
    default branch, a branch that is gone, and one with an open PR of its own (reused).

    One GraphQL request for every pair, apart from the big list query, which is already
    near GitHub's ten-second cut-off.
    """
    pairs = {(r, b) for r, b in pairs if r and b and _REPO_RE.fullmatch(r)}
    if not pairs:
        return {}
    ordered = sorted(pairs)
    params, fields, variables = [], [], {}
    for i, (repo, base) in enumerate(ordered):
        owner, name = repo.split("/", 1)
        params.append(f"$o{i}: String!, $n{i}: String!, $r{i}: String!")
        variables.update({f"o{i}": owner, f"n{i}": name, f"r{i}": f"refs/heads/{base}"})
        fields.append(
            f"""b{i}: repository(owner: $o{i}, name: $n{i}) {{
              defaultBranchRef {{ name }}
              ref(qualifiedName: $r{i}) {{
                merged: associatedPullRequests(states: MERGED, first: 1,
                                               orderBy: {{field: UPDATED_AT, direction: DESC}}) {{
                  nodes {{ number baseRefName mergedAt }}
                }}
                open: associatedPullRequests(states: OPEN, first: 1) {{ nodes {{ number }} }}
              }}
            }}"""
        )
    data = gh_graphql(f"query({', '.join(params)}) {{ {' '.join(fields)} }}", variables, curl, partial=True)
    out = {}
    for i, (repo, base) in enumerate(ordered):
        found = _merged_base(base, data.get(f"b{i}"))
        if found:
            out[(repo, base)] = found
    return out


def _merged_base(base: str, repository: dict | None) -> dict | None:
    if not isinstance(repository, dict):
        return None
    default = (repository.get("defaultBranchRef") or {}).get("name")
    ref = repository.get("ref")
    if base == default or not isinstance(ref, dict):
        return None
    if [n for n in (ref.get("open") or {}).get("nodes") or [] if n]:
        return None
    merged = [n for n in (ref.get("merged") or {}).get("nodes") or [] if n]
    if not merged:
        return None
    into = merged[0].get("baseRefName") or default
    if not into or into == base:
        return None
    return {"number": merged[0]["number"], "into": into, "merged_at": merged[0].get("mergedAt")}


def mark_merged_bases(rows: list[dict], curl: CurlFn = _curl) -> None:
    """Set ``status["base_merged"]`` on each of these open PR rows (see :func:`merged_bases`).
    A failed lookup leaves the rows without it: the list still paints."""
    pairs = {(r["repo"], (r.get("status") or {}).get("base") or "") for r in rows}
    try:
        found = merged_bases(pairs, curl)
    except GitHubError:
        logger.exception("could not check which PR bases have merged")
        return
    for r in rows:
        st = r.get("status")
        if isinstance(st, dict):
            st["base_merged"] = found.get((r["repo"], st.get("base") or ""))


def _rows_by_id(query: str, field: str, ids: list[str], curl: CurlFn) -> list[dict]:
    """One batch of PR nodes by id; ids GitHub no longer has are left out. Each node keeps
    the id it was asked by, so the caller can put the rows back in search order."""
    data = gh_graphql(query, {"ids": ids}, curl, partial=True)
    nodes = data.get(field) or []
    return [{**n, "id": i} for i, n in zip(ids, nodes) if n]


def _own_rows(ids: list[str], curl: CurlFn) -> list[dict]:
    """Your PRs' nodes for these ids, in batches fetched in parallel, in the order asked."""
    batches = [ids[i : i + _ROWS_BATCH] for i in range(0, len(ids), _ROWS_BATCH)]
    fetched = gather(*(functools.partial(_rows_by_id, _OWN_ROWS_QUERY, "ownRows", b, curl) for b in batches)) if batches else []
    by_id = {n["id"]: n for nodes in fetched for n in nodes}
    return [by_id[i] for i in ids if i in by_id]


def list_prs(viewer: str, curl: CurlFn = _curl) -> dict:
    """Every bucket of the viewer's dashboard PRs, each row carrying its status.

    ``authored`` and ``review_requested`` come from a single GraphQL request and
    arrive complete -- branch names included, which is what lets pairs and stacks
    form on the first paint. ``tracked`` are the PRs the viewer manually added
    (any repo, any state); they are fetched over REST per entry and carry no
    status, so the dashboard fills those few in itself. ``known_repos`` is the
    sorted union of every repo seen across the three buckets, to populate the
    "add a PR" repo picker.

    The searches need the viewer's login to be built, so it is still passed in;
    what the query returns is used for everything downstream, which is how the
    reply stays self-consistent even if the two ever disagree.
    """
    data = gh_graphql(
        _LIST_IDS_QUERY,
        {
            "authored": f"is:open is:pr author:{viewer}",
            "requested": f"is:open is:pr review-requested:{viewer}",
            "n": 100,
        },
        curl,
    )
    viewer = (data.get("viewer") or {}).get("login") or viewer
    # A search can return a node for something that is not a PullRequest (the
    # inline fragment leaves those empty), so the falsey ones are dropped.
    authored_ids = [n["id"] for n in (data.get("authored") or {}).get("nodes") or [] if n and n.get("id")]
    requested_ids = [n["id"] for n in (data.get("requested") or {}).get("nodes") or [] if n and n.get("id")]
    batches = [(_OWN_ROWS_QUERY, "ownRows", authored_ids[i : i + _ROWS_BATCH]) for i in range(0, len(authored_ids), _ROWS_BATCH)]
    batches += [(_OTHER_ROWS_QUERY, "otherRows", requested_ids[i : i + _ROWS_BATCH]) for i in range(0, len(requested_ids), _ROWS_BATCH)]
    fetched = gather(*(functools.partial(_rows_by_id, q, field, ids, curl) for q, field, ids in batches)) if batches else []
    by_id = {n["id"]: n for nodes in fetched for n in nodes}
    authored_rows = [_row_from_node(by_id[i], viewer, curl) for i in authored_ids if i in by_id]
    requested_rows = [_row_from_node(by_id[i], viewer, curl) for i in requested_ids if i in by_id]
    seen = {(row["repo"], row["number"]) for row in (*authored_rows, *requested_rows)}
    mark_merged_bases(authored_rows, curl)
    tracked_rows = [row for row in list_tracked(viewer, curl) if (row["repo"], row["number"]) not in seen]
    known_repos = sorted({row["repo"] for row in (*authored_rows, *requested_rows, *tracked_rows) if row["repo"]})
    return {
        "viewer": viewer,
        "authored": authored_rows,
        "review_requested": requested_rows,
        "tracked": tracked_rows,
        "known_repos": known_repos,
    }


def list_merged(viewer: str, since: str, curl: CurlFn = _curl) -> list[dict]:
    """Your PRs merged on or after ``since`` (``YYYY-MM-DD``), as list rows."""
    data = gh_graphql(_MERGED_IDS_QUERY, {"q": f"is:pr is:merged author:{viewer} merged:>={since}", "n": 100}, curl)
    viewer = (data.get("viewer") or {}).get("login") or viewer
    ids = [n["id"] for n in (data.get("merged") or {}).get("nodes") or [] if n and n.get("id")]
    return [_row_from_node(n, viewer, curl) for n in _own_rows(ids, curl)]


# What a merged PR's later feedback is read from: its newest conversation comments, reviews,
# and review-thread comments (a review's inline comments sit in its threads).
_POST_MERGE_FIELDS = (
    "author { login } "
    "comments(last: 30) { nodes { author { login } createdAt url body } } "
    "reviews(last: 30) { nodes { author { login } submittedAt url body state } } "
    "reviewThreads(last: 50) { nodes { isResolved comments(last: 10) { nodes { author { login } createdAt url body } } } }"
)


def pr_states(keys: list[tuple[str, int]], curl: CurlFn = _curl, post_merge: bool = False) -> dict[str, dict]:
    """``owner/name#number`` -> ``{state, mergedAt, title, url}`` for each PR asked
    about; one GitHub no longer has is left out rather than failing the rest.

    With ``post_merge``, a merged PR also carries ``post_merge``: what others wrote on it
    after it merged (``post_merge_feedback``)."""
    out: dict[str, dict] = {}
    # The comment lists make each PR's part of the query far heavier, so fewer go per request.
    size = 10 if post_merge else 50
    extra = _POST_MERGE_FIELDS if post_merge else ""
    for start in range(0, len(keys), size):
        batch = keys[start : start + size]
        parts = []
        for i, (repo, number) in enumerate(batch):
            owner, name = repo.split("/", 1)
            parts.append(
                f"p{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) "
                f"{{ pullRequest(number: {int(number)}) {{ state mergedAt title url {extra}}} }}"
            )
        data = gh_graphql("query { " + "\n".join(parts) + " }", curl=curl, partial=True)
        for i, (repo, number) in enumerate(batch):
            pr = (data.get(f"p{i}") or {}).get("pullRequest")
            if pr:
                if post_merge:
                    pr = {
                        "state": pr.get("state"),
                        "mergedAt": pr.get("mergedAt"),
                        "title": pr.get("title"),
                        "url": pr.get("url"),
                        "post_merge": post_merge_feedback(pr),
                    }
                out[f"{repo}#{number}"] = pr
    return out


# A review whose whole text is an lgtm ("lgtm", "LGTM!", "lgtm, thanks") approves and asks nothing.
_BARE_LGTM = re.compile(r"\s*lgtm[\s.!,:)]*(thanks?|thank you|ty)?[\s.!]*", re.IGNORECASE)


def post_merge_feedback(pr: dict) -> list[dict]:
    """What people other than the PR's author wrote on it after it merged, oldest first:
    ``{kind, author, at, url, body, resolved, approval}`` with kind ``comment``, ``review`` or
    ``thread`` (a review-thread comment; ``resolved`` is its thread's state). ``approval`` marks
    a review that only approves: GitHub's Approve with no text, or a bare "lgtm".

    A review with no text of its own (only inline comments, which come as thread comments)
    is left out, so one review is not counted twice. Empty for a PR not merged."""
    merged_at = pr.get("mergedAt")
    if not merged_at:
        return []
    author = ((pr.get("author") or {}).get("login")) or None

    def item(kind: str, node: dict, at: str | None, resolved: bool | None = None) -> dict | None:
        who = (node.get("author") or {}).get("login")
        if not at or at <= merged_at or (author and who == author):
            return None
        body = node.get("body") or ""
        return {
            "kind": kind,
            "author": who,
            "at": at,
            "url": node.get("url"),
            "body": body[:500],
            "resolved": resolved,
            "approval": kind == "review"
            and (
                (node.get("state") == "APPROVED" and not body.strip())
                or bool(_BARE_LGTM.fullmatch(body))
            ),
        }

    found = [item("comment", n, n.get("createdAt")) for n in (pr.get("comments") or {}).get("nodes") or []]
    found += [
        item("review", n, n.get("submittedAt"))
        for n in (pr.get("reviews") or {}).get("nodes") or []
        if (n.get("body") or "").strip() or n.get("state") in ("APPROVED", "CHANGES_REQUESTED")
    ]
    for thread in (pr.get("reviewThreads") or {}).get("nodes") or []:
        found += [
            item("thread", n, n.get("createdAt"), bool(thread.get("isResolved")))
            for n in (thread.get("comments") or {}).get("nodes") or []
        ]
    return sorted((f for f in found if f), key=lambda f: f["at"])


# ---------------------------------------------------------------------------
# Manually-tracked PRs
# ---------------------------------------------------------------------------

# The user can add any PR to the dashboard by repo + number, beyond the ones
# GitHub search surfaces (authored / review-requested). The set persists here.
TRACKED_PATH = DATA_DIR / "tracked.json"
_REPO_RE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
# A git branch name as GitHub accepts one: no spaces, no "..", not starting with "-".
_BRANCH_RE = re.compile(r"(?!-)(?!.*\.\.)[A-Za-z0-9._/-]+")


def load_tracked() -> list[dict]:
    """The manually-tracked PRs as ``{"repo", "number"}`` dicts (empty if none)."""
    try:
        raw = json.loads(TRACKED_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    return [
        {"repo": item["repo"], "number": item["number"]}
        for item in raw
        if isinstance(item, dict) and isinstance(item.get("repo"), str) and isinstance(item.get("number"), int)
    ]


def _save_tracked(entries: list[dict]) -> None:
    TRACKED_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRACKED_PATH.write_text(json.dumps(entries, indent=2))


def _summarize_pull(pull: dict, viewer: str) -> dict:
    """A list-row summary built from a single ``pulls/{number}`` response (as
    opposed to a search-result item), so tracked PRs render like the rest."""
    repo = ((pull.get("base") or {}).get("repo") or {}).get("full_name", "")
    author = (pull.get("user") or {}).get("login")
    return {
        "repo": repo,
        "number": pull["number"],
        "title": pull["title"],
        "author": author,
        "is_mine": author == viewer,
        "state": "draft" if pull.get("draft") else "ready",
        "created_at": pull.get("created_at"),
        "updated_at": pull.get("updated_at"),
        "comments": pull.get("comments", 0),
        "url": pull.get("html_url"),
    }


def add_tracked(repo: str, number: int, curl: CurlFn = _curl) -> dict:
    """Start tracking ``repo#number``, returning its list-row summary.

    Verifies the PR exists and is readable before persisting (so a typo'd repo or
    number is rejected loudly rather than saved as a dead row). Idempotent: adding
    an already-tracked PR just returns its fresh summary.
    """
    if not _REPO_RE.fullmatch(repo):
        raise GitHubError(f"invalid repo {repo!r}: expected 'owner/name'")
    pull = gh_json(f"repos/{repo}/pulls/{number}", curl)
    assert isinstance(pull, dict)
    if not pull.get("number"):
        raise GitHubError(f"could not find {repo}#{number}: {pull.get('message') or 'not found'}")
    entries = load_tracked()
    if not any(e["repo"] == repo and e["number"] == number for e in entries):
        entries.append({"repo": repo, "number": number})
        _save_tracked(entries)
    return {**_summarize_pull(pull, get_viewer(curl)), "tracked": True}


def remove_tracked(repo: str, number: int) -> list[dict]:
    """Stop tracking ``repo#number``. Returns the remaining tracked entries."""
    entries = [e for e in load_tracked() if not (e["repo"] == repo and e["number"] == number)]
    _save_tracked(entries)
    return entries


def list_tracked(viewer: str, curl: CurlFn = _curl) -> list[dict]:
    """Row summaries for every manually-tracked PR.

    Each entry is fetched individually (there is no search for an arbitrary set of
    PRs). An entry that can no longer be read -- deleted, or access revoked -- is
    skipped rather than failing the whole dashboard load.
    """
    rows: list[dict] = []
    for entry in load_tracked():
        try:
            pull = gh_json(f"repos/{entry['repo']}/pulls/{entry['number']}", curl)
        except GitHubError:
            continue
        if isinstance(pull, dict) and pull.get("number"):
            rows.append({**_summarize_pull(pull, viewer), "tracked": True})
    return rows


def find_open_prs_by_heads(wanted: list[dict], curl: CurlFn = _curl) -> list[dict]:
    """Answer many "which open PR owns this branch?" questions in one request.

    This is how a stack is walked: a PR whose base is another PR's head branch is
    stacked on it, and the one it merges into is often not on the viewer's own
    dashboard (someone else's PR, or one they were never asked to review). Each
    entry of ``wanted`` is ``{"repo", "branch"}``; each returned entry is that
    question plus its answer -- the matching row (status included, as in
    :func:`list_prs`) or ``None`` for no open PR, which is how the walk knows it
    has reached the bottom of a stack.

    One aliased GraphQL search per question, all in a single round trip, so the
    depth of a stack costs requests rather than the width of each round. The
    viewer's own login rides along in the same request rather than costing a
    second one per round. The branch goes in as a *variable*, never interpolated
    into the query text. Unlike the REST ``head=owner:branch`` filter this
    replaces, the search qualifier also finds a PR pushed from a fork.
    """
    for entry in wanted:
        if not _REPO_RE.fullmatch(entry["repo"]):
            raise GitHubError(f"invalid repo {entry['repo']!r}: expected 'owner/name'")
    if not wanted:
        return []
    declarations = ", ".join(f"$q{i}: String!" for i in range(len(wanted)))
    searches = " ".join(
        f"b{i}: search(query: $q{i}, type: ISSUE, first: 5) {{ nodes {{ ... on PullRequest {{ {_LIST_ROW_FIELDS} }} }} }}"
        for i in range(len(wanted))
    )
    variables = {
        f"q{i}": f"repo:{entry['repo']} is:open is:pr head:{entry['branch']}"
        for i, entry in enumerate(wanted)
    }
    data = gh_graphql(f"query({declarations}) {{ viewer {{ login }} {searches} }}", variables, curl)
    viewer = (data.get("viewer") or {}).get("login", "")
    answers = []
    for i, entry in enumerate(wanted):
        nodes = [n for n in (data.get(f"b{i}") or {}).get("nodes") or [] if n]
        # ``head:`` is a search qualifier, not an exact-match filter, so the
        # branch name is confirmed rather than assumed.
        match = next((n for n in nodes if n.get("headRefName") == entry["branch"]), None)
        answers.append({**entry, "pr": _row_from_node(match, viewer, curl) if match else None})
    return answers


def gather(*thunks: Callable[[], object]) -> list:
    """Run independent calls at once and return their results in order.

    Every GitHub call here is a blocking ``latchkey curl`` subprocess, so calls
    that do not depend on each other have no reason to queue behind one another;
    a person is waiting on the other end of them. An exception in any of them
    propagates, as it would if they had run in sequence -- and the results come
    back in the order they were asked for, never the order they finished in, so
    a caller unpacking them is reading what it thinks it is.

    One call runs on the calling thread: a pool for it would cost a thread and
    buy nothing. None at all is the degenerate case a caller building its list
    of work hits when there is no work, and it answers with no list rather than
    the ``max_workers=0`` the pool would refuse.
    """
    if not thunks:
        return []
    if len(thunks) == 1:
        return [thunks[0]()]
    with ThreadPoolExecutor(max_workers=len(thunks)) as pool:
        return [future.result() for future in [pool.submit(thunk) for thunk in thunks]]


def base_branch_state(repo: str, base: str, curl: CurlFn = _curl) -> dict:
    """Whether a PR's base branch has itself been merged, and the repo's default branch.

    A stacked PR's base is another PR's head; once that PR merges, merging its
    branch in again is pointless and the default branch is the one to catch up
    with. Answers ``{"default_branch", "merged_pr"}`` -- ``merged_pr`` is
    ``{"number", "merged_at", "into"}`` for the merged PR whose head is ``base``,
    or None -- in one GraphQL round trip, the branch passed as a variable.
    """
    if not _REPO_RE.fullmatch(repo):
        raise GitHubError(f"invalid repo {repo!r}: expected 'owner/name'")
    owner, name = repo.split("/", 1)
    data = gh_graphql(
        """query($owner: String!, $name: String!, $base: String!) {
          repository(owner: $owner, name: $name) {
            defaultBranchRef { name }
            pullRequests(headRefName: $base, states: MERGED, first: 5,
                         orderBy: {field: UPDATED_AT, direction: DESC}) {
              nodes { number mergedAt baseRefName }
            }
          }
        }""",
        {"owner": owner, "name": name, "base": base},
        curl,
    )
    repository = data.get("repository") or {}
    default = (repository.get("defaultBranchRef") or {}).get("name") or "main"
    nodes = [n for n in (repository.get("pullRequests") or {}).get("nodes") or [] if n]
    merged = nodes[0] if nodes and base != default else None
    return {
        "default_branch": default,
        "merged_pr": {"number": merged["number"], "merged_at": merged.get("mergedAt"), "into": merged.get("baseRefName")}
        if merged else None,
    }


def enrich_status(repo: str, number: int, curl: CurlFn = _curl) -> dict:
    """The full status signals for one PR (CI, review decision, conflicts, diffstat)."""
    pr = gh_json(f"repos/{repo}/pulls/{number}", curl)
    assert isinstance(pr, dict)
    # A failed lookup (deleted PR, revoked access, rate limit) comes back as an
    # error object -- a dict with a ``message`` but none of a pull's fields.
    # Guard before indexing, in the spirit of ``add_tracked``/``list_tracked``, so
    # the route reports a clean error instead of a 500 from ``KeyError: 'head'``.
    if "head" not in pr:
        raise GitHubError(f"could not read {repo}#{number}: {pr.get('message') or 'not a pull request'}")
    sha = pr["head"]["sha"]
    # These reads are independent once the PR fetch has completed.
    check_runs, combined, reviews, comments = gather(
        lambda: gh_json(f"repos/{repo}/commits/{sha}/check-runs", curl),
        lambda: gh_json(f"repos/{repo}/commits/{sha}/status", curl),
        lambda: _all_comments(f"repos/{repo}/pulls/{number}/reviews", curl),
        lambda: _all_comments(f"repos/{repo}/issues/{number}/comments", curl) if pr.get("comments") else [],
    )
    assert isinstance(check_runs, dict) and isinstance(combined, dict) and isinstance(reviews, list)
    return {
        "repo": repo,
        "number": number,
        # The PR's GraphQL node id (from the REST response) -- the handle the
        # draft <-> ready-for-review mutations take.
        "node_id": pr.get("node_id"),
        "title": pr["title"],
        "body": pr.get("body") or "",
        "author": pr["user"]["login"],
        "state": "draft" if pr.get("draft") else "ready",
        "base": pr["base"]["ref"],
        "base_sha": pr["base"]["sha"],
        "head": pr["head"]["ref"],
        "head_sha": sha,
        "head_repo": (pr["head"].get("repo") or {}).get("full_name", repo),
        "created_at": pr["created_at"],
        "updated_at": pr["updated_at"],
        "ci": _ci_verdict(check_runs, combined),
        "review_decision": _review_decision(reviews),
        "reviewer_lgtm": _reviewer_lgtm([*comments, *reviews]),
        "has_conflicts": pr.get("mergeable_state") == "dirty",
        "mergeable_state": pr.get("mergeable_state"),
        "diffstat": {
            "additions": pr.get("additions", 0),
            "deletions": pr.get("deletions", 0),
            "changed_files": pr.get("changed_files", 0),
            "commits": pr.get("commits", 0),
        },
        "comment_counts": {
            "general": pr.get("comments", 0),
            "line_level": pr.get("review_comments", 0),
            "reviews": len(reviews),
        },
        "url": pr["html_url"],
    }


def get_merge_base(repo: str, base_sha: str, head_sha: str, head_repo: str = "", curl: CurlFn = _curl) -> str | None:
    """The commit where the PR forked off its base -- the fork point GitHub diffs against.

    GitHub's PR diff is three-dot (``merge-base...head``): it shows only what the
    PR itself changed, measured from the common ancestor, not from the base
    branch's current tip. Diffing a file against the base tip instead folds in
    every change that landed on the base branch since the fork, which is why the
    full-file diff can balloon far past what GitHub shows. The three-dot
    ``compare`` endpoint returns that ancestor as ``merge_base_commit.sha``. For a
    PR from a fork, the head commit lives in another repo, so the head side is
    qualified as ``owner:sha``. Returns None if the compare can't be resolved (the
    caller falls back to the base tip).
    """
    head_ref = head_sha
    if head_repo and head_repo != repo:
        head_ref = f"{head_repo.split('/')[0]}:{head_sha}"
    data = gh_json(f"repos/{repo}/compare/{base_sha}...{head_ref}", curl)
    if isinstance(data, dict):
        merge_base = (data.get("merge_base_commit") or {}).get("sha")
        if merge_base:
            return merge_base
    return None


def files_changed_at(repo: str, base_sha: str, head_sha: str, head_repo: str = "", curl: CurlFn = _curl) -> tuple[list[str], str | None]:
    """The paths a PR changed as of an earlier head commit ``head_sha``, and the
    commit it forked from then (its merge base with ``base_sha``).

    Three-dot compare against the base branch, the same measure GitHub's PR diff
    uses, so it is what the PR's file list *was* at that commit. The "changes
    since" view needs it for files the PR has since stopped touching, which the
    current file list no longer names. Compare caps its file list at 300.
    """
    head_ref = head_sha
    if head_repo and head_repo != repo:
        head_ref = f"{head_repo.split('/')[0]}:{head_sha}"
    data = gh_json(f"repos/{repo}/compare/{base_sha}...{head_ref}", curl)
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise GitHubError(f"could not compare {base_sha[:7]}...{head_sha[:7]}: {data.get('message') if isinstance(data, dict) else data}")
    paths = [f["filename"] for f in data["files"] if isinstance(f, dict) and f.get("filename")]
    return paths, (data.get("merge_base_commit") or {}).get("sha")


def list_changed_files(repo: str, number: int, curl: CurlFn = _curl) -> list[dict]:
    """Changed files for a PR (paginated)."""
    files: list[dict] = []
    # GitHub caps PR files at 3000; 30 pages of 100 covers any PR.
    for page in range(1, 31):
        chunk = gh_json(f"repos/{repo}/pulls/{number}/files?per_page=100&page={page}", curl)
        assert isinstance(chunk, list)
        if not chunk:
            break
        for entry in chunk:
            files.append({
                "path": entry["filename"],
                "previous_path": entry.get("previous_filename"),
                "status": entry["status"],
                "additions": entry.get("additions", 0),
                "deletions": entry.get("deletions", 0),
                # GitHub omits ``patch`` for binary files, but also for entries with
                # no textual diff to show -- notably a pure rename or copy (content
                # unchanged). additions/deletions don't disambiguate (binary files
                # report 0/0 too), so key off status: only a patchless *modified*
                # file is treated as binary; a renamed/copied entry without a patch
                # is an unchanged move, not binary.
                "is_binary": (
                    entry.get("patch") is None
                    and entry["status"] not in ("added", "removed", "renamed", "copied")
                ),
            })
        if len(chunk) < 100:
            break
    return files


# ---------------------------------------------------------------------------
# Review-comment thread state (GraphQL-only: resolve / unresolve)
# ---------------------------------------------------------------------------


_REVIEW_THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100) {
        nodes {
          id
          isResolved
          isCollapsed
          comments(first: 100) { nodes { databaseId path } }
        }
      }
    }
  }
}
"""


def list_review_threads(repo: str, number: int, curl: CurlFn = _curl) -> list[dict]:
    """Every review-comment thread on a PR with its resolution state.

    Each thread's ``comment_ids`` are the review comments' ``databaseId`` values,
    which equal the REST review-comment ``id`` -- the join the frontend uses to
    map a REST line comment to its GraphQL thread. Capped at the first 100 threads
    (each with its first 100 comments), which covers any realistic PR.
    """
    owner, name = repo.split("/", 1)
    data = gh_graphql(_REVIEW_THREADS_QUERY, {"owner": owner, "name": name, "number": number}, curl)
    pull_request = (data.get("repository") or {}).get("pullRequest") or {}
    nodes = (pull_request.get("reviewThreads") or {}).get("nodes") or []
    threads: list[dict] = []
    for node in nodes:
        comment_nodes = (node.get("comments") or {}).get("nodes") or []
        comment_ids = [c["databaseId"] for c in comment_nodes if c.get("databaseId") is not None]
        threads.append({
            "id": node["id"],
            "is_resolved": bool(node.get("isResolved")),
            "comment_ids": comment_ids,
        })
    return threads


_RESOLVE_THREAD_MUTATION = """
mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) {
    thread { id isResolved }
  }
}
"""

_UNRESOLVE_THREAD_MUTATION = """
mutation($threadId: ID!) {
  unresolveReviewThread(input: {threadId: $threadId}) {
    thread { id isResolved }
  }
}
"""


def resolve_review_thread(thread_id: str, curl: CurlFn = _curl) -> dict:
    """Mark a review-comment thread resolved. ``thread_id`` is its GraphQL node id."""
    data = gh_graphql(_RESOLVE_THREAD_MUTATION, {"threadId": thread_id}, curl)
    return (data.get("resolveReviewThread") or {}).get("thread") or {}


def unresolve_review_thread(thread_id: str, curl: CurlFn = _curl) -> dict:
    """Reopen a resolved review-comment thread. ``thread_id`` is its GraphQL node id."""
    data = gh_graphql(_UNRESOLVE_THREAD_MUTATION, {"threadId": thread_id}, curl)
    return (data.get("unresolveReviewThread") or {}).get("thread") or {}


# ---------------------------------------------------------------------------
# Draft <-> ready-for-review (GraphQL-only)
# ---------------------------------------------------------------------------


def get_pr_node_id(repo: str, number: int, curl: CurlFn = _curl) -> str:
    """The PR's GraphQL node id, via a single REST PR fetch.

    The draft <-> ready-for-review mutations take the node id; this resolves it
    with one lightweight ``GET /repos/{repo}/pulls/{number}`` rather than the
    full ``enrich_status`` (which fires several calls to assemble CI/review/diff
    signals the toggle does not need). Raises GitHubError if the id is missing.
    """
    pr = gh_json(f"repos/{repo}/pulls/{number}", curl)
    assert isinstance(pr, dict)
    node_id = pr.get("node_id")
    if not node_id:
        raise GitHubError(f"could not resolve the node id for {repo}#{number}")
    return node_id


_MARK_READY_MUTATION = """
mutation($pullRequestId: ID!) {
  markPullRequestReadyForReview(input: {pullRequestId: $pullRequestId}) {
    pullRequest { id isDraft }
  }
}
"""

_CONVERT_TO_DRAFT_MUTATION = """
mutation($pullRequestId: ID!) {
  convertPullRequestToDraft(input: {pullRequestId: $pullRequestId}) {
    pullRequest { id isDraft }
  }
}
"""


def mark_pr_ready(pr_node_id: str, curl: CurlFn = _curl) -> dict:
    """Take a draft PR out of draft. ``pr_node_id`` is the PR's GraphQL node id."""
    data = gh_graphql(_MARK_READY_MUTATION, {"pullRequestId": pr_node_id}, curl)
    return (data.get("markPullRequestReadyForReview") or {}).get("pullRequest") or {}


def convert_pr_to_draft(pr_node_id: str, curl: CurlFn = _curl) -> dict:
    """Convert a ready PR back to a draft. ``pr_node_id`` is the PR's GraphQL node id."""
    data = gh_graphql(_CONVERT_TO_DRAFT_MUTATION, {"pullRequestId": pr_node_id}, curl)
    return (data.get("convertPullRequestToDraft") or {}).get("pullRequest") or {}


# ---------------------------------------------------------------------------
# Repo files shown as images in PR descriptions and comments
# ---------------------------------------------------------------------------

# A description often shows screenshots committed to the repo itself
# (``github.com/<o>/<r>/blob/<ref>/<path>?raw=true``). In a private repo GitHub
# serves those only to a signed-in browser, and this app's page is not one, so
# the page asks this service for them and it reads them through the API instead.
_REPO_FILE_URL = re.compile(
    r"^https://(?:github\.com/(?P<o>[\w.-]+)/(?P<r>[\w.-]+)/(?:blob|raw)"
    r"|raw\.githubusercontent\.com/(?P<o2>[\w.-]+)/(?P<r2>[\w.-]+))/(?P<rest>[^?#]+)"
)
IMAGE_CACHE = DATA_DIR / "images"
# An image this large is a mistake or an attack, not a screenshot.
_MAX_IMAGE_BYTES = 25 * 1024**2


def repo_file_image(url: str, curl: CurlFn = _curl) -> bytes | None:
    """The bytes of a repo file a PR body links as an image, or None when it is not one GitHub has.

    The ref and the path share one slash-separated tail (``a/b/c.png`` may be ref
    ``a`` path ``b/c.png`` or ref ``a/b`` path ``c.png``), so each split is tried,
    shortest ref first, the way GitHub resolves it. A found image is kept under
    ``IMAGE_CACHE`` by its URL, so a description is fetched once.
    """
    m = _REPO_FILE_URL.match(url)
    if not m:
        return None
    owner, repo = m["o"] or m["o2"], m["r"] or m["r2"]
    parts = [p for p in m["rest"].split("/") if p]
    key = hashlib.sha256(url.encode()).hexdigest()
    cached = IMAGE_CACHE / key
    if cached.is_file():
        return cached.read_bytes()
    for i in range(1, len(parts)):
        ref, path = "/".join(parts[:i]), "/".join(parts[i:])
        api_url = f"{API}/repos/{owner}/{repo}/contents/{path}?ref={ref}"
        out = _with_retries(
            f"GET {api_url}",
            lambda api_url=api_url: curl(
                ["-H", "Accept: application/vnd.github.raw", "-w", _STATUS_MARKER + "%{http_code}", api_url]
            ),
        )
        idx = out.rfind(_STATUS_MARKER.encode())
        status = int(out[idx + len(_STATUS_MARKER):]) if idx >= 0 else 0
        if status == 200 and 0 < idx <= _MAX_IMAGE_BYTES:
            IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tmp")
            tmp.write_bytes(out[:idx])
            tmp.replace(cached)
            return out[:idx]
    return None


# ---------------------------------------------------------------------------
# Conversation (read) + write-back (comments, reviews, edits)
# ---------------------------------------------------------------------------


def get_conversation(repo: str, number: int, curl: CurlFn = _curl) -> dict:
    """The PR's general comments, reviews, and line-level review comments.

    Each line-level ``review_comments`` entry is enriched with its GraphQL
    ``thread_id`` and ``is_resolved`` (matched by REST comment id <-> GraphQL
    ``databaseId``). A comment with no matching thread gets ``thread_id: None,
    is_resolved: False``. Thread state is fetched best-effort: if the GraphQL
    call fails (e.g. the credential lacks the GraphQL scope) the comments still
    render, just without resolution state.
    """
    issue_comments = gh_json(f"repos/{repo}/issues/{number}/comments?per_page=100", curl)
    reviews = gh_json(f"repos/{repo}/pulls/{number}/reviews?per_page=100", curl)
    review_comments = gh_json(f"repos/{repo}/pulls/{number}/comments?per_page=100", curl)
    assert isinstance(issue_comments, list) and isinstance(reviews, list) and isinstance(review_comments, list)

    # Map each review-comment id to its thread, so line comments can show whether
    # their thread is resolved. Degrade gracefully if thread state can't be read.
    thread_by_comment_id: dict[int, dict] = {}
    try:
        threads = list_review_threads(repo, number, curl)
    except GitHubError as exc:
        logger.warning("Failed to fetch review-thread state for {} #{}: {}", repo, number, exc)
        threads = []
    for thread in threads:
        for comment_id in thread["comment_ids"]:
            thread_by_comment_id[comment_id] = thread

    def _user(obj: dict) -> str:
        return (obj.get("user") or {}).get("login", "?")

    return {
        "comments": [
            {"id": c["id"], "user": _user(c), "created_at": c["created_at"], "body": c.get("body") or "", "url": c.get("html_url")}
            for c in issue_comments
        ],
        "reviews": [
            {"id": r["id"], "user": _user(r), "state": r.get("state"), "submitted_at": r.get("submitted_at"), "body": r.get("body") or "", "url": r.get("html_url")}
            for r in reviews
            if r.get("state") != "PENDING"
        ],
        "review_comments": [
            {
                "id": rc["id"], "user": _user(rc), "path": rc["path"],
                "line": rc.get("line") or rc.get("original_line"),
                "side": rc.get("side", "RIGHT"), "body": rc.get("body") or "",
                "created_at": rc.get("created_at"), "url": rc.get("html_url"),
                # ``diff_hunk`` is the surrounding diff snippet GitHub shows above a
                # line comment; ``in_reply_to_id`` links a reply to its thread root.
                "diff_hunk": rc.get("diff_hunk") or "",
                "in_reply_to_id": rc.get("in_reply_to_id"),
                # GraphQL thread state, matched by REST comment id <-> databaseId.
                "thread_id": (thread_by_comment_id.get(rc["id"]) or {}).get("id"),
                "is_resolved": (thread_by_comment_id.get(rc["id"]) or {}).get("is_resolved", False),
            }
            for rc in review_comments
        ],
    }


def add_issue_comment(repo: str, number: int, body: str, curl: CurlFn = _curl) -> dict:
    """Post a general (conversation) comment on the PR."""
    return gh_request("POST", f"repos/{repo}/issues/{number}/comments", {"body": body}, curl)


def delete_issue_comment(repo: str, comment_id: int, curl: CurlFn = _curl) -> None:
    """Delete a general comment (used for clean test round-trips)."""
    gh_request("DELETE", f"repos/{repo}/issues/comments/{comment_id}", curl=curl)


def update_pr(repo: str, number: int, fields: dict, curl: CurlFn = _curl) -> dict:
    """Edit the PR title and/or body."""
    allowed = {k: v for k, v in fields.items() if k in ("title", "body")}
    if not allowed:
        raise GitHubError("nothing to update (expected title and/or body)")
    return gh_request("PATCH", f"repos/{repo}/pulls/{number}", allowed, curl)


def set_pr_base(repo: str, number: int, base: str, curl: CurlFn = _curl) -> dict:
    """Point a PR at another base branch (a stacked PR whose parent has merged)."""
    if not base or not _BRANCH_RE.fullmatch(base):
        raise GitHubError(f"invalid base branch: {base!r}")
    return gh_request("PATCH", f"repos/{repo}/pulls/{number}", {"base": base}, curl)


def set_pr_state(repo: str, number: int, state: str, curl: CurlFn = _curl) -> dict:
    """Close or reopen a PR. ``state`` is "closed" or "open"."""
    if state not in ("open", "closed"):
        raise GitHubError(f"invalid state: {state!r} (expected 'open' or 'closed')")
    return gh_request("PATCH", f"repos/{repo}/pulls/{number}", {"state": state}, curl)


def merge_pr(repo: str, number: int, method: str = "merge", curl: CurlFn = _curl) -> dict:
    """Merge a PR. ``method`` is "merge", "squash", or "rebase"."""
    if method not in ("merge", "squash", "rebase"):
        raise GitHubError(f"invalid merge method: {method!r}")
    return gh_request("PUT", f"repos/{repo}/pulls/{number}/merge", {"merge_method": method}, curl)


def create_review(
    repo: str, number: int, commit_id: str, body: str, event: str, comments: list[dict], curl: CurlFn = _curl
) -> dict:
    """Create a review. ``event`` is one of COMMENT / APPROVE / REQUEST_CHANGES,
    or empty/"PENDING_CREATE" to leave it pending (used for clean test round-trips).
    ``comments`` are ``{path, line, side, body}`` line-level comments.
    """
    payload: dict = {"commit_id": commit_id, "comments": comments}
    if body:
        payload["body"] = body
    if event and event != "PENDING_CREATE":
        payload["event"] = event
    return gh_request("POST", f"repos/{repo}/pulls/{number}/reviews", payload, curl)


def delete_pending_review(repo: str, number: int, review_id: int, curl: CurlFn = _curl) -> None:
    """Delete a still-pending review (used for clean test round-trips)."""
    gh_request("DELETE", f"repos/{repo}/pulls/{number}/reviews/{review_id}", curl=curl)


# ---------------------------------------------------------------------------
# Repo source-tree fetch + cache (the "auto-clone")
# ---------------------------------------------------------------------------


class RepoTree(NamedTuple):
    """An extracted source tree at a specific commit, on disk."""

    repo: str
    sha: str
    root: Path


def repo_slug(repo: str) -> str:
    """A filesystem-safe directory name for a ``owner/name`` repo.

    Public so other modules that key on-disk caches by repo (e.g. the prep store
    in ``prepare``) share this exact scheme instead of reaching for a private helper.
    """
    return repo.replace("/", "__")


def _touch_recency(entry: Path) -> None:
    """Bump ``entry``'s mtime so LRU eviction treats a just-accessed tree as fresh."""
    try:
        os.utime(entry, None)
    except OSError:
        pass


def _tree_bytes(path: Path) -> int:
    """Total size of the regular files under ``path`` (symlinks not followed).

    ``os.walk`` does not descend into symlinks, so a prepared tree's prep sidecar
    and ``node_modules`` -- which are symlinks into the shared prep store -- are
    not counted here; those bytes live in (and are bounded by) the prep store.
    """
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            try:
                total += (Path(dirpath) / name).lstat().st_size
            except OSError:
                pass
    return total


def _entry_mtime(entry: Path) -> float:
    """The entry directory's mtime -- its LRU recency -- or 0.0 if unreadable."""
    try:
        return entry.stat().st_mtime
    except OSError:
        return 0.0


def _cache_entries(root: Path | None = None) -> list[Path]:
    """Every extracted-tree entry (``<slug>/<sha>``) currently in the repo cache.

    ``root`` defaults to ``REPO_CACHE``, which is a *relative* path -- resolved
    against the cwd on every use. A caller that will list the cache later, from
    another thread, should resolve it once up front and pass it here rather than
    trusting the cwd to be what it was.
    """
    root = root or REPO_CACHE
    if not root.is_dir():
        return []
    entries: list[Path] = []
    for repo_dir in root.iterdir():
        if not repo_dir.is_dir():
            continue
        entries.extend(sha_dir for sha_dir in repo_dir.iterdir() if sha_dir.is_dir())
    return entries


# Each entry records its own size here, written when the tree is extracted and
# refreshed whenever something changes the tree on disk. Without it, deciding
# whether the cache is over its cap meant walking every byte of every entry --
# measured at 16 seconds across 111 trees / 7 GB, paid on the critical path of
# opening a PR, which is far longer than the fetch that triggered it.
_SIZE_FILE = ".tree-bytes"


SizeFn = Callable[[Path], int]


def record_tree_size(entry: Path, measure: SizeFn = _tree_bytes) -> int:
    """Measure ``entry`` and record it alongside the tree. Returns the size.

    Call after anything that changes what is on disk under an entry (extraction,
    or a ``prepare`` run that materializes a real ``node_modules`` / venv into
    it), so the recorded number stays the true one.

    The entry's mtime is restored afterwards: that mtime *is* its LRU recency,
    so measuring a tree must not make it look freshly used -- otherwise sizing
    the cache reorders the very list eviction is about to sort.

    ``measure`` is the injectable seam for how a tree is sized, so a test can
    count the walks without reaching into the module.
    """
    size = measure(entry)
    try:
        before = entry.stat().st_mtime
        (entry / _SIZE_FILE).write_text(str(size))
        os.utime(entry, (before, before))
    except OSError:
        pass   # best-effort: a missing record just means it is measured again
    return size


def _entry_bytes(entry: Path, measure: SizeFn = _tree_bytes) -> int:
    """``entry``'s recorded size, measuring and recording it if it has none.

    The fallback is what carries entries written before sizes were recorded --
    and each one pays for itself once.
    """
    try:
        return int((entry / _SIZE_FILE).read_text())
    except (OSError, ValueError):
        return record_tree_size(entry, measure)


def _evict_repo_cache(keep_bytes: int, protect: Path, root: Path | None = None) -> None:
    """Evict least-recently-used extracted trees until the cache fits ``keep_bytes``.

    Recency is the entry directory's mtime, bumped on every access (hit or miss)
    by ``ensure_repo_tree``. ``protect`` (the tree just fetched/accessed) is never
    evicted, even if it alone exceeds the cap. Sizes come from each entry's own
    record (``_entry_bytes``), written at extraction and refreshed by ``prepare``
    when it materializes into a tree; symlinks are not followed when measuring,
    so the shared prep-store artifacts an exact-reuse checkout links to are not
    counted against this cache. ``rmtree`` likewise does not follow symlinks, so
    removing an entry drops only its own files. Best-effort: a failed removal is
    skipped. ``root`` is which cache to sweep, for a caller running off the
    thread (and therefore possibly the cwd) the path was resolved against.
    """
    protect_resolved = protect.resolve()
    sized = [(entry, _entry_bytes(entry)) for entry in _cache_entries(root)]
    total = sum(size for _entry, size in sized)
    if total <= keep_bytes:
        return
    candidates = [(entry, size) for entry, size in sized if entry.resolve() != protect_resolved]
    candidates.sort(key=lambda pair: _entry_mtime(pair[0]))
    for entry, size in candidates:
        if total <= keep_bytes:
            break
        shutil.rmtree(entry, ignore_errors=True)
        total -= size


class GitStoreUnavailable(GitHubError):
    """The repo's git store could not produce a tree, so the caller downloads a tarball."""


GitCheckoutFn = Callable[[str, str, Path], None]

# Two misses on one repo must not fetch into its store at once (git's own ref
# and pack locks would fail the second), so each store has a lock of its own.
_git_store_locks: dict[Path, threading.Lock] = {}
_git_store_locks_guard = threading.Lock()


def _git_store_lock(store: Path) -> threading.Lock:
    with _git_store_locks_guard:
        return _git_store_locks.setdefault(store, threading.Lock())


def _run_git(args: list[str], timeout: float = 600) -> bytes:
    try:
        result = subprocess.run(["git", *args], capture_output=True, check=False, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitStoreUnavailable(f"git {args[-2:]} could not run: {exc}") from exc
    if result.returncode != 0:
        raise GitStoreUnavailable(f"git failed ({result.returncode}): {result.stderr.decode(errors='replace')[:500]}")
    return result.stdout


def _gateway_git_remote(repo: str) -> tuple[list[str], str]:
    """The git config and URL that fetch ``repo`` through the latchkey credential
    gateway, the way the workspace's GitHub sync does."""
    gateway = os.environ.get("LATCHKEY_GATEWAY", "").rstrip("/")
    password = os.environ.get("LATCHKEY_GATEWAY_PASSWORD", "")
    if not gateway or not password:
        raise GitStoreUnavailable("no latchkey gateway in the environment")
    config = ["-c", f"http.{gateway}/.extraHeader=X-Latchkey-Gateway-Password: {password}"]
    return config, f"{gateway}/gateway/https://github.com/{repo}.git"


def _git_checkout(repo: str, sha: str, dest_root: Path) -> None:
    """Write ``repo``'s files at ``sha`` into ``dest_root`` from the repo's git store.

    The commit is fetched into the store first when the store lacks it, under a
    ref of its own so git's garbage collection never drops it. The files come
    out through ``git archive``, so the tree matches the tarball GitHub would
    have served (``export-ignore`` honoured) and the store's index is untouched.
    """
    store = (GIT_STORE / f"{repo_slug(repo)}.git").resolve()
    with _git_store_lock(store):
        if not (store / "HEAD").exists():
            store.mkdir(parents=True, exist_ok=True)
            _run_git(["init", "-q", "--bare", str(store)])
        present = subprocess.run(
            ["git", "--git-dir", str(store), "cat-file", "-e", f"{sha}^{{commit}}"],
            capture_output=True,
            check=False,
        )
        if present.returncode != 0:
            config, url = _gateway_git_remote(repo)
            _run_git([*config, "--git-dir", str(store), "fetch", "-q", "--no-tags", url, f"+{sha}:refs/pr-review/{sha}"])
    dest_root.mkdir(parents=True, exist_ok=True)
    # Piped straight into tar: unpacking a large tree through ``tarfile`` took six
    # times as long as tar itself. A git tree cannot name a path outside itself,
    # and GNU tar refuses ``..`` members regardless.
    archive = subprocess.Popen(
        ["git", "--git-dir", str(store), "archive", "--format=tar", sha],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    archive_out, archive_errs = archive.stdout, archive.stderr
    if archive_out is None or archive_errs is None:
        archive.kill()
        raise GitStoreUnavailable("git archive started without its pipes")
    try:
        unpacked = subprocess.run(
            ["tar", "-x", "--no-same-owner", "-C", str(dest_root)],
            stdin=archive_out,
            capture_output=True,
            check=False,
            timeout=600,
        )
    finally:
        archive_out.close()
        archive_err = archive_errs.read()
        archive.wait()
    if archive.returncode != 0 or unpacked.returncode != 0:
        raise GitStoreUnavailable(
            f"git archive ({archive.returncode}) | tar ({unpacked.returncode}) failed: "
            f"{(archive_err or unpacked.stderr).decode(errors='replace')[:500]}"
        )


def ensure_repo_tree(
    repo: str, sha: str, curl: CurlFn = _curl, git_checkout: GitCheckoutFn | None = None
) -> RepoTree:
    """Fetch+extract the repo at ``sha`` (cached). Reuses existing GitHub auth.

    ``repo`` is the full ``owner/name`` of the repo that hosts the commit (for a
    PR this is the head repo, which may be a fork). The tree comes out of the
    repo's git store when it can (``_git_checkout``), and from a tarball download
    when it cannot. ``git_checkout`` is the seam for the store, so a test can
    stand one in without reaching GitHub.
    """
    dest = REPO_CACHE / repo_slug(repo) / sha
    marker = dest / ".extracted"
    if marker.exists():
        _touch_recency(dest)
        root = next(p for p in dest.iterdir() if p.is_dir())
        return RepoTree(repo=repo, sha=sha, root=root)

    dest.mkdir(parents=True, exist_ok=True)
    checkout_root = dest / f"{repo.split('/')[-1]}-{sha[:7]}"
    try:
        (git_checkout or _git_checkout)(repo, sha, checkout_root)
    except GitStoreUnavailable as exc:
        # The store is the cheap path, not the only one: a repo git cannot reach
        # (no gateway, a fork the token cannot clone) still opens from a tarball.
        logger.info(f"git store unavailable for {repo}@{sha[:7]}, downloading a tarball instead: {exc}")
        shutil.rmtree(checkout_root, ignore_errors=True)
        tarball = dest / "src.tar.gz"
        # The tarball endpoint 302-redirects to codeload; -L follows it with auth.
        raw = curl(["-L", f"{API}/repos/{repo}/tarball/{sha}"])
        tarball.write_bytes(raw)
        with tarfile.open(tarball, "r:gz") as tf:
            _safe_extract(tf, dest)
        tarball.unlink()
    marker.write_text(sha)
    # Size is measured once, here, while the tree is already hot in the page
    # cache -- and recorded, so deciding whether the cache is over its cap never
    # walks the whole cache again.
    record_tree_size(dest)
    # Mark this fresh entry most-recently-used, then reclaim disk if it pushed
    # the cache over its cap. Eviction runs only on a miss -- the only time the
    # cache grows -- so a warm hit stays a cheap mtime bump. It is also handed
    # off rather than awaited: the caller is a person waiting for a diff, and
    # housekeeping the disk is not something they asked for.
    _touch_recency(dest)
    _evict_later(dest)
    root = next(p for p in dest.iterdir() if p.is_dir())
    return RepoTree(repo=repo, sha=sha, root=root)


# One eviction at a time, off the request thread. A second miss arriving while
# one is still running does not need its own sweep: the running one sees the
# newer entry too (it lists the cache when it starts), and two sweeps deleting
# by the same rule would race over the same entries. The lock *is* the
# single-flight -- held for the whole sweep and taken without blocking, so a
# caller who cannot have it simply leaves rather than queueing a second one.
_eviction_lock = threading.Lock()
# Named so a test can wait for the sweep it scheduled instead of racing it.
_EVICTION_THREAD_NAME = "pr-review-cache-evict"


def _evict_later(protect: Path) -> None:
    """Reclaim disk in the background, if a sweep is not already going.

    Which cache to sweep is settled here, on the caller's thread, because
    ``REPO_CACHE`` is relative to the cwd and the sweep reads it later.
    """
    root, protect = REPO_CACHE.resolve(), protect.resolve()
    if not _eviction_lock.acquire(blocking=False):
        return

    def run() -> None:
        try:
            _evict_repo_cache(_REPO_CACHE_MAX_BYTES, protect=protect, root=root)
        except OSError as exc:
            # Everything this touches is the filesystem (sizing entries, removing
            # them), and it is housekeeping nobody asked for -- a disk that says
            # no is logged, not raised out of a thread where it would be lost.
            logger.warning(f"repo-cache eviction failed: {exc}")
        finally:
            _eviction_lock.release()

    try:
        threading.Thread(target=run, name=_EVICTION_THREAD_NAME, daemon=True).start()
    except RuntimeError as exc:
        # The lock says "a sweep is running", so a sweep that never started has to
        # give it back or the cache stops sweeping for the life of the process.
        # Not raised: the caller is opening a PR, and housekeeping that could not
        # find a thread to run on is not a reason to fail that.
        _eviction_lock.release()
        logger.warning(f"could not start repo-cache eviction: {exc}")


def _safe_extract(tf: tarfile.TarFile, dest: Path) -> None:
    """Extract guarding against path traversal outside ``dest``."""
    dest_resolved = dest.resolve()
    for member in tf.getmembers():
        target = (dest / member.name).resolve()
        if not str(target).startswith(str(dest_resolved)):
            raise GitHubError(f"unsafe path in tarball: {member.name}")
    # The explicit check above is the primary guard; the "data" filter is a
    # second line of defense (and silences the 3.14 default-filter warning).
    tf.extractall(dest, filter="data")


def _read_tree_bytes(tree: RepoTree, rel_path: str) -> bytes | None:
    """Raw bytes of a file in an extracted tree. None if missing."""
    target = (tree.root / rel_path).resolve()
    if not str(target).startswith(str(tree.root.resolve())):
        raise GitHubError(f"path escapes tree: {rel_path}")
    if not target.is_file():
        return None
    return target.read_bytes()


def read_tree_file(tree: RepoTree, rel_path: str) -> str | None:
    """Read a file from an extracted tree. None if missing or binary."""
    data = _read_tree_bytes(tree, rel_path)
    if data is None or b"\x00" in data[:8000]:
        return None
    return data.decode("utf-8", errors="replace")


def _merge_text(ours: str, base: str, theirs: str) -> tuple[str, bool] | None:
    """Three-way merge of whole texts (``git merge-file``).

    Where both sides changed the same lines, ``theirs`` is kept; the second
    value says whether that happened. None when git could not merge at all.
    """
    with tempfile.TemporaryDirectory(prefix="pr-review-merge-") as tmp:
        paths = []
        for name, text in (("ours", ours), ("base", base), ("theirs", theirs)):
            path = Path(tmp) / name
            path.write_text(text, encoding="utf-8")
            paths.append(str(path))
        clean = subprocess.run(["git", "merge-file", "-p", "-q", *paths], capture_output=True, check=False)
        if clean.returncode == 0:
            return clean.stdout.decode("utf-8", errors="replace"), False
        # 1-127 counts the conflicts; anything else means git failed outright.
        if not 0 < clean.returncode <= 127:
            return None
        favored = subprocess.run(["git", "merge-file", "-p", "-q", "--theirs", *paths], capture_output=True, check=False)
    if favored.returncode != 0:
        return None
    return favored.stdout.decode("utf-8", errors="replace"), True


@functools.lru_cache(maxsize=1024)
def _file_at_commit(repo: str, path: str, sha: str, curl: CurlFn) -> str | None:
    # A commit's content never changes, so each file is fetched once per process:
    # the "changes since" file list and then every file opened from it ask again.
    # Strict, because an error answer read as "no such file" would be cached for
    # the life of the process; raising leaves nothing cached.
    return get_file_at_ref(repo, path, sha, curl, strict=True)


def since_base_text(
    repo: str,
    old: RepoTree,
    path: str,
    old_base: str | None,
    new_base: str | None,
    curl: CurlFn = _curl,
    *,
    with_base: bool = False,
    base_branch_path: str | None = None,
) -> tuple[str | None, bool, bool]:
    """A file as the PR had it at an earlier head, carried onto the PR's current base.

    Between two looks at a PR the branch often takes in its base (a merge from
    main, or a rebase), and a straight diff of the two heads then shows all of
    main's changes to the file as if the PR had made them. So the earlier copy is
    first moved forward the way the branch was: main's changes to the file since
    the earlier fork point (``old_base``) are merged into it. Diffed against the
    current head, what is left is only what the PR itself did since.

    Returns the text and two flags. The first flag (with base changes) is True
    when main's changes could not be taken out -- its copies could not be read
    -- so the diff also shows them. The second (overlaps base) is True when main
    changed some of the same lines the PR had: there main's version is kept, so
    those spots diff against main's copy and can also show the PR's earlier work
    on them, but never main's. ``with_base`` asks for the plain earlier copy, a
    straight diff of the two heads with main's changes left in.

    ``path`` is where the file sat at the earlier head; ``base_branch_path`` is
    where it sits on the base branch, which differs for a file the PR moves (the
    base branch still has it under its old name).
    """
    before = read_tree_file(old, path)
    main_path = base_branch_path or path
    if with_base or before is None or not old_base or not new_base or old_base == new_base:
        return before, False, False
    try:
        base_then, base_now = gather(
            lambda: _file_at_commit(repo, main_path, old_base, curl),
            lambda: _file_at_commit(repo, main_path, new_base, curl),
        )
    except GitHubError:
        # The base branch's copies could not be read, so what it changed in
        # between cannot be taken out: show the plain earlier copy, and say so.
        return before, True, False
    if base_then == base_now:
        return before, False, False
    merged = _merge_text(before, base_then or "", base_now or "")
    if merged is None:
        return before, True, False
    return merged[0], False, merged[1]


def pr_changed_since(repo: str, number: int, old_sha: str, head_sha: str, curl: CurlFn = _curl) -> list[dict]:
    """What the PR itself changed between head ``old_sha`` and ``head_sha`` (see
    :func:`changed_between`), with the base branch's changes left out. Empty when the
    only new commits brought in the base branch."""
    pr = gh_json(f"repos/{repo}/pulls/{number}", curl)
    if not isinstance(pr, dict) or "head" not in pr:
        raise GitHubError(f"could not read {repo}#{number}")
    head_repo = (pr["head"].get("repo") or {}).get("full_name") or repo
    base_sha = pr["base"]["sha"]
    old_tree, new_tree, files, (earlier, old_base), new_base = gather(
        lambda: ensure_repo_tree(head_repo, old_sha, curl=curl),
        lambda: ensure_repo_tree(head_repo, head_sha, curl=curl),
        lambda: list_changed_files(repo, number, curl),
        lambda: files_changed_at(repo, base_sha, old_sha, head_repo, curl),
        lambda: get_merge_base(repo, base_sha, head_sha, head_repo, curl),
    )
    return changed_between(repo, old_tree, new_tree, files, earlier, old_base, new_base or base_sha, curl)


def changed_between(
    repo: str,
    old: RepoTree,
    new: RepoTree,
    files: list[dict],
    earlier_paths: Sequence[str] = (),
    old_base: str | None = None,
    new_base: str | None = None,
    curl: CurlFn = _curl,
    *,
    with_base: bool = False,
) -> list[dict]:
    """Which of a PR's files the PR itself changed between two of its head commits.

    This is the "changes since you last looked" view. It compares file snapshots
    rather than asking GitHub to diff the commits: after a rebase the old commit
    is not an ancestor of the new one, and a commit diff would then fold in
    everything that landed on the base in between. The earlier copy of each file
    is carried onto the current base first (see :func:`since_base_text`), so a
    merge from main between the two looks does not show up as the PR's work.
    ``with_base`` skips that and compares the two heads as they are.

    Each returned entry is the PR's file entry re-described for this diff:
    ``status`` and the line counts are earlier-head vs current-head, and
    ``base_path`` is where the file sat at the earlier head (a file renamed since
    is read from there).

    ``earlier_paths`` are the files the PR changed at the earlier head. One the
    PR no longer changes at all is included too, flagged ``dropped``: backing a
    change out is a change since then, and the current file list cannot show it.
    """
    current = {entry["path"] for entry in files} | {entry.get("previous_path") for entry in files}
    dropped = [
        {"path": path, "previous_path": None, "status": "modified", "dropped": True}
        for path in dict.fromkeys(earlier_paths) if path not in current
    ]

    def compare(entry: dict) -> dict | None:
        path = entry["path"]
        base_path = path
        before_raw = _read_tree_bytes(old, path)
        if before_raw is None and entry.get("previous_path"):
            before_raw = _read_tree_bytes(old, entry["previous_path"])
            if before_raw is not None:
                base_path = entry["previous_path"]
        after_raw = None if entry.get("status") == "removed" else _read_tree_bytes(new, path)
        if before_raw == after_raw:
            return None
        is_binary = any(b"\x00" in blob[:8000] for blob in (before_raw, after_raw) if blob)
        additions = deletions = 0
        with_base_changes = overlaps_base = False
        if not is_binary:
            before, with_base_changes, overlaps_base = (
                since_base_text(
                    repo, old, base_path, old_base, new_base, curl,
                    with_base=with_base, base_branch_path=entry.get("previous_path") or path,
                )
                if before_raw is not None
                else (None, False, False)
            )
            after = after_raw.decode("utf-8", errors="replace") if after_raw is not None else None
            if before == after:
                return None
            for line in difflib.unified_diff((before or "").splitlines(), (after or "").splitlines(), lineterm="", n=0):
                if line.startswith("+") and not line.startswith("+++"):
                    additions += 1
                elif line.startswith("-") and not line.startswith("---"):
                    deletions += 1
        if before_raw is None:
            status = "added"
        elif after_raw is None:
            status = "removed"
        elif base_path != path:
            status = "renamed"
        else:
            status = "modified"
        return {
            **entry,
            "status": status,
            "base_path": base_path,
            "additions": additions,
            "deletions": deletions,
            "is_binary": is_binary,
            "with_base_changes": with_base_changes,
            "overlaps_base": overlaps_base,
        }

    candidates = [*files, *dropped]
    if not candidates:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
        return [entry for entry in pool.map(compare, candidates) if entry]


def list_tree_files(tree: RepoTree) -> list[str]:
    """All file paths in the tree, relative to its root (sorted)."""
    root = tree.root
    out: list[str] = []
    for path in root.rglob("*"):
        rel = str(path.relative_to(root)) if path.is_file() else ""
        # Skip VCS internals and installed dependencies: node_modules is only
        # present after an opt-in "prepare" install and would otherwise swamp
        # the file list and search results with third-party code.
        skip = ".git/" in str(path) or "node_modules/" in (rel + "/") or ".pr-review-prep/" in (rel + "/")
        if rel and not skip:
            out.append(rel)
    out.sort()
    return out


_RG = shutil.which("rg") or "rg"
_SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# A line "looks like" a definition of ``sym`` when a definition keyword precedes
# it, or it is assigned/typed at the start of the line. Heuristic, language-
# agnostic -- used only to float likely definitions to the top of usage results.
_DEF_KEYWORDS = "def|class|func|fn|function|struct|interface|type|enum|impl|trait|const|let|var|module|package"


def _looks_like_def(text: str, symbol: str) -> bool:
    esc = re.escape(symbol)
    if re.search(rf"\b(?:{_DEF_KEYWORDS})\b[^=]*\b{esc}\b", text):
        return True
    if re.search(rf"#\s*define\s+{esc}\b", text):
        return True
    return bool(re.match(rf"\s*{esc}\s*[:=]", text))


def find_usages(tree: "RepoTree", symbol: str, limit: int = 400) -> dict:
    """Every whole-word occurrence of ``symbol`` in the tree, definitions first.

    Powered by ripgrep over the cached source -- language-agnostic find-usages
    plus a heuristic guess at which occurrences are the definition.
    """
    if not _SYMBOL_RE.fullmatch(symbol):
        raise GitHubError(f"invalid symbol: {symbol!r}")
    proc = subprocess.run(
        # Exclude node_modules: it is only present after an opt-in "prepare"
        # install, and searching third-party dependency code is noise.
        [_RG, "--json", "--word-regexp", "--fixed-strings", "--glob", "!node_modules", "--", symbol, "."],
        cwd=tree.root,
        capture_output=True,
        text=True,
        check=False,
    )
    # rg exits 1 when there are simply no matches -- not an error.
    if proc.returncode not in (0, 1):
        raise GitHubError(f"ripgrep failed: {proc.stderr[:300]}")
    results: list[dict] = []
    truncated = False
    for raw in proc.stdout.splitlines():
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if obj.get("type") != "match":
            continue
        data = obj["data"]
        text = data["lines"]["text"].rstrip("\n")
        if "\x00" in text:  # binary line
            continue
        submatches = data.get("submatches") or [{"start": 0}]
        results.append({
            "path": data["path"]["text"],
            "line": data["line_number"],
            "col": submatches[0]["start"],
            "text": text[:240],
            "is_def": _looks_like_def(text, symbol),
        })
        if len(results) >= limit:
            truncated = True
            break
    results.sort(key=lambda r: (not r["is_def"], r["path"], r["line"]))
    return {
        "symbol": symbol,
        "total": len(results),
        "definitions": sum(1 for r in results if r["is_def"]),
        "truncated": truncated,
        "results": results,
    }


def get_file_at_ref(repo: str, path: str, ref: str, curl: CurlFn = _curl, strict: bool = False) -> str | None:
    """Base-version content of a file via the contents/blobs API. None if absent.

    ``strict`` raises :class:`GitHubError` on an answer that is neither the file
    nor "Not Found" (a rate limit, a lost token), which is otherwise read as the
    file not existing.
    """
    meta = gh_json(f"repos/{repo}/contents/{path}?ref={ref}", curl)
    if isinstance(meta, dict) and meta.get("message") == "Not Found":
        return None
    if strict and not (isinstance(meta, dict) and ("content" in meta or "sha" in meta)):
        detail = meta.get("message") if isinstance(meta, dict) else "not a file"
        raise GitHubError(f"could not read {path} at {ref[:7]}: {detail}")
    assert isinstance(meta, dict)
    content = meta.get("content")
    encoding = meta.get("encoding")
    if content and encoding == "base64":
        data = base64.b64decode(content)
        if b"\x00" in data[:8000]:
            return None
        return data.decode("utf-8", errors="replace")
    # Large files: contents API omits content; fall back to the blob by sha.
    sha = meta.get("sha")
    if sha:
        blob = gh_json(f"repos/{repo}/git/blobs/{sha}", curl)
        assert isinstance(blob, dict)
        if strict and "content" not in blob:
            raise GitHubError(f"could not read {path} at {ref[:7]}: {blob.get('message')}")
        if blob.get("encoding") == "base64" and blob.get("content"):
            data = base64.b64decode(blob["content"])
            if b"\x00" in data[:8000]:
                return None
            return data.decode("utf-8", errors="replace")
    return None
