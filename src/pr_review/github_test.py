"""Unit tests for pr_review.github.

The ``latchkey curl`` transport is always injected as a :class:`FakeCurl`, so no
test makes a real GitHub call or performs a real write. On-disk behavior (the
repo-tree cache, ripgrep find-usages, the path-traversal guards) runs for real
against trees built in ``tmp_path``.
"""

import base64
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from pr_review import github
from pr_review.testing import (
    graphql_route,
    hybrid_route,
    join_cache_eviction,
    json_route,
    make_curl,
    make_evil_tarball_bytes,
    make_tarball_bytes,
    parse_write_call,
    pr_node,
    seed_repo_cache,
    write_tree,
)

# --- gh_json / gh_request transport ---

# Captured at import, before the suite's autouse fixture stands in for it, so the
# store's own tests can run the real thing against a local repo.
REAL_GIT_CHECKOUT = github._git_checkout


def test_gh_json_parses_response() -> None:
    curl = json_route({"user": {"login": "octocat"}})
    assert github.gh_json("user", curl) == {"login": "octocat"}


def test_gh_json_raises_on_non_json() -> None:
    curl = make_curl({"user": b"<html>nope</html>"})
    with pytest.raises(github.GitHubError, match="non-JSON"):
        github.gh_json("user", curl)


def test_gh_request_returns_body_on_success() -> None:
    curl = json_route({"comments": {"id": 7}}, status=201)
    result = github.gh_request("POST", "repos/o/r/issues/1/comments", {"body": "hi"}, curl)
    assert result == {"id": 7}


def test_gh_request_raises_on_error_status_with_api_message() -> None:
    curl = json_route({"pulls": {"message": "Validation Failed"}}, status=422)
    with pytest.raises(github.GitHubError, match="422.*Validation Failed"):
        github.gh_request("PATCH", "repos/o/r/pulls/1", {"title": "x"}, curl)


def test_gh_request_wraps_list_body() -> None:
    curl = make_curl({"x": b"[1, 2, 3]"}, status=200)
    assert github.gh_request("GET", "x", None, curl) == {"result": [1, 2, 3]}


# --- gh_graphql transport ---


def test_gh_graphql_returns_data_object() -> None:
    curl = graphql_route({"viewer": {"data": {"viewer": {"login": "octocat"}}}})
    assert github.gh_graphql("query { viewer { login } }", None, curl) == {"viewer": {"login": "octocat"}}


def test_gh_graphql_sends_query_and_variables() -> None:
    curl = graphql_route({"viewer": {"data": {"viewer": {"login": "octocat"}}}})
    github.gh_graphql("query { viewer { login } }", {"a": 1}, curl)
    assert curl.payloads[0] == {"query": "query { viewer { login } }", "variables": {"a": 1}}


def test_gh_graphql_raises_on_errors_array_with_messages() -> None:
    curl = graphql_route({"viewer": {"errors": [{"message": "Bad credentials"}]}})
    with pytest.raises(github.GitHubError, match="Bad credentials"):
        github.gh_graphql("query { viewer { login } }", None, curl)


def test_gh_graphql_raises_on_non_json() -> None:
    curl = make_curl({"graphql": b"<html>nope</html>"})
    with pytest.raises(github.GitHubError, match="non-JSON"):
        github.gh_graphql("query { viewer }", None, curl)


def test_gh_graphql_raises_on_http_error_status() -> None:
    curl = make_curl({"graphql": b"{}"}, status=502)
    with pytest.raises(github.GitHubError, match="502"):
        github.gh_graphql("query { viewer }", None, curl)


def test_gh_graphql_names_a_gateway_refusal_instead_of_showing_its_body() -> None:
    """The dashboard list is read over GraphQL, so a latchkey too old to carry
    the scope is not "one feature is off" -- it is a blank app. The refusal never
    reaches GitHub, so it has no GraphQL errors array to explain it; the message
    has to say which scope and how to get it, since the person seeing it in the
    list's error note has no other clue."""
    curl = make_curl(
        {"graphql": b'{"error":"Scope github-graphql-api not granted","latchkeyError":true}'},
        status=403,
    )
    with pytest.raises(github.GitHubError) as caught:
        github.gh_graphql("query { viewer }", None, curl)
    message = str(caught.value)
    assert "Scope github-graphql-api not granted" in message   # what the gateway said
    assert "github-graphql-api scope (2.20.2 or later)" in message   # ...and what to do
    assert "latchkeyError" not in message   # not the raw body


# --- retrying transient failures ---

_GATEWAY_502 = b"<html>\r\n<head><title>502 Bad Gateway</title></head>\r\n<body>\r\n<center><h1>502 Bad Gateway</h1></center>\r\n<hr><center>nginx</center>\r\n</body>\r\n</html>\r\n"


class _Sequence:
    """A transport returning each canned reply in turn (the last one repeats);
    a reply that is an exception is raised instead, as the real transport does."""

    def __init__(self, *replies: "bytes | Exception") -> None:
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, _args: list[str]) -> bytes:
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if isinstance(reply, Exception):
            raise reply
        return reply


def _status(body: bytes, status: int) -> bytes:
    return body + (github._STATUS_MARKER + str(status)).encode()


def test_graphql_query_rides_out_githubs_timeout_page() -> None:
    """The PR list is one large search GitHub answers in 6-8s; past its ~10s
    cut-off its front end returns this HTML 502 instead. That is the message the
    list used to show until refresh was clicked -- a retry should absorb it."""
    curl = _Sequence(_status(_GATEWAY_502, 502), _status(b'{"data": {"viewer": {"login": "octocat"}}}', 200))
    assert github.gh_graphql("query { viewer { login } }", None, curl) == {"viewer": {"login": "octocat"}}
    assert curl.calls == 2


def test_graphql_query_gives_up_after_three_attempts() -> None:
    curl = _Sequence(_status(_GATEWAY_502, 502))
    with pytest.raises(github.TransientGitHubError, match="502"):
        github.gh_graphql("query { viewer { login } }", None, curl)
    assert curl.calls == 3


def test_graphql_mutation_is_never_retried() -> None:
    # A write that timed out may still have gone through; sending it again could
    # apply it twice.
    curl = _Sequence(_status(_GATEWAY_502, 502), _status(b'{"data": {}}', 200))
    with pytest.raises(github.GitHubError):
        github.gh_graphql("mutation { resolveReviewThread(input: {threadId: 1}) { thread { id } } }", None, curl)
    assert curl.calls == 1


def test_graphql_real_errors_are_not_retried() -> None:
    curl = _Sequence(_status(b'{"errors": [{"message": "Bad credentials"}]}', 200))
    with pytest.raises(github.GitHubError, match="Bad credentials"):
        github.gh_graphql("query { viewer { login } }", None, curl)
    assert curl.calls == 1
    refusal = _Sequence(_status(b'{"error":"Scope github-graphql-api not granted","latchkeyError":true}', 403))
    with pytest.raises(github.GitHubError, match="scope"):
        github.gh_graphql("query { viewer }", None, refusal)
    assert refusal.calls == 1


def test_gateway_unreachable_is_retried_for_rest_and_graphql() -> None:
    unreachable = b'{"error":"Desktop latchkey gateway is unreachable: connect ECONNREFUSED 127.0.0.1:1988"}'
    rest = _Sequence(unreachable, b'{"login": "octocat"}')
    assert github.gh_json("user", rest) == {"login": "octocat"}
    assert rest.calls == 2
    graphql = _Sequence(_status(unreachable, 502), _status(b'{"data": {"viewer": {"login": "octocat"}}}', 200))
    assert github.gh_graphql("query { viewer { login } }", None, graphql) == {"viewer": {"login": "octocat"}}
    assert graphql.calls == 2


def test_rest_read_retries_an_html_error_page_and_a_dropped_connection() -> None:
    curl = _Sequence(_GATEWAY_502, github.TransientGitHubError("latchkey curl failed (28): "), b'{"login": "octocat"}')
    assert github.gh_json("user", curl) == {"login": "octocat"}
    assert curl.calls == 3


@pytest.mark.parametrize(("exit_code", "transient"), [(7, True), (28, True), (56, True), (1, False), (22, False)])
def test_curl_exit_codes_are_classified(monkeypatch: pytest.MonkeyPatch, exit_code: int, transient: bool) -> None:
    monkeypatch.setattr(
        github.subprocess,
        "run",
        lambda *_a, **_k: subprocess.CompletedProcess(args=[], returncode=exit_code, stdout=b"", stderr=b"boom"),
    )
    with pytest.raises(github.GitHubError) as caught:
        github._curl(["https://api.github.com/user"])
    assert isinstance(caught.value, github.TransientGitHubError) is transient


# --- review threads (resolve / unresolve) ---


def test_list_review_threads_parses_nodes_and_comment_ids() -> None:
    data = {
        "data": {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": [
                            {
                                "id": "T1", "isResolved": True, "isCollapsed": True,
                                "comments": {"nodes": [{"databaseId": 11, "path": "a.py"}, {"databaseId": 12, "path": "a.py"}]},
                            },
                            {
                                "id": "T2", "isResolved": False, "isCollapsed": False,
                                "comments": {"nodes": [{"databaseId": 13, "path": "b.py"}]},
                            },
                        ]
                    }
                }
            }
        }
    }
    curl = graphql_route({"reviewThreads": data})
    threads = github.list_review_threads("octocat/hello", 5, curl)
    assert threads == [
        {"id": "T1", "is_resolved": True, "comment_ids": [11, 12]},
        {"id": "T2", "is_resolved": False, "comment_ids": [13]},
    ]
    assert curl.payloads[0]["variables"] == {"owner": "octocat", "name": "hello", "number": 5}


def test_list_review_threads_empty_when_no_pull_request() -> None:
    curl = graphql_route({"reviewThreads": {"data": {"repository": {"pullRequest": None}}}})
    assert github.list_review_threads("o/r", 5, curl) == []


def test_resolve_review_thread_sends_mutation_and_variables() -> None:
    curl = graphql_route(
        {"resolveReviewThread": {"data": {"resolveReviewThread": {"thread": {"id": "T1", "isResolved": True}}}}}
    )
    assert github.resolve_review_thread("T1", curl) == {"id": "T1", "isResolved": True}
    assert curl.payloads[0]["variables"] == {"threadId": "T1"}
    assert "resolveReviewThread" in curl.payloads[0]["query"]


def test_unresolve_review_thread_sends_mutation_and_variables() -> None:
    curl = graphql_route(
        {"unresolveReviewThread": {"data": {"unresolveReviewThread": {"thread": {"id": "T1", "isResolved": False}}}}}
    )
    assert github.unresolve_review_thread("T1", curl) == {"id": "T1", "isResolved": False}
    assert curl.payloads[0]["variables"] == {"threadId": "T1"}
    assert "unresolveReviewThread" in curl.payloads[0]["query"]


# --- draft <-> ready-for-review ---


def test_mark_pr_ready_sends_mutation_and_variables() -> None:
    curl = graphql_route(
        {"markPullRequestReadyForReview": {"data": {"markPullRequestReadyForReview": {"pullRequest": {"id": "PR1", "isDraft": False}}}}}
    )
    assert github.mark_pr_ready("PR1", curl) == {"id": "PR1", "isDraft": False}
    assert curl.payloads[0]["variables"] == {"pullRequestId": "PR1"}
    assert "markPullRequestReadyForReview" in curl.payloads[0]["query"]


def test_convert_pr_to_draft_sends_mutation_and_variables() -> None:
    curl = graphql_route(
        {"convertPullRequestToDraft": {"data": {"convertPullRequestToDraft": {"pullRequest": {"id": "PR1", "isDraft": True}}}}}
    )
    assert github.convert_pr_to_draft("PR1", curl) == {"id": "PR1", "isDraft": True}
    assert curl.payloads[0]["variables"] == {"pullRequestId": "PR1"}
    assert "convertPullRequestToDraft" in curl.payloads[0]["query"]


def test_get_pr_node_id_uses_single_pr_get() -> None:
    curl = make_curl({"/pulls/5": json.dumps({"node_id": "PR_node_9"}).encode()})
    assert github.get_pr_node_id("octocat/hello", 5, curl) == "PR_node_9"
    # One lightweight REST call -- the PR fetch -- not enrich_status's several.
    assert len(curl.calls) == 1
    assert curl.calls[0][-1].endswith("/repos/octocat/hello/pulls/5")


def test_get_pr_node_id_raises_when_missing() -> None:
    curl = make_curl({"/pulls/5": b"{}"})
    with pytest.raises(github.GitHubError, match="node id"):
        github.get_pr_node_id("octocat/hello", 5, curl)


# --- get_viewer ---


def test_get_viewer_returns_login() -> None:
    assert github.get_viewer(json_route({"user": {"login": "me"}})) == "me"


def test_get_viewer_raises_when_login_missing() -> None:
    with pytest.raises(github.GitHubError, match="viewer login"):
        github.get_viewer(json_route({"user": {}}))


# --- CI verdict (the deliberate combined-status fix) ---


def test_ci_verdict_failure_check_run_is_failing() -> None:
    check_runs = {"check_runs": [{"status": "completed", "conclusion": "failure"}]}
    out = github._ci_verdict(check_runs, {"state": "success", "total_count": 1})
    assert out["verdict"] == "failing"
    assert out["counts"]["failure"] == 1


def test_ci_verdict_pending_when_run_incomplete() -> None:
    check_runs = {"check_runs": [{"status": "in_progress"}]}
    assert github._ci_verdict(check_runs, {})["verdict"] == "pending"


def test_ci_verdict_passing_when_only_successes() -> None:
    check_runs = {"check_runs": [{"status": "completed", "conclusion": "success"}]}
    assert github._ci_verdict(check_runs, {})["verdict"] == "passing"


def test_ci_verdict_empty_combined_status_does_not_override_clean_checks() -> None:
    # The legacy combined-status endpoint returns state="pending" with zero
    # statuses by default; it must not turn a clean check-runs result pending.
    check_runs = {"check_runs": [{"status": "completed", "conclusion": "success"}]}
    combined = {"state": "pending", "total_count": 0}
    assert github._ci_verdict(check_runs, combined)["verdict"] == "passing"


def test_ci_verdict_combined_failure_counts_when_statuses_exist() -> None:
    combined = {"state": "failure", "total_count": 2}
    assert github._ci_verdict({"check_runs": []}, combined)["verdict"] == "failing"


def test_ci_verdict_none_when_nothing_reported() -> None:
    assert github._ci_verdict({"check_runs": []}, {"total_count": 0})["verdict"] == "none"


def test_ci_verdict_neutral_conclusion_counts_as_neutral_not_failing() -> None:
    check_runs = {"check_runs": [{"status": "completed", "conclusion": "skipped"}]}
    out = github._ci_verdict(check_runs, {})
    assert out["verdict"] == "none"
    assert out["counts"]["neutral"] == 1


# --- review decision ---


def test_review_decision_changes_requested_wins() -> None:
    reviews = [
        {"state": "APPROVED", "user": {"login": "a"}},
        {"state": "CHANGES_REQUESTED", "user": {"login": "b"}},
    ]
    assert github._review_decision(reviews) == "changes requested"


def test_review_decision_latest_state_per_user() -> None:
    # One reviewer who approved then later requested changes counts as changes.
    reviews = [
        {"state": "APPROVED", "user": {"login": "a"}},
        {"state": "CHANGES_REQUESTED", "user": {"login": "a"}},
    ]
    assert github._review_decision(reviews) == "changes requested"


def test_review_decision_approved() -> None:
    assert github._review_decision([{"state": "APPROVED", "user": {"login": "a"}}]) == "approved"


def test_review_decision_commented_only() -> None:
    assert github._review_decision([{"state": "COMMENTED", "user": {"login": "a"}}]) == "commented"


def test_review_decision_none_when_empty() -> None:
    assert github._review_decision([]) == "none"


# --- the bulk list row (GraphQL) ---


def test_row_from_node_carries_the_status_the_list_renders() -> None:
    row = github._row_from_node(
        pr_node("octocat/hello", 42, author="octocat", head="feature/x", base="release", draft=True),
        viewer="octocat",
    )
    assert row["repo"] == "octocat/hello"
    assert row["number"] == 42
    assert row["is_mine"] is True
    assert row["state"] == "draft"
    assert row["comments"] == 4
    # The branch names ride in on the same request as the row -- this is what
    # lets pairs and stacks form on the first paint.
    assert row["status"]["head"] == "feature/x"
    assert row["status"]["base"] == "release"
    assert row["status"]["ci"]["verdict"] == "passing"
    assert row["status"]["diffstat"] == {"additions": 10, "deletions": 2, "changed_files": 3}
    assert row["status"]["has_conflicts"] is False


def _repo_answer(base_ref: dict | None, default: str = "main") -> dict:
    return {"defaultBranchRef": {"name": default}, "ref": base_ref}


def _ref(merged=({"number": 7, "baseRefName": "main", "mergedAt": "2026-12-01T00:00:00Z"},), open_prs=()) -> dict:
    """A base branch whose newest PR from it is ``merged`` and with ``open_prs`` still open."""
    return {"merged": {"nodes": list(merged)}, "open": {"nodes": list(open_prs)}}


def test_merged_bases_asks_once_for_every_base_and_names_where_each_went() -> None:
    curl = graphql_route({"associatedPullRequests": {"data": {
        "b0": _repo_answer(_ref()),
        "b1": _repo_answer(_ref(merged=({"number": 8, "baseRefName": "mngr/parent", "mergedAt": None},))),
    }}})
    found = github.merged_bases({("o/a", "mngr/web-testing"), ("o/b", "mngr/child")}, curl)
    assert found == {
        ("o/a", "mngr/web-testing"): {"number": 7, "into": "main", "merged_at": "2026-12-01T00:00:00Z"},
        ("o/b", "mngr/child"): {"number": 8, "into": "mngr/parent", "merged_at": None},
    }
    (payload,) = curl.payloads
    assert payload["variables"]["r0"] == "refs/heads/mngr/web-testing"


@pytest.mark.parametrize(
    "repository",
    [
        _repo_answer(_ref(merged=())),  # the base branch never merged
        _repo_answer(_ref(open_prs=({"number": 9},))),  # in use again, by an open PR
        _repo_answer(_ref(), default="mngr/web-testing"),  # it is the default branch
        _repo_answer(None),  # the branch is gone: GitHub retargets on its own
        None,  # the repo could not be read
    ],
)
def test_a_base_that_needs_no_retarget_is_left_out(repository: dict | None) -> None:
    curl = graphql_route({"associatedPullRequests": {"data": {"b0": repository}}})
    assert github.merged_bases({("o/a", "mngr/web-testing")}, curl) == {}


def test_mark_merged_bases_leaves_rows_alone_when_github_fails() -> None:
    rows = [github._row_from_node(pr_node("o/a", 9, base="mngr/web-testing"), viewer="me")]
    github.mark_merged_bases(rows, graphql_route({"associatedPullRequests": {}}, status=502))
    assert "base_merged" not in rows[0]["status"]


def test_mark_merged_bases_flags_each_row_on_a_merged_base() -> None:
    rows = [github._row_from_node(pr_node("o/a", n, base=b), viewer="me") for n, b in ((1, "mngr/web-testing"), (2, "main"))]
    github.mark_merged_bases(rows, graphql_route({"associatedPullRequests": {"data": {
        "b0": _repo_answer(_ref(open_prs=({"number": 1},))), "b1": _repo_answer(_ref()),
    }}}))
    assert rows[0]["status"]["base_merged"] == {"number": 7, "into": "main", "merged_at": "2026-12-01T00:00:00Z"}
    assert rows[1]["status"]["base_merged"] is None


def test_row_from_node_reads_conflicts_and_an_absent_check_rollup() -> None:
    row = github._row_from_node(
        pr_node("o/a", 1, author="them", mergeable="CONFLICTING", rollup=None), viewer="me"
    )
    assert row["is_mine"] is False
    assert row["status"]["has_conflicts"] is True
    # No checks configured is "none", which is not the same as "passing".
    assert row["status"]["ci"]["verdict"] == "none"


def test_row_from_node_leaves_unresolved_mergeability_visible() -> None:
    # GitHub computes mergeability lazily: UNKNOWN is "not worked out yet", and
    # must not be reported as "no conflicts" without saying so.
    row = github._row_from_node(pr_node("o/a", 1, mergeable="UNKNOWN"), viewer="me")
    assert row["status"]["has_conflicts"] is False
    assert row["status"]["mergeable_state"] == "unknown"


@pytest.mark.parametrize(
    ("decision", "reviews", "expected"),
    [
        ("CHANGES_REQUESTED", (), "changes requested"),
        ("APPROVED", (), "approved"),
        # No decision but somebody commented -- the case reviewDecision alone
        # cannot tell from nobody having looked at all.
        (None, ("COMMENTED",), "commented"),
        ("REVIEW_REQUIRED", ("COMMENTED",), "commented"),
        (None, (), "none"),
        ("REVIEW_REQUIRED", (), "none"),
    ],
)
def test_graphql_review_decision_matches_the_rest_vocabulary(
    decision: str | None, reviews: tuple[str, ...], expected: str
) -> None:
    node = pr_node("o/a", 1, review_decision=decision, latest_reviews=reviews)
    assert github._graphql_review_decision(node) == expected


# --- list_prs ---


class _ListCurl:
    """GitHub for ``list_prs``: the id search answers with each node's id (None and ``{}``
    standing for search hits that are not PRs), and each rows batch answers the ids it
    asks for, in order. Records every query in ``payloads``."""

    def __init__(self, authored: list, requested: list, viewer: str | None = "me") -> None:
        self.authored, self.requested, self.viewer = authored, requested, viewer
        self.nodes = {n["id"]: n for n in (*authored, *requested) if n}
        self.payloads: list[dict] = []

    def __call__(self, args: list[str]) -> bytes:
        payload = json.loads(args[args.index("-d") + 1])
        self.payloads.append(payload)
        query = payload["query"]
        data: dict = {}
        if "authored: search" in query:
            data = {"authored": {"nodes": self._ids(self.authored)}, "requested": {"nodes": self._ids(self.requested)}}
            if self.viewer:
                data["viewer"] = {"login": self.viewer}
        elif "Rows: nodes" in query:
            field = "ownRows" if "ownRows" in query else "otherRows"
            data = {field: [self.nodes.get(i) for i in payload["variables"]["ids"]]}
        return json.dumps({"data": data}).encode() + (github._STATUS_MARKER + "200").encode()

    @staticmethod
    def _ids(nodes: list) -> list:
        return [({"id": n["id"]} if n else n) for n in nodes]


def _node(repo: str, number: int, **kw) -> dict:
    return {**pr_node(repo, number, **kw), "id": f"PR_{repo}_{number}"}


def test_list_prs_returns_both_buckets() -> None:
    curl = _ListCurl([_node("o/a", 1, author="me")], [_node("o/b", 2, author="you")])
    out = github.list_prs("me", curl)
    assert out["viewer"] == "me"
    assert [p["number"] for p in out["authored"]] == [1]
    assert [p["number"] for p in out["review_requested"]] == [2]
    # No manually-tracked PRs saved -> empty bucket, known_repos from both buckets.
    assert out["tracked"] == []
    assert out["known_repos"] == ["o/a", "o/b"]
    # Your own rows are asked with the extra fields, others' without.
    own = next(p for p in curl.payloads if "ownRows" in p["query"])
    other = next(p for p in curl.payloads if "otherRows" in p["query"])
    assert "reviewThreads" in own["query"] and "reviewThreads" not in other["query"]


def test_list_prs_fetches_many_rows_in_batches_and_keeps_search_order() -> None:
    authored = [_node("o/a", n) for n in range(45, 0, -1)]
    curl = _ListCurl(authored, [])
    out = github.list_prs("me", curl)
    assert [p["number"] for p in out["authored"]] == list(range(45, 0, -1))
    batches = [p["variables"]["ids"] for p in curl.payloads if "ownRows" in p["query"]]
    # Small enough that each request stays well inside GitHub's ten-second cut-off.
    assert sorted(len(b) for b in batches) == [5, 20, 20]


def test_list_prs_skips_search_hits_that_are_not_pull_requests() -> None:
    # A search node that isn't a PullRequest comes back empty through the inline
    # fragment rather than being omitted.
    curl = _ListCurl([None, {}, _node("o/a", 1)], [], viewer=None)
    out = github.list_prs("me", curl)
    assert [p["number"] for p in out["authored"]] == [1]


def test_list_prs_leaves_out_a_pr_github_no_longer_has() -> None:
    real = _ListCurl([_node("o/a", 1), _node("o/a", 2)], [])

    def second_is_gone(args: list[str]) -> bytes:
        payload = json.loads(args[args.index("-d") + 1])
        if "ownRows" not in payload["query"]:
            return real(args)
        body = {"data": {"ownRows": [_node("o/a", 1), None]}, "errors": [{"message": "Could not resolve to a node"}]}
        return json.dumps(body).encode() + (github._STATUS_MARKER + "200").encode()

    out = github.list_prs("me", second_is_gone)
    assert [p["number"] for p in out["authored"]] == [1]


# --- manually-tracked PRs ---


def _tracked_pull(repo: str, number: int, author: str = "someone") -> dict:
    """A minimal ``pulls/{number}`` response for the tracked-PR summarizer."""
    return {
        "number": number,
        "title": f"tracked {number}",
        "user": {"login": author},
        "draft": False,
        "base": {"repo": {"full_name": repo}},
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-02T00:00:00Z",
        "comments": 3,
        "html_url": f"https://github.com/{repo}/pull/{number}",
    }


def test_load_tracked_empty_when_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert github.load_tracked() == []


def test_load_tracked_ignores_malformed_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    github.TRACKED_PATH.parent.mkdir(parents=True, exist_ok=True)
    github.TRACKED_PATH.write_text(json.dumps([
        {"repo": "o/a", "number": 1},
        {"repo": "o/b"},           # missing number
        {"number": 2},             # missing repo
        {"repo": "o/c", "number": "3"},  # non-int number
        "garbage",
    ]))
    assert github.load_tracked() == [{"repo": "o/a", "number": 1}]


def test_add_tracked_verifies_persists_and_summarizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    curl = make_curl({
        "/pulls/7": json.dumps(_tracked_pull("o/a", 7, author="me")).encode(),
        "/user": json.dumps({"login": "me"}).encode(),
    })
    row = github.add_tracked("o/a", 7, curl)
    assert row["repo"] == "o/a" and row["number"] == 7 and row["tracked"] is True
    assert row["is_mine"] is True
    assert github.load_tracked() == [{"repo": "o/a", "number": 7}]


def test_add_tracked_rejects_bad_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    curl = make_curl({})
    with pytest.raises(github.GitHubError, match="expected 'owner/name'"):
        github.add_tracked("not-a-repo", 1, curl)
    assert github.load_tracked() == []


def test_add_tracked_raises_and_skips_persist_when_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    curl = make_curl({"/pulls/999": json.dumps({"message": "Not Found"}).encode()})
    with pytest.raises(github.GitHubError, match="could not find o/a#999"):
        github.add_tracked("o/a", 999, curl)
    assert github.load_tracked() == []


def test_add_tracked_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    curl = make_curl({
        "/pulls/7": json.dumps(_tracked_pull("o/a", 7)).encode(),
        "/user": json.dumps({"login": "me"}).encode(),
    })
    github.add_tracked("o/a", 7, curl)
    github.add_tracked("o/a", 7, curl)
    assert github.load_tracked() == [{"repo": "o/a", "number": 7}]


def test_remove_tracked_drops_only_the_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    github.TRACKED_PATH.parent.mkdir(parents=True, exist_ok=True)
    github.TRACKED_PATH.write_text(json.dumps([{"repo": "o/a", "number": 7}, {"repo": "o/b", "number": 8}]))
    remaining = github.remove_tracked("o/a", 7)
    assert remaining == [{"repo": "o/b", "number": 8}]
    assert github.load_tracked() == [{"repo": "o/b", "number": 8}]


def test_list_tracked_skips_unreadable_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    github.TRACKED_PATH.parent.mkdir(parents=True, exist_ok=True)
    github.TRACKED_PATH.write_text(json.dumps([
        {"repo": "o/a", "number": 7},
        {"repo": "o/gone", "number": 8},
    ]))
    curl = make_curl({
        "/repos/o/a/pulls/7": json.dumps(_tracked_pull("o/a", 7)).encode(),
        "/repos/o/gone/pulls/8": json.dumps({"message": "Not Found"}).encode(),
    })
    rows = github.list_tracked("me", curl)
    assert [(r["repo"], r["number"], r["tracked"]) for r in rows] == [("o/a", 7, True)]


def test_list_prs_includes_tracked_and_dedupes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    github.TRACKED_PATH.parent.mkdir(parents=True, exist_ok=True)
    # One tracked PR duplicates an authored one (o/a#1); the other is genuinely new.
    github.TRACKED_PATH.write_text(json.dumps([{"repo": "o/a", "number": 1}, {"repo": "o/c", "number": 9}]))
    curl = hybrid_route(
        graphql={
            "associatedPullRequests": {"data": {}},
            "authored: search": {"data": {"authored": {"nodes": [{"id": "PR_1"}]}, "requested": {"nodes": []}}},
            "ownRows: nodes": {"data": {"ownRows": [_node("o/a", 1, author="me")]}},
        },
        rest={
            "/repos/o/a/pulls/1": _tracked_pull("o/a", 1),
            "/repos/o/c/pulls/9": _tracked_pull("o/c", 9),
        },
    )
    out = github.list_prs("me", curl)
    # The duplicate is filtered out; only the genuinely-new tracked PR remains.
    assert [(p["repo"], p["number"]) for p in out["tracked"]] == [("o/c", 9)]
    assert out["known_repos"] == ["o/a", "o/c"]
    # A tracked row is fetched over REST and carries no status, so the dashboard
    # knows to fill that one in itself.
    assert "status" not in out["tracked"][0]
    assert out["authored"][0]["status"]["head"] == "feature"


# --- find_open_prs_by_heads (walking a stack down to its base) ---


def test_find_open_prs_by_heads_answers_every_branch_in_one_request() -> None:
    curl = graphql_route({"b0: search": {"data": {
        # The viewer rides in on the same request rather than costing a second
        # one -- this route is called once per level of a stack.
        "viewer": {"login": "me"},
        "b0": {"nodes": [pr_node("o/a", 12, author="them", head="feature/lower")]},
        "b1": {"nodes": []},
    }}})
    answers = github.find_open_prs_by_heads(
        [{"repo": "o/a", "branch": "feature/lower"}, {"repo": "o/b", "branch": "main"}], curl
    )
    assert answers[0]["pr"]["number"] == 12
    assert answers[0]["pr"]["is_mine"] is False
    # The borrowed row arrives with its status, so the walk learns the next base
    # down without a follow-up fetch per PR.
    assert answers[0]["pr"]["status"]["base"] == "main"
    # No open PR owns that branch -- the bottom of a stack.
    assert answers[1]["pr"] is None
    # Two branch questions and the viewer, in a single request.
    assert len(curl.payloads) == 1
    assert "viewer { login }" in curl.payloads[0]["query"]


def test_find_open_prs_by_heads_takes_a_branch_name_with_slashes_whole() -> None:
    # Most branches a stack is built from carry a prefix, so the slashes have to
    # survive into the qualifier rather than being split or escaped.
    curl = graphql_route({"b0: search": {"data": {
        "b0": {"nodes": [pr_node("o/a", 3, head="gabriel/phase-8")]},
    }}})
    answers = github.find_open_prs_by_heads([{"repo": "o/a", "branch": "gabriel/phase-8"}], curl)
    assert answers[0]["pr"]["number"] == 3
    assert curl.payloads[0]["variables"]["q0"] == "repo:o/a is:open is:pr head:gabriel/phase-8"


def test_find_open_prs_by_heads_passes_branches_as_variables() -> None:
    curl = graphql_route({"b0: search": {"data": {"b0": {"nodes": []}}}})
    github.find_open_prs_by_heads([{"repo": "o/a", "branch": 'weird"branch'}], curl)
    payload = curl.payloads[0]
    # The branch is a variable, never spliced into the query text, so a quote in
    # a branch name cannot break (or reshape) the query.
    assert payload["variables"]["q0"] == 'repo:o/a is:open is:pr head:weird"branch'
    assert 'weird"branch' not in payload["query"]


def test_find_open_prs_by_heads_confirms_the_branch_actually_matches() -> None:
    # ``head:`` is a search qualifier, not an exact-match filter, so a near miss
    # must not be taken for the PR that owns the branch.
    curl = graphql_route({"b0: search": {"data": {
        "b0": {"nodes": [pr_node("o/a", 5, head="feature/lower-2")]},
    }}})
    answers = github.find_open_prs_by_heads([{"repo": "o/a", "branch": "feature/lower"}], curl)
    assert answers[0]["pr"] is None


def test_find_open_prs_by_heads_reports_an_api_error_rather_than_reading_it_as_no_pr() -> None:
    """A rate limit or a revoked repo comes back as a GraphQL error. Folded into
    ``None`` it would be indistinguishable from the bottom of a stack -- and the
    walk marks a base looked-up before fetching it, so the truncated stack would
    never repair itself within the session."""
    curl = graphql_route({"b0: search": {"errors": [{"message": "API rate limit exceeded"}]}})
    with pytest.raises(github.GitHubError, match="API rate limit exceeded"):
        github.find_open_prs_by_heads([{"repo": "o/a", "branch": "feature/lower"}], curl)


def test_find_open_prs_by_heads_rejects_bad_repo() -> None:
    with pytest.raises(github.GitHubError, match="expected 'owner/name'"):
        github.find_open_prs_by_heads([{"repo": "not-a-repo", "branch": "b"}], make_curl({}))


def test_find_open_prs_by_heads_asks_nothing_when_there_is_nothing_to_ask() -> None:
    curl = graphql_route({})
    assert github.find_open_prs_by_heads([], curl) == []
    assert curl.payloads == []


# --- gather (running independent GitHub calls at once) ---


def test_gather_returns_results_in_the_order_they_were_asked_for() -> None:
    """Every caller unpacks the results positionally, so completion order must
    not reach them -- the whole point is that the slow one no longer decides
    where the others land."""
    second_is_done = threading.Event()
    order: list[str] = []

    def held_up_until_the_other_finishes() -> str:
        assert second_is_done.wait(10)
        order.append("asked first")
        return "first"

    def finishes_immediately() -> str:
        order.append("asked second")
        second_is_done.set()
        return "second"

    assert github.gather(held_up_until_the_other_finishes, finishes_immediately) == ["first", "second"]
    # They demonstrably finished the other way round, and it made no difference.
    assert order == ["asked second", "asked first"]


def test_gather_runs_the_calls_at_once_rather_than_one_after_another() -> None:
    """Each of these is a blocking ``latchkey curl`` subprocess in production, so
    the win is entirely in them overlapping. The barrier is the proof: it only
    lifts once all three are inside it at the same moment, which cannot happen if
    they run one after another."""
    all_three_inside = threading.Barrier(3, timeout=10)

    def wait_for_the_others() -> str:
        all_three_inside.wait()   # BrokenBarrierError on timeout if serialized
        return "ok"

    assert github.gather(wait_for_the_others, wait_for_the_others, wait_for_the_others) == ["ok"] * 3


@pytest.mark.parametrize("position", [0, 1])
def test_gather_propagates_a_failure_as_a_sequential_call_would(position: int) -> None:
    """A rate limit on any of the calls has to reach the route that reports it,
    rather than being swallowed into a half-built response -- including when it
    is not the first call, whose future is the one resolved first."""

    def fail() -> str:
        raise github.GitHubError("API rate limit exceeded")

    thunks: list = [lambda: "fine", lambda: "fine"]
    thunks[position] = fail
    with pytest.raises(github.GitHubError, match="rate limit"):
        github.gather(*thunks)


def test_gather_runs_a_lone_call_on_the_calling_thread() -> None:
    """A pool for one call would cost a thread and buy nothing."""
    assert github.gather(threading.current_thread) == [threading.current_thread()]


def test_gather_with_nothing_to_run_answers_with_nothing() -> None:
    """A caller assembling its list of work can legitimately end up with none,
    and a thread pool refuses to be built with no workers."""
    assert github.gather() == []


# --- enrich_status ---


def _pr_payload() -> dict:
    return {
        "title": "My PR",
        "node_id": "PR_node_1",
        "body": "Body text",
        "user": {"login": "octocat"},
        "draft": False,
        "base": {"ref": "main", "sha": "basesha"},
        "head": {"ref": "feature", "sha": "headsha", "repo": {"full_name": "octocat/hello"}},
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-02T00:00:00Z",
        "mergeable_state": "dirty",
        "additions": 10,
        "deletions": 2,
        "changed_files": 3,
        "commits": 1,
        "comments": 4,
        "review_comments": 5,
        "html_url": "https://github.com/octocat/hello/pull/7",
    }


def test_enrich_status_assembles_all_signals() -> None:
    curl = make_curl(
        {
            "/pulls/7/reviews": json.dumps([{"state": "APPROVED", "user": {"login": "rev"}}]).encode(),
            "/issues/7/comments": json.dumps([{
                "user": {"login": "octo-reviewer"}, "body": "LGTM once conflicts addressed",
                "html_url": "https://github.com/octocat/hello/pull/7#issuecomment-1",
                "url": "https://api.github.com/repos/octocat/hello/issues/comments/1",
            }]).encode(),
            "/pulls/7": json.dumps(_pr_payload()).encode(),
            "/check-runs": json.dumps({"check_runs": [{"status": "completed", "conclusion": "success"}]}).encode(),
            "/status": json.dumps({"state": "success", "total_count": 0}).encode(),
        }
    )
    out = github.enrich_status("octocat/hello", 7, curl)
    assert out["ci"]["verdict"] == "passing"
    assert out["review_decision"] == "approved"
    assert out["reviewer_lgtm"] == {
        "body": "LGTM once conflicts addressed",
        "url": "https://github.com/octocat/hello/pull/7#issuecomment-1",
        "reviewer": "octo-reviewer",
    }
    assert out["has_conflicts"] is True
    assert out["node_id"] == "PR_node_1"
    assert out["head_sha"] == "headsha"
    assert out["head_repo"] == "octocat/hello"
    assert out["diffstat"] == {"additions": 10, "deletions": 2, "changed_files": 3, "commits": 1}
    assert out["comment_counts"] == {"general": 4, "line_level": 5, "reviews": 1}


def test_enrich_status_head_repo_falls_back_to_repo_when_fork_repo_missing() -> None:
    payload = _pr_payload()
    payload["head"]["repo"] = None
    curl = make_curl(
        {
            "/pulls/7/reviews": b"[]",
            "/issues/7/comments": b"[]",
            "/pulls/7": json.dumps(payload).encode(),
            "/check-runs": json.dumps({"check_runs": []}).encode(),
            "/status": json.dumps({"total_count": 0}).encode(),
        }
    )
    out = github.enrich_status("octocat/hello", 7, curl)
    assert out["head_repo"] == "octocat/hello"


def test_enrich_status_raises_clean_error_when_pr_lookup_fails() -> None:
    # A failed PR lookup returns an error object (no ``head``/``number``). The
    # route only catches GitHubError, so enrich_status must raise that rather than
    # letting a KeyError escape as a 500.
    curl = make_curl({"/pulls/999": json.dumps({"message": "Not Found"}).encode()})
    with pytest.raises(github.GitHubError, match="could not read octocat/hello#999.*Not Found"):
        github.enrich_status("octocat/hello", 999, curl)


# --- list_changed_files ---


def test_list_changed_files_maps_entries_and_detects_binary_and_rename() -> None:
    page = [
        {"filename": "a.py", "status": "modified", "additions": 1, "deletions": 1, "patch": "@@"},
        {"filename": "img.png", "status": "modified"},  # modified, no patch -> binary
        {"filename": "new.py", "previous_filename": "old.py", "status": "renamed", "patch": "@@"},
        # Pure rename with no content change: GitHub omits the patch, but this is a
        # text file that moved, NOT binary.
        {"filename": "moved.py", "previous_filename": "was.py", "status": "renamed"},
    ]
    curl = make_curl({"page=1": json.dumps(page).encode(), "page=2": b"[]"})
    files = github.list_changed_files("o/r", 1, curl)
    assert [f["path"] for f in files] == ["a.py", "img.png", "new.py", "moved.py"]
    assert files[1]["is_binary"] is True  # modified + no patch
    assert files[0]["is_binary"] is False  # modified + patch
    assert files[2]["previous_path"] == "old.py"
    assert files[3]["is_binary"] is False  # renamed + no patch is not binary


def test_list_changed_files_stops_on_short_page() -> None:
    curl = make_curl({"page=1": json.dumps([{"filename": "a", "status": "added"}]).encode()})
    files = github.list_changed_files("o/r", 1, curl)
    assert len(files) == 1
    # Only page 1 should have been requested (short page ends pagination).
    assert all("page=1" in c[-1] for c in curl.calls)


# --- get_merge_base ---


def test_get_merge_base_returns_ancestor_from_three_dot_compare() -> None:
    curl = json_route({"/compare/basetip...headsha": {"merge_base_commit": {"sha": "forkpoint"}}})
    assert github.get_merge_base("o/r", "basetip", "headsha", "o/r", curl) == "forkpoint"
    # The compare is three-dot (base...head), which is what yields the fork point.
    assert "basetip...headsha" in curl.calls[0][-1]


def test_get_merge_base_qualifies_head_for_a_fork() -> None:
    curl = json_route({"/compare/basetip...forkowner:headsha": {"merge_base_commit": {"sha": "fp"}}})
    assert github.get_merge_base("o/r", "basetip", "headsha", "forkowner/r", curl) == "fp"
    assert "basetip...forkowner:headsha" in curl.calls[0][-1]


def test_get_merge_base_returns_none_when_unresolved() -> None:
    curl = json_route({"/compare/basetip...headsha": {"message": "Not Found"}})
    assert github.get_merge_base("o/r", "basetip", "headsha", "o/r", curl) is None


# --- get_conversation ---


def test_get_conversation_maps_and_filters_pending_reviews() -> None:
    issue_comments = [{"id": 1, "user": {"login": "a"}, "created_at": "t", "body": "hi", "html_url": "u1"}]
    reviews = [
        {"id": 2, "user": {"login": "b"}, "state": "APPROVED", "submitted_at": "t", "body": "lgtm", "html_url": "u2"},
        {"id": 3, "user": {"login": "c"}, "state": "PENDING", "body": "wip"},
    ]
    review_comments = [
        {
            "id": 4, "user": {"login": "d"}, "path": "f.py", "original_line": 12,
            "body": "nit", "created_at": "t", "html_url": "u4",
            "diff_hunk": "@@ -1,2 +1,2 @@\n-old\n+new", "in_reply_to_id": None,
        },
        {
            "id": 5, "user": {"login": "e"}, "path": "f.py", "line": 12, "body": "reply",
            "created_at": "t2", "html_url": "u5", "in_reply_to_id": 4,
        },
    ]
    # One GraphQL review thread covering comment 4 (resolved); comment 5 has no
    # matching thread. The graphql URL is routed by its "graphql" substring.
    threads_data = {
        "data": {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": [
                            {
                                "id": "TR4", "isResolved": True, "isCollapsed": False,
                                "comments": {"nodes": [{"databaseId": 4, "path": "f.py"}]},
                            }
                        ]
                    }
                }
            }
        }
    }
    curl = make_curl(
        {
            "/issues/1/comments": json.dumps(issue_comments).encode(),
            "/pulls/1/reviews": json.dumps(reviews).encode(),
            "/pulls/1/comments": json.dumps(review_comments).encode(),
            "graphql": json.dumps(threads_data).encode(),
        }
    )
    out = github.get_conversation("o/r", 1, curl)
    assert [c["id"] for c in out["comments"]] == [1]
    assert [r["id"] for r in out["reviews"]] == [2]  # PENDING filtered out
    assert out["review_comments"][0]["line"] == 12  # falls back to original_line
    assert out["review_comments"][0]["side"] == "RIGHT"
    assert out["review_comments"][0]["diff_hunk"] == "@@ -1,2 +1,2 @@\n-old\n+new"
    assert out["review_comments"][1]["in_reply_to_id"] == 4  # reply linked to its thread root
    # Comment 4 maps to its resolved GraphQL thread; comment 5 has no thread.
    assert out["review_comments"][0]["thread_id"] == "TR4"
    assert out["review_comments"][0]["is_resolved"] is True
    assert out["review_comments"][1]["thread_id"] is None
    assert out["review_comments"][1]["is_resolved"] is False


def test_get_conversation_survives_graphql_thread_failure() -> None:
    # When the GraphQL thread-state call errors, the comments still render -- just
    # without resolution state (thread_id None, is_resolved False).
    review_comments = [
        {"id": 4, "user": {"login": "d"}, "path": "f.py", "line": 12, "body": "nit", "created_at": "t"},
    ]
    curl = make_curl(
        {
            "/issues/1/comments": b"[]",
            "/pulls/1/reviews": b"[]",
            "/pulls/1/comments": json.dumps(review_comments).encode(),
            "graphql": json.dumps({"errors": [{"message": "missing scope"}]}).encode(),
        }
    )
    out = github.get_conversation("o/r", 1, curl)
    assert out["review_comments"][0]["thread_id"] is None
    assert out["review_comments"][0]["is_resolved"] is False


# --- write-payload construction (no real writes) ---


def test_add_issue_comment_builds_post_payload() -> None:
    curl = json_route({"comments": {"id": 99}}, status=201)
    github.add_issue_comment("o/r", 5, "Nice work", curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "POST"
    assert parsed["url"].endswith("repos/o/r/issues/5/comments")
    assert parsed["payload"] == {"body": "Nice work"}


def test_update_pr_filters_to_allowed_fields() -> None:
    curl = json_route({"pulls": {"number": 5}})
    github.update_pr("o/r", 5, {"title": "New", "body": "Desc", "state": "closed"}, curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "PATCH"
    assert parsed["payload"] == {"title": "New", "body": "Desc"}


def test_update_pr_raises_when_no_allowed_fields() -> None:
    with pytest.raises(github.GitHubError, match="nothing to update"):
        github.update_pr("o/r", 5, {"state": "closed"}, json_route({}))


def test_create_review_includes_body_and_event() -> None:
    curl = json_route({"reviews": {"id": 1}})
    comments = [{"path": "a.py", "line": 3, "side": "RIGHT", "body": "fix"}]
    github.create_review("o/r", 5, "sha123", "Overall good", "APPROVE", comments, curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "POST"
    assert parsed["url"].endswith("repos/o/r/pulls/5/reviews")
    assert parsed["payload"] == {"commit_id": "sha123", "comments": comments, "body": "Overall good", "event": "APPROVE"}


def test_create_review_omits_event_when_pending() -> None:
    curl = json_route({"reviews": {"id": 1}})
    github.create_review("o/r", 5, "sha123", "", "PENDING_CREATE", [], curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["payload"] == {"commit_id": "sha123", "comments": []}


def test_gh_request_error_includes_field_level_errors() -> None:
    curl = json_route(
        {"pulls": {"message": "Unprocessable Entity", "errors": [{"resource": "PullRequestReview", "field": "body", "code": "missing_field"}]}},
        status=422,
    )
    with pytest.raises(github.GitHubError, match="Unprocessable Entity.*body missing_field"):
        github.gh_request("POST", "repos/o/r/pulls/1/reviews", {"commit_id": "s"}, curl)


def test_set_pr_state_closes_pr() -> None:
    curl = json_route({"pulls": {"number": 5, "state": "closed"}})
    github.set_pr_state("o/r", 5, "closed", curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "PATCH"
    assert parsed["url"].endswith("repos/o/r/pulls/5")
    assert parsed["payload"] == {"state": "closed"}


def test_set_pr_base_patches_the_base() -> None:
    curl = json_route({"pulls": {"number": 5, "base": {"ref": "main"}}})
    github.set_pr_base("o/r", 5, "main", curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "PATCH"
    assert parsed["url"].endswith("repos/o/r/pulls/5")
    assert parsed["payload"] == {"base": "main"}


@pytest.mark.parametrize("base", ["", "-x", "a..b", "has space"])
def test_set_pr_base_rejects_a_bad_branch_name(base: str) -> None:
    curl = json_route({})
    with pytest.raises(github.GitHubError, match="invalid base branch"):
        github.set_pr_base("o/r", 5, base, curl)
    assert curl.calls == []


def test_set_pr_state_rejects_invalid_state() -> None:
    with pytest.raises(github.GitHubError, match="invalid state"):
        github.set_pr_state("o/r", 5, "merged", json_route({}))


def test_merge_pr_builds_put_with_method() -> None:
    curl = json_route({"merge": {"merged": True, "message": "Pull Request successfully merged"}})
    github.merge_pr("o/r", 5, "squash", curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "PUT"
    assert parsed["url"].endswith("repos/o/r/pulls/5/merge")
    assert parsed["payload"] == {"merge_method": "squash"}


def test_merge_pr_rejects_invalid_method() -> None:
    with pytest.raises(github.GitHubError, match="invalid merge method"):
        github.merge_pr("o/r", 5, "fast-forward", json_route({}))


def test_delete_issue_comment_issues_delete() -> None:
    curl = make_curl({"issues/comments/8": b""}, status=204)
    github.delete_issue_comment("o/r", 8, curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "DELETE"
    assert parsed["url"].endswith("repos/o/r/issues/comments/8")


def test_delete_pending_review_issues_delete() -> None:
    curl = make_curl({"pulls/1/reviews/9": b""}, status=204)
    github.delete_pending_review("o/r", 1, 9, curl)
    parsed = parse_write_call(curl.calls[0])
    assert parsed["method"] == "DELETE"
    assert parsed["url"].endswith("repos/o/r/pulls/1/reviews/9")


# --- get_file_at_ref ---


def test_get_file_at_ref_decodes_base64_content() -> None:
    encoded = base64.b64encode(b"print('hi')\n").decode()
    curl = json_route({"/contents/a.py": {"content": encoded, "encoding": "base64"}})
    assert github.get_file_at_ref("o/r", "a.py", "main", curl) == "print('hi')\n"


def test_get_file_at_ref_returns_none_when_not_found() -> None:
    curl = json_route({"/contents/missing.py": {"message": "Not Found"}})
    assert github.get_file_at_ref("o/r", "missing.py", "main", curl) is None


def test_get_file_at_ref_returns_none_for_binary() -> None:
    encoded = base64.b64encode(b"\x00\x01\x02binary").decode()
    curl = json_route({"/contents/x.bin": {"content": encoded, "encoding": "base64"}})
    assert github.get_file_at_ref("o/r", "x.bin", "main", curl) is None


def test_get_file_at_ref_falls_back_to_blob_for_large_file() -> None:
    blob_content = base64.b64encode(b"big file body\n").decode()
    curl = make_curl(
        {
            "/contents/big.py": json.dumps({"sha": "blobsha", "encoding": "none"}).encode(),
            "/git/blobs/blobsha": json.dumps({"encoding": "base64", "content": blob_content}).encode(),
        }
    )
    assert github.get_file_at_ref("o/r", "big.py", "main", curl) == "big file body\n"


# --- repo-tree cache + extraction ---


def test_ensure_repo_tree_uses_cache_without_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    seed_repo_cache("octocat/hello", "a" * 40, {"main.py": "x = 1\n"})

    def explode(_args: list[str]) -> bytes:
        raise AssertionError("network must not be called when cache is warm")

    tree = github.ensure_repo_tree("octocat/hello", "a" * 40, explode)
    assert (tree.root / "main.py").read_text() == "x = 1\n"


def test_ensure_repo_tree_fetches_and_extracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    tarball = make_tarball_bytes("hello-abcdef0", {"src/app.py": "print(1)\n", "README.md": "hi\n"})
    curl = make_curl({"/tarball/": tarball})
    tree = github.ensure_repo_tree("octocat/hello", "abcdef0", curl)
    assert (tree.root / "src" / "app.py").read_text() == "print(1)\n"
    # The cache marker is written so a second call skips the network.
    assert (github.REPO_CACHE / "octocat__hello" / "abcdef0" / ".extracted").exists()


def _local_remote(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    """A plain git repo standing in for GitHub, with one commit of ``files``."""
    remote = tmp_path / "remote"
    remote.mkdir()
    git = ["git", "-C", str(remote), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    for rel, content in files.items():
        (remote / rel).parent.mkdir(parents=True, exist_ok=True)
        (remote / rel).write_text(content)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "c"], check=True)
    sha = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    return remote, sha


def _no_network(_args: list[str]) -> bytes:
    raise AssertionError("a tree the git store can produce must not download a tarball")


def test_a_tree_comes_out_of_the_git_store_and_a_second_copy_needs_no_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The point of the store: the first open fetches the commit once, and a tree
    evicted from the cache comes back from the store without touching GitHub."""
    remote, sha = _local_remote(tmp_path, {"src/app.py": "print(1)\n", "README.md": "hi\n"})
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    fetches = []

    def local_remote(repo: str) -> tuple[list[str], str]:
        fetches.append(repo)
        return [], str(remote)

    monkeypatch.setattr(github, "_gateway_git_remote", local_remote)
    tree = github.ensure_repo_tree("octocat/hello", sha, _no_network, REAL_GIT_CHECKOUT)
    assert (tree.root / "src" / "app.py").read_text() == "print(1)\n"
    assert tree.root.name == f"hello-{sha[:7]}"
    assert fetches == ["octocat/hello"]

    join_cache_eviction()
    shutil.rmtree(tree.root.parent)
    again = github.ensure_repo_tree("octocat/hello", sha, _no_network, REAL_GIT_CHECKOUT)
    assert (again.root / "README.md").read_text() == "hi\n"
    assert fetches == ["octocat/hello"]
    # The commit sits under a ref of its own, so git's garbage collection keeps it.
    store = github.GIT_STORE / "octocat__hello.git"
    refs = subprocess.run(["git", "--git-dir", str(store), "for-each-ref", "--format=%(refname)"], check=True, capture_output=True, text=True).stdout
    assert f"refs/pr-review/{sha}" in refs


def test_a_repo_the_git_store_cannot_reach_still_opens_from_a_tarball(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LATCHKEY_GATEWAY", raising=False)
    curl = make_curl({"/tarball/": make_tarball_bytes("hello-abcdef0", {"src/app.py": "print(2)\n"})})
    tree = github.ensure_repo_tree("octocat/hello", "abcdef0", curl, REAL_GIT_CHECKOUT)
    assert (tree.root / "src" / "app.py").read_text() == "print(2)\n"
    # The half-made checkout directory the store left behind is not mistaken for the tree.
    assert [p.name for p in tree.root.parent.iterdir() if p.is_dir()] == ["hello-abcdef0"]


def test_ensure_repo_tree_rejects_path_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    curl = make_curl({"/tarball/": make_evil_tarball_bytes()})
    with pytest.raises(github.GitHubError, match="unsafe path"):
        github.ensure_repo_tree("octocat/hello", "evil", curl)


# --- repo cache eviction ---


def test_evict_repo_cache_counts_deps_added_after_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree that ``prepare`` fills with a real ``node_modules`` AFTER extraction
    is sized at its true on-disk size, so the byte cap still holds once the
    largest artifacts land. Here the entries carry no recorded size (the state
    every entry written before sizes were recorded is in), so the sweep's own
    fallback walk is what has to see the deps; the recorded-size half of the same
    guarantee -- ``prepare`` re-recording after an install -- is covered in
    ``prepare_test``."""
    monkeypatch.chdir(tmp_path)
    small = seed_repo_cache("octocat/hello", "a" * 40, {"f.txt": "z" * 100}).parent
    fresh = seed_repo_cache("octocat/hello", "b" * 40, {"f.txt": "z" * 100}).parent
    # Simulate a from-scratch prepare writing a real node_modules into `small`.
    deps = small / ("hello-" + "a" * 7) / "node_modules" / "pkg"
    deps.mkdir(parents=True)
    (deps / "index.js").write_text("z" * 8192)
    os.utime(small, (1_000.0, 1_000.0))
    os.utime(fresh, (2_000.0, 2_000.0))
    # Cap below `small`'s true (post-deps) size forces its eviction; a size that
    # stopped at extraction time would wrongly conclude the cache already fit.
    github._evict_repo_cache(keep_bytes=4096, protect=fresh)
    assert not small.exists()
    assert fresh.exists()


def test_a_freshly_extracted_tree_records_its_size_there_and_then(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sizing happens once, on the thread that just wrote the tree and while it
    is still hot in the page cache -- so no later sweep has to walk it. This is
    the whole reason opening a PR no longer waits on the cache."""
    monkeypatch.chdir(tmp_path)
    curl = make_curl({"/tarball/": make_tarball_bytes("hello-abcdef0", {"src/app.py": "z" * 4096})})
    tree = github.ensure_repo_tree("octocat/hello", "abcdef0", curl)
    join_cache_eviction()
    entry = tree.root.parent
    assert int((entry / github._SIZE_FILE).read_text()) >= 4096

    def must_not_walk(_path: Path) -> int:
        raise AssertionError("a tree that recorded its size must never be walked again")

    assert github._entry_bytes(entry, must_not_walk) >= 4096


def test_a_fetch_that_overflows_the_cache_evicts_without_the_caller_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end-to-end wiring: a miss hands a sweep off to the background, and the
    sweep really does reclaim. Asserted through ``ensure_repo_tree`` rather than
    on ``_evict_repo_cache`` directly, because the handoff is the part that can
    silently stop happening -- a cache that never evicts fills the volume, which
    is what the cap exists to prevent."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(github, "_REPO_CACHE_MAX_BYTES", 4096)
    stale = seed_repo_cache("octocat/hello", "a" * 40, {"f.txt": "z" * 8192}).parent
    os.utime(stale, (1_000.0, 1_000.0))
    curl = make_curl({"/tarball/": make_tarball_bytes("hello-bbbbbbb", {"src/app.py": "print(1)\n"})})
    github.ensure_repo_tree("octocat/hello", "b" * 40, curl)
    join_cache_eviction()
    assert not stale.exists()
    assert (github.REPO_CACHE / "octocat__hello" / ("b" * 40)).exists()


def test_a_background_sweep_sticks_to_the_cache_it_was_scheduled_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache path is relative to the cwd, and the sweep reads it from another
    thread -- so which cache to sweep is settled when the sweep is scheduled. If
    it were not, a process that changed directory in between would have the sweep
    listing and deleting under whatever directory it landed in."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    scheduled_against = github.REPO_CACHE.resolve()
    seed_repo_cache("octocat/hello", "a" * 40, {"f.txt": "z" * 100})
    swept: list[Path | None] = []
    monkeypatch.setattr(github, "_evict_repo_cache", lambda *_a, root=None, **_k: swept.append(root))
    github._evict_later(github.REPO_CACHE / "octocat__hello" / ("a" * 40))
    join_cache_eviction()
    assert swept == [scheduled_against]


def test_only_one_sweep_runs_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two misses arriving together do not each get a sweep: the second finds one
    already running and leaves, because two sweeps deleting by the same rule
    would be racing each other over the same entries. The running one lists the
    cache when it starts, so it sees the second entry anyway."""
    monkeypatch.chdir(tmp_path)
    entry = seed_repo_cache("octocat/hello", "a" * 40, {"f.txt": "z"}).parent
    let_the_first_finish = threading.Event()
    sweeps: list[int] = []

    def blocking_sweep(*_args: object, **_kwargs: object) -> None:
        sweeps.append(1)
        assert let_the_first_finish.wait(10)

    monkeypatch.setattr(github, "_evict_repo_cache", blocking_sweep)
    github._evict_later(entry)
    github._evict_later(entry)   # while the first is provably still inside its sweep
    let_the_first_finish.set()
    join_cache_eviction()
    assert sweeps == [1]
    # ...and the lock went back, so the next miss still gets its sweep.
    github._evict_later(entry)
    join_cache_eviction()
    assert sweeps == [1, 1]


def test_ensure_repo_tree_hit_bumps_recency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    entry = github.REPO_CACHE / "octocat__hello" / ("a" * 40)
    seed_repo_cache("octocat/hello", "a" * 40, {"main.py": "x = 1\n"})
    old = 1_000_000.0
    os.utime(entry, (old, old))

    def explode(_args: list[str]) -> bytes:
        raise AssertionError("network must not be called when cache is warm")

    github.ensure_repo_tree("octocat/hello", "a" * 40, explode)
    assert entry.stat().st_mtime > old


def test_evict_repo_cache_removes_lru_until_under_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    # Three ~1KB entries; ages ascending so "old" is the least recently used.
    payload = "z" * 1024
    entries = {}
    for name, age in (("old", 1_000.0), ("mid", 2_000.0), ("new", 3_000.0)):
        root = seed_repo_cache("octocat/hello", name * 8, {"f.txt": payload}).parent
        os.utime(root, (age, age))
        entries[name] = root
    # Cap that fits two entries but not three -> the oldest is evicted.
    github._evict_repo_cache(keep_bytes=2500, protect=entries["new"])
    assert not entries["old"].exists()
    assert entries["mid"].exists()
    assert entries["new"].exists()


def test_recorded_size_is_reused_instead_of_rewalking_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sizing the cache used to walk every byte of every entry on the critical
    path of opening a PR -- 16 seconds across a full cache. The size is recorded
    when the tree is written, so the walk happens once per entry, ever."""
    monkeypatch.chdir(tmp_path)
    entry = seed_repo_cache("octocat/hello", "a" * 40, {"f.txt": "z" * 4096}).parent
    walks: list[Path] = []

    def counted(path: Path) -> int:
        walks.append(path)
        return github._tree_bytes(path)

    first = github._entry_bytes(entry, counted)
    second = github._entry_bytes(entry, counted)
    assert first == second >= 4096
    assert len(walks) == 1   # the second answer came from the record


def test_recording_a_size_leaves_the_entry_as_recently_used_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry's mtime *is* its LRU recency. If measuring a tree bumped it,
    sizing the cache would mark every entry freshly used and eviction would pick
    by nothing at all -- so the oldest entry must stay the oldest."""
    monkeypatch.chdir(tmp_path)
    entry = seed_repo_cache("octocat/hello", "b" * 40, {"f.txt": "z" * 4096}).parent
    os.utime(entry, (1_000.0, 1_000.0))
    github.record_tree_size(entry)
    assert entry.stat().st_mtime == 1_000.0


def test_eviction_still_picks_the_oldest_after_sizing_every_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end-to-end version of the rule above: an eviction sweep sizes the
    entries it has no record for, and must still evict by age afterwards."""
    monkeypatch.chdir(tmp_path)
    entries = {}
    for name, age in (("old", 1_000.0), ("mid", 2_000.0), ("new", 3_000.0)):
        entries[name] = seed_repo_cache("octocat/hello", name * 8, {"f.txt": "z" * 1024}).parent
        os.utime(entries[name], (age, age))
    # No entry has a recorded size yet, so the sweep measures all three first.
    github._evict_repo_cache(keep_bytes=2500, protect=entries["new"])
    assert not entries["old"].exists()
    assert entries["mid"].exists() and entries["new"].exists()


def test_evict_repo_cache_never_removes_protected_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = seed_repo_cache("octocat/hello", "a" * 40, {"f.txt": "z" * 4096}).parent
    # Cap far below the single entry's size: it still survives because it is protected.
    github._evict_repo_cache(keep_bytes=1, protect=root)
    assert root.exists()


def test_evict_repo_cache_does_not_follow_symlinks_into_prep_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    external = tmp_path / "prep-store" / "shared"
    external.mkdir(parents=True)
    (external / "keep.txt").write_text("precious")
    stale = seed_repo_cache("octocat/hello", "a" * 40, {"f.txt": "z" * 4096}).parent
    fresh = seed_repo_cache("octocat/hello", "b" * 40, {"f.txt": "z" * 4096}).parent
    (stale / "node_modules").symlink_to(external)
    os.utime(stale, (1_000.0, 1_000.0))
    os.utime(fresh, (2_000.0, 2_000.0))
    github._evict_repo_cache(keep_bytes=4200, protect=fresh)
    assert not stale.exists()
    # Evicting the entry removed only its symlink, not the shared store it pointed at.
    assert (external / "keep.txt").read_text() == "precious"


# --- read_tree_file / list_tree_files ---


def test_read_tree_file_reads_text(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"a.py": "hello\n"})
    assert github.read_tree_file(tree, "a.py") == "hello\n"


def test_read_tree_file_missing_returns_none(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"a.py": "x\n"})
    assert github.read_tree_file(tree, "nope.py") is None


def test_read_tree_file_binary_returns_none(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {})
    (tmp_path / "b.bin").write_bytes(b"\x00\x01\x02")
    assert github.read_tree_file(tree, "b.bin") is None


def test_read_tree_file_rejects_escape(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"a.py": "x\n"})
    with pytest.raises(github.GitHubError, match="escapes tree"):
        github.read_tree_file(tree, "../outside.py")


def test_list_tree_files_sorted_and_excludes_git(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"z.py": "1", "a/b.py": "2", ".git/config": "3"})
    assert github.list_tree_files(tree) == ["a/b.py", "z.py"]


# --- find_usages (real ripgrep) ---


def test_find_usages_finds_occurrences_definitions_first(tmp_path: Path) -> None:
    tree = write_tree(
        tmp_path,
        {
            "defs.py": "def widget():\n    return 1\n",
            "use.py": "from defs import widget\nwidget()\n",
        },
    )
    out = github.find_usages(tree, "widget")
    assert out["symbol"] == "widget"
    assert out["total"] == 3
    assert out["definitions"] >= 1
    # The first result is flagged as the definition and sorts to the top.
    assert out["results"][0]["is_def"] is True


def test_find_usages_no_matches_is_empty_not_error(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"a.py": "x = 1\n"})
    out = github.find_usages(tree, "nonexistent")
    assert out["total"] == 0
    assert out["results"] == []


def test_find_usages_rejects_invalid_symbol(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"a.py": "x = 1\n"})
    with pytest.raises(github.GitHubError, match="invalid symbol"):
        github.find_usages(tree, "not a symbol")


def test_find_usages_truncates_at_limit(tmp_path: Path) -> None:
    body = "\n".join(f"thing_{i} = thing  # thing" for i in range(50))
    tree = write_tree(tmp_path, {"a.py": "thing = 1\n" + body + "\n"})
    out = github.find_usages(tree, "thing", limit=5)
    assert out["truncated"] is True
    assert out["total"] == 5


@pytest.mark.parametrize("field", ["comments", "reviews"])
@pytest.mark.parametrize("decision", [None, "APPROVED", "CHANGES_REQUESTED"])
def test_reviewer_lgtm_is_separate_from_formal_review(field: str, decision: str | None) -> None:
    node = pr_node("octo/demo", 1, review_decision=decision)
    node[field] = {"nodes": [{
        "author": {"login": "octo-reviewer"}, "body": "LGTM, but wait for the other branch",
        "url": "https://github.com/octo/demo/pull/1#issuecomment-1", "state": "COMMENTED",
    }]}
    row = github._row_from_node(node, "me")
    assert row["status"]["reviewer_lgtm"]["body"] == "LGTM, but wait for the other branch"
    assert row["status"]["review_decision"] == {
        None: "none", "APPROVED": "approved", "CHANGES_REQUESTED": "changes requested",
    }[decision]


@pytest.mark.parametrize("comment", [
    {"author": {"login": "someone-else"}, "body": "lgtm"},
    {"author": {"login": "octo-reviewer"}, "body": "still reviewing"},
    {"author": None, "body": "lgtm"},
    {"author": {"login": "octo-reviewer"}, "body": None},
    {"author": {"login": "octo-reviewer"}, "body": "lgtm", "state": "PENDING"},
    {"author": {"login": "octo-reviewer"}, "body": "lgtm", "state": "DISMISSED"},
])
def test_reviewer_lgtm_ignores_unrelated_or_unpublished_comments(comment: dict) -> None:
    assert github._reviewer_lgtm([comment]) is None


def test_reviewer_lgtm_uses_latest_matching_comment_across_sources() -> None:
    assert github._reviewer_lgtm([
        {"author": {"login": "octo-reviewer"}, "body": "lgtm pending fix",
         "url": "https://github.com/o/r/pull/1#old", "createdAt": "2026-09-20T00:00:00Z"},
        {"user": {"login": "Octo-Reviewer"}, "body": "LGTM",
         "html_url": "https://github.com/o/r/pull/1#new", "submitted_at": "2026-09-21T00:00:00Z"},
    ]) == {"body": "LGTM", "url": "https://github.com/o/r/pull/1#new", "reviewer": "octo-reviewer"}


def test_reviewer_lgtm_reads_older_pages_when_bulk_comments_are_truncated() -> None:
    node = pr_node("octo/demo", 1)
    node["comments"] = {"totalCount": 101, "nodes": []}
    match = {"user": {"login": "octo-reviewer"}, "body": "lgtm",
             "html_url": "https://github.com/octo/demo/pull/1#older"}
    curl = json_route({
        "/issues/1/comments?per_page=100&page=1": [match] + [{"body": "other"}] * 99,
        "/issues/1/comments?per_page=100&page=2": [{"body": "last"}],
    })
    assert github._row_from_node(node, "me", curl)["status"]["reviewer_lgtm"]["url"] == match["html_url"]
    assert len(curl.calls) == 2


def test_comment_pagination_reports_github_failure() -> None:
    curl = json_route({"/comments": {"message": "Not Found"}})
    with pytest.raises(github.GitHubError, match="could not read comments"):
        github._all_comments("repos/o/r/issues/1/comments", curl)


# --- "changes since you last looked": files_changed_at / since_base_text / changed_between ---


def _contents(text: str) -> dict:
    """The contents API's answer for a small text file."""
    return {"content": base64.b64encode(text.encode()).decode(), "encoding": "base64", "sha": "blob"}


def _hashable(fake):  # noqa: ANN001, ANN202 -- a FakeCurl
    """``_file_at_commit`` memoizes on its arguments, and a FakeCurl (holding its
    call log) cannot be hashed; a plain function forwarding to it can."""
    return lambda args: fake(args)


def test_files_changed_at_lists_the_prs_files_at_that_commit_and_its_fork_point() -> None:
    curl = json_route({
        "compare/basetip...oldhead": {
            "files": [{"filename": "a.py"}, {"filename": "b/c.ts"}],
            "merge_base_commit": {"sha": "forkthen"},
        },
    })
    assert github.files_changed_at("octo/demo", "basetip", "oldhead", curl=curl) == (["a.py", "b/c.ts"], "forkthen")


def test_files_changed_at_names_a_fork_head_by_its_owner() -> None:
    curl = json_route({"compare/": {"files": [], "merge_base_commit": {"sha": "m"}}})
    github.files_changed_at("octo/demo", "basetip", "oldhead", "someone/demo", curl=curl)
    assert curl.calls[0][-1].endswith("repos/octo/demo/compare/basetip...someone:oldhead")


def test_files_changed_at_raises_when_the_compare_fails() -> None:
    curl = json_route({"compare/": {"message": "Not Found"}})
    with pytest.raises(github.GitHubError, match="could not compare"):
        github.files_changed_at("octo/demo", "basetip", "oldhead", curl=curl)


def test_a_strict_file_read_refuses_to_read_an_error_as_a_missing_file() -> None:
    curl = json_route({"contents/": {"message": "API rate limit exceeded"}})
    assert github.get_file_at_ref("octo/demo", "a.py", "sha1", curl) is None
    with pytest.raises(github.GitHubError, match="rate limit"):
        github.get_file_at_ref("octo/demo", "a.py", "sha1", curl, strict=True)


def test_a_strict_file_read_still_answers_none_for_a_file_that_is_not_there() -> None:
    curl = json_route({"contents/": {"message": "Not Found"}})
    assert github.get_file_at_ref("octo/demo", "a.py", "sha1", curl, strict=True) is None


# The PR changed line 1 of f.txt; between the two looks main changed line 5
# (clean) or line 1 too (a conflict).
_BASE_THEN = "a\nb\nc\nd\ne\n"
_PR_THEN = "A\nb\nc\nd\ne\n"


def _since(  # noqa: ANN202
    tmp_path: Path,
    base_now: str,
    *,
    old_base: str | None = "forkthen",
    new_base: str | None = "forknow",
    curl=None,  # noqa: ANN001
    with_base: bool = False,
):
    old = write_tree(tmp_path / "old", {"f.txt": _PR_THEN})
    fake = curl or json_route({
        "contents/f.txt?ref=forkthen": _contents(_BASE_THEN),
        "contents/f.txt?ref=forknow": _contents(base_now),
    })
    return github.since_base_text("octo/demo", old, "f.txt", old_base, new_base, _hashable(fake), with_base=with_base)


def test_the_earlier_copy_is_carried_onto_the_current_base(tmp_path: Path) -> None:
    """What main changed in between lands in the earlier copy, so the diff
    against the current head shows only what the PR did since."""
    assert _since(tmp_path, "a\nb\nc\nd\nE\n") == ("A\nb\nc\nd\nE\n", False, False)


def test_an_overlapping_base_change_keeps_the_bases_lines_there_and_still_takes_the_rest_out(tmp_path: Path) -> None:
    """Main changed line 1 (which the PR had too) and line 5. One overlap must
    not hand the whole file back with all of main's changes in it: main's line
    wins where they overlap, and its change to line 5 is still carried over."""
    assert _since(tmp_path, "Z\nb\nc\nd\nE\n") == ("Z\nb\nc\nd\nE\n", False, True)


def test_asking_for_the_bases_changes_gives_the_plain_earlier_copy_without_fetching(tmp_path: Path) -> None:
    def no_network(args: list[str]) -> bytes:
        raise AssertionError("fetched a base copy it did not need")

    assert _since(tmp_path, "", curl=no_network, with_base=True) == (_PR_THEN, False, False)


def test_an_unmoved_fork_point_needs_no_merge_and_no_fetch(tmp_path: Path) -> None:
    def no_network(args: list[str]) -> bytes:
        raise AssertionError("fetched a base copy it did not need")

    assert _since(tmp_path, "", old_base="same", new_base="same", curl=no_network) == (_PR_THEN, False, False)
    assert _since(tmp_path, "", old_base=None, curl=no_network) == (_PR_THEN, False, False)


def test_a_file_the_earlier_head_did_not_have_is_none(tmp_path: Path) -> None:
    old = write_tree(tmp_path / "old", {"other.txt": "x\n"})
    assert github.since_base_text("octo/demo", old, "f.txt", "a", "b", lambda args: b"") == (None, False, False)


def test_a_base_copy_that_cannot_be_read_is_flagged_and_not_remembered(tmp_path: Path) -> None:
    """A rate-limited read must not pass for "the base did not change" (that
    would silently show main's changes as the PR's), and must not be cached as
    an answer either: the next look, once GitHub answers, merges cleanly."""
    answers = {
        "contents/f.txt?ref=forkthen2": {"message": "API rate limit exceeded"},
        "contents/f.txt?ref=forknow2": {"message": "API rate limit exceeded"},
    }

    def curl(args: list[str]) -> bytes:
        url = args[-1]
        return json.dumps(next(v for k, v in answers.items() if k in url)).encode()

    old = write_tree(tmp_path / "old", {"f.txt": _PR_THEN})
    assert github.since_base_text("octo/demo", old, "f.txt", "forkthen2", "forknow2", curl) == (_PR_THEN, True, False)
    answers["contents/f.txt?ref=forkthen2"] = _contents(_BASE_THEN)
    answers["contents/f.txt?ref=forknow2"] = _contents("a\nb\nc\nd\nE\n")
    assert github.since_base_text("octo/demo", old, "f.txt", "forkthen2", "forknow2", curl) == ("A\nb\nc\nd\nE\n", False, False)


def _no_network(args: list[str]) -> bytes:
    raise AssertionError(f"unexpected fetch {args[-1]}")


def test_changed_between_lists_only_what_the_pr_changed_since(tmp_path: Path) -> None:
    old = write_tree(tmp_path / "old", {
        "same.py": "s\n",
        "edit.py": "x\n",
        "old_name.py": "k\n",
        "del.py": "d1\nd2\n",
        "backed_out.py": "base\npr change\n",
    })
    new = write_tree(tmp_path / "new", {
        "same.py": "s\n",
        "edit.py": "x\ny\n",
        "new.py": "k\nm\n",
        "added.py": "n\n",
        "backed_out.py": "base\n",
    })
    files = [
        {"path": "same.py", "previous_path": None, "status": "modified"},
        {"path": "edit.py", "previous_path": None, "status": "modified"},
        {"path": "new.py", "previous_path": "old_name.py", "status": "renamed"},
        {"path": "added.py", "previous_path": None, "status": "added"},
        {"path": "del.py", "previous_path": None, "status": "removed"},
    ]
    earlier = ["edit.py", "old_name.py", "del.py", "backed_out.py"]
    changed = {e["path"]: e for e in github.changed_between("octo/demo", old, new, files, earlier, curl=_no_network)}
    assert "same.py" not in changed
    assert {k: (v["status"], v["base_path"], v["additions"], v["deletions"]) for k, v in changed.items()} == {
        "edit.py": ("modified", "edit.py", 1, 0),
        "new.py": ("renamed", "old_name.py", 1, 0),
        "added.py": ("added", "added.py", 1, 0),
        "del.py": ("removed", "del.py", 0, 2),
        "backed_out.py": ("modified", "backed_out.py", 0, 1),
    }
    # The PR no longer touches backed_out.py at all, and says so; the rest it does.
    assert changed["backed_out.py"]["dropped"] is True
    assert not any(v.get("dropped") for k, v in changed.items() if k != "backed_out.py")
    assert not any(v["with_base_changes"] or v["overlaps_base"] for v in changed.values())


def test_changed_between_counts_nothing_for_a_binary_file(tmp_path: Path) -> None:
    old = write_tree(tmp_path / "old", {"keep.txt": ""})
    new = write_tree(tmp_path / "new", {"keep.txt": ""})
    (old.root / "img.bin").write_bytes(b"\x89PNG\x00\x01")
    (new.root / "img.bin").write_bytes(b"\x89PNG\x00\x02")
    files = [{"path": "img.bin", "previous_path": None, "status": "modified"}]
    [entry] = github.changed_between("octo/demo", old, new, files, curl=_no_network)
    assert (entry["is_binary"], entry["additions"], entry["deletions"]) == (True, 0, 0)


def test_a_merge_from_main_alone_is_not_a_change_since(tmp_path: Path) -> None:
    """The PR took in main between the two looks and did nothing else to the
    file: carried onto the new base, the earlier copy *is* the current one."""
    old = write_tree(tmp_path / "old", {"f.txt": _PR_THEN})
    new = write_tree(tmp_path / "new", {"f.txt": "A\nb\nc\nd\nE\n"})
    curl = json_route({
        "contents/f.txt?ref=mfm-then": _contents(_BASE_THEN),
        "contents/f.txt?ref=mfm-now": _contents("a\nb\nc\nd\nE\n"),
    })
    files = [{"path": "f.txt", "previous_path": None, "status": "modified"}]
    assert github.changed_between("octo/demo", old, new, files, [], "mfm-then", "mfm-now", _hashable(curl)) == []
    # Asked for main's changes too, the same file is a straight diff of the two heads.
    [entry] = github.changed_between(
        "octo/demo", old, new, files, [], "mfm-then", "mfm-now", _hashable(curl), with_base=True
    )
    assert (entry["additions"], entry["deletions"], entry["with_base_changes"]) == (1, 1, False)


def test_main_changes_to_a_file_the_pr_moves_are_read_under_its_old_name(tmp_path: Path) -> None:
    """The PR moved old/f.txt to new/f.txt, and main changed old/f.txt between
    the two looks. Main has no new/f.txt, so its copies must be read under the
    old name; read under the new one, both are missing and main's change would
    show as the PR's (lines the PR never changed, which GitHub refuses comments on)."""
    old = write_tree(tmp_path / "old", {"new/f.txt": _PR_THEN})
    new = write_tree(tmp_path / "new", {"new/f.txt": "A\nb\nc\nd\nE\n"})
    curl = json_route({
        "contents/old/f.txt?ref=mv-then": _contents(_BASE_THEN),
        "contents/old/f.txt?ref=mv-now": _contents("a\nb\nc\nd\nE\n"),
        "contents/new/f.txt": {"message": "Not Found"},
    })
    files = [{"path": "new/f.txt", "previous_path": "old/f.txt", "status": "renamed"}]
    assert github.changed_between("octo/demo", old, new, files, [], "mv-then", "mv-now", _hashable(curl)) == []
    text = github.since_base_text(
        "octo/demo", old, "new/f.txt", "mv-then", "mv-now", _hashable(curl), base_branch_path="old/f.txt"
    )
    assert text == ("A\nb\nc\nd\nE\n", False, False)


def test_changed_between_with_nothing_to_compare_is_empty(tmp_path: Path) -> None:
    old = write_tree(tmp_path / "old", {})
    assert github.changed_between("octo/demo", old, old, [], curl=_no_network) == []


# --- what the work list also reads (feed.py) ---


def test_own_rows_carry_their_node_id_merge_time_and_open_review_threads() -> None:
    node = {**pr_node("o/a", 1, author="me"), "id": "PR_n1", "mergedAt": "2026-10-02T00:00:00Z",
            "reviewThreads": {"nodes": [{"isResolved": True}, {"isResolved": False}, None]}}
    status = github._row_from_node(node, "me")["status"]
    assert (status["node_id"], status["merged_at"], status["unresolved"]) == ("PR_n1", "2026-10-02T00:00:00Z", 1)
    # Others' PRs are not asked for review threads: "unknown", never "none open".
    assert github._row_from_node(pr_node("o/b", 2), "me")["status"]["unresolved"] is None


def test_list_prs_asks_review_threads_of_your_own_prs_only() -> None:
    assert "reviewThreads" in github._OWN_ROWS_QUERY and "reviewThreads" not in github._OTHER_ROWS_QUERY


def test_list_merged_searches_your_merged_prs_since_the_date() -> None:
    curl = graphql_route({
        "merged: search": {"data": {"viewer": {"login": "me"}, "merged": {"nodes": [{"id": "PR_4"}, None]}}},
        "ownRows: nodes": {"data": {"ownRows": [_node("o/a", 4, author="me")]}},
    })
    rows = github.list_merged("me", "2026-10-01", curl)
    assert [r["number"] for r in rows] == [4]
    assert curl.payloads[0]["variables"]["q"] == "is:pr is:merged author:me merged:>=2026-10-01"
    # The search asks for ids only; the rows come by id, as the open list's do.
    assert "comments" not in curl.payloads[0]["query"]
    assert curl.payloads[1]["variables"]["ids"] == ["PR_4"]


def test_pr_states_keeps_the_prs_github_still_has() -> None:
    curl = graphql_route({"pullRequest(number": {
        "data": {"p0": {"pullRequest": {"state": "MERGED", "mergedAt": "x", "title": "t", "url": "u"}}, "p1": None},
        "errors": [{"message": "Could not resolve to a PullRequest"}],
    }})
    assert github.pr_states([("o/a", 1), ("o/a", 2)], curl) == {"o/a#1": {"state": "MERGED", "mergedAt": "x", "title": "t", "url": "u"}}


def test_pr_states_with_post_merge_keeps_what_others_wrote_after_the_merge() -> None:
    def node(login: str, at: str, url: str, **extra: object) -> dict:
        return {"author": {"login": login}, "createdAt": at, "url": url, "body": f"by {login}", **extra}

    merged = {
        "state": "MERGED", "mergedAt": "2026-12-01T10:00:00Z", "title": "t", "url": "u",
        "author": {"login": "me"},
        "comments": {"nodes": [
            node("josh", "2026-12-01T09:00:00Z", "c-before"),  # before the merge
            node("josh", "2026-12-02T09:00:00Z", "c-after"),
            node("me", "2026-12-02T10:00:00Z", "c-mine"),  # the author's own
        ]},
        "reviews": {"nodes": [
            {"author": {"login": "josh"}, "submittedAt": "2026-12-03T09:00:00Z", "url": "r-body", "body": "Full review", "state": "COMMENTED"},
            # only inline comments: counted through its thread, not twice
            {"author": {"login": "josh"}, "submittedAt": "2026-12-03T09:00:00Z", "url": "r-empty", "body": "", "state": "COMMENTED"},
        ]},
        "reviewThreads": {"nodes": [
            {"isResolved": False, "comments": {"nodes": [node("josh", "2026-12-03T09:00:01Z", "t-open")]}},
            {"isResolved": True, "comments": {"nodes": [node("bot", "2026-12-04T09:00:00Z", "t-done")]}},
        ]},
    }
    curl = graphql_route({"pullRequest(number": {"data": {"p0": {"pullRequest": merged}}}})
    out = github.pr_states([("o/a", 1)], curl, post_merge=True)["o/a#1"]
    assert "reviewThreads" in curl.payloads[0]["query"]
    assert {k: out[k] for k in ("state", "mergedAt", "title", "url")} == {
        "state": "MERGED", "mergedAt": "2026-12-01T10:00:00Z", "title": "t", "url": "u",
    }
    assert [(f["kind"], f["url"], f["resolved"], f["approval"]) for f in out["post_merge"]] == [
        ("comment", "c-after", None, False),
        ("review", "r-body", None, False),
        ("thread", "t-open", False, False),
        ("thread", "t-done", True, False),
    ]
    # Without post_merge the query stays light.
    plain = graphql_route({"pullRequest(number": {"data": {"p0": {"pullRequest": {"state": "OPEN"}}}}})
    github.pr_states([("o/a", 1)], plain)
    assert "comments" not in plain.payloads[0]["query"]


def test_a_review_that_only_approves_is_marked_an_approval() -> None:
    def review(body: str, state: str = "COMMENTED") -> dict:
        return {"author": {"login": "josh"}, "submittedAt": "2026-12-02T00:00:00Z", "url": "r", "body": body, "state": state}

    pr = {"mergedAt": "2026-12-01T00:00:00Z", "author": {"login": "me"}, "reviews": {"nodes": [
        review("lgtm"), review("LGTM!"), review("lgtm, thanks"), review("", "APPROVED"),
        review("lgtm but the retry loop leaks a socket"), review("Looks good, one question", "APPROVED"),
    ]}}
    assert [f["approval"] for f in github.post_merge_feedback(pr)] == [True, True, True, True, False, False]


def test_an_unmerged_pr_has_no_post_merge_feedback() -> None:
    assert github.post_merge_feedback({"mergedAt": None, "comments": {"nodes": [{"createdAt": "2026-12-02T00:00:00Z"}]}}) == []


def test_a_repo_file_image_tries_each_ref_split_and_is_fetched_once() -> None:
    # The branch has a slash in it, so the first split (ref "shots") is not it.
    png = b"\x89PNG\r\n\x1a\nbytes"
    calls: list[str] = []

    def curl(args: list[str]) -> bytes:
        url = args[-1]
        calls.append(url)
        assert "Accept: application/vnd.github.raw" in args
        if url.endswith("/contents/a/b.png?ref=shots/ux"):
            return png + b"\n__HTTP_STATUS__200"
        return b'{"message": "Not Found"}\n__HTTP_STATUS__404'

    url = "https://github.com/imbue-ai/mngr-internal/blob/shots/ux/a/b.png?raw=true"
    assert github.repo_file_image(url, curl=curl) == png
    assert calls == [
        "https://api.github.com/repos/imbue-ai/mngr-internal/contents/ux/a/b.png?ref=shots",
        "https://api.github.com/repos/imbue-ai/mngr-internal/contents/a/b.png?ref=shots/ux",
    ]
    assert github.repo_file_image(url, curl=curl) == png
    assert len(calls) == 2


def test_a_repo_file_image_that_github_lacks_or_a_foreign_url_is_none() -> None:
    def curl(args: list[str]) -> bytes:
        return b'{"message": "Not Found"}\n__HTTP_STATUS__404'

    assert github.repo_file_image("https://github.com/o/r/raw/main/x.png", curl=curl) is None
    assert github.repo_file_image("https://example.com/o/r/blob/main/x.png", curl=curl) is None
    assert not any(github.IMAGE_CACHE.iterdir())


def test_reviewer_lgtm_is_off_with_no_reviewer_set(monkeypatch) -> None:
    monkeypatch.setattr(github, "LGTM_REVIEWER", "")
    node = pr_node("octo/demo", 1)
    node["comments"] = {"totalCount": 101, "nodes": [{"author": {"login": "anyone"}, "body": "lgtm"}]}

    def never(_args: list[str]) -> bytes:
        raise AssertionError("older comment pages were read with no reviewer set")

    assert github._row_from_node(node, "me", never)["status"]["reviewer_lgtm"] is None
