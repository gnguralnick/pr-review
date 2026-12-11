"""Test utilities for the PR-review service.

The central helper is :class:`FakeCurl`, a drop-in for ``github._curl`` (the
``latchkey curl`` transport). Every network function in ``github`` takes a
``curl`` parameter; injecting a ``FakeCurl`` lets tests exercise the real
enrichment / diff / conversation / write-payload logic against canned responses
with no GitHub call and no live write ever happening.
"""

import io
import json
import tarfile
import threading
from pathlib import Path
from typing import NamedTuple

from pr_review import github, prepare
from pr_review.github import RepoTree


class FakeCurl(NamedTuple):
    """A routing stand-in for ``github._curl``.

    ``routes`` maps a substring of the request URL to the raw response bytes the
    transport should return for it; the route with the longest matching needle
    wins, so routing is independent of declaration order even when one needle is
    a prefix of another (e.g. ``/pulls/7`` vs ``/pulls/7/reviews``). A request
    whose URL matches no route raises -- so a test fails loudly if the code under
    test makes an unexpected call. ``calls`` records every argument list passed,
    so write tests can assert on the exact HTTP method, path, and JSON payload.

    Write requests (``gh_request`` builds them with ``-X``) get the HTTP-status
    marker appended to the body, mirroring what ``curl -w`` produces, so
    ``gh_request`` can parse the status it returns via ``status``.
    """

    routes: tuple[tuple[str, bytes], ...]
    calls: list[list[str]]
    status: int

    def __call__(self, args: list[str]) -> bytes:
        self.calls.append(list(args))
        url = args[-1]
        matches = [
            (needle, response) for needle, response in self.routes if needle in url
        ]
        if not matches:
            raise AssertionError(f"FakeCurl: no route matched URL {url!r}")
        # Longest matching needle wins, so routing does not depend on the order
        # routes were declared in (one needle may be a prefix of another).
        body = max(matches, key=lambda item: len(item[0]))[1]
        if "-X" in args:
            return body + (github._STATUS_MARKER + str(self.status)).encode()
        return body


def make_curl(routes: dict[str, bytes], status: int = 200) -> FakeCurl:
    """Build a :class:`FakeCurl` with a fresh call log."""
    return FakeCurl(routes=tuple(routes.items()), calls=[], status=status)


class GraphQLFakeCurl(NamedTuple):
    """A body-aware stand-in for ``github._curl`` for GraphQL calls.

    Every GraphQL request hits the same ``/graphql`` URL, so :class:`FakeCurl`'s
    URL-substring routing can't tell operations apart. This dispatches instead on
    a substring of the GraphQL query/mutation text in the ``-d`` payload (e.g. the
    operation name ``resolveReviewThread``); the longest matching needle wins.
    ``payloads`` records each request's parsed ``{query, variables}`` so mutation
    tests can assert on the exact operation and variables sent. The HTTP-status
    marker is always appended (GraphQL requests are POSTs), so ``gh_graphql`` can
    parse the status just as it does for REST writes.
    """

    responses: tuple[tuple[str, bytes], ...]
    payloads: list[dict]
    status: int

    def __call__(self, args: list[str]) -> bytes:
        payload = json.loads(args[args.index("-d") + 1])
        self.payloads.append(payload)
        query = payload.get("query", "")
        matches = [(needle, body) for needle, body in self.responses if needle in query]
        if not matches:
            raise AssertionError(f"GraphQLFakeCurl: no response matched query {query!r}")
        body = max(matches, key=lambda item: len(item[0]))[1]
        return body + (github._STATUS_MARKER + str(self.status)).encode()


def graphql_route(responses: dict[str, object], status: int = 200) -> GraphQLFakeCurl:
    """Build a :class:`GraphQLFakeCurl`. Keys are operation-name substrings; each
    value is JSON-encoded -- wrap it as ``{"data": {...}}`` (or ``{"errors": [...]}``
    to exercise the error path) yourself."""
    return GraphQLFakeCurl(
        responses=tuple((k, json.dumps(v).encode()) for k, v in responses.items()),
        payloads=[],
        status=status,
    )


class HybridFakeCurl(NamedTuple):
    """A stand-in that answers both GraphQL and REST calls in one test.

    ``list_prs`` reaches for both -- one GraphQL request for the searched
    buckets, plus a REST call per manually-tracked PR -- so exercising it needs a
    transport that can serve either. Dispatches on whether the request carries a
    ``-d`` payload: with one, the needle matches against the GraphQL query text;
    without, against the URL. Longest needle wins on both sides, as in the two
    single-purpose fakes.
    """

    graphql: tuple[tuple[str, bytes], ...]
    rest: tuple[tuple[str, bytes], ...]
    payloads: list[dict]
    calls: list[list[str]]
    status: int

    def __call__(self, args: list[str]) -> bytes:
        self.calls.append(list(args))
        if "-d" in args:
            payload = json.loads(args[args.index("-d") + 1])
            self.payloads.append(payload)
            needle_source, routes = payload.get("query", ""), self.graphql
        else:
            needle_source, routes = args[-1], self.rest
        matches = [(needle, body) for needle, body in routes if needle in needle_source]
        if not matches:
            raise AssertionError(f"HybridFakeCurl: no route matched {needle_source!r}")
        body = max(matches, key=lambda item: len(item[0]))[1]
        if "-X" in args:
            return body + (github._STATUS_MARKER + str(self.status)).encode()
        return body


def hybrid_route(graphql: dict[str, object], rest: dict[str, object], status: int = 200) -> HybridFakeCurl:
    """Build a :class:`HybridFakeCurl`; both mappings are JSON-encoded for you.

    GraphQL values are the full response envelope (wrap them as ``{"data": ...}``);
    REST values are the bare body, as in :func:`json_route`.
    """
    return HybridFakeCurl(
        graphql=tuple((k, json.dumps(v).encode()) for k, v in graphql.items()),
        rest=tuple((k, json.dumps(v).encode()) for k, v in rest.items()),
        payloads=[],
        calls=[],
        status=status,
    )


def pr_node(
    repo: str,
    number: int,
    *,
    author: str = "me",
    head: str = "feature",
    base: str = "main",
    draft: bool = False,
    rollup: str | None = "SUCCESS",
    review_decision: str | None = None,
    latest_reviews: tuple[str, ...] = (),
    mergeable: str = "MERGEABLE",
) -> dict:
    """A GraphQL ``PullRequest`` node shaped like the list query asks for."""
    return {
        "number": number,
        "title": f"pr {number}",
        "isDraft": draft,
        "createdAt": "2024-01-01T00:00:00Z",
        "updatedAt": "2024-01-02T00:00:00Z",
        "url": f"https://github.com/{repo}/pull/{number}",
        "headRefName": head,
        "baseRefName": base,
        "additions": 10,
        "deletions": 2,
        "changedFiles": 3,
        "reviewDecision": review_decision,
        "mergeable": mergeable,
        "author": {"login": author},
        "repository": {"nameWithOwner": repo},
        "comments": {"totalCount": 4},
        "latestReviews": {"nodes": [{"state": state} for state in latest_reviews]},
        "commits": {"nodes": [{"commit": {"statusCheckRollup": {"state": rollup} if rollup else None}}]},
    }


def json_route(routes: dict[str, object], status: int = 200) -> FakeCurl:
    """Like :func:`make_curl` but each route value is JSON-encoded for you."""
    return make_curl(
        {k: json.dumps(v).encode() for k, v in routes.items()}, status=status
    )


def parse_write_call(call: list[str]) -> dict:
    """Pull the HTTP method, URL, and decoded JSON payload out of a recorded
    ``gh_request`` argument list (the ones containing ``-X``)."""
    method = call[call.index("-X") + 1]
    url = call[-1]
    payload = None
    if "-d" in call:
        payload = json.loads(call[call.index("-d") + 1])
    return {"method": method, "url": url, "payload": payload}


def write_tree(root: Path, files: dict[str, str]) -> RepoTree:
    """Materialize ``files`` (relative path -> text) under ``root`` and wrap it
    as a :class:`RepoTree`, the shape the tree/usages/pyintel functions expect."""
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return RepoTree(repo="octocat/hello", sha="0" * 40, root=root)


def make_tarball_bytes(top_dir: str, files: dict[str, str]) -> bytes:
    """A gzip tarball whose entries all sit under ``top_dir`` -- the shape
    GitHub's tarball endpoint returns (a single top-level commit directory)."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for rel, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name=f"{top_dir}/{rel}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def make_evil_tarball_bytes() -> bytes:
    """A tarball with a path-traversal member, to exercise the extraction guard."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        data = b"pwned"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def seed_repo_cache(repo: str, sha: str, files: dict[str, str]) -> Path:
    """Pre-populate the on-disk repo cache (under the cwd) so ``ensure_repo_tree``
    treats the tree as already fetched and never calls the network. Returns the
    extracted source root. Call after ``chdir`` into the test's working dir."""
    dest = github.REPO_CACHE / github.repo_slug(repo) / sha
    root = dest / f"{repo.split('/')[-1]}-{sha[:7]}"
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    (dest / ".extracted").write_text(sha)
    return root


def join_cache_eviction(timeout: float = 30.0) -> None:
    """Wait for any repo-cache eviction sweep to finish.

    ``ensure_repo_tree`` hands its sweep to a background thread so the person
    waiting for a diff is not also waiting for disk housekeeping, which leaves a
    test two ways to go wrong: assert on the cache before the sweep has run, or
    let the sweep outlive the test. The thread is registered before ``start()``
    returns, so a test that calls this after the fetch is waiting on a sweep that
    has demonstrably been scheduled -- no polling, no sleep.

    Every test that reaches ``ensure_repo_tree`` on a cache miss should call this
    before it ends: the cache path is relative to the cwd, so a sweep still
    running after the test's ``chdir`` unwinds would be reading someone else's
    directory.
    """
    for thread in threading.enumerate():
        if thread.name == github._EVICTION_THREAD_NAME:
            thread.join(timeout)
            assert not thread.is_alive(), f"eviction sweep still running after {timeout}s"


def seed_prepared_state(
    tree: RepoTree,
    roots: list[str],
    package_manager: str = "pnpm",
    notes: str = "used pnpm; engine-strict fallback",
    python_venv: bool = False,
) -> None:
    """Fake a completed rich-types install on ``tree`` without running the agent.

    Writes a ready ``.pr-review-prep`` sidecar (status + agent result + a
    typescript@5 stand-in) plus a ``node_modules`` under each project root, so the
    tree looks exactly like one the prepare agent finished -- enough for
    ``prepare._publish`` to capture and for reuse/auto-enable to materialize. When
    ``python_venv`` is set, also seeds a stand-in venv at ``.pr-review-prep/venv``
    (a ``bin/python`` stub) and records ``python_venv`` in the status/result.
    """
    venv_rel = f"{prepare.PREP_DIRNAME}/venv" if python_venv else None
    status = {
        "state": "ready",
        "package_manager": package_manager,
        "roots": roots,
        "typescript_dir": prepare.PREP_DIRNAME,
        "python_venv": venv_rel,
    }
    prepare._write_status(tree, status)
    prepare._agent_result_path(tree).write_text(
        json.dumps(
            {
                "package_manager": package_manager,
                "roots": roots,
                "notes": notes,
                "python_venv": venv_rel,
            }
        )
    )
    ts = tree.root / prepare.PREP_DIRNAME / "node_modules" / "typescript"
    ts.mkdir(parents=True)
    (ts / "package.json").write_text('{"name":"typescript","version":"5.4.0"}')
    (tree.root / prepare.PREP_DIRNAME / "package.json").write_text(
        '{"dependencies":{"typescript":"5"}}'
    )
    for root in roots:
        pkg = tree.root / root / "node_modules" / "left-pad"
        pkg.mkdir(parents=True)
        (pkg / "index.js").write_text("module.exports = 1;\n")
    if python_venv:
        venv_bin = tree.root / prepare.PREP_DIRNAME / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        (venv_bin / "python").write_text("#!/bin/sh\n")  # stand-in interpreter
