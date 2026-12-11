"""A cleaner interface for reviewing your GitHub pull requests.

A code-aware PR review tool: it lists the viewer's open PRs with their status,
and for each PR fetches the full repo source at the PR commit so the diff renders
in full-file context inside a real editor and the user can open any file in the
repo for context -- without cloning anything by hand.

Services run from /home/user/workspace (the repo root). Runtime state (the cached repo
source trees) lives under ``data/.apps/pr-review/`` via cwd-relative paths.

This is a synchronous Flask app served by the threaded Werkzeug server. The
system_interface proxy at ``/service/pr-review/`` rewrites absolute paths in
served HTML and installs a scoped service worker that prepends the prefix to the
page's own fetches, so the app serves at ``/`` and its frontend uses
*relative* fetch URLs (no leading slash) to stay behind the proxy.
"""

import mimetypes
import os
import re
from pathlib import Path

import paseo_relay
from app_manifest.registry import SHELL_APP_CONTRACT_PATH, SHELL_CONTEXT_MENU_PATH
from flask import Flask, Response, jsonify, request, send_file
from werkzeug.serving import run_simple

from pr_review import (
    ask,
    carry,
    cintel,
    clangintel,
    drafts,
    feed,
    github,
    jsintel,
    marks,
    models,
    paseo,
    prepare,
    pyintel,
    slack,
    tsintel,
)

app = Flask("pr_review", static_folder=None)


# The shell module paths are relative to the repo root, which is the cwd under
# supervisord but not under a test run from this app's directory; anchoring them on
# this file serves them from any cwd.
_REPO_ROOT = Path(__file__).resolve().parents[5]


@app.get("/_static/<basename>")
def shell_module(basename: str) -> Response:
    relative = {
        "app_contract.js": SHELL_APP_CONTRACT_PATH,
        "context_menu.js": SHELL_CONTEXT_MENU_PATH,
    }.get(basename)
    path = None if relative is None else _REPO_ROOT / relative
    if path is None or not path.is_file():
        return Response("Not found", status=404)
    return send_file(path.absolute(), mimetype="text/javascript")

_ASSETS = Path(__file__).parent / "assets"


@app.route("/")
def index() -> Response:
    return Response((_ASSETS / "index.html").read_text(), mimetype="text/html")


@app.route("/app.js")
def app_js() -> Response:
    return Response((_ASSETS / "app.js").read_text(), mimetype="application/javascript")


@app.route("/app.css")
def app_css() -> Response:
    return Response((_ASSETS / "app.css").read_text(), mimetype="text/css")


# Third-party browser libraries bundled with the app (markdown rendering + HTML sanitizing),
# served from here rather than a CDN so comment rendering never depends on one.
_VENDORED_JS = ("marked.min.js", "purify.min.js")


@app.route("/vendor/<name>")
def vendored_js(name: str) -> Response:
    if name not in _VENDORED_JS:
        return Response("not found", status=404)
    return Response((_ASSETS / name).read_text(), mimetype="application/javascript")


@app.route("/health")
def health() -> Response:
    return Response('{"status": "ok"}', mimetype="application/json")


def _err(message: str, status: int = 502) -> Response:
    response = jsonify({"error": message})
    response.status_code = status
    return response


@app.route("/api/prs")
def api_prs() -> Response:
    try:
        # Fetched fresh, and kept as the answer the work list reads too (feed.py).
        payload = feed.fresh_list()
    except github.GitHubError as exc:
        return _err(str(exc))
    # Whether each PR has been shared in the review channel yet is a Slack read,
    # not a GitHub one, so it is folded in here rather than inside ``list_prs``.
    # It never raises -- an unreachable Slack just leaves the badge off.
    payload = slack.annotate_list(payload, slack.shares())
    # The viewer's own "code reviewed" / "tested" marks, which place each PR in
    # its section on the page. Keyed ``owner/name#number``.
    payload["marks"] = marks.load_all()
    # Marks left stale only by a merge from the base branch move forward in the background.
    carry.carry_soon(payload)
    return jsonify(payload)


@app.route("/api/feed")
def api_feed() -> Response:
    """Your open PRs and those merged since ``?merged_since=YYYY-MM-DD``, for the
    work list: the same list, Slack shares and marks this page shows. ``?fresh=1``
    fetches all of it now rather than reusing an answer up to a few minutes old."""
    since = request.args.get("merged_since", "")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
        return _err("merged_since must be a date, YYYY-MM-DD", status=400)
    try:
        payload = feed.feed(since, fresh=request.args.get("fresh") == "1")
    except github.GitHubError as exc:
        return _err(str(exc))
    payload["marks"] = marks.load_all()
    carry.carry_soon(payload)
    return jsonify(payload)


@app.route("/api/feed/pr-states", methods=["POST"])
def api_feed_pr_states() -> Response:
    """``{"prs": ["owner/name#n", ...]}`` -> each PR's ``{state, mergedAt, title, url}``.

    With ``"post_merge": true``, each also carries ``post_merge``: what others wrote on it
    after it merged (``github.post_merge_feedback``)."""
    body = request.get_json(silent=True) or {}
    keys = []
    for k in body.get("prs") or []:
        m = re.fullmatch(r"([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)#(\d+)", k if isinstance(k, str) else "")
        if not m:
            return _err(f"not a PR: {k!r}", status=400)
        keys.append((m.group(1), int(m.group(2))))
    try:
        return jsonify(github.pr_states(keys, post_merge=body.get("post_merge") is True))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/mark", methods=["POST"])
def api_set_mark(owner: str, repo: str, number: int) -> Response:
    """Set or clear one of the viewer's own marks on a PR.

    ``{"kind": "reviewed" | "tested", "sha": <head commit> | null}`` -- the sha is
    the commit the mark is for, and ``null`` clears the mark.
    """
    payload = request.get_json(silent=True) or {}
    kind = payload.get("kind")
    if kind not in marks.MARK_KINDS:
        return _err("kind must be 'reviewed' or 'tested'", status=400)
    sha = payload.get("sha")
    if sha is not None and (not isinstance(sha, str) or not sha):
        return _err("sha must be a commit sha, or null to clear the mark", status=400)
    return jsonify(marks.set_mark(f"{owner}/{repo}", number, kind, sha))


@app.route("/api/pr/<owner>/<repo>/<int:number>/back-to-work", methods=["POST"])
def api_back_to_work(owner: str, repo: str, number: int) -> Response:
    """Take a PR back out of review, or undo that: ``{"on": true | false}``.

    Answers with the PR's marks and the post that has it in review now (``null``
    once taken out, until it is posted again). The work list calls this too.
    """
    on = (request.get_json(silent=True) or {}).get("on")
    if not isinstance(on, bool):
        return _err("on must be true or false", status=400)
    entry = marks.set_back_to_work(f"{owner}/{repo}", number, on)
    status = slack.annotate_status({"repo": f"{owner}/{repo}", "number": number}, slack.shares())
    return jsonify({"marks": entry, "slack_share": status["slack_share"], "slack_known": status["slack_known"]})


@app.route("/api/pr/<owner>/<repo>/<int:number>/since")
def api_changed_since(owner: str, repo: str, number: int) -> Response:
    """The PR's changed files that differ between an earlier head commit
    (``from``) and the current one (``head_sha``) -- "changes since you looked"."""
    full = f"{owner}/{repo}"
    old_sha = request.args.get("from", "")
    head_sha = request.args.get("head_sha", "")
    head_repo = request.args.get("head_repo") or full
    base_sha = request.args.get("base_sha", "")
    # The PR's current fork point; with the earlier one it says what the base
    # branch changed in between, which is kept out of the diff.
    new_base = request.args.get("merge_base_sha") or None
    # Leave the base branch's changes in: a straight diff of the two heads.
    with_base = request.args.get("with_base") == "1"
    if not old_sha or not head_sha or not base_sha:
        return _err("from, head_sha and base_sha are required", status=400)
    try:
        old_tree, new_tree, files, (earlier, old_base) = github.gather(
            lambda: github.ensure_repo_tree(head_repo, old_sha),
            lambda: github.ensure_repo_tree(head_repo, head_sha),
            lambda: github.list_changed_files(full, number),
            # What the PR changed back then, for files it has stopped touching.
            lambda: github.files_changed_at(full, base_sha, old_sha, head_repo),
        )
        changed = github.changed_between(
            full, old_tree, new_tree, files, earlier, old_base, new_base, with_base=with_base
        )
    except github.GitHubError as exc:
        return _err(f"couldn't fetch the earlier version of this PR: {exc}")
    return jsonify({"from": old_sha, "old_base": old_base, "files": changed})


@app.route("/api/agent-models")
def api_agent_models() -> Response:
    """The models an agent here can run on: the chat app's picker (see models.py)."""
    return jsonify(models.agent_models())


@app.route("/api/paseo")
def api_paseo() -> Response:
    # Which branches have a coding agent running on them, live from the laptop's
    # Paseo daemon over its relay (cached; see paseo.py). Its own route rather than part of /api/prs: the page polls it on a
    # short cycle, and it must never slow or fail the PR list. Never raises.
    return jsonify(paseo.snapshot())


@app.route("/api/paseo/agent-options")
def api_paseo_agent_options() -> Response:
    """The models, effort levels and permission modes an agent can start with, and the last pick. Never fails."""
    return jsonify(paseo.agent_options())


@app.route("/api/fix-base")
def api_fix_base() -> Response:
    """Which base a conflict fix should merge in: ``base``, or the default branch once
    ``base`` has itself been merged (a stacked PR whose parent landed)."""
    repo = request.args.get("repo", "")
    base = request.args.get("base", "")
    if not repo or not base:
        return _err("repo and base required", status=400)
    try:
        state = github.base_branch_state(repo, base)
    except github.GitHubError as exc:
        return _err(str(exc))
    suggested = state["default_branch"] if state["merged_pr"] else base
    return jsonify({**state, "base": base, "suggested": suggested})


@app.route("/api/paseo/fix-conflicts", methods=["POST"])
def api_paseo_fix_conflicts() -> Response:
    """Start an agent in the PR's Paseo workspace that merges its base branch in.

    Body: ``workspace_id`` (the Paseo workspace on the PR's branch; left out, the
    PR gets a new workspace, made as work-list makes one), ``repo``,
    ``number``, ``head`` and ``base`` (the PR's branches), and optional
    ``settings`` (``model`` / ``thinkingOptionId`` / ``modeId``), which are
    remembered as the next default.
    """
    payload = request.get_json(silent=True) or {}
    # With no workspace_id, the PR is checked out in a new workspace first.
    new_workspace = not str(payload.get("workspace_id") or "").strip()
    keys = ("repo", "head", "base") if new_workspace else ("workspace_id", "repo", "head", "base")
    fields = {k: str(payload.get(k) or "").strip() for k in keys}
    missing = [k for k, v in fields.items() if not v]
    if missing:
        return _err(f"{', '.join(missing)} required", status=400)
    try:
        number = int(payload.get("number", ""))
    except (TypeError, ValueError):
        return _err("number must be an integer", status=400)
    settings = paseo_relay.save_choice(paseo.choice_path(), payload.get("settings"))
    try:
        if new_workspace:
            started = paseo.start_conflict_fix_in_new_workspace(
                fields["repo"], number, fields["head"], fields["base"], settings
            )
        else:
            started = paseo.start_conflict_fix(
                fields["workspace_id"], fields["repo"], number, fields["head"], fields["base"], settings
            )
    except paseo_relay.RelayError as exc:
        return _err(f"couldn't start the agent in Paseo: {exc}")
    return jsonify(started)


@app.route("/api/paseo/address-comments", methods=["POST"])
def api_paseo_address_comments() -> Response:
    """Start an agent in a Paseo workspace that works through the review comments on its PRs.

    Body: ``workspace_id``, ``prs`` (``[{repo, number, head}]``, the workspace's PRs with
    unresolved comments; the agent is asked to review the comments on each) and optional
    ``settings``, remembered as the next default. The work list calls this too.
    """
    payload = request.get_json(silent=True) or {}
    workspace_id = str(payload.get("workspace_id") or "").strip()
    if not workspace_id:
        return _err("workspace_id required", status=400)
    prs = []
    for p in payload.get("prs") or []:
        try:
            prs.append({"repo": str(p["repo"]).strip(), "number": int(p["number"]), "head": str(p.get("head") or "").strip()})
        except (KeyError, TypeError, ValueError):
            return _err("each PR needs a repo and a number", status=400)
    if not prs or not all(p["repo"] for p in prs):
        return _err("pick at least one PR", status=400)
    settings = paseo_relay.save_choice(paseo.choice_path(), payload.get("settings"))
    try:
        started = paseo.start_comment_review(workspace_id, prs, settings)
    except paseo_relay.RelayError as exc:
        return _err(f"couldn't start the agent in Paseo: {exc}")
    return jsonify(started)


@app.route("/api/tracked", methods=["POST"])
def api_add_tracked() -> Response:
    """Start manually tracking a PR by ``repo`` (owner/name) + ``number``."""
    payload = request.get_json(silent=True) or {}
    repo = (payload.get("repo") or "").strip()
    if not repo:
        return _err("repo is required", status=400)
    try:
        number = int(payload.get("number", ""))
    except (TypeError, ValueError):
        return _err("number must be an integer", status=400)
    try:
        return jsonify(github.add_tracked(repo, number))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/tracked/remove", methods=["POST"])
def api_remove_tracked() -> Response:
    """Stop manually tracking a PR."""
    payload = request.get_json(silent=True) or {}
    repo = (payload.get("repo") or "").strip()
    if not repo:
        return _err("repo is required", status=400)
    try:
        number = int(payload.get("number", ""))
    except (TypeError, ValueError):
        return _err("number must be an integer", status=400)
    return jsonify({"tracked": github.remove_tracked(repo, number)})


@app.route("/api/stack/parents", methods=["POST"])
def api_stack_parents() -> Response:
    """For each ``{repo, branch}`` asked about, the open PR whose head is that
    branch (or ``null``), as ``{"parents": [{repo, branch, pr}, ...]}``.

    The dashboard calls this to walk down a stack: a PR whose base is another
    PR's head is stacked on it, and that lower PR is often not on the viewer's
    own dashboard. A whole round of the walk is asked at once -- hence a POST
    body rather than the branch in the path, since a round carries many branch
    names and branch names contain slashes.
    """
    payload = request.get_json(silent=True) or {}
    wanted = payload.get("wanted")
    if not isinstance(wanted, list):
        return _err("wanted must be a list of {repo, branch}", status=400)
    if len(wanted) > 50:
        return _err("too many branches in one request (50 max)", status=400)
    cleaned = []
    for entry in wanted:
        if not isinstance(entry, dict) or not isinstance(entry.get("repo"), str) or not isinstance(entry.get("branch"), str):
            return _err("each entry needs a repo and a branch", status=400)
        cleaned.append({"repo": entry["repo"], "branch": entry["branch"]})
    try:
        # No separate viewer lookup: the walk's own request carries it, which
        # matters here because this route is called once per level of a stack.
        parents = github.find_open_prs_by_heads(cleaned)
    except github.GitHubError as exc:
        return _err(str(exc))
    # A PR pulled in as stack context can be one of mine that I have already
    # shared, so it earns the same badge as a row from my own buckets.
    slack.annotate_rows(
        [entry["pr"] for entry in parents if isinstance(entry.get("pr"), dict)],
        slack.shares(),
    )
    return jsonify({"parents": parents})


@app.route("/api/pr/<owner>/<repo>/<int:number>/status")
def api_pr_status(owner: str, repo: str, number: int) -> Response:
    """Status signals only (CI, review, conflicts, diffstat) -- no source fetch.

    Used to lazily enrich list rows without downloading every repo.
    """
    try:
        status = github.enrich_status(f"{owner}/{repo}", number)
    except github.GitHubError as exc:
        return _err(str(exc))
    return jsonify(slack.annotate_status(status, slack.shares()))


@app.route("/api/pr/<owner>/<repo>/<int:number>")
def api_pr(owner: str, repo: str, number: int) -> Response:
    full = f"{owner}/{repo}"
    try:
        # Someone is watching a spinner until all of this is done, so anything
        # that does not depend on anything else runs alongside it. Only the sha
        # is a real dependency: the changed-file list needs nothing, and the
        # merge base and the source tree each need only what the status carries.
        status, files = github.gather(
            lambda: github.enrich_status(full, number),
            lambda: github.list_changed_files(full, number),
        )
        # Diff each file against the PR's fork point (merge base), the way GitHub
        # does -- not the base branch's current tip, which would fold in unrelated
        # changes that landed on the base since the PR forked. Fall back to the
        # base tip if the merge base can't be resolved. Fetching the source tree
        # for the head commit is the long pole, so the merge base rides with it.
        merge_base, tree = github.gather(
            lambda: github.get_merge_base(
                full, status["base_sha"], status["head_sha"], status["head_repo"]
            ),
            # Warming the source-tree cache is also what makes later file reads
            # cheap for this PR.
            lambda: github.ensure_repo_tree(status["head_repo"], status["head_sha"]),
        )
        status["merge_base_sha"] = merge_base or status["base_sha"]
        slack.annotate_status(status, slack.shares())
        # Opening the PR is what "since you last looked" measures from, so the
        # head it was opened at is recorded before anything is shown.
        status["marks"] = marks.record_visit(full, number, status["head_sha"])
        # Silently turn on rich types if a matching prep can be reused with no
        # install agent (a no-op otherwise).
        prepare.auto_enable(tree)
        return jsonify({"pr": status, "files": files})
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/conversation")
def api_conversation(owner: str, repo: str, number: int) -> Response:
    try:
        return jsonify(github.get_conversation(f"{owner}/{repo}", number))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo-image")
def api_repo_image() -> Response:
    """A repo file a PR body shows as an image, read with the user's GitHub access (private repos)."""
    url = request.args.get("url", "")
    try:
        data = github.repo_file_image(url)
    except github.GitHubError as exc:
        return _err(str(exc))
    if data is None:
        return Response("not found", status=404)
    mimetype = mimetypes.guess_type(url.split("?")[0])[0] or "application/octet-stream"
    response = Response(data, mimetype=mimetype if mimetype.startswith("image/") else "application/octet-stream")
    # The file is whatever the repo holds: never let it run as a page on this origin (an SVG can).
    response.headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; sandbox"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "private, max-age=86400"
    return response


@app.route("/api/pr/<owner>/<repo>/<int:number>/comment", methods=["POST"])
def api_add_comment(owner: str, repo: str, number: int) -> Response:
    body = (request.get_json(silent=True) or {}).get("body", "").strip()
    if not body:
        return _err("comment body is required", status=400)
    try:
        return jsonify(github.add_issue_comment(f"{owner}/{repo}", number, body))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/edit", methods=["POST"])
def api_edit_pr(owner: str, repo: str, number: int) -> Response:
    payload = request.get_json(silent=True) or {}
    fields = {k: payload[k] for k in ("title", "body") if k in payload}
    if not fields:
        return _err("expected title and/or body", status=400)
    try:
        return jsonify(github.update_pr(f"{owner}/{repo}", number, fields))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/state", methods=["POST"])
def api_set_state(owner: str, repo: str, number: int) -> Response:
    """Close or reopen a PR."""
    state = (request.get_json(silent=True) or {}).get("state", "")
    if state not in ("open", "closed"):
        return _err("state must be 'open' or 'closed'", status=400)
    try:
        return jsonify(github.set_pr_state(f"{owner}/{repo}", number, state))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/base", methods=["POST"])
def api_set_base(owner: str, repo: str, number: int) -> Response:
    """Point a PR at another base branch: a stacked PR whose parent merged goes where it went."""
    base = str((request.get_json(silent=True) or {}).get("base") or "").strip()
    if not base:
        return _err("base required", status=400)
    try:
        return jsonify(github.set_pr_base(f"{owner}/{repo}", number, base))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/merge", methods=["POST"])
def api_merge(owner: str, repo: str, number: int) -> Response:
    """Merge a PR with the given method (merge / squash / rebase)."""
    method = (request.get_json(silent=True) or {}).get("method", "merge")
    if method not in ("merge", "squash", "rebase"):
        return _err("method must be 'merge', 'squash', or 'rebase'", status=400)
    try:
        return jsonify(github.merge_pr(f"{owner}/{repo}", number, method))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/thread/resolve", methods=["POST"])
def api_resolve_thread(owner: str, repo: str, number: int) -> Response:
    """Mark a review-comment thread resolved (GraphQL)."""
    thread_id = (request.get_json(silent=True) or {}).get("thread_id", "")
    if not thread_id:
        return _err("thread_id is required", status=400)
    try:
        return jsonify(github.resolve_review_thread(thread_id))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/thread/unresolve", methods=["POST"])
def api_unresolve_thread(owner: str, repo: str, number: int) -> Response:
    """Reopen a resolved review-comment thread (GraphQL)."""
    thread_id = (request.get_json(silent=True) or {}).get("thread_id", "")
    if not thread_id:
        return _err("thread_id is required", status=400)
    try:
        return jsonify(github.unresolve_review_thread(thread_id))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/draft", methods=["POST"])
def api_set_draft(owner: str, repo: str, number: int) -> Response:
    """Flip a PR between draft and ready-for-review (GraphQL).

    ``draft: true`` converts to draft, ``draft: false`` marks ready. The PR's
    GraphQL node id is resolved server-side, so the client never sends it.
    """
    payload = request.get_json(silent=True) or {}
    if "draft" not in payload:
        return _err("draft (true or false) is required", status=400)
    is_draft = bool(payload["draft"])
    full = f"{owner}/{repo}"
    try:
        node_id = github.get_pr_node_id(full, number)
        result = github.convert_pr_to_draft(node_id) if is_draft else github.mark_pr_ready(node_id)
        return jsonify(result)
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/drafts")
def api_get_drafts(owner: str, repo: str, number: int) -> Response:
    """The review comments written on this PR but not yet submitted."""
    return jsonify({"comments": drafts.load(f"{owner}/{repo}", number)})


@app.route("/api/pr/<owner>/<repo>/<int:number>/drafts", methods=["POST"])
def api_save_drafts(owner: str, repo: str, number: int) -> Response:
    """Replace this PR's unsubmitted review comments (``{"comments": [...]}``); an empty list clears them."""
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify({"comments": drafts.save(f"{owner}/{repo}", number, payload.get("comments"))})
    except drafts.DraftError as exc:
        return _err(str(exc), status=400)


@app.route("/api/pr/<owner>/<repo>/<int:number>/review", methods=["POST"])
def api_create_review(owner: str, repo: str, number: int) -> Response:
    payload = request.get_json(silent=True) or {}
    commit_id = payload.get("commit_id", "")
    body = (payload.get("body") or "").strip()
    event = payload.get("event", "COMMENT")
    comments = payload.get("comments", [])
    if not commit_id:
        return _err("commit_id is required", status=400)
    if not comments and not body:
        return _err("a review needs a body or at least one comment", status=400)
    try:
        return jsonify(github.create_review(f"{owner}/{repo}", number, commit_id, body, event, comments))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/questions")
def api_list_questions(owner: str, repo: str, number: int) -> Response:
    """Every saved "ask an agent" question for a PR (to restore them in the diff)."""
    return jsonify({"questions": ask.list_questions(f"{owner}/{repo}", number)})


@app.route("/api/pr/<owner>/<repo>/<int:number>/ask", methods=["POST"])
def api_ask(owner: str, repo: str, number: int) -> Response:
    """Launch a read-only local agent to investigate a question about a diff line."""
    full = f"{owner}/{repo}"
    payload = request.get_json(silent=True) or {}
    path = (payload.get("path") or "").strip()
    question = (payload.get("question") or "").strip()
    head_repo = payload.get("head_repo") or full
    head_sha = payload.get("head_sha") or ""
    side = payload.get("side") or "RIGHT"
    model = payload.get("model")
    try:
        line = int(payload.get("line", 0))
    except (TypeError, ValueError):
        return _err("line must be an integer", status=400)
    if not path or not question:
        return _err("path and question are required", status=400)
    if not head_sha:
        return _err("head_sha is required", status=400)
    if side not in ("LEFT", "RIGHT"):
        return _err("side must be 'LEFT' or 'RIGHT'", status=400)
    try:
        tree = github.ensure_repo_tree(head_repo, head_sha)
        # ASK_LAUNCHER lets tests inject a fake launcher; None -> real agent.
        launcher = app.config.get("ASK_LAUNCHER")
        return jsonify(ask.create_question(
            tree, full, number, path=path, line=line, side=side,
            question=question, model=model, launcher=launcher,
        ))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/pr/<owner>/<repo>/<int:number>/questions/<qid>")
def api_question_status(owner: str, repo: str, number: int, qid: str) -> Response:
    """One question's current state + streamed investigation log (for polling)."""
    result = ask.question_status(f"{owner}/{repo}", number, qid)
    if result is None:
        return _err("question not found", status=404)
    return jsonify(result)


@app.route("/api/pr/<owner>/<repo>/<int:number>/questions/<qid>/delete", methods=["POST"])
def api_delete_question(owner: str, repo: str, number: int, qid: str) -> Response:
    """Remove a saved question (its record and log)."""
    return jsonify(ask.delete_question(f"{owner}/{repo}", number, qid))


@app.route("/api/pr/<owner>/<repo>/<int:number>/file")
def api_pr_file(owner: str, repo: str, number: int) -> Response:
    """Base + head content of one changed file, for the diff editor."""
    full = f"{owner}/{repo}"
    path = request.args.get("path", "")
    head_repo = request.args.get("head_repo", full)
    head_sha = request.args.get("head_sha", "")
    base_sha = request.args.get("base_sha", "")
    status = request.args.get("status", "modified")
    previous = request.args.get("previous_path") or path
    # "Changes since you looked": the left side is the PR's own earlier head
    # commit, read from its cached tree rather than from the base branch.
    since_sha = request.args.get("since_sha", "")
    if not path or not head_sha:
        return _err("path and head_sha are required", status=400)
    try:
        tree = github.ensure_repo_tree(head_repo, head_sha)
        head_content = "" if status == "removed" else (github.read_tree_file(tree, path) or "")
        base_content = ""
        if since_sha:
            if status != "added":
                old_tree = github.ensure_repo_tree(head_repo, since_sha)
                base_content = github.since_base_text(
                    full, old_tree, previous,
                    request.args.get("since_base") or None, request.args.get("merge_base_sha") or None,
                    with_base=request.args.get("with_base") == "1",
                    base_branch_path=request.args.get("base_branch_path") or None,
                )[0] or ""
        elif status not in ("added",) and base_sha:
            base_content = github.get_file_at_ref(full, previous, base_sha) or ""
        return jsonify({
            "path": path,
            "base": base_content,
            "head": head_content,
            "binary": head_content == "" and status not in ("removed", "added"),
        })
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/tree")
def api_repo_tree(owner: str, repo: str, sha: str) -> Response:
    """Every file path in the repo at ``sha`` -- powers open-any-file."""
    full = f"{owner}/{repo}"
    try:
        tree = github.ensure_repo_tree(full, sha)
        return jsonify({"files": github.list_tree_files(tree)})
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/usages")
def api_repo_usages(owner: str, repo: str, sha: str) -> Response:
    """Find-usages / go-to-definition for a symbol across the cached repo."""
    full = f"{owner}/{repo}"
    name = request.args.get("name", "")
    if not name:
        return _err("name is required", status=400)
    try:
        tree = github.ensure_repo_tree(full, sha)
        return jsonify(github.find_usages(tree, name))
    except github.GitHubError as exc:
        return _err(str(exc), status=400)


@app.route("/api/repo/<owner>/<repo>/<sha>/pyhover")
def api_pyhover(owner: str, repo: str, sha: str) -> Response:
    """Type-aware hover for a Python symbol (Jedi)."""
    full = f"{owner}/{repo}"
    path = request.args.get("path", "")
    try:
        line = int(request.args.get("line", "0"))
        col = int(request.args.get("col", "0"))
    except ValueError:
        return _err("line and col must be integers", status=400)
    if not path:
        return _err("path is required", status=400)
    try:
        tree = github.ensure_repo_tree(full, sha)
        result = pyintel.hover(tree, path, line, col)
        return jsonify(result or {"contents": ""})
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/pydef")
def api_pydef(owner: str, repo: str, sha: str) -> Response:
    """Go-to-definition for a Python symbol (Jedi)."""
    full = f"{owner}/{repo}"
    path = request.args.get("path", "")
    try:
        line = int(request.args.get("line", "0"))
        col = int(request.args.get("col", "0"))
    except ValueError:
        return _err("line and col must be integers", status=400)
    if not path:
        return _err("path is required", status=400)
    try:
        tree = github.ensure_repo_tree(full, sha)
        result = pyintel.definition(tree, path, line, col)
        return jsonify(result or {"found": False})
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/jshover")
def api_jshover(owner: str, repo: str, sha: str) -> Response:
    """Declaration-aware hover for a JavaScript/TypeScript symbol (tree-sitter)."""
    full = f"{owner}/{repo}"
    path = request.args.get("path", "")
    try:
        line = int(request.args.get("line", "0"))
        col = int(request.args.get("col", "0"))
    except ValueError:
        return _err("line and col must be integers", status=400)
    if not path:
        return _err("path is required", status=400)
    try:
        tree = github.ensure_repo_tree(full, sha)
        # Rich types (tsserver) for prepared repos, tree-sitter otherwise or as a
        # fallback when the language service has nothing / errors. auto_enable turns
        # rich types on for free if a reusable prep matches (no agent needed).
        ready = prepare.auto_enable(tree).get("state") == "ready"
        result = tsintel.hover(tree, path, line, col) if ready else None
        result = result or jsintel.hover(tree, path, line, col)
        return jsonify(result or {"contents": ""})
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/jsdef")
def api_jsdef(owner: str, repo: str, sha: str) -> Response:
    """Go-to-definition for a JavaScript/TypeScript symbol (tree-sitter)."""
    full = f"{owner}/{repo}"
    path = request.args.get("path", "")
    try:
        line = int(request.args.get("line", "0"))
        col = int(request.args.get("col", "0"))
    except ValueError:
        return _err("line and col must be integers", status=400)
    if not path:
        return _err("path is required", status=400)
    try:
        tree = github.ensure_repo_tree(full, sha)
        ready = prepare.auto_enable(tree).get("state") == "ready"
        result = tsintel.definition(tree, path, line, col) if ready else None
        result = result or jsintel.definition(tree, path, line, col)
        return jsonify(result or {"found": False})
    except github.GitHubError as exc:
        return _err(str(exc))


def _intel_position() -> tuple[str, int, int] | Response:
    path = request.args.get("path", "")
    try:
        line = int(request.args.get("line", "0"))
        col = int(request.args.get("col", "0"))
    except ValueError:
        return _err("line and col must be integers", status=400)
    if not path:
        return _err("path is required", status=400)
    return path, line, col


@app.route("/api/repo/<owner>/<repo>/<sha>/chover")
def api_chover(owner: str, repo: str, sha: str) -> Response:
    """Hover for a C/C++ symbol: clangd for a prepared repo, tree-sitter otherwise."""
    position = _intel_position()
    if isinstance(position, Response):
        return position
    path, line, col = position
    try:
        tree = github.ensure_repo_tree(f"{owner}/{repo}", sha)
        ready = prepare.auto_enable(tree).get("state") == "ready"
        result = clangintel.hover(tree, path, line, col) if ready else None
        result = result or cintel.hover(tree, path, line, col)
        return jsonify(result or {"contents": ""})
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/cdef")
def api_cdef(owner: str, repo: str, sha: str) -> Response:
    """Go-to-definition for a C/C++ symbol: clangd for a prepared repo, tree-sitter otherwise."""
    position = _intel_position()
    if isinstance(position, Response):
        return position
    path, line, col = position
    try:
        tree = github.ensure_repo_tree(f"{owner}/{repo}", sha)
        ready = prepare.auto_enable(tree).get("state") == "ready"
        result = clangintel.definition(tree, path, line, col) if ready else None
        result = result or cintel.definition(tree, path, line, col)
        return jsonify(result or {"found": False})
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/prepare", methods=["POST"])
def api_prepare(owner: str, repo: str, sha: str) -> Response:
    """Opt-in: launch the agent that installs deps + sets up rich (tsserver) types."""
    full = f"{owner}/{repo}"
    payload = request.get_json(silent=True) or {}
    force = bool(payload.get("force"))
    model = payload.get("model")
    try:
        tree = github.ensure_repo_tree(full, sha)
        # PREPARE_LAUNCHER lets tests inject a fake launcher; None -> real agent.
        launcher = app.config.get("PREPARE_LAUNCHER")
        if force:
            # A rebuild writes a new compilation database; a clangd still
            # running on the old one would keep answering from it.
            clangintel.forget(tree)
        return jsonify(prepare.start_prepare(tree, launcher=launcher, force=force, model=model))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/prepare/status")
def api_prepare_status(owner: str, repo: str, sha: str) -> Response:
    """Current rich-types preparation state for a repo tree, with a log tail."""
    full = f"{owner}/{repo}"
    try:
        tree = github.ensure_repo_tree(full, sha)
        # Reuse a matching prep with no agent if one exists, so the pill shows
        # "rich" without the user clicking Enable.
        status = prepare.auto_enable(tree)
        status["log_tail"] = prepare.log_tail(tree)
        return jsonify(status)
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/prepare/clear", methods=["POST"])
def api_prepare_clear(owner: str, repo: str, sha: str) -> Response:
    """Drop prepared state + installed node_modules / clangd index for a repo tree (reclaim disk)."""
    full = f"{owner}/{repo}"
    try:
        tree = github.ensure_repo_tree(full, sha)
        clangintel.forget(tree)
        return jsonify(prepare.clear_prepared(tree))
    except github.GitHubError as exc:
        return _err(str(exc))


@app.route("/api/repo/<owner>/<repo>/<sha>/file")
def api_repo_file(owner: str, repo: str, sha: str) -> Response:
    """Arbitrary file content from the cached tree (open-any-file)."""
    full = f"{owner}/{repo}"
    path = request.args.get("path", "")
    if not path:
        return _err("path is required", status=400)
    try:
        tree = github.ensure_repo_tree(full, sha)
        content = github.read_tree_file(tree, path)
        if content is None:
            return _err("file not found or binary", status=404)
        return jsonify({"path": path, "content": content})
    except github.GitHubError as exc:
        return _err(str(exc))


def main() -> None:
    port = int(os.environ.get("PR_REVIEW_PORT", "8082"))
    run_simple("127.0.0.1", port, app, threaded=True, use_reloader=False, use_debugger=False)


if __name__ == "__main__":
    main()
