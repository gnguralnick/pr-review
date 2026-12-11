"""Route-level tests for the PR-review Flask app.

Driven entirely through ``app.test_client()`` in-process -- no real server, no
GitHub network, no writes. Routes that need a repo source tree are served from a
pre-seeded on-disk cache (``seed_repo_cache``) so ``ensure_repo_tree`` returns
without ever calling the network. Routes that hit the live GitHub API on their
happy path (PR list/status/conversation, comment/edit/review writes) are covered
at the function level in ``github_test.py``; here we assert their request
validation and the error-to-HTTP mapping that the route layer owns.
"""

import json
import pickle
import re
from pathlib import Path

import paseo_relay
import pytest
from flask.testing import FlaskClient
from pr_review import ask, github, marks, paseo, prepare, pyintel, slack
from pr_review.runner import app
from pr_review.testing import seed_prepared_state, seed_repo_cache, write_tree

_SHA = "abc123"
_REPO = "octocat/hello"


# --- static + health ---


def test_health_ok(client: FlaskClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}


def test_index_served(client: FlaskClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.mimetype == "text/html"
    assert b"<" in resp.data


def test_index_shows_a_loading_state_before_any_script_runs(client: FlaskClient) -> None:
    """The first fetch happens before app.js can render, so the served HTML
    itself carries the progress strip and a placeholder -- the page is never
    blank while the dashboard is being fetched."""
    body = client.get("/").get_data(as_text=True)
    assert 'id="loadbar"' in body
    assert "Fetching your pull requests" in body
    assert 'class="skeleton"' in body
    # The strip is a live region announcing the stage; its per-PR tally is kept
    # out of it, so a screen reader is not read a counter dozens of times.
    assert 'class="loadcount hidden" aria-hidden="true"' in body


def test_served_first_stage_is_worded_exactly_as_app_js_words_it(client: FlaskClient) -> None:
    """The strip is patched in place, not rebuilt, only while the stage it is
    showing is unchanged -- which is a string comparison between the ``data-stage``
    the HTML ships and the label ``boot()`` announces. Let the two drift by a
    character and the first tick rebuilds the strip, restarting the sweep the
    served markup exists to keep going. Nothing else would complain, hence this.
    """
    body = client.get("/").get_data(as_text=True)
    label = re.search(r'const LIST_FETCH_STAGE_LABEL = "([^"]+)";', client.get("/app.js").get_data(as_text=True))
    assert label is not None, "app.js no longer names the first stage's label"
    assert f'data-stage="{label.group(1)}"' in body
    assert f'<span class="loadlabel">{label.group(1)}</span>' in body


def test_app_js_served(client: FlaskClient) -> None:
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert resp.mimetype == "application/javascript"


def test_app_css_served(client: FlaskClient) -> None:
    resp = client.get("/app.css")
    assert resp.status_code == 200
    assert resp.mimetype == "text/css"


# --- request validation (no network reached) ---


def test_add_comment_requires_body(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/comment", json={"body": "   "})
    assert resp.status_code == 400
    assert "required" in resp.get_json()["error"]


def test_edit_pr_requires_fields(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/edit", json={"state": "closed"})
    assert resp.status_code == 400


def test_add_tracked_requires_repo(client: FlaskClient) -> None:
    resp = client.post("/api/tracked", json={"number": 1})
    assert resp.status_code == 400
    assert "repo" in resp.get_json()["error"]


def test_add_tracked_rejects_non_integer_number(client: FlaskClient) -> None:
    resp = client.post("/api/tracked", json={"repo": "o/a", "number": "x"})
    assert resp.status_code == 400
    assert "number" in resp.get_json()["error"]


def test_remove_tracked_requires_repo(client: FlaskClient) -> None:
    resp = client.post("/api/tracked/remove", json={"number": 1})
    assert resp.status_code == 400
    assert "repo" in resp.get_json()["error"]


def test_remove_tracked_rejects_non_integer_number(client: FlaskClient) -> None:
    resp = client.post("/api/tracked/remove", json={"repo": "o/a", "number": "x"})
    assert resp.status_code == 400
    assert "number" in resp.get_json()["error"]


def test_remove_tracked_returns_remaining(client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # remove_tracked touches only the on-disk store (no network), so the route's
    # happy path is exercisable directly once cwd points at an isolated store.
    monkeypatch.chdir(tmp_path)
    github.TRACKED_PATH.parent.mkdir(parents=True, exist_ok=True)
    github.TRACKED_PATH.write_text('[{"repo": "o/a", "number": 7}, {"repo": "o/b", "number": 8}]')
    resp = client.post("/api/tracked/remove", json={"repo": "o/a", "number": 7})
    assert resp.status_code == 200
    assert resp.get_json() == {"tracked": [{"repo": "o/b", "number": 8}]}


def test_set_state_rejects_invalid_state(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/state", json={"state": "merged"})
    assert resp.status_code == 400
    assert "state" in resp.get_json()["error"]


def test_set_base_needs_a_base(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/base", json={})
    assert resp.status_code == 400
    assert "base" in resp.get_json()["error"]


def test_set_base_retargets_the_pr(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(github, "set_pr_base", lambda repo, n, base: calls.append((repo, n, base)) or {"number": n})
    resp = client.post(f"/api/pr/{_REPO}/1/base", json={"base": "main"})
    assert resp.status_code == 200
    assert calls == [(_REPO, 1, "main")]


def test_merge_rejects_invalid_method(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/merge", json={"method": "fast-forward"})
    assert resp.status_code == 400
    assert "method" in resp.get_json()["error"]


def test_resolve_thread_requires_thread_id(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/thread/resolve", json={})
    assert resp.status_code == 400
    assert "thread_id" in resp.get_json()["error"]


def test_unresolve_thread_requires_thread_id(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/thread/unresolve", json={})
    assert resp.status_code == 400
    assert "thread_id" in resp.get_json()["error"]


def test_set_draft_requires_draft_field(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/draft", json={})
    assert resp.status_code == 400
    assert "draft" in resp.get_json()["error"]


def test_create_review_requires_commit_id(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/review", json={"body": "ok"})
    assert resp.status_code == 400
    assert "commit_id" in resp.get_json()["error"]


def test_create_review_requires_body_or_comment(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/1/review", json={"commit_id": "deadbeef"})
    assert resp.status_code == 400


def test_unsubmitted_comments_are_kept_until_cleared(client: FlaskClient) -> None:
    comment = {"path": "a.py", "line": 4, "side": "RIGHT", "body": "why?"}
    assert client.get(f"/api/pr/{_REPO}/1/drafts").get_json() == {"comments": []}
    assert client.post(f"/api/pr/{_REPO}/1/drafts", json={"comments": [comment]}).status_code == 200
    assert client.get(f"/api/pr/{_REPO}/1/drafts").get_json() == {"comments": [comment]}
    bad = client.post(f"/api/pr/{_REPO}/1/drafts", json={"comments": [{**comment, "line": "x"}]})
    assert bad.status_code == 400
    assert client.get(f"/api/pr/{_REPO}/1/drafts").get_json() == {"comments": [comment]}
    client.post(f"/api/pr/{_REPO}/1/drafts", json={"comments": []})
    assert client.get(f"/api/pr/{_REPO}/1/drafts").get_json() == {"comments": []}


def test_pr_file_requires_path_and_head_sha(client: FlaskClient) -> None:
    resp = client.get(f"/api/pr/{_REPO}/1/file")
    assert resp.status_code == 400


def test_stack_parents_requires_a_list_of_branches(client: FlaskClient) -> None:
    assert client.post("/api/stack/parents", json={}).status_code == 400
    assert client.post("/api/stack/parents", json={"wanted": "main"}).status_code == 400
    resp = client.post("/api/stack/parents", json={"wanted": [{"repo": "o/a"}]})
    assert resp.status_code == 400
    assert "branch" in resp.get_json()["error"]


def test_stack_parents_refuses_an_unbounded_round(client: FlaskClient) -> None:
    """One round of the walk is one GraphQL request with an aliased search per
    branch, so the size of a round is the size of a query GitHub has to plan."""
    wanted = [{"repo": "o/a", "branch": f"b{i}"} for i in range(51)]
    resp = client.post("/api/stack/parents", json={"wanted": wanted})
    assert resp.status_code == 400
    assert "50" in resp.get_json()["error"]


def test_stack_parents_is_a_post_so_a_round_carries_many_branches(client: FlaskClient) -> None:
    """A round of the walk asks about every base it wants at once, and branch
    names contain slashes -- hence a JSON body rather than the branch in the
    path. The happy path through GitHub is covered at the function level
    (``find_open_prs_by_heads`` in ``github_test.py``)."""
    routes = app.url_map.bind("localhost")
    endpoint, _ = routes.match("/api/stack/parents", method="POST")
    assert endpoint == "api_stack_parents"
    # A GET is not how a round is asked for.
    assert client.get("/api/stack/parents").status_code == 405


def test_usages_requires_name(client: FlaskClient) -> None:
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/usages")
    assert resp.status_code == 400


def test_pyhover_requires_path(client: FlaskClient) -> None:
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/pyhover?line=1&col=1")
    assert resp.status_code == 400


def test_pyhover_rejects_non_integer_position(client: FlaskClient) -> None:
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/pyhover?path=mod.py&line=x&col=1")
    assert resp.status_code == 400


def test_pydef_requires_path(client: FlaskClient) -> None:
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/pydef?line=1&col=1")
    assert resp.status_code == 400


def test_jshover_requires_path(client: FlaskClient) -> None:
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/jshover?line=1&col=1")
    assert resp.status_code == 400


def test_jshover_rejects_non_integer_position(client: FlaskClient) -> None:
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/jshover?path=mod.ts&line=x&col=1")
    assert resp.status_code == 400


def test_jsdef_requires_path(client: FlaskClient) -> None:
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/jsdef?line=1&col=1")
    assert resp.status_code == 400


# --- cache-backed repo routes (served from disk, no network) ---


def _seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    seed_repo_cache(
        _REPO,
        _SHA,
        {
            "defs.py": "def widget() -> int:\n    return 1\n",
            "main.py": "from defs import widget\n\nwidget()\n",
        },
    )


def test_repo_tree_lists_files(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/tree")
    assert resp.status_code == 200
    assert resp.get_json()["files"] == ["defs.py", "main.py"]


def test_repo_file_returns_content(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/file?path=defs.py")
    assert resp.status_code == 200
    assert "def widget" in resp.get_json()["content"]


def test_repo_file_missing_returns_404(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/file?path=ghost.py")
    assert resp.status_code == 404


def test_repo_file_path_escape_maps_to_error(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/file?path=../escape.py")
    assert resp.status_code == 502
    assert "error" in resp.get_json()


def test_repo_usages_finds_symbol(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/usages?name=widget")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["symbol"] == "widget"
    assert body["total"] == 3


def test_repo_usages_invalid_symbol_maps_to_400(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/usages?name=not+valid")
    assert resp.status_code == 400


def test_pyhover_returns_contents(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/pyhover?path=main.py&line=3&col=1")
    assert resp.status_code == 200
    assert "widget" in resp.get_json()["contents"]


def test_pydef_resolves_in_repo(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/pydef?path=main.py&line=3&col=1")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["in_repo"] is True
    assert body["path"] == "defs.py"


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("not enough values to unpack (expected 1, got 0)"),
        KeyError(((), frozenset())),
        pickle.UnpicklingError("could not find MARK"),
    ],
)
def test_pyhover_answers_no_hover_rather_than_failing_when_jedi_breaks(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException
) -> None:
    """These three came out of the real log as 500s. A tooltip that cannot be
    resolved is an empty tooltip, never a failed request -- the reader is hovering
    a symbol, not asking for a report on the analyzer's health."""
    _seed(tmp_path, monkeypatch)

    def broken(*args: object, **kwargs: object) -> None:
        raise exc

    monkeypatch.setattr(pyintel, "_hover_markdown", broken)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/pyhover?path=main.py&line=3&col=1")
    assert resp.status_code == 200
    assert resp.get_json() == {"contents": ""}


def _seed_ts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    seed_repo_cache(
        _REPO,
        _SHA,
        {
            "util.ts": "export function widget(): number {\n  return 1;\n}\n",
            "main.ts": 'import { widget } from "./util";\n\nwidget();\n',
        },
    )


def test_jshover_returns_contents(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_ts(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/jshover?path=main.ts&line=3&col=1")
    assert resp.status_code == 200
    assert "widget" in resp.get_json()["contents"]


def test_jsdef_resolves_in_repo(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_ts(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/jsdef?path=main.ts&line=3&col=1")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["in_repo"] is True
    assert body["path"] == "util.ts"


def _seed_c(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    seed_repo_cache(
        _REPO,
        _SHA,
        {
            "util.h": "/* Make a widget. */\nint widget(void);\n",
            "util.c": '#include "util.h"\n\nint widget(void) { return 1; }\n',
            "main.c": '#include "util.h"\n\nint main(void) { return widget(); }\n',
        },
    )


def test_chover_returns_contents_without_a_prep(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_c(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/chover?path=main.c&line=3&col=26")
    assert resp.status_code == 200
    contents = resp.get_json()["contents"]
    assert "int widget(void)" in contents and "Make a widget." in contents


def test_cdef_resolves_to_the_body_in_another_file(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_c(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/cdef?path=main.c&line=3&col=26")
    assert resp.status_code == 200
    body = resp.get_json()
    assert (body["in_repo"], body["path"], body["line"]) == (True, "util.c", 3)


def test_chover_and_cdef_validate_position(client: FlaskClient) -> None:
    assert client.get(f"/api/repo/{_REPO}/{_SHA}/chover?line=1&col=1").status_code == 400
    assert client.get(f"/api/repo/{_REPO}/{_SHA}/cdef?path=a.c&line=x&col=1").status_code == 400


def test_prepare_status_absent_before_prepare(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_ts(tmp_path, monkeypatch)
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/prepare/status")
    assert resp.status_code == 200
    assert resp.get_json()["state"] == "absent"


def test_prepare_launches_and_reports_installing(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_ts(tmp_path, monkeypatch)
    launched: list = []
    app.config["PREPARE_LAUNCHER"] = launched.append
    try:
        resp = client.post(f"/api/repo/{_REPO}/{_SHA}/prepare", json={})
        assert resp.status_code == 200
        assert resp.get_json()["state"] == "installing"
        assert len(launched) == 1
        status = client.get(f"/api/repo/{_REPO}/{_SHA}/prepare/status")
        assert status.get_json()["state"] == "installing"
    finally:
        app.config.pop("PREPARE_LAUNCHER", None)


def test_jshover_falls_back_to_treesitter_when_rich_unavailable(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_ts(tmp_path, monkeypatch)
    # Mark the tree "ready" but point at a typescript_dir that does not exist, so
    # the rich engine cannot start and the route must fall back to tree-sitter.
    tree = github.ensure_repo_tree(_REPO, _SHA)
    prepare._write_status(tree, {"state": "ready", "typescript_dir": "does-not-exist"})
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/jshover?path=main.ts&line=3&col=1")
    assert resp.status_code == 200
    assert "widget" in resp.get_json()["contents"]


def test_prepare_clear_resets_state(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_ts(tmp_path, monkeypatch)
    app.config["PREPARE_LAUNCHER"] = lambda _tree: None
    try:
        client.post(f"/api/repo/{_REPO}/{_SHA}/prepare", json={})
        resp = client.post(f"/api/repo/{_REPO}/{_SHA}/prepare/clear", json={})
        assert resp.status_code == 200
        assert resp.get_json()["state"] == "absent"
        status = client.get(f"/api/repo/{_REPO}/{_SHA}/prepare/status")
        assert status.get_json()["state"] == "absent"
    finally:
        app.config.pop("PREPARE_LAUNCHER", None)


def test_prepare_status_auto_enables_from_shared_store(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A TS repo whose dependency manifest gives it a reusable fingerprint.
    monkeypatch.chdir(tmp_path)
    seed_repo_cache(
        _REPO,
        _SHA,
        {
            "util.ts": "export const x = 1;\n",
            "package.json": '{"name":"app","dependencies":{"left-pad":"1"}}',
            "package-lock.json": '{"lockfileVersion":3}',
        },
    )
    tree = github.ensure_repo_tree(_REPO, _SHA)
    # Publish a completed install for this dependency set to the shared store, then
    # clear the local checkout so its own state is "absent" again (store survives).
    seed_prepared_state(tree, ["."])
    fingerprint = prepare.dep_fingerprint(tree.root)
    assert fingerprint is not None
    prepare._publish(tree, fingerprint, ["."])
    prepare.clear_prepared(tree)
    assert prepare.prepare_status(tree)["state"] == "absent"

    # Polling status auto-enables from the store with no agent: the pill flips to
    # "rich" on its own and the sidecar is a symlink into the shared store.
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/prepare/status")
    assert resp.status_code == 200
    assert resp.get_json()["state"] == "ready"
    assert (tree.root / prepare.PREP_DIRNAME).is_symlink()


def test_prepare_status_stays_absent_without_store_match(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A repo with dependencies but nothing published for it: auto-enable is a
    # no-op, so rich types stay opt-in behind the explicit Enable action.
    monkeypatch.chdir(tmp_path)
    seed_repo_cache(
        _REPO,
        _SHA,
        {"util.ts": "export const x = 1;\n", "package.json": '{"name":"app"}'},
    )
    resp = client.get(f"/api/repo/{_REPO}/{_SHA}/prepare/status")
    assert resp.status_code == 200
    assert resp.get_json()["state"] == "absent"
    tree = github.ensure_repo_tree(_REPO, _SHA)
    assert not (tree.root / prepare.PREP_DIRNAME).exists()


# --- ask-an-agent (per-line questions) ---


def test_ask_requires_question(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.post(
        f"/api/pr/{_REPO}/1/ask", json={"path": "main.py", "line": 3, "head_sha": _SHA}
    )
    assert resp.status_code == 400
    assert "required" in resp.get_json()["error"]


def test_ask_requires_head_sha(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.post(
        f"/api/pr/{_REPO}/1/ask",
        json={"path": "main.py", "line": 3, "question": "why?"},
    )
    assert resp.status_code == 400


def test_ask_rejects_bad_side(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.post(
        f"/api/pr/{_REPO}/1/ask",
        json={
            "path": "main.py",
            "line": 3,
            "question": "why?",
            "head_sha": _SHA,
            "side": "MIDDLE",
        },
    )
    assert resp.status_code == 400


def test_ask_launches_and_persists(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    launched: list = []
    app.config["ASK_LAUNCHER"] = launched.append
    try:
        resp = client.post(
            f"/api/pr/{_REPO}/7/ask",
            json={
                "path": "main.py",
                "line": 3,
                "question": "what runs here?",
                "head_sha": _SHA,
            },
        )
        assert resp.status_code == 200
        rec = resp.get_json()
        assert rec["state"] == "running"
        assert len(launched) == 1
        # Listable and fetchable by id.
        listed = client.get(f"/api/pr/{_REPO}/7/questions").get_json()["questions"]
        assert [r["id"] for r in listed] == [rec["id"]]
        status = client.get(f"/api/pr/{_REPO}/7/questions/{rec['id']}")
        assert status.status_code == 200
        assert status.get_json()["question"] == "what runs here?"
    finally:
        app.config.pop("ASK_LAUNCHER", None)


def test_question_status_unknown_is_404(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    resp = client.get(f"/api/pr/{_REPO}/7/questions/nope123")
    assert resp.status_code == 404


def test_delete_question(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path, monkeypatch)
    tree = github.ensure_repo_tree(_REPO, _SHA)
    rec = ask.create_question(
        tree,
        _REPO,
        8,
        path="main.py",
        line=3,
        side="RIGHT",
        question="q",
        launcher=lambda _t: None,
    )
    resp = client.post(f"/api/pr/{_REPO}/8/questions/{rec['id']}/delete", json={})
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True
    assert client.get(f"/api/pr/{_REPO}/8/questions").get_json()["questions"] == []


# --- the Slack "shared for review" signal folded into GitHub's answers ---

_SHARE = {"permalink": "https://slack.example/p1", "posted_at": "2026-09-01T00:00:00+00:00", "channel": "chan"}


def _one_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend octocat/hello#7 has been shared and nothing else has."""
    monkeypatch.setattr(slack, "shares", lambda *a, **k: slack.Shares({f"{_REPO}#7": _SHARE}, True))


def test_prs_route_says_which_prs_have_been_shared_for_review(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The share is a Slack read the GitHub list knows nothing about, so the
    route is the only place the two meet -- and the only place to catch them
    not meeting."""
    monkeypatch.setattr(github, "get_viewer", lambda *a, **k: "me")
    monkeypatch.setattr(
        github,
        "list_prs",
        lambda *a, **k: {
            "viewer": "me",
            "authored": [
                {"repo": _REPO, "number": 7, "status": {"repo": _REPO, "number": 7}},
                {"repo": _REPO, "number": 8, "status": {"repo": _REPO, "number": 8}},
            ],
            "review_requested": [],
            "tracked": [],
            "known_repos": [_REPO],
        },
    )
    _one_share(monkeypatch)
    rows = client.get("/api/prs").get_json()["authored"]
    assert rows[0]["status"]["slack_share"]["permalink"] == _SHARE["permalink"]
    assert rows[1]["status"]["slack_share"] is None


def test_prs_route_still_serves_the_dashboard_when_slack_is_unreachable(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slack is a side signal: losing it costs a badge, never the list."""
    monkeypatch.chdir(tmp_path)  # no cached share table to fall back on
    monkeypatch.setattr(github, "get_viewer", lambda *a, **k: "me")
    monkeypatch.setattr(
        github,
        "list_prs",
        lambda *a, **k: {"viewer": "me", "authored": [{"repo": _REPO, "number": 7}], "review_requested": [], "tracked": [], "known_repos": []},
    )

    def unreachable(*a: object, **k: object) -> dict:
        raise slack.SlackError("Slack search failed")

    monkeypatch.setattr(slack, "fetch_raw", unreachable)
    resp = client.get("/api/prs")
    assert resp.status_code == 200
    row = resp.get_json()["authored"][0]
    assert row["slack_share"] is None
    # and it says so -- an unreachable Slack must not read as "never shared",
    # which is what the unsent badge would otherwise claim about every PR.
    assert row["slack_known"] is False


def test_status_route_says_a_pr_has_been_shared_for_review(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manually tracked row gets its status from here, not from the list."""
    monkeypatch.setattr(github, "enrich_status", lambda repo, number, *a, **k: {"repo": repo, "number": number})
    _one_share(monkeypatch)
    status = client.get(f"/api/pr/{_REPO}/7/status").get_json()
    assert status["slack_share"]["permalink"] == _SHARE["permalink"]


def test_stack_parents_route_says_a_borrowed_pr_has_been_shared(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PR pulled in as stack context can still be one of mine that I shared."""
    monkeypatch.setattr(
        github,
        "find_open_prs_by_heads",
        lambda wanted, *a, **k: [{"repo": _REPO, "branch": "b", "pr": {"repo": _REPO, "number": 7, "status": {"repo": _REPO, "number": 7}}}],
    )
    _one_share(monkeypatch)
    resp = client.post("/api/stack/parents", json={"wanted": [{"repo": _REPO, "branch": "b"}]})
    assert resp.get_json()["parents"][0]["pr"]["status"]["slack_share"]["permalink"] == _SHARE["permalink"]


def test_fix_conflicts_route_checks_its_fields_and_reports_a_laptop_failure_as_an_error(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github, "DATA_DIR", tmp_path)
    calls = []

    def start(*args):
        calls.append(args)
        if args[0] == "w-bad":
            raise paseo_relay.RelayError("laptop asleep")
        return {"agent_id": "a1", "server_id": "s1", "cwd": "/wt"}

    monkeypatch.setattr(paseo, "start_conflict_fix", start)
    body = {"workspace_id": "w1", "repo": _REPO, "number": 3, "head": "feat", "base": "main"}
    resp = client.post("/api/paseo/fix-conflicts", json=body)
    assert resp.get_json() == {"agent_id": "a1", "server_id": "s1", "cwd": "/wt"}
    assert calls == [("w1", _REPO, 3, "feat", "main", {})]
    resp = client.post("/api/paseo/fix-conflicts", json={**body, "base": ""})
    assert resp.status_code == 400 and "base" in resp.get_json()["error"]
    resp = client.post("/api/paseo/fix-conflicts", json={**body, "number": "x"})
    assert resp.status_code == 400
    resp = client.post("/api/paseo/fix-conflicts", json={**body, "workspace_id": "w-bad"})
    assert resp.status_code == 502 and "laptop asleep" in resp.get_json()["error"]
    assert len(calls) == 2


def test_address_comments_route_checks_its_fields_and_reports_a_laptop_failure_as_an_error(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github, "DATA_DIR", tmp_path)
    calls = []

    def start(*args):
        calls.append(args)
        if args[0] == "w-bad":
            raise paseo_relay.RelayError("laptop asleep")
        return {"agent_id": "a1", "server_id": "s1", "cwd": "/wt"}

    monkeypatch.setattr(paseo, "start_comment_review", start)
    body = {"workspace_id": "w1", "prs": [{"repo": _REPO, "number": "3", "head": "feat"}, {"repo": _REPO, "number": 4}]}
    resp = client.post("/api/paseo/address-comments", json=body)
    assert resp.get_json() == {"agent_id": "a1", "server_id": "s1", "cwd": "/wt"}
    assert calls == [("w1", [{"repo": _REPO, "number": 3, "head": "feat"}, {"repo": _REPO, "number": 4, "head": ""}], {})]
    for bad in ({"workspace_id": ""}, {"prs": []}, {"prs": [{"repo": _REPO, "number": "x"}]}, {"prs": [{"number": 3}]}):
        assert client.post("/api/paseo/address-comments", json={**body, **bad}).status_code == 400
    resp = client.post("/api/paseo/address-comments", json={**body, "workspace_id": "w-bad"})
    assert resp.status_code == 502 and "laptop asleep" in resp.get_json()["error"]
    assert len(calls) == 2


def test_fix_conflicts_with_no_workspace_makes_a_new_one(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(paseo, "start_conflict_fix", lambda *args: calls.append(("existing", *args)))
    monkeypatch.setattr(paseo, "start_conflict_fix_in_new_workspace",
                        lambda *args: calls.append(("new", *args)) or {"agent_id": "a1", "workspace_id": "wks_new"})
    body = {"workspace_id": "", "repo": _REPO, "number": 844, "head": "feat", "base": "main"}
    resp = client.post("/api/paseo/fix-conflicts", json=body)
    assert resp.get_json() == {"agent_id": "a1", "workspace_id": "wks_new"}
    assert calls == [("new", _REPO, 844, "feat", "main", {})]
    resp = client.post("/api/paseo/fix-conflicts", json={**body, "head": ""})
    assert resp.status_code == 400 and "head" in resp.get_json()["error"]
    resp = client.post("/api/paseo/fix-conflicts", json={**body, "base": ""})
    assert resp.status_code == 400 and "base" in resp.get_json()["error"]


def test_fix_conflicts_passes_the_picked_settings_and_offers_them_next_time(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paseo_relay, "agent_options", lambda: {"models": [], "modes": [], "relay_ok": True, "relay_error": None})
    calls = []
    monkeypatch.setattr(paseo, "start_conflict_fix", lambda *args: calls.append(args) or {"agent_id": "a1"})
    assert client.get("/api/paseo/agent-options").get_json()["choice"] == {}
    picked = {"model": "claude-fable-5-1", "thinkingOptionId": "xhigh", "modeId": "bypassPermissions"}
    body = {"workspace_id": "w1", "repo": _REPO, "number": 3, "head": "feat", "base": "main",
            "settings": {**picked, "junk": "x"}}
    assert client.post("/api/paseo/fix-conflicts", json=body).status_code == 200
    assert calls[0][-1] == picked
    assert client.get("/api/paseo/agent-options").get_json() == {
        "models": [], "modes": [], "relay_ok": True, "relay_error": None, "choice": picked}
    # A start made with no picker shown (the laptop's lists unknown) sends no
    # settings; Paseo's defaults apply, and the last real pick is still offered.
    assert client.post("/api/paseo/fix-conflicts", json={**body, "settings": {}}).status_code == 200
    assert calls[1][-1] == {}
    assert client.get("/api/paseo/agent-options").get_json()["choice"] == picked


def test_paseo_route_serves_the_working_branches_and_never_fails(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page polls this; an unreachable laptop is an answer ("unknown"), not a 5xx."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paseo_relay, "STATE_DIR", tmp_path / "relay")

    def asleep() -> dict:
        raise paseo_relay.RelayError("laptop asleep")

    monkeypatch.setattr(paseo_relay, "run_snapshot_script", asleep)
    resp = client.get("/api/paseo")
    assert resp.status_code == 200
    assert resp.get_json() == {
        "relay_ok": False,
        "relay_error": "laptop asleep",
        "known": False,
        "stale": True,
        "exported_at": None,
        "age_seconds": None,
        "branches": {},
        "server_id": None,
        "open_targets": {},
        "can_make_workspaces": False,
    }


# --- your own marks, and "changes since you last looked" ---


@pytest.mark.parametrize(
    "payload",
    [{}, {"kind": "approved", "sha": "abc"}, {"kind": "reviewed", "sha": ""}, {"kind": "reviewed", "sha": 5}],
    ids=["no-kind", "unknown-kind", "empty-sha", "non-string-sha"],
)
def test_mark_route_refuses_a_malformed_mark(client: FlaskClient, payload: dict) -> None:
    resp = client.post(f"/api/pr/{_REPO}/7/mark", json=payload)
    assert resp.status_code == 400
    assert marks.load_all() == {}


def test_mark_route_sets_and_clears_a_mark(client: FlaskClient) -> None:
    resp = client.post(f"/api/pr/{_REPO}/7/mark", json={"kind": "tested", "sha": "abc"})
    assert resp.status_code == 200
    assert resp.get_json()["tested"]["sha"] == "abc"
    assert marks.load_all()[f"{_REPO}#7"]["tested"]["sha"] == "abc"
    resp = client.post(f"/api/pr/{_REPO}/7/mark", json={"kind": "tested", "sha": None})
    assert resp.get_json()["tested"] is None
    assert marks.load_all()[f"{_REPO}#7"]["tested"] is None


def test_back_to_work_route_takes_a_pr_out_of_review_and_back(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    share = {**_SHARE, "ts": "1785500000.000000"}
    found = slack.Shares({f"{_REPO}#7": share}, True, {f"{_REPO}#7": [share]})
    monkeypatch.setattr(slack, "shares", lambda *a, **k: found)
    out = client.post(f"/api/pr/{_REPO}/7/back-to-work", json={"on": True}).get_json()
    assert out["slack_share"] is None and out["marks"]["back_to_work"]["at"]
    assert marks.load_all()[f"{_REPO}#7"]["back_to_work"]
    back = client.post(f"/api/pr/{_REPO}/7/back-to-work", json={"on": False}).get_json()
    assert back["slack_share"]["permalink"] == _SHARE["permalink"]
    assert client.post(f"/api/pr/{_REPO}/7/back-to-work", json={}).status_code == 400


def test_prs_route_carries_your_marks(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        github, "list_prs",
        lambda *a, **k: {"viewer": "me", "authored": [], "review_requested": [], "tracked": [], "known_repos": []},
    )
    monkeypatch.setattr(slack, "shares", lambda *a, **k: slack.Shares({}, True))
    marks.set_mark(_REPO, 7, "reviewed", "abc")
    assert client.get("/api/prs").get_json()["marks"][f"{_REPO}#7"]["reviewed"]["sha"] == "abc"


def test_opening_a_pr_records_the_commit_you_saw(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = {"sha": "first"}
    monkeypatch.setattr(
        github, "enrich_status",
        lambda repo, number, *a, **k: {"head_sha": head["sha"], "base_sha": "base", "head_repo": repo},
    )
    monkeypatch.setattr(github, "list_changed_files", lambda *a, **k: [])
    monkeypatch.setattr(github, "get_merge_base", lambda *a, **k: "fork")
    monkeypatch.setattr(github, "ensure_repo_tree", lambda repo, sha, *a, **k: write_tree(tmp_path, {"x": ""}))
    monkeypatch.setattr(slack, "shares", lambda *a, **k: slack.Shares({}, True))
    monkeypatch.setattr(prepare, "auto_enable", lambda tree: None)
    marks.set_mark(_REPO, 7, "reviewed", "first")
    client.get(f"/api/pr/{_REPO}/7")
    head["sha"] = "second"
    pr = client.get(f"/api/pr/{_REPO}/7").get_json()["pr"]
    assert [v["sha"] for v in pr["marks"]["visits"]] == ["first", "second"]
    assert pr["marks"]["reviewed"]["sha"] == "first"


def test_since_route_requires_both_heads_and_the_base(client: FlaskClient) -> None:
    for query in ("head_sha=h&base_sha=b", "from=o&base_sha=b", "from=o&head_sha=h"):
        assert client.get(f"/api/pr/{_REPO}/7/since?{query}").status_code == 400


def _since_trees(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Serve the earlier and current heads from on-disk trees; record the fetches."""
    trees = {
        "old": write_tree(tmp_path / "old", {"a.py": "one\n", "b.py": "same\n"}),
        "new": write_tree(tmp_path / "new", {"a.py": "one\ntwo\n", "b.py": "same\n"}),
    }
    asked: list[tuple] = []

    def tree(repo: str, sha: str, *a: object, **k: object) -> object:
        asked.append(("tree", repo, sha))
        return trees[sha]

    monkeypatch.setattr(github, "ensure_repo_tree", tree)
    return asked


def test_since_route_lists_the_files_changed_since_the_earlier_head(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _since_trees(tmp_path, monkeypatch)
    monkeypatch.setattr(github, "list_changed_files", lambda *a, **k: [
        {"path": "a.py", "previous_path": None, "status": "modified"},
        {"path": "b.py", "previous_path": None, "status": "modified"},
    ])

    def earlier(repo: str, base_sha: str, head_sha: str, head_repo: str = "", *a: object) -> tuple:
        asked.append(("compare", repo, base_sha, head_sha, head_repo))
        return ["a.py", "b.py"], "fork"

    monkeypatch.setattr(github, "files_changed_at", earlier)
    resp = client.get(f"/api/pr/{_REPO}/7/since?from=old&head_sha=new&base_sha=tip&head_repo=fork/hello")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["from"] == "old" and body["old_base"] == "fork"
    assert [(f["path"], f["additions"], f["deletions"]) for f in body["files"]] == [("a.py", 1, 0)]
    # Both heads come from the PR's own repo -- a fork, here -- and the compare
    # is asked of the base repo against the base tip.
    assert ("tree", "fork/hello", "old") in asked and ("tree", "fork/hello", "new") in asked
    assert ("compare", _REPO, "tip", "old", "fork/hello") in asked


def test_since_route_leaves_the_bases_changes_in_only_when_asked(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _since_trees(tmp_path, monkeypatch)
    monkeypatch.setattr(github, "list_changed_files", lambda *a, **k: [])
    monkeypatch.setattr(github, "files_changed_at", lambda *a, **k: ([], "fork"))
    asked: list[bool] = []
    monkeypatch.setattr(github, "changed_between", lambda *a, with_base=False, **k: (asked.append(with_base), [])[1])
    client.get(f"/api/pr/{_REPO}/7/since?from=old&head_sha=new&base_sha=tip")
    client.get(f"/api/pr/{_REPO}/7/since?from=old&head_sha=new&base_sha=tip&with_base=1")
    assert asked == [False, True]


def test_since_route_says_when_the_earlier_version_cannot_be_fetched(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*a: object, **k: object) -> object:
        raise github.GitHubError("no such commit")

    monkeypatch.setattr(github, "ensure_repo_tree", gone)
    monkeypatch.setattr(github, "list_changed_files", lambda *a, **k: [])
    monkeypatch.setattr(github, "files_changed_at", lambda *a, **k: ([], None))
    resp = client.get(f"/api/pr/{_REPO}/7/since?from=old&head_sha=new&base_sha=tip")
    assert resp.status_code == 502
    assert "earlier version" in resp.get_json()["error"]


def test_file_route_diffs_against_the_earlier_head_in_since_mode(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _since_trees(tmp_path, monkeypatch)
    carried: list[tuple] = []

    def since_base_text(
        repo: str, old: github.RepoTree, path: str, old_base: object, new_base: object, *a: object,
        with_base: bool = False, base_branch_path: str | None = None,
    ) -> tuple:
        carried.append((repo, old.root.name, path, old_base, new_base, with_base, base_branch_path))
        return "carried onto the base\n", False, False

    def base_branch(*a: object, **k: object) -> str:
        raise AssertionError("read the base branch's copy in since mode")

    monkeypatch.setattr(github, "since_base_text", since_base_text)
    monkeypatch.setattr(github, "get_file_at_ref", base_branch)
    query = "path=a.py&head_sha=new&head_repo=fork/hello&base_sha=fork&since_sha=old&since_base=then&merge_base_sha=now"
    body = client.get(f"/api/pr/{_REPO}/7/file?{query}").get_json()
    assert body["base"] == "carried onto the base\n"
    assert body["head"] == "one\ntwo\n"
    assert carried == [(_REPO, "old", "a.py", "then", "now", False, None)]
    client.get(f"/api/pr/{_REPO}/7/file?{query}&with_base=1")
    assert carried[-1][-2] is True
    # A file the PR moves is read on the base branch under the name it has there.
    client.get(f"/api/pr/{_REPO}/7/file?{query}&base_branch_path=old_name.py")
    assert carried[-1][-1] == "old_name.py"


def test_file_route_reads_a_renamed_file_from_where_it_sat_at_the_earlier_head(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _since_trees(tmp_path, monkeypatch)
    carried: list[str] = []
    monkeypatch.setattr(
        github, "since_base_text", lambda repo, old, path, *a, **k: (carried.append(path), ("x\n", False, False))[1]
    )
    query = "path=a.py&head_sha=new&status=renamed&previous_path=b.py&since_sha=old"
    client.get(f"/api/pr/{_REPO}/7/file?{query}")
    assert carried == ["b.py"]


def test_file_route_has_no_earlier_side_for_a_file_added_since(
    client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _since_trees(tmp_path, monkeypatch)

    def never(*a: object, **k: object) -> object:
        raise AssertionError("fetched an earlier copy of a file added since")

    monkeypatch.setattr(github, "since_base_text", never)
    body = client.get(f"/api/pr/{_REPO}/7/file?path=a.py&head_sha=new&status=added&since_sha=old").get_json()
    assert body["base"] == "" and body["head"] == "one\ntwo\n"


@pytest.mark.parametrize("module", ["app_contract.js", "context_menu.js"])
def test_the_shell_modules_are_served_from_any_cwd(client: FlaskClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    # The right-click menu loads from these; a cwd-relative lookup 404ed them under
    # any run not started from the repo root, and the page silently had no menu.
    monkeypatch.chdir(tmp_path)
    response = client.get(f"/_static/{module}")
    assert response.status_code == 200
    assert b"export" in response.data


def test_base_branch_state_reports_a_merged_base_and_the_default_branch() -> None:
    sent = []

    def curl(args: list[str]) -> bytes:
        sent.append(json.loads(args[args.index("-d") + 1]) if "-d" in args else args)
        return json.dumps({"data": {"repository": {
            "defaultBranchRef": {"name": "trunk"},
            "pullRequests": {"nodes": [{"number": 831, "mergedAt": "2026-10-13T22:27:57Z", "baseRefName": "trunk"}]},
        }}}).encode() + b"\n__HTTP_STATUS__200"

    state = github.base_branch_state("octo/demo", "feat/parent", curl=curl)
    assert state == {"default_branch": "trunk",
                     "merged_pr": {"number": 831, "merged_at": "2026-10-13T22:27:57Z", "into": "trunk"}}
    # The branch goes in as a variable, never into the query text.
    assert sent[0]["variables"] == {"owner": "octo", "name": "demo", "base": "feat/parent"}
    assert "feat/parent" not in sent[0]["query"]


def test_the_default_branch_is_never_reported_as_merged() -> None:
    def curl(_args: list[str]) -> bytes:
        return json.dumps({"data": {"repository": {
            "defaultBranchRef": {"name": "main"},
            "pullRequests": {"nodes": [{"number": 1, "mergedAt": "x", "baseRefName": "release"}]},
        }}}).encode() + b"\n__HTTP_STATUS__200"

    assert github.base_branch_state("octo/demo", "main", curl=curl)["merged_pr"] is None


def test_fix_base_route_suggests_the_default_branch_once_the_base_merged(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = {"feat/parent": {"default_branch": "main", "merged_pr": {"number": 831, "merged_at": "x", "into": "main"}},
               "release": {"default_branch": "main", "merged_pr": None}}
    monkeypatch.setattr(github, "base_branch_state", lambda repo, base: answers[base])
    merged = client.get("/api/fix-base?repo=octo/demo&base=feat/parent").get_json()
    assert merged["suggested"] == "main" and merged["base"] == "feat/parent"
    assert client.get("/api/fix-base?repo=octo/demo&base=release").get_json()["suggested"] == "release"
    assert client.get("/api/fix-base?repo=octo/demo").status_code == 400


def test_fix_base_route_reports_a_github_failure_and_a_bad_repo(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # The page falls back to the PR's own base on any error answer, so the route must answer one.
    # A malformed repo is refused before any GitHub call.
    bad = client.get("/api/fix-base?repo=not-a-repo&base=main")
    assert bad.status_code == 502 and "invalid repo" in bad.get_json()["error"]

    def unreachable(repo: str, base: str) -> dict:
        raise github.GitHubError("GitHub is unreachable")

    monkeypatch.setattr(github, "base_branch_state", unreachable)
    response = client.get("/api/fix-base?repo=octo/demo&base=feat/parent")
    assert response.status_code == 502 and response.get_json() == {"error": "GitHub is unreachable"}


def test_a_repo_with_no_merged_pr_for_the_base_keeps_it() -> None:
    def curl(_args: list[str]) -> bytes:
        return json.dumps({"data": {"repository": {
            "defaultBranchRef": {"name": "main"}, "pullRequests": {"nodes": []},
        }}}).encode() + b"\n__HTTP_STATUS__200"

    assert github.base_branch_state("octo/demo", "feat/open-parent", curl=curl) == {
        "default_branch": "main", "merged_pr": None}


def test_repo_image_route_serves_the_file_as_an_inert_image(client, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr(github, "repo_file_image", lambda url: seen.append(url) or b"<svg/>")
    url = "https://github.com/o/r/blob/main/shot.svg?raw=true"
    resp = client.get("/api/repo-image", query_string={"url": url})
    assert resp.status_code == 200 and resp.data == b"<svg/>"
    assert resp.mimetype == "image/svg+xml"
    assert "sandbox" in resp.headers["Content-Security-Policy"]
    assert seen == [url]
    monkeypatch.setattr(github, "repo_file_image", lambda url: None)
    assert client.get("/api/repo-image", query_string={"url": url}).status_code == 404
