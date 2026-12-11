from collections.abc import Iterator

import pytest
from flask.testing import FlaskClient
from pr_review import carry, drafts, feed, github, marks, models, slack
from pr_review.runner import app
from pr_review.testing import join_cache_eviction


@pytest.fixture
def client() -> FlaskClient:
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.fixture(autouse=True)
def no_eviction_sweep_outlives_its_test() -> Iterator[None]:
    """Let any repo-cache eviction sweep a test scheduled finish inside it.

    The sweep runs in a background thread, and the cache it walks is a path
    relative to the cwd -- so one still running after a test's ``chdir`` to its
    own tmp dir unwinds would be listing, sizing, and deleting under whatever
    directory the next test happens to be in. Autouse because the sweeps are
    scheduled several calls deep inside ``ensure_repo_tree``, which is not where
    a test author is thinking about threads.
    """
    yield
    join_cache_eviction()


@pytest.fixture(autouse=True)
def repo_trees_come_from_tarballs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test off the real git store and off GitHub.

    ``ensure_repo_tree`` checks a tree out of the repo's git store first, which
    fetches through the live credential gateway. Tests feed trees through a fake
    ``curl`` instead, so the store reports itself unavailable and the tarball path
    runs; the store's own tests pass ``git_checkout`` explicitly.
    """

    def unavailable(_repo: str, _sha: str, _dest_root: object) -> None:
        raise github.GitStoreUnavailable("tests never reach GitHub")

    monkeypatch.setattr(github, "_git_checkout", unavailable)


@pytest.fixture(autouse=True)
def per_user_settings_are_mock_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test the same Slack channel and LGTM reviewer.

    Both come from the app's settings, read from the live data dir when the suite
    runs from the repo root; a test that wants one unset sets it to "" itself.
    """
    monkeypatch.setattr(github, "LGTM_REVIEWER", "octo-reviewer")
    monkeypatch.setattr(slack, "CHANNEL", "review-channel")
    monkeypatch.setattr(slack, "CHANNEL_ID", "C0000000000")
    monkeypatch.setattr(slack, "AUTHOR", "me")


@pytest.fixture(autouse=True)
def marks_file_kept_out_of_the_real_data_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the viewer's marks at a throwaway file for every test.

    Opening a PR records a visit, so any test that drives the detail route (or a
    browser test whose page does) writes marks -- and the path is relative to the
    cwd, which is the live data dir when the suite runs from the repo root.
    """
    monkeypatch.setattr(marks, "MARKS_PATH", tmp_path_factory.mktemp("marks") / "marks.json")


@pytest.fixture(autouse=True)
def drafts_kept_out_of_the_real_data_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point unsubmitted review comments at a throwaway directory for every test."""
    monkeypatch.setattr(drafts, "DRAFTS_DIR", tmp_path_factory.mktemp("drafts"))


@pytest.fixture(autouse=True)
def transient_retries_do_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """GitHub reads retry a transient failure after a pause; tests keep the
    retries (so a failing fake is still called the real number of times) but not
    the pause."""
    monkeypatch.setattr(github, "_retry_wait", lambda _seconds: None)


@pytest.fixture(autouse=True)
def tracked_prs_kept_out_of_the_real_data_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the manually-tracked PR list at a throwaway file for every test.

    The path is relative to the cwd, so a suite run from the repo root would read
    the viewer's real list -- and ``list_prs`` then fetches each tracked PR, which
    a test's fake transport has no route for.
    """
    monkeypatch.setattr(github, "TRACKED_PATH", tmp_path_factory.mktemp("tracked") / "tracked.json")


@pytest.fixture(autouse=True)
def shared_feed_starts_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """The feed keeps the last PR list, merged list and viewer in memory; each test
    starts with none, so no test reads another's answer."""
    monkeypatch.setattr(feed, "_LIST", {"at": 0.0, "payload": None})
    monkeypatch.setattr(feed, "_MERGED", {})
    monkeypatch.setattr(feed, "_VIEWER", {"login": None})



@pytest.fixture(autouse=True)
def agent_models_never_ask_the_real_chat(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The model list is read from the live chat app; tests get the built-in list
    unless they pass their own fetcher, so no run depends on the chat being up."""

    def _chat_not_reachable() -> dict:
        raise OSError("tests do not reach the chat app")

    monkeypatch.setattr(models, "_fetch_chat_catalog", _chat_not_reachable)
    models.reset_cache()
    yield
    models.reset_cache()


@pytest.fixture(autouse=True)
def repo_images_kept_out_of_the_real_data_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the cache of PR-body images at a throwaway directory for every test (the
    path is relative to the cwd, the live data dir when the suite runs from the repo root)."""
    monkeypatch.setattr(github, "IMAGE_CACHE", tmp_path_factory.mktemp("images"))


@pytest.fixture(autouse=True)
def marks_are_not_carried_in_the_background(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list routes start a background check of stale marks against GitHub; tests
    of those routes leave it out (``carry_test.py`` drives the check directly)."""
    monkeypatch.setattr(carry, "carry_soon", lambda _payload: None)
    carry._checked.clear()
