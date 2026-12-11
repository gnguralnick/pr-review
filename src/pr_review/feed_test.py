"""The shared PR feed: one list fetch, reused by the work list while it is young."""

import pytest
from flask.testing import FlaskClient

from pr_review import feed, github, marks, slack

_SHARE = {"permalink": "https://slack.example/p1", "ts": "1785500000.000000", "posted_at": "2026-08-01T00:00:00+00:00"}


def _row(n: int) -> dict:
    return {"repo": "o/r", "number": n, "title": f"pr {n}", "is_mine": True, "status": {"repo": "o/r", "number": n}}


@pytest.fixture
def github_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def list_prs(viewer: str, *a, **k) -> dict:
        calls.append("list")
        return {"viewer": viewer, "authored": [_row(7), _row(8)], "review_requested": [_row(9)], "tracked": [], "known_repos": ["o/r"]}

    def list_merged(viewer: str, since: str, *a, **k) -> list[dict]:
        calls.append(f"merged {since}")
        return [_row(3)]

    def get_viewer(*a, **k) -> str:
        calls.append("viewer")
        return "me"

    monkeypatch.setattr(github, "list_prs", list_prs)
    monkeypatch.setattr(github, "list_merged", list_merged)
    monkeypatch.setattr(github, "get_viewer", get_viewer)
    found = slack.Shares({"o/r#7": _SHARE}, True, {"o/r#7": [_SHARE]})
    monkeypatch.setattr(slack, "shares", lambda *a, **k: found)
    return calls


def test_the_work_list_reuses_the_list_the_page_just_fetched(github_calls: list[str]) -> None:
    feed.fresh_list(now=1000.0)
    feed.current_list(now=1000.0 + feed.MAX_AGE_SECONDS - 1)
    assert github_calls.count("list") == 1
    feed.current_list(now=1000.0 + feed.MAX_AGE_SECONDS + 1)
    assert github_calls.count("list") == 2
    assert github_calls.count("viewer") == 1, "the viewer is asked once, not per fetch"


def test_a_returned_list_cannot_change_the_shared_one(github_calls: list[str]) -> None:
    feed.fresh_list(now=1000.0)["authored"].clear()
    assert len(feed.current_list(now=1000.0)["authored"]) == 2


def test_feed_carries_your_open_and_merged_prs_with_their_review_post(github_calls: list[str]) -> None:
    out = feed.feed("2026-10-01")
    assert [r["number"] for r in out["open"]] == [7, 8]  # only your own PRs
    assert [r["number"] for r in out["merged"]] == [3]
    assert out["open"][0]["slack_share"]["permalink"] == _SHARE["permalink"]
    assert out["open"][1]["slack_share"] is None and out["slack_known"] is True
    feed.feed("2026-10-01")
    assert github_calls.count("merged 2026-10-01") == 1


def test_a_fresh_feed_refetches_everything_even_while_young(
    github_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    forced = []
    found = slack.Shares({}, True, {})
    monkeypatch.setattr(slack, "shares", lambda *a, force=False, **k: forced.append(force) or found)
    feed.feed("2026-10-01")
    feed.feed("2026-10-01", fresh=True)
    assert github_calls.count("list") == 2 and github_calls.count("merged 2026-10-01") == 2
    assert forced == [False, True]


def test_feed_drops_a_post_once_the_pr_is_taken_out_of_review(github_calls: list[str]) -> None:
    marks.set_back_to_work("o/r", 7, True)
    assert feed.feed("2026-10-01")["open"][0]["slack_share"] is None


def test_feed_route_needs_a_date_and_carries_marks(client: FlaskClient, github_calls: list[str]) -> None:
    assert client.get("/api/feed").status_code == 400
    marks.set_mark("o/r", 7, "reviewed", "abc")
    out = client.get("/api/feed?merged_since=2026-10-01").get_json()
    assert out["marks"]["o/r#7"]["reviewed"]["sha"] == "abc" and out["channel"] == slack.CHANNEL


def test_pr_states_route_refuses_what_is_not_a_pr(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/api/feed/pr-states", json={"prs": ["nope"]}).status_code == 400
    monkeypatch.setattr(github, "pr_states", lambda keys, *a, **k: {f"{r}#{n}": {"state": "MERGED"} for r, n in keys})
    out = client.post("/api/feed/pr-states", json={"prs": ["o/r#7"]}).get_json()
    assert out == {"o/r#7": {"state": "MERGED"}}
