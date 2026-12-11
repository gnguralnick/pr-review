"""Unit tests for pr_review.slack.

The ``latchkey curl`` transport is injected as a :class:`FakeCurl`, so no test
makes a real Slack call. The cache and the raw dump are written for real, into a
``tmp_path`` the test has chdir'd to -- the paths are cwd-relative, so a test
that skipped the chdir would be writing into the live store.
"""

import json
from datetime import datetime, timezone

import pytest

from pr_review import github, marks, slack
from pr_review.testing import json_route, make_curl


def _post(ts: str, text: str, permalink: str = "https://slack.example/p1") -> dict:
    return {"ts": ts, "text": text, "permalink": permalink}


def _response(*posts: dict) -> dict:
    return {"ok": True, "messages": {"total": len(posts), "matches": list(posts)}}


def _curl_for(*posts: dict):
    # An empty search asks for the channel's current name; here it was never renamed.
    channel = {"ok": True, "channel": {"id": slack.CHANNEL_ID, "name": slack.CHANNEL}}
    return json_route({"search.messages": _response(*posts), "conversations.info": channel})


@pytest.fixture(autouse=True)
def in_tmp_workspace(tmp_path, monkeypatch) -> None:
    """Every test writes its cache under its own tmp dir, never the live store."""
    monkeypatch.chdir(tmp_path)


# --- the query ---


def test_query_scopes_to_the_channel_the_author_and_pr_links() -> None:
    assert slack.query() == f"in:#{slack.CHANNEL} from:{slack.AUTHOR} github.com"


# --- parsing a search response ---


def test_parse_shares_keys_every_pr_linked_in_one_post() -> None:
    """One post can batch several PRs; each of them is shared by it."""
    table = slack.parse_shares(
        _response(
            _post(
                "1785527225.712129",
                "fun fixes:\n"
                "- <https://github.com/imbue-ai/mngr-internal/pull/1313|link> faster commands\n"
                "- <https://github.com/imbue-ai/default-workspace-template/pull/99|link> the twin",
            )
        )
    )
    assert set(table) == {"imbue-ai/mngr-internal#1313", "imbue-ai/default-workspace-template#99"}
    share = table["imbue-ai/mngr-internal#1313"]
    assert share["permalink"] == "https://slack.example/p1"
    assert share["channel"] == slack.CHANNEL
    assert share["posted_at"].startswith("2026-")


def test_parse_shares_keeps_the_earliest_post_for_a_pr() -> None:
    """Re-posting a PR does not move when it was first sent out."""
    table = slack.parse_shares(
        _response(
            _post("1785600000.000000", "bump https://github.com/o/r/pull/7", "https://slack.example/later"),
            _post("1785500000.000000", "new https://github.com/o/r/pull/7", "https://slack.example/first"),
        )
    )
    assert table["o/r#7"]["permalink"] == "https://slack.example/first"


def test_parse_shares_ignores_a_post_with_no_pr_link() -> None:
    assert slack.parse_shares(_response(_post("1785500000.000000", "no links here"))) == {}


def test_parse_shares_survives_a_response_with_no_matches() -> None:
    assert slack.parse_shares({"ok": True}) == {}


# --- fetching ---


def test_fetch_raw_rejects_a_response_slack_marked_unsuccessful() -> None:
    curl = json_route({"search.messages": {"ok": False, "error": "not_authed"}})
    with pytest.raises(slack.SlackError, match="not_authed"):
        slack.fetch_raw(curl)


def test_fetch_raw_rejects_a_non_json_body() -> None:
    curl = make_curl({"search.messages": b"<html>nope</html>"})
    with pytest.raises(slack.SlackError, match="non-JSON"):
        slack.fetch_raw(curl)


def test_fetch_raw_wraps_a_transport_failure() -> None:
    def failing(args: list[str]) -> bytes:
        raise github.GitHubError("latchkey curl failed (7)")

    with pytest.raises(slack.SlackError, match="Slack search failed"):
        slack.fetch_raw(failing)


def test_fetch_raw_sends_the_query_and_a_timeout() -> None:
    curl = _curl_for()
    slack.fetch_raw(curl)
    args = curl.calls[0]
    assert "--max-time" in args
    assert "search.messages" in args[-1]
    assert "in%3A%23" in args[-1]  # the channel scope, url-encoded


# --- the cached table ---


def test_shares_serves_the_cached_table_within_the_ttl() -> None:
    curl = _curl_for(_post("1785500000.000000", "https://github.com/o/r/pull/7"))
    first = slack.shares(curl, now=1000.0)
    second = slack.shares(curl, now=1000.0 + slack.TTL_SECONDS - 1)
    assert first == second
    assert set(first.table) == {"o/r#7"}
    assert len(curl.calls) == 1, "a cached table must not cost a second Slack call"


def test_shares_refetches_once_the_ttl_has_passed() -> None:
    curl = _curl_for(_post("1785500000.000000", "https://github.com/o/r/pull/7"))
    slack.shares(curl, now=1000.0)
    slack.shares(curl, now=1000.0 + slack.TTL_SECONDS + 1)
    assert len(curl.calls) == 2


def test_shares_refetches_when_the_channel_changes(monkeypatch) -> None:
    """A cache built from a different query is not an answer to this one."""
    curl = _curl_for(_post("1785500000.000000", "https://github.com/o/r/pull/7"))
    slack.shares(curl, now=1000.0)
    monkeypatch.setattr(slack, "CHANNEL", "some-other-channel")
    slack.shares(curl, now=1000.0)
    assert len(curl.calls) == 2


def test_shares_keeps_the_last_good_answer_when_slack_fails() -> None:
    """A Slack outage costs the dashboard a fresh answer, not the badge."""
    good = _curl_for(_post("1785500000.000000", "https://github.com/o/r/pull/7"))
    slack.shares(good, now=1000.0)
    broken = json_route({"search.messages": {"ok": False, "error": "ratelimited"}})
    stale = slack.shares(broken, now=1000.0 + slack.TTL_SECONDS + 1)
    assert set(stale.table) == {"o/r#7"}
    assert stale.known is True, "a stale table is still an answer about what was shared"


def test_shares_reports_no_answer_when_slack_has_never_answered() -> None:
    """The distinction the unsent badge rests on: an empty table that is an
    answer, versus no answer at all. Conflating them marks every PR unsent."""
    broken = json_route({"search.messages": {"ok": False, "error": "not_authed"}})
    assert slack.shares(broken, now=1000.0) == slack.UNKNOWN


def test_shares_reports_an_answer_when_slack_says_nothing_was_shared() -> None:
    assert slack.shares(_curl_for(), now=1000.0) == slack.Shares({}, True, {})


def test_shares_keeps_the_raw_search_response_on_disk() -> None:
    """The record the badge was derived from stays inspectable without a refetch."""
    post = _post("1785500000.000000", "https://github.com/o/r/pull/7")
    slack.shares(_curl_for(post), now=1000.0)
    raw = json.loads(slack.RAW_PATH.read_text())
    assert raw["messages"]["matches"] == [post]


# --- annotation ---


def _found() -> slack.Shares:
    return slack.Shares({"o/r#7": {"permalink": "https://slack.example/p1", "posted_at": "2026-09-01T00:00:00+00:00"}}, True)


def test_annotate_status_attaches_the_share_for_that_pr() -> None:
    status = slack.annotate_status({"repo": "o/r", "number": 7}, _found())
    assert status["slack_share"]["permalink"] == "https://slack.example/p1"
    assert status["slack_known"] is True


def test_annotate_status_marks_an_unshared_pr_explicitly() -> None:
    """``None`` rather than a missing key: 'not shared' is an answer, not a gap."""
    assert slack.annotate_status({"repo": "o/r", "number": 8}, _found())["slack_share"] is None


def test_annotate_status_does_not_call_an_unreachable_slack_an_unshared_pr() -> None:
    """Both fields together are what let the frontend tell 'not sent' from
    'we do not know' -- the share alone reads the same either way."""
    status = slack.annotate_status({"repo": "o/r", "number": 7}, slack.UNKNOWN)
    assert status["slack_share"] is None
    assert status["slack_known"] is False


def test_annotate_list_reaches_every_bucket_and_each_rows_status() -> None:
    payload = {
        "authored": [{"repo": "o/r", "number": 7, "status": {"repo": "o/r", "number": 7}}],
        "review_requested": [{"repo": "o/r", "number": 8, "status": {"repo": "o/r", "number": 8}}],
        "tracked": [{"repo": "o/r", "number": 7}],
    }
    annotated = slack.annotate_list(payload, _found())
    assert annotated["authored"][0]["status"]["slack_share"]["permalink"] == "https://slack.example/p1"
    assert annotated["authored"][0]["slack_share"]["permalink"] == "https://slack.example/p1"
    assert annotated["authored"][0]["status"]["slack_known"] is True
    assert annotated["review_requested"][0]["status"]["slack_share"] is None
    # a tracked row has no status yet, so the share has to ride on the row itself
    assert annotated["tracked"][0]["slack_share"]["permalink"] == "https://slack.example/p1"


def test_annotate_list_tolerates_a_payload_missing_a_bucket() -> None:
    payload = {"authored": [{"repo": "o/r", "number": 7}]}
    assert slack.annotate_list(payload, _found())["authored"][0]["slack_share"] is not None


# --- taking a PR back out of review ---

_FIRST, _AGAIN = "1785500000.000000", "1785600000.000000"  # the repost is a day later


def _two_posts() -> slack.Shares:
    curl = _curl_for(
        _post(_AGAIN, "again https://github.com/o/r/pull/7"),
        _post(_FIRST, "https://github.com/o/r/pull/7"),
    )
    return slack.shares(curl, now=1000.0)


def _iso(ts: str) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()


def test_parse_posts_keeps_every_post_of_a_pr_earliest_first() -> None:
    found = _two_posts()
    assert found.posts is not None
    posts = found.posts["o/r#7"]
    assert [p["ts"] for p in posts] == [_FIRST, _AGAIN]


def test_a_pr_taken_out_of_review_drops_the_post_that_put_it_there() -> None:
    curl = _curl_for(_post(_FIRST, "https://github.com/o/r/pull/7"))
    found = slack.shares(curl, now=1000.0)
    marks.set_back_to_work("o/r", 7, True)
    assert slack.annotate_status({"repo": "o/r", "number": 7}, found)["slack_share"] is None


def test_posting_a_pr_again_after_taking_it_out_puts_it_back_in_review() -> None:
    found = _two_posts()
    at = _iso("1785550000")  # between the two posts
    later, first = slack.current_share(found, "o/r#7", at), slack.current_share(found, "o/r#7", None)
    assert later is not None and later["ts"] == _AGAIN
    assert first is not None and first["ts"] == _FIRST


def test_undoing_take_out_of_review_restores_the_first_post() -> None:
    found = _two_posts()
    marks.set_back_to_work("o/r", 7, True)
    marks.set_back_to_work("o/r", 7, False)
    assert slack.annotate_status({"repo": "o/r", "number": 7}, found)["slack_share"]["ts"] == _FIRST


def test_a_cache_from_before_posts_were_kept_is_fetched_again() -> None:
    curl = _curl_for(_post(_FIRST, "https://github.com/o/r/pull/7"))
    slack.shares(curl, now=1000.0)
    cached = json.loads(slack.CACHE_PATH.read_text())
    del cached["posts"]
    slack.CACHE_PATH.write_text(json.dumps(cached))
    assert slack.shares(curl, now=1001.0).posts == {"o/r#7": [slack.parse_shares(json.loads(slack.RAW_PATH.read_text()))["o/r#7"]]}
    assert len(curl.calls) == 2


# --- a renamed channel ---


def test_a_search_that_finds_nothing_follows_a_renamed_channel(monkeypatch) -> None:
    monkeypatch.setattr(slack, "CHANNEL", "old-name")
    post = _post("1785500000.000000", "https://github.com/o/r/pull/7")

    def curl(args: list[str]) -> bytes:
        url = args[-1]
        if "conversations.info" in url:
            assert f"channel={slack.CHANNEL_ID}" in url
            return json.dumps({"ok": True, "channel": {"id": slack.CHANNEL_ID, "name": "new-name"}}).encode()
        found = "in%3A%23new-name" in url
        return json.dumps(_response(post) if found else _response()).encode()

    shares = slack.shares(curl, now=1000.0)
    assert slack.CHANNEL == "new-name" and set(shares.table) == {"o/r#7"}
    assert shares.table["o/r#7"]["channel"] == "new-name"


def test_a_search_that_finds_nothing_stays_put_when_the_lookup_fails(monkeypatch) -> None:
    monkeypatch.setattr(slack, "CHANNEL", "same-name")
    curl = json_route({"search.messages": _response(), "conversations.info": {"ok": False, "error": "channel_not_found"}})
    assert slack.fetch_raw(curl)["messages"]["matches"] == []
    assert slack.CHANNEL == "same-name"
    assert [c[-1].split("?")[0].rsplit("/", 1)[-1] for c in curl.calls] == ["search.messages", "conversations.info"]


# --- no channel set ---


def test_with_no_channel_set_slack_is_never_asked(monkeypatch) -> None:
    monkeypatch.setattr(slack, "CHANNEL", "")

    def never(_args: list[str]) -> bytes:
        raise AssertionError("Slack was asked with no channel set")

    assert slack.shares(never, now=1000.0) is slack.UNKNOWN
