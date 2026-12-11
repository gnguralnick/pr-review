"""Unit tests for pr_review.settings: the environment, then the file, then the default."""

import json

import pytest

from pr_review import settings


def test_a_value_comes_from_the_settings_file(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PR_REVIEW_TEST_SETTING", raising=False)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"slack_channel": " eng-reviews "}))
    assert settings.value("slack_channel", "PR_REVIEW_TEST_SETTING", path=path) == "eng-reviews"


def test_the_environment_overrides_the_file(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"slack_channel": "eng-reviews"}))
    monkeypatch.setenv("PR_REVIEW_TEST_SETTING", "other")
    assert settings.value("slack_channel", "PR_REVIEW_TEST_SETTING", path=path) == "other"


@pytest.mark.parametrize("content", [None, "not json", "[]", '{"slack_channel": 3}', '{"slack_channel": "  "}'])
def test_a_missing_or_unusable_value_is_the_default(tmp_path, monkeypatch: pytest.MonkeyPatch, content: str | None) -> None:
    monkeypatch.delenv("PR_REVIEW_TEST_SETTING", raising=False)
    path = tmp_path / "settings.json"
    if content is not None:
        path.write_text(content)
    assert settings.value("slack_channel", "PR_REVIEW_TEST_SETTING", default="me", path=path) == "me"
