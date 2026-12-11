"""Unit tests for pr_review.drafts -- unsubmitted review comments kept on disk.

``DRAFTS_DIR`` is pointed at a throwaway directory for every test by the app's
``conftest.py``.
"""

import pytest

from pr_review import drafts

_REPO = "octo/demo"
_ONE = {"path": "a.py", "line": 3, "side": "RIGHT", "body": "why this?"}


def test_no_drafts_reads_as_an_empty_list() -> None:
    assert drafts.load(_REPO, 1) == []


def test_saved_drafts_come_back_and_stay_per_pr() -> None:
    drafts.save(_REPO, 1, [_ONE, {**_ONE, "line": 9, "side": "LEFT"}])
    assert drafts.load(_REPO, 1) == [_ONE, {**_ONE, "line": 9, "side": "LEFT"}]
    assert drafts.load(_REPO, 2) == []


def test_saving_an_empty_list_removes_the_file() -> None:
    drafts.save(_REPO, 1, [_ONE])
    drafts.save(_REPO, 1, [])
    assert drafts.load(_REPO, 1) == []
    assert not list(drafts.DRAFTS_DIR.glob("*.json"))


def test_only_the_comment_fields_are_kept() -> None:
    assert drafts.save(_REPO, 1, [{**_ONE, "extra": "x"}]) == [_ONE]


@pytest.mark.parametrize("bad", [
    {"line": 3, "side": "RIGHT", "body": "x"},
    {**_ONE, "line": 0},
    {**_ONE, "line": True},
    {**_ONE, "side": "MIDDLE"},
    {**_ONE, "body": "  "},
    "not a comment",
])
def test_a_malformed_draft_is_refused_and_nothing_is_written(bad: object) -> None:
    drafts.save(_REPO, 1, [_ONE])
    with pytest.raises(drafts.DraftError):
        drafts.save(_REPO, 1, [_ONE, bad])
    assert drafts.load(_REPO, 1) == [_ONE]
