"""Unit tests for pr_review.marks -- the viewer's own review marks and visits.

``MARKS_PATH`` is pointed at a throwaway file for every test by the app's
``conftest.py``, so these read and write a real file on disk.
"""

import json

import pytest

from pr_review import marks

_REPO = "octo/demo"


def _stored() -> dict:
    return json.loads(marks.MARKS_PATH.read_text())


def test_nothing_stored_reads_as_no_marks() -> None:
    assert marks.load_all() == {}


def test_a_mark_records_the_commit_it_was_made_at() -> None:
    entry = marks.set_mark(_REPO, 7, "reviewed", "abc123")
    assert entry["reviewed"]["sha"] == "abc123"
    assert entry["reviewed"]["at"]
    assert entry["tested"] is None and entry["visits"] == []
    assert _stored() == {f"{_REPO}#7": entry}


def test_clearing_a_mark_leaves_the_other_one_alone() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "abc123")
    marks.set_mark(_REPO, 7, "tested", "abc123")
    entry = marks.set_mark(_REPO, 7, "reviewed", None)
    assert entry["reviewed"] is None
    assert entry["tested"]["sha"] == "abc123"
    assert marks.load_all()[f"{_REPO}#7"] == entry


def test_marking_again_at_a_new_commit_replaces_the_old_one() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "old")
    assert marks.set_mark(_REPO, 7, "reviewed", "new")["reviewed"]["sha"] == "new"


def test_marks_on_different_prs_are_kept_apart() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "a")
    marks.set_mark(_REPO, 8, "tested", "b")
    marks.set_mark("octo/other", 7, "tested", "c")
    stored = marks.load_all()
    assert stored[f"{_REPO}#7"]["reviewed"]["sha"] == "a" and stored[f"{_REPO}#7"]["tested"] is None
    assert stored[f"{_REPO}#8"]["tested"]["sha"] == "b"
    assert stored["octo/other#7"]["tested"]["sha"] == "c"


def test_an_unknown_mark_is_refused_and_nothing_is_written() -> None:
    with pytest.raises(marks.MarkError):
        marks.set_mark(_REPO, 7, "approved", "abc")
    assert not marks.MARKS_PATH.exists()


def test_a_visit_keeps_the_first_time_a_commit_was_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter(["2026-09-01T00:00:00+00:00", "2026-09-02T00:00:00+00:00"])
    monkeypatch.setattr(marks, "_now", lambda: next(clock))
    marks.record_visit(_REPO, 7, "a")
    again = marks.record_visit(_REPO, 7, "a")["visits"]
    assert again == [{"sha": "a", "at": "2026-09-01T00:00:00+00:00"}]


def test_a_new_commit_adds_a_visit_and_returning_to_an_old_one_moves_it_last() -> None:
    marks.record_visit(_REPO, 7, "a")
    marks.record_visit(_REPO, 7, "b")
    visits = marks.record_visit(_REPO, 7, "a")["visits"]
    assert [v["sha"] for v in visits] == ["b", "a"]


def test_visits_keep_only_the_most_recent_twenty() -> None:
    for n in range(25):
        marks.record_visit(_REPO, 7, f"sha{n}")
    visits = marks.load_all()[f"{_REPO}#7"]["visits"]
    assert [v["sha"] for v in visits] == [f"sha{n}" for n in range(5, 25)]


def test_a_visit_keeps_the_marks_already_there() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "a")
    entry = marks.record_visit(_REPO, 7, "b")
    assert entry["reviewed"]["sha"] == "a"


def test_a_corrupt_file_reads_as_no_marks_and_the_next_write_replaces_it() -> None:
    marks.MARKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    marks.MARKS_PATH.write_text("{not json")
    assert marks.load_all() == {}
    marks.set_mark(_REPO, 7, "reviewed", "a")
    assert list(_stored()) == [f"{_REPO}#7"]


def test_a_write_leaves_no_temporary_file_behind() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "a")
    assert [p.name for p in marks.MARKS_PATH.parent.iterdir()] == ["marks.json"]


def test_the_file_keeps_only_the_most_recently_touched_prs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(marks, "_MAX_PRS", 3)
    clock = iter(f"2026-09-{day:02d}T00:00:00+00:00" for day in range(1, 29))
    monkeypatch.setattr(marks, "_now", lambda: next(clock))
    marks.set_mark(_REPO, 1, "reviewed", "a")  # oldest
    marks.record_visit(_REPO, 2, "a")
    marks.record_visit(_REPO, 3, "a")
    marks.set_mark(_REPO, 1, "tested", "a")  # touched again: now the newest
    marks.record_visit(_REPO, 4, "a")
    assert sorted(marks.load_all()) == [f"{_REPO}#1", f"{_REPO}#3", f"{_REPO}#4"]
