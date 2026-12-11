"""Unit tests for pr_review.carry -- a review mark kept current across base-branch merges."""

from pr_review import carry, marks

_REPO = "octo/demo"


def _payload(head: str, state: str = "open") -> dict:
    return {"open": [{"repo": _REPO, "number": 7, "state": state, "status": {"head_sha": head}}]}


def test_a_mark_made_at_an_older_head_is_stale() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "old")
    marks.set_mark(_REPO, 7, "tested", "old")
    assert carry.stale_marks(_payload("new"), marks.load_all()) == [(_REPO, 7, "reviewed", "old", "new")]
    assert carry.stale_marks(_payload("old"), marks.load_all()) == []
    assert carry.stale_marks(_payload("new", state="merged"), marks.load_all()) == []


def test_a_merge_that_changed_none_of_the_prs_work_moves_the_mark_to_the_new_head() -> None:
    made = marks.set_mark(_REPO, 7, "reviewed", "old")["reviewed"]
    asked = []
    carried = carry.carry([(_REPO, 7, "reviewed", "old", "new")], lambda *a: asked.append(a) or [])
    assert carried == [f"{_REPO}#7"] and asked == [(_REPO, 7, "old", "new")]
    mark = marks.load_all()[f"{_REPO}#7"]["reviewed"]
    assert mark == {"sha": "new", "at": made["at"], "carried_from": ["old"]}
    assert carry.stale_marks(_payload("new"), marks.load_all()) == []


def test_real_changes_leave_the_mark_stale_and_are_not_checked_twice() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "old")
    calls = []
    changed = lambda *a: calls.append(a) or [{"path": "a.py"}]  # noqa: E731
    assert carry.carry([(_REPO, 7, "reviewed", "old", "new")], changed) == []
    assert carry.carry([(_REPO, 7, "reviewed", "old", "new")], changed) == []
    assert len(calls) == 1
    assert marks.load_all()[f"{_REPO}#7"]["reviewed"]["sha"] == "old"


def test_one_failed_check_does_not_stop_the_others() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "old")
    marks.set_mark(_REPO, 8, "reviewed", "old8")

    def changed(_repo: str, number: int, _old: str, _new: str) -> list:
        if number == 7:
            raise RuntimeError("GitHub is down")
        return []

    stale = [(_REPO, 7, "reviewed", "old", "new"), (_REPO, 8, "reviewed", "old8", "new8")]
    assert carry.carry(stale, changed) == [f"{_REPO}#8"]
    assert marks.load_all()[f"{_REPO}#7"]["reviewed"]["sha"] == "old"


def test_a_mark_changed_meanwhile_is_not_overwritten() -> None:
    marks.set_mark(_REPO, 7, "reviewed", "newer")
    assert marks.carry_forward(_REPO, 7, "reviewed", "old", "new") is False
    assert marks.load_all()[f"{_REPO}#7"]["reviewed"]["sha"] == "newer"
