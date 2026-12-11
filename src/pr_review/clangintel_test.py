"""Tests for pr_review.clangintel (clangd-backed C/C++ intelligence).

clangd ships as this app's own dependency, so these drive a real clangd over a
tiny prepared tree in ``tmp_path`` -- the protocol handling is the thing most
likely to break, and a fake server would not exercise it.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from pr_review import clangintel, prepare
from pr_review.github import RepoTree

_HEADER = "/* Add two numbers. */\nint add(int a, int b);\n"
_ADD = '#include "add.h"\n\nint add(int a, int b)\n{\n    return a + b;\n}\n'
_MAIN = '#include "add.h"\n\nint main(void)\n{\n    return add(1, 2);\n}\n'


@pytest.fixture(autouse=True)
def no_clangd_outlives_its_test() -> Iterator[None]:
    yield
    clangintel.reset()


def _prepared_tree(tmp_path: Path, database_root: str | None = None) -> RepoTree:
    """A checkout (``<entry>/src``) prepared the way the prepare agent leaves it:
    a compilation database under ``.pr-review-prep`` and a ready status naming it.
    ``database_root`` writes the database against another checkout's path, as a
    prep reused from a sibling checkout would be."""
    root = tmp_path / "entry" / "src"
    root.mkdir(parents=True)
    for name, text in {"add.h": _HEADER, "add.c": _ADD, "main.c": _MAIN}.items():
        (root / name).write_text(text)
    written_for = database_root or str(root.resolve())
    prep = root / prepare.PREP_DIRNAME
    prep.mkdir()
    (prep / "compile_commands.json").write_text(
        json.dumps(
            [
                {"directory": written_for, "file": f"{written_for}/{name}", "arguments": ["cc", "-std=c99", "-c", name]}
                for name in ("add.c", "main.c")
            ]
        )
    )
    (prep / "status.json").write_text(
        json.dumps({"state": "ready", "compile_commands_dir": prepare.PREP_DIRNAME, "compile_roots": [written_for]})
    )
    return RepoTree(repo="octocat/hello", sha="a" * 40, root=root)


def test_hover_answers_from_clangd_with_the_header_comment(tmp_path: Path) -> None:
    tree = _prepared_tree(tmp_path)
    result = clangintel.hover(tree, "main.c", 5, 13)
    assert result is not None
    assert "function `add`" in result["contents"]
    assert "Add two numbers." in result["contents"]


def test_definition_from_the_prototype_reaches_the_body(tmp_path: Path) -> None:
    tree = _prepared_tree(tmp_path)
    result = clangintel.definition(tree, "add.h", 2, 5)
    assert result is not None
    assert (result["in_repo"], result["path"], result["line"], result["name"]) == (True, "add.c", 3, "add")


def test_a_database_written_for_another_checkout_is_rewritten_to_this_one(tmp_path: Path) -> None:
    tree = _prepared_tree(tmp_path, database_root="/elsewhere/checkout")
    result = clangintel.definition(tree, "add.h", 2, 5)
    assert result is not None and (result["path"], result["line"]) == ("add.c", 3)
    copy = json.loads((tree.root.parent / ".pr-review-clangd" / "compile_commands.json").read_text())
    assert all(entry["directory"] == str(tree.root.resolve()) for entry in copy)
    # The prep itself (possibly shared through the store) is left as written.
    assert "/elsewhere/checkout" in (tree.root / prepare.PREP_DIRNAME / "compile_commands.json").read_text()


def test_system_header_definition_is_reported_outside_the_repo(tmp_path: Path) -> None:
    tree = _prepared_tree(tmp_path)
    (tree.root / "main.c").write_text('#include <stddef.h>\n#include "add.h"\n\nint main(void)\n{\n    size_t n = 0;\n    return add(1, (int)n);\n}\n')
    result = clangintel.definition(tree, "main.c", 6, 6)
    assert result is not None
    assert result["in_repo"] is False and result["path"].endswith(".h")


def test_unprepared_tree_non_c_file_and_escape_return_none(tmp_path: Path) -> None:
    tree = _prepared_tree(tmp_path)
    assert clangintel.hover(tree, "notes.py", 1, 1) is None
    assert clangintel.hover(tree, "../outside.c", 1, 1) is None
    (tree.root / prepare.PREP_DIRNAME / "status.json").write_text(json.dumps({"state": "ready"}))
    clangintel.reset()
    assert clangintel.hover(tree, "main.c", 5, 13) is None


def test_forget_stops_clangd_and_removes_its_workdir(tmp_path: Path) -> None:
    tree = _prepared_tree(tmp_path)
    assert clangintel.hover(tree, "main.c", 5, 13) is not None
    workdir = tree.root.parent / ".pr-review-clangd"
    assert workdir.is_dir()
    clangintel.forget(tree)
    assert not workdir.exists()
    assert str(tree.root) not in clangintel._servers
