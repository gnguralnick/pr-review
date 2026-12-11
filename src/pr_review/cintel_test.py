"""Unit tests for pr_review.cintel (tree-sitter C/C++ hover and go-to-definition).

These parse small C trees built in ``tmp_path`` for real (ripgrep included) --
no network and no GitHub access are involved.
"""

from pathlib import Path

from pr_review import cintel
from pr_review.testing import write_tree

_HEADER = """\
#ifndef KILL_H
#define KILL_H

#define MAX_VICTIMS 4

typedef struct {
    /* seconds to wait before killing */
    int grace;
    char* prehook; // script run before the kill
} kill_args_t;

enum signal_kind { SOFT, HARD };

/* Kill the victim and wait for it to exit. */
void kill_process(const kill_args_t* args, int sig);

#endif
"""

_SOURCE = """\
#include "kill.h"

static int counter = 0;

void kill_process(const kill_args_t* args, int sig)
{
    int waited = args->grace;
    counter += waited + sig + MAX_VICTIMS + HARD;
}
"""

_MAIN = """\
#include <stdio.h>
#include "kill.h"

static void helper(int n) { (void)n; }

int main(void)
{
    kill_args_t args = { 0 };
    kill_process(&args, 9);
    helper(args.grace);
    return 0;
}
"""


def _tree(tmp_path: Path):
    return write_tree(tmp_path, {"kill.h": _HEADER, "kill.c": _SOURCE, "main.c": _MAIN})


def _col(text: str, line: int, word: str) -> int:
    """1-based column of ``word`` on 1-based ``line`` of ``text`` (one char in)."""
    return text.splitlines()[line - 1].index(word) + 2


def test_definition_from_call_jumps_to_body_in_other_file(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    result = cintel.definition(tree, "main.c", 9, _col(_MAIN, 9, "kill_process"))
    assert result is not None
    assert (result["path"], result["line"], result["type"]) == ("kill.c", 5, "function")


def test_definition_from_prototype_jumps_to_the_body(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    result = cintel.definition(tree, "kill.h", 15, _col(_HEADER, 15, "kill_process"))
    assert result is not None
    assert (result["path"], result["line"]) == ("kill.c", 5)


def test_hover_on_call_shows_signature_and_borrows_prototype_doc(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    result = cintel.hover(tree, "main.c", 9, _col(_MAIN, 9, "kill_process"))
    assert result is not None
    contents = result["contents"]
    assert "void kill_process(const kill_args_t* args, int sig)" in contents
    # The comment lives on the header prototype, not on the definition.
    assert "Kill the victim and wait for it to exit." in contents
    # The body is not part of the signature.
    assert "counter +=" not in contents


def test_typedef_struct_hover_and_definition(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    col = _col(_MAIN, 8, "kill_args_t")
    result = cintel.definition(tree, "main.c", 8, col)
    assert result is not None
    assert (result["path"], result["line"], result["type"]) == ("kill.h", 10, "typedef")
    hover = cintel.hover(tree, "main.c", 8, col)
    assert hover is not None and "int grace;" in hover["contents"]


def test_field_resolves_with_its_comment(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    result = cintel.hover(tree, "kill.c", 7, _col(_SOURCE, 7, "grace"))
    assert result is not None
    assert "int grace;" in result["contents"]
    assert "seconds to wait before killing" in result["contents"]
    definition = cintel.definition(tree, "main.c", 10, _col(_MAIN, 10, "grace"))
    assert definition is not None
    assert (definition["path"], definition["line"], definition["type"]) == ("kill.h", 8, "field")


def test_trailing_comment_is_used_when_nothing_is_above(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    result = cintel.hover(tree, "kill.h", 9, _col(_HEADER, 9, "prehook"))
    assert result is not None
    assert "script run before the kill" in result["contents"]


def test_macro_and_enumerator_resolve_across_files(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    macro = cintel.definition(tree, "kill.c", 8, _col(_SOURCE, 8, "MAX_VICTIMS"))
    assert macro is not None and (macro["path"], macro["line"], macro["type"]) == ("kill.h", 4, "macro")
    enumerator = cintel.hover(tree, "kill.c", 8, _col(_SOURCE, 8, "HARD"))
    assert enumerator is not None and "enum signal_kind" in enumerator["contents"]


def test_locals_and_parameters_resolve_in_scope(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    local = cintel.definition(tree, "kill.c", 8, _col(_SOURCE, 8, "waited"))
    assert local is not None and (local["path"], local["line"], local["type"]) == ("kill.c", 7, "local")
    param = cintel.definition(tree, "kill.c", 8, _col(_SOURCE, 8, "sig"))
    assert param is not None and (param["line"], param["type"]) == (5, "parameter")
    static_global = cintel.definition(tree, "kill.c", 8, _col(_SOURCE, 8, "counter"))
    assert static_global is not None and (static_global["line"], static_global["type"]) == (3, "variable")


def test_static_function_in_this_file_wins(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {**{"kill.h": _HEADER, "kill.c": _SOURCE, "main.c": _MAIN}, "other.c": "void helper(int n) {}\n"})
    result = cintel.definition(tree, "main.c", 10, _col(_MAIN, 10, "helper"))
    assert result is not None and (result["path"], result["line"]) == ("main.c", 4)


def test_include_line_opens_the_header(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    result = cintel.definition(tree, "main.c", 2, _col(_MAIN, 2, "kill.h"))
    assert result is not None
    assert (result["path"], result["line"], result["type"]) == ("kill.h", 1, "file")
    # A system header is not in the tree: nothing to open.
    assert cintel.definition(tree, "main.c", 1, _col(_MAIN, 1, "stdio.h")) is None


def test_cpp_method_resolves(tmp_path: Path) -> None:
    source = "namespace ns {\nclass Widget {\n public:\n  int size() const { return 1; }\n};\n}\nint f(ns::Widget w) { return w.size(); }\n"
    tree = write_tree(tmp_path, {"w.cpp": source})
    result = cintel.definition(tree, "w.cpp", 7, _col(source, 7, "size"))
    assert result is not None and (result["line"], result["type"]) == (4, "method")


def test_non_c_file_path_escape_and_missing_file_return_none(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"mod.py": "x = 1\n", "a.c": "int x;\n"})
    assert cintel.hover(tree, "mod.py", 1, 1) is None
    assert cintel.hover(tree, "../outside.c", 1, 1) is None
    assert cintel.definition(tree, "nope.c", 1, 1) is None


def test_handles_covers_c_family_extensions() -> None:
    assert all(cintel.handles(p) for p in ("a.c", "a.h", "a.cpp", "a.hpp", "a.cc", "dir/a.hh"))
    assert not any(cintel.handles(p) for p in ("a.py", "a.ts", "Makefile", "a.cs"))
