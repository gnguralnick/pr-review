"""Unit tests for pr_review.pyintel (Jedi-backed hover and go-to-definition).

These run Jedi for real against small Python trees built in ``tmp_path`` -- no
network and no GitHub access are involved.
"""

import concurrent.futures as cf
import subprocess
import sys
import threading
from pathlib import Path
from typing import NoReturn

import jedi
import pytest

from pr_review import prepare, pyintel
from pr_review.testing import write_tree


def test_hover_returns_signature_and_docstring(tmp_path: Path) -> None:
    tree = write_tree(
        tmp_path,
        {"mod.py": 'def greet(name: str) -> str:\n    """Say hello to someone."""\n    return "hi " + name\n\n\ngreet("world")\n'},
    )
    # Hover over the ``greet`` call on the last line (1-based line 6, column 1).
    result = pyintel.hover(tree, "mod.py", line=6, column=1)
    assert result is not None
    contents = result["contents"]
    assert "greet" in contents
    assert "Say hello to someone." in contents


def test_hover_returns_none_on_empty_location(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"mod.py": "\n\n"})
    assert pyintel.hover(tree, "mod.py", line=1, column=1) is None


def test_hover_returns_none_for_path_escape(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"mod.py": "x = 1\n"})
    assert pyintel.hover(tree, "../outside.py", line=1, column=1) is None


def test_hover_returns_none_for_missing_file(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"mod.py": "x = 1\n"})
    assert pyintel.hover(tree, "nope.py", line=1, column=1) is None


def test_definition_resolves_in_repo_symbol_across_files(tmp_path: Path) -> None:
    tree = write_tree(
        tmp_path,
        {
            "defs.py": "def helper() -> int:\n    return 1\n",
            "main.py": "from defs import helper\n\nhelper()\n",
        },
    )
    # Go to definition of the ``helper`` call in main.py (1-based line 3, col 1).
    result = pyintel.definition(tree, "main.py", line=3, column=1)
    assert result is not None
    assert result["in_repo"] is True
    assert result["path"] == "defs.py"
    assert result["line"] == 1
    assert result["name"] == "helper"
    assert result["type"] == "function"


def test_definition_returns_none_for_missing_file(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {"main.py": "x = 1\n"})
    assert pyintel.definition(tree, "ghost.py", line=1, column=1) is None


def test_source_roots_include_project_dirs_and_src(tmp_path: Path) -> None:
    tree = write_tree(
        tmp_path,
        {
            "libs/acme/pyproject.toml": "[project]\nname = 'acme'\n",
            "libs/acme/src/acme/__init__.py": "",
            "node_modules/junk/pyproject.toml": "[project]\nname = 'junk'\n",
        },
    )
    roots = pyintel._source_roots(tree)
    assert str(tmp_path.resolve()) in roots
    assert str((tmp_path / "libs/acme").resolve()) in roots
    assert str((tmp_path / "libs/acme/src").resolve()) in roots
    # Installed-artifact dirs are skipped, not treated as source roots.
    assert not any("node_modules" in r for r in roots)


def test_definition_resolves_member_across_package_via_source_root(tmp_path: Path) -> None:
    # A src-layout package where importing `acme.models` requires `libs/acme/src`
    # on the path -- the case a bare Jedi project misses (and that let a stale
    # vendored copy shadow the tree for mngr PRs).
    tree = write_tree(
        tmp_path,
        {
            "libs/acme/pyproject.toml": "[project]\nname = 'acme'\n",
            "libs/acme/src/acme/__init__.py": "",
            "libs/acme/src/acme/models.py": "class Widget:\n    size: int = 0\n",
            "libs/acme/src/acme/use.py": (
                "from acme.models import Widget\n\n\ndef f(w: Widget) -> None:\n    w.size\n"
            ),
        },
    )
    # Go to definition of the `size` member on line 5 (`    w.size`), col 7.
    result = pyintel.definition(tree, "libs/acme/src/acme/use.py", line=5, column=7)
    assert result is not None
    assert result["in_repo"] is True
    assert result["path"] == "libs/acme/src/acme/models.py"
    assert result["name"] == "size"


def test_rich_tier_resolves_third_party_from_prepared_env(tmp_path: Path) -> None:
    # A third-party package the pr-review venv does NOT have: basic tier can't
    # resolve it, the rich tier (the prepared venv as Jedi's environment) can.
    tree = write_tree(tmp_path, {"app.py": "import acmelib\n\nacmelib.gadget\n"})
    # Basic tier: acmelib is nowhere on the path, so it does not resolve.
    assert pyintel.hover(tree, "app.py", line=3, column=11) is None

    # Build a real throwaway venv (offline, no pip) and drop a fake package into it.
    venv = tree.root / prepare.PREP_DIRNAME / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)],
        check=True,
        capture_output=True,
    )
    site = next(venv.glob("lib/python*/site-packages"))
    (site / "acmelib.py").write_text("def gadget() -> int:\n    return 1\n")
    prepare._write_status(
        tree, {"state": "ready", "python_venv": f"{prepare.PREP_DIRNAME}/venv"}
    )
    pyintel._env_cache.clear()  # don't reuse another test's environment

    # Rich tier: acmelib.gadget now resolves through the prepared environment.
    result = pyintel.hover(tree, "app.py", line=3, column=11)
    assert result is not None
    assert "gadget" in result["contents"]


def test_rich_tier_degrades_to_basic_when_venv_invalid(tmp_path: Path) -> None:
    # The tree is marked "ready" with a python_venv, but the interpreter there is a
    # stub Jedi will reject. Rich resolution must degrade to the basic source-roots
    # tier rather than crash: the repo's own code still resolves.
    tree = write_tree(
        tmp_path,
        {
            "pyproject.toml": "[project]\nname = 'acme'\n",
            "src/acme/__init__.py": "",
            "src/acme/models.py": "class Widget:\n    size: int = 0\n",
            "src/acme/use.py": (
                "from acme.models import Widget\n\n\ndef f(w: Widget) -> None:\n    w.size\n"
            ),
        },
    )
    venv_bin = tree.root / prepare.PREP_DIRNAME / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").write_text("#!/bin/sh\nexit 1\n")  # not a real interpreter
    (venv_bin / "python").chmod(0o755)
    prepare._write_status(
        tree, {"state": "ready", "python_venv": f"{prepare.PREP_DIRNAME}/venv"}
    )
    pyintel._env_cache.clear()  # don't reuse another test's environment

    # Falls back to the basic tier: the repo's own member type still resolves.
    result = pyintel.hover(tree, "src/acme/use.py", line=5, column=7)
    assert result is not None
    assert "int" in result["contents"]


def test_hover_resolves_member_type_across_package(tmp_path: Path) -> None:
    tree = write_tree(
        tmp_path,
        {
            "libs/acme/pyproject.toml": "[project]\nname = 'acme'\n",
            "libs/acme/src/acme/__init__.py": "",
            "libs/acme/src/acme/models.py": "class Widget:\n    size: int = 0\n",
            "libs/acme/src/acme/use.py": (
                "from acme.models import Widget\n\n\ndef f(w: Widget) -> None:\n    w.size\n"
            ),
        },
    )
    result = pyintel.hover(tree, "libs/acme/src/acme/use.py", line=5, column=7)
    assert result is not None
    assert "int" in result["contents"]


# --- surviving Jedi's own failures ---
# Jedi is lazy and documents no exception contract: locating a symbol is cheap,
# and the inference that can blow up happens when the result is read. A tooltip
# that fails to resolve must cost the reader nothing -- never a 500.


class _Raiser:
    """A callable that always raises ``exc``, counting its calls."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = {"n": 0}

    def __call__(self) -> NoReturn:
        self.calls["n"] += 1
        raise self.exc


def _raiser(exc: BaseException) -> _Raiser:
    return _Raiser(exc)


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("not enough values to unpack (expected 1, got 0)"),
        KeyError(((), frozenset())),
        IndexError("list index out of range"),
        AttributeError("no attribute"),
        TypeError("bad operand"),
        RecursionError("maximum recursion depth exceeded"),
        jedi.InternalError("jedi broke"),
    ],
)
def test_a_jedi_failure_becomes_no_answer_rather_than_an_error(exc: BaseException) -> None:
    """Every one of these has been seen out of Jedi, or sits next to one that has."""
    assert pyintel._ask_jedi(_raiser(exc), "hover mod.py:1:1") is None


def test_a_failure_that_is_not_jedis_still_escapes() -> None:
    """The guard covers a third-party analyzer, not our own mistakes: a bug in the
    guarded block must stay loud rather than being reported as 'no hover'."""
    with pytest.raises(ZeroDivisionError):
        pyintel._ask_jedi(_raiser(ZeroDivisionError("ours")), "hover mod.py:1:1")


def test_hover_swallows_a_failure_from_the_lazy_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The actual defect: the old guard wrapped ``script.help()``, but help() only
    locates the name -- the inference, and the crash, came later from reading it.
    Anything that raises out of that whole span has to be covered, so the seam
    under test is the one the entry point guards."""
    tree = write_tree(tmp_path, {"mod.py": "def greet(n: str) -> str:\n    return n\n\n\ngreet('x')\n"})
    monkeypatch.setattr(pyintel, "_hover_markdown", _raiser(ValueError("not enough values to unpack")))
    assert pyintel.hover(tree, "mod.py", line=5, column=1) is None


def test_definition_swallows_a_failure_from_the_lazy_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading a result's module_path or type infers it too, so go-to-definition
    needs the same cover the hover path does."""
    tree = write_tree(tmp_path, {"mod.py": "def greet(n: str) -> str:\n    return n\n\n\ngreet('x')\n"})
    monkeypatch.setattr(pyintel, "_definition", _raiser(KeyError(((), frozenset()))))
    assert pyintel.definition(tree, "mod.py", line=5, column=1) is None


def test_a_failure_is_not_asked_twice() -> None:
    """Retrying was tried and removed. A symbol Jedi cannot resolve will not become
    resolvable on an identical second attempt, and inference is the expensive half
    of a hover -- so a failure must cost one pass, not two."""
    work = _raiser(ValueError("nope"))
    assert pyintel._ask_jedi(work, "hover mod.py:1:1") is None
    assert work.calls["n"] == 1


# --- one caller at a time ---


def test_only_one_thread_is_inside_jedi_at_a_time() -> None:
    """The bug this exists for: Jedi answers imports through a helper subprocess
    over a single pickle pipe with no locking, so two threads in there at once each
    unpickled the other's bytes and the hover died. Nothing in Jedi complains about
    overlapping callers -- it just returns nonsense -- so the exclusion is asserted
    directly, by having the work report whether it ever had company.
    """
    overlaps = []
    inside = {"n": 0}
    counter_lock = threading.Lock()
    ready = threading.Barrier(6, timeout=30)
    linger = threading.Event()  # never set: waiting on it is the pause, without sleeping

    def work() -> str:
        with counter_lock:
            inside["n"] += 1
            if inside["n"] > 1:
                overlaps.append(inside["n"])
        linger.wait(0.01)  # a real inference is not instant; leave an overlap room to show
        with counter_lock:
            inside["n"] -= 1
        return "answer"

    def caller() -> object:
        ready.wait()  # all threads pile in at the same moment
        return pyintel._ask_jedi(work, "hover mod.py:1:1")

    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        answers = [f.result(timeout=60) for f in [pool.submit(caller) for _ in range(6)]]

    assert overlaps == [], f"two callers were inside Jedi at once ({overlaps})"
    assert answers == ["answer"] * 6, "and every caller still got its own answer"


def test_concurrent_hovers_all_resolve_the_same_symbol(tmp_path: Path) -> None:
    """The end-to-end version, against real Jedi. Six threads hovering at once used
    to come back mostly empty -- resolving ``Path`` reaches Jedi's helper process,
    which is exactly the shared pipe that got out of step. Every one must now get
    the same real answer."""
    tree = write_tree(
        tmp_path,
        {"mod.py": "from pathlib import Path\n\n\ndef f(p: Path) -> None:\n    p.exists()\n"},
    )
    ready = threading.Barrier(6, timeout=30)

    def hover_once(_n: int) -> dict | None:
        ready.wait()
        return pyintel.hover(tree, "mod.py", line=5, column=7)

    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        results = [f.result(timeout=120) for f in [pool.submit(hover_once, n) for n in range(6)]]

    assert all(r is not None for r in results), f"some concurrent hovers came back empty: {results}"
    assert all(r is not None and "exists" in r["contents"] for r in results)
    # Identical question, identical answer -- a desynchronized pipe used to make
    # one caller's reply show up as another's.
    assert len({r["contents"] for r in results if r is not None}) == 1


def test_hover_on_a_constant_shows_the_comment_block_above_its_definition(tmp_path: Path) -> None:
    tree = write_tree(tmp_path, {
        "pkg/consts.py": (
            "# Not about TIMEOUT.\n\n"
            "# How long to wait for the laptop, in seconds.\n"
            "#\n"
            "# Long enough for a slow relay.\n"
            "TIMEOUT = 30\n\n"
            "BARE = 1\n"
        ),
        "pkg/use.py": "from pkg.consts import TIMEOUT, BARE\nprint(TIMEOUT, BARE)\n",
    })
    hover = pyintel.hover(tree, "pkg/use.py", 2, 8)
    assert hover is not None
    assert hover["contents"].endswith(
        "How long to wait for the laptop, in seconds.\n\nLong enough for a slow relay."
    )
    assert "Not about" not in hover["contents"]
    bare = pyintel.hover(tree, "pkg/use.py", 2, 16)
    assert bare is not None and bare["contents"] == "```python\nBARE = 1\n```\n\n`pkg.consts.BARE`"
