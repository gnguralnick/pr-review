"""Type-aware Python intelligence for the diff view, backed by Jedi.

Jedi is a static-analysis library (the engine behind most Python IDE
completion/hover) -- it runs in-process, so there is no language-server process
to manage. We point it at the cached PR source tree as its project root so
within-repo imports resolve, and expose two operations the editor needs: hover
(type + signature + docstring) and go-to-definition.

Import resolution is pinned to the cached tree. By default Jedi would also search
pr-review's own venv site-packages, and this host *vendors* some of the repos a
user reviews (e.g. mngr) -- so a bare Jedi would resolve ``imbue.mngr.*`` to the
stale installed copy, missing any symbol added in the PR (a member type, a new
class). We instead pin resolution to the repo's own source roots so the tree
always wins.

Two tiers, mirroring the JS engines:
- *basic* (always): source roots on ``sys_path``; the repo's own code resolves,
  third-party libraries do not.
- *rich* (when the repo has been prepared -- see ``prepare``): Jedi additionally
  runs against the prepared venv (``prepare.prepared_python_env``) as its
  ``environment``, so third-party types resolve too, while the source roots
  (added first) keep the PR's own code winning over any copy in the venv.
"""

import os
import pickle
import threading
from collections.abc import Callable
from pathlib import Path

import jedi
from loguru import logger

from pr_review import prepare
from pr_review.github import RepoTree

# A directory holding one of these is the root of an installable Python project;
# its own dir (flat layout) and its ``src/`` (src layout) go on the import path.
_PROJECT_MARKERS = frozenset({"pyproject.toml", "setup.py", "setup.cfg"})
_SKIP_DIRS = frozenset({"node_modules", ".pr-review-prep", ".git", ".venv"})

# Source roots are stable for a given cached tree (immutable per SHA) and walking
# the whole tree per hover would be wasteful, so memoize per tree root.
_roots_cache: dict[str, list[str]] = {}
_roots_lock = threading.Lock()

# Building a Jedi environment spawns the interpreter to read its sys.path; cache
# it per venv-python path so hovers don't pay that repeatedly.
_env_cache: dict[str, jedi.api.environment.Environment] = {}
_env_lock = threading.Lock()


# Jedi is not thread-safe, and this app is served by a threaded server, so hovers
# and go-to-definitions arrive concurrently. One shared piece of Jedi state makes
# that fatal rather than merely racy: for anything it cannot answer from source
# alone -- resolving an import, reading a compiled or stdlib module -- Jedi asks a
# helper *subprocess*, and it talks to it by pickling a request onto that process's
# stdin and unpickling the reply off its stdout. One pipe pair, no locking. Two
# threads in there at once interleave on the pipe and each unpickles bytes meant
# for the other, which is where every "invalid load key", "could not find MARK"
# and "unpickling stack underflow" in the log came from. It is not a cache problem
# and no retry fixes it: the pipe itself is left out of step.
#
# So Jedi gets one caller at a time. Concurrency was never buying anything here --
# served serially these same hovers answer in milliseconds, while served in
# parallel almost all of them failed -- and the parse caches underneath, which are
# unsynchronized too, become safe for free.
_jedi_lock = threading.RLock()

# Even one caller at a time, Jedi can fail on the code it is given, so the result
# still has to be guarded. Two things shape this list. Jedi is *lazy*:
# ``script.help()`` / ``script.goto()`` only locate a Name, and the real inference
# runs when that Name is asked for a signature, a docstring or a type -- so a
# failure usually surfaces from an attribute access rather than from the call that
# looks like the work. And it documents no exception contract for either half:
# inference over real files here has raised ValueError (including UnicodeDecodeError
# on a source file that is not valid UTF-8), AttributeError, TypeError, KeyError and
# IndexError.
#
# A hover is a convenience -- a tooltip that does not appear costs the reader
# nothing, while an unhandled error costs them a 500 and a broken-looking page.
# Named types rather than a catch-all, and deliberately so: these are the failures
# of a third-party analyzer, and a bug in our own code inside the guarded block
# should still be loud.
_JEDI_FAILURES = (
    ValueError,
    KeyError,
    IndexError,
    AttributeError,
    TypeError,
    RecursionError,
    OSError,
    pickle.UnpicklingError,
    EOFError,
    jedi.InternalError,
)


def _ask_jedi(work: Callable[[], dict | str | None], what: str) -> dict | str | None:
    """Run one Jedi interaction, alone, degrading to ``None`` if it fails.

    The lock is what makes the answer trustworthy (see :data:`_jedi_lock`); the
    guard is what keeps a failure from reaching the person hovering. No retry:
    with one caller at a time a failure means Jedi genuinely cannot resolve this
    symbol, and asking it the identical question again would only cost the same
    inference twice.
    """
    try:
        with _jedi_lock:
            return work()
    except _JEDI_FAILURES as exc:
        logger.info(f"jedi could not resolve {what}: {type(exc).__name__}: {exc}")
        return None


def _prepared_environment(tree: RepoTree) -> "jedi.api.environment.Environment | None":
    """The Jedi environment for ``tree``'s prepared venv, or ``None`` if not rich.

    Cached per venv-python path. A venv that Jedi rejects (never fully built,
    interpreter missing) degrades to the basic source-roots-only tier.
    """
    env_python = prepare.prepared_python_env(tree)
    if env_python is None:
        return None
    with _env_lock:
        cached = _env_cache.get(env_python)
    if cached is not None:
        return cached
    try:
        env = jedi.create_environment(env_python, safe=False)
    except (jedi.InvalidPythonEnvironment, OSError):
        return None
    with _env_lock:
        _env_cache[env_python] = env
    return env


def _source_roots(tree: RepoTree) -> list[str]:
    """Directories to put on Jedi's path so the repo's own modules resolve from
    the cached tree. Every project dir (one holding a project marker) plus its
    ``src/`` layout dir, plus the tree root itself. Cached per tree."""
    # Key on the resolved absolute path, not tree.root as-given: tree.root is
    # relative to the app cwd, so two different checkouts (or two tests) can share
    # the same relative string and would otherwise collide on a stale cache entry.
    root = tree.root.resolve()
    key = str(root)
    with _roots_lock:
        cached = _roots_cache.get(key)
    if cached is not None:
        return cached
    roots = {str(root)}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        if any(marker in filenames for marker in _PROJECT_MARKERS):
            roots.add(dirpath)
            src = Path(dirpath) / "src"
            if src.is_dir():
                roots.add(str(src))
    result = sorted(roots)
    with _roots_lock:
        _roots_cache[key] = result
    return result


def _script(tree: RepoTree, rel_path: str) -> jedi.Script | None:
    abs_path = (tree.root / rel_path).resolve()
    if not str(abs_path).startswith(str(tree.root.resolve())) or not abs_path.is_file():
        return None
    code = abs_path.read_text(errors="replace")
    roots = _source_roots(tree)
    env = _prepared_environment(tree)
    if env is not None:
        # Rich tier: third-party types come from the prepared venv; source roots go
        # first (added_sys_path) so the PR's own code still shadows any copy the venv
        # installed editable.
        project = jedi.Project(str(tree.root), added_sys_path=roots)
        return jedi.Script(code=code, path=str(abs_path), project=project, environment=env)
    # Basic tier: source roots only. The override (not added_sys_path) plus
    # smart_sys_path off keeps the cached tree shadowing pr-review's own venv.
    project = jedi.Project(str(tree.root), sys_path=roots, smart_sys_path=False)
    return jedi.Script(code=code, path=str(abs_path), project=project)


def _hover_markdown(tree: RepoTree, rel_path: str, line: int, jcol: int) -> str | None:
    """The whole Jedi side of one hover: locate the symbol and render it.

    Everything that can raise out of Jedi lives in here, with no logic of ours
    mixed in, so :func:`_ask_jedi` can guard it without also swallowing our own
    mistakes. The script is built here rather than passed in so that a retry
    re-reads the file and re-parses rather than reusing a Script whose parse came
    from the cache read that just failed.
    """
    script = _script(tree, rel_path)
    if script is None:
        return None
    names = script.help(line, jcol)
    if not names:
        return None
    name = names[0]
    parts: list[str] = []
    # Each of these is where Jedi actually does the inference help() deferred.
    signatures = name.get_signatures()
    if signatures:
        parts.append("```python\n" + signatures[0].to_string() + "\n```")
    elif name.description:
        parts.append("```python\n" + name.description + "\n```")
    full = name.full_name
    if full and full != name.name:
        parts.append("`" + full + "`")
    doc = name.docstring(raw=True)
    if not doc and name.type == "statement" and name.module_path and name.line:
        # A constant has no docstring; what explains it is the comment block above it.
        doc = _leading_comments(name.module_path, name.line)
    if doc:
        parts.append(doc.strip())
    return "\n\n".join(p for p in parts if p).strip() or None


def _leading_comments(path: Path, line: int) -> str | None:
    """The run of ``#`` comment lines directly above 1-based ``line`` of ``path``, as text.

    Stops at the first line that is not a comment (a blank line included), so a comment
    about something further up is never borrowed. Lines read as markdown paragraphs:
    the ``#`` and one space after it are dropped, a bare ``#`` keeps the paragraph break.
    """
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    found: list[str] = []
    for text in reversed(lines[: max(0, line - 1)]):
        stripped = text.strip()
        if not stripped.startswith("#") or stripped.startswith("#!"):
            break
        found.append(stripped[1:].removeprefix(" "))
    return "\n".join(reversed(found)).strip() or None


def hover(tree: RepoTree, rel_path: str, line: int, column: int) -> dict | None:
    """Markdown hover for the symbol at (line, column).

    ``line``/``column`` are 1-based (Monaco). Jedi columns are 0-based.
    """
    jcol = max(0, column - 1)
    body = _ask_jedi(lambda: _hover_markdown(tree, rel_path, line, jcol), f"hover {rel_path}:{line}:{column}")
    return {"contents": body} if body else None


def _definition(tree: RepoTree, rel_path: str, line: int, jcol: int) -> dict | None:
    """The Jedi side of go-to-definition -- guarded by :func:`_ask_jedi`.

    ``goto`` locates the definitions, but reading a result's ``module_path`` or
    ``type`` is what makes Jedi infer it, so those accesses need the same cover
    the call does.
    """
    script = _script(tree, rel_path)
    if script is None:
        return None
    defs = script.goto(line, jcol, follow_imports=True, follow_builtin_imports=False)
    for found in defs:
        if not found.module_path:
            continue
        target = Path(found.module_path).resolve()
        root = tree.root.resolve()
        in_repo = str(target).startswith(str(root))
        return {
            "in_repo": in_repo,
            "path": str(target.relative_to(root)) if in_repo else str(target),
            "line": found.line or 1,
            "column": (found.column or 0) + 1,
            "name": found.name,
            "type": found.type,
        }
    return None


def definition(tree: RepoTree, rel_path: str, line: int, column: int) -> dict | None:
    """Resolve the definition of the symbol at (line, column).

    Returns ``in_repo`` plus the path (relative to the tree root when in-repo,
    else the absolute path of a stdlib/stub file) so the editor can navigate.
    """
    jcol = max(0, column - 1)
    found = _ask_jedi(lambda: _definition(tree, rel_path, line, jcol), f"definition {rel_path}:{line}:{column}")
    return found if isinstance(found, dict) else None
