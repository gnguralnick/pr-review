"""Compiler-accurate C / C++ intelligence via clangd, for prepared repos.

The C-family counterpart of ``tsintel``: used only once a repo is *prepared*
(``prepare.py``), whose agent writes a compilation database -- how every source
file is compiled -- for clangd to read. One clangd process runs per prepared
tree, spoken to over the Language Server Protocol on its stdin/stdout, and
``hover()`` / ``definition()`` answer with the same shapes as ``cintel`` so the
runner can use either transparently.

clangd itself ships as a Python wheel (the ``clangd`` dependency), so its binary
sits beside this app's interpreter; no system install is involved.

The compilation database names absolute paths, and a prepared checkout can be
reused by another checkout of the same repo (see ``prepare._materialize``), so
the database clangd reads is a per-checkout copy with the preparing checkout's
root rewritten to this one's. The copy, and clangd's background index, live in a
``.pr-review-clangd`` directory beside the source root -- inside the checkout's
cache entry (so eviction reclaims it) but outside the tree (so it never shows up
in file listings or search).

Contract: both functions return ``None`` on anything that is not a positive
result -- no server, a timeout, an empty answer, a dead process -- so the caller
falls back to the tree-sitter engine. The spawning step is an injected seam
(``server_factory``) so tests never launch a real clangd.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from pr_review import cintel, prepare
from pr_review.github import RepoTree, record_tree_size

_IDLE_SECONDS = 600
_STARTUP_TIMEOUT_S = 30
# A first request on a file waits for clangd to parse it and its includes; a
# big translation unit can take several seconds. Past this, fall back to the
# tree-sitter answer rather than leave the reader waiting on a hover.
_REQUEST_TIMEOUT_S = 12
_WORKDIR_NAME = ".pr-review-clangd"

_CPP_EXTS = frozenset({"cc", "cpp", "cxx", "c++", "hpp", "hh", "hxx", "inl"})


class _ServerError(RuntimeError):
    """The clangd process failed or answered unusably."""


def _uri(path: Path) -> str:
    return "file://" + quote(str(path))


def _path_from_uri(uri: str) -> Path:
    return Path(unquote(urlparse(uri).path))


class _Server:
    """One clangd process. A reader thread routes responses to waiting callers
    by id, answers clangd's own requests (progress tokens, config) with null,
    and drops notifications (diagnostics, progress)."""

    def __init__(self, proc: subprocess.Popen, root: Path) -> None:
        self._proc = proc
        self.root = root
        self._write_lock = threading.Lock()
        self._cond = threading.Condition()
        self._responses: dict[int, dict] = {}
        self._next_id = 0
        self._opened: set[str] = set()
        self._open_lock = threading.Lock()
        self.last_used = time.monotonic()
        self._reader = threading.Thread(target=self._read_loop, name="clangd-reader", daemon=True)
        self._reader.start()

    def alive(self) -> bool:
        return self._proc.poll() is None

    def _send(self, message: dict) -> None:
        body = json.dumps(message).encode("utf-8")
        with self._write_lock:
            if self._proc.stdin is None or self._proc.poll() is not None:
                raise _ServerError("clangd is not running")
            try:
                self._proc.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
                self._proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise _ServerError(str(exc)) from exc

    def _read_message(self) -> dict | None:
        stream = self._proc.stdout
        if stream is None:
            return None
        length = None
        line = stream.readline()
        # Headers run until a blank line; an empty read (no newline) is EOF.
        while line.strip():
            name, _, value = line.strip().partition(b":")
            if name.lower() == b"content-length":
                length = int(value.strip())
            line = stream.readline()
        if not line or length is None:
            return None
        body = stream.read(length)
        try:
            data = json.loads(body)
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def _read_loop(self) -> None:
        try:
            message = self._read_message()
            while message is not None:
                if "id" in message and "method" in message:
                    # A request from clangd (e.g. window/workDoneProgress/create):
                    # it waits for an answer, and null is always acceptable.
                    try:
                        self._send({"jsonrpc": "2.0", "id": message["id"], "result": None})
                    except _ServerError:
                        break
                elif "id" in message:
                    with self._cond:
                        self._responses[message["id"]] = message
                        self._cond.notify_all()
                message = self._read_message()
        except (OSError, ValueError):
            pass
        with self._cond:
            self._cond.notify_all()

    def request(self, method: str, params: dict, timeout: float = _REQUEST_TIMEOUT_S) -> object:
        with self._cond:
            self._next_id += 1
            request_id = self._next_id
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        with self._cond:
            while request_id not in self._responses:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self.alive():
                    break
                self._cond.wait(remaining)
            response = self._responses.pop(request_id, None)
        self.last_used = time.monotonic()
        if response is None:
            # Tell clangd to stop working on it; a late answer is dropped unread.
            try:
                self.notify("$/cancelRequest", {"id": request_id})
            except _ServerError:
                pass
            if not self.alive():
                raise _ServerError("clangd exited")
            return None
        if response.get("error"):
            return None
        return response.get("result")

    def notify(self, method: str, params: dict) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def ensure_open(self, abs_path: Path) -> str:
        """Open ``abs_path`` in clangd once (queries need an open document)."""
        uri = _uri(abs_path)
        with self._open_lock:
            if uri not in self._opened:
                ext = abs_path.suffix.lstrip(".").lower()
                text = abs_path.read_text(encoding="utf-8", errors="replace")
                self.notify(
                    "textDocument/didOpen",
                    {"textDocument": {"uri": uri, "languageId": "cpp" if ext in _CPP_EXTS else "c", "version": 1, "text": text}},
                )
                self._opened.add(uri)
        return uri

    def close(self) -> None:
        try:
            self.request("shutdown", {}, timeout=2)
            self.notify("exit", {})
        except _ServerError:
            pass
        for stream in (self._proc.stdin, self._proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self._proc.kill()
            except OSError:
                pass


def _workdir(tree: RepoTree) -> Path:
    return tree.root.parent / _WORKDIR_NAME


def _localized_database(tree: RepoTree, status: dict) -> Path | None:
    """This checkout's copy of the prepared compilation database, or None.

    Rewrites the preparing checkout's root (recorded as ``compile_roots``) to this
    checkout's, and only rewrites the file when that changes it, so clangd's
    index is not invalidated on every spawn.
    """
    rel_dir = status.get("compile_commands_dir")
    if not isinstance(rel_dir, str) or not rel_dir:
        return None
    source = (tree.root / rel_dir / "compile_commands.json").resolve()
    if not source.is_file():
        return None
    text = source.read_text(encoding="utf-8", errors="replace")
    here = str(tree.root.resolve())
    roots = [r for r in status.get("compile_roots") or [] if isinstance(r, str) and r]
    for old in sorted(set(roots), key=len, reverse=True):
        if old != here:
            text = text.replace(old, here)
    workdir = _workdir(tree)
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / "compile_commands.json"
    if not target.exists() or target.read_text(encoding="utf-8", errors="replace") != text:
        target.write_text(text, encoding="utf-8")
    return workdir


def _spawn_server(tree: RepoTree) -> _Server | None:
    """Start clangd for a prepared tree, or None if it cannot start."""
    binary = prepare.clangd_binary()
    if binary is None:
        return None
    try:
        db_dir = _localized_database(tree, prepare.prepare_status(tree))
    except OSError:
        return None
    if db_dir is None:
        return None
    root = tree.root.resolve()
    try:
        proc = subprocess.Popen(
            [
                binary,
                f"--compile-commands-dir={db_dir}",
                # Index the whole project in the background so go-to-definition
                # reaches bodies in other files, gently: few threads, low priority.
                "--background-index",
                "--background-index-priority=low",
                "-j=2",
                "--pch-storage=disk",
                "--malloc-trim",
                "--clang-tidy=false",
                "--header-insertion=never",
                "--log=error",
            ],
            cwd=str(root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None
    server = _Server(proc, root)
    try:
        result = server.request(
            "initialize",
            {
                "processId": None,
                "rootUri": _uri(root),
                "capabilities": {
                    "general": {"positionEncodings": ["utf-16"]},
                    "textDocument": {"hover": {"contentFormat": ["markdown", "plaintext"]}},
                },
            },
            timeout=_STARTUP_TIMEOUT_S,
        )
        if not isinstance(result, dict):
            raise _ServerError("clangd did not initialize")
        server.notify("initialized", {})
    except _ServerError:
        server.close()
        return None
    return server


ServerFactory = Callable[[RepoTree], "_Server | None"]
_servers: dict[str, _Server] = {}
_registry_lock = threading.Lock()


def _retire(key: str, server: _Server) -> None:
    """Stop a server, then re-record its checkout's size: the background index
    clangd wrote beside the tree is disk the repo cache's cap must count."""
    server.close()
    entry = Path(key).parent
    if entry.is_dir():
        try:
            record_tree_size(entry)
        except OSError:
            pass


def _reap_idle_locked(exclude: str) -> None:
    now = time.monotonic()
    for key, server in list(_servers.items()):
        if key == exclude:
            continue
        if not server.alive() or now - server.last_used > _IDLE_SECONDS:
            _servers.pop(key, None)
            threading.Thread(target=_retire, args=(key, server), daemon=True).start()


def _get_server(tree: RepoTree, factory: ServerFactory) -> _Server | None:
    key = str(tree.root)
    with _registry_lock:
        _reap_idle_locked(exclude=key)
        server = _servers.get(key)
        if server is not None and not server.alive():
            _servers.pop(key, None)
            server = None
        if server is None:
            server = factory(tree)
            if server is None:
                return None
            _servers[key] = server
        return server


def _drop(tree: RepoTree) -> None:
    key = str(tree.root)
    with _registry_lock:
        server = _servers.pop(key, None)
    if server is not None:
        _retire(key, server)


def forget(tree: RepoTree) -> None:
    """Stop ``tree``'s clangd and delete its database copy and index (the
    checkout's prep was cleared or is being rebuilt)."""
    _drop(tree)
    shutil.rmtree(_workdir(tree), ignore_errors=True)


def reset() -> None:
    """Close and forget all servers (used by tests)."""
    with _registry_lock:
        servers = list(_servers.values())
        _servers.clear()
    for server in servers:
        server.close()


def _query(tree: RepoTree, rel_path: str, line: int, column: int, method: str, factory: ServerFactory | None) -> object:
    if not cintel.handles(rel_path) or line < 1 or column < 1:
        return None
    abs_path = (tree.root / rel_path).resolve()
    if not abs_path.is_relative_to(tree.root.resolve()) or not abs_path.is_file():
        return None
    server = _get_server(tree, factory or _spawn_server)
    if server is None:
        return None
    try:
        uri = server.ensure_open(abs_path)
        return server.request(
            method,
            {"textDocument": {"uri": uri}, "position": {"line": line - 1, "character": column - 1}},
        )
    except (_ServerError, OSError):
        _drop(tree)
        return None


def hover(tree: RepoTree, rel_path: str, line: int, column: int, server_factory: ServerFactory | None = None) -> dict | None:
    result = _query(tree, rel_path, line, column, "textDocument/hover", server_factory)
    if not isinstance(result, dict):
        return None
    contents = result.get("contents")
    if isinstance(contents, dict):
        text = contents.get("value")
    elif isinstance(contents, str):
        text = contents
    else:
        text = None
    return {"contents": text} if isinstance(text, str) and text.strip() else None


def _word_at(abs_path: Path, line: int, column: int) -> str | None:
    try:
        text = abs_path.read_text(encoding="utf-8", errors="replace").splitlines()[line - 1]
    except (OSError, IndexError):
        return None
    start = end = max(0, column - 1)
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        start -= 1
    while end < len(text) and (text[end].isalnum() or text[end] == "_"):
        end += 1
    return text[start:end] or None


def definition(tree: RepoTree, rel_path: str, line: int, column: int, server_factory: ServerFactory | None = None) -> dict | None:
    result = _query(tree, rel_path, line, column, "textDocument/definition", server_factory)
    locations = result if isinstance(result, list) else [result] if isinstance(result, dict) else []
    for location in locations:
        if not isinstance(location, dict):
            continue
        uri = location.get("uri") or location.get("targetUri")
        span = location.get("range") or location.get("targetSelectionRange")
        if not isinstance(uri, str) or not isinstance(span, dict):
            continue
        start = span.get("start") or {}
        target = _path_from_uri(uri)
        root = tree.root.resolve()
        in_repo = target.is_relative_to(root)
        target_line = int(start.get("line", 0)) + 1
        target_col = int(start.get("character", 0)) + 1
        name = _word_at(target, target_line, target_col) or _word_at((tree.root / rel_path).resolve(), line, column)
        return {
            "in_repo": in_repo,
            "path": str(target.relative_to(root)) if in_repo else str(target),
            "line": target_line,
            "column": target_col,
            "name": name or "",
            "type": "definition",
        }
    return None
