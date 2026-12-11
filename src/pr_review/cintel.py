"""Syntax-aware C / C++ intelligence for the diff view (zero setup).

The C-family counterpart of ``jsintel``: tree-sitter parses the file under the
cursor, and hover / go-to-definition resolve a name by declaration lookup rather
than by compiling. Lookup walks outward from the cursor -- block locals, function
parameters, macro parameters, the file's own top-level declarations -- and only
then searches the rest of the cached tree, using ripgrep to find the few files
that mention the name before parsing any of them, so a large tree costs no more
than a small one.

A parser cannot see through the preprocessor or resolve a member's owning type,
so this is a best guess where the language is ambiguous: ``p->len`` resolves to
some ``len`` field in the tree, preferring one declared nearby. Repos the user has
*prepared* get exact answers from clangd instead (``clangintel``); this module is
the fallback for everything else and for whenever clangd has no answer.

Covers ``.c``/``.h`` (the C grammar) and ``.cc``/``.cpp``/``.cxx``/``.hpp``/
``.hh``/``.hxx``/``.inl`` (the C++ grammar).
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node, Parser, Tree
from tree_sitter_language_pack import get_parser

from pr_review.github import _RG, RepoTree

# File extension -> tree-sitter grammar. ``.h`` is parsed as C: C++ headers parse
# acceptably with the C grammar for the declarations we look up, while C headers
# using C++ keywords as identifiers (``new``, ``class``) would not parse as C++.
_GRAMMAR_BY_EXT = {
    "c": "c",
    "h": "c",
    "cc": "cpp",
    "cpp": "cpp",
    "cxx": "cpp",
    "c++": "cpp",
    "hpp": "cpp",
    "hh": "cpp",
    "hxx": "cpp",
    "inl": "cpp",
}
_RG_GLOB = "*.{" + ",".join(_GRAMMAR_BY_EXT) + "}"

# Past this many files mentioning a name, the rest are not parsed: a name that
# common is almost always a local (resolved before any search) or a field whose
# nearest declaration is already in the first files ranked.
_MAX_SEARCH_FILES = 200

# Wrappers whose children are still top-level declarations of the enclosing scope.
_TRANSPARENT = frozenset(
    {
        "preproc_if",
        "preproc_ifdef",
        "preproc_else",
        "preproc_elif",
        "preproc_elifdef",
        "linkage_specification",
        "declaration_list",
        "namespace_definition",
        "template_declaration",
    }
)

# Declarator wrappers followed down to the identifier they name.
_DECLARATOR_WRAPPERS = frozenset(
    {
        "pointer_declarator",
        "array_declarator",
        "function_declarator",
        "parenthesized_declarator",
        "init_declarator",
        "attributed_declarator",
        "reference_declarator",
        "abstract_pointer_declarator",
    }
)

_NAME_LEAVES = frozenset(
    {"identifier", "field_identifier", "type_identifier", "destructor_name", "operator_name"}
)

# What each kind of cursor leaf may resolve to. A macro can stand in for anything.
_TYPE_KINDS = frozenset({"struct", "union", "enum", "class", "typedef", "macro"})
_FIELD_KINDS = frozenset({"field", "method", "macro"})
_VALUE_KINDS = frozenset(
    {"function", "variable", "macro", "enumerator", "typedef", "parameter", "local", "struct", "class"}
)

_SPECIFIER_KINDS = {
    "struct_specifier": "struct",
    "union_specifier": "union",
    "enum_specifier": "enum",
    "class_specifier": "class",
}


class _Decl(NamedTuple):
    """One declaration of a name.

    ``container`` is the whole declaration (signature + doc comment come from
    it), ``name_node`` the identifier naming it (the go-to location).
    ``is_definition`` separates a function body / a struct with its fields from
    a bare prototype or ``extern``; ``is_static`` marks file-local linkage.
    ``owner`` names the struct / enum a field or enumerator belongs to.
    """

    source: bytes
    container: Node
    name_node: Node
    kind: str
    name: str
    path: str
    is_definition: bool
    is_static: bool
    owner: str | None
    grammar: str


def _grammar_for(name: str) -> str | None:
    return _GRAMMAR_BY_EXT.get(name.rsplit(".", 1)[-1].lower()) if "." in name else None


def handles(rel_path: str) -> bool:
    """Whether ``rel_path`` is a file this engine (and ``clangintel``) covers."""
    return _grammar_for(rel_path) is not None


@lru_cache(maxsize=4)
def _parser(grammar: str) -> Parser:
    return get_parser(grammar)


@lru_cache(maxsize=256)
def _parse_file(path: str, mtime_ns: int, size: int) -> tuple[bytes, Tree, str] | None:
    """Parse a file once per (path, mtime, size); cached trees are immutable."""
    grammar = _grammar_for(path)
    if grammar is None:
        return None
    try:
        source = Path(path).read_bytes()
    except OSError:
        return None
    return source, _parser(grammar).parse(source), grammar


def _parsed(path: Path) -> tuple[bytes, Tree, str] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return _parse_file(str(path), stat.st_mtime_ns, stat.st_size)


def _text(node: Node) -> str:
    return node.text.decode("utf-8", errors="replace") if node.text is not None else ""


def _point(source: bytes, line: int, column: int) -> tuple[int, int]:
    """Monaco's 1-based (line, column) to a tree-sitter 0-based byte point."""
    row = line - 1
    lines = source.split(b"\n")
    if row < 0 or row >= len(lines):
        return (max(0, row), max(0, column - 1))
    text = lines[row].decode("utf-8", errors="replace")
    return (row, len(text[: max(0, column - 1)].encode("utf-8")))


def _col_char(source: bytes, point: tuple[int, int]) -> int:
    """Inverse of :func:`_point` for the column: byte offset -> 1-based char column."""
    row, byte_col = point
    lines = source.split(b"\n")
    if row < 0 or row >= len(lines):
        return 1
    return len(lines[row][:byte_col].decode("utf-8", errors="replace")) + 1


def _declarator_name(node: Node | None) -> Node | None:
    """Follow a declarator chain down to the name it declares."""
    while node is not None:
        if node.type in _NAME_LEAVES:
            return node
        if node.type in ("qualified_identifier", "template_function"):
            node = node.child_by_field_name("name")
            continue
        if node.type in _DECLARATOR_WRAPPERS:
            inner = node.child_by_field_name("declarator")
            if inner is None:
                inner = next((c for c in node.named_children if c.type not in ("parameter_list", "attribute_specifier")), None)
            node = inner
            continue
        return None
    return None


def _is_function_declarator(node: Node | None) -> bool:
    """Whether a declarator declares a function (not a pointer *to* one)."""
    while node is not None:
        if node.type == "function_declarator":
            inner = node.child_by_field_name("declarator")
            return inner is None or inner.type != "parenthesized_declarator"
        if node.type in _DECLARATOR_WRAPPERS:
            node = node.child_by_field_name("declarator")
            continue
        return False
    return False


def _storage(node: Node) -> set[str]:
    return {_text(c) for c in node.children if c.type == "storage_class_specifier"}


def _specifier_decls(spec: Node, emit) -> None:
    """A struct / union / enum / class with a body, plus its fields or enumerators."""
    kind = _SPECIFIER_KINDS.get(spec.type)
    if kind is None:
        return
    name = spec.child_by_field_name("name")
    body = spec.child_by_field_name("body")
    if body is None:
        return
    owner = f"{kind} {_text(name)}" if name is not None else None
    if name is not None and name.type in ("type_identifier", "identifier"):
        emit(spec, name, kind, True, False, None)
    if kind == "enum":
        for enumerator in body.named_children:
            if enumerator.type == "enumerator":
                ident = enumerator.child_by_field_name("name")
                if ident is not None:
                    emit(enumerator, ident, "enumerator", True, False, owner)
        return
    _field_decls(body, owner, emit)


def _field_decls(body: Node, owner: str | None, emit) -> None:
    for member in body.named_children:
        if member.type in _TRANSPARENT or member.type in ("access_specifier",):
            _field_decls(member, owner, emit)
            continue
        if member.type == "function_definition":
            ident = _declarator_name(member.child_by_field_name("declarator"))
            if ident is not None:
                emit(member, ident, "method", True, False, owner)
            continue
        if member.type not in ("field_declaration", "declaration"):
            continue
        type_node = member.child_by_field_name("type")
        if type_node is not None:
            _specifier_decls(type_node, emit)
        for declarator in member.children_by_field_name("declarator"):
            ident = _declarator_name(declarator)
            if ident is not None:
                kind = "method" if _is_function_declarator(declarator) else "field"
                emit(member, ident, kind, True, False, owner)


def _scope_decls(scope: Node, emit, before: int | None = None) -> None:
    """Every declaration made directly in ``scope`` (descending through ``#if``
    blocks, ``extern "C"``, namespaces and templates). ``before`` limits a block
    scope to declarations that start before the cursor, as C scoping does."""
    for child in scope.named_children:
        if before is not None and child.start_byte > before:
            break
        kind = child.type
        if kind in _TRANSPARENT:
            body = child.child_by_field_name("body")
            _scope_decls(body if body is not None and kind == "namespace_definition" else child, emit, before)
            continue
        if kind in ("preproc_def", "preproc_function_def"):
            name = child.child_by_field_name("name")
            if name is not None:
                emit(child, name, "macro", True, False, None)
            continue
        if kind == "function_definition":
            ident = _declarator_name(child.child_by_field_name("declarator"))
            if ident is not None:
                emit(child, ident, "function", True, "static" in _storage(child), None)
            continue
        if kind in ("struct_specifier", "union_specifier", "enum_specifier", "class_specifier"):
            _specifier_decls(child, emit)
            continue
        if kind == "type_definition":
            type_node = child.child_by_field_name("type")
            if type_node is not None:
                _specifier_decls(type_node, emit)
            for declarator in child.children_by_field_name("declarator"):
                ident = _declarator_name(declarator)
                if ident is not None:
                    emit(child, ident, "typedef", True, False, None)
            continue
        if kind in ("declaration", "field_declaration"):
            type_node = child.child_by_field_name("type")
            if type_node is not None:
                _specifier_decls(type_node, emit)
            storage = _storage(child)
            for declarator in child.children_by_field_name("declarator"):
                ident = _declarator_name(declarator)
                if ident is None:
                    continue
                if _is_function_declarator(declarator):
                    emit(child, ident, "function", False, "static" in storage, None)
                else:
                    local = before is not None
                    emit(child, ident, "local" if local else "variable", "extern" not in storage, "static" in storage, None)


def _collect(scope: Node, source: bytes, rel_path: str, grammar: str, name: str, before: int | None = None) -> list[_Decl]:
    found: list[_Decl] = []

    def emit(container: Node, ident: Node, kind: str, is_def: bool, is_static: bool, owner: str | None) -> None:
        if _text(ident) == name:
            found.append(_Decl(source, container, ident, kind, name, rel_path, is_def, is_static, owner, grammar))

    _scope_decls(scope, emit, before)
    return found


def _params(func: Node) -> list[tuple[Node, Node]]:
    """(parameter-declaration, identifier) for each named parameter of ``func``."""
    declarator = func.child_by_field_name("declarator")
    while declarator is not None and declarator.type != "function_declarator":
        declarator = declarator.child_by_field_name("declarator")
    if declarator is None:
        return []
    params = declarator.child_by_field_name("parameters")
    out: list[tuple[Node, Node]] = []
    for param in params.named_children if params is not None else []:
        ident = _declarator_name(param.child_by_field_name("declarator"))
        if ident is not None:
            out.append((param, ident))
    return out


def _resolve_local(source: bytes, rel_path: str, grammar: str, ident: Node, name: str) -> _Decl | None:
    """Innermost binding of ``name`` visible at ``ident`` inside a function or macro."""
    node = ident.parent
    while node is not None:
        if node.type in ("compound_statement", "for_statement"):
            found = _collect(node, source, rel_path, grammar, name, before=ident.start_byte)
            if found:
                return found[-1]
        if node.type in ("function_definition", "lambda_expression"):
            for param, pident in _params(node):
                if _text(pident) == name:
                    return _Decl(source, param, pident, "parameter", name, rel_path, True, False, None, grammar)
        if node.type == "preproc_function_def":
            params = node.child_by_field_name("parameters")
            for pident in params.named_children if params is not None else []:
                if _text(pident) == name:
                    return _Decl(source, pident, pident, "parameter", name, rel_path, True, False, None, grammar)
        node = node.parent
    return None


def _search_files(tree: RepoTree, name: str) -> list[str]:
    """Repo-relative C/C++ files that mention ``name`` as a whole word."""
    try:
        proc = subprocess.run(
            [_RG, "--files-with-matches", "--word-regexp", "--fixed-strings", "--glob", _RG_GLOB,
             "--glob", "!node_modules", "--glob", "!.pr-review-prep", "--", name, "."],
            cwd=tree.root,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.removeprefix("./") for line in proc.stdout.splitlines() if line]


def _stem(path: str) -> str:
    return path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _rank(decl: _Decl, from_path: str) -> tuple:
    """Sort key: this file, then its header/source twin, then its directory; a
    definition before a prototype; static things in other files last."""
    same_file = decl.path == from_path
    from_dir = from_path.rsplit("/", 1)[0] if "/" in from_path else ""
    decl_dir = decl.path.rsplit("/", 1)[0] if "/" in decl.path else ""
    return (
        decl.is_static and not same_file,
        not same_file,
        _stem(decl.path) != _stem(from_path),
        decl_dir != from_dir,
        not decl.is_definition,
        decl.path,
        decl.name_node.start_byte,
    )


def _allowed(leaf: Node) -> frozenset[str]:
    if leaf.type == "field_identifier":
        return _FIELD_KINDS
    if leaf.type == "type_identifier":
        return _TYPE_KINDS
    return _VALUE_KINDS


def _global_candidates(tree: RepoTree, rel_path: str, root: Node, source: bytes, grammar: str, name: str, allowed: frozenset[str]) -> list[_Decl]:
    """Every top-level (or member) declaration of ``name`` in the tree, best first."""
    candidates = [d for d in _collect(root, source, rel_path, grammar, name) if d.kind in allowed]
    root_res = tree.root.resolve()
    files = [f for f in _search_files(tree, name) if f != rel_path]
    files.sort(key=lambda f: (_stem(f) != _stem(rel_path), f.rsplit("/", 1)[0] != rel_path.rsplit("/", 1)[0], f))
    for other in files[:_MAX_SEARCH_FILES]:
        abs_path = (tree.root / other).resolve()
        if not abs_path.is_relative_to(root_res):
            continue
        parsed = _parsed(abs_path)
        if parsed is None:
            continue
        osource, otree, ogrammar = parsed
        candidates += [d for d in _collect(otree.root_node, osource, other, ogrammar, name) if d.kind in allowed]
    candidates.sort(key=lambda d: _rank(d, rel_path))
    return candidates


def _include_target(tree: RepoTree, rel_path: str, include: Node) -> str | None:
    """The repo file an ``#include`` names: beside the includer, at the repo root,
    or -- failing both -- the one file in the tree with that path suffix."""
    path_node = include.child_by_field_name("path")
    if path_node is None:
        return None
    spec = _text(path_node).strip('"<>')
    if not spec:
        return None
    root = tree.root.resolve()
    for base in ((tree.root / rel_path).parent, tree.root):
        candidate = (base / spec).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return str(candidate.relative_to(root))
    try:
        proc = subprocess.run(
            [_RG, "--files", "--glob", f"**/{spec}", "--glob", "!node_modules", "."],
            cwd=tree.root, capture_output=True, text=True, check=False, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    matches = [line.removeprefix("./") for line in proc.stdout.splitlines() if line]
    return matches[0] if len(matches) == 1 else None


class _Lookup(NamedTuple):
    leaf: Node
    candidates: list[_Decl]


def _lookup(tree: RepoTree, rel_path: str, line: int, column: int) -> _Lookup | dict | None:
    """Candidate declarations for the name at the cursor, or an include target."""
    abs_path = (tree.root / rel_path).resolve()
    if not abs_path.is_relative_to(tree.root.resolve()) or not abs_path.is_file():
        return None
    parsed = _parsed(abs_path)
    if parsed is None:
        return None
    source, parse_tree, grammar = parsed
    point = _point(source, line, column)
    leaf = parse_tree.root_node.descendant_for_point_range(point, point)
    if leaf is None:
        return None
    include = leaf
    while include is not None and include.type not in ("preproc_include", "translation_unit"):
        include = include.parent
    if include is not None and include.type == "preproc_include":
        target = _include_target(tree, rel_path, include)
        return {"include": target} if target else None
    if leaf.type not in _NAME_LEAVES and leaf.type != "namespace_identifier":
        return None
    name = _text(leaf)
    if leaf.type == "identifier":
        local = _resolve_local(source, rel_path, grammar, leaf, name)
        if local is not None:
            return _Lookup(leaf, [local])
    candidates = _global_candidates(tree, rel_path, parse_tree.root_node, source, grammar, name, _allowed(leaf))
    return _Lookup(leaf, candidates) if candidates else None


def _bounded(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


def _signature(decl: _Decl) -> str:
    """The declaration as source, without a function body; a long struct body is cut."""
    node = decl.container
    source = decl.source
    if node.type == "function_definition":
        body = node.child_by_field_name("body")
        end = body.start_byte if body is not None else node.end_byte
        return _bounded(source[node.start_byte:end].decode("utf-8", errors="replace"), 400)
    if node.type in ("field_declaration", "enumerator", "declaration") and decl.owner:
        return _bounded(_text(node), 300) + f"  // {decl.owner}"
    if node.type in _SPECIFIER_KINDS or node.type == "type_definition":
        return _bounded(_text(node), 900)
    if node.type == "preproc_function_def" or node.type == "preproc_def":
        return _bounded(_text(node).rstrip(), 400)
    return _bounded(_text(node), 400)


def _clean_comment(text: str) -> str:
    text = text.strip()
    if text.startswith("/*"):
        text = text[2:]
        if text.endswith("*/"):
            text = text[:-2]
        lines = [line.strip().lstrip("*").strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line).strip()
    if text.startswith("//"):
        return text.lstrip("/").lstrip("!<").strip()
    return text


def _statement_node(container: Node) -> Node:
    node = container
    while node.parent is not None and node.parent.type in ("type_definition", "declaration", "template_declaration") and node.parent.start_point[0] == node.start_point[0]:
        node = node.parent
    return node


def _doc_comment(decl: _Decl) -> str | None:
    """Comment lines directly above the declaration, else one trailing it on its line."""
    node = _statement_node(decl.container)
    comments: list[Node] = []
    anchor = node.start_point[0]
    prev = node.prev_sibling
    while prev is not None and prev.type == "comment" and anchor - prev.end_point[0] <= 1:
        comments.append(prev)
        anchor = prev.start_point[0]
        prev = prev.prev_sibling
    if not comments:
        nxt = node.next_sibling
        if nxt is not None and nxt.type == "comment" and nxt.start_point[0] == node.end_point[0]:
            comments = [nxt]
    comments.reverse()
    joined = "\n".join(part for part in (_clean_comment(_text(c)) for c in comments) if part).strip()
    return joined or None


def hover(tree: RepoTree, rel_path: str, line: int, column: int) -> dict | None:
    """Markdown hover for the symbol at (line, column). 1-based, Monaco-style."""
    found = _lookup(tree, rel_path, line, column)
    if not isinstance(found, _Lookup):
        return None
    best = found.candidates[0]
    # A function's doc comment usually sits on its prototype in the header, not
    # on the definition: borrow it from any other declaration of the same thing.
    doc = _doc_comment(best)
    if doc is None:
        for other in found.candidates[1:]:
            if other.kind == best.kind and (doc := _doc_comment(other)):
                break
    parts = [f"```{'cpp' if best.grammar == 'cpp' else 'c'}\n{_signature(best)}\n```"]
    if doc:
        parts.append(doc)
    if best.path != rel_path:
        parts.append(f"*{best.kind} in `{best.path}`*")
    return {"contents": "\n\n".join(parts)}


def definition(tree: RepoTree, rel_path: str, line: int, column: int) -> dict | None:
    """Where the symbol at (line, column) is defined. 1-based, Monaco-style.

    From a use, that is the best-ranked declaration. From a declaration itself
    (a prototype in a header, say), the jump goes to the *other* one -- the body
    -- so the gesture always moves somewhere useful.
    """
    found = _lookup(tree, rel_path, line, column)
    if found is None:
        return None
    if isinstance(found, dict):
        return {"in_repo": True, "path": found["include"], "line": 1, "column": 1, "name": found["include"].rsplit("/", 1)[-1], "type": "file"}
    choices = found.candidates
    here = [d for d in choices if d.path == rel_path and d.name_node.start_byte == found.leaf.start_byte]
    if here and len(choices) > 1:
        others = [d for d in choices if d is not here[0] and d.kind == here[0].kind]
        choices = others or choices
    best = choices[0]
    point = best.name_node.start_point
    return {
        "in_repo": True,
        "path": best.path,
        "line": point[0] + 1,
        "column": _col_char(best.source, point),
        "name": best.name,
        "type": best.kind,
    }
