"""Browser tests for the diff-view changed-files sidebar and the list grouping.

The changed-files list renders a per-file comment-count badge
(``commentCountByPath`` + the ``.fcomments`` span in ``changedFilesHTML``).
That logic is pure client-side JavaScript with no server counterpart, so it is
exercised the only way that is faithful: load the real page in a real browser
against a throwaway in-process server, inject a crafted ``DETAIL`` (PR + files +
conversation), render the real detail shell, and assert on the rendered badges.
No GitHub network is touched -- the counted data is injected directly.

An integration test (browser-driven), skipped when Playwright's browsers are not
installed -- mirroring the plain-lib Playwright pattern in ``libs/browser``.

The dashboard's grouping (``listUnits`` / ``stackEntries`` / ``withStackContext``
/ ``bucketHTML``) and its load progress (``setLoading``) are exercised the same
way: they are pure client-side JavaScript over ``STATUS_CACHE``, so the tests
inject a crafted cache and call them directly.

``app.js`` ends with a bare ``boot()``, so opening the page always starts a
dashboard load. Every fixture here stubs that first fetch with an empty
dashboard, which is what keeps GitHub out of these tests: left unstubbed it
reaches the real route, and from there ``latchkey``, a per-PR status pass and a
walk down the stacks.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs, urlparse

import pytest
from playwright.sync_api import Browser, Page, sync_playwright
from pr_review import github
from pr_review.runner import app
from pr_review.testing import pr_node
from werkzeug.serving import make_server


def _playwright_browsers_installed() -> bool:
    """True when Playwright's Chromium cache exists (mirrors system_interface e2e)."""
    env_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if env_path:
        cache_dir = Path(env_path)
    elif sys.platform == "darwin":
        cache_dir = Path.home() / "Library" / "Caches" / "ms-playwright"
    else:
        cache_dir = Path.home() / ".cache" / "ms-playwright"
    return cache_dir.exists() and any(cache_dir.iterdir())


pytestmark = [
    pytest.mark.skipif(not _playwright_browsers_installed(), reason="Playwright browsers not installed"),
    # Real Chromium cannot start on the GitHub Actions runner -- the launch hangs even
    # after `playwright install` and with the sandbox off -- so skip there. The tests
    # still run locally and on offload, where a real browser actually comes up. This
    # mirrors libs/browser/test_browser_integration.py's real-Chromium skip guard.
    pytest.mark.skipif(
        os.environ.get("GITHUB_ACTIONS") == "true",
        reason="real Chromium can't start under the GitHub Actions runner; runs locally / on offload",
    ),
    # Chromium cold-start + navigation lives in the module fixtures (excluded by
    # ``timeout_func_only``); each test body only runs fast ``page.evaluate`` calls.
    # Set an explicit generous ceiling anyway -- mirroring libs/browser -- so the
    # test does not silently depend on the global 10s limit's func-only exclusion.
    pytest.mark.timeout(120),
]

# Crafted detail exercising every branch of the badge logic:
#  - a.py: two top-level comments                 -> badge "2"
#  - b.js: one comment plus one reply             -> badge "2" (replies count)
#  - c.md: no comments                            -> no badge
#  - gone.py: a comment whose path is NOT in the  -> counted in the map but
#             diff                                    never rendered (not a file row)
#  - a pathless comment (path == null)            -> skipped by the guard
_DETAIL = {
    "pr": {
        "repo": "octo/demo", "number": 42, "title": "Demo PR",
        "url": "https://github.com/octo/demo/pull/42",
        "head": "feature", "base": "main", "state": "open",
        "ci": {"verdict": "passing"}, "review_decision": "none", "has_conflicts": False,
        "diffstat": {"additions": 10, "deletions": 3, "changed_files": 3},
    },
    "files": [
        {"path": "a.py", "status": "modified", "additions": 5, "deletions": 1},
        {"path": "b.js", "status": "modified", "additions": 4, "deletions": 2},
        {"path": "c.md", "status": "added", "additions": 1, "deletions": 0},
    ],
    "conversation": {
        "comments": [], "reviews": [],
        "review_comments": [
            {"id": 1, "user": "u", "path": "a.py", "line": 3, "body": "one", "in_reply_to_id": None},
            {"id": 2, "user": "u", "path": "a.py", "line": 4, "body": "two", "in_reply_to_id": None},
            {"id": 3, "user": "u", "path": "b.js", "line": 2, "body": "root", "in_reply_to_id": None},
            {"id": 4, "user": "u", "path": "b.js", "line": 2, "body": "reply", "in_reply_to_id": 3},
            {"id": 5, "user": "u", "path": "gone.py", "line": 1, "body": "orphan", "in_reply_to_id": None},
            {"id": 6, "user": "u", "path": None, "line": None, "body": "pathless", "in_reply_to_id": None},
        ],
    },
}


@pytest.fixture(scope="module")
def served_url() -> Iterator[str]:
    """A throwaway in-process pr-review server on a free port, so two runs at once never collide."""
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        thread.join(timeout=5.0)


# What ``boot()``'s first fetch is answered with, so no fixture's page ever runs a
# real dashboard load against GitHub.
_EMPTY_LIST = {"viewer": "me", "authored": [], "review_requested": [], "tracked": [], "known_repos": []}
# And what the page's Paseo poll is answered with, so no page ever asks the real
# laptop. "No export at all": nothing is lifted unless a test installs PASEO itself.
_NO_PASEO = {"known": False, "stale": True, "exported_at": None, "age_seconds": None, "branches": {}}
# The laptop's model / effort / permission choices, with a last pick of Opus 5 at
# high effort. Every page answers this from here, so no test asks the real laptop.
_AGENT_OPTIONS = {
    "relay_ok": True, "relay_error": None, "fetched_at": "2026-10-06T00:00:00+00:00",
    "models": [
        {"id": "claude-opus-5-5", "label": "Opus 5.5", "description": None, "is_default": True,
         "thinking": [{"id": "low", "label": "Low"}, {"id": "medium", "label": "Medium"}], "default_thinking": "medium"},
        {"id": "claude-opus-5", "label": "Opus 5", "description": None, "is_default": False,
         "thinking": [{"id": "off", "label": "Off"}, {"id": "high", "label": "High"}], "default_thinking": "high"},
        {"id": "claude-haiku-4-5", "label": "Haiku 4.5", "description": None, "is_default": False,
         "thinking": [], "default_thinking": None},
    ],
    "modes": [{"id": "plan", "label": "Plan Mode", "description": None},
              {"id": "default", "label": "Always Ask", "description": None},
              {"id": "bypassPermissions", "label": "Bypass", "description": None}],
    "choice": {"model": "claude-opus-5", "thinkingOptionId": "off", "modeId": "bypassPermissions"},
}


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as pw:
        instance = pw.chromium.launch(executable_path="/opt/fortress/tilion-fortress/tilion", args=["--no-sandbox"])
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture
def sidebar_page(served_url: str, browser: Browser) -> Iterator[Page]:
    """A page with the crafted DETAIL rendered into the changed-files sidebar.

    ``DETAIL`` is a top-level ``let`` in app.js, so it is assigned by bare name
    (not via ``window``). The conversation card needs author fields the minimal
    fake PR omits, so its render error is tolerated -- the sidebar DOM (our
    target) is committed before that path runs.

    ``boot()`` runs on load here too, so its dashboard fetch is stubbed out --
    otherwise these tests would each set a real load going against GitHub.
    """
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    page.route("**/api/prs", lambda route: route.fulfill(json=_EMPTY_LIST))
    page.route("**/api/paseo", lambda route: route.fulfill(json=_NO_PASEO))
    page.route("**/api/paseo/agent-options", lambda route: route.fulfill(json=_AGENT_OPTIONS))
    page.goto(served_url)
    page.wait_for_function("typeof changedFilesHTML === 'function'")
    page.evaluate(
        """(d) => {
            DETAIL = d;
            document.getElementById('list').classList.add('hidden');
            document.getElementById('detail').classList.remove('hidden');
            try { renderDetailShell(); } catch (e) {}
        }""",
        _DETAIL,
    )
    page.wait_for_selector("#sb-changed .fitem", state="attached")
    try:
        yield page
    finally:
        page.close()


def test_comment_count_by_path_counts_published_comments_including_replies(sidebar_page: Page) -> None:
    counts = sidebar_page.evaluate("commentCountByPath()")
    assert counts == {"a.py": 2, "b.js": 2, "gone.py": 1}


def test_badges_render_only_for_in_diff_files_with_comments(sidebar_page: Page) -> None:
    badges = sidebar_page.evaluate(
        """() => {
            const out = {};
            document.querySelectorAll('#sb-changed .fitem').forEach(it => {
                const c = it.querySelector('.fcomments');
                out[it.dataset.path] = c ? c.textContent.trim() : null;
            });
            return out;
        }"""
    )
    # a.py/b.js show the speech-balloon glyph + count; c.md (zero) shows nothing.
    assert badges["a.py"] == "\U0001f4ac 2"
    assert badges["b.js"] == "\U0001f4ac 2"
    assert badges["c.md"] is None
    # gone.py is not a changed file, so it never becomes a row at all.
    assert "gone.py" not in badges


def test_badge_title_pluralizes(sidebar_page: Page) -> None:
    title = sidebar_page.evaluate(
        "() => document.querySelector('#sb-changed .fitem[data-path=\"a.py\"] .fcomments').getAttribute('title')"
    )
    assert title == "2 comments on this file"


def test_badge_title_singular(sidebar_page: Page) -> None:
    # Re-key the injected conversation so a.py carries exactly one comment.
    title = sidebar_page.evaluate(
        """() => {
            DETAIL.conversation.review_comments = [
                {id: 9, user: 'u', path: 'a.py', line: 1, body: 'solo', in_reply_to_id: null},
            ];
            const html = changedFilesHTML();
            const doc = new DOMParser().parseFromString(html, 'text/html');
            return doc.querySelector('.fitem[data-path="a.py"] .fcomments').getAttribute('title');
        }"""
    )
    assert title == "1 comment on this file"


def test_missing_conversation_yields_no_counts(sidebar_page: Page) -> None:
    counts = sidebar_page.evaluate(
        "() => { const s = DETAIL.conversation; DETAIL.conversation = null;"
        " const r = commentCountByPath(); DETAIL.conversation = s; return r; }"
    )
    assert counts == {}


# ---------------------------------------------------------------------------
# detail chrome: two rows, and two scroll models
# ---------------------------------------------------------------------------
# The detail page carries only a title row and a tab strip; the repo and number
# live in the app bar above it, and the status badges ride the tab strip's right
# edge. The two tabs then want opposite scroll models -- files is an editor
# layout that must not scroll the page, conversation is a document that must --
# so the tab switch flips ``#detail.scrolls`` and everything else follows from
# that one class.


def test_the_detail_chrome_is_two_rows_not_four(sidebar_page: Page) -> None:
    """The breadcrumb and the standalone status line are gone, not just smaller."""
    shape = sidebar_page.evaluate(
        """() => ({
            crumbs: document.querySelectorAll('#detail .crumb').length,
            subInsideHead: document.querySelectorAll('.detail-head .detail-sub').length,
            subOnTabStrip: document.querySelectorAll('.detail-tabs .detail-sub').length,
            headRows: document.querySelectorAll('.detail-head > .detail-title-row').length,
            tabStripIsSibling: document.querySelector('#detail > .detail-tabs') !== null,
        })"""
    )
    assert shape == {
        "crumbs": 0,
        "subInsideHead": 0,
        "subOnTabStrip": 1,
        "headRows": 1,
        "tabStripIsSibling": True,
    }


def test_the_files_tab_never_scrolls_the_page(sidebar_page: Page) -> None:
    """The editor sizes itself to the window, so a page scrollbar would be a bug."""
    state = sidebar_page.evaluate(
        """() => { switchDetailTab('files');
            const d = document.getElementById('detail');
            return {scrolls: d.classList.contains('scrolls'),
                    overflowY: getComputedStyle(d).overflowY,
                    overscroll: d.scrollHeight - d.clientHeight}; }"""
    )
    assert state["scrolls"] is False
    assert state["overflowY"] == "hidden"
    assert state["overscroll"] == 0


def test_the_conversation_tab_scrolls_the_page_rather_than_a_pane_inside_it(
    sidebar_page: Page,
) -> None:
    """A nested scroller would pin the header -- exactly what the page must not do."""
    state = sidebar_page.evaluate(
        """() => { switchDetailTab('conversation');
            const d = document.getElementById('detail');
            return {scrolls: d.classList.contains('scrolls'),
                    pageOverflow: getComputedStyle(d).overflowY,
                    paneOverflow: getComputedStyle(document.querySelector('.conv-pane')).overflowY}; }"""
    )
    assert state == {"scrolls": True, "pageOverflow": "auto", "paneOverflow": "visible"}


def test_scrolling_the_conversation_takes_the_title_row_away_and_leaves_the_tabs(
    sidebar_page: Page,
) -> None:
    """The point of the whole change: the title row is reclaimable space, the tabs are not."""
    sidebar_page.evaluate(
        """() => { switchDetailTab('conversation');
            const pane = document.getElementById('pane-conversation');
            pane.innerHTML = '<div style="height:3000px"></div>';
            document.getElementById('detail').scrollTop = 600; }"""
    )
    placed = sidebar_page.evaluate(
        """() => { const d = document.getElementById('detail');
            const top = s => Math.round(document.querySelector(s).getBoundingClientRect().top);
            return {scrolled: d.scrollTop, headTop: top('.detail-head'),
                    tabsTop: top('.detail-tabs'), detailTop: Math.round(d.getBoundingClientRect().top)}; }"""
    )
    assert placed["scrolled"] == 600
    # The title row has left the viewport entirely...
    assert placed["headTop"] < 0
    # ...while the tab strip stayed pinned to the top of the detail page.
    assert placed["tabsTop"] == placed["detailTop"]


def test_reopening_a_pull_request_starts_back_on_the_unscrolled_files_tab(
    sidebar_page: Page,
) -> None:
    """The shell always renders the files tab, so a leftover scroll mode would fight it."""
    left_over = sidebar_page.evaluate(
        """() => { switchDetailTab('conversation');
            try { renderDetailShell(); } catch (e) {}
            const d = document.getElementById('detail');
            return {scrolls: d.classList.contains('scrolls'),
                    filesTabOn: document.querySelector('.dtab[data-dtab="files"]').classList.contains('on')}; }"""
    )
    assert left_over == {"scrolls": False, "filesTabOn": True}


# ---------------------------------------------------------------------------
# dashboard list: paired changes across repos
# ---------------------------------------------------------------------------

# A branch open in two repos is one change split across them and groups under
# the branch; the same branch name inside a single repo is not a pair, and a PR
# whose status has not arrived yet has no branch to pair on. Everything that is
# not paired stays a plain row, in the order it was given (the sorted order).
_GROUPING_PRS = [
    {"repo": "octo/mngr", "number": 1, "title": "twin a", "state": "ready", "updated_at": "2026-09-15T00:00:00Z"},
    {"repo": "octo/tmpl", "number": 2, "title": "twin b", "state": "ready", "updated_at": "2026-09-15T00:00:00Z"},
    {"repo": "octo/mngr", "number": 3, "title": "solo", "state": "ready", "updated_at": "2026-09-15T00:00:00Z"},
    {"repo": "octo/solo", "number": 4, "title": "lone branch twin", "state": "ready", "updated_at": "2026-09-15T00:00:00Z"},
    {"repo": "octo/solo", "number": 5, "title": "same branch, same repo", "state": "ready", "updated_at": "2026-09-15T00:00:00Z"},
    {"repo": "octo/tmpl", "number": 6, "title": "status not in yet", "state": "ready", "updated_at": "2026-09-15T00:00:00Z"},
]


def _status(head: str, base: str = "main") -> dict:
    """A loaded status row -- rowHTML reads the whole shape, grouping only ``head``/``base``."""
    return {
        "head": head,
        "base": base,
        "state": "ready",
        "ci": {"verdict": "passing"},
        "review_decision": "none",
        "has_conflicts": False,
        "diffstat": {"additions": 1, "deletions": 0, "changed_files": 1},
    }


_GROUPING_STATUS = {
    "octo/mngr#1": _status("gabriel/paired"),
    "octo/tmpl#2": _status("gabriel/paired"),
    "octo/mngr#3": _status("gabriel/only-here"),
    "octo/solo#4": _status("gabriel/twice-in-one-repo"),
    "octo/solo#5": _status("gabriel/twice-in-one-repo"),
}


def _base_not_merged(route) -> None:  # noqa: ANN001 -- playwright's Route
    """The conflict fix's base check: the PR's own base, not merged (no GitHub reached)."""
    base = parse_qs(urlparse(route.request.url).query)["base"][0]
    route.fulfill(json={"base": base, "suggested": base, "default_branch": "main", "merged_pr": None})


@pytest.fixture
def list_page(served_url: str, browser: Browser) -> Iterator[Page]:
    """A page with the crafted status cache in place, ready to build list units.

    ``boot()`` runs on load, so its dashboard fetch is stubbed out -- otherwise
    it would hit real GitHub and land on top of the crafted state mid-test.

    Stubbing it is not on its own enough: the tests install their own
    ``LIST_DATA`` and render it, and boot's continuation -- which assigns
    ``LIST_DATA``, rebuilds the whole of ``#list``, and clears the progress strip
    -- would overwrite that wholesale if it landed afterwards. So the fixture
    waits for boot to have finished rather than merely for app.js to have parsed.
    boot holds the strip up from its first synchronous statement until its last,
    and assigns ``LIST_DATA`` in between, so those two together say it is done.
    """
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    page.route("**/api/prs", lambda route: route.fulfill(json=_EMPTY_LIST))
    page.route("**/api/paseo", lambda route: route.fulfill(json=_NO_PASEO))
    page.route("**/api/paseo/agent-options", lambda route: route.fulfill(json=_AGENT_OPTIONS))
    page.route("**/api/fix-base?*", _base_not_merged)
    page.goto(served_url)
    page.wait_for_function("typeof listUnits === 'function'")
    page.wait_for_function("LIST_DATA !== null && LOADING === null")
    page.evaluate("(cache) => { STATUS_CACHE = cache; CURRENT_GROUP = 'grouped'; }", _GROUPING_STATUS)
    try:
        yield page
    finally:
        page.close()


def test_a_branch_open_in_two_repos_becomes_one_unit_in_place(list_page: Page) -> None:
    units = list_page.evaluate(
        """(prs) => listUnits(prs).map(u => u.pair
             ? {branch: u.pair.branch, nums: u.pair.prs.map(p => p.number)}
             : {row: u.pr.number})""",
        _GROUPING_PRS,
    )
    # The pair sits where its first member sorted, with its twin pulled up to
    # it; every other PR keeps its own place in the given order.
    assert units == [
        {"branch": "gabriel/paired", "nums": [1, 2]},
        {"row": 3},
        {"row": 4},
        {"row": 5},
        {"row": 6},
    ]


def test_pair_heading_names_the_branch_and_the_repos_it_spans(list_page: Page) -> None:
    head = list_page.evaluate(
        """(prs) => {
            const doc = new DOMParser().parseFromString(bucketHTML(prs), 'text/html');
            const pairs = [...doc.querySelectorAll('.pair')];
            return {
                count: pairs.length,
                branch: pairs[0].querySelector('.pair-branch').textContent,
                repos: pairs[0].querySelector('.pair-repos').textContent,
                n: pairs[0].querySelector('.pair-n').textContent,
                rows: pairs[0].querySelectorAll('.row').length,
            };
        }""",
        _GROUPING_PRS,
    )
    assert head == {
        "count": 1,
        "branch": "gabriel/paired",
        "repos": "octo/mngr + octo/tmpl",
        "n": "2",
        "rows": 2,
    }


def test_a_manually_added_pr_joins_the_pair_it_belongs_to(list_page: Page) -> None:
    """Adding a PR by hand renders it before its status exists, and pairing is
    read off the head branch that only the status carries. So the add has to
    re-render once that lands: patching the added row's own markup in place
    leaves it stranded as a loose row next to the twin it belongs with, until a
    full reload."""
    placed = list_page.evaluate(
        """async (d) => {
            // Only the PR already on the dashboard has a status; the one being
            // added has none until the add fetches it, which is the whole point.
            STATUS_CACHE = {[d.first.repo + '#' + d.first.number]:
                            d.status[d.first.repo + '#' + d.first.number]};
            LIST_DATA = {authored: [], review_requested: [], tracked: [d.first]};
            CURRENT_GROUP = 'grouped'; CURRENT_FILTER = 'all'; SEARCH = '';
            renderList();
            const real = {api, api2, dialog: addTrackedDialog};
            addTrackedDialog = async () => ({repo: d.added.repo, number: d.added.number});
            api2 = async () => d.added;
            api = async (path) => path.includes('/status')
                ? d.status[d.added.repo + '#' + d.added.number] : real.api(path);
            try { await actionAddTracked(); }
            finally { api = real.api; api2 = real.api2; addTrackedDialog = real.dialog; }
            const pair = document.querySelector('#sec-tracked-rows .pair');
            return {
                branch: pair && pair.querySelector('.pair-branch').textContent,
                rows: pair && [...pair.querySelectorAll('.row')].map(r => r.dataset.key),
                loose: [...document.querySelectorAll('#sec-tracked-rows > .row')].map(r => r.dataset.key),
            };
        }""",
        {
            "first": {**_GROUPING_PRS[0], "tracked": True},
            "added": {**_GROUPING_PRS[1], "tracked": True},
            "status": _GROUPING_STATUS,
        },
    )
    assert placed == {"branch": "gabriel/paired", "rows": ["octo/mngr#1", "octo/tmpl#2"], "loose": []}


def test_every_pull_request_renders_exactly_once(list_page: Page) -> None:
    counts = list_page.evaluate(
        """(prs) => {
            const of = (html) => new DOMParser().parseFromString(html, 'text/html')
                .querySelectorAll('.row').length;
            const grouped = of(bucketHTML(prs));
            CURRENT_GROUP = 'none';
            const flat = bucketHTML(prs);
            CURRENT_GROUP = 'grouped';
            return {grouped, flat: of(flat), pairsInFlat: flat.includes('class="pair')};
        }""",
        _GROUPING_PRS,
    )
    # Pairing regroups rows without ever dropping or duplicating one, and the
    # flat view opts out of pairing entirely.
    assert counts == {"grouped": len(_GROUPING_PRS), "flat": len(_GROUPING_PRS), "pairsInFlat": False}


# ---------------------------------------------------------------------------
# dashboard list: stacks (PRs that merge into each other)
# ---------------------------------------------------------------------------

# The shape a real stack takes: a bottom PR (someone else's, pulled in as
# context) with *two* branches stacked on it -- one of them a cross-repo pair --
# so the stack is a tree, not a line.
_STACK_PRS = [
    {"repo": "octo/mngr", "number": 21, "title": "phase 8 mngr", "state": "ready", "updated_at": "2026-09-15T04:00:00Z"},
    {"repo": "octo/tmpl", "number": 22, "title": "phase 8 tmpl", "state": "ready", "updated_at": "2026-09-15T03:00:00Z"},
    {"repo": "octo/mngr", "number": 23, "title": "other branch off phase 7", "state": "ready", "updated_at": "2026-09-15T02:00:00Z"},
    {"repo": "octo/mngr", "number": 24, "title": "unstacked", "state": "ready", "updated_at": "2026-09-15T01:00:00Z"},
]
_STACK_BOTTOM = {
    "repo": "octo/mngr", "number": 20, "title": "phase 7", "state": "ready",
    "author": "someone-else", "is_mine": False, "updated_at": "2026-09-15T00:30:00Z",
}
_STACK_STATUS = {
    "octo/mngr#20": _status("phase-7", base="main"),
    "octo/mngr#21": _status("phase-8", base="phase-7"),
    "octo/tmpl#22": _status("phase-8", base="phase-7"),
    "octo/mngr#23": _status("sidebranch", base="phase-7"),
    "octo/mngr#24": _status("alone", base="main"),
}


@pytest.fixture
def stack_page(list_page: Page) -> Page:
    """The list page with the stack fixture loaded, bottom PR held as context."""
    list_page.evaluate(
        "(d) => { STATUS_CACHE = d.status; STACK_CONTEXT = {'octo/mngr#20': d.bottom}; }",
        {"status": _STACK_STATUS, "bottom": _STACK_BOTTOM},
    )
    return list_page


def test_two_branches_off_one_base_render_as_siblings_in_one_stack(stack_page: Page) -> None:
    entries = stack_page.evaluate(
        """(prs) => {
            const name = (u) => u.pair ? 'pair:' + u.pair.branch : 'pr:' + u.pr.number;
            const node = (n) => ({what: name(n.unit), children: n.children.map(node)});
            return stackEntries(listUnits(withStackContext(prs))).map(e => e.stack
              ? {base: e.stack.base, count: e.stack.count, tree: node(e.stack.tree)}
              : {alone: e.unit.pr ? e.unit.pr.number : e.unit.pair.branch});
        }""",
        _STACK_PRS,
    )
    assert entries == [
        {
            "base": "main",
            "count": 4,
            "tree": {
                "what": "pr:20",   # the bottom, pulled in as context
                "children": [      # both branches hang off it as siblings, not a chain
                    {"what": "pair:phase-8", "children": []},
                    {"what": "pr:23", "children": []},
                ],
            },
        },
        {"alone": 24},
    ]


def test_a_pr_merging_into_the_trunk_alone_is_not_a_stack(stack_page: Page) -> None:
    entries = stack_page.evaluate(
        "(prs) => stackEntries(listUnits(prs)).map(e => (e.stack ? 'stack' : 'alone'))",
        [_STACK_PRS[3]],
    )
    assert entries == ["alone"]


def test_stack_renders_children_nested_under_their_parent(stack_page: Page) -> None:
    rendered = stack_page.evaluate(
        """(prs) => {
            const doc = new DOMParser().parseFromString(bucketHTML(prs), 'text/html');
            const stack = doc.querySelector('.stack');
            const root = stack.querySelector('.stack-rows > .stack-node');
            return {
                base: stack.querySelector('.stack-base').textContent,
                count: stack.querySelector('.stack-n').textContent,
                // The children live inside the parent node, which is what the
                // rail and elbows are drawn from -- not a flat list of margins.
                rootRow: root.querySelector(':scope > .row').dataset.key,
                childCount: root.querySelectorAll(':scope > .stack-children > .stack-node').length,
                grandchildren: root.querySelectorAll(':scope > .stack-children > .stack-node > .stack-children').length,
                contextRows: [...doc.querySelectorAll('.row.context')].map(r => r.dataset.key),
                contextTag: doc.querySelector('.row.context .tag.ctx').textContent,
                outsideStack: doc.body.querySelectorAll(':scope > .row').length,
            };
        }""",
        _STACK_PRS,
    )
    assert rendered["base"] == "onto main"
    assert rendered["count"] == "4"        # 3 of yours + the one pulled in
    assert rendered["rootRow"] == "octo/mngr#20"
    assert rendered["childCount"] == 2     # the two branches off it
    assert rendered["grandchildren"] == 0  # neither is stacked any deeper
    assert rendered["contextRows"] == ["octo/mngr#20"]
    assert rendered["contextTag"] == "someone-else"
    assert rendered["outsideStack"] == 1   # the unstacked PR


def test_grouped_rows_are_wrapped_in_a_container_and_loose_ones_are_not(stack_page: Page) -> None:
    placement = stack_page.evaluate(
        """(prs) => {
            const doc = new DOMParser().parseFromString(bucketHTML(prs), 'text/html');
            const where = {};
            doc.querySelectorAll('.row').forEach(r => {
                where[r.dataset.key] = r.closest('.stack') ? (r.closest('.pair') ? 'pair-in-stack' : 'stack')
                    : r.closest('.pair') ? 'pair' : 'loose';
            });
            return where;
        }""",
        _STACK_PRS,
    )
    # Every grouped row sits inside a container element; only the unstacked,
    # unpaired PR is a bare row -- that difference is what the styling hangs on.
    assert placement == {
        "octo/mngr#20": "stack",
        "octo/mngr#21": "pair-in-stack",
        "octo/tmpl#22": "pair-in-stack",
        "octo/mngr#23": "stack",
        "octo/mngr#24": "loose",
    }


def test_closing_a_borrowed_context_row_takes_it_off_the_page_and_undo_puts_it_back(
    stack_page: Page,
) -> None:
    """A borrowed row carries the same right-click menu as any other, and the
    bottom of a stack is typically a colleague's PR in a repo you *can* write
    to -- so "Close…" on one really closes it. It therefore has to leave the
    page, and the close flash's "Undo" has to be able to put it back, even
    though it lives in STACK_CONTEXT rather than in one of your buckets."""
    out = stack_page.evaluate(
        """(mine) => {
            LIST_DATA = {authored: mine, review_requested: [], tracked: []};
            CURRENT_GROUP = 'grouped'; CURRENT_FILTER = 'all'; SEARCH = '';
            renderList();
            const keys = () => [...document.querySelectorAll('.row')].map(r => r.dataset.key);
            const before = keys();
            const removed = removeFromList('octo/mngr', 20);
            const after = keys();
            addToList(removed && removed.pr, removed && removed.bucket);
            return {
                before, after,
                bucket: removed ? removed.bucket : 'nothing removed',
                restored: keys(),
                stillContext: [...document.querySelectorAll('.row.context')].map(r => r.dataset.key),
            };
        }""",
        [_STACK_PRS[0]],
    )
    assert out["before"] == ["octo/mngr#20", "octo/mngr#21"]
    # Borrowed, so it belongs to no bucket of yours -- but it still goes away...
    assert out["bucket"] is None
    assert out["after"] == ["octo/mngr#21"]
    # ...and undo restores it as what it was: context, not work of your own.
    assert out["restored"] == ["octo/mngr#20", "octo/mngr#21"]
    assert out["stillContext"] == ["octo/mngr#20"]


def test_a_base_head_cycle_does_not_hang_the_list(stack_page: Page) -> None:
    # Two PRs each claiming to merge into the other cannot happen on GitHub, but
    # the walk up to a root must terminate regardless of what the API says.
    entries = stack_page.evaluate(
        """(prs) => {
            STATUS_CACHE['octo/mngr#21'] = {...STATUS_CACHE['octo/mngr#21'], base: 'sidebranch'};
            STATUS_CACHE['octo/mngr#23'] = {...STATUS_CACHE['octo/mngr#23'], base: 'phase-8'};
            return stackEntries(listUnits(prs)).length;
        }""",
        _STACK_PRS[:3],
    )
    assert entries >= 1


def test_the_walk_asks_about_every_missing_base_in_one_request(stack_page: Page) -> None:
    asked = stack_page.evaluate(
        """async (d) => {
            const rounds = [];
            const announced = [];
            LIST_DATA = {authored: d.prs, review_requested: [], tracked: []};
            STACK_CONTEXT = {}; WALKED_BASES = new Set();
            renderList();
            const realApi2 = api2;
            api2 = async (path, body) => {
                rounds.push(body.wanted);
                if (LOADING && !announced.includes(LOADING.label)) announced.push(LOADING.label);
                return {parents: body.wanted.map(w => ({...w,
                    pr: w.branch === 'phase-7' && w.repo === 'octo/mngr' ? d.bottom : null}))};
            };
            try { await walkStacks(); } finally { api2 = realApi2; }
            return {rounds, pulledIn: Object.keys(STACK_CONTEXT), announced, loadingAtEnd: LOADING};
        }""",
        {"prs": _STACK_PRS, "bottom": {**_STACK_BOTTOM, "status": _STACK_STATUS["octo/mngr#20"]}},
    )
    # "main" is a trunk, so it is never asked about. The bases that are: phase-7
    # in each repo whose PRs merge into it -- branches are per-repo, so the twin
    # in the other repo is its own question, answered "no PR". Both go in one
    # request, and the walk stops as soon as a round adds nothing new.
    assert asked["rounds"] == [[
        {"repo": "octo/mngr", "branch": "phase-7"},
        {"repo": "octo/tmpl", "branch": "phase-7"},
    ]]
    assert asked["pulledIn"] == ["octo/mngr#20"]
    # The walk announces itself while it runs and takes the strip down after.
    assert asked["announced"] == ["Following the branches your pull requests merge into"]
    assert asked["loadingAtEnd"] is None


def test_a_borrowed_pr_arrives_with_the_status_that_reveals_the_next_base(stack_page: Page) -> None:
    """The row comes back carrying its own status, so a stack several deep costs
    one request per level rather than one per level plus one per PR found."""
    out = stack_page.evaluate(
        """async (d) => {
            let statusFetches = 0;
            LIST_DATA = {authored: d.prs, review_requested: [], tracked: []};
            STACK_CONTEXT = {}; WALKED_BASES = new Set();
            renderList();
            const realApi = api, realApi2 = api2;
            api = async (path) => { if (path.includes('/status')) statusFetches++; return realApi(path); };
            api2 = async (path, body) => ({parents: body.wanted.map(w => ({...w,
                pr: w.branch === 'phase-7' && w.repo === 'octo/mngr' ? d.bottom : null}))});
            try { await walkStacks(); } finally { api = realApi; api2 = realApi2; }
            return {statusFetches, cachedBase: (STATUS_CACHE['octo/mngr#20'] || {}).base};
        }""",
        {"prs": _STACK_PRS, "bottom": {**_STACK_BOTTOM, "status": _STACK_STATUS["octo/mngr#20"]}},
    )
    assert out == {"statusFetches": 0, "cachedBase": "main"}


def test_toggling_into_the_grouped_view_mid_load_leaves_the_walk_to_the_status_pass(
    stack_page: Page,
) -> None:
    """The status pass is the minute the toggle is most likely to be clicked in,
    and it walks the stacks itself when it ends. A walk started alongside it
    would take turns with it on the one progress strip -- and the strip rebuilds
    its markup whenever the stage changes, so alternating stages restart the
    spinner on every tick, which is what patching it in place exists to avoid."""
    asked = stack_page.evaluate(
        """async (d) => {
            const asked = [];
            STACK_CONTEXT = {}; WALKED_BASES = new Set();
            LIST_DATA = {authored: d.prs, review_requested: [], tracked: []};
            CURRENT_GROUP = 'none';
            renderList();
            const realApi2 = api2;
            api2 = async (path, body) => {
                asked.push(...body.wanted);
                return {parents: body.wanted.map(w => ({...w, pr: null}))};
            };
            const click = (g) => document.querySelector(`.segbtn[data-group="${g}"]`).click();
            const settle = () => new Promise(r => setTimeout(r, 50));
            try {
                STATUS_PASS_RUNNING = true;
                click('grouped');
                await settle();
                const duringPass = asked.length;
                // The same click once the pass is over does ask.
                STATUS_PASS_RUNNING = false;
                click('none');
                click('grouped');
                await settle();
                return {duringPass, afterPass: asked.length, stripAtEnd: LOADING};
            } finally { api2 = realApi2; STATUS_PASS_RUNNING = false; }
        }""",
        {"prs": _STACK_PRS},
    )
    assert asked == {"duringPass": 0, "afterPass": 2, "stripAtEnd": None}


def test_two_walks_asked_for_at_once_still_ask_each_base_once(stack_page: Page) -> None:
    """boot walks the stacks after the list lands, so the group toggle can ask
    for a walk while that one is still pending. What keeps the two from putting
    the same question to GitHub twice is that a round claims every base it is
    about to ask about *before* the request goes out, and synchronously, so the
    second walk finds nothing left to ask."""
    asked = stack_page.evaluate(
        """async (d) => {
            const rounds = [];
            LIST_DATA = {authored: d.prs, review_requested: [], tracked: []};
            STACK_CONTEXT = {}; WALKED_BASES = new Set();
            renderList();
            const realApi2 = api2;
            api2 = async (path, body) => {
                rounds.push(body.wanted);
                // Stay in flight, so a walk started alongside really overlaps.
                await new Promise(r => setTimeout(r, 25));
                return {parents: body.wanted.map(w => ({...w,
                    pr: w.branch === 'phase-7' && w.repo === 'octo/mngr' ? d.bottom : null}))};
            };
            try { await Promise.all([walkStacks(), walkStacks()]); }
            finally { api2 = realApi2; }
            const asked = rounds.flat().map(w => w.repo + '#' + w.branch);
            return {asked, duplicated: asked.filter((w, i) => asked.indexOf(w) !== i),
                    pulledIn: Object.keys(STACK_CONTEXT)};
        }""",
        {"prs": _STACK_PRS, "bottom": {**_STACK_BOTTOM, "status": _STACK_STATUS["octo/mngr#20"]}},
    )
    assert asked["asked"] == ["octo/mngr#phase-7", "octo/tmpl#phase-7"]
    assert asked["duplicated"] == []
    assert asked["pulledIn"] == ["octo/mngr#20"]


def test_overlapping_walks_ask_once_across_a_wide_round(stack_page: Page) -> None:
    """The claim above has to hold for a round far wider than the fixture's two
    bases, which is the size that happens in practice: the round is claimed as a
    whole, so a second walk starting while the request is in flight finds every
    base already spoken for rather than re-asking the ones still pending."""
    asked = stack_page.evaluate(
        """async () => {
            // Every one of these merges into a base no listed PR owns, so every
            // one of them is a question the walk has to ask.
            const prs = [], status = {};
            for (let i = 0; i < 9; i++) {
                const number = 100 + i;
                prs.push({repo: 'octo/mngr', number, title: 'stacked ' + i,
                          state: 'ready', updated_at: '2026-09-15T00:00:00Z'});
                status['octo/mngr#' + number] = {head: 'head-' + i, base: 'base-' + i,
                                                 state: 'ready', ci: {verdict: 'passing'},
                                                 review_decision: 'none', has_conflicts: false,
                                                 diffstat: {additions: 1, deletions: 0, changed_files: 1}};
            }
            const rounds = [];
            STATUS_CACHE = status; STACK_CONTEXT = {}; WALKED_BASES = new Set();
            LIST_DATA = {authored: prs, review_requested: [], tracked: []};
            renderList();
            const realApi2 = api2;
            api2 = async (path, body) => {
                rounds.push(body.wanted);
                // Stay in flight, so a walk started alongside really overlaps.
                await new Promise(r => setTimeout(r, 25));
                return {parents: body.wanted.map(w => ({...w, pr: null}))};
            };
            try { await Promise.all([walkStacks(), walkStacks()]); }
            finally { api2 = realApi2; }
            const asked = rounds.flat().map(w => w.repo + '#' + w.branch);
            return {requests: rounds.length, count: asked.length,
                    duplicated: asked.filter((w, i) => asked.indexOf(w) !== i)};
        }"""
    )
    # Nine branches, asked once each -- and in a single request, not nine.
    assert asked == {"requests": 1, "count": 9, "duplicated": []}


def test_a_lookup_that_fails_still_counts_towards_the_stage_it_is_timing(stack_page: Page) -> None:
    """A failed round ends the walk rather than throwing, so the counter has to
    tick for it too. A tally counting only successes sticks short of its total --
    and a rate-limit hiccup is exactly when a stage that has finished working
    must not read as one that is stuck."""
    ticks = stack_page.evaluate(
        """async (d) => {
            const ticks = [];
            LIST_DATA = {authored: d.prs, review_requested: [], tracked: []};
            STACK_CONTEXT = {}; WALKED_BASES = new Set();
            renderList();
            const real = {api2, setLoading};
            setLoading = (label, done, total) => {
                ticks.push([label, done, total]);
                real.setLoading(label, done, total);
            };
            api2 = async () => { throw new Error('rate limited'); };
            try { await walkStacks(); }
            finally { api2 = real.api2; setLoading = real.setLoading; }
            return ticks.filter(t => t[0] === 'Following the branches your pull requests merge into');
        }""",
        {"prs": _STACK_PRS, "bottom": _STACK_BOTTOM, "status": _STACK_STATUS},
    )
    # Two bases to look up, both failing -- and the stage still counts to 2/2.
    assert ticks[0] == ["Following the branches your pull requests merge into", 0, 2]
    assert ticks[-1] == ["Following the branches your pull requests merge into", 2, 2]


def test_a_lookup_that_fails_is_reported_rather_than_read_as_the_bottom(stack_page: Page) -> None:
    """The route reports a failed lookup (rate limit, revoked access) instead of
    answering "no PR", precisely so it can be told apart from the bottom of a
    stack. The base is claimed before the request, so it is never asked again
    this session -- meaning a dropped failure leaves a stack silently missing the
    PR it rests on, which reads exactly like a stack that has none. One report
    per walk, counting the branches it leaves unanswered rather than the rounds
    that failed: a round is one request covering many branches.
    """
    out = stack_page.evaluate(
        """async (d) => {
            LIST_DATA = {authored: d.prs, review_requested: [], tracked: []};
            STACK_CONTEXT = {}; WALKED_BASES = new Set();
            renderList();
            const realApi2 = api2;
            api2 = async () => { throw new Error('API rate limit exceeded'); };
            try { await walkStacks(); } finally { api2 = realApi2; }
            const toast = document.getElementById('defToast');
            return {shown: !!toast && toast.classList.contains('show'),
                    text: toast ? toast.textContent : null};
        }""",
        {"prs": _STACK_PRS},
    )
    assert out["shown"] is True
    # Both bases failed, and the message says so once, carrying the reason.
    assert out["text"] == "Couldn't follow 2 branches your PRs merge into: API rate limit exceeded"


def test_a_walk_with_nothing_to_report_stays_quiet(stack_page: Page) -> None:
    """The report is for failures only -- a walk that simply found no open PR on
    a base has reached the bottom of the stack, which is the ordinary case."""
    out = stack_page.evaluate(
        """async (d) => {
            LIST_DATA = {authored: d.prs, review_requested: [], tracked: []};
            STACK_CONTEXT = {}; WALKED_BASES = new Set();
            renderList();
            const realApi2 = api2;
            api2 = async (path, body) => ({parents: body.wanted.map(w => ({...w, pr: null}))});
            try { await walkStacks(); } finally { api2 = realApi2; }
            const toast = document.getElementById('defToast');
            return !!toast && toast.classList.contains('show');
        }""",
        {"prs": _STACK_PRS},
    )
    assert out is False


# ---------------------------------------------------------------------------
# load progress
# ---------------------------------------------------------------------------


def test_a_finished_stage_does_not_take_down_the_strip_another_stage_owns(list_page: Page) -> None:
    """Stages overlap: the stack walk can still be finishing while statuses are
    arriving (or the other way round). Whichever ends first must leave the strip
    alone unless it is still showing its own stage, or the load looks finished
    while the page is visibly still working."""
    shown = list_page.evaluate(
        """() => {
            const label = () => {
                const el = document.getElementById('loadbar');
                return el.classList.contains('hidden') ? null : el.querySelector('.loadlabel').textContent;
            };
            const out = {};
            setLoading('Following the branches your pull requests merge into', 1, 2);
            setLoading('Checking each pull request\\'s status', 4, 9);
            // The walk finishes now -- but the strip has moved on to another stage.
            clearLoadingIfStage('Following the branches your pull requests merge into');
            out.survived = label();
            // The stage that owns it can still take it down.
            clearLoadingIfStage('Checking each pull request\\'s status');
            out.cleared = label();
            return out;
        }"""
    )
    assert shown == {"survived": "Checking each pull request's status", "cleared": None}


def test_progress_strip_names_the_stage_and_counts_it_off(list_page: Page) -> None:
    shown = list_page.evaluate(
        """() => {
            const read = () => {
                const el = document.getElementById('loadbar');
                const fill = el.querySelector('.loadfill');
                const count = el.querySelector('.loadcount');
                return {
                    hidden: el.classList.contains('hidden'),
                    label: (el.querySelector('.loadlabel') || {}).textContent,
                    count: count && !count.classList.contains('hidden') ? count.textContent : null,
                    countSpoken: count ? count.getAttribute('aria-hidden') !== 'true' : null,
                    width: fill ? fill.style.width : null,
                    sweeping: fill ? fill.classList.contains('sweep') : null,
                };
            };
            const out = {};
            setLoading('Checking each pull request\\'s status', 13, 52);
            out.counted = read();
            setLoading('Fetching your pull requests from GitHub');
            out.unknown = read();
            setLoading(null);
            out.done = read();
            return out;
        }"""
    )
    # A stage with a known size fills proportionally and shows the tally...
    assert shown["counted"]["label"] == "Checking each pull request's status"
    assert shown["counted"]["count"] == "13/52"
    assert shown["counted"]["width"] == "25%"
    assert shown["counted"]["sweeping"] is False
    # ...but the tally is kept out of the live region: it changes once per PR,
    # and a polite region fires on every mutation inside it, so leaving it in
    # would read a counter aloud dozens of times over the stage it is timing.
    assert shown["counted"]["countSpoken"] is False
    # ...one without sweeps instead of faking a proportion, and shows no tally.
    assert shown["unknown"]["count"] is None
    assert shown["unknown"]["sweeping"] is True
    # When there is nothing left to wait for, the strip goes away entirely.
    assert shown["done"]["hidden"] is True
    assert shown["done"]["label"] is None


def test_a_stage_with_no_total_sweeps_a_segment_not_the_whole_track(list_page: Page) -> None:
    """The indeterminate fill is a short segment that travels the track -- that
    is what reads as "still working, size unknown". Its width comes from the
    ``sweep`` rule, so writing an inline width for this stage would beat the
    stylesheet and stretch the segment across the whole track, turning the sweep
    into a full bar sliding on and off. Measured on the laid-out box rather than
    on a frame of the animation (which only moves the margin), so this does not
    depend on the page painting.
    """
    measured = list_page.evaluate(
        """() => {
            const read = () => {
                const fill = document.querySelector('#loadbar .loadfill');
                return {fill: fill.getBoundingClientRect().width,
                        track: fill.parentElement.getBoundingClientRect().width};
            };
            const out = {};
            setLoading('Fetching your pull requests from GitHub');
            out.unknown = read();
            setLoading('Checking each pull request\\'s status', 13, 52);
            out.counted = read();
            setLoading(null);
            return out;
        }"""
    )
    assert measured["unknown"]["track"] > 0
    # The sweeping segment is a fraction of the track, not all of it...
    assert measured["unknown"]["fill"] == pytest.approx(0.4 * measured["unknown"]["track"], rel=0.02)
    # ...while a counted stage does fill to its proportion.
    assert measured["counted"]["fill"] == pytest.approx(0.25 * measured["counted"]["track"], rel=0.02)


def test_a_still_loading_signal_never_breathes_up_to_a_settled_one(list_page: Page) -> None:
    """A row whose status has not arrived shows "..." for CI and review, dimmed
    and breathing so it does not read as the answer "nothing". An animated value
    beats the declaration beside it, so animating with the CI dot's ``pulse`` --
    whose peak is fully opaque -- would leave a static ``opacity`` inert and put
    the waiting signal at a settled row's weight twice a second, which is exactly
    what the dimming is for. Asserted on the keyframes rather than on a sampled
    frame, so it does not depend on the page painting.
    """
    read = list_page.evaluate(
        """() => {
            // app.css only: the webfont sheet is cross-origin and its cssRules
            // are not readable.
            const sheet = [...document.styleSheets].find(s => (s.href || '').endsWith('app.css'));
            const rules = [...sheet.cssRules];
            const named = (n) => [...rules.find(r => r.name === n && r.cssRules).cssRules]
                .map(k => parseFloat(k.style.opacity));
            const animationOf = (sel) => rules.find(r => r.selectorText === sel).style.animationName;
            return {
                loadingAnimation: animationOf('.sig.loading'),
                loadingOpacities: named(animationOf('.sig.loading')),
                ciDotOpacities: named(animationOf('.dot.pulse')),
            };
        }"""
    )
    # Every frame of the waiting signal stays under a settled signal's weight...
    assert max(read["loadingOpacities"]) < 1.0
    assert min(read["loadingOpacities"]) > 0
    # ...while the CI-running dot, which is a status signal rather than chrome,
    # still pulses all the way up.
    assert max(read["ciDotOpacities"]) == 1.0


def test_a_still_loading_signal_stays_dimmed_when_motion_is_turned_down(
    served_url: str, browser: Browser
) -> None:
    """The dimming says *waiting* as against *answered*, which is a state and not
    decoration -- so it cannot live in the animation alone. The stylesheet drops
    every animation under ``prefers-reduced-motion: reduce``, and with nothing
    but the breathing to carry it a signal whose status has not arrived would
    render at exactly a settled row's weight for the whole minute the status pass
    takes. Its own page, since the preference is a context-level one.
    """
    page = browser.new_page(viewport={"width": 1200, "height": 800}, reduced_motion="reduce")
    page.route("**/api/prs", lambda route: route.fulfill(json=_EMPTY_LIST))
    page.route("**/api/paseo", lambda route: route.fulfill(json=_NO_PASEO))
    page.route("**/api/paseo/agent-options", lambda route: route.fulfill(json=_AGENT_OPTIONS))
    try:
        page.goto(served_url)
        page.wait_for_function("typeof rowHTML === 'function'")
        read = page.evaluate(
            """() => {
                // A row with no entry in STATUS_CACHE -- the state every row is
                // in until its status lands.
                const host = document.createElement('div');
                host.innerHTML = rowHTML({repo: 'octo/mngr', number: 1, title: 'waiting',
                                          state: 'ready', updated_at: '2026-09-15T00:00:00Z'});
                document.body.appendChild(host);
                const style = getComputedStyle(host.querySelector('.sig.loading'));
                const out = {animation: style.animationName, opacity: parseFloat(style.opacity)};
                host.remove();
                return out;
            }"""
        )
    finally:
        page.close()
    # The breathing really is gone here, which is the whole point...
    assert read["animation"] == "none"
    # ...and the waiting signal is still visibly dimmer than a settled one.
    assert read["opacity"] < 1.0


def test_progress_strip_survives_a_toolbar_rebuild(list_page: Page) -> None:
    label = list_page.evaluate(
        """() => {
            LIST_DATA = {authored: [], review_requested: [], tracked: []};
            setLoading('Checking each pull request\\'s status', 1, 2);
            renderList();   // rebuilds the toolbar, and with it the strip
            const el = document.getElementById('loadbar');
            return {hidden: el.classList.contains('hidden'),
                    label: (el.querySelector('.loadlabel') || {}).textContent};
        }"""
    )
    assert label == {"hidden": False, "label": "Checking each pull request's status"}


def test_counting_within_a_stage_keeps_the_same_spinner_running(list_page: Page) -> None:
    """The status stage ticks once per PR for about a minute. Replacing the
    strip's markup on each tick throws the spinner element away and builds a new
    one, which restarts its CSS animation -- so the spinner sits at its start
    angle for exactly the wait it exists to explain. Keeping the *same element*
    across the ticks is what keeps the animation running, so that is what is
    asserted here: it holds regardless of whether this page is painting frames,
    whereas measuring how far the spinner turned would not.
    """
    moved = list_page.evaluate(
        """() => {
            const spin = () => document.getElementById('loadbar').querySelector('.spin');
            setLoading('Checking each pull request\\'s status', 0, 52);
            const first = spin();
            let sameElement = true;
            for (let i = 1; i <= 6; i++) {
                setLoading('Checking each pull request\\'s status', i, 52);
                if (spin() !== first) sameElement = false;
            }
            const out = {sameElement,
                         count: document.querySelector('.loadcount').textContent,
                         width: document.querySelector('.loadfill').style.width};
            // A genuinely new stage does rebuild, so its own animations start clean.
            setLoading('Following the branches your pull requests merge into', 0, 2);
            out.rebuiltForNewStage = spin() !== first;
            setLoading(null);
            return out;
        }"""
    )
    assert moved["sameElement"] is True, "the spinner is rebuilt per tick, restarting its animation"
    # ...while the parts that should move still did.
    assert moved["count"] == "6/52"
    assert moved["width"] == "12%"
    assert moved["rebuiltForNewStage"] is True


def test_a_finished_stage_can_be_shown_again(list_page: Page) -> None:
    """Clearing the strip empties it, so the stage it was showing has to be
    forgotten too -- otherwise re-entering that same stage (a refresh, or the
    stack walk running twice) would try to patch markup that is no longer there."""
    again = list_page.evaluate(
        """() => {
            setLoading('Checking each pull request\\'s status', 1, 4);
            setLoading(null);
            setLoading('Checking each pull request\\'s status', 2, 4);
            const el = document.getElementById('loadbar');
            return {hidden: el.classList.contains('hidden'),
                    label: (el.querySelector('.loadlabel') || {}).textContent,
                    count: (el.querySelector('.loadcount') || {}).textContent};
        }"""
    )
    assert again == {"hidden": False, "label": "Checking each pull request's status", "count": "2/4"}


def test_refresh_clicked_mid_load_does_not_start_a_second_load(list_page: Page) -> None:
    """A load runs for about a minute, so the Refresh click that lands in the
    middle of one is the ordinary case. A second load alongside the first resets
    the stack walk's bookkeeping out from under it, clears the flag saying a
    status pass is running while one still is, and leaves that pass and the first
    load's stack walk taking turns on the single strip -- which rebuilds, and so
    restarts its spinner and re-announces itself, on every tick. It would also put
    a second round of four-calls-per-PR against the rate limit the pool is capped
    for. So the click is a no-op, and has to be one without throwing away the
    statuses already in hand or leaving the user wondering if it registered.
    """
    out = list_page.evaluate(
        """async (empty) => {
            const realApi = api;
            const calls = [];
            let release;
            const gate = new Promise(r => { release = r; });
            api = async (path) => {
                calls.push(path);
                // Park the load on its first fetch, so the second click really
                // does land in the middle of one.
                if (path === 'api/prs') { await gate; return empty; }
                return realApi(path);
            };
            const listFetches = () => calls.filter(p => p === 'api/prs').length;
            const settle = () => new Promise(r => setTimeout(r, 30));
            const btn = document.getElementById('refreshBtn');
            try {
                btn.click();
                await settle();
                // Statuses gathered so far stand in for the minute's work a
                // second load would throw away.
                STATUS_CACHE = {'octo/mngr#1': {head: 'a', base: 'main'}};
                btn.click();
                await settle();
                const toast = document.getElementById('defToast');
                const mid = {fetches: listFetches(), kept: Object.keys(STATUS_CACHE),
                             said: !!toast && toast.classList.contains('show') && toast.textContent};
                release();
                await settle();
                // ...and once that load is done, Refresh works again.
                btn.click();
                await settle();
                return {mid, afterFetches: listFetches(), running: BOOT_RUNNING};
            } finally { api = realApi; }
        }""",
        _EMPTY_LIST,
    )
    # The click mid-load fetched nothing, kept the statuses, and said why.
    assert out["mid"]["fetches"] == 1
    assert out["mid"]["kept"] == ["octo/mngr#1"]
    assert "Already refreshing" in out["mid"]["said"]
    # The next click, once the first load had finished, did start a load.
    assert out["afterFetches"] == 2
    assert out["running"] is False


def test_one_borrowed_pr_under_yours_and_theirs_is_one_stack_drawn_once(list_page: Page) -> None:
    """A PR you authored and a PR awaiting your review can rest on the *same*
    borrowed branch. The page is laid out once across all your lists, so the two
    form one stack on it -- never two stacks each drawing the borrowed PR, which
    would show one PR twice (and a status refresh, finding a row by its key,
    would only ever update the first copy). The stack goes whole to the section
    of the member that needs you soonest: the review someone asked you for."""
    drawn = list_page.evaluate(
        """(d) => {
            STATUS_CACHE = d.status;
            STACK_CONTEXT = {'octo/mngr#20': d.bottom};
            LIST_DATA = {authored: d.mine, review_requested: d.theirs, tracked: []};
            CURRENT_GROUP = 'grouped'; CURRENT_FILTER = 'all'; SEARCH = '';
            renderList();
            const keys = [...document.querySelectorAll('.row')].map(r => r.dataset.key);
            return {
                keys,
                duplicated: keys.filter((k, i) => keys.indexOf(k) !== i),
                sections: [...document.querySelectorAll('#results > .section')].map(s => s.dataset.section),
                inTheirs: [...document.querySelectorAll('#sec-theirs-rows .row')].map(r => r.dataset.key),
                stacks: document.querySelectorAll('#sec-theirs-rows .stack').length,
                theirsCount: document.querySelector('#sec-theirs .n').textContent,
                // The borrowed row is still not counted as work of yours.
                counts: countByFilter(),
            };
        }""",
        {
            "status": _STACK_STATUS,
            "bottom": _STACK_BOTTOM,
            "mine": [{**_STACK_PRS[0], "is_mine": True}],  # octo/mngr#21, based on phase-7
            "theirs": [{**_STACK_PRS[2], "is_mine": False}],  # octo/mngr#23, also based on phase-7
        },
    )
    assert drawn["duplicated"] == []
    assert sorted(drawn["inTheirs"]) == ["octo/mngr#20", "octo/mngr#21", "octo/mngr#23"]
    assert drawn["stacks"] == 1
    # "To review" always shows; nothing else is left for it.
    assert drawn["sections"] == ["theirs", "review"]
    assert drawn["theirsCount"] == "2"
    assert drawn["counts"]["all"] == 2


def test_a_borrowed_pr_you_then_track_becomes_your_own_single_row(list_page: Page) -> None:
    """The walk borrows a PR because nothing on the dashboard listed it. Track
    that same PR afterwards and it *is* listed -- adding it pushes it into
    LIST_DATA.tracked and re-renders without a reload -- so it has to stop being
    borrowed: otherwise it is drawn twice (once inside the stack resting on it,
    once on its own), only the first copy is ever refreshed, and the viewer's
    own row wears someone else's author tag."""
    drawn = list_page.evaluate(
        """(d) => {
            STATUS_CACHE = d.status;
            STACK_CONTEXT = {'octo/mngr#20': d.bottom};
            // What actionAddTracked leaves behind: the borrowed PR is now a row
            // of the viewer's own, and STACK_CONTEXT still remembers borrowing it.
            LIST_DATA = {authored: d.mine, review_requested: [],
                         tracked: [{...d.bottom, tracked: true}]};
            CURRENT_GROUP = 'grouped'; CURRENT_FILTER = 'all'; SEARCH = '';
            renderList();
            const keys = [...document.querySelectorAll('.row')].map(r => r.dataset.key);
            return {
                keys,
                duplicated: keys.filter((k, i) => keys.indexOf(k) !== i),
                context: [...document.querySelectorAll('.row.context')].map(r => r.dataset.key),
                counts: countByFilter(),
            };
        }""",
        {
            "status": _STACK_STATUS,
            "bottom": _STACK_BOTTOM,
            "mine": [{**_STACK_PRS[0], "is_mine": True}],   # octo/mngr#21, based on phase-7
        },
    )
    assert drawn["duplicated"] == []
    assert sorted(drawn["keys"]) == ["octo/mngr#20", "octo/mngr#21"]
    # It is one of the viewer's rows now, counted as such, and nothing about it
    # says "borrowed".
    assert drawn["context"] == []
    assert drawn["counts"]["all"] == 2


def test_the_collapse_caret_is_drawn_rather_than_set_as_a_glyph(stack_page: Page) -> None:
    """The caret is the only thing that says whether a group is open, and the
    triangle characters are missing from plenty of font stacks (they render as a
    notdef box). Drawing it with borders makes it independent of the fonts, and
    it has to actually turn between the two states."""
    caret = stack_page.evaluate(
        """(prs) => {
            // Its own container, so the assertion does not race whatever boot()
            // is doing to #results -- but attached, since layout is the point.
            const host = document.createElement('div');
            host.innerHTML = bucketHTML(prs);
            document.body.appendChild(host);
            const head = host.querySelector('.stack-head');
            const el = head.querySelector('.caret');
            el.style.transition = 'none';   // read the settled angle, not a tween
            const box = () => el.getBoundingClientRect();
            const turn = () => getComputedStyle(el).transform;
            const open = {text: el.textContent, w: box().width, h: box().height, t: turn()};
            head.closest('.stack').classList.add('collapsed');
            const shut = {w: box().width, h: box().height, t: turn()};
            host.remove();
            return {open, shut};
        }""",
        _STACK_PRS,
    )
    # Nothing is typeset -- the shape comes entirely from the borders...
    assert caret["open"]["text"] == ""
    assert caret["open"]["w"] > 0 and caret["open"]["h"] > 0
    # ...and it points somewhere different depending on the state.
    assert caret["open"]["t"] != caret["shut"]["t"]


def test_the_toolbar_icons_are_drawn_rather_than_set_as_glyphs(list_page: Page) -> None:
    """Same reason as the caret above: the Refresh button's U+21BB and the search
    box's U+26B2 are absent from the font stacks a stock container has, so both
    fell back to a notdef box. Drawn in ``currentColor`` they render everywhere
    and still follow the colour of the text beside them. Asserted on the laid-out
    box, not just on the markup, since an icon that is present but collapses to
    nothing is the same failure to the eye.
    """
    icons = list_page.evaluate(
        """() => {
            const read = (sel) => {
                const slot = document.querySelector(sel);
                const svg = slot.querySelector('svg');
                const box = svg ? svg.getBoundingClientRect() : {width: 0, height: 0};
                return {typeset: slot.textContent.trim(), hasSvg: !!svg,
                        w: box.width, h: box.height,
                        stroke: svg && svg.getAttribute('stroke')};
            };
            return {refresh: read('#refreshBtn .ri'), search: read('.search .si')};
        }"""
    )
    for where, icon in icons.items():
        assert icon["hasSvg"] is True, where
        # Nothing is typeset, so no font has to carry the character...
        assert icon["typeset"] == "", where
        # ...and the shape actually occupies space.
        assert icon["w"] > 0 and icon["h"] > 0, where
        # ...and takes its colour from the text it sits with.
        assert icon["stroke"] == "currentColor", where


# ---------------------------------------------------------------------------
# a dashboard that arrives complete: rows carrying their own status
# ---------------------------------------------------------------------------
#
# The list used to paint bare and fill in over about a minute, four REST calls
# per PR. Now one GraphQL request answers the whole dashboard and every searched
# row arrives with the status block the list renders. These tests drive the real
# ``boot()`` against that payload -- built by the real serializer, from the real
# GraphQL node shape, so the two halves cannot drift apart in the one place the
# rest of the suite stubs -- and assert on what the person actually gets: a
# finished list, pairs already drawn, and no per-PR status pass at all.


def _served_rows(*nodes: dict) -> list[dict]:
    """The rows ``/api/prs`` would return for those GraphQL PullRequest nodes."""
    return [github._row_from_node(node, viewer="me") for node in nodes]


_COMPLETE_LIST = {
    "viewer": "me",
    "authored": _served_rows(
        pr_node("octo/mngr", 1, author="me", head="gabriel/paired", base="main"),
        pr_node("octo/tmpl", 2, author="me", head="gabriel/paired", base="main"),
        pr_node("octo/mngr", 3, author="me", head="gabriel/conflicted", mergeable="CONFLICTING"),
    ),
    "review_requested": _served_rows(pr_node("octo/mngr", 4, author="them", head="theirs")),
    # A manually-added PR is still fetched per entry over REST, so it is the one
    # kind of row that arrives without a status and needs the filling-in pass.
    "tracked": [{"repo": "octo/other", "number": 9, "title": "tracked one",
                 "author": "them", "is_mine": False, "state": "ready",
                 "updated_at": "2024-01-02T00:00:00Z", "comments": 0,
                 "url": "https://github.com/octo/other/pull/9", "tracked": True}],
    "known_repos": ["octo/mngr", "octo/other", "octo/tmpl"],
}


class BootedPage(NamedTuple):
    """A booted page plus the per-PR status requests boot made along the way.

    The fetches ride alongside the page rather than being hung off it, because
    "which rows still had to be asked about one at a time" is the answer half of
    these tests turn on and nothing on ``Page`` carries it.
    """

    page: Page
    status_fetches: list[str]


@pytest.fixture
def booted_page(served_url: str, browser: Browser) -> Iterator[BootedPage]:
    """A page that ran the real ``boot()`` against a real-shaped complete list.

    Unlike the other fixtures here, this one lets boot do its whole job -- that
    is the thing under test -- so it also has to answer everything boot goes on
    to ask: the status of the one row that has none, and the stack walk's round.
    """
    page = browser.new_page(viewport={"width": 1200, "height": 800})
    asked: list[str] = []
    page.route("**/api/prs", lambda route: route.fulfill(json=_COMPLETE_LIST))
    page.route("**/api/paseo", lambda route: route.fulfill(json=_NO_PASEO))
    page.route("**/api/paseo/agent-options", lambda route: route.fulfill(json=_AGENT_OPTIONS))
    page.route(
        "**/api/pr/**/status",
        lambda route: (asked.append(route.request.url),
                       route.fulfill(json={"head": "tracked-branch", "base": "main", "state": "ready",
                                           "ci": {"verdict": "passing"}, "review_decision": "none",
                                           "has_conflicts": False,
                                           "diffstat": {"additions": 1, "deletions": 0, "changed_files": 1}})),
    )
    page.route("**/api/stack/parents", lambda route: route.fulfill(json={"parents": []}))
    page.goto(served_url)
    page.wait_for_function("LIST_DATA !== null && LOADING === null")
    try:
        yield BootedPage(page=page, status_fetches=asked)
    finally:
        page.close()


def test_the_list_paints_complete_without_a_status_pass(booted_page: BootedPage) -> None:
    """The searched rows carry their own status, so the pass that used to fill
    them in one at a time has nothing left to do for them -- the one request it
    still makes is for the manually-tracked PR, which has no status on it."""
    assert [url.rsplit("/api/", 1)[-1] for url in booted_page.status_fetches] == [
        "pr/octo/other/9/status"
    ]
    cached = booted_page.page.evaluate("Object.keys(STATUS_CACHE).sort()")
    assert cached == ["octo/mngr#1", "octo/mngr#3", "octo/mngr#4", "octo/other#9", "octo/tmpl#2"]


def test_branch_names_arrive_with_the_rows_so_pairs_are_drawn_on_the_first_paint(
    booted_page: BootedPage,
) -> None:
    """Pairing is keyed on the head branch. Over REST that arrived last, so a
    pair only formed once the whole status pass had settled; now it is on the row
    from the start, and the first thing drawn is already grouped."""
    booted_page.page.evaluate("() => { CURRENT_GROUP = 'grouped'; renderResults(); }")
    pairs = booted_page.page.evaluate(
        """() => [...document.querySelectorAll('.pair')].map(p => ({
             branch: p.querySelector('.pair-branch')?.textContent.trim(),
             nums: [...p.querySelectorAll('.row')].map(r => +r.dataset.num),
           }))"""
    )
    assert [p["nums"] for p in pairs] == [[1, 2]]


def test_a_conflicting_row_reads_as_conflicting_all_the_way_through(booted_page: BootedPage) -> None:
    """GraphQL says ``CONFLICTING`` where REST said ``dirty``, so the two paths
    describe the same PR in different words. What must not differ is what the
    person sees: the row is flagged, it counts as needing attention, and merging
    it is refused with a reason."""
    seen = booted_page.page.evaluate(
        """() => {
            const s = STATUS_CACHE['octo/mngr#3'];
            const row = new DOMParser().parseFromString(rowHTML(findPR('octo/mngr', 3)), 'text/html');
            return {flagged: /conflicts/i.test(row.body.textContent),
                    spine: spineColor(s), why: spineReason(findPR('octo/mngr', 3)),
                    attention: needsAttention(s), blocked: mergeBlockedReason(s)};
        }"""
    )
    assert seen["flagged"] is True
    assert seen["spine"] == "red"
    assert seen["why"] == "Needs attention: merge conflicts"
    assert seen["attention"] is True
    assert seen["blocked"] == "This PR has merge conflicts."


def test_a_settled_dashboard_leaves_no_progress_strip_up(booted_page: BootedPage) -> None:
    """The strip is there to explain a wait. With the list arriving complete the
    wait is seconds, and what is left must not read as still working."""
    assert booted_page.page.evaluate("LOADING") is None
    assert booted_page.page.evaluate("STATUS_PASS_RUNNING") is False


@pytest.mark.parametrize("decision", ["none", "approved", "changes requested"])
def test_reviewer_lgtm_badge_preserves_review_and_links_comment(list_page: Page, decision: str) -> None:
    result = list_page.evaluate(
        """decision => {
            const pr = {repo: 'octo/demo', number: 1, title: 'Demo', state: 'ready'};
            STATUS_CACHE['octo/demo#1'] = {
                head: 'feature', base: 'main', state: 'ready', ci: {verdict: 'failing'},
                review_decision: decision, has_conflicts: true,
                diffstat: {additions: 1, deletions: 0},
                reviewer_lgtm: {body: 'LGTM, but "wait" <please>',
                    url: 'https://github.com/octo/demo/pull/1#issuecomment-1', reviewer: 'octo-reviewer'},
            };
            LIST_DATA = {authored: [pr], review_requested: [], tracked: []};
            CURRENT_GROUP = 'none'; CURRENT_FILTER = 'all'; SEARCH = '';
            renderList();
            const row = document.querySelector('.row');
            const badge = row.querySelector('.reviewer-lgtm');
            let detailOpened = false;
            const original = openDetail;
            openDetail = () => { detailOpened = true; };
            badge.addEventListener('click', event => event.preventDefault());
            badge.click();
            openDetail = original;
            return {label: badge.textContent, url: badge.getAttribute('href'),
                title: badge.title, review: row.querySelectorAll('.sig .val')[1].textContent,
                blocked: needsAttention(STATUS_CACHE['octo/demo#1']), detailOpened};
        }""", decision,
    )
    assert result == {
        "label": "octo-reviewer: LGTM", "url": "https://github.com/octo/demo/pull/1#issuecomment-1",
        "title": 'Informal LGTM from octo-reviewer (not a GitHub approval):\nLGTM, but "wait" <please>',
        "review": {"none": "no reviews", "approved": "approved", "changes requested": "changes req"}[decision],
        "blocked": True, "detailOpened": False,
    }


def test_reviewer_lgtm_badge_absent_without_match(list_page: Page) -> None:
    assert not list_page.evaluate(
        """() => rowHTML({repo: 'octo/mngr', number: 1, title: 'No LGTM'}).includes('reviewer-lgtm')"""
    )


# --- the "shared in Slack, waiting on review" badge ---

_SHARE_SETUP = """
    (decision) => {
        const pr = {repo: 'octo/demo', number: 1, title: 'Demo', state: 'ready'};
        STATUS_CACHE['octo/demo#1'] = {
            head: 'feature', base: 'main', state: 'ready', ci: {verdict: 'passing'},
            review_decision: decision, has_conflicts: false,
            diffstat: {additions: 1, deletions: 0},
            slack_share: {permalink: 'https://slack.example/archives/C1/p1',
                posted_at: new Date(Date.now() - 3 * 864e5).toISOString(),
                channel: 'project-studio-internal-product', text: 'please review <this>'},
        };
        LIST_DATA = {authored: [pr], review_requested: [], tracked: []};
        CURRENT_GROUP = 'none'; CURRENT_FILTER = 'all'; SEARCH = '';
        renderList();
        const badge = document.querySelector('.row .slack-share');
        return {label: badge.textContent, url: badge.getAttribute('href'),
                title: badge.title, muted: badge.classList.contains('done')};
    }
"""


def test_a_shared_pr_with_no_review_yet_reads_as_awaiting_review(list_page: Page) -> None:
    """The whole point of the signal: posted to the channel, nothing back yet."""
    result = list_page.evaluate(_SHARE_SETUP, "none")
    assert result["label"] == "Awaiting review"
    assert result["url"] == "https://slack.example/archives/C1/p1"
    assert result["muted"] is False
    assert "#project-studio-internal-product 3d ago -- waiting on review." in result["title"]
    assert "please review <this>" in result["title"]  # the post itself, unescaped


@pytest.mark.parametrize("decision", ["approved", "changes requested", "commented"])
def test_a_reviewed_pr_stops_claiming_it_is_waiting(list_page: Page, decision: str) -> None:
    """Once someone has reviewed, the wait is over -- the badge drops back to the
    record of the post rather than going on asserting something untrue."""
    result = list_page.evaluate(_SHARE_SETUP, decision)
    assert result["label"] == "Shared"
    assert result["muted"] is True
    assert "waiting on review" not in result["title"]


def test_an_lgtm_alone_ends_the_wait_too(list_page: Page) -> None:
    """The configured reviewer may review by commenting, so their LGTM is a review GitHub's own decision
    field never sees -- and it settles the PR just the same."""
    label = list_page.evaluate(
        """() => {
            const pr = {repo: 'octo/demo', number: 2, title: 'Demo', state: 'ready'};
            STATUS_CACHE['octo/demo#2'] = {
                head: 'feature', base: 'main', state: 'ready', ci: {verdict: 'passing'},
                review_decision: 'none', has_conflicts: false,
                diffstat: {additions: 1, deletions: 0},
                reviewer_lgtm: {body: 'lgtm', url: 'https://github.com/octo/demo/pull/2'},
                slack_share: {permalink: 'https://slack.example/p2', posted_at: null, channel: 'chan'},
            };
            LIST_DATA = {authored: [pr], review_requested: [], tracked: []};
            CURRENT_GROUP = 'none'; CURRENT_FILTER = 'all'; SEARCH = '';
            renderList();
            return document.querySelector('.row .slack-share').textContent;
        }"""
    )
    assert label == "Shared"


def test_a_tracked_row_shows_the_share_before_its_status_arrives(list_page: Page) -> None:
    """A manually added PR has no status until it is fetched per entry, so the
    share rides on the row itself -- otherwise those rows silently lose the badge."""
    assert list_page.evaluate(
        """() => rowHTML({repo: 'octo/mngr', number: 9, title: 'Tracked',
            slack_share: {permalink: 'https://slack.example/p3', posted_at: null, channel: 'chan'}})
            .includes('Awaiting review')"""
    )


def test_no_badge_for_a_pr_that_was_never_shared(list_page: Page) -> None:
    assert not list_page.evaluate(
        """() => rowHTML({repo: 'octo/mngr', number: 1, title: 'Unshared'}).includes('slack-share')"""
    )


# --- the "you never sent this out" badge ---

# One knob per exclusion the badge has to honor, so each test changes exactly one
# thing away from the case that should show it.
_UNSENT_SETUP = """
    (over) => {
        const pr = {repo: 'octo/demo', number: 1, title: 'Demo', state: 'ready',
                    is_mine: over.is_mine !== false};
        STATUS_CACHE['octo/demo#1'] = {
            head: 'feature', base: 'main', state: over.state || 'ready',
            ci: {verdict: 'passing'}, review_decision: over.review_decision || 'none',
            has_conflicts: false, diffstat: {additions: 1, deletions: 0},
            reviewer_lgtm: over.reviewer_lgtm || null,
            slack_share: null, slack_known: over.slack_known !== false,
        };
        LIST_DATA = {authored: [pr], review_requested: [], tracked: []};
        CURRENT_GROUP = 'none'; CURRENT_FILTER = 'all'; SEARCH = '';
        renderList();
        const badge = document.querySelector('.row .not-sent');
        return badge ? {label: badge.textContent, title: badge.title} : null;
    }
"""


def test_a_finished_pr_you_never_posted_says_so(list_page: Page) -> None:
    result = list_page.evaluate(_UNSENT_SETUP, {})
    assert result is not None, "a ready, unshared, unreviewed PR of yours is the whole case"
    assert result["label"] == "Not sent"
    assert "nobody has been asked to look at it" in result["title"]


def test_a_draft_is_not_nagged_about_being_unsent(list_page: Page) -> None:
    """A draft is not finished, so "not sent" is not news about it -- and the
    draft tag beside it already says where it stands."""
    assert list_page.evaluate(_UNSENT_SETUP, {"state": "draft"}) is None


@pytest.mark.parametrize(
    "over", [{"review_decision": "approved"}, {"review_decision": "commented"}, {"reviewer_lgtm": {"body": "lgtm", "url": "u"}}]
)
def test_an_already_reviewed_pr_is_not_nagged_about_the_post(list_page: Page, over: dict) -> None:
    """Someone found it anyway; telling you to post it is noise at that point."""
    assert list_page.evaluate(_UNSENT_SETUP, over) is None


def test_an_unreachable_slack_never_reads_as_you_not_having_sent_it(list_page: Page) -> None:
    """The one way this badge could lie: no answer from Slack rendered as a
    confident negative, on every PR at once."""
    assert list_page.evaluate(_UNSENT_SETUP, {"slack_known": False}) is None


def test_someone_elses_pr_is_not_yours_to_send(list_page: Page) -> None:
    assert list_page.evaluate(_UNSENT_SETUP, {"is_mine": False}) is None


# --- the page's sections: where each change stands in your review pipeline ---

# Renders ``LIST_DATA`` as given and reads back, per section on the page, the
# rows it holds, its count, and whether it is folded -- plus the order the
# sections come in. Every section fold is reset to its default first, so a choice
# one test remembered never decides another's layout.
_SECTIONS_SETUP = """
    (d) => {
        STATUS_CACHE = d.status; MARKS = d.marks || {}; PASEO = d.paseo || null;
        STACK_CONTEXT = {};
        LIST_DATA = {authored: d.authored || [], review_requested: d.requested || [],
                     tracked: d.tracked || []};
        CURRENT_GROUP = d.group || 'none'; CURRENT_FILTER = 'all'; CURRENT_SORT = 'updated';
        SEARCH = '';
        for (const k of Object.keys(OPEN_SECTIONS)) delete OPEN_SECTIONS[k];
        renderList();
        const out = {order: [], rows: {}, counts: {}, folded: {}, tags: {}};
        for (const s of document.querySelectorAll('#results > .section')) {
            const key = s.dataset.section;
            out.order.push(key);
            out.rows[key] = [...s.querySelectorAll('.row')].map(r => +r.dataset.num).sort((a, b) => a - b);
            out.counts[key] = s.querySelector('.n').textContent;
            out.folded[key] = s.classList.contains('collapsed');
        }
        for (const r of document.querySelectorAll('#results .row')) {
            out.tags[r.dataset.num] = [...r.querySelectorAll('.tag.mk')].map(t => t.textContent.trim());
        }
        return out;
    }
"""

_HEAD = "c0ffee1"
_OLD = "0ld5ha1"


def _st(n: int, **over: object) -> dict:
    """A settled status for ``octo/demo#n`` on branch ``b<n>``, at head ``_HEAD``."""
    return {**_status(f"b{n}"), "head_sha": _HEAD, "slack_share": None, "slack_known": True, **over}


def _mine(n: int, **over: object) -> dict:
    return {"repo": "octo/demo", "number": n, "title": f"pr {n}", "state": "ready", "is_mine": True,
            "updated_at": f"2026-09-{n:02d}T00:00:00Z", **over}


def _mark(sha: str = _HEAD) -> dict:
    return {"sha": sha, "at": "2026-09-25T00:00:00+00:00"}


_SHARED = {"permalink": "https://slack.example/p", "posted_at": None, "channel": "chan"}

# One PR for every answer to "where does this stand with me?"
_PIPELINE = {
    "authored": [_mine(n) for n in (1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13)],
    "requested": [{**_mine(7), "is_mine": False}],
    "tracked": [{**_mine(8), "is_mine": False, "tracked": True}],
    "status": {
        "octo/demo#1": _st(1),                                     # nothing marked
        "octo/demo#2": _st(2),                                     # reviewed
        "octo/demo#3": _st(3),                                     # reviewed and tested
        "octo/demo#4": _st(4, slack_share=_SHARED),                # posted, nobody replied
        "octo/demo#5": _st(5, slack_share=_SHARED, review_decision="approved"),  # posted, replied
        "octo/demo#6": _st(6),                                     # an agent is on b6
        "octo/demo#7": _st(7),                                     # someone asked for my review
        "octo/demo#8": _st(8),                                     # someone else's, added by hand
        "octo/demo#9": _st(9),                                     # reviewed, then new commits
        "octo/demo#10": _st(10, state="draft"),                    # a draft
        "octo/demo#11": _st(11, ci={"verdict": "failing"}, has_conflicts=True),  # broken, but marked
        "octo/demo#12": _st(12),                                   # tested, review gone stale
        "octo/demo#13": _st(13),                                   # reviewed, testing gone stale
    },
    "marks": {
        "octo/demo#2": {"reviewed": _mark(), "tested": None, "visits": []},
        "octo/demo#3": {"reviewed": _mark(), "tested": _mark(), "visits": []},
        "octo/demo#9": {"reviewed": _mark(_OLD), "tested": None, "visits": []},
        "octo/demo#11": {"reviewed": _mark(), "tested": _mark(), "visits": []},
        "octo/demo#12": {"reviewed": _mark(_OLD), "tested": _mark(), "visits": []},
        "octo/demo#13": {"reviewed": _mark(), "tested": _mark(_OLD), "visits": []},
    },
    "paseo": None,
}


def _paseo(stale: bool = False, known: bool = True) -> dict:
    ws = {"workspace_id": "wks_1", "workspace": "fix the thing", "cwd": "/x",
          "agents": [{"id": "a1", "title": "investigate flake", "provider": "claude", "last_activity_at": None}]}
    return {"known": known, "stale": stale, "exported_at": "2026-09-26T00:00:00+00:00",
            "age_seconds": 60, "branches": {"b6": [ws]}}


def test_each_pr_lands_in_the_section_for_where_it_stands_with_you(list_page: Page) -> None:
    result = list_page.evaluate(_SECTIONS_SETUP, {**_PIPELINE, "paseo": _paseo()})
    assert result["rows"] == {
        # Reviewed; and reviewed but tested only before the latest commits.
        "test": [2, 13],
        # Failing CI and conflicts do not move a PR: its row already says so.
        "send": [3, 11],
        "responded": [5],
        "agent": [6],
        "out": [4],
        "theirs": [7],
        # Nothing marked; a mark from before the latest commits; a draft. A
        # current "tested" does not stand in for a stale review.
        "review": [1, 9, 10, 12],
        "tracked": [8],
    }


def test_the_folded_sections_sit_on_top_and_the_ones_that_need_you_below(list_page: Page) -> None:
    result = list_page.evaluate(_SECTIONS_SETUP, {**_PIPELINE, "paseo": _paseo()})
    assert result["order"] == ["test", "send", "responded", "agent", "out", "theirs", "review", "tracked"]
    assert [k for k, folded in result["folded"].items() if folded] == ["test", "send", "responded", "agent", "out"]


def test_each_section_counts_the_rows_it_holds(list_page: Page) -> None:
    result = list_page.evaluate(_SECTIONS_SETUP, {**_PIPELINE, "paseo": _paseo()})
    assert result["counts"] == {key: str(len(rows)) for key, rows in result["rows"].items()}


def test_a_mark_reads_as_current_only_at_the_commit_it_was_made_at(list_page: Page) -> None:
    tags = list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)["tags"]
    assert tags["2"] == ["Code reviewed"]
    assert tags["3"] == ["Code reviewed", "Tested"]
    assert tags["9"] == ["Code reviewed · changed since"]
    assert tags["1"] == []


def test_an_empty_section_is_left_off_but_to_review_always_shows(list_page: Page) -> None:
    result = list_page.evaluate(
        _SECTIONS_SETUP,
        {"authored": [_mine(3)], "status": {"octo/demo#3": _st(3)},
         "marks": {"octo/demo#3": {"reviewed": _mark(), "tested": _mark(), "visits": []}}},
    )
    assert result["order"] == ["send", "review"]
    assert result["rows"]["review"] == []
    assert list_page.text_content("#sec-review-rows .empty") == "Nothing left to review."


def test_a_pair_goes_whole_to_the_section_its_most_urgent_half_needs(list_page: Page) -> None:
    """One change split over two repos is one thing: the half you have not
    reviewed holds the whole change in To review."""
    result = list_page.evaluate(
        _SECTIONS_SETUP,
        {"authored": [_mine(1, repo="octo/mngr"), _mine(2, repo="octo/tmpl")],
         "status": {"octo/mngr#1": _st(1, head="gabriel/paired"), "octo/tmpl#2": _st(2, head="gabriel/paired")},
         "marks": {"octo/mngr#1": {"reviewed": _mark(), "tested": _mark(), "visits": []}},
         "group": "grouped"},
    )
    assert result["order"] == ["review"]
    assert result["rows"]["review"] == [1, 2]
    assert list_page.evaluate("() => document.querySelectorAll('#sec-review-rows .pair').length") == 1


def test_a_stack_goes_whole_to_the_section_its_most_urgent_member_needs(list_page: Page) -> None:
    """A stack whose bottom is ready to send and whose top you have not reviewed
    is not ready to send: it sits, whole, in To review."""
    result = list_page.evaluate(
        _SECTIONS_SETUP,
        {"authored": [_mine(20), _mine(21)],
         "status": {"octo/demo#20": _st(20, head="phase-7"), "octo/demo#21": _st(21, head="phase-8", base="phase-7")},
         "marks": {"octo/demo#20": {"reviewed": _mark(), "tested": _mark(), "visits": []}},
         "group": "grouped"},
    )
    assert result["order"] == ["review"]
    assert result["rows"]["review"] == [20, 21]
    assert list_page.evaluate("() => document.querySelectorAll('#sec-review-rows .stack').length") == 1


def test_opening_a_folded_section_shows_its_rows_and_is_remembered(list_page: Page) -> None:
    list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)
    assert list_page.evaluate("() => document.querySelector('#sec-send-rows').offsetHeight") == 0
    list_page.click("#sec-sendToggle")
    assert list_page.evaluate("() => document.querySelector('#sec-send-rows').offsetHeight > 0")
    assert list_page.get_attribute("#sec-sendToggle", "aria-expanded") == "true"
    saved = list_page.evaluate("() => JSON.parse(localStorage.getItem('prr.view') || '{}')")
    assert saved.get("openSections") == {"send": True}
    # And a re-render (any status arriving) keeps it open.
    list_page.evaluate("() => renderResults()")
    assert list_page.evaluate("() => !document.querySelector('#sec-send').classList.contains('collapsed')")


def test_folding_an_open_section_is_remembered_too(list_page: Page) -> None:
    list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)
    list_page.click("#sec-reviewToggle")
    assert list_page.evaluate("() => document.querySelector('#sec-review').classList.contains('collapsed')")
    saved = list_page.evaluate("() => JSON.parse(localStorage.getItem('prr.view') || '{}')")
    assert saved.get("openSections") == {"review": False}


# --- the "agent working on it" section, from Paseo ---

# Four PRs: #1 (mine) and #2 (awaiting my review) have an agent running on their
# branch; #3 is mine and shared; #4 is mine with nothing going on.
_AGENT_SETUP = """
    (paseo) => {
        const share = {permalink: 'https://slack.example/p', posted_at: null, channel: 'chan'};
        const st = (n, over) => Object.assign({
            head: 'b' + n, base: 'main', state: 'ready', ci: {verdict: 'failing'},
            review_decision: 'none', has_conflicts: false,
            diffstat: {additions: 1, deletions: 0}, slack_share: null, slack_known: true,
        }, over);
        STATUS_CACHE = {
            'octo/demo#1': st(1, {}), 'octo/demo#2': st(2, {}),
            'octo/demo#3': st(3, {ci: {verdict: 'passing'}, slack_share: share}),
            'octo/demo#4': st(4, {}),
        };
        const row = (n, mine) => ({repo: 'octo/demo', number: n, title: 'pr ' + n, state: 'ready',
            is_mine: mine, updated_at: '2026-09-0' + n + 'T00:00:00Z'});
        LIST_DATA = {authored: [row(1, true), row(3, true), row(4, true)],
                     review_requested: [row(2, false)], tracked: []};
        CURRENT_GROUP = 'none'; CURRENT_FILTER = 'all'; CURRENT_SORT = 'updated'; SEARCH = '';
        MARKS = {};
        for (const k of Object.keys(OPEN_SECTIONS)) delete OPEN_SECTIONS[k];
        PASEO = paseo;
        renderList();
        const nums = sel => [...document.querySelectorAll(sel + ' .row')].map(r => +r.dataset.num).sort();
        return {
            agents: nums('#sec-agent-rows'), out: nums('#sec-out-rows'),
            review: nums('#sec-review-rows'), theirs: nums('#sec-theirs-rows'),
            agentCount: document.querySelector('#sec-agent .n')?.textContent ?? null,
            collapsed: document.querySelector('#sec-agent')?.classList.contains('collapsed') ?? null,
            badges: [...document.querySelectorAll('.tag.agent-working')].map(t => +t.closest('.row').dataset.num).sort(),
            badgeTitle: document.querySelector('.tag.agent-working')?.title ?? null,
        };
    }
"""


def _agent_paseo(stale: bool = False, known: bool = True) -> dict:
    ws = {"workspace_id": "wks_1", "workspace": "fix the thing", "cwd": "/x",
          "agents": [{"id": "a1", "title": "investigate flake", "provider": "claude", "last_activity_at": None}]}
    return {"known": known, "stale": stale, "exported_at": "2026-09-26T00:00:00+00:00",
            "age_seconds": 60, "branches": {"b1": [ws], "b2": [ws]}}


def test_prs_with_an_agent_running_are_folded_into_their_own_section(list_page: Page) -> None:
    result = list_page.evaluate(_AGENT_SETUP, _agent_paseo())
    assert result["agents"] == [1, 2], "from both my PRs and the ones awaiting my review"
    assert result["collapsed"] is True
    assert result["agentCount"] == "2"
    assert result["out"] == [3] and result["review"] == [4] and result["theirs"] == []


def test_an_agent_row_names_the_agent_it_is_waiting_on(list_page: Page) -> None:
    result = list_page.evaluate(_AGENT_SETUP, _agent_paseo())
    assert result["badges"] == [1, 2]
    assert "fix the thing" in result["badgeTitle"] and "investigate flake" in result["badgeTitle"]


@pytest.mark.parametrize("paseo", [_agent_paseo(stale=True), _agent_paseo(known=False), None])
def test_a_stale_or_missing_paseo_snapshot_lifts_nothing(list_page: Page, paseo: dict | None) -> None:
    """A "running" agent from an old export says nothing about now: the laptop
    asleep must not leave PRs folded away as if someone were working on them."""
    result = list_page.evaluate(_AGENT_SETUP, paseo)
    assert result["agents"] == [] and result["agentCount"] is None and result["badges"] == []
    assert result["review"] == [1, 4] and result["theirs"] == [2]


def test_a_new_paseo_answer_reflows_the_page_without_a_reload(list_page: Page) -> None:
    """The poll is the whole point of a live signal: an agent starting on a branch
    moves its PR up on the next answer, with no list reload."""
    list_page.evaluate(_AGENT_SETUP, None)
    list_page.unroute("**/api/paseo")
    list_page.route("**/api/paseo", lambda route: route.fulfill(json=_agent_paseo()))
    list_page.evaluate("() => loadPaseo()")
    list_page.wait_for_function("document.querySelectorAll('#sec-agent-rows .row').length === 2")


# --- your own marks, set from the row menu ---


def _route_marks(page: Page) -> list[dict]:
    """Answer the mark POST the way the server does, and record what was sent."""
    sent: list[dict] = []

    def handle(route) -> None:  # noqa: ANN001 -- playwright's Route
        body = route.request.post_data_json
        sent.append({"url": route.request.url, **body})
        mark = {"sha": body["sha"], "at": "2026-09-26T00:00:00+00:00"} if body["sha"] else None
        entry = {"reviewed": None, "tested": None, "visits": []}
        entry[body["kind"]] = mark
        route.fulfill(json=entry)

    page.route("**/api/pr/*/*/*/mark", handle)
    return sent


def _row_menu_labels(page: Page, number: int) -> list[str]:
    page.wait_for_selector("html[data-element-context-menu]")
    page.locator(f'#results .row[data-num="{number}"]').dispatch_event(
        "contextmenu", {"clientX": 100, "clientY": 100}
    )
    labels = page.locator("#ctxMenu .ctx-item").all_text_contents()
    page.keyboard.press("Escape")
    return [label.strip() for label in labels]


def test_row_menu_keeps_review_actions_and_adds_reference_actions(list_page: Page) -> None:
    list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)
    labels = _row_menu_labels(list_page, 1)
    assert labels[0] == "Open"
    assert "Mark code reviewed" in labels
    assert labels[-3:] == ["Copy reference", "Explain...", "Modify..."]


def test_the_row_menu_offers_each_mark_by_where_it_stands(list_page: Page) -> None:
    list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)
    for n in (2, 9):  # the folded To test section holds #2
        list_page.evaluate("() => { OPEN_SECTIONS.test = true; renderResults(); }")
        labels = _row_menu_labels(list_page, n)
        if n == 2:
            assert "Unmark code reviewed" in labels and "Mark tested" in labels
        else:
            assert "Mark code reviewed again (new commits)" in labels and "Mark tested" in labels


def test_marking_from_the_row_menu_saves_the_head_and_moves_the_pr(list_page: Page) -> None:
    sent = _route_marks(list_page)
    list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)
    list_page.locator('#results .row[data-num="1"]').dispatch_event(
        "contextmenu", {"clientX": 100, "clientY": 100}
    )
    # The action removes its menu immediately, so trigger the button directly
    # without Playwright retrying after the successful click detaches it.
    list_page.locator("#ctxMenu .ctx-item:has-text('Mark code reviewed')").evaluate(
        "button => button.click()"
    )
    list_page.wait_for_function("document.querySelector('#sec-test-rows .row[data-num=\"1\"]') !== null")
    assert sent == [{"url": sent[0]["url"], "kind": "reviewed", "sha": _HEAD}]
    assert sent[0]["url"].endswith("/api/pr/octo/demo/1/mark")
    assert list_page.text_content("#defToast") == "#1 marked code reviewed -- now in To test"


def test_unmarking_puts_the_pr_back(list_page: Page) -> None:
    sent = _route_marks(list_page)
    list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)
    list_page.evaluate("() => { OPEN_SECTIONS.test = true; renderResults(); }")
    list_page.click('#results .row[data-num="2"]', button="right")
    list_page.click("#ctxMenu .ctx-item:has-text('Unmark code reviewed')")
    list_page.wait_for_function("document.querySelector('#sec-review-rows .row[data-num=\"2\"]') !== null")
    assert sent[0]["kind"] == "reviewed" and sent[0]["sha"] is None


# --- your own marks and "changes since", on the detail page ---

_SINCE_FILES: dict = {
    "from": _OLD, "old_base": "base0ld",
    "files": [
        {"path": "a.py", "status": "modified", "base_path": "a.py", "additions": 2, "deletions": 1,
         "is_binary": False, "with_base_changes": True},
        {"path": "gone.py", "status": "modified", "base_path": "gone.py", "additions": 0, "deletions": 3,
         "is_binary": False, "with_base_changes": False, "dropped": True},
    ],
}


def _detail_with_marks(page: Page, marks: dict, list_head: str | None = None) -> None:
    """The crafted detail PR at head ``_HEAD`` with ``marks`` on it; when
    ``list_head`` is given the dashboard also lists it, at that (older) head."""
    page.evaluate(
        """([d, marks, head, listHead]) => {
            const pr = {...d.pr, head_sha: head, head_repo: 'octo/demo', base_sha: 'basetip',
                        merge_base_sha: 'basenew', marks};
            DETAIL = {...d, pr, allFiles: d.files, since: null};
            LIST_DATA = {authored: listHead ? [{repo: 'octo/demo', number: 42, title: 'x', is_mine: true}] : [],
                         review_requested: [], tracked: []};
            STATUS_CACHE = listHead ? {'octo/demo#42': {head_sha: listHead}} : {};
            MARKS = {};
            try { renderDetailShell(); } catch (e) {}
        }""",
        [_DETAIL, marks, _HEAD, list_head],
    )


def test_the_detail_header_shows_each_mark_as_a_toggle(sidebar_page: Page) -> None:
    _detail_with_marks(sidebar_page, {"reviewed": _mark(), "tested": _mark(_OLD), "visits": []})
    reviewed = sidebar_page.locator("#actMarkReviewed")
    tested = sidebar_page.locator("#actMarkTested")
    assert (reviewed.text_content() or "").strip() == "Code reviewed"
    assert "on" in (reviewed.get_attribute("class") or "").split()
    assert (tested.text_content() or "").strip() == "Mark tested again"
    assert "stale" in (tested.get_attribute("class") or "").split()


def test_marking_on_the_detail_page_marks_the_version_on_screen(sidebar_page: Page) -> None:
    """The list's copy of the head can be commits behind the detail page's own
    fetch; the mark has to go on the version you just looked at, or it is born
    stale and the page sends the PR straight back to To review."""
    sent = _route_marks(sidebar_page)
    _detail_with_marks(sidebar_page, {"reviewed": None, "tested": None, "visits": []}, list_head=_OLD)
    sidebar_page.click("#actMarkReviewed")
    sidebar_page.wait_for_function("document.querySelector('#actMarkReviewed').classList.contains('on')")
    assert sent[0]["sha"] == _HEAD


def test_the_since_picker_offers_each_earlier_version_once_newest_first(sidebar_page: Page) -> None:
    _detail_with_marks(sidebar_page, {
        "reviewed": _mark(_OLD), "tested": _mark(_OLD),
        "visits": [{"sha": "v1sha00", "at": "2026-09-20T00:00:00+00:00"},
                   {"sha": _OLD, "at": "2026-09-24T00:00:00+00:00"},
                   {"sha": "v3sha00", "at": "2026-09-25T00:00:00+00:00"},
                   {"sha": _HEAD, "at": "2026-09-26T00:00:00+00:00"}],
    })
    options = sidebar_page.evaluate(
        "() => [...document.querySelectorAll('#sinceSel option')].map(o => [o.value, o.textContent])"
    )
    assert [value for value, _ in options] == ["", _OLD, "v3sha00", "v1sha00"]
    assert options[0][1] == "All changes (vs main)"
    assert options[1][1].startswith("Since you marked it code reviewed")


def test_no_since_picker_on_a_first_look(sidebar_page: Page) -> None:
    _detail_with_marks(sidebar_page, {"reviewed": None, "tested": None, "visits": [{"sha": _HEAD, "at": "x"}]})
    assert sidebar_page.locator("#sinceSel").count() == 0


def test_choosing_an_earlier_version_lists_only_what_changed_since(sidebar_page: Page) -> None:
    asked: list[str] = []
    sidebar_page.route("**/since?*", lambda route: (asked.append(route.request.url), route.fulfill(json=_SINCE_FILES)))
    sidebar_page.route("**/file?*", lambda route: (asked.append(route.request.url), route.abort()))
    _detail_with_marks(sidebar_page, {"reviewed": _mark(_OLD), "tested": None, "visits": []})
    sidebar_page.select_option("#sinceSel", _OLD)
    sidebar_page.wait_for_function("document.querySelectorAll('#sb-changed .fitem').length === 2")
    since = [url for url in asked if "/since?" in url][0]
    for part in (f"from={_OLD}", f"head_sha={_HEAD}", "base_sha=basetip", "merge_base_sha=basenew"):
        assert part in since
    assert sidebar_page.evaluate("() => document.querySelector('.dtab[data-dtab=\"files\"] .tcount').textContent") == "2"
    dropped = sidebar_page.locator('#sb-changed .fitem[data-path="gone.py"] .badge-st.dropped')
    assert dropped.count() == 1
    # The first file opens against the earlier version, not the base branch,
    # and says when the base branch's own changes could not be taken out.
    sidebar_page.wait_for_function("document.querySelector('#editorBar .etag.warn') !== null")
    assert sidebar_page.text_content("#editorBar .etag.warn") == "includes main changes"
    file_url = next(url for url in asked if "/file?" in url)
    for part in (f"since_sha={_OLD}", "since_base=base0ld", "merge_base_sha=basenew", "previous_path=a.py"):
        assert part in file_url


def test_the_bases_changes_stay_hidden_until_the_switch_shows_them(sidebar_page: Page) -> None:
    """Main moved between the two looks (base0ld -> basenew): the switch says its
    changes are left out, and flipping it asks for them, on the file still open."""
    asked: list[str] = []
    overlap = {**_SINCE_FILES, "files": [
        {**_SINCE_FILES["files"][0], "with_base_changes": False, "overlaps_base": True}, _SINCE_FILES["files"][1],
    ]}
    sidebar_page.route("**/since?*", lambda route: (asked.append(route.request.url), route.fulfill(json=overlap)))
    sidebar_page.route("**/file?*", lambda route: (asked.append(route.request.url), route.abort()))
    _detail_with_marks(sidebar_page, {"reviewed": _mark(_OLD), "tested": None, "visits": []})
    sidebar_page.select_option("#sinceSel", _OLD)
    sidebar_page.wait_for_function("document.querySelectorAll('#sb-changed .fitem').length === 2")
    btn = sidebar_page.locator("#sinceBaseBtn")
    assert btn.is_visible() and btn.text_content() == "main's changes hidden"
    sidebar_page.locator("#editorBar .etag", has_text="overlaps main").wait_for()
    assert all("with_base" not in url for url in asked)
    sidebar_page.click('#sb-changed .fitem[data-path="gone.py"]')
    btn.click()
    sidebar_page.wait_for_function("document.querySelector('#sinceBaseBtn').classList.contains('on')")
    assert btn.text_content() == "Showing main's changes"
    assert "with_base=1" in [url for url in asked if "/since?" in url][-1]
    sidebar_page.wait_for_function("[...document.querySelectorAll('#editorBar .epath')].some(e => e.textContent === 'gone.py')")
    assert "with_base=1" in [url for url in asked if "/file?" in url][-1]
    assert sidebar_page.locator("#editorBar .etag.warn").count() == 0


def test_no_base_switch_when_the_base_did_not_move(sidebar_page: Page) -> None:
    sidebar_page.route("**/since?*", lambda route: route.fulfill(json={**_SINCE_FILES, "old_base": "basenew"}))
    sidebar_page.route("**/file?*", lambda route: route.abort())
    _detail_with_marks(sidebar_page, {"reviewed": _mark(_OLD), "tested": None, "visits": []})
    sidebar_page.select_option("#sinceSel", _OLD)
    sidebar_page.wait_for_function("document.querySelectorAll('#sb-changed .fitem').length === 2")
    assert sidebar_page.locator("#sinceBaseBtn").is_hidden()


def test_going_back_to_all_changes_restores_the_full_file_list(sidebar_page: Page) -> None:
    sidebar_page.route("**/since?*", lambda route: route.fulfill(json={**_SINCE_FILES, "files": []}))
    sidebar_page.route("**/file?*", lambda route: route.abort())
    _detail_with_marks(sidebar_page, {"reviewed": _mark(_OLD), "tested": None, "visits": []})
    sidebar_page.select_option("#sinceSel", _OLD)
    sidebar_page.wait_for_function("document.querySelector('#sb-changed .loading-note')?.textContent.includes('None of')")
    assert "Nothing in this PR's files changed" in (sidebar_page.text_content("#editor") or "")
    sidebar_page.select_option("#sinceSel", "")
    sidebar_page.wait_for_function("document.querySelectorAll('#sb-changed .fitem').length === 3")


def test_a_failed_since_fetch_says_so_and_falls_back_to_all_changes(sidebar_page: Page) -> None:
    sidebar_page.route("**/since?*", lambda route: route.fulfill(status=502, json={"error": "rate limited"}))
    sidebar_page.route("**/file?*", lambda route: route.abort())
    _detail_with_marks(sidebar_page, {"reviewed": _mark(_OLD), "tested": None, "visits": []})
    sidebar_page.select_option("#sinceSel", _OLD)
    sidebar_page.wait_for_function("document.querySelectorAll('#sb-changed .fitem').length === 3")
    assert sidebar_page.input_value("#sinceSel") == ""
    assert "Couldn't show changes since then" in (sidebar_page.text_content("#defToast") or "")


# --- "Open in Paseo", from the row menu and the detail header ---
# The link hands off to the OS through a hidden frame. A real ``paseo://``
# navigation in headless Chromium raises the external-protocol prompt and leaves
# the page deaf to the mouse, so every test here swaps the frame's ``src`` setter
# for one that only records the link: the frame is still created and aimed for
# real, it just never navigates.
_STUB_LAUNCH = """
    () => {
        Object.defineProperty(HTMLIFrameElement.prototype, 'src', {
            configurable: true,
            set(v) { this.dataset.launched = v; },
            get() { return this.dataset.launched || ''; },
        });
    }
"""

_PASEO_LINK = "paseo://h/srv_abc/agent/agt_new"


def _paseo_targets(server_id: str | None = "srv_abc", repos: tuple[str, ...] = ("octo/demo",), stale: bool = True) -> dict:
    """A snapshot with one workspace on ``b1`` and a newer one on ``b1`` in another repo.

    Stale by default: which workspace a branch lives in barely moves, so opening
    must not depend on a fresh export the way the "agent working" lift does.
    """
    def target(agent_id: str, workspace: str, target_repos: list[str], at: str) -> dict:
        return {"workspace_id": "wks_" + agent_id, "workspace": workspace, "repos": target_repos,
                "agent_id": agent_id, "agent_title": "fix the flake", "last_activity_at": at}
    return {
        "known": True, "stale": stale, "exported_at": "2026-09-26T00:00:00+00:00", "age_seconds": 7200,
        "branches": {}, "server_id": server_id,
        "open_targets": {"b1": [
            target("agt_other_repo", "someone else's repo", ["octo/elsewhere"], "2026-09-26T12:00:00Z"),
            target("agt_new", "fix the thing", list(repos), "2026-09-26T11:00:00Z"),
        ]},
    }


def _row_menu_paseo_item(page: Page, paseo: dict | None, number: int = 1) -> dict:
    """Right-click row ``number`` (on branch ``b<number>``) with ``paseo`` installed."""
    page.evaluate(_STUB_LAUNCH)
    page.evaluate(_AGENT_SETUP, paseo)
    page.click(f'#results .row[data-num="{number}"]', button="right")
    item = page.locator("#ctxMenu .ctx-item", has_text="Open in Paseo")
    return {"disabled": item.is_disabled(), "title": item.get_attribute("title")}


def test_the_row_menu_opens_the_prs_workspace_in_paseo(list_page: Page) -> None:
    """The first workspace on the branch that is in the PR's repo, not merely the newest."""
    assert _row_menu_paseo_item(list_page, _paseo_targets()) == {"disabled": False, "title": None}
    list_page.click("#ctxMenu .ctx-item:has-text('Open in Paseo')")
    launched = list_page.evaluate(
        """() => { const f = document.getElementById('paseoLauncher');
                   return {tag: f.tagName, hidden: f.hidden, src: f.src}; }"""
    )
    assert launched == {"tag": "IFRAME", "hidden": True, "src": _PASEO_LINK}
    assert list_page.locator("#ctxMenu").count() == 0
    assert list_page.text_content("#defToast") == "Opening fix the thing in Paseo"


def test_a_second_open_reuses_the_one_hidden_frame(list_page: Page) -> None:
    _row_menu_paseo_item(list_page, _paseo_targets())
    list_page.click("#ctxMenu .ctx-item:has-text('Open in Paseo')")
    list_page.click('#results .row[data-num="1"]', button="right")
    list_page.click("#ctxMenu .ctx-item:has-text('Open in Paseo')")
    assert list_page.evaluate("() => document.querySelectorAll('#paseoLauncher').length") == 1


@pytest.mark.parametrize(
    ("paseo", "number", "reason"),
    [
        (None, 1, "Paseo hasn't been checked yet"),
        (_paseo_targets(server_id=None), 1, "Paseo's link ID isn't known yet -- the laptop hasn't answered over the relay"),
        (_paseo_targets(), 2, "No Paseo workspace is on this PR's branch"),
        (_paseo_targets(repos=("octo/elsewhere",)), 1, "No Paseo workspace is on this PR's branch"),
    ],
    ids=["no-snapshot", "no-server-id", "no-workspace-on-branch", "branch-only-in-another-repo"],
)
def test_the_row_menu_item_is_disabled_with_the_reason(list_page: Page, paseo: dict | None, number: int, reason: str) -> None:
    """Disabled rather than hidden, so the menu says why there is nothing to open."""
    assert _row_menu_paseo_item(list_page, paseo, number) == {"disabled": True, "title": reason}
    list_page.locator("#ctxMenu .ctx-item:has-text('Open in Paseo')").click(force=True)
    assert list_page.evaluate("() => document.getElementById('paseoLauncher')") is None


def test_a_workspace_repo_matches_whatever_its_capitalisation(list_page: Page) -> None:
    item = _row_menu_paseo_item(list_page, _paseo_targets(repos=("Octo/Demo",)))
    assert item["disabled"] is False


def test_a_workspace_that_records_no_repos_matches_any_pr_on_its_branch(list_page: Page) -> None:
    item = _row_menu_paseo_item(list_page, _paseo_targets(repos=()))
    assert item["disabled"] is False


def _open_detail_with(page: Page, paseo: dict | None) -> None:
    """The crafted detail PR (branch ``feature``) open, with no status row for it,
    so the header must read the branch off the detail PR itself."""
    page.evaluate(_STUB_LAUNCH)
    page.evaluate(
        """([paseo, d]) => {
            STATUS_CACHE = {};
            PASEO = paseo;
            DETAIL = d;
            try { renderDetailShell(); } catch (e) {}
        }""",
        [paseo, _DETAIL],
    )


def _on_feature(paseo: dict) -> dict:
    """``paseo`` with its ``b1`` workspaces moved to the detail PR's ``feature`` branch."""
    for entry in paseo["open_targets"]["b1"]:
        entry["repos"] = ["octo/demo"] if entry["agent_id"] == "agt_new" else entry["repos"]
    return {**paseo, "open_targets": {"feature": paseo["open_targets"]["b1"]}}


def test_the_detail_header_opens_the_prs_workspace_in_paseo(sidebar_page: Page) -> None:
    _open_detail_with(sidebar_page, _on_feature(_paseo_targets()))
    button = sidebar_page.locator("#actPaseo")
    assert button.is_enabled()
    assert button.get_attribute("title") == 'Open "fix the flake" in fix the thing'
    button.click()
    assert sidebar_page.evaluate("() => document.getElementById('paseoLauncher').src") == _PASEO_LINK


def test_the_detail_header_button_is_disabled_with_the_reason(sidebar_page: Page) -> None:
    _open_detail_with(sidebar_page, _paseo_targets())
    button = sidebar_page.locator("#actPaseo")
    assert button.is_disabled()
    assert button.get_attribute("title") == "No Paseo workspace is on this PR's branch"


def test_a_new_paseo_answer_redraws_the_detail_button_only_when_it_changes(sidebar_page: Page) -> None:
    """The poll enables the button once the workspace shows up, updates the reason
    when that is all that moved, and leaves the header alone on an unchanged answer
    (a redraw would reset a button mid-action)."""
    _open_detail_with(sidebar_page, None)
    assert sidebar_page.get_attribute("#actPaseo", "title") == "Paseo hasn't been checked yet"

    def answer(paseo: dict) -> None:
        sidebar_page.unroute("**/api/paseo")
        sidebar_page.route("**/api/paseo", lambda route: route.fulfill(json=paseo))
        sidebar_page.evaluate("() => loadPaseo()")

    answer(_paseo_targets(server_id=None))
    sidebar_page.wait_for_function(
        "document.getElementById('actPaseo').title.startsWith(\"Paseo's link ID\")"
    )
    answer(_on_feature(_paseo_targets()))
    sidebar_page.wait_for_function("!document.getElementById('actPaseo').disabled")

    sidebar_page.evaluate("() => { document.getElementById('actPaseo').dataset.marker = 'kept'; }")
    answer(_on_feature(_paseo_targets()))
    assert sidebar_page.evaluate("() => document.getElementById('actPaseo').dataset.marker") == "kept"


# --- markdown rendering of descriptions, comments and reviews ---


def _render_markdown(page: Page, source: str) -> str:
    return page.evaluate("(s) => renderMarkdown(s)", source)


def test_the_markdown_libraries_load_as_globals_despite_monacos_amd_loader(sidebar_page: Page) -> None:
    """Loaded after Monaco's loader they register as AMD modules instead, and every body
    silently falls back to the plain formatter."""
    assert sidebar_page.evaluate("typeof marked.parse === 'function' && typeof DOMPurify.sanitize === 'function'")


def test_a_github_table_renders_as_a_scrollable_table(sidebar_page: Page) -> None:
    html = _render_markdown(sidebar_page, "| Change | main |\n|---|---|\n| Chat backend | 34.3 |\n| Shell | 48.2 |")
    assert '<div class="md-table"><table>' in html
    assert "<th>Change</th>" in html
    assert "<td>Chat backend</td>" in html and "<td>48.2</td>" in html


def test_lists_task_lists_headings_and_strikethrough_render(sidebar_page: Page) -> None:
    html = _render_markdown(sidebar_page, "## Why\n\n- one\n- two\n\nTasks:\n\n- [x] done\n\n~~gone~~")
    assert "<h2>Why</h2>" in html
    assert "<li>one</li>" in html
    assert 'type="checkbox"' in html and "checked" in html
    assert "<del>gone</del>" in html


def test_links_open_in_a_new_tab(sidebar_page: Page) -> None:
    html = _render_markdown(sidebar_page, "[docs](https://example.com/x)")
    assert 'href="https://example.com/x"' in html and 'target="_blank"' in html and "noopener" in html


def test_a_hostile_body_cannot_run_script(sidebar_page: Page) -> None:
    html = _render_markdown(
        sidebar_page, "<img src=x onerror=alert(1)><script>alert(2)</script> [a](javascript:alert(3))"
    )
    assert "onerror" not in html
    assert "<script" not in html
    assert "javascript:" not in html



def test_a_screenshot_committed_to_the_repo_loads_through_the_service(sidebar_page: Page) -> None:
    """In a private repo GitHub serves it only to a signed-in browser, which this page is not."""
    blob = "https://github.com/o/r/blob/shots/ux/a.png?raw=true"
    html = _render_markdown(sidebar_page, f'![shot]({blob}) <img src="https://example.com/b.png">')
    assert 'src="api/repo-image?url=https%3A%2F%2Fgithub.com%2Fo%2Fr%2Fblob%2Fshots%2Fux%2Fa.png%3Fraw%3Dtrue"' in html
    assert 'src="https://example.com/b.png"' in html

# --- a stacked PR whose base branch already merged: retarget it ---


_BASE_MERGED = {"number": 7, "into": "main", "merged_at": "2026-12-01T00:00:00Z"}


def _base_merged_row(page: Page) -> None:
    """Row 1 sits on ``mngr/web-testing``, which merged into main as #7."""
    page.evaluate(_AGENT_SETUP, _paseo_targets())
    page.evaluate(
        "(m) => { Object.assign(STATUS_CACHE['octo/demo#1'], {base: 'mngr/web-testing', base_merged: m}); renderList(); }",
        _BASE_MERGED,
    )


def test_a_pr_on_a_merged_base_is_retargeted_from_its_row(list_page: Page) -> None:
    sent = []

    def answer(route) -> None:
        sent.append((route.request.url, route.request.post_data_json))
        route.fulfill(json={"number": 1})

    list_page.route("**/api/pr/octo/demo/1/base", answer)
    _base_merged_row(list_page)
    row = list_page.locator('#results .row[data-num="1"]')
    assert row.locator(".base-merged").text_content() == "\u26a0 base merged into main (#7)"
    row.locator("[data-retarget]").click()
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('now targets main')")
    assert [body for _, body in sent] == [{"base": "main"}]
    # The row reads its new base and no longer offers the button; no detail page opened.
    assert row.locator("[data-retarget]").count() == 0
    assert "mngr/web-testing" not in (row.locator(".branch").text_content() or "")
    assert list_page.evaluate("() => DETAIL") is None


def test_the_row_menu_offers_the_retarget_only_on_a_merged_base(list_page: Page) -> None:
    list_page.evaluate(_AGENT_SETUP, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    assert list_page.locator("#ctxMenu .ctx-item", has_text="Retarget").count() == 0
    list_page.keyboard.press("Escape")
    _base_merged_row(list_page)
    list_page.click('#results .row[data-num="1"]', button="right")
    assert list_page.locator("#ctxMenu .ctx-item", has_text="Retarget to main").count() == 1


# --- "Fix conflicts in Paseo": an agent that merges the base branch in ---


def _conflicted_row(page: Page, paseo: dict | None, base: str = "release/2") -> None:
    """Row 1 (branch ``b1``) with merge conflicts against ``base``, ``paseo`` installed."""
    page.evaluate(_STUB_LAUNCH)
    page.evaluate(_AGENT_SETUP, paseo)
    page.evaluate(
        "(base) => { Object.assign(STATUS_CACHE['octo/demo#1'], {has_conflicts: true, base}); renderList(); }", base
    )


def test_the_row_menu_starts_a_rebase_merge_agent_in_the_prs_workspace(list_page: Page) -> None:
    sent = []

    def answer(route) -> None:
        sent.append(route.request.post_data_json)
        route.fulfill(json={"agent_id": "agt_fix", "server_id": "srv_abc", "cwd": "/wt"})

    list_page.route("**/api/paseo/fix-conflicts", answer)
    _conflicted_row(list_page, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    item = list_page.locator("#ctxMenu .ctx-item", has_text="Fix conflicts in Paseo")
    assert item.is_enabled()
    # The menu shows a tooltip only on a disabled item, as with Open in Paseo.
    assert list_page.evaluate("() => conflictFixAction(findPR('octo/demo', 1) || {repo: 'octo/demo', number: 1}, "
                              "STATUS_CACHE['octo/demo#1']).title") == (
        "Start an agent in fix the thing running /rebase-merge origin/release/2")
    item.click()
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent == [{"workspace_id": "wks_agt_new", "repo": "octo/demo", "number": 1, "head": "b1", "base": "release/2",
                     "settings": _AGENT_OPTIONS["choice"]}]
    assert list_page.text_content("#defToast") == "Started an agent in fix the thing to fix the conflictsOpen in Paseo"
    list_page.click("#defToast .toast-act")
    assert list_page.evaluate("() => document.getElementById('paseoLauncher').src") == "paseo://h/srv_abc/agent/agt_fix"


def test_a_pr_without_conflicts_has_no_fix_item(list_page: Page) -> None:
    list_page.evaluate(_AGENT_SETUP, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    assert list_page.locator("#ctxMenu .ctx-item", has_text="Fix conflicts").count() == 0


def test_the_fix_item_is_disabled_with_the_reason_when_no_workspace_or_project_is_there(list_page: Page) -> None:
    _conflicted_row(list_page, _paseo_targets(repos=("octo/elsewhere",)))
    list_page.click('#results .row[data-num="1"]', button="right")
    item = list_page.locator("#ctxMenu .ctx-item", has_text="Fix conflicts in Paseo")
    assert item.is_disabled()
    assert item.get_attribute("title") == (
        "No Paseo workspace is on this PR's branch, and Paseo has no mngr project to make one in")


def test_with_no_workspace_on_the_branch_the_fix_makes_a_new_one_in_the_repos_project(list_page: Page) -> None:
    sent = []

    def answer(route) -> None:  # noqa: ANN001 -- playwright's Route
        sent.append(route.request.post_data_json)
        route.fulfill(json={"agent_id": "agt_fix", "server_id": "srv_abc", "workspace_id": "wks_new", "cwd": "/wt/new"})

    list_page.route("**/api/paseo/fix-conflicts", answer)
    _conflicted_row(list_page, {**_paseo_targets(repos=("octo/elsewhere",)), "can_make_workspaces": True})
    list_page.click('#results .row[data-num="1"]', button="right")
    item = list_page.locator("#ctxMenu .ctx-item", has_text="Fix conflicts in Paseo")
    assert item.is_enabled()
    item.click()
    assert "new Paseo workspace" in (list_page.text_content(".modal") or "")
    assert list_page.text_content('.modal [data-act="ok"]') == "Create workspace and start"
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent == [{"workspace_id": "", "repo": "octo/demo", "number": 1, "head": "b1", "base": "release/2",
                     "settings": _AGENT_OPTIONS["choice"]}]
    assert list_page.text_content("#defToast") == "Started an agent in a new workspace to fix the conflictsOpen in Paseo"


def test_a_failed_start_says_why(list_page: Page) -> None:
    list_page.route(
        "**/api/paseo/fix-conflicts",
        lambda route: route.fulfill(status=502, json={"error": "couldn't start the agent in Paseo: laptop asleep"}),
    )
    _conflicted_row(list_page, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    list_page.click("#ctxMenu .ctx-item:has-text('Fix conflicts in Paseo')")
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('laptop asleep')")
    assert list_page.evaluate("() => document.getElementById('paseoLauncher')") is None


def test_the_detail_header_fix_button_shows_only_on_conflicts_and_starts_the_agent(sidebar_page: Page) -> None:
    sent = []

    def answer(route) -> None:
        sent.append(route.request.post_data_json)
        route.fulfill(json={"agent_id": "agt_fix", "server_id": "srv_abc", "cwd": "/wt"})

    sidebar_page.route("**/api/paseo/fix-conflicts", answer)
    _open_detail_with(sidebar_page, _on_feature(_paseo_targets()))
    assert sidebar_page.locator("#actFixConflicts").count() == 0
    sidebar_page.evaluate("() => { DETAIL.pr.has_conflicts = true; refreshHeaderActions(); }")
    button = sidebar_page.locator("#actFixConflicts")
    assert button.get_attribute("title") == "Start an agent in fix the thing running /rebase-merge origin/main"
    button.click()
    sidebar_page.click('.modal [data-act="ok"]')
    sidebar_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent == [{"workspace_id": "wks_agt_new", "repo": "octo/demo", "number": 42, "head": "feature", "base": "main",
                     "settings": _AGENT_OPTIONS["choice"]}]


# --- the model / effort / permissions picker the fix opens first ---


def _open_fix_dialog(page: Page, options: dict) -> list:
    """Open the Fix conflicts dialog for row 1 with ``options`` served; returns the posts it makes."""
    sent = []

    def answer(route) -> None:
        sent.append(route.request.post_data_json)
        route.fulfill(json={"agent_id": "agt_fix", "server_id": "srv_abc", "cwd": "/wt"})

    page.route("**/api/paseo/fix-conflicts", answer)
    page.route("**/api/paseo/agent-options", lambda route: route.fulfill(json=options))
    _conflicted_row(page, _paseo_targets())
    page.evaluate("() => { actionFixConflicts(findPR('octo/demo', 1) || {repo: 'octo/demo', number: 1}, STATUS_CACHE['octo/demo#1']); }")
    page.wait_for_selector(".modal")
    return sent


def _settings(page: Page) -> list:
    return page.evaluate(
        "[...document.querySelectorAll('.modal [data-setting]')].map(e => [e.dataset.setting, e.value, e.disabled])"
    )


def test_the_picker_opens_on_the_last_pick_and_effort_follows_the_model(list_page: Page) -> None:
    sent = _open_fix_dialog(list_page, _AGENT_OPTIONS)
    assert _settings(list_page) == [["model", "claude-opus-5", False], ["thinkingOptionId", "off", False],
                                    ["modeId", "bypassPermissions", False]]
    assert list_page.locator('.modal [data-field="base"]').input_value() == "origin/release/2"
    # A model without effort levels greys the list out and sends none.
    list_page.select_option('.modal [data-setting="model"]', "claude-haiku-4-5")
    assert _settings(list_page)[1] == ["thinkingOptionId", "", True]
    # A level the new model lacks falls back to that model's default.
    list_page.select_option('.modal [data-setting="model"]', "claude-opus-5-5")
    assert _settings(list_page)[1] == ["thinkingOptionId", "medium", False]
    list_page.select_option('.modal [data-setting="thinkingOptionId"]', "low")
    list_page.select_option('.modal [data-setting="modeId"]', "plan")
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent[0]["settings"] == {"model": "claude-opus-5-5", "thinkingOptionId": "low", "modeId": "plan"}


def test_with_no_last_pick_the_picker_offers_paseos_defaults(list_page: Page) -> None:
    _open_fix_dialog(list_page, {**_AGENT_OPTIONS, "choice": {}})
    assert _settings(list_page) == [["model", "claude-opus-5-5", False], ["thinkingOptionId", "medium", False],
                                    ["modeId", "default", False]]


def test_cancelling_the_picker_starts_nothing(list_page: Page) -> None:
    sent = _open_fix_dialog(list_page, _AGENT_OPTIONS)
    list_page.click('.modal [data-act="cancel"]')
    assert list_page.locator(".modal").count() == 0
    list_page.wait_for_timeout(200)
    assert sent == []


def test_an_asleep_laptop_still_offers_the_saved_lists(list_page: Page) -> None:
    """The server sends the last good lists with a note that the laptop didn't answer."""
    _open_fix_dialog(list_page, {**_AGENT_OPTIONS, "relay_ok": False, "relay_error": "laptop asleep"})
    assert _settings(list_page)[0] == ["model", "claude-opus-5", False]


def test_without_the_laptops_lists_the_agent_starts_on_paseos_defaults(list_page: Page) -> None:
    sent = _open_fix_dialog(list_page, {"relay_ok": False, "relay_error": "asleep", "models": [], "modes": [], "choice": {}})
    assert "starts with Paseo's defaults" in (list_page.text_content(".modal") or "")
    assert _settings(list_page) == []
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent[0]["settings"] == {}


# ---- inline comment threads (view zones on the diff) ----
# These drive the zone code against a stand-in for a Monaco editor that only
# reports its pane width and records the zones it is handed, so no test needs
# Monaco itself (a CDN download) to check that a thread's box fits its text.
_FAKE_EDITOR = """(width) => {
    const zones = new Map(), laid = [];
    return {
        zones, laid,
        getLayoutInfo: () => ({contentWidth: width}),
        changeViewZones: (cb) => cb({
            addZone: (z) => { const id = 'z' + (zones.size + 1); zones.set(id, z); return id; },
            layoutZone: (id) => laid.push(id),
            removeZone: (id) => zones.delete(id),
        }),
    };
}"""

_LONG_BODY = " ".join(["This resolved review comment runs long enough to wrap many times."] * 12)


def _thread(thread_id: str, resolved: bool, body: str, n: int = 1) -> list[dict]:
    return [
        {"id": f"{thread_id}-{i}", "user": "rev", "created_at": "2026-10-01T00:00:00Z",
         "body": body, "thread_id": thread_id, "is_resolved": resolved}
        for i in range(n)
    ]


def _mount(page: Page, width: int, existing: list[dict]) -> dict:
    """Build a line's thread zone in a ``width``-wide pane, lay it out at that width
    as Monaco would, and report the zone's height against what its content needs."""
    return page.evaluate(
        f"""([width, existing]) => {{
            const ed = ({_FAKE_EDITOR})(width);
            const ids = [];
            const node = threadNode(existing, []);
            addZone(ed, 10, node, ids);
            const zone = ed.zones.get(ids[0]);
            const host = document.createElement('div');
            host.style.cssText = 'position:absolute;left:0;top:0;width:' + width + 'px';
            document.body.appendChild(host);
            host.appendChild(node);
            const read = () => ({{zoneHeight: zone.heightInPx, needed: node.scrollHeight}});
            window.__zt = {{ed, ids, node, host, read}};
            return {{...read(), maxWidth: node.style.maxWidth,
                     blocks: [...node.querySelectorAll('.cz-th')].map(b => ({{
                        folded: b.classList.contains('folded'),
                        button: b.querySelector('.cz-resolve button').textContent}}))}};
        }}""",
        [width, existing],
    )


def test_a_threads_box_is_tall_enough_for_its_text_at_the_panes_real_width(sidebar_page: Page) -> None:
    """Sized for the whole editor, a side-by-side pane's comment wrapped onto more
    lines than measured and painted over the code below it."""
    narrow = _mount(sidebar_page, 420, _thread("T1", False, _LONG_BODY))
    wide = _mount(sidebar_page, 1100, _thread("T2", False, _LONG_BODY))
    assert narrow["zoneHeight"] >= narrow["needed"]
    assert wide["zoneHeight"] >= wide["needed"]
    # The narrow pane really does need more room, so the width is what decided it.
    assert narrow["zoneHeight"] > wide["zoneHeight"] + 40


def test_a_threads_box_never_stretches_past_its_pane(sidebar_page: Page) -> None:
    """Monaco widens a zone to the longest unwrapped line; the box stays at the pane."""
    assert _mount(sidebar_page, 420, _thread("T1", False, "short"))["maxWidth"] == "420px"


def test_a_resolved_thread_folds_to_one_line_and_an_open_one_beside_it_does_not(sidebar_page: Page) -> None:
    folded_only = _mount(sidebar_page, 600, _thread("R0", True, _LONG_BODY, n=2))
    both = _mount(sidebar_page, 600, _thread("R1", True, _LONG_BODY, n=2) + _thread("O1", False, "still open"))
    # Each thread on the line keeps its own state and its own button.
    assert both["blocks"] == [{"folded": True, "button": "Unresolve"}, {"folded": False, "button": "Resolve"}]
    # Folded, the long resolved thread takes a single slim line.
    assert folded_only["zoneHeight"] < 60
    assert folded_only["zoneHeight"] >= folded_only["needed"]


def test_unfolding_a_resolved_thread_grows_its_box_to_fit(sidebar_page: Page) -> None:
    before = _mount(sidebar_page, 600, _thread("R2", True, _LONG_BODY, n=2))
    after = sidebar_page.evaluate(
        """() => {
            const t = window.__zt;
            t.node.querySelector('.cz-fold').click();
            return {...t.read(), laid: t.ed.laid.length, folded: t.node.querySelector('.cz-th').classList.contains('folded')};
        }"""
    )
    assert after["folded"] is False
    assert after["laid"] == 1
    assert after["zoneHeight"] > before["zoneHeight"] + 100
    assert after["zoneHeight"] >= after["needed"]
    # Folding it again shrinks it back.
    again = sidebar_page.evaluate("() => { window.__zt.node.querySelector('.cz-fold').click(); return window.__zt.read(); }")
    assert again["zoneHeight"] == before["zoneHeight"]


def test_a_pane_that_narrows_regrows_its_threads_to_fit(sidebar_page: Page) -> None:
    _mount(sidebar_page, 1100, _thread("T3", False, _LONG_BODY))
    after = sidebar_page.evaluate(
        """() => {
            const t = window.__zt;
            t.ed.getLayoutInfo = () => ({contentWidth: 420});
            t.host.style.width = '420px';
            relayoutZone(t.ids[0]);
            return {...t.read(), maxWidth: t.node.style.maxWidth};
        }"""
    )
    assert after["maxWidth"] == "420px"
    assert after["zoneHeight"] >= after["needed"]


def _route_back_to_work(page: Page) -> list[dict]:
    """Answer the take-out-of-review POST the way the server does, and record what was sent."""
    sent: list[dict] = []

    def handle(route) -> None:  # noqa: ANN001 -- playwright's Route
        body = route.request.post_data_json
        sent.append({"url": route.request.url, **body})
        back = {"at": "2026-10-13T00:00:00+00:00"} if body["on"] else None
        route.fulfill(json={
            "marks": {"reviewed": None, "tested": None, "visits": [], "back_to_work": back},
            "slack_share": None if body["on"] else _SHARED, "slack_known": True,
        })

    page.route("**/api/pr/*/*/*/back-to-work", handle)
    return sent


def _menu_labels(page: Page, number: int) -> list[str]:
    return page.evaluate(f"rowMenuItems('octo/demo', {number}).filter(i => !i.sep).map(i => i.label)")


def _menu_pick(page: Page, number: int, label: str) -> None:
    page.evaluate(f"rowMenuItems('octo/demo', {number}).find(i => i.label === {label!r}).fn()")


def test_taking_a_pr_out_of_review_moves_it_out_and_undo_puts_it_back(list_page: Page) -> None:
    sent = _route_back_to_work(list_page)
    list_page.evaluate(_SECTIONS_SETUP, _PIPELINE)
    assert "Take out of review" in _menu_labels(list_page, 4)
    assert "Take out of review" not in _menu_labels(list_page, 1)  # never posted
    _menu_pick(list_page, 4, "Take out of review")
    list_page.wait_for_function("!document.querySelector('#sec-out-rows .row[data-num=\"4\"]')")
    assert sent[0]["url"].endswith("/api/pr/octo/demo/4/back-to-work") and sent[0]["on"] is True
    assert list_page.evaluate("sectionOf(findPR('octo/demo', 4))") != "out"
    assert "Put back in review" in _menu_labels(list_page, 4)
    _menu_pick(list_page, 4, "Put back in review")
    list_page.wait_for_function("sectionOf(findPR('octo/demo', 4)) === 'out'")
    assert sent[1]["on"] is False


# --- the changed files as a folder tree ---

_TREE_FILES = [
    {"path": p, "status": "modified", "additions": 1, "deletions": 0}
    for p in ("src/app/z.py", "README.md", "src/app/views/list.py", "docs/guide.md", "src/app/a.py")
]


def _render_tree(page: Page) -> None:
    page.evaluate(
        """(files) => {
            DETAIL.files = files; DETAIL.allFiles = files;
            COLLAPSED_DIRS.clear();
            renderChangedList();
        }""",
        _TREE_FILES,
    )


def test_changed_files_render_as_a_tree_folders_first_with_single_folders_folded(sidebar_page: Page) -> None:
    sidebar_page.route("**/file?*", lambda route: route.abort())
    _render_tree(sidebar_page)
    rows = sidebar_page.evaluate(
        """() => [...document.querySelectorAll('#sb-changed .fdir, #sb-changed .fitem')].map(r =>
            r.classList.contains('fdir') ? 'dir:' + r.dataset.dir : r.dataset.path)"""
    )
    # src holds only app, so the two fold into one "src/app" row.
    assert rows == [
        "dir:docs", "docs/guide.md",
        "dir:src/app", "dir:src/app/views", "src/app/views/list.py", "src/app/a.py", "src/app/z.py",
        "README.md",
    ]
    assert sidebar_page.text_content('#sb-changed .fdir[data-dir="src/app"] .fdname') == "src/app"
    assert sidebar_page.text_content('#sb-changed .fitem[data-path="src/app/a.py"] .fpath') == "a.py"
    # The top row opens first, not GitHub's first-listed file.
    assert sidebar_page.evaluate("activeFile") == "docs/guide.md"


def test_a_folder_folds_and_a_file_opened_inside_it_unfolds_it(sidebar_page: Page) -> None:
    sidebar_page.route("**/file?*", lambda route: route.abort())
    _render_tree(sidebar_page)
    sidebar_page.click('#sb-changed .fdir[data-dir="src/app"]')
    assert not sidebar_page.locator('#sb-changed .fitem[data-path="src/app/a.py"]').is_visible()
    sidebar_page.evaluate("() => selectChangedFile('src/app/views/list.py')")
    assert sidebar_page.locator('#sb-changed .fitem[data-path="src/app/views/list.py"]').is_visible()
    assert sidebar_page.evaluate("COLLAPSED_DIRS.size") == 0


def test_address_comments_asks_about_every_pr_with_unresolved_comments_in_the_workspace(list_page: Page) -> None:
    sent = []
    list_page.route("**/api/paseo/address-comments",
                    lambda route: (sent.append(route.request.post_data_json), route.fulfill(json={"agent_id": "a"})))
    list_page.evaluate(_STUB_LAUNCH)
    list_page.evaluate(_AGENT_SETUP, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    assert list_page.locator("#ctxMenu .ctx-item", has_text="Address comments in Paseo").count() == 0
    list_page.keyboard.press("Escape")
    # Row 1 has comments left; #2 is on the same branch (so the same workspace), #3 is merged.
    list_page.evaluate("""() => {
        Object.assign(STATUS_CACHE['octo/demo#1'], {unresolved: 2});
        STATUS_CACHE['octo/demo#2'] = {...STATUS_CACHE['octo/demo#1'], number: 2, unresolved: 1};
        STATUS_CACHE['octo/demo#3'] = {...STATUS_CACHE['octo/demo#1'], number: 3, unresolved: 1, merged_at: "2026-09-26T00:00:00Z"};
        renderList();
    }""")
    list_page.click('#results .row[data-num="1"]', button="right")
    list_page.click("#ctxMenu .ctx-item:has-text('Address comments in Paseo')")
    assert "octo/demo#2 (same workspace)" in (list_page.text_content(".modal") or "")
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent[0]["workspace_id"] == "wks_agt_new"
    assert [(p["repo"], p["number"]) for p in sent[0]["prs"]] == [("octo/demo", 1), ("octo/demo", 2)]


def test_a_folded_folder_stays_folded_when_the_list_rerenders(sidebar_page: Page) -> None:
    sidebar_page.route("**/file?*", lambda route: route.abort())
    _render_tree(sidebar_page)
    sidebar_page.click('#sb-changed .fdir[data-dir="docs"]')
    sidebar_page.evaluate("() => renderChangedList('src/app/a.py')")
    assert sidebar_page.locator('#sb-changed .fdir[data-dir="docs"].closed').count() == 1
    assert not sidebar_page.locator('#sb-changed .fitem[data-path="docs/guide.md"]').is_visible()


def test_the_fix_dialog_merges_in_a_base_typed_over_the_prs_own(list_page: Page) -> None:
    sent = []
    list_page.route("**/api/paseo/fix-conflicts",
                    lambda route: (sent.append(route.request.post_data_json), route.fulfill(json={"agent_id": "a"})))
    _conflicted_row(list_page, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    list_page.click("#ctxMenu .ctx-item:has-text('Fix conflicts in Paseo')")
    field = list_page.locator('.modal [data-field="base"]')
    assert field.input_value() == "origin/release/2"
    assert list_page.locator(".modal .modal-note").count() == 0
    field.fill("origin/release/3")
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent[0]["base"] == "release/3"


def test_a_base_that_was_already_merged_defaults_to_the_default_branch(list_page: Page) -> None:
    sent = []
    list_page.route("**/api/fix-base?*", lambda route: route.fulfill(json={
        "base": "release/2", "suggested": "main", "default_branch": "main",
        "merged_pr": {"number": 831, "merged_at": "2026-10-13T22:27:57Z", "into": "main"}}))
    list_page.route("**/api/paseo/fix-conflicts",
                    lambda route: (sent.append(route.request.post_data_json), route.fulfill(json={"agent_id": "a"})))
    _conflicted_row(list_page, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    list_page.click("#ctxMenu .ctx-item:has-text('Fix conflicts in Paseo')")
    assert list_page.locator('.modal [data-field="base"]').input_value() == "origin/main"
    note = list_page.text_content(".modal .modal-note") or ""
    assert "release/2 was already merged (#831 into main)" in note
    list_page.click('.modal [data-act="ok"]')
    list_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Started an agent')")
    assert sent[0]["base"] == "main"


def test_when_github_cannot_say_the_prs_own_base_stands(list_page: Page) -> None:
    list_page.route("**/api/fix-base?*", lambda route: route.fulfill(status=502, json={"error": "down"}))
    list_page.route("**/api/paseo/fix-conflicts", lambda route: route.fulfill(json={"agent_id": "a"}))
    _conflicted_row(list_page, _paseo_targets())
    list_page.click('#results .row[data-num="1"]', button="right")
    list_page.click("#ctxMenu .ctx-item:has-text('Fix conflicts in Paseo')")
    assert list_page.locator('.modal [data-field="base"]').input_value() == "origin/release/2"


# --- the agent model pickers, fed by /api/agent-models ---

_AGENT_MODELS = {
    "models": [
        {"id": "claude-fable-5-1", "label": "Fable 5.1"},
        {"id": "claude-sonnet-5", "label": "Sonnet 5"},
        {"id": 'odd"id', "label": "Odd <b>label</b>"},
    ],
    "default": "claude-sonnet-5",
    "source": "chat",
}


def _picker_options(page: Page) -> list:
    return page.evaluate(
        """() => [...document.querySelectorAll('.modal select[data-modal-input] option')]
            .map(o => [o.value, o.textContent, o.selected])"""
    )


def _open_rich_types_dialog(page: Page, stored: str | None) -> None:
    page.evaluate(
        """(stored) => {
            if (stored === null) localStorage.removeItem('prr.typesModel');
            else localStorage.setItem('prr.typesModel', stored);
            AGENT_MODELS_PROMISE = null;
            DETAIL.pr.head_repo = 'octo/demo'; DETAIL.pr.head_sha = 'abc123';
            enableRichTypes(false);
        }""",
        stored,
    )
    page.wait_for_selector(".modal select[data-modal-input]")


def test_the_rich_types_picker_offers_the_served_models_and_drops_a_stale_pick(sidebar_page: Page) -> None:
    sidebar_page.route("**/api/agent-models", lambda route: route.fulfill(json=_AGENT_MODELS))
    # A pick stored before the list changed (an old model id) falls back to the default.
    _open_rich_types_dialog(sidebar_page, "claude-sonnet-4-6")
    assert _picker_options(sidebar_page) == [
        ["claude-fable-5-1", "Fable 5.1", False],
        ["claude-sonnet-5", "Sonnet 5 (default)", True],
        # Ids and labels from the chat are escaped, not injected.
        ['odd"id', "Odd <b>label</b>", False],
    ]
    sidebar_page.click('.modal [data-act="cancel"]')


def test_the_rich_types_picker_reopens_on_an_offered_pick_and_sends_it(sidebar_page: Page) -> None:
    sent = []

    def answer(route) -> None:  # noqa: ANN001 -- playwright's Route
        # The start is a POST; the status pill's refresh afterwards is a GET.
        if route.request.method == "POST":
            sent.append(route.request.post_data_json)
        route.fulfill(json={"state": "installing"})

    sidebar_page.route("**/api/agent-models", lambda route: route.fulfill(json=_AGENT_MODELS))
    sidebar_page.route("**/api/repo/octo/demo/abc123/prepare*", answer)
    _open_rich_types_dialog(sidebar_page, "claude-fable-5-1")
    assert [o[0] for o in _picker_options(sidebar_page) if o[2]] == ["claude-fable-5-1"]
    sidebar_page.click('.modal [data-act="ok"]')
    sidebar_page.wait_for_function("localStorage.getItem('prr.typesModel') === 'claude-fable-5-1'")
    sidebar_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes('Preparing rich types')")
    assert sent == [{"model": "claude-fable-5-1", "force": False}]


def test_the_picker_says_so_when_the_model_list_cannot_load(sidebar_page: Page) -> None:
    sidebar_page.route("**/api/agent-models", lambda route: route.fulfill(status=500, json={"error": "down"}))
    sidebar_page.evaluate("() => { AGENT_MODELS_PROMISE = null; enableRichTypes(false); }")
    sidebar_page.wait_for_function("document.querySelector('#defToast')?.textContent.includes(\"Couldn't load the model list\")")
    assert sidebar_page.locator(".modal").count() == 0
