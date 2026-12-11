"""Unit tests for pr_review.paseo.

The relay round trip is injected as a fake runner returning the daemon's raw
payloads, so no test asks the real laptop; everything after it -- the shared
fetcher's normalization and cache, this module's joins -- runs for real. The
shared cache and this app's raw copy are written into a ``tmp_path`` the test has
chdir'd to -- the paths are cwd-relative, so a test that skipped the chdir would
be writing into the live store.
"""

import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import paseo_relay
import pytest

from pr_review import paseo

_NOW = datetime(2026, 9, 26, 12, 0, tzinfo=timezone.utc)


def _agent(workspace: str, status: str, **over) -> dict:
    record = {"id": f"a-{workspace}-{status}", "workspaceId": workspace, "title": f"agent in {workspace}",
              "provider": "claude", "status": status, "updatedAt": "2026-09-26T11:59:00Z",
              "pendingPermissions": [], "requiresAttention": False, "archivedAt": None}
    record.update(over)
    return {"agent": record, "project": None}


def _workspace(wid: str, branch: str | None, nested: dict | None = None, remote: str | None = None) -> dict:
    return {"id": wid, "title": f"ws {wid}", "workspaceDirectory": f"/wt/{wid}", "projectId": "prj_1",
            "status": "done", "statusEnteredAt": "2026-09-26T10:00:00Z", "diffStat": None,
            "gitRuntime": {"currentBranch": branch, "remoteUrl": remote}}


def _nested(wid: str, checkouts: dict) -> dict:
    """``{name: (branch, remote)}`` -> the snapshot's nested-checkout records."""
    return {wid: [{"name": name, "path": f"/wt/{wid}/.external_worktrees/{name}",
                   "status": {"isGit": True, "currentBranch": branch, "remoteUrl": remote}}
                  for name, (branch, remote) in checkouts.items()]}


def _payload(age: timedelta = timedelta(minutes=2), workspaces=(), agents=(), nested=None, projects=None) -> dict:
    return {"server_id": "srv_abc", "fetched_at": (_NOW - age).isoformat(), "server_info": None,
            "projects": {"projects": projects or [{"projectId": "prj_1", "projectDisplayName": "demo"}]},
            "workspaces": list(workspaces), "agents": list(agents), "nested": nested or {}}


class FakeRelay:
    """Answers with ``payload`` (or raises ``error``), counting the round trips."""

    def __init__(self, payload: dict | None = None, error: str | None = None) -> None:
        self.payload, self.error, self.calls = payload, error, 0

    def __call__(self) -> dict:
        self.calls += 1
        if self.error:
            raise paseo_relay.RelayError(self.error)
        assert self.payload is not None, "a FakeRelay that does not fail needs a payload"
        return self.payload


@pytest.fixture(autouse=True)
def in_tmp_workspace(tmp_path, monkeypatch) -> None:
    """Every test writes under its own tmp dir, with an empty shared cache."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paseo_relay, "STATE_DIR", tmp_path / "relay")


def _export(**kwargs) -> dict:
    return paseo_relay.normalize(_payload(**kwargs))


def _snap(relay: FakeRelay, at: datetime = _NOW) -> dict:
    return paseo.snapshot(relay, now=at.timestamp())


# --- which branches count as worked on ---


def test_a_running_agent_marks_every_branch_its_workspace_has_checked_out() -> None:
    """A PR can be opened from the primary checkout or any nested one."""
    export = _export(
        workspaces=[_workspace("w1", "gabriel/main-change")],
        nested=_nested("w1", {"dwt": ("gabriel/twin", None), "other": ("gabriel/main-change", None)}),
        agents=[_agent("w1", "running")],
    )
    table = paseo.working_branches(export)
    assert set(table) == {"gabriel/main-change", "gabriel/twin"}
    assert table["gabriel/twin"][0]["agents"][0]["title"] == "agent in w1"


@pytest.mark.parametrize(
    "agent",
    [
        _agent("w1", "idle"),
        _agent("w1", "closed"),
        _agent("w1", "running", archivedAt="2026-09-26T00:00:00Z"),
        _agent("w1", "running", internal=True),
        _agent("w1", "running", pendingPermissions=[{"id": "p1", "kind": "question"}]),
        _agent("w1", "running", requiresAttention=True, attentionReason="permission"),
        _agent("w-other", "running"),
    ],
    ids=["idle", "closed", "archived", "internal", "waiting-on-a-question", "needs-attention", "other-workspace"],
)
def test_only_an_agent_paseo_says_is_mid_turn_in_that_workspace_counts(agent: dict) -> None:
    """Idle, or running but blocked on the user, is not working; agents join by workspace id."""
    export = _export(workspaces=[_workspace("w1", "gabriel/x")], agents=[agent])
    assert paseo.working_branches(export) == {}


def test_a_workspace_with_no_branch_contributes_nothing() -> None:
    export = _export(workspaces=[_workspace("w1", None)], agents=[_agent("w1", "running")])
    assert paseo.working_branches(export) == {}


def test_two_workspaces_on_one_branch_are_both_listed() -> None:
    export = _export(
        workspaces=[_workspace("w1", "shared"), _workspace("w2", "mine")],
        nested=_nested("w2", {"dwt": ("shared", None)}),
        agents=[_agent("w1", "running"), _agent("w2", "running")],
    )
    assert [w["workspace_id"] for w in paseo.working_branches(export)["shared"]] == ["w1", "w2"]


# --- what "Open in Paseo" lands on ---


def test_open_target_is_the_most_recently_active_unarchived_agent_on_every_branch() -> None:
    """Paseo only deep-links to agents, so a workspace is its latest live agent."""
    export = _export(
        workspaces=[_workspace("w1", "gabriel/x")],
        nested=_nested("w1", {"dwt": ("gabriel/twin", None)}),
        agents=[
            _agent("w1", "idle", id="old", updatedAt="2026-09-26T10:00:00Z"),
            _agent("w1", "closed", id="new", updatedAt="2026-09-26T11:00:00Z"),
            _agent("w1", "idle", id="archived", updatedAt="2026-09-26T11:30:00Z", archivedAt="2026-09-26T11:31:00Z"),
            _agent("w1", "idle", id="internal", updatedAt="2026-09-26T11:40:00Z", internal=True),
        ],
    )
    table = paseo.open_targets(export)
    assert set(table) == {"gabriel/x", "gabriel/twin"}
    assert [e["agent_id"] for e in table["gabriel/x"]] == ["new"]


def test_open_targets_list_the_newest_workspace_first_and_skip_ones_with_no_agent() -> None:
    export = _export(
        workspaces=[_workspace("w1", "shared"), _workspace("w2", "shared"), _workspace("w3", "shared")],
        agents=[_agent("w1", "idle", updatedAt="2026-09-26T09:00:00Z"),
                _agent("w2", "idle", updatedAt="2026-09-26T10:00:00Z")],
    )
    assert [e["workspace_id"] for e in paseo.open_targets(export)["shared"]] == ["w2", "w1"]


def test_an_open_target_carries_what_the_page_matches_and_shows() -> None:
    """The repos (primary and nested remotes) gate the match to the PR's repo.

    An agent from another workspace never stands in for this one's.
    """
    export = _export(
        workspaces=[_workspace("w1", "b", remote="git@github.com:octo/mngr.git")],
        nested=_nested("w1", {"tmpl": ("b", "https://github.com/octo/tmpl")}),
        agents=[
            _agent("w1", "idle", id="quiet", title="write docs", updatedAt="2026-09-26T08:00:00Z"),
            _agent("w-other", "idle", id="elsewhere", updatedAt="2026-09-26T11:59:00Z"),
        ],
    )
    assert paseo.open_targets(export) == {
        "b": [
            {
                "workspace_id": "w1",
                "workspace": "ws w1",
                "repos": ["octo/mngr", "octo/tmpl"],
                "agent_id": "quiet",
                "agent_title": "write docs",
                "last_activity_at": "2026-09-26T08:00:00Z",
            }
        ]
    }


def test_snapshot_carries_the_server_id_and_open_targets_even_when_stale() -> None:
    """Which workspace a branch lives in barely moves, so a stale snapshot still opens."""
    relay = FakeRelay(_payload(age=timedelta(seconds=paseo.MAX_AGE_SECONDS + 1),
                               workspaces=[_workspace("w1", "b")], agents=[_agent("w1", "idle")]))
    snap = _snap(relay)
    assert snap["stale"] is True
    assert snap["server_id"] == "srv_abc"
    assert snap["open_targets"]["b"][0]["agent_id"] == "a-w1-idle"


# --- fetching, caching, falling back ---


def test_a_fresh_fetch_is_saved_raw_and_reported() -> None:
    relay = FakeRelay(_payload(workspaces=[_workspace("w1", "b")], agents=[_agent("w1", "running")]))
    snap = _snap(relay)
    assert snap["known"] is True and snap["stale"] is False and snap["age_seconds"] == 120
    assert snap["relay_ok"] is True and snap["relay_error"] is None
    assert set(snap["branches"]) == {"b"}
    saved = json.loads(paseo.RAW_PATH.read_text())
    assert saved["raw"]["agents"][0]["record"]["id"] == "a-w1-running", "the daemon's own record is kept"
    assert saved["workspaces"][0]["source"]["record"]["id"] == "w1"


def test_the_relay_is_asked_at_most_once_per_ttl() -> None:
    relay = FakeRelay(_payload())
    _snap(relay)
    _snap(relay, _NOW + timedelta(seconds=paseo_relay.TTL_SECONDS - 1))
    assert relay.calls == 1
    _snap(relay, _NOW + timedelta(seconds=paseo_relay.TTL_SECONDS))
    assert relay.calls == 2


def test_an_unreachable_relay_keeps_the_last_snapshot_and_says_so() -> None:
    _snap(FakeRelay(_payload(workspaces=[_workspace("w1", "b")], agents=[_agent("w1", "running")])))
    later = _NOW + timedelta(seconds=paseo.MAX_AGE_SECONDS + 60)
    snap = _snap(FakeRelay(error="could not reach the daemon through the relay"), later)
    assert snap["known"] is True and set(snap["branches"]) == {"b"}, "last good data, not an empty board"
    assert snap["stale"] is True and snap["age_seconds"] == paseo.MAX_AGE_SECONDS + 180
    assert snap["relay_ok"] is False and "relay" in snap["relay_error"]


def test_no_snapshot_anywhere_is_unknown() -> None:
    snap = _snap(FakeRelay(error="laptop asleep"))
    assert snap == {"relay_ok": False, "relay_error": "laptop asleep", "known": False, "stale": True,
                    "exported_at": None, "age_seconds": None, "branches": {}, "server_id": None,
                    "open_targets": {}, "can_make_workspaces": False}
    assert not paseo.RAW_PATH.exists()


def test_an_old_snapshot_is_reported_stale() -> None:
    """A "running" agent from an hour ago says nothing about now."""
    relay = FakeRelay(_payload(age=timedelta(seconds=paseo.MAX_AGE_SECONDS + 1),
                               workspaces=[_workspace("w1", "b")], agents=[_agent("w1", "running")]))
    snap = _snap(relay)
    assert snap["stale"] is True
    assert set(snap["branches"]) == {"b"}, "still returned, so the record stays inspectable"


# --- fixing conflicts: an agent in the PR's workspace ---


def _cache(**kwargs) -> None:
    """Fill the shared cache with one export, as a poll would have."""
    paseo_relay.snapshot(runner=FakeRelay(_payload(**kwargs)), now=_NOW.timestamp())


def test_the_conflict_fix_runs_in_the_checkout_on_the_branch_whose_remote_is_the_prs_repo() -> None:
    """The primary checkout and a nested one share a branch; the PR's repo picks."""
    export = _export(
        workspaces=[_workspace("w1", "b", remote="git@github.com:octo/mngr.git")],
        nested=_nested("w1", {"tmpl": ("b", "https://github.com/Octo/tmpl"), "other": ("x", None)}),
    )
    assert paseo.checkout_dir(export, "w1", "b", "octo/mngr") == "/wt/w1"
    assert paseo.checkout_dir(export, "w1", "b", "octo/TMPL") == "/wt/w1/.external_worktrees/tmpl"
    # A checkout with no known remote stands in; a branch nowhere in the workspace does not.
    assert paseo.checkout_dir(export, "w1", "x", "octo/anything") == "/wt/w1/.external_worktrees/other"
    assert paseo.checkout_dir(export, "w1", "nope", "octo/mngr") is None
    assert paseo.checkout_dir(export, "w-gone", "b", "octo/mngr") is None


def test_starting_a_conflict_fix_sends_rebase_merge_of_the_base_and_forgets_the_cache() -> None:
    _cache(workspaces=[_workspace("w1", "feature", remote="git@github.com:octo/mngr.git")])
    sent = []

    def act(request: dict) -> dict:
        sent.append(request)
        return {"ok": True, "serverId": "srv_abc", "workspaceId": "w1", "agentId": "agent_9"}

    out = paseo.start_conflict_fix("w1", "octo/mngr", 12, "feature", "release/2", act=act)
    assert out == {"agent_id": "agent_9", "server_id": "srv_abc", "cwd": "/wt/w1"}
    assert sent == [{
        "op": "agent", "workspaceId": "w1", "cwd": "/wt/w1", "title": "Fix conflicts: octo/mngr#12",
        "prompt": "/rebase-merge origin/release/2", "provider": "claude", "labels": {"source": "pr-review"},
    }]
    # The next poll asks the laptop again, so the new agent shows as working.
    assert not (paseo_relay.STATE_DIR / paseo_relay.ATTEMPT_FILE).exists()


def test_a_conflict_fix_starts_with_the_picked_model_effort_and_permissions() -> None:
    _cache(workspaces=[_workspace("w1", "feature")])
    sent = []
    picked = {"model": "claude-opus-5", "thinkingOptionId": "high", "modeId": "acceptEdits"}
    paseo.start_conflict_fix("w1", "octo/mngr", 12, "feature", "main", {**picked, "modeId ": "x"},
                             act=lambda r: sent.append(r) or {})
    assert {k: sent[0][k] for k in picked} == picked


@pytest.mark.parametrize("base, workspace, reason", [
    ("-rf", "w1", "not a branch name"),
    ("main; rm", "w1", "not a branch name"),
    ("main", "w-gone", "isn't on the laptop any more"),
])
def test_a_conflict_fix_that_cannot_be_placed_never_reaches_the_laptop(base: str, workspace: str, reason: str) -> None:
    _cache(workspaces=[_workspace("w1", "feature")])

    def act(request: dict) -> dict:
        raise AssertionError("must not be called")

    with pytest.raises(paseo_relay.RelayError, match=reason):
        paseo.start_conflict_fix(workspace, "octo/mngr", 12, "feature", base, act=act)


@pytest.mark.parametrize("nested", [
    {"tmpl": ("main", "https://github.com/octo/tmpl.git")},
    {"a": ("x", "https://github.com/octo/tmpl"), "b": (None, "https://github.com/octo/tmpl")},
    {},
])
def test_a_conflict_fix_off_the_branch_names_the_branch_from_the_workspace_and_switches_nothing(nested: dict) -> None:
    """No checkout Paseo lists is on the PR's branch (it sits in a worktree the workspace's
    agent made): after a recheck the agent starts in the workspace's own checkout, told
    which branch to merge the base into."""
    _cache(workspaces=[_workspace("w1", "main", remote="git@github.com:octo/mngr.git")], nested=_nested("w1", nested))
    sent = []

    def act(request: dict) -> dict:
        sent.append(request)
        if request["op"] == "recheck":
            return {"ok": True, "statuses": {}}
        return {"ok": True, "serverId": "srv_abc", "agentId": "agent_9"}

    out = paseo.start_conflict_fix("w1", "octo/tmpl", 7, "feature", "main", act=act)
    assert [r["op"] for r in sent] == ["recheck", "agent"]
    assert sent[1]["cwd"] == "/wt/w1" == out["cwd"]
    assert sent[1]["prompt"] == "/rebase-merge feature onto origin/main"
    assert sent[1]["workspaceId"] == "w1"


def test_a_conflict_fix_refuses_a_malformed_head_branch_before_reaching_the_laptop() -> None:
    _cache(workspaces=[_workspace("w1", "main")])
    with pytest.raises(paseo_relay.RelayError, match="not a branch name"):
        paseo.start_conflict_fix("w1", "octo/mngr", 12, "-x; rm", "main", act=lambda r: pytest.fail("must not ask"))


def test_a_conflict_fix_rechecks_a_stale_checkout_and_runs_where_the_branch_really_is() -> None:
    """The daemon read the template copy on main while setup ran, and never again."""
    _cache(workspaces=[_workspace("w1", "feature", remote="git@github.com:octo/mngr.git")],
           nested=_nested("w1", {"tmpl": ("main", "https://github.com/octo/tmpl.git")}))
    tmpl = "/wt/w1/.external_worktrees/tmpl"
    sent = []

    def act(request: dict) -> dict:
        sent.append(request)
        if request["op"] == "recheck":
            return {"ok": True, "statuses": {
                "/wt/w1": {"isGit": True, "currentBranch": "feature", "error": None},
                tmpl: {"isGit": True, "repoRoot": tmpl, "currentBranch": "feature",
                       "remoteUrl": "https://github.com/octo/tmpl.git", "error": None},
            }}
        return {"ok": True, "serverId": "srv_abc", "agentId": "agent_9"}

    out = paseo.start_conflict_fix("w1", "octo/tmpl", 7, "feature", "main", act=act)
    assert sent[0] == {"op": "recheck", "cwds": ["/wt/w1", tmpl]}
    assert sent[1]["op"] == "agent" and sent[1]["cwd"] == tmpl == out["cwd"]
    assert sent[1]["prompt"] == "/rebase-merge origin/main"


def test_a_recheck_answer_with_an_error_keeps_what_the_snapshot_said() -> None:
    _cache(workspaces=[_workspace("w1", "feature", remote="git@github.com:octo/mngr.git")],
           nested=_nested("w1", {"tmpl": ("main", "https://github.com/octo/tmpl.git")}))
    cached = paseo_relay.cached()
    assert cached is not None
    export = paseo.rechecked(cached, "w1", lambda r: {"statuses": {
        "/wt/w1/.external_worktrees/tmpl": {"error": "laptop busy"}}})
    assert paseo.checkout_dir(export, "w1", "main", "octo/tmpl") == "/wt/w1/.external_worktrees/tmpl"
    assert paseo.rechecked(export, "w-gone", lambda r: pytest.fail("must not ask")) is export


def test_a_conflict_fix_with_no_snapshot_yet_says_so() -> None:
    with pytest.raises(paseo_relay.RelayError, match="hasn't answered yet"):
        paseo.start_conflict_fix("w1", "octo/mngr", 12, "feature", "main", act=lambda r: {})


_PROJECTS = [
    {"projectId": "prj_mngr", "projectKey": "remote:github.com/imbue-ai/mngr-internal", "projectRootPath": "/src/mngr"},
    {"projectId": "prj_tmpl", "projectKey": "remote:github.com/imbue-ai/default-workspace-template",
     "projectRootPath": "/src/tmpl"},
]


def test_the_snapshot_says_whether_a_new_workspace_can_be_made() -> None:
    assert _snap(FakeRelay(_payload(projects=_PROJECTS)))["can_make_workspaces"] is True
    paseo_relay.invalidate_cache()
    assert _snap(FakeRelay(_payload(projects=_PROJECTS[1:])))["can_make_workspaces"] is False


def _started(sent: list) -> Callable[..., dict]:
    def act(request: dict, timeout: int) -> dict:
        sent.append((request, timeout))
        return {"ok": True, "serverId": "srv_abc", "workspaceId": "wks_new", "workspaceDirectory": "/wt/new",
                "agentCwd": "/wt/new/.external_worktrees/default-workspace-template" if "agentNested" in request
                else "/wt/new", "agentId": "agent_9"}
    return act


def test_a_template_pr_gets_an_mngr_workspace_named_for_its_branch_with_the_agent_in_the_template() -> None:
    _cache(projects=_PROJECTS)
    sent: list = []
    picked = {"model": "claude-opus-5", "thinkingOptionId": "high", "modeId": "acceptEdits"}
    out = paseo.start_conflict_fix_in_new_workspace(
        "imbue-ai/default-workspace-template", 844, "gabriel/python-launch-discipline", "main", picked,
        act=_started(sent))
    assert out == {"agent_id": "agent_9", "server_id": "srv_abc", "workspace_id": "wks_new",
                   "cwd": "/wt/new/.external_worktrees/default-workspace-template"}
    request, timeout = sent[0]
    # In the mngr project, never the template's own -- the work list's rule.
    assert request == {
        "op": "start", "projectId": "prj_mngr", "path": "/src/mngr",
        "title": "Fix conflicts: imbue-ai/default-workspace-template#844",
        "mode": "branch-off", "branch": "gabriel/python-launch-discipline", "base": "origin/main",
        "agentNested": "default-workspace-template",
        "prompt": "/rebase-merge origin/main", "provider": "claude", "labels": {"source": "pr-review"}, **picked,
    }
    assert timeout > paseo_relay.ACTION_TIMEOUT_SECONDS
    assert not (paseo_relay.STATE_DIR / paseo_relay.ATTEMPT_FILE).exists()


def test_an_mngr_pr_is_checked_out_as_itself() -> None:
    _cache(projects=_PROJECTS)
    sent: list = []
    paseo.start_conflict_fix_in_new_workspace("imbue-ai/mngr-internal", 1577, "minds/x", "main", act=_started(sent))
    request, timeout = sent[0]
    assert {k: request[k] for k in ("projectId", "mode", "prNumber")} == {
        "projectId": "prj_mngr", "mode": "checkout-pr", "prNumber": 1577}
    assert "agentNested" not in request and "branch" not in request
    assert timeout == paseo_relay.ACTION_TIMEOUT_SECONDS


@pytest.mark.parametrize("projects, repo, base, reason", [
    (_PROJECTS[1:], "imbue-ai/mngr-internal", "main", "no mngr project"),
    (_PROJECTS, "imbue-ai/mngr-internal", "-rf", "not a branch name"),
])
def test_a_new_workspace_fix_that_cannot_be_placed_never_reaches_the_laptop(
    projects: list, repo: str, base: str, reason: str
) -> None:
    _cache(projects=projects)

    def act(request: dict, timeout: int) -> dict:
        raise AssertionError("must not be called")

    with pytest.raises(paseo_relay.RelayError, match=reason):
        paseo.start_conflict_fix_in_new_workspace(repo, 1, "feat", base, act=act)


# --- address comments ---


def test_addressing_comments_asks_about_every_pr_listed_from_the_first_ones_checkout() -> None:
    _cache(workspaces=[_workspace("w1", "main", remote="git@github.com:octo/mngr.git")],
           nested=_nested("w1", {"tmpl": ("feat", "https://github.com/octo/tmpl")}))
    sent = []

    def act(request: dict) -> dict:
        sent.append(request)
        return {"ok": True, "serverId": "srv_abc", "workspaceId": "w1", "agentId": "agent_3"}

    prs = [{"repo": "octo/tmpl", "number": 5, "head": "feat"}, {"repo": "octo/mngr", "number": 12, "head": "main"}]
    out = paseo.start_comment_review("w1", prs, {"model": "claude-opus-5"}, act=act)
    assert out == {"agent_id": "agent_3", "server_id": "srv_abc", "cwd": "/wt/w1/.external_worktrees/tmpl"}
    assert sent == [{
        "op": "agent", "workspaceId": "w1", "cwd": "/wt/w1/.external_worktrees/tmpl", "title": "Address comments: #5, #12",
        "prompt": "Can you review my comments on https://github.com/octo/tmpl/pull/5 and https://github.com/octo/mngr/pull/12?",
        "provider": "claude", "labels": {"source": "pr-review"}, "model": "claude-opus-5",
    }]
    assert not (paseo_relay.STATE_DIR / paseo_relay.ATTEMPT_FILE).exists()


def test_addressing_comments_off_the_branch_runs_in_the_workspace_itself_after_a_recheck() -> None:
    _cache(workspaces=[_workspace("w1", "other")])
    sent = []

    def act(request: dict) -> dict:
        sent.append(request)
        return {"statuses": {}} if request["op"] == "recheck" else {"agentId": "a"}

    out = paseo.start_comment_review("w1", [{"repo": "octo/mngr", "number": 12, "head": "feat"}], act=act)
    assert [r["op"] for r in sent] == ["recheck", "agent"]
    assert out["cwd"] == "/wt/w1" and sent[1]["prompt"] == "Can you review my comments on https://github.com/octo/mngr/pull/12?"


def test_addressing_comments_in_an_unknown_workspace_never_reaches_the_laptop() -> None:
    _cache(workspaces=[_workspace("w1", "feat")])
    with pytest.raises(paseo_relay.RelayError, match="isn't on the laptop any more"):
        paseo.start_comment_review("w-gone", [{"repo": "octo/mngr", "number": 1, "head": "feat"}], act=lambda r: pytest.fail("asked the laptop"))
    with pytest.raises(paseo_relay.RelayError, match="no PRs"):
        paseo.start_comment_review("w1", [], act=lambda r: pytest.fail("asked the laptop"))
