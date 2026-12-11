"""Which PR branches have a coding agent working on them right now.

Paseo (the agent manager on the laptop) knows, per workspace, which branch each
checkout is on and whether any of its agents is mid-run. A PR whose branch an
agent is actively working on is not ready for anyone to look at -- it is about
to change -- so the dashboard folds those PRs into their own section instead of
listing them among the ones that want attention.

The data comes live from the laptop's Paseo daemon over its end-to-end-encrypted
relay, through the shared :mod:`paseo_relay` fetcher the work dashboard uses too.
That fetcher caches one snapshot for both apps and asks the relay again at most
once per its TTL, so this page's once-a-minute poll and the dashboard's refresh
share a round trip.

Like the Slack share, this is a side signal and never the dashboard's reason to
fail. A fetch that errors keeps the last good snapshot; one too old to describe
"right now" (the laptop asleep, the relay unreachable) is reported as stale with
its age, and the frontend stops trusting it, since a "running" agent from an hour
ago says nothing about the present. A copy of the export, raw daemon records
included, is kept in this app's data dir, so the record the section was built
from stays inspectable without a refetch.
"""

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import paseo_relay
from loguru import logger

from pr_review import github

# This app's copy of the export it last showed, raw daemon payloads included.
RAW_PATH = github.DATA_DIR / "paseo_export.json"


def choice_path() -> Path:
    """Where the model / effort / permission settings last picked for an agent started from here live.

    Read off ``github.DATA_DIR`` at call time, so an override of it covers this too.
    """
    return github.DATA_DIR / "agent_choice.json"


# Past this age a snapshot no longer says what is happening now. The shared fetcher
# refreshes every ~45s while anything is asking, so a healthy relay never gets close;
# an older one means the laptop or relay has been unreachable for minutes.
MAX_AGE_SECONDS = int(os.environ.get("PR_REVIEW_PASEO_MAX_AGE_SECONDS", str(5 * 60)))


def _write(export: dict) -> None:
    try:
        saved = json.loads(RAW_PATH.read_text()).get("exported_at")
    except (OSError, ValueError, AttributeError):
        saved = None
    if saved == export.get("exported_at"):
        return
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = RAW_PATH.with_suffix(RAW_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(export))
    tmp.replace(RAW_PATH)


def latest(fetch: paseo_relay.Runner | None = None, now: float | None = None) -> tuple[dict | None, dict]:
    """The newest export and the shared fetcher's report on its last attempt.

    Never raises. The export is ``None`` only when there has never been a usable one.
    """
    result = paseo_relay.snapshot(runner=fetch, now=now)
    if not result["ok"]:
        logger.warning(f"Paseo relay fetch failed, keeping the last snapshot: {result['error']}")
    export = result["export"]
    if export is not None:
        try:
            _write(export)
        except OSError as exc:
            logger.warning(f"could not save the Paseo export: {exc}")
    return export, result


def working_branches(export: dict) -> dict[str, list[dict]]:
    """Map each branch an agent is running on to the workspaces running on it.

    A workspace's branches are its primary checkout's plus every nested
    ``.external_worktrees`` checkout's -- a PR can be opened from any of them, the
    same join the work dashboard makes. Agents are tied to workspaces by
    ``workspaceId`` (never by directory). "Working" is Paseo's own call: an agent
    mid-turn and not blocked on a question or permission prompt
    (:func:`paseo_relay.is_working`).
    """
    running: dict[str, list[dict]] = {}
    for agent in (export.get("raw") or {}).get("agents") or []:
        record = (agent or {}).get("record") or {}
        workspace_id = record.get("workspaceId")
        # An agent with no workspace id belongs to no workspace; keying it under
        # None would join it to any workspace that also lacks an id.
        if workspace_id and paseo_relay.is_working(record) and not record.get("internal"):
            running.setdefault(workspace_id, []).append(record)
    table: dict[str, list[dict]] = {}
    for workspace in export.get("workspaces") or []:
        agents = running.get(workspace.get("object_id"))
        if not agents:
            continue
        branches = {workspace.get("current_branch"), *(workspace.get("extra_branches") or {}).values()}
        entry = {
            "workspace_id": workspace.get("object_id"),
            "workspace": workspace.get("description"),
            "cwd": workspace.get("environment_id"),
            "agents": [
                {
                    "id": a.get("id"),
                    "title": a.get("title"),
                    "provider": a.get("provider"),
                    "last_activity_at": a.get("updatedAt"),
                }
                for a in agents
            ],
        }
        for branch in sorted(b for b in branches if b):
            table.setdefault(branch, []).append(entry)
    return table


def open_targets(export: dict) -> dict[str, list[dict]]:
    """Map each branch to the Paseo agents an "Open in Paseo" link could land on.

    Paseo Desktop only deep-links to an agent (``paseo://h/<serverId>/agent/<id>``),
    never to a bare workspace, so each workspace on the branch is represented by
    its most recently active unarchived agent -- the conversation you were last in.
    A workspace with no such agent has nothing to open and is left out. Unlike
    :func:`working_branches` this is any agent, running or not, and the entries are
    newest first so the caller can take the first one whose repos match the PR.
    """
    by_workspace: dict[str, list[dict]] = {}
    for agent in (export.get("raw") or {}).get("agents") or []:
        record = (agent or {}).get("record") or {}
        workspace_id = record.get("workspaceId")
        if workspace_id and record.get("id") and not record.get("archivedAt") and not record.get("internal"):
            by_workspace.setdefault(workspace_id, []).append(record)
    table: dict[str, list[dict]] = {}
    for workspace in export.get("workspaces") or []:
        agents = by_workspace.get(workspace.get("object_id"))
        if not agents:
            continue
        agent = max(agents, key=lambda a: a.get("updatedAt") or "")
        entry = {
            "workspace_id": workspace.get("object_id"),
            "workspace": workspace.get("description"),
            "repos": workspace.get("repos") or [],
            "agent_id": agent.get("id"),
            "agent_title": agent.get("title"),
            "last_activity_at": agent.get("updatedAt"),
        }
        branches = {workspace.get("current_branch"), *(workspace.get("extra_branches") or {}).values()}
        for branch in sorted(b for b in branches if b):
            table.setdefault(branch, []).append(entry)
    for entries in table.values():
        entries.sort(key=lambda e: e["last_activity_at"] or "", reverse=True)
    return table


# A base branch name safe to put in a prompt: git's ref characters, no leading dash.
_BASE_RE = re.compile(r"^[A-Za-z0-9._/][A-Za-z0-9._/-]*$")


def checkout_dir(export: dict, workspace_id: str, branch: str, repo: str) -> str | None:
    """The laptop directory of the checkout in ``workspace_id`` that is on ``branch``.

    A workspace's primary checkout and each nested ``.external_worktrees`` checkout
    can be on the PR's branch; the one whose GitHub remote is the PR's repo wins, then
    any on the branch (a checkout with no known remote). None when the workspace is
    not in the export or none of its checkouts is on the branch.
    """
    repo = repo.lower()
    for workspace in export.get("workspaces") or []:
        if workspace.get("object_id") != workspace_id:
            continue
        record = (workspace.get("source") or {}).get("record") or {}
        candidates = [(workspace.get("current_branch"), (record.get("gitRuntime") or {}).get("remoteUrl"),
                       workspace.get("environment_id"))]
        for checkout in (workspace.get("source") or {}).get("nested_checkouts") or []:
            status = checkout.get("status") or {}
            candidates.append((status.get("currentBranch"), status.get("remoteUrl"), checkout.get("path")))
        on_branch = [(paseo_relay.github_repo(url), path) for b, url, path in candidates if b == branch and path]
        for found, path in on_branch:
            if found and found.lower() == repo:
                return path
        for found, path in on_branch:
            if not found:
                return path
        return None
    return None


def rechecked(export: dict, workspace_id: str, act: Callable[[dict], dict]) -> dict:
    """``export`` with ``workspace_id``'s checkouts re-read on the laptop.

    Paseo's daemon remembers a checkout's git status from the first time anyone asked
    and re-reads only checkouts a Paseo window watches, so a nested checkout read while
    a new workspace was still setting it up stays on its old branch for good. This asks
    the daemon to re-read each checkout of the workspace (``recheck``, which changes
    nothing in them) and folds the answers in. A workspace missing from the export
    comes back unchanged, unasked. Clears the shared cache, since the daemon now
    answers differently.
    """
    for i, workspace in enumerate(export.get("workspaces") or []):
        if workspace.get("object_id") != workspace_id:
            continue
        source = workspace.get("source") or {}
        nested = source.get("nested_checkouts") or []
        primary = workspace.get("environment_id")
        cwds = [c for c in [primary, *(n.get("path") for n in nested)] if c]
        statuses = act({"op": "recheck", "cwds": cwds}).get("statuses") or {}
        paseo_relay.invalidate_cache()
        fresh = dict(workspace)
        status = statuses.get(primary) or {}
        if status.get("isGit") and not status.get("error"):
            fresh["current_branch"] = status.get("currentBranch")
        fresh["source"] = {**source, "nested_checkouts": [
            {**n, "status": statuses[n.get("path")]}
            if (statuses.get(n.get("path")) or {}).get("isGit") and not statuses[n.get("path")].get("error") else n
            for n in nested
        ]}
        workspaces = list(export["workspaces"])
        workspaces[i] = fresh
        return {**export, "workspaces": workspaces}
    return export


def workspace_root(export: dict, workspace_id: str) -> str | None:
    """The laptop directory of ``workspace_id``'s primary checkout; None when the
    workspace is not in the export."""
    for workspace in export.get("workspaces") or []:
        if workspace.get("object_id") == workspace_id:
            return workspace.get("environment_id") or None
    return None


def agent_options() -> dict:
    """What the start-an-agent picker offers, and the settings picked last time."""
    return {**paseo_relay.agent_options(), "choice": paseo_relay.load_choice(choice_path())}


def start_conflict_fix(workspace_id: str, repo: str, number: int, head: str, base: str,
                       settings: dict | None = None, act: Callable[[dict], dict] | None = None) -> dict:
    """Start a Claude agent in the PR's Paseo workspace that merges ``origin/<base>`` in.

    The agent runs in the checkout on the PR's branch, seeded with
    ``/rebase-merge origin/<base>``, with the picked model / effort / permission
    ``settings`` (each one missing gets Paseo's default). With no checkout on the branch
    in the snapshot, the workspace's checkouts are re-read on the laptop first (see
    :func:`rechecked`). When Paseo still reports none -- the branch is in a git worktree
    of the workspace that Paseo does not list -- the agent runs in the workspace's
    primary checkout, seeded with ``/rebase-merge <head> onto origin/<base>``, and finds
    the branch itself; nothing switches a checkout's branch for it. Raises
    :class:`paseo_relay.RelayError` (with a reason fit to show) when a branch name is
    malformed, the workspace can't be found or the laptop doesn't answer. Clears the
    shared cache so the next poll shows the agent working.
    """
    for name in (base, head):
        if not _BASE_RE.match(name or ""):
            raise paseo_relay.RelayError(f"not a branch name: {name!r}")
    export = paseo_relay.cached()
    if export is None:
        raise paseo_relay.RelayError("Paseo hasn't answered yet, so the workspace isn't known")
    if workspace_root(export, workspace_id) is None:
        raise paseo_relay.RelayError("that Paseo workspace isn't on the laptop any more")
    act = act or paseo_relay.run_action
    cwd = checkout_dir(export, workspace_id, head, repo)
    if cwd is None:
        # The laptop's daemon can answer with a branch it read long ago; ask again first.
        export = rechecked(export, workspace_id, act)
        cwd = checkout_dir(export, workspace_id, head, repo)
    prompt = f"/rebase-merge origin/{base}"
    if cwd is None:
        # The branch lives somewhere Paseo doesn't list (a worktree the workspace's agent
        # made): name it, and let the agent find it from the workspace's own checkout.
        cwd = workspace_root(export, workspace_id)
        prompt = f"/rebase-merge {head} onto origin/{base}"
    result = act({
        "op": "agent",
        "workspaceId": workspace_id,
        "cwd": cwd,
        "title": f"Fix conflicts: {repo}#{number}",
        "prompt": prompt,
        "provider": "claude",
        "labels": {"source": "pr-review"},
        **paseo_relay.clean_choice(settings),
    })
    paseo_relay.invalidate_cache()
    return {"agent_id": result.get("agentId"), "server_id": result.get("serverId"), "cwd": cwd}


def start_conflict_fix_in_new_workspace(repo: str, number: int, head: str, base: str,
                                        settings: dict | None = None,
                                        act: Callable[..., dict] | None = None) -> dict:
    """Make a new Paseo workspace for the PR and start the conflict-fixing agent there.

    For a PR no workspace is on yet. The workspace is made the way work-list's Start
    in Paseo makes one (:func:`paseo_relay.workspace_start_for_pr`): in the tracked mngr
    project, with an mngr PR checked out as itself and a template PR as a new mngr branch
    named after its branch, whose nested template checkout then lands on the PR. The
    agent -- seeded with ``/rebase-merge origin/<base>`` -- runs in the checkout of the
    PR's own repo. Raises :class:`paseo_relay.RelayError` (with a reason fit to show)
    when the laptop has no mngr project, the PR's branch is unknown, or the laptop
    doesn't answer.
    """
    if not _BASE_RE.match(base or ""):
        raise paseo_relay.RelayError(f"not a branch name: {base!r}")
    export = paseo_relay.cached()
    if export is None:
        raise paseo_relay.RelayError("Paseo hasn't answered yet, so its projects aren't known")
    project = paseo_relay.tracked_project(export)
    if project is None or not project["root"]:
        raise paseo_relay.RelayError("Paseo has no mngr project to make a workspace in")
    start = paseo_relay.workspace_start_for_pr(repo, number, head)
    if start is None:
        raise paseo_relay.RelayError(f"{repo}#{number}'s branch isn't known, so a workspace can't be made for it")
    nested = start.pop("nested", None)
    request = {
        "op": "start",
        "projectId": project["id"],
        "path": project["root"],
        "title": f"Fix conflicts: {repo}#{number}",
        **start,
        **({"agentNested": nested} if nested else {}),
        "prompt": f"/rebase-merge origin/{base}",
        "provider": "claude",
        "labels": {"source": "pr-review"},
        **paseo_relay.clean_choice(settings),
    }
    try:
        # Waiting for a nested checkout to be set up can take a couple of minutes.
        result = (act or paseo_relay.run_action)(request, timeout=300 if nested else paseo_relay.ACTION_TIMEOUT_SECONDS)
    finally:
        paseo_relay.invalidate_cache()
    return {
        "agent_id": result.get("agentId"),
        "server_id": result.get("serverId"),
        "workspace_id": result.get("workspaceId"),
        "cwd": result.get("agentCwd") or result.get("workspaceDirectory"),
    }


def comment_review_prompt(prs: list[dict]) -> str:
    """The first message of an agent asked to work through review comments on ``prs``."""
    urls = [f"https://github.com/{p['repo']}/pull/{p['number']}" for p in prs]
    listed = urls[0] if len(urls) == 1 else ", ".join(urls[:-1]) + " and " + urls[-1]
    return f"Can you review my comments on {listed}?"


def start_comment_review(workspace_id: str, prs: list[dict], settings: dict | None = None,
                         act: Callable[[dict], dict] | None = None) -> dict:
    """Start a Claude agent in a Paseo workspace that works through the review comments on ``prs``.

    ``prs`` are ``{repo, number, head}``, the workspace's PRs with unresolved comments.
    The agent runs in the checkout on the first PR's branch (re-read on the laptop first
    when the snapshot has none, as :func:`start_conflict_fix` does), else in the
    workspace's own directory, from where it can reach the others. Raises
    :class:`paseo_relay.RelayError` (with a reason fit to show) when the workspace isn't
    known or the laptop doesn't answer.
    """
    if not prs:
        raise paseo_relay.RelayError("no PRs with comments to review")
    export = paseo_relay.cached()
    if export is None:
        raise paseo_relay.RelayError("Paseo hasn't answered yet, so the workspace isn't known")
    workspace = next((w for w in export.get("workspaces") or [] if w.get("object_id") == workspace_id), None)
    if workspace is None:
        raise paseo_relay.RelayError("that Paseo workspace isn't on the laptop any more")
    act = act or paseo_relay.run_action
    first = prs[0]
    cwd = checkout_dir(export, workspace_id, first.get("head") or "", first["repo"])
    if cwd is None and first.get("head"):
        export = rechecked(export, workspace_id, act)
        cwd = checkout_dir(export, workspace_id, first["head"], first["repo"])
    cwd = cwd or workspace.get("environment_id")
    if not cwd:
        raise paseo_relay.RelayError("that Paseo workspace has no directory to start an agent in")
    result = act({
        "op": "agent",
        "workspaceId": workspace_id,
        "cwd": cwd,
        "title": "Address comments: " + ", ".join(f"#{p['number']}" for p in prs),
        "prompt": comment_review_prompt(prs),
        "provider": "claude",
        "labels": {"source": "pr-review"},
        **paseo_relay.clean_choice(settings),
    })
    paseo_relay.invalidate_cache()
    return {"agent_id": result.get("agentId"), "server_id": result.get("serverId"), "cwd": cwd}


def snapshot(fetch: paseo_relay.Runner | None = None, now: float | None = None) -> dict:
    """What the dashboard needs: working branches, and whether to believe them.

    ``known`` is false when there is no export at all; ``stale`` when the newest
    one is older than :data:`MAX_AGE_SECONDS`. The branches are returned either
    way (so the record stays inspectable), but only a known, fresh snapshot
    supports the claim that an agent is working *now*. ``relay_ok`` and
    ``relay_error`` report the shared fetcher's most recent attempt.
    """
    now = time.time() if now is None else now
    export, result = latest(fetch, now)
    relay = {"relay_ok": result["ok"], "relay_error": result["error"]}
    if export is None:
        return {
            **relay,
            "known": False,
            "stale": True,
            "exported_at": None,
            "age_seconds": None,
            "branches": {},
            "server_id": None,
            "open_targets": {},
            "can_make_workspaces": False,
        }
    age = paseo_relay.age_seconds(export, now)
    return {
        **relay,
        "known": True,
        "stale": age is None or age > MAX_AGE_SECONDS,
        "exported_at": export.get("exported_at"),
        "age_seconds": age,
        "branches": working_branches(export),
        # Which workspace a branch lives in changes slowly, so "Open in Paseo"
        # still uses these when the snapshot is too stale to say who is running.
        "server_id": export.get("server_id"),
        "open_targets": open_targets(export),
        # Whether a new workspace can be made for a PR no workspace is on yet.
        "can_make_workspaces": paseo_relay.tracked_project(export) is not None,
    }
