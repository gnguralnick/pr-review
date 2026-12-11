"use strict";

// All fetches are RELATIVE (no leading slash) so they resolve under the
// /service/pr-review/ proxy prefix.
async function api(path) {
  const res = await fetch(path);
  const data = await res.json().catch(() => ({ error: "bad response" }));
  if (!res.ok || data.error) throw new Error(data.error || ("HTTP " + res.status));
  return data;
}

// POST helper for write actions (JSON body).
async function api2(path, payload) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json().catch(() => ({ error: "bad response" }));
  if (!res.ok || data.error) throw new Error(data.error || ("HTTP " + res.status));
  return data;
}

// ---------- small helpers ----------
const COLOR = {
  passing: "ok", pending: "warn", failing: "danger", none: "idle",
  approved: "ok", commented: "warn", "changes requested": "danger",
};
const REVLABEL = { none: "no reviews", commented: "commented", approved: "approved", "changes requested": "changes req" };

function esc(s) { return (s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
function attr(s) { return esc(s).replace(/"/g, "&quot;"); }

function relTime(iso) {
  if (!iso) return "";
  const then = new Date(iso).getTime();
  const secs = Math.max(1, Math.round((Date.now() - then) / 1000));
  const mins = Math.round(secs / 60), hrs = Math.round(mins / 60), days = Math.round(hrs / 24);
  if (secs < 90) return "just now";
  if (mins < 90) return mins + "m";
  if (hrs < 36) return hrs + "h";
  if (days < 30) return days + "d";
  return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function spineColor(s) {
  if (!s) return "gray";
  if (s.has_conflicts || s.ci?.verdict === "failing" || s.review_decision === "changes requested") return "red";
  if (s.ci?.verdict === "pending") return "amber";
  if (s.state === "draft") return "gray";
  return "green";
}

const EXT_LANG = {
  py: "python", js: "javascript", jsx: "javascript", ts: "typescript", tsx: "typescript",
  mjs: "javascript", cjs: "javascript", mts: "typescript", cts: "typescript",
  json: "json", md: "markdown", html: "html", css: "css", scss: "scss", sh: "shell",
  bash: "shell", yml: "yaml", yaml: "yaml", toml: "ini", ini: "ini", cfg: "ini",
  c: "c", h: "cpp", cc: "cpp", cpp: "cpp", hpp: "cpp", cxx: "cpp", rs: "rust",
  go: "go", java: "java", rb: "ruby", php: "php", sql: "sql", xml: "xml", txt: "plaintext",
};
function langFor(path) {
  const ext = (path.split(".").pop() || "").toLowerCase();
  return EXT_LANG[ext] || "plaintext";
}

// ---------- concurrency pool ----------
async function pool(items, limit, worker) {
  const queue = items.slice();
  const runners = Array.from({ length: Math.min(limit, queue.length) }, async () => {
    while (queue.length) {
      const item = queue.shift();
      try { await worker(item); } catch (_e) { /* leave row un-enriched */ }
    }
  });
  await Promise.all(runners);
}

// ===================================================================
// LIST VIEW
// ===================================================================
let LIST_DATA = null;
let STATUS_CACHE = {};   // "repo#num" -> status object
let KNOWN_REPOS = [];    // repos seen across all buckets, for the "add a PR" picker
// PRs pulled in only to complete a stack -- the ones a listed PR merges into
// that the dashboard would not otherwise show (someone else's work, usually).
// They render as context inside a stack and are never counted as your own.
let STACK_CONTEXT = {};  // "repo#num" -> row
let WALKED_BASES = new Set();   // "repo#branch" already looked up, found or not

// ---- view state ----
// filter/group/sort persist across reloads; search resets each load.
const PREFS_KEY = "prr.view";
function loadPrefs() {
  const defaults = { filter: "all", group: "grouped", sort: "updated" };
  try {
    const saved = { ...defaults, ...JSON.parse(localStorage.getItem(PREFS_KEY) || "{}") };
    // "repo" is the retired by-repository grouping; it now means the pairs view.
    if (saved.group === "repo") saved.group = "grouped";
    return saved;
  } catch (_e) { return defaults; }
}
const _prefs = loadPrefs();
let CURRENT_FILTER = _prefs.filter;   // all | attention | ready | draft
let CURRENT_GROUP = _prefs.group;     // grouped | none
let CURRENT_SORT = _prefs.sort;       // updated | newest | oldest | active | attention
let SEARCH = "";
const COLLAPSED = new Set();          // collapsed pair groups (in-memory)
// Which page sections you have folded or opened, by section key; a section you
// never touched keeps its default (see SECTIONS). Remembered between visits.
const OPEN_SECTIONS = (_prefs.openSections && typeof _prefs.openSections === "object") ? { ..._prefs.openSections } : {};
// Your own "code reviewed" / "tested" marks and the commits you opened each PR
// at, keyed "repo#num" -- see markState.
let MARKS = {};
// The laptop's Paseo snapshot of which branches have an agent running, polled
// from api/paseo (see loadPaseo). Null until the first answer.
let PASEO = null;

function savePrefs() {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify({
      filter: CURRENT_FILTER, group: CURRENT_GROUP, sort: CURRENT_SORT, openSections: OPEN_SECTIONS,
    }));
  } catch (_e) { /* storage unavailable -- choices just won't persist */ }
}

function keyFor(repo, num) { return repo + "#" + num; }

// The borrowed row for a PR, if it is genuinely borrowed. The walk pulls a PR in
// precisely because nothing on the dashboard listed it; once something does --
// you tracked it, or an undone close put it back -- it is one of your own rows,
// so it must not be drawn a second time inside the stack resting on it, nor
// tagged as somebody else's work. Left in STACK_CONTEXT rather than deleted, so
// dropping it from your list makes it context again without a refresh.
function borrowedRow(repo, number) {
  const row = STACK_CONTEXT[keyFor(repo, number)];
  return row && !findPR(repo, number) ? row : null;
}

// ---- load progress ----
// The dashboard arrives in stages -- the list of PRs, then each PR's status,
// then the walk down the stacks -- and the later ones take the longest. The
// strip names the stage in progress and counts it off, so waiting is legible
// rather than a page that looks half-finished.
let LOADING = null;   // {label, done, total} while working, null when idle

// True while boot's per-PR status pass is running. That pass ends by walking the
// stacks itself, re-reading the grouping preference as it does, so a walk asked
// for by the group toggle in the meantime is redundant -- and worse than
// redundant: its stage would take turns with the status stage on the one strip,
// rebuilding the strip's markup on every tick and restarting the spinner with it.
let STATUS_PASS_RUNNING = false;

// True from a load's first statement to its last. A load runs for about a
// minute, so the Refresh click that lands in the middle of one is the ordinary
// case -- and a second load alongside the first would be running against all of
// the state above and below it: it resets the stack walk's bookkeeping, so the
// bases the first one already paid GitHub for are unclaimed and asked again; it
// clears STATUS_PASS_RUNNING out from under a status pass that is still going;
// and it leaves that pass and the first load's stack walk taking turns on the
// one strip, which rebuilds -- restarting the spinner, re-announcing itself --
// on every tick. It would also put a second round of four-calls-per-PR against
// the rate limit the pool is capped for. So one at a time.
let BOOT_RUNNING = false;

function setLoading(label, done = 0, total = 0) {
  LOADING = label ? { label, done, total } : null;
  renderLoading();
}

// Take the strip down, but only if it is still showing ``label``. Stages can
// overlap -- the stack walk can be running while statuses are still arriving --
// and the one that finishes first must not clear the strip out from under the
// one still working.
function clearLoadingIfStage(label) {
  if (LOADING && LOADING.label === label) setLoading(null);
}

// The strip is patched in place rather than rebuilt: the counted stage ticks
// once per PR, and replacing the markup each time would restart the spinner's
// and the sweep's CSS animations (leaving a "spinner" frozen at its start angle
// for the whole minute you are waiting) and re-announce the whole live region to
// a screen reader on every tick. Only a change of stage rebuilds it.
//
// What the live region announces is therefore the stage, once per stage. The
// tally is hidden from it: a polite region fires on *any* mutation inside it, so
// a counter ticking once per PR would be read out a few dozen times a minute and
// bury the one sentence worth hearing.
function renderLoading() {
  const el = document.getElementById("loadbar");
  if (!el) return;
  // Clearing the stage too, so the next stage rebuilds rather than trying to
  // patch markup that is no longer there.
  if (!LOADING) { el.classList.add("hidden"); el.innerHTML = ""; delete el.dataset.stage; return; }
  el.classList.remove("hidden");
  // With a known total the bar fills; without one it sweeps, which is honest
  // about not knowing how much is left.
  const known = LOADING.total > 0;
  if (el.dataset.stage !== LOADING.label) {
    el.dataset.stage = LOADING.label;
    el.innerHTML = `
      <span class="spin" aria-hidden="true"></span>
      <span class="loadlabel">${esc(LOADING.label)}</span>
      <span class="loadcount" aria-hidden="true"></span>
      <span class="loadtrack"><span class="loadfill"></span></span>`;
  }
  // The tally and the fill are the only things that move within a stage.
  const count = el.querySelector(".loadcount");
  const fill = el.querySelector(".loadfill");
  count.textContent = known ? `${LOADING.done}/${LOADING.total}` : "";
  count.classList.toggle("hidden", !known);
  fill.classList.toggle("sweep", !known);
  // A known total fills proportionally; without one the width belongs to the
  // ``sweep`` rule, and an inline width set here would beat it and stretch the
  // sweeping segment across the whole track.
  fill.style.width = known ? Math.round((100 * LOADING.done) / LOADING.total) + "%" : "";
}

// ---- where a PR stands with its reviewer ----
// A PR is only really in front of a reviewer once its link has been posted in
// the review channel; being open is not the same thing. That gives three states
// worth naming, and the badge, the filter, and the top section all read them
// from here rather than each re-deriving them.

// The share, wherever it arrived: a tracked row carries it before its status has
// been fetched, an enriched row carries it on the status. Same fact either way.
function shareFor(pr) {
  return STATUS_CACHE[keyFor(pr.repo, pr.number)]?.slack_share || pr.slack_share || null;
}

// Has anyone actually reviewed it? The reviewer named in the app's settings may
// review by commenting, so their informal LGTM counts alongside GitHub's own decision -- it is a review GitHub's
// reviewDecision field never sees.
function reviewedYet(st) {
  return !!(st && (st.reviewer_lgtm || (st.review_decision && st.review_decision !== "none")));
}

// Sent out, nothing back yet -- the reviewer's move.
function awaitingReview(pr) {
  return !!shareFor(pr) && !reviewedYet(STATUS_CACHE[keyFor(pr.repo, pr.number)]);
}

// Finished but never sent -- your move, and the one thing on this page nobody
// else can unblock. Three deliberate exclusions: a draft (not finished, and its
// own tag already says so), a PR already reviewed (someone found it anyway, so
// nagging about the post is noise), and anything at all when Slack could not be
// reached -- "we did not ask" must never render as "you did not send it".
function awaitingSend(pr) {
  const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
  if (!st || !st.slack_known || !pr.is_mine) return false;
  if (borrowedRow(pr.repo, pr.number)) return false;  // context, not your queue
  return !shareFor(pr) && st.state !== "draft" && !reviewedYet(st);
}

// ---- a coding agent working on the PR's branch ----
// Paseo (on the laptop) records each workspace's checked-out branches and whether
// any of its agents is mid-run; a PR whose head branch one of those is running
// on is being changed right now. A snapshot too old to describe the present (the
// laptop asleep, the relay down) is not trusted at all -- a "running" agent from an hour ago says
// nothing about now -- so nothing lifts rather than the wrong things lifting.
function agentWork(pr) {
  if (!PASEO || !PASEO.known || PASEO.stale) return null;
  const head = STATUS_CACHE[keyFor(pr.repo, pr.number)]?.head || pr.status?.head;
  return (head && PASEO.branches[head]) || null;
}

// The Paseo agent "Open in Paseo" lands on for a PR: the most recently active
// agent in a Paseo workspace checked out on the PR's head branch (Paseo Desktop
// only deep-links to agents, not to bare workspaces). A workspace that records
// its repos must include the PR's repo, so a same-named branch elsewhere never
// matches (GitHub names are case-insensitive, so neither is the match). Staleness
// does not matter here -- which workspace a branch lives in barely moves -- so an
// old snapshot still opens. The detail page's PR carries its branch as ``head``
// itself, so a PR opened before (or without) a status row still finds it.
function paseoTarget(pr) {
  if (!PASEO || !PASEO.server_id || !PASEO.open_targets) return null;
  const head = STATUS_CACHE[keyFor(pr.repo, pr.number)]?.head || pr.status?.head
    || (typeof pr.head === "string" ? pr.head : null);
  const entries = (head && PASEO.open_targets[head]) || [];
  const repo = (pr.repo || "").toLowerCase();
  return entries.find(e => !e.repos.length || e.repos.some(r => r.toLowerCase() === repo)) || null;
}

function paseoLink(target) {
  return `paseo://h/${encodeURIComponent(PASEO.server_id)}/agent/${encodeURIComponent(target.agent_id)}`;
}

// Handed off through a hidden frame rather than window.open: the Minds app turns
// window.open into a new (here forever blank) window before the OS takes the
// paseo:// link, while a frame navigation to a scheme the browser can't render
// goes straight to the OS and leaves this page where it is.
function launchPaseoLink(url) {
  let frame = document.getElementById("paseoLauncher");
  if (!frame) {
    frame = document.createElement("iframe");
    frame.id = "paseoLauncher";
    frame.hidden = true;
    document.body.appendChild(frame);
  }
  frame.src = url;
}

function openInPaseo(pr) {
  const target = paseoTarget(pr);
  if (!target) return;
  launchPaseoLink(paseoLink(target));
  flashNote(`Opening ${target.workspace || "workspace"} in Paseo`);
}

function paseoUnavailableReason(pr) {
  if (!PASEO) return "Paseo hasn't been checked yet";
  if (!PASEO.server_id) return "Paseo's link ID isn't known yet -- the laptop hasn't answered over the relay";
  return "No Paseo workspace is on this PR's branch";
}

// The Open in Paseo control for a PR: where it lands, and its tooltip -- the agent
// and workspace it opens, or why it can't. The tooltip alone tells two states
// apart (a reason never reads like a destination), which is what lets the poll
// decide whether the detail header needs redrawing.
function paseoAction(pr) {
  const target = paseoTarget(pr);
  const title = target
    ? `Open "${target.agent_title || target.agent_id}" in ${target.workspace || "its workspace"}`
    : paseoUnavailableReason(pr);
  return { target, title };
}

// ---- which model, effort and permissions a Paseo agent starts with ----
// The choices come from the laptop (cached on the server, so they still fill
// while it sleeps), along with the settings picked last time, which the server
// saves on every start. Loaded once at boot and again each time the picker opens.
let AGENT_OPTIONS = null;
async function loadAgentOptions() {
  try { AGENT_OPTIONS = await api("api/paseo/agent-options"); } catch (_e) { /* keep the last answer */ }
  return AGENT_OPTIONS;
}

function agentModelFor(opts, id) {
  return opts.models.find(m => m.id === id) || opts.models.find(m => m.is_default) || opts.models[0];
}

function agentOptionTags(items, selected) {
  return items.map(i => `<option value="${attr(i.id)}"${i.id === selected ? " selected" : ""}${i.description ? ` title="${attr(i.description)}"` : ""}>${esc(i.label)}</option>`).join("");
}

// Effort levels belong to a model, so the list follows the model picked. The
// level already chosen is kept when the new model has it.
function fillAgentEffort(ov, opts, wanted) {
  const model = agentModelFor(opts, ov.querySelector('[data-setting="model"]').value);
  const effort = ov.querySelector('[data-setting="thinkingOptionId"]');
  const levels = model.thinking || [];
  const pick = levels.some(t => t.id === wanted) ? wanted : model.default_thinking;
  effort.innerHTML = agentOptionTags(levels, pick);
  effort.disabled = !levels.length;
}

function agentSettingsHTML(opts) {
  if (!opts || !opts.models.length) {
    return `<div class="modal-body agent-settings-note">Paseo's model list isn't available (the laptop hasn't answered), so the agent starts with Paseo's defaults.</div>`;
  }
  const choice = opts.choice || {};
  const model = agentModelFor(opts, choice.model);
  const mode = opts.modes.some(m => m.id === choice.modeId) ? choice.modeId
    : (opts.modes.find(m => m.id === "default") || opts.modes[0] || {}).id;
  return `<div class="agent-settings">
    <label class="modal-field">Model<select data-setting="model">${agentOptionTags(opts.models, model.id)}</select></label>
    <label class="modal-field">Effort<select data-setting="thinkingOptionId"></select></label>
    <label class="modal-field">Permissions<select data-setting="modeId">${agentOptionTags(opts.modes, mode)}</select></label>
  </div>`;
}

// Ask which model, effort and permissions to start an agent with. Resolves to the
// settings ({} when the laptop's choices aren't known), or null if cancelled.
// ``leadHTML`` goes above the settings; any ``[data-field]`` inputs in it come
// back under ``fields`` (``{settings, fields}`` then, rather than bare settings).
async function agentSettingsDialog({ title, message, confirmLabel, leadHTML }) {
  const opts = await loadAgentOptions();
  const known = !!(opts && opts.models.length);
  return confirmDialog({
    title, message, confirmLabel,
    extraHTML: (leadHTML || "") + agentSettingsHTML(opts),
    onOpen: ov => {
      if (!known) return;
      const model = ov.querySelector('[data-setting="model"]');
      fillAgentEffort(ov, opts, (opts.choice || {}).thinkingOptionId);
      model.addEventListener("change", () => fillAgentEffort(ov, opts, ov.querySelector('[data-setting="thinkingOptionId"]').value));
    },
    collect: ov => {
      const out = {};
      ov.querySelectorAll("[data-setting]").forEach(el => { if (!el.disabled && el.value) out[el.dataset.setting] = el.value; });
      if (!leadHTML) return out;
      const fields = {};
      ov.querySelectorAll("[data-field]").forEach(el => { fields[el.dataset.field] = el.value.trim(); });
      return { settings: out, fields };
    },
  });
}

// The Fix conflicts in Paseo control: only for a PR with merge conflicts. It
// starts a Claude agent seeded with "/rebase-merge origin/<base>" -- in the Paseo
// workspace already on the PR's branch, or, when none is, in a new workspace
// checked out on the PR in its repo's Paseo project (as the work list starts
// one). ``st`` is wherever the PR's status lives (the status row on the list, the
// PR itself on the detail page). ``target`` is the existing workspace, or
// ``{create: true}`` for a new one; null when it can't start. Null overall when
// the PR has no conflicts.
function conflictFixAction(pr, st) {
  if (!st || !st.has_conflicts) return null;
  const existing = paseoTarget(pr);
  const base = st.base || pr.base;
  const prompt = base ? `/rebase-merge origin/${base}` : null;
  const canCreate = !existing && !!(PASEO && PASEO.server_id && PASEO.can_make_workspaces);
  const target = existing || (canCreate ? { create: true } : null);
  const title = !prompt ? "This PR's base branch isn't known yet"
    : existing ? `Start an agent in ${existing.workspace || "its workspace"} running ${prompt}`
    : canCreate ? `Make a new Paseo workspace for this PR and start an agent there running ${prompt}`
    : !PASEO || !PASEO.server_id ? paseoUnavailableReason(pr)
    : "No Paseo workspace is on this PR's branch, and Paseo has no mngr project to make one in";
  return { target: prompt ? target : null, title, base };
}

// The base a conflict fix should merge in: the PR's own, or -- once that branch has
// itself been merged (a stacked PR whose parent landed) -- the default branch.
// Falls back to the PR's base when GitHub can't be asked.
async function conflictFixBase(repo, base) {
  try {
    return await api(`api/fix-base?${new URLSearchParams({ repo, base })}`);
  } catch (_e) {
    return { base, suggested: base, merged_pr: null, default_branch: null };
  }
}

function conflictFixBaseHTML(choice) {
  const merged = choice.merged_pr;
  const note = merged
    ? `<div class="modal-note"><code>${esc(choice.base)}</code> was already merged (#${merged.number}${merged.into ? ` into <code>${esc(merged.into)}</code>` : ""}), so this merges in <code>${esc(choice.suggested)}</code> instead.</div>`
    : "";
  return `<label class="modal-field">Merge in
      <input class="modal-input" data-field="base" value="${attr("origin/" + choice.suggested)}" spellcheck="false" autocomplete="off" />
    </label>${note}`;
}

async function actionFixConflicts(pr, st) {
  const fix = conflictFixAction(pr, st);
  if (!fix || !fix.target) return;
  const head = st.head || pr.head;
  const create = !!fix.target.create;
  const choice = await conflictFixBase(pr.repo, fix.base);
  const picked = await agentSettingsDialog({
    title: `Fix conflicts in #${pr.number}?`,
    message: create
      ? `No Paseo workspace is on this PR's branch yet. Makes a <b>new Paseo workspace</b> for it (as the work list does), then starts an agent there running <code>/rebase-merge</code> with the branch below.`
      : `Starts an agent in <b>${esc(fix.target.workspace || "its Paseo workspace")}</b> running <code>/rebase-merge</code> with the branch below.`,
    confirmLabel: create ? "Create workspace and start" : "Start agent",
    leadHTML: conflictFixBaseHTML(choice),
  });
  if (!picked) return;
  const base = picked.fields.base.replace(/^origin\//, "");
  if (!base) { flashNote("Pick a branch to merge in."); return; }
  if (create) flashNote("Making a Paseo workspace for this PR… (this can take a couple of minutes)");
  try {
    const started = await api2("api/paseo/fix-conflicts", {
      workspace_id: create ? "" : fix.target.workspace_id, repo: pr.repo, number: pr.number, head, base,
      settings: picked.settings,
    });
    const where = create ? "a new workspace" : (fix.target.workspace || "its workspace");
    if (started.agent_id && started.server_id) {
      const url = `paseo://h/${encodeURIComponent(started.server_id)}/agent/${encodeURIComponent(started.agent_id)}`;
      flashAction(`Started an agent in ${where} to fix the conflicts`, "Open in Paseo", () => launchPaseoLink(url));
    } else {
      flashNote(`Started an agent in ${where} to fix the conflicts`);
    }
    loadPaseo();
  } catch (e) {
    flashNote(e.message);
  }
}

// Address comments: an agent in the PR's Paseo workspace asked to review the comments on
// every PR there with unresolved threads -- this one, and any other the dashboard knows
// whose branch is in the same workspace. Null when this PR has none unresolved.
function commentReviewAction(pr, st) {
  if (!st || !(st.unresolved > 0)) return null;
  const target = paseoTarget(pr);
  if (!target) return { target: null, prs: [], title: paseoUnavailableReason(pr) };
  const prs = [{ repo: pr.repo, number: pr.number, head: st.head || pr.head }];
  for (const [key, other] of Object.entries(STATUS_CACHE)) {
    if (!(other && other.unresolved > 0) || key === keyFor(pr.repo, pr.number)) continue;
    const [repo, num] = [key.slice(0, key.lastIndexOf("#")), +key.slice(key.lastIndexOf("#") + 1)];
    if (other.merged_at) continue;
    const t = paseoTarget({ repo, number: num });
    if (t && t.workspace_id === target.workspace_id) prs.push({ repo, number: num, head: other.head });
  }
  const names = prs.map(p => `#${p.number}`).join(", ");
  return { target, prs, title: `Start an agent in ${target.workspace || "its workspace"} to review your comments on ${names}` };
}

async function actionAddressComments(pr, st) {
  const job = commentReviewAction(pr, st);
  if (!job || !job.target) return;
  const where = job.target.workspace || "its Paseo workspace";
  const list = job.prs.map(p => `<li>${esc(p.repo)}#${p.number}${p.number === pr.number && p.repo === pr.repo ? "" : " (same workspace)"}</li>`).join("");
  const picked = await agentSettingsDialog({
    title: "Address comments in Paseo?",
    message: `Starts an agent in <b>${esc(where)}</b> asked to review your comments on:<ul>${list}</ul>`,
    confirmLabel: "Start agent",
  });
  if (!picked) return;
  try {
    const started = await api2("api/paseo/address-comments", {
      workspace_id: job.target.workspace_id, prs: job.prs, settings: picked.settings,
    });
    if (started.agent_id && started.server_id) {
      const url = `paseo://h/${encodeURIComponent(started.server_id)}/agent/${encodeURIComponent(started.agent_id)}`;
      flashAction(`Started an agent in ${where} to address the comments`, "Open in Paseo", () => launchPaseoLink(url));
    } else {
      flashNote(`Started an agent in ${where} to address the comments`);
    }
    loadPaseo();
  } catch (e) {
    flashNote(e.message);
  }
}

function agentTagHTML(pr) {
  const work = agentWork(pr);
  if (!work) return "";
  const lines = work.map(ws => {
    const agents = ws.agents.map(a => "  - " + (a.title || a.id) + (a.last_activity_at ? ` (active ${relTime(a.last_activity_at)} ago)` : ""));
    return `${ws.workspace || ws.workspace_id}\n${agents.join("\n")}`;
  });
  const title = "An agent is running on this branch in Paseo:\n\n" + lines.join("\n\n");
  return `<span class="tag agent-working" title="${attr(title)}"><span class="dot pulse"></span>Agent working</span>`;
}

// The badge for either state. Shared and unreviewed reads as "awaiting review";
// once reviewed the wait is over and it steps back to the plain record of the
// post, since the review signal beside it is the live state from then on.
function shareTagHTML(pr) {
  const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
  const share = shareFor(pr);
  if (!share) {
    if (!awaitingSend(pr)) return "";
    const title = "Not posted in the review channel yet -- nobody has been asked to look at it.";
    return `<span class="tag not-sent" title="${attr(title)}">Not sent</span>`;
  }
  const when = relTime(share.posted_at);
  const reviewed = reviewedYet(st);
  const label = reviewed ? "Shared" : "Awaiting review";
  const lead = reviewed
    ? `Shared in #${share.channel}${when ? " " + when + " ago" : ""}.`
    : `Shared in #${share.channel}${when ? " " + when + " ago" : ""} -- waiting on review.`;
  const title = lead + "\nClick to open the message in Slack.\n\n" + (share.text || "");
  const href = share.permalink;
  const attrs = `class="tag slack-share ${reviewed ? "done" : ""}" title="${attr(title)}"`;
  return href
    ? `<a ${attrs} href="${attr(href)}" target="_blank" rel="noopener noreferrer">${esc(label)}</a>`
    : `<span ${attrs}>${esc(label)}</span>`;
}

function rowHTML(pr) {
  const k = keyFor(pr.repo, pr.number);
  const st = STATUS_CACHE[k];
  const sp = spineColor(st);
  const draft = (st ? st.state : pr.state) === "draft";
  let ciDot = '<span class="dot idle"></span>', ciVal = "&middot;&middot;&middot;", ciLoad = "loading";
  let revDot = '<span class="dot idle"></span>', revVal = "&middot;&middot;&middot;", revLoad = "loading";
  let metaExtra = "";
  if (st) {
    ciLoad = ""; revLoad = "";
    ciDot = `<span class="dot ${COLOR[st.ci.verdict]} ${st.ci.verdict === "pending" ? "pulse" : ""}"></span>`;
    ciVal = st.ci.verdict;
    revDot = `<span class="dot ${COLOR[st.review_decision]}"></span>`;
    revVal = REVLABEL[st.review_decision];
    const bits = [
      `<span class="branch">${esc(st.head)}<span class="arrow">&rarr;</span>${esc(st.base)}</span>`,
      `<span class="diffstat"><span class="add">+${st.diffstat.additions}</span> <span class="del">&minus;${st.diffstat.deletions}</span></span>`,
    ];
    if (st.has_conflicts) bits.push('<span style="color:var(--danger)">&#9888; conflicts</span>');
    if (st.base_merged) bits.push(baseMergedHTML(st));
    metaExtra = bits.join(" ");
  }
  const context = !!borrowedRow(pr.repo, pr.number);
  return `
  <div class="row ${context ? "context" : ""}" data-key="${attr(k)}" data-repo="${attr(pr.repo)}" data-num="${pr.number}">
    <div class="spine ${sp}" title="${attr(spineReason(pr))}"></div>
    <div class="row-main">
      <div class="row-title">
        <span class="t">${esc(pr.title)}</span>
        ${draft ? '<span class="tag draft">draft</span>' : ""}
        ${st?.reviewer_lgtm ? `<a class="tag reviewer-lgtm" href="${attr(st.reviewer_lgtm.url)}" target="_blank" rel="noopener noreferrer" title="${attr('Informal LGTM from ' + (st.reviewer_lgtm.reviewer || 'the reviewer') + ' (not a GitHub approval):\n' + st.reviewer_lgtm.body)}">${esc(st.reviewer_lgtm.reviewer || 'Reviewer')}: LGTM</a>` : ""}
        ${markTagsHTML(pr)}
        ${agentTagHTML(pr)}
        ${shareTagHTML(pr)}
        ${context ? `<span class="tag ctx" title="Not on your list -- shown because the pull requests below it merge into it">${esc(pr.author || "someone else")}</span>` : ""}
      </div>
      <div class="row-meta">
        <span class="repo">${esc(pr.repo)}</span><span>#${pr.number}</span>
        ${metaExtra}
        ${pr.comments ? `<span class="comment-count">&#128172; ${pr.comments}</span>` : ""}
        <span>&middot; ${relTime(pr.updated_at)}</span>
      </div>
    </div>
    <div class="row-signals">
      <div class="sig ${ciLoad}"><span>${ciDot}</span><span class="val">${ciVal}</span><span class="lbl">ci</span></div>
      <div class="sig ${revLoad}"><span>${revDot}</span><span class="val">${revVal}</span><span class="lbl">review</span></div>
    </div>
  </div>`;
}

function needsAttention(st) {
  return !!(st && (st.has_conflicts || st.ci?.verdict === "failing" || st.review_decision === "changes requested"));
}

// Plain-English meaning of a row's status spine -- used as the hover tooltip so
// the color is never a mystery.
function spineReason(pr) {
  const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
  if (!st) return "Checking status…";
  const why = [];
  if (st.has_conflicts) why.push("merge conflicts");
  if (st.ci?.verdict === "failing") why.push("CI failing");
  if (st.review_decision === "changes requested") why.push("changes requested");
  if (why.length) return "Needs attention: " + why.join(", ");
  if (st.ci?.verdict === "pending") return "CI running";
  if (st.state === "draft") return "Draft";
  return "Ready";
}

function passesFilter(pr) {
  const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
  const state = st ? st.state : pr.state;
  if (CURRENT_FILTER === "all") return true;
  if (CURRENT_FILTER === "draft") return state === "draft";
  if (CURRENT_FILTER === "ready") return state === "ready";
  if (CURRENT_FILTER === "attention") return needsAttention(st);
  return true;
}

// Live tallies for the triage filter strip. Status loads in lazily, so these
// are recomputed as each PR's status arrives.
function countByFilter() {
  const all = [...LIST_DATA.authored, ...LIST_DATA.review_requested, ...(LIST_DATA.tracked || [])];
  const c = { all: all.length, attention: 0, ready: 0, draft: 0 };
  for (const pr of all) {
    const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
    const state = st ? st.state : pr.state;
    if (state === "draft") c.draft++;
    if (state === "ready") c.ready++;
    if (needsAttention(st)) c.attention++;
  }
  return c;
}

function updateChipCounts() {
  if (!LIST_DATA) return;
  const c = countByFilter();
  document.querySelectorAll(".chip").forEach((ch) => {
    const span = ch.querySelector(".cnt");
    if (span) span.textContent = c[ch.dataset.filter];
    if (ch.dataset.filter === "attention") ch.classList.toggle("has-items", c.attention > 0);
  });
}

// ---- view transforms: search -> filter -> sort -> group ----
function matchesSearch(pr) {
  if (!SEARCH) return true;
  const q = SEARCH.toLowerCase();
  return pr.title.toLowerCase().includes(q) || pr.repo.toLowerCase().includes(q);
}
function prTime(pr, field) { return new Date(pr[field] || 0).getTime(); }
function sortPRs(list) {
  const arr = list.slice();
  if (CURRENT_SORT === "newest") arr.sort((a, b) => prTime(b, "created_at") - prTime(a, "created_at"));
  else if (CURRENT_SORT === "oldest") arr.sort((a, b) => prTime(a, "created_at") - prTime(b, "created_at"));
  else if (CURRENT_SORT === "active") arr.sort((a, b) => (b.comments || 0) - (a.comments || 0) || prTime(b, "updated_at") - prTime(a, "updated_at"));
  else if (CURRENT_SORT === "attention") {
    const rank = pr => (needsAttention(STATUS_CACHE[keyFor(pr.repo, pr.number)]) ? 0 : 1);
    arr.sort((a, b) => rank(a) - rank(b) || prTime(b, "updated_at") - prTime(a, "updated_at"));
  } else arr.sort((a, b) => prTime(b, "updated_at") - prTime(a, "updated_at"));
  return arr;
}
// The head branch is only known once a row's status has loaded, so pairing
// (below) can only settle after statuses arrive -- see scheduleStatusReflow.
function branchOf(pr) {
  const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
  return (st && st.head) || "";
}

// One change is often split across two repos on a branch of the same name (a
// mngr PR and its workspace-template twin, say). Those PRs are the keys of the
// rows that belong under a single branch heading. A shared branch name only
// counts as a pair when it spans more than one repo.
function pairedKeys(prs) {
  const byBranch = new Map();
  for (const pr of prs) {
    const branch = branchOf(pr);
    if (!branch) continue;
    if (!byBranch.has(branch)) byBranch.set(branch, []);
    byBranch.get(branch).push(pr);
  }
  const keys = new Set();
  for (const list of byBranch.values()) {
    if (new Set(list.map(pr => pr.repo)).size < 2) continue;
    for (const pr of list) keys.add(keyFor(pr.repo, pr.number));
  }
  return keys;
}

// The list in sort order, with each pair pulled together into one unit that
// sits where its best-sorted member landed. Everything else stays a plain row,
// so the sort reads straight down the page.
//   -> [{pr} | {pair: {key, branch, repos, prs}}, ...]
function listUnits(prs) {
  const paired = pairedKeys(prs);
  const pairs = new Map();
  const units = [];
  for (const pr of prs) {
    if (!paired.has(keyFor(pr.repo, pr.number))) { units.push({ pr }); continue; }
    const branch = branchOf(pr);
    if (!pairs.has(branch)) {
      pairs.set(branch, { key: "branch:" + branch, branch, repos: [], prs: [] });
      units.push({ pair: pairs.get(branch) });
    }
    const pair = pairs.get(branch);
    pair.prs.push(pr);
    if (!pair.repos.includes(pr.repo)) pair.repos.push(pr.repo);
  }
  return units;
}
function applyView(list) {
  return sortPRs(list.filter(pr => passesFilter(pr) && matchesSearch(pr)));
}

// ---- stacks: PRs that merge into each other ----
// A PR whose base branch is another PR's head branch is stacked on it. Two PRs
// can share one base, so a stack is a tree, not a line -- it is rendered root
// (the one merging into the trunk) first, with each PR indented under the one
// it merges into.
function baseOf(pr) {
  const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
  return (st && st.base) || "";
}
function branchKey(repo, branch) { return repo + "#" + branch; }
function unitPRs(unit) { return unit.pair ? unit.pair.prs : [unit.pr]; }

// The bucket's PRs plus every lower PR their stacks rest on that was pulled in
// as context (walkStacks fetched it), so a stack can be read end to end.
//
// ``claimed`` is shared across the buckets of one render: two of your buckets
// can rest on the *same* borrowed PR (one you authored and one awaiting your
// review, both stacked on a colleague's branch), and without this the borrowed
// row would be drawn once in each -- the same PR twice on the page, with only
// the first of the two ever refreshed by a status update. The first bucket that
// needs it keeps it; the later one just shows its own rows.
function withStackContext(prs, claimed = new Set()) {
  const byHead = new Map();
  for (const pr of Object.values(STACK_CONTEXT)) {
    if (branchOf(pr) && borrowedRow(pr.repo, pr.number)) byHead.set(branchKey(pr.repo, branchOf(pr)), pr);
  }
  const out = prs.slice();
  const seen = new Set(out.map(pr => keyFor(pr.repo, pr.number)));
  for (let i = 0; i < out.length; i++) {   // grows as parents are appended
    const parent = byHead.get(branchKey(out[i].repo, baseOf(out[i])));
    if (!parent) continue;
    const key = keyFor(parent.repo, parent.number);
    if (seen.has(key) || claimed.has(key)) continue;
    seen.add(key);
    claimed.add(key);
    out.push(parent);
  }
  return sortPRs(out);
}

// Fold the units into stacks: each entry is a lone unit or a whole stack, in
// the order the units were given, so a stack sits where its best-sorted member
// landed.  -> [{unit} | {stack: {key, base, nodes: [{unit, depth}]}}, ...]
function stackEntries(units) {
  const byHead = new Map();
  for (const unit of units) {
    for (const pr of unitPRs(unit)) {
      if (branchOf(pr)) byHead.set(branchKey(pr.repo, branchOf(pr)), unit);
    }
  }
  const parentOf = new Map();
  const children = new Map();
  for (const unit of units) {
    for (const pr of unitPRs(unit)) {
      const parent = byHead.get(branchKey(pr.repo, baseOf(pr)));
      if (!parent || parent === unit || parentOf.has(unit)) continue;
      parentOf.set(unit, parent);
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(unit);
    }
  }
  // Climb to the root, guarding against a cycle the base/head names could form.
  const rootOf = (unit) => {
    const walked = new Set([unit]);
    let at = unit;
    while (parentOf.has(at) && !walked.has(parentOf.get(at))) { at = parentOf.get(at); walked.add(at); }
    return at;
  };
  // The stack as a tree of nodes -- children nest inside their parent, which is
  // what lets the rendering hang them off a rail. ``seen`` is what stops a cycle
  // in the base/head names from recursing forever.
  const treeFrom = (unit, seen) => {
    if (seen.has(unit)) return null;
    seen.add(unit);
    return { unit, children: (children.get(unit) || []).map(c => treeFrom(c, seen)).filter(Boolean) };
  };
  const walk = (node, visit) => { visit(node); node.children.forEach(c => walk(c, visit)); };
  const entries = [];
  const done = new Set();
  for (const unit of units) {
    if (done.has(unit)) continue;
    const root = rootOf(unit);
    const tree = treeFrom(root, new Set());
    let units_ = 0, prs = 0;
    walk(tree, (node) => { done.add(node.unit); units_ += 1; prs += unitPRs(node.unit).length; });
    if (units_ < 2) { entries.push({ unit: root }); continue; }
    const first = unitPRs(root)[0];
    entries.push({
      stack: { key: "stack:" + keyFor(first.repo, first.number), base: baseOf(first), tree, count: prs },
    });
  }
  return entries;
}
function pairHTML(pair) {
  return `
    <div class="pair ${COLLAPSED.has(pair.key) ? "collapsed" : ""}">
      <div class="pair-head" data-pair-toggle="${attr(pair.key)}">
        <span class="caret" aria-hidden="true"></span>
        <span class="pair-branch">${esc(pair.branch)}</span>
        <span class="pair-repos">${esc(pair.repos.slice().sort().join(" + "))}</span>
        <span class="pair-n">${pair.prs.length}</span>
      </div>
      <div class="pair-rows">${pair.prs.map(rowHTML).join("")}</div>
    </div>`;
}
function unitHTML(unit) { return unit.pair ? pairHTML(unit.pair) : rowHTML(unit.pr); }
// Children nest inside their parent's node, so the rail and the elbow that
// connect them are drawn by the container rather than faked with indentation.
function stackNodeHTML(node) {
  return `
    <div class="stack-node">
      ${unitHTML(node.unit)}
      ${node.children.length ? `<div class="stack-children">${node.children.map(stackNodeHTML).join("")}</div>` : ""}
    </div>`;
}
function stackHTML(stack) {
  return `
    <div class="stack ${COLLAPSED.has(stack.key) ? "collapsed" : ""}">
      <div class="stack-head" data-stack-toggle="${attr(stack.key)}">
        <span class="caret" aria-hidden="true"></span>
        <span class="stack-label">stacked</span>
        <span class="stack-base">onto ${esc(stack.base || "its base")}</span>
        <span class="stack-n">${stack.count}</span>
      </div>
      <div class="stack-rows">${stackNodeHTML(stack.tree)}</div>
    </div>`;
}
// A bucket as the entries the page draws: a lone unit (one PR, or a cross-repo
// pair) or a whole stack. Flat mode makes every PR its own unit, so everything
// downstream -- rendering, and the all-clear split -- works the same either way.
//
// ``claimed`` is threaded in by renderResults so one borrowed PR is drawn in
// only one of the page's buckets.
function bucketEntries(prs, claimed) {
  if (CURRENT_GROUP !== "grouped") return prs.map(pr => ({ unit: { pr } }));
  return stackEntries(listUnits(withStackContext(prs, claimed)));
}
function entriesHTML(entries) {
  return entries.map(e => (e.stack ? stackHTML(e.stack) : unitHTML(e.unit))).join("");
}
function bucketHTML(prs, claimed) {
  return entriesHTML(bucketEntries(prs, claimed));
}

// Every PR an entry draws, pair members and whole stacks included.
function entryPRs(entry) {
  if (!entry.stack) return unitPRs(entry.unit);
  const out = [];
  const walk = (node) => { out.push(...unitPRs(node.unit)); node.children.forEach(walk); };
  walk(entry.stack.tree);
  return out;
}

// ---- sections: where each change stands in your review pipeline ----
// Each PR is placed by the first thing that holds it up, and a change -- a lone
// PR, a cross-repo pair, or a whole stack -- goes to the section of whichever of
// its PRs needs you soonest, so a change is never torn across two sections.
// ``open`` is the default fold state; the page shows the folded sections first,
// so everything that does not need you yet sits above as one line each and the
// work that does is what the page opens on.
const SECTIONS = [
  { key: "test", label: "To test", open: false,
    why: "You marked the code reviewed; you haven't marked it tested yet" },
  { key: "send", label: "Ready to send", open: false,
    why: "Reviewed and tested by you, and not posted in the review channel yet" },
  { key: "responded", label: "Reviewer replied", open: false,
    why: "Posted in the review channel, and someone has reviewed it since" },
  { key: "agent", label: "Agent working on it", open: false,
    why: "A coding agent is running on the branch in Paseo -- it is about to change" },
  { key: "out", label: "In review", open: false,
    why: "Posted in the review channel, and nobody has reviewed it yet" },
  { key: "theirs", label: "Waiting on your review", open: true,
    why: "Other people's pull requests you were asked to review" },
  { key: "review", label: "To review", open: true,
    why: "Yours, and you haven't marked the code reviewed (or it has new commits since you did)" },
  { key: "tracked", label: "Manually added", open: true,
    why: "Other people's pull requests you added to this page yourself" },
];
// Which section a change goes to when its PRs sit in different ones: the one
// that needs you soonest wins.
const SECTION_URGENCY = ["theirs", "review", "tracked", "test", "send", "responded", "agent", "out"];

// ---- your own marks: code reviewed, tested ----
// Each mark is for the head commit it was made at. Once new commits land it no
// longer counts, and the PR is back in front of you -- with the commit it was
// made at kept, so the detail page can show just what changed since.
function headShaOf(pr) {
  return STATUS_CACHE[keyFor(pr.repo, pr.number)]?.head_sha || pr.status?.head_sha || pr.head_sha || null;
}
function markFor(pr, kind) {
  return (MARKS[keyFor(pr.repo, pr.number)] || {})[kind] || null;
}
// "current" -- made at the PR's head; "stale" -- made at an older commit.
function markState(pr, kind) {
  const mark = markFor(pr, kind);
  if (!mark) return null;
  const head = headShaOf(pr);
  return !head || mark.sha === head ? "current" : "stale";
}
function markTagsHTML(pr) {
  const check = '<svg class="mk-check" viewBox="0 0 16 16" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8.5 6.5 12 13 4.5"/></svg>';
  const names = { reviewed: "Code reviewed", tested: "Tested" };
  return ["reviewed", "tested"].map((kind) => {
    const state = markState(pr, kind);
    if (!state) return "";
    const when = relTime(markFor(pr, kind).at);
    return state === "current"
      ? `<span class="tag mk" title="${attr(`You marked this ${names[kind].toLowerCase()} ${when} ago${markFor(pr, kind).carried_from ? ". Later commits only brought in the base branch, so it still holds" : ""}`)}">${check}${names[kind]}</span>`
      : `<span class="tag mk stale" title="${attr(`You marked this ${names[kind].toLowerCase()} ${when} ago, and new commits have landed since. Open it to see just what changed.`)}">${names[kind]} &middot; changed since</span>`;
  }).join("");
}

function reviewRequestedOf(pr) {
  return !!(LIST_DATA && LIST_DATA.review_requested.some(p => p.repo === pr.repo && p.number === pr.number));
}

// The one section a PR on its own belongs in. A borrowed context PR has none:
// it is drawn inside the stack resting on it, never placed for its own sake.
function sectionOf(pr) {
  if (borrowedRow(pr.repo, pr.number)) return null;
  if (agentWork(pr)) return "agent";
  if (!pr.is_mine) return reviewRequestedOf(pr) ? "theirs" : "tracked";
  const st = STATUS_CACHE[keyFor(pr.repo, pr.number)];
  // A manually-added PR whose status has not arrived yet: shown where it is
  // most likely to need you rather than hidden until it settles.
  // Failing CI and conflicts do not move a PR: its row already shows them, and
  // where it stands with you is still what your marks say.
  if (!st) return "review";
  if (shareFor(pr)) return reviewedYet(st) ? "responded" : "out";
  if (markState(pr, "reviewed") !== "current") return "review";
  if (markState(pr, "tested") !== "current") return "test";
  return "send";
}
function entrySection(entry) {
  let best = null;
  for (const pr of entryPRs(entry)) {
    const s = sectionOf(pr);
    if (s && (best === null || SECTION_URGENCY.indexOf(s) < SECTION_URGENCY.indexOf(best))) best = s;
  }
  return best || "review";
}

// How many of your PRs a set of entries holds. Borrowed context PRs ride along
// in a stack but are never counted as yours.
function liftedCount(entries) {
  return entries.reduce((n, e) => n + entryPRs(e).filter(pr => !borrowedRow(pr.repo, pr.number)).length, 0);
}

function sectionOpen(section) {
  const saved = OPEN_SECTIONS[section.key];
  return typeof saved === "boolean" ? saved : section.open;
}

// A section's head: a caret, a title, a count, and what the section means as
// its tooltip. Click or Enter/Space folds it, and the choice is remembered.
function sectionHTML(section, entries, emptyHTML) {
  const open = sectionOpen(section);
  const id = "sec-" + section.key;
  const rows = entries.length ? entriesHTML(entries) : emptyHTML;
  return `
    <section class="section fold sec-${section.key} ${open ? "" : "collapsed"}" id="${id}" data-section="${section.key}">
      <div class="section-head fold-head" id="${id}Toggle" role="button" tabindex="0"
           aria-expanded="${open ? "true" : "false"}" aria-controls="${id}-rows" title="${attr(section.why)}">
        <span class="caret" aria-hidden="true"></span>
        <h2>${esc(section.label)}</h2><span class="n">${liftedCount(entries)}</span><div class="line"></div>
      </div>
      <div class="fold-rows" id="${id}-rows"><div class="sec-why">${esc(section.why)}</div>${rows}</div>
    </section>`;
}
function bindSection(results, section) {
  const id = "sec-" + section.key;
  const head = results.querySelector(`#${id}Toggle`);
  if (!head) return;
  const toggle = () => {
    const open = !sectionOpen(section);
    OPEN_SECTIONS[section.key] = open;
    savePrefs();
    results.querySelector(`#${id}`).classList.toggle("collapsed", !open);
    head.setAttribute("aria-expanded", open ? "true" : "false");
  };
  head.addEventListener("click", toggle);
  // Reachable by keyboard, like the button it is announced as.
  head.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
  });
}

// The toolbar is rendered once and left in place; only #results is rebuilt as
// the view changes, so the search box keeps focus while you type.
function renderList() {
  if (!LIST_DATA) return;
  const el = document.getElementById("list");
  const counts = countByFilter();
  const chipLabel = { all: "All", attention: "Needs attention", ready: "Ready", draft: "Drafts" };
  const sortLabel = { updated: "Recently updated", newest: "Newest", oldest: "Oldest", active: "Most active", attention: "Needs attention first" };
  // The toggle covers both kinds of grouping, so both have to be named here:
  // going flat is mostly noticed for dropping the stacks, and with them the
  // borrowed rows that are the only place a PR you don't own ever shows up.
  const groupTitle = {
    grouped: "Bracket a change that spans two repos on the same branch, and draw PRs that merge into each other as one stack",
    none: "Every pull request as its own row -- no cross-repo pairs, no stacks",
  };
  el.innerHTML = `
    <div class="controls">
      <div class="search">
        <!-- Drawn, not typeset: U+26B2 is absent from most font stacks. -->
        <span class="si" aria-hidden="true"><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="7" cy="7" r="4.5" /><path d="M10.4 10.4 14 14" /></svg></span>
        <input id="prSearch" type="search" placeholder="Search title or repo…" value="${attr(SEARCH)}" autocomplete="off" />
      </div>
      <div class="chips">
        ${["all", "attention", "ready", "draft"].map(f => {
          const extra = f === "attention" && counts.attention > 0 ? " has-items" : "";
          return `<button class="chip ${f} ${f === CURRENT_FILTER ? "on" : ""}${extra}" data-filter="${f}">${chipLabel[f]}<span class="cnt">${counts[f]}</span></button>`;
        }).join("")}
      </div>
      <div class="seg" id="groupSeg">
        ${["grouped", "none"].map(g => `<button class="segbtn ${g === CURRENT_GROUP ? "on" : ""}" data-group="${g}" title="${attr(groupTitle[g])}">${g === "grouped" ? "Pair repos" : "Flat"}</button>`).join("")}
      </div>
      <label class="sortwrap">Sort
        <select id="sortSel">${Object.keys(sortLabel).map(s => `<option value="${s}" ${s === CURRENT_SORT ? "selected" : ""}>${sortLabel[s]}</option>`).join("")}</select>
      </label>
    </div>
    <div class="legend" title="The colored strip on the left of each pull request shows its status at a glance.">
      <span class="lkey">Status</span>
      <span class="litem"><i class="sw red"></i>Needs attention</span>
      <span class="litem"><i class="sw amber"></i>CI running</span>
      <span class="litem"><i class="sw green"></i>Ready</span>
      <span class="litem"><i class="sw gray"></i>Draft</span>
    </div>
    <div class="loadbar hidden" id="loadbar" role="status" aria-live="polite"></div>
    <div id="results"></div>`;
  const search = el.querySelector("#prSearch");
  search.addEventListener("input", () => { SEARCH = search.value.trim(); renderResults(); });
  el.querySelectorAll(".chip").forEach(c => c.addEventListener("click", () => {
    CURRENT_FILTER = c.dataset.filter; savePrefs();
    el.querySelectorAll(".chip").forEach(x => x.classList.toggle("on", x === c));
    renderResults();
  }));
  el.querySelectorAll(".segbtn").forEach(s => s.addEventListener("click", () => {
    CURRENT_GROUP = s.dataset.group; savePrefs();
    el.querySelectorAll(".segbtn").forEach(x => x.classList.toggle("on", x === s));
    renderResults();
    // Switching into the grouped view for the first time still needs the stacks
    // walked; the walk skips bases it has already looked up, so this is cheap.
    // Not while the status pass is running, though: it walks them itself when it
    // finishes, and a walk alongside it would only take turns with it on the
    // strip, flickering the stage and restarting the spinner on every tick.
    if (CURRENT_GROUP === "grouped" && LIST_DATA && !STATUS_PASS_RUNNING) walkStacks();
  }));
  el.querySelector("#sortSel").addEventListener("change", (e) => { CURRENT_SORT = e.target.value; savePrefs(); renderResults(); });
  renderLoading();   // the strip was just rebuilt with the toolbar
  renderResults();
}

function renderResults() {
  const results = document.getElementById("results");
  if (!results) return;
  // The layout is built once for the whole page, so a pair or a stack forms
  // whichever of your lists its PRs came from, and is then placed as one.
  const all = applyView([...LIST_DATA.authored, ...LIST_DATA.review_requested, ...(LIST_DATA.tracked || [])]);
  const bySection = {};
  for (const entry of bucketEntries(all, new Set())) {
    (bySection[entrySection(entry)] = bySection[entrySection(entry)] || []).push(entry);
  }
  const emptyReview = SEARCH ? "No pull requests match your search."
    : CURRENT_FILTER !== "all" ? "Nothing to review matches this filter."
    : "Nothing left to review.";
  results.innerHTML = SECTIONS.map((section) => {
    const entries = bySection[section.key] || [];
    // To review is the one section that always shows, so an empty page says
    // so rather than looking unloaded.
    if (!entries.length && section.key !== "review") return "";
    return sectionHTML(section, entries, `<div class="empty"><div class="small">${emptyReview}</div></div>`);
  }).join("");
  SECTIONS.forEach(section => bindSection(results, section));
  results.querySelectorAll(".pair-head").forEach(h => h.addEventListener("click", () => {
    const key = h.dataset.pairToggle;
    if (COLLAPSED.has(key)) COLLAPSED.delete(key); else COLLAPSED.add(key);
    h.closest(".pair").classList.toggle("collapsed");
  }));
  results.querySelectorAll(".stack-head").forEach(h => h.addEventListener("click", () => {
    const key = h.dataset.stackToggle;
    if (COLLAPSED.has(key)) COLLAPSED.delete(key); else COLLAPSED.add(key);
    h.closest(".stack").classList.toggle("collapsed");
  }));
  results.querySelectorAll(".row").forEach(bindRow);
}

// Pairing depends on branch names that only arrive with status, so the grouped
// view has to re-settle as they land -- but only when the set of paired rows
// actually changed, not on every status, to keep the churn down.
let _pairSig = "";
function pairingShifted() {
  if (CURRENT_GROUP !== "grouped" || !LIST_DATA) return false;
  const all = [...LIST_DATA.authored, ...LIST_DATA.review_requested, ...(LIST_DATA.tracked || [])];
  const sig = [...pairedKeys(all)].sort().join(",");
  if (sig === _pairSig) return false;
  _pairSig = sig;
  return true;
}

// Which section each PR sits in is read off its status, its share, the Paseo
// snapshot and your marks, any of which can arrive after the first paint (a
// manually added PR's status, a Paseo poll), so a move re-settles the page.
let _sectionSig = "";
function sectionsShifted() {
  if (!LIST_DATA) return false;
  const all = [...LIST_DATA.authored, ...LIST_DATA.review_requested, ...(LIST_DATA.tracked || [])];
  const sig = all.map(pr => keyFor(pr.repo, pr.number) + "=" + sectionOf(pr)).sort().join(",");
  if (sig === _sectionSig) return false;
  _sectionSig = sig;
  return true;
}

// When the active view depends on lazily-loaded status (attention filter/sort,
// a newly formed pair, or a PR moving section), settle it once status arrives --
// coalesced so it runs at most a few times.
let _reflowPending = false;
function scheduleStatusReflow() {
  // Both signatures are advanced every time, not short-circuited: whichever is
  // consulted second still has to record what it saw, or its own change would
  // be swallowed by the render the first one already triggered.
  const shifted = pairingShifted();
  const sectionShifted = sectionsShifted();
  if (!shifted && !sectionShifted && CURRENT_FILTER !== "attention" && CURRENT_SORT !== "attention") return;
  if (_reflowPending) return;
  _reflowPending = true;
  setTimeout(() => { _reflowPending = false; renderResults(); }, 300);
}

function cssEsc(s) { return s.replace(/[#.:/]/g, "\\$&"); }
function bindRow(r) {
  r.addEventListener("click", (e) => {
    const retarget = e.target.closest("[data-retarget]");
    if (retarget) {
      e.stopPropagation();
      withButtonLoading(retarget, "Retargeting\u2026", () => actionRetarget(r.dataset.repo, +r.dataset.num));
      return;
    }
    if (!e.target.closest("a")) openDetail(r.dataset.repo, +r.dataset.num);
  });
}
function rebindRow(pr) {
  const rowEl = document.querySelector(`.row[data-key="${cssEsc(keyFor(pr.repo, pr.number))}"]`);
  if (rowEl) bindRow(rowEl);
}

// ===================================================================
// PR ACTIONS -- close / reopen / merge, and draft <-> ready-for-review, shared
// by the detail page and the home-page right-click menu. Marking a draft ready
// (or converting a ready PR back to a draft) goes through GitHub's GraphQL API
// via POST .../draft.
// ===================================================================
function actionStatus(repo, number) { return STATUS_CACHE[keyFor(repo, number)] || null; }
function findPR(repo, number) {
  if (!LIST_DATA) return null;
  return [...LIST_DATA.authored, ...LIST_DATA.review_requested, ...(LIST_DATA.tracked || [])].find(p => p.repo === repo && p.number === number) || null;
}
function isTracked(repo, number) {
  return !!(LIST_DATA && (LIST_DATA.tracked || []).some(p => p.repo === repo && p.number === number));
}
function mergeBlockedReason(s) {
  if (!s) return null;
  if (s.state === "draft") return "This PR is a draft.";
  if (s.has_conflicts || s.mergeable_state === "dirty") return "This PR has merge conflicts.";
  return null;
}

// Drop a PR from the in-memory list after it's closed/merged, returning enough
// to restore it (used by the close "Undo"). A borrowed context row is a row like
// any other -- the same menu, the same "Close…" -- and it is often a colleague's
// PR in a repo you can write to, so closing one has to take it off the page too.
// Its bucket is ``null``: it is drawn on your dashboard without being in any of
// your buckets.
function removeFromList(repo, number) {
  if (!LIST_DATA) return null;
  for (const bucket of ["authored", "review_requested", "tracked"]) {
    if (!LIST_DATA[bucket]) continue;
    const i = LIST_DATA[bucket].findIndex(p => p.repo === repo && p.number === number);
    if (i >= 0) { const [pr] = LIST_DATA[bucket].splice(i, 1); renderResults(); updateChipCounts(); return { pr, bucket }; }
  }
  const borrowed = borrowedRow(repo, number);
  if (borrowed) {
    delete STACK_CONTEXT[keyFor(repo, number)];
    renderResults();
    updateChipCounts();
    return { pr: borrowed, bucket: null };
  }
  return null;
}
function addToList(pr, bucket) {
  if (!LIST_DATA || !pr) return;
  if (bucket === null) STACK_CONTEXT[keyFor(pr.repo, pr.number)] = pr;
  else LIST_DATA[bucket].push(pr);
  renderResults();
  updateChipCounts();
}

// ---- manually-tracked PRs (add a PR by repo + number) ----
// A modal with a repo field (autocompleting against the repos already on the
// dashboard) and a PR-number field. Resolves to {repo, number} or null.
function addTrackedDialog() {
  return new Promise((resolve) => {
    const ov = document.createElement("div");
    ov.className = "modal-overlay";
    const options = KNOWN_REPOS.map(r => `<option value="${attr(r)}"></option>`).join("");
    ov.innerHTML = `
      <div class="modal" role="dialog" aria-modal="true" aria-label="Add a pull request">
        <div class="modal-title">Add a pull request</div>
        <div class="modal-body">Track any PR on the dashboard by its repository and number.</div>
        <div class="add-pr-fields">
          <label>Repository
            <input list="knownRepos" id="addPrRepo" type="text" placeholder="owner/name" autocomplete="off" spellcheck="false" />
            <datalist id="knownRepos">${options}</datalist>
          </label>
          <label>PR number
            <input id="addPrNum" type="number" min="1" step="1" placeholder="123" autocomplete="off" />
          </label>
        </div>
        <div class="add-pr-err" id="addPrErr"></div>
        <div class="modal-actions">
          <button class="btn ghost" data-act="cancel">Cancel</button>
          <button class="btn primary" data-act="ok">Add</button>
        </div>
      </div>`;
    document.body.appendChild(ov);
    const repoEl = ov.querySelector("#addPrRepo");
    const numEl = ov.querySelector("#addPrNum");
    const errEl = ov.querySelector("#addPrErr");
    const done = (v) => { ov.remove(); document.removeEventListener("keydown", onKey); resolve(v); };
    const submit = () => {
      const repo = repoEl.value.trim();
      const number = parseInt(numEl.value, 10);
      if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) { errEl.textContent = "Enter the repository as owner/name."; repoEl.focus(); return; }
      if (!Number.isInteger(number) || number < 1) { errEl.textContent = "Enter a valid PR number."; numEl.focus(); return; }
      done({ repo, number });
    };
    const onKey = (e) => { if (e.key === "Escape") done(null); else if (e.key === "Enter") submit(); };
    ov.addEventListener("mousedown", (e) => { if (e.target === ov) done(null); });
    ov.querySelector('[data-act="cancel"]').onclick = () => done(null);
    ov.querySelector('[data-act="ok"]').onclick = submit;
    document.addEventListener("keydown", onKey);
    repoEl.focus();
  });
}

async function actionAddTracked() {
  const choice = await addTrackedDialog();
  if (!choice) return;
  let pr;
  try {
    pr = await api2("api/tracked", choice);
  } catch (e) {
    flashNote("Couldn't add that PR: " + e.message);
    return;
  }
  if (!LIST_DATA) return;
  LIST_DATA.tracked = LIST_DATA.tracked || [];
  // If it's already on the dashboard (any bucket), just surface it rather than
  // adding a duplicate row.
  if (findPR(pr.repo, pr.number)) {
    if (!isTracked(pr.repo, pr.number)) { flashNote(`#${pr.number} is already on your dashboard.`); return; }
  } else {
    LIST_DATA.tracked.push(pr);
  }
  if (!KNOWN_REPOS.includes(pr.repo)) KNOWN_REPOS.push(pr.repo);
  renderResults();
  updateChipCounts();
  // Lazily load its status signals, exactly like the boot-time rows -- and then
  // re-render rather than patching the one row, because the status is what
  // carries the branch names: where this PR *belongs* (loose, in a cross-repo
  // pair, inside a stack) is only knowable once they arrive.
  const [owner, name] = pr.repo.split("/");
  try {
    const st = await api(`api/pr/${owner}/${name}/${pr.number}/status`);
    STATUS_CACHE[keyFor(pr.repo, pr.number)] = st;
    renderResults();
    updateChipCounts();
  } catch (_e) { /* leave the row un-enriched */ }
}

async function actionUntrack(repo, number) {
  try {
    await api2("api/tracked/remove", { repo, number });
  } catch (e) {
    flashNote("Couldn't stop tracking: " + e.message);
    return;
  }
  if (LIST_DATA && LIST_DATA.tracked) {
    LIST_DATA.tracked = LIST_DATA.tracked.filter(p => !(p.repo === repo && p.number === number));
    renderResults();
    updateChipCounts();
  }
}

// A small modal returning a Promise: resolves to the chosen value (or `true`),
// or `null` if cancelled. ``extraHTML`` may contain one [data-modal-input].
// For more than one field, ``collect(overlay)`` builds the resolved value
// instead, and ``onOpen(overlay)`` wires the fields up once they are in the page.
function confirmDialog({ title, message, confirmLabel, danger, extraHTML, onOpen, collect }) {
  return new Promise((resolve) => {
    const ov = document.createElement("div");
    ov.className = "modal-overlay";
    ov.innerHTML = `
      <div class="modal" role="dialog" aria-modal="true" aria-label="${attr(title)}">
        <div class="modal-title">${esc(title)}</div>
        <div class="modal-body">${message}</div>
        ${extraHTML || ""}
        <div class="modal-actions">
          <button class="btn ghost" data-act="cancel">Cancel</button>
          <button class="btn ${danger ? "danger" : "primary"}" data-act="ok">${esc(confirmLabel)}</button>
        </div>
      </div>`;
    document.body.appendChild(ov);
    const input = () => {
      if (collect) return collect(ov);
      const el = ov.querySelector("[data-modal-input]");
      return el ? el.value : true;
    };
    const done = (v) => { ov.remove(); document.removeEventListener("keydown", onKey); resolve(v); };
    const onKey = (e) => { if (e.key === "Escape") done(null); else if (e.key === "Enter") done(input()); };
    ov.addEventListener("mousedown", (e) => { if (e.target === ov) done(null); });
    ov.querySelector('[data-act="cancel"]').onclick = () => done(null);
    ov.querySelector('[data-act="ok"]').onclick = () => done(input());
    document.addEventListener("keydown", onKey);
    if (onOpen) onOpen(ov);
    ov.querySelector('[data-act="ok"]').focus();
  });
}

async function actionMerge(repo, number, ctx) {
  const s = ctx || actionStatus(repo, number);
  const blocked = mergeBlockedReason(s);
  if (blocked) { flashNote(blocked + " It can't be merged here."); return false; }
  const head = (s && s.head) || "this branch", base = (s && s.base) || "the base branch";
  const method = await confirmDialog({
    title: `Merge #${number}?`,
    message: `Merge <code>${esc(head)}</code> into <code>${esc(base)}</code> on GitHub. This can't be undone.`,
    confirmLabel: "Merge",
    extraHTML: `<label class="modal-field">Method
      <select data-modal-input>
        <option value="merge">Create a merge commit</option>
        <option value="squash">Squash and merge</option>
        <option value="rebase">Rebase and merge</option>
      </select></label>`,
  });
  if (!method) return false;
  try {
    await api2(`api/pr/${repo}/${number}/merge`, { method });
    removeFromList(repo, number);
    flashNote(`Merged #${number}`);
    return true;
  } catch (e) { flashNote("Couldn't merge: " + e.message); return false; }
}

async function actionClose(repo, number) {
  const ok = await confirmDialog({
    title: `Close #${number}?`,
    message: "This closes the pull request on GitHub without merging. You can reopen it afterward.",
    confirmLabel: "Close pull request",
    danger: true,
  });
  if (!ok) return false;
  try {
    await api2(`api/pr/${repo}/${number}/state`, { state: "closed" });
    const removed = removeFromList(repo, number);
    flashAction(`Closed #${number}`, "Undo", async () => {
      try {
        await api2(`api/pr/${repo}/${number}/state`, { state: "open" });
        if (removed) addToList(removed.pr, removed.bucket);
        flashNote(`Reopened #${number}`);
      } catch (e) { flashNote("Couldn't reopen: " + e.message); }
    });
    return true;
  } catch (e) { flashNote("Couldn't close: " + e.message); return false; }
}

// Show a pending state on `btn` while an async action runs: disable it and swap
// its label to `pendingLabel`. These GraphQL actions take a network round-trip,
// so without this the button looks inert after a click. On success the caller's
// view usually re-renders the button away; if it's still in the DOM (e.g. the
// action failed or was cancelled), restore its original label and enabled state.
async function withButtonLoading(btn, pendingLabel, fn) {
  if (!btn) return fn();
  const prevText = btn.textContent;
  btn.disabled = true;
  btn.textContent = pendingLabel;
  try {
    return await fn();
  } finally {
    if (btn.isConnected) { btn.disabled = false; btn.textContent = prevText; }
  }
}

// Flip a PR between draft and ready-for-review (GraphQL, behind a confirm).
// Works from both the detail page and the home-page menu: updates the in-memory
// caches, the list, and -- if the PR is open -- the detail header in place.
// A stacked PR whose base branch already merged (its parent landed and the branch was
// kept, so GitHub did not move the PR on its own): the row says so and offers to point
// the PR where the parent went (``status.base_merged``, worked out by the server).
function baseMergedHTML(st) {
  const m = st.base_merged;
  return `<span class="base-merged" title="${attr(`${st.base} was merged into ${m.into} in #${m.number}`)}">&#9888; base merged into ${esc(m.into)} (#${m.number})</span>`
    + `<button class="btn sm retarget" data-retarget title="${attr(`Point this pull request at ${m.into} on GitHub`)}">Retarget to ${esc(m.into)}</button>`;
}

async function actionRetarget(repo, number) {
  const st = STATUS_CACHE[keyFor(repo, number)];
  const into = st?.base_merged?.into;
  if (!into) return false;
  try {
    await api2(`api/pr/${repo}/${number}/base`, { base: into });
  } catch (e) { flashNote("Couldn't retarget: " + e.message); return false; }
  st.base = into;
  st.base_merged = null;
  renderResults();
  flashNote(`#${number} now targets ${into}. If it shows conflicts once GitHub catches up, use Fix conflicts.`);
  return true;
}

async function actionSetDraft(repo, number, toDraft) {
  const ok = await confirmDialog({
    title: toDraft ? `Convert #${number} to draft?` : `Mark #${number} ready for review?`,
    message: toDraft
      ? "This converts the pull request back to a draft on GitHub. Reviewers won't be notified until it's marked ready again."
      : "This marks the pull request ready for review on GitHub, so reviewers are requested and it can be merged.",
    confirmLabel: toDraft ? "Convert to draft" : "Mark ready",
  });
  if (!ok) return false;
  try {
    await api2(`api/pr/${repo}/${number}/draft`, { draft: toDraft });
  } catch (e) { flashNote("Couldn't update: " + e.message); return false; }
  const newState = toDraft ? "draft" : "ready";
  const st = STATUS_CACHE[keyFor(repo, number)];
  if (st) st.state = newState;
  const pr = findPR(repo, number);
  if (pr) pr.state = newState;
  if (DETAIL && DETAIL.pr.repo === repo && DETAIL.pr.number === number) {
    DETAIL.pr.state = newState;
    refreshHeaderActions();
  }
  renderResults();
  updateChipCounts();
  flashNote(toDraft ? `#${number} converted to draft` : `#${number} marked ready for review`);
  return true;
}

// Set or clear one of your own marks (code reviewed / tested) at the PR's head
// commit. Works from the home-page menu and the detail header alike, and says
// where the PR went, since a mark usually moves it to another section.
const MARK_NAMES = { reviewed: "code reviewed", tested: "tested" };
async function actionSetMark(repo, number, kind, on) {
  const inDetail = !!(DETAIL && DETAIL.pr.repo === repo && DETAIL.pr.number === number);
  const pr = findPR(repo, number) || (inDetail ? DETAIL.pr : null) || { repo, number };
  // An open detail page is the version you are looking at, and a fresher read
  // of the head than the list's, which can be commits behind.
  const sha = (inDetail && DETAIL.pr.head_sha) || headShaOf(pr);
  if (on && !sha) { flashNote("Still checking this PR's latest commit -- try again in a moment."); return false; }
  let entry;
  try {
    entry = await api2(`api/pr/${repo}/${number}/mark`, { kind, sha: on ? sha : null });
  } catch (e) { flashNote("Couldn't save that: " + e.message); return false; }
  MARKS[keyFor(repo, number)] = entry;
  if (DETAIL && DETAIL.pr.repo === repo && DETAIL.pr.number === number) {
    DETAIL.pr.marks = entry;
    refreshHeaderActions();
  }
  if (LIST_DATA) { sectionsShifted(); renderResults(); }
  const listed = findPR(repo, number);
  const where = listed && sectionOf(listed);
  const label = SECTIONS.find(s => s.key === where)?.label;
  flashNote(`#${number} ${on ? "marked" : "no longer marked"} ${MARK_NAMES[kind]}${label ? ` -- now in ${label}` : ""}`);
  return true;
}

// Take a PR back out of review (a review turned up changes), or undo that. The
// post that put it in review stops counting; posting it again puts it back. The
// work list reads the same record, so it moves there too.
async function actionBackToWork(repo, number, on) {
  let out;
  try {
    out = await api2(`api/pr/${repo}/${number}/back-to-work`, { on });
  } catch (e) { flashNote("Couldn't save that: " + e.message); return false; }
  const k = keyFor(repo, number);
  MARKS[k] = out.marks;
  if (STATUS_CACHE[k]) STATUS_CACHE[k].slack_share = out.slack_share;
  const pr = findPR(repo, number);
  if (pr) pr.slack_share = out.slack_share;
  if (DETAIL && DETAIL.pr.repo === repo && DETAIL.pr.number === number) {
    DETAIL.pr.marks = out.marks;
    DETAIL.pr.slack_share = out.slack_share;
    refreshHeaderActions();
  }
  if (LIST_DATA) { sectionsShifted(); renderResults(); updateChipCounts(); }
  flashNote(on ? `#${number} taken out of review -- post it again when it's ready` : `#${number} back in review`);
  return true;
}
// Which of the two the PR offers: out of review while a post has it there, and
// the undo while it is out and an older post would put it back.
function backToWorkOffer(pr) {
  if (shareFor(pr)) return "take";
  const mark = (MARKS[keyFor(pr.repo, pr.number)] || pr.marks || {}).back_to_work;
  return mark ? "undo" : null;
}

function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => flashNote("Link copied"), () => flashNote("Couldn't copy link"));
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text; document.body.appendChild(ta); ta.select();
  try { document.execCommand("copy"); flashNote("Link copied"); } catch (_e) { flashNote("Couldn't copy link"); }
  ta.remove();
}

// ---- home-page actions in the shared element menu ----
function closeRowMenu() { const m = document.getElementById("ctxMenu"); if (m) m.remove(); }
function rowMenuItems(repo, number) {
  const st = actionStatus(repo, number);
  const pr = findPR(repo, number);
  const url = (pr && pr.url) || `https://github.com/${repo}/pull/${number}`;
  const isDraft = (st ? st.state : (pr && pr.state)) === "draft";
  const items = [{ label: "Open", fn: () => openDetail(repo, number) }];
  if (isDraft) {
    items.push({ label: "Mark ready for review", fn: () => actionSetDraft(repo, number, false) });
  } else {
    const blocked = mergeBlockedReason(st);
    items.push({ label: "Merge…", disabled: !!blocked, title: blocked || "", fn: () => actionMerge(repo, number, st) });
    items.push({ label: "Convert to draft", fn: () => actionSetDraft(repo, number, true) });
  }
  items.push({ label: "Close…", danger: true, fn: () => actionClose(repo, number) });
  // Your own review progress. A mark made at an older commit offers to mark the
  // new one rather than to clear it: the stale mark already stopped counting.
  items.push({ sep: true });
  const markPR = pr || { repo, number };
  const noHead = !headShaOf(markPR);
  for (const kind of ["reviewed", "tested"]) {
    const state = markState(markPR, kind);
    const name = kind === "reviewed" ? "code reviewed" : "tested";
    if (state === "current") items.push({ label: `Unmark ${name}`, fn: () => actionSetMark(repo, number, kind, false) });
    else items.push({
      label: state === "stale" ? `Mark ${name} again (new commits)` : `Mark ${name}`,
      disabled: noHead, title: noHead ? "Still checking this PR's latest commit" : "",
      fn: () => actionSetMark(repo, number, kind, true),
    });
  }
  const offer = backToWorkOffer(markPR);
  if (offer === "take") items.push({ label: "Take out of review", fn: () => actionBackToWork(repo, number, true) });
  else if (offer === "undo") items.push({ label: "Put back in review", fn: () => actionBackToWork(repo, number, false) });
  if (isTracked(repo, number)) {
    items.push({ sep: true });
    items.push({ label: "Stop tracking", fn: () => actionUntrack(repo, number) });
  }
  items.push({ sep: true });
  items.push({ label: "Copy link", fn: () => copyText(url) });
  items.push({ label: "Open on GitHub", fn: () => window.open(url, "_blank", "noopener") });
  const paseoPr = pr || { repo, number };
  const paseo = paseoAction(paseoPr);
  items.push({ label: "Open in Paseo", disabled: !paseo.target, title: paseo.title, fn: () => openInPaseo(paseoPr) });
  if (st?.base_merged) items.push({ label: `Retarget to ${st.base_merged.into}`, title: `${st.base} was merged into ${st.base_merged.into} in #${st.base_merged.number}`, fn: () => actionRetarget(repo, number) });
  const fix = conflictFixAction(paseoPr, st);
  if (fix) items.push({ label: "Fix conflicts in Paseo", disabled: !fix.target, title: fix.title, fn: () => actionFixConflicts(paseoPr, st) });
  const review = commentReviewAction(paseoPr, st);
  if (review) items.push({ label: "Address comments in Paseo", disabled: !review.target, title: review.title, fn: () => actionAddressComments(paseoPr, st) });

  return items;
}

window.prReviewContextRows = function (target) {
  const row = target.element.closest("#results .row[data-repo][data-num]");
  if (!row) return [];
  return rowMenuItems(row.dataset.repo, +row.dataset.num).map((item, index) => item.sep
    ? { kind: "divider" }
    : {
        kind: "action", key: `pr-action-${index}`, label: item.label,
        isDisabled: !!item.disabled, tooltip: item.disabled ? item.title : undefined,
        onSelect: item.fn,
      });
};

window.renderPrReviewContextMenu = function (rows, point) {
  closeRowMenu();
  const menu = document.createElement("div");
  menu.className = "ctx-menu";
  menu.id = "ctxMenu";
  menu.innerHTML = rows.map((it, i) => it.kind === "divider"
    ? '<div class="ctx-sep"></div>'
    : `<button class="ctx-item ${it.label === "Close…" ? "danger" : ""}" data-i="${i}"${it.isDisabled ? " disabled" : ""}${it.tooltip ? ` title="${attr(it.tooltip)}"` : ""}>${esc(it.label)}</button>`).join("");
  document.body.appendChild(menu);
  const rect = menu.getBoundingClientRect();
  let x = point.x, y = point.y;
  if (x + rect.width > window.innerWidth) x = window.innerWidth - rect.width - 8;
  if (y + rect.height > window.innerHeight) y = window.innerHeight - rect.height - 8;
  menu.style.left = Math.max(8, x) + "px";
  menu.style.top = Math.max(8, y) + "px";
  menu.querySelectorAll(".ctx-item").forEach(b => b.addEventListener("click", () => {
    const it = rows[+b.dataset.i];
    closeRowMenu();
    if (!it.isDisabled) it.onSelect();
  }));
};
document.addEventListener("click", closeRowMenu);
document.addEventListener("scroll", closeRowMenu, true);
window.addEventListener("blur", closeRowMenu);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeRowMenu(); });

// ===================================================================
// DETAIL VIEW (Monaco)
// ===================================================================
// Register a hover provider that asks the backend for code intelligence at the
// cursor. Only head-content models (the "head" side of the diff / open files)
// are eligible, matching the side we have a checked-out source tree for.
function registerIntelHover(languages, endpoint) {
  monaco.languages.registerHoverProvider(languages, {
    provideHover: async (model, pos) => {
      const meta = MODEL_META.get(model.uri.toString());
      if (!meta || meta.side !== "head" || !DETAIL) return null;
      const pr = DETAIL.pr;
      const [owner, name] = pr.head_repo.split("/");
      try {
        const d = await api(`api/repo/${owner}/${name}/${pr.head_sha}/${endpoint}?path=${encodeURIComponent(meta.path)}&line=${pos.lineNumber}&col=${pos.column}`);
        if (!d || !d.contents) return null;
        return { contents: [{ value: d.contents }] };
      } catch (e) { return null; }
    },
  });
}

// Turn off every provider the bundled TypeScript/JavaScript language service
// registers (definitions, hover, completions, diagnostics, ...) so it neither
// duplicates our context-menu actions nor shows a go-to-definition that can't
// work without repo context. Guarded in case a Monaco build ships without it.
function disableBuiltinTsProviders() {
  const ts = monaco.languages.typescript;
  if (!ts) return;
  const off = {
    completionItems: false, hovers: false, documentSymbols: false, definitions: false,
    references: false, documentHighlights: false, rename: false, diagnostics: false,
    documentRangeFormattingEdits: false, signatureHelp: false, onTypeFormattingEdits: false,
    codeActions: false, inlayHints: false,
  };
  ts.typescriptDefaults.setModeConfiguration(off);
  ts.javascriptDefaults.setModeConfiguration(off);
}

let monacoReady = null;
function loadMonaco() {
  if (!monacoReady) {
    monacoReady = new Promise((resolve) => {
      require(["vs/editor/editor.main"], () => {
        monaco.editor.defineTheme("cockpit", {
          base: "vs-dark", inherit: true, rules: [],
          colors: { "editor.background": "#0A0D13", "editorGutter.background": "#0A0D13", "diffEditor.insertedTextBackground": "#15331f88", "diffEditor.removedTextBackground": "#3a1d1f88" },
        });
        // Monaco bundles a TypeScript/JavaScript language service that
        // auto-registers its own hover + go-to-definition providers. Left on, it
        // duplicates our menu items and its go-to-definition fails (it only sees
        // the single open model, with no repo/project context). Turn its
        // feature providers off so ours -- backed by the whole cached tree -- are
        // the only ones; syntax highlighting is a separate grammar and stays.
        disableBuiltinTsProviders();
        // Code-aware hover on head-content models only: Python via Jedi,
        // JavaScript/TypeScript and C/C++ via tree-sitter, upgraded to a
        // language server once the repo is prepared (see registerIntelHover).
        registerIntelHover(["python"], "pyhover");
        registerIntelHover(["javascript", "typescript"], "jshover");
        registerIntelHover(["c", "cpp"], "chover");
        resolve(monaco);
      });
    });
  }
  return monacoReady;
}

let DETAIL = null;        // { pr, files }
let diffEditor = null, plainEditor = null;
let activeFile = null;    // changed-file path currently shown

// Line wrapping in the code view -- off by default (diffs read better unwrapped),
// toggled from the editor bar and remembered across sessions.
let WORD_WRAP = (() => { try { return localStorage.getItem("prr.wrap") === "1"; } catch (_e) { return false; } })();
function wrapValue() { return WORD_WRAP ? "on" : "off"; }
function wrapBtnHTML() {
  return `<button class="btn ghost sm wrap-btn ${WORD_WRAP ? "on" : ""}" id="wrapBtn" title="Toggle line wrapping">Wrap</button>`;
}
// Monaco's diff editor forces the original ("before") side's wrapping off while it
// shows the diff inline (a narrow pane), and never restores it when the pane
// widens back to side by side, leaving that side unwrapped. Re-set it whenever
// the original editor's layout changes. Inline mode shrinks it to a sliver of
// line numbers, so its width tells the two modes apart.
const SIDE_BY_SIDE_MIN_WIDTH = 100;
function syncOriginalWrap() {
  if (!diffEditor) return;
  const orig = diffEditor.getOriginalEditor();
  // Inline mode sets both overrides to "off"; side by side, "inherit" lets wordWrap decide.
  const want = orig.getLayoutInfo().width > SIDE_BY_SIDE_MIN_WIDTH ? "inherit" : "off";
  const raw = orig.getRawOptions();
  if (raw.wordWrapOverride1 !== want || raw.wordWrapOverride2 !== want) {
    orig.updateOptions({ wordWrapOverride1: want, wordWrapOverride2: want });
  }
}
function applyWrap() {
  const opts = { wordWrap: wrapValue() };
  if (diffEditor) {
    diffEditor.getModifiedEditor().updateOptions(opts); diffEditor.getOriginalEditor().updateOptions(opts);
    syncOriginalWrap();
  }
  if (plainEditor) plainEditor.updateOptions(opts);
  const btn = document.getElementById("wrapBtn");
  if (btn) btn.classList.toggle("on", WORD_WRAP);
}
function toggleWrap() {
  WORD_WRAP = !WORD_WRAP;
  try { localStorage.setItem("prr.wrap", WORD_WRAP ? "1" : "0"); } catch (_e) { /* not persisted */ }
  applyWrap();
}
function bindWrapBtn() {
  const btn = document.getElementById("wrapBtn");
  if (btn) btn.addEventListener("click", toggleWrap);
}

// Track Monaco models so the Python hover/definition providers can map a model
// back to its repo-relative path + side ("head" content is intelligence-eligible).
let modelSeq = 0;
const MODEL_META = new Map();   // model.uri string -> { path, side }
let CREATED_MODELS = [];

// Pending review comments (PR-scoped, span multiple files) + view-zone bookkeeping.
let pendingComments = [];        // { path, line, side, body }
let CZ_MOD = [];                 // thread view-zone ids on the modified editor
let CZ_ORIG = [];                // thread view-zone ids on the original editor
const EXPANDED_THREADS = new Set();  // resolved thread ids the user unfolded
let VIEWER = "";
// "Ask an agent": per-line questions answered by a read-only local agent,
// shown inline at their line (separate view zones from review comments).
let ASK_QUESTIONS = [];          // saved question records for the current PR
let AZ_MOD = [];                 // ask view-zone ids on the modified editor
let AZ_ORIG = [];                // ask view-zone ids on the original editor
const ASK_POLLS = {};            // qid -> poll interval id, for running questions
function makeModel(content, path, side) {
  const uri = monaco.Uri.parse("pr://" + (modelSeq++) + "/" + encodeURI(path));
  const model = monaco.editor.createModel(content, langFor(path), uri);
  MODEL_META.set(model.uri.toString(), { path, side });
  CREATED_MODELS.push(model);
  return model;
}

async function openDetail(repo, number) {
  const [owner, name] = repo.split("/");
  document.getElementById("list").classList.add("hidden");
  const d = document.getElementById("detail");
  d.classList.remove("hidden");
  d.innerHTML = '<div class="loading-note">Fetching the code for this pull request…</div>';
  document.getElementById("brandctx").textContent = repo + " #" + number;
  // All four start together: the conversation and the stored questions need
  // nothing from the PR fetch, and waiting for it before asking for them added
  // their round trips to a wait that is already the longest in the app. The two
  // optional ones keep their own fallbacks -- neither is worth failing an open
  // over, which is why they are caught individually rather than by the Promise.
  const empty = { comments: [], reviews: [], review_comments: [] };
  const pending = [
    api(`api/pr/${owner}/${name}/${number}`),
    loadMonaco(),
    api(`api/pr/${owner}/${name}/${number}/conversation`).catch(() => empty),
    api(`api/pr/${owner}/${name}/${number}/questions`).catch(() => ({ questions: [] })),
    api(`api/pr/${owner}/${name}/${number}/drafts`).catch(() => ({ comments: [] })),
  ];
  let data, conversation, questions, savedDrafts;
  try {
    [data, , conversation, questions, savedDrafts] = await Promise.all(pending);
  } catch (e) {
    d.innerHTML = `<div class="err-note" style="margin:22px">Couldn't open this PR: ${esc(e.message)}</div>
      <div style="margin:0 22px"><button class="btn" id="backErr">&larr; Back</button></div>`;
    document.getElementById("backErr").addEventListener("click", closeDetail);
    return;
  }
  DETAIL = data;
  DETAIL.allFiles = DETAIL.files;
  DETAIL.since = null;
  DETAIL.sinceWithBase = false;
  pendingComments = savedDrafts.comments || [];
  DETAIL.conversation = conversation;
  ASK_QUESTIONS = questions.questions || [];
  // Opening the PR recorded this visit, so the list's copy of your marks gets
  // the fresh entry too.
  if (DETAIL.pr.marks) MARKS[keyFor(repo, number)] = DETAIL.pr.marks;
  // The list's head can be commits behind this fetch; carry the new one over so
  // a mark made here reads as current back on the list, not "changed since".
  const listed = STATUS_CACHE[keyFor(repo, number)];
  if (listed && DETAIL.pr.head_sha) listed.head_sha = DETAIL.pr.head_sha;
  renderDetailShell();
  updateReviewBar();  // saved drafts from an earlier visit
  // New commits since you marked the code reviewed: open on just those.
  const reviewed = (DETAIL.pr.marks || {}).reviewed;
  if (reviewed && reviewed.sha !== DETAIL.pr.head_sha) applySince(reviewed.sha);
  else if (DETAIL.files.length) selectChangedFile(changedFilesInTreeOrder()[0].path);
}

// The draft/open state pill (carries id="stateBadge" so it can be swapped in
// place after a draft <-> ready flip). Shared by statusBadges and the header
// refresh so the two never drift.
function stateBadgeHTML(pr) {
  return pr.state === "draft"
    ? '<span class="statusbadge" id="stateBadge"><span class="dot idle"></span>Draft</span>'
    : '<span class="statusbadge" id="stateBadge"><span class="dot ok"></span>Open</span>';
}

function statusBadges(pr) {
  const ci = `<span class="statusbadge"><span class="dot ${COLOR[pr.ci.verdict]}"></span>CI ${pr.ci.verdict}</span>`;
  const rev = `<span class="statusbadge"><span class="dot ${COLOR[pr.review_decision]}"></span>${REVLABEL[pr.review_decision]}</span>`;
  const conflict = pr.has_conflicts ? '<span class="statusbadge" style="color:var(--danger)"><span class="dot danger"></span>Conflicts</span>' : "";
  return stateBadgeHTML(pr) + ci + rev + conflict;
}

function detailActionsHTML(pr) {
  const parts = [];
  if (pr.state === "draft") {
    parts.push('<button class="btn primary sm" id="actReady">Mark ready for review</button>');
  } else {
    const blocked = mergeBlockedReason(pr);
    parts.push(`<button class="btn primary sm" id="actMerge"${blocked ? ` disabled title="${attr(blocked)}"` : ""}>Merge</button>`);
    parts.push('<button class="btn ghost sm" id="actDraft">Convert to draft</button>');
  }
  // Your own review progress, as two toggles. On means marked at this commit;
  // a mark from an older commit reads as such and marks this one when clicked.
  const markBtn = (kind, id, name) => {
    const mark = (pr.marks || {})[kind];
    const state = !mark ? null : mark.sha === pr.head_sha ? "current" : "stale";
    if (state === "current") {
      return `<button class="btn sm mkbtn on" id="${id}" title="Marked ${attr(name.toLowerCase())} ${attr(relTime(mark.at))} ago -- click to unmark"><svg class="mk-check" viewBox="0 0 16 16" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8.5 6.5 12 13 4.5"/></svg>${esc(name)}</button>`;
    }
    const title = state === "stale" ? `You marked an older commit ${name.toLowerCase()}; new commits have landed since` : "";
    return `<button class="btn sm mkbtn ${state === "stale" ? "stale" : ""}" id="${id}"${title ? ` title="${attr(title)}"` : ""}>Mark ${esc(name.toLowerCase())}${state === "stale" ? " again" : ""}</button>`;
  };
  parts.push(`<span class="mk-btns">${markBtn("reviewed", "actMarkReviewed", "Code reviewed")}${markBtn("tested", "actMarkTested", "Tested")}</span>`);
  const offer = backToWorkOffer(pr);
  if (offer === "take") parts.push('<button class="btn ghost sm" id="actBackToWork" title="Making more changes: it leaves In review until you post it in the review channel again">Take out of review</button>');
  else if (offer === "undo") parts.push('<button class="btn ghost sm" id="actBackToReview" title="You took this out of review; undo that">Put back in review</button>');
  const paseo = paseoAction(pr);
  parts.push(`<button class="btn ghost sm" id="actPaseo"${paseo.target ? "" : " disabled"} title="${attr(paseo.title)}">Open in Paseo</button>`);
  const fix = conflictFixAction(pr, pr);
  if (fix) parts.push(`<button class="btn ghost sm" id="actFixConflicts"${fix.target ? "" : " disabled"} title="${attr(fix.title)}">Fix conflicts in Paseo</button>`);
  parts.push('<button class="btn ghost sm" id="actCopyLink">Copy link</button>');
  parts.push('<button class="btn danger sm" id="actClose">Close</button>');
  return `<span class="detail-actions">${parts.join("")}</span>`;
}

function bindDetailActions(pr) {
  const merge = document.getElementById("actMerge");
  if (merge) merge.addEventListener("click", async () => { if (await actionMerge(pr.repo, pr.number, pr)) closeDetail(); });
  const ready = document.getElementById("actReady");
  if (ready) ready.addEventListener("click", () => withButtonLoading(ready, "Marking ready…", () => actionSetDraft(pr.repo, pr.number, false)));
  const draft = document.getElementById("actDraft");
  if (draft) draft.addEventListener("click", () => withButtonLoading(draft, "Converting…", () => actionSetDraft(pr.repo, pr.number, true)));
  for (const [id, kind] of [["actMarkReviewed", "reviewed"], ["actMarkTested", "tested"]]) {
    const btn = document.getElementById(id);
    if (!btn) continue;
    const on = !btn.classList.contains("on");
    btn.addEventListener("click", () => withButtonLoading(btn, "Saving…", () => actionSetMark(pr.repo, pr.number, kind, on)));
  }
  for (const [id, on] of [["actBackToWork", true], ["actBackToReview", false]]) {
    const btn = document.getElementById(id);
    if (btn) btn.addEventListener("click", () => withButtonLoading(btn, "Saving…", () => actionBackToWork(pr.repo, pr.number, on)));
  }
  const paseo = document.getElementById("actPaseo");
  if (paseo) paseo.addEventListener("click", () => openInPaseo(pr));
  const fix = document.getElementById("actFixConflicts");
  if (fix) fix.addEventListener("click", () => actionFixConflicts(pr, pr));
  const copy = document.getElementById("actCopyLink");
  if (copy) copy.addEventListener("click", () => copyText(pr.url));
  const close = document.getElementById("actClose");
  if (close) close.addEventListener("click", async () => { if (await actionClose(pr.repo, pr.number)) closeDetail(); });
}

// After a draft <-> ready flip, refresh just the header's action buttons and the
// state badge in place (re-rendering the whole shell would drop the open file).
function refreshHeaderActions() {
  if (!DETAIL) return;
  const pr = DETAIL.pr;
  const actions = document.querySelector(".detail-actions");
  if (actions) { actions.outerHTML = detailActionsHTML(pr); bindDetailActions(pr); }
  const badge = document.getElementById("stateBadge");
  if (badge) badge.outerHTML = stateBadgeHTML(pr);
}

function renderDetailShell() {
  const pr = DETAIL.pr;
  const conv = DETAIL.conversation || { comments: [], reviews: [], review_comments: [] };
  const convCount = conversationItemCount(conv);
  const d = document.getElementById("detail");
  // The shell always opens on the files tab, so clear any scroll mode a
  // previously-open PR left behind.
  d.classList.remove("scrolls");
  d.innerHTML = `
    <div class="detail-head">
      <div class="detail-title-row"><a class="backlink" id="backBtn" title="All pull requests">&larr;</a>
        <h2 class="detail-title" id="dtitle">${esc(pr.title)}</h2>
        <button class="btn ghost sm" id="editTitleBtn">Edit title</button>
        ${detailActionsHTML(pr)}<a class="gh-link" href="${attr(pr.url)}" target="_blank" rel="noopener">GitHub &#8599;</a></div>
      <pre class="types-log" id="typesLog" hidden></pre>
    </div>
    <div class="detail-tabs">
      <button class="dtab on" data-dtab="files">Files changed <span class="tcount">${DETAIL.files.length}</span></button>
      <button class="dtab" data-dtab="conversation">Conversation <span class="tcount">${convCount}</span></button>
      <div class="detail-sub">${statusBadges(pr)}
        <span class="branchpair">${esc(pr.head)} &rarr; ${esc(pr.base)}</span>
        ${sinceSelectHTML(pr)}
        <span class="diffstat"><span class="add">+${pr.diffstat.additions}</span> <span class="del">&minus;${pr.diffstat.deletions}</span> &middot; ${pr.diffstat.changed_files} files</span>
        <span class="types-pill" id="typesPill" hidden></span>
      </div>
    </div>
    <div class="detail-body" id="pane-files">
      <div class="sidebar">
        <div class="sidebar-tabs">
          <button class="sidebar-tab on" data-stab="changed">Changed (${DETAIL.files.length})</button>
          <button class="sidebar-tab" data-stab="browse">All files</button>
        </div>
        <div class="sidebar-scroll" id="sb-changed">${changedFilesHTML()}</div>
        <div class="sidebar-scroll hidden" id="sb-browse">
          <input class="file-filter" id="fileFilter" placeholder="Filter files in this repo…" />
          <div id="browse-list" class="loading-note" style="padding:14px">Loading file tree…</div>
        </div>
      </div>
      <div class="editor-wrap">
        <div class="editor-bar" id="editorBar"><span class="epath">Select a file</span></div>
        <div id="editor"></div>
        <div class="refs-panel hidden" id="refsPanel"></div>
      </div>
    </div>
    <div class="conv-pane hidden" id="pane-conversation"></div>`;
  d.querySelector("#backBtn").addEventListener("click", closeDetail);
  d.querySelectorAll(".sidebar-tab").forEach(t => t.addEventListener("click", () => switchSidebar(t.dataset.stab)));
  d.querySelectorAll("#sb-changed .fitem").forEach(it => it.addEventListener("click", () => selectChangedFile(it.dataset.path)));
  wireChangedTree(d.querySelector("#sb-changed"));
  d.querySelectorAll(".dtab").forEach(t => t.addEventListener("click", () => switchDetailTab(t.dataset.dtab)));
  // onclick, not addEventListener: editTitle swaps this same slot for its save handler, and a
  // listener added alongside would re-run editTitle on the save click, posting the old title.
  d.querySelector("#editTitleBtn").onclick = editTitle;
  bindDetailActions(pr);
  bindSinceSelect();
  renderConversation();
  refreshTypesPill();
}

// ---- changes since an earlier version of the PR ----
// Every time you open a PR its head commit is recorded, and each of your marks
// keeps the commit it was made at. Any of those can stand in for the base, so
// the diff shows only what changed since then -- after new commits land on a PR
// you already reviewed, that is exactly the part left to read.
function sinceOptions(pr) {
  const m = pr.marks || {};
  const seen = new Set([pr.head_sha]);
  const opts = [];
  const add = (sha, at, label) => {
    if (!sha || seen.has(sha)) return;
    seen.add(sha);
    opts.push({ sha, at, label });
  };
  if (m.reviewed) add(m.reviewed.sha, m.reviewed.at, "you marked it code reviewed");
  if (m.tested) add(m.tested.sha, m.tested.at, "you marked it tested");
  // Newest first. The visit just recorded is this very commit, already excluded.
  (m.visits || []).slice().reverse().forEach((v) => add(v.sha, v.at, "the version you saw"));
  return opts;
}
function sinceSelectHTML(pr) {
  const opts = sinceOptions(pr);
  if (!opts.length) return "";
  return `<label class="since-wrap" title="Diff against an earlier version of this PR instead of its base branch">
    <select id="sinceSel" class="since-sel">
      <option value="">All changes (vs ${esc(pr.base)})</option>
      ${opts.map(o => `<option value="${attr(o.sha)}">Since ${esc(o.label)} ${esc(relTime(o.at))} ago &middot; ${esc(o.sha.slice(0, 7))}</option>`).join("")}
    </select></label><button class="since-base" id="sinceBaseBtn" hidden></button>`;
}
function bindSinceSelect() {
  const sel = document.getElementById("sinceSel");
  if (sel) sel.addEventListener("change", () => applySince(sel.value));
  const btn = document.getElementById("sinceBaseBtn");
  if (btn) btn.addEventListener("click", () => {
    if (!DETAIL.since) return;
    DETAIL.sinceWithBase = !DETAIL.sinceWithBase;
    applySince(DETAIL.since.sha, activeFile);
  });
}
// Between two looks the branch may have taken in its base (a merge from main or
// a rebase). Its changes are kept out of the "since" diff unless asked for; the
// switch shows only when the base did move in between.
function renderSinceBaseBtn() {
  const btn = document.getElementById("sinceBaseBtn");
  if (!btn) return;
  const since = DETAIL.since;
  const pr = DETAIL.pr;
  btn.hidden = !(since && since.baseMoved);
  if (btn.hidden) return;
  const shown = DETAIL.sinceWithBase;
  btn.classList.toggle("on", shown);
  btn.textContent = shown ? `Showing ${pr.base}'s changes` : `${pr.base}'s changes hidden`;
  btn.title = shown
    ? `This diff also shows what landed on ${pr.base} in between. Click to show only this PR's own changes.`
    : `${pr.base} moved since then; its changes are left out so you see only this PR's. Click to show them too.`;
}
function renderChangedList(keepPath) {
  renderSinceBaseBtn();
  const sb = document.getElementById("sb-changed");
  if (!sb) return;
  sb.innerHTML = DETAIL.files.length ? changedFilesHTML()
    : '<div class="loading-note" style="padding:14px">None of this PR\'s files changed since then.</div>';
  sb.querySelectorAll(".fitem").forEach(it => it.addEventListener("click", () => selectChangedFile(it.dataset.path)));
  wireChangedTree(sb);
  const tab = document.querySelector('.sidebar-tab[data-stab="changed"]');
  if (tab) tab.textContent = `Changed (${DETAIL.files.length})`;
  const count = document.querySelector('.dtab[data-dtab="files"] .tcount');
  if (count) count.textContent = DETAIL.files.length;
  const keep = keepPath && DETAIL.files.find(f => f.path === keepPath);
  if (DETAIL.files.length) selectChangedFile(keep ? keepPath : changedFilesInTreeOrder()[0].path);
  else {
    disposeEditors();
    document.getElementById("editorBar").innerHTML = '<span class="epath">No changes</span>';
    document.getElementById("editor").innerHTML = '<div class="editor-empty"><div class="inner">Nothing in this PR\'s files changed since that version.</div></div>';
  }
}
async function applySince(sha, keepPath) {
  const detail = DETAIL;
  const sel = document.getElementById("sinceSel");
  if (sel && sel.value !== sha) sel.value = sha;
  if (!sha) {
    detail.since = null;
    detail.files = detail.allFiles;
    renderChangedList();
    return;
  }
  const opt = sinceOptions(detail.pr).find(o => o.sha === sha);
  const pr = detail.pr;
  const [owner, name] = pr.repo.split("/");
  const sb = document.getElementById("sb-changed");
  if (sb) sb.innerHTML = '<div class="loading-note" style="padding:14px">Fetching the earlier version…</div>';
  let result;
  try {
    const qs = new URLSearchParams({
      from: sha, head_sha: pr.head_sha, head_repo: pr.head_repo, base_sha: pr.base_sha,
      merge_base_sha: pr.merge_base_sha || "",
    });
    if (detail.sinceWithBase) qs.set("with_base", "1");
    result = await api(`api/pr/${owner}/${name}/${pr.number}/since?${qs.toString()}`);
  } catch (e) {
    if (DETAIL !== detail) return;
    flashNote("Couldn't show changes since then: " + e.message);
    applySince("");
    return;
  }
  // The PR was closed or another one opened while this was loading.
  if (DETAIL !== detail) return;
  const oldBase = result.old_base || "";
  detail.since = {
    sha, oldBase, baseMoved: !!oldBase && !!pr.merge_base_sha && oldBase !== pr.merge_base_sha,
    label: opt ? `${opt.label} ${relTime(opt.at)} ago` : sha.slice(0, 7),
  };
  detail.files = result.files;
  renderChangedList(keepPath);
}

// ---- rich-types ("prepare") control ----
// A subtle pill in the detail header showing whether this repo has rich types
// (real type resolution for JavaScript/TypeScript and Python, including
// third-party libraries, and compiler-accurate C/C++), with a single opt-in that
// prepares every language the repo has.
let TYPES_POLL = null;
let TYPES_LAST_STATE = null;
function typesBase() {
  const pr = DETAIL.pr;
  const [owner, name] = pr.head_repo.split("/");
  return `api/repo/${owner}/${name}/${pr.head_sha}/prepare`;
}
function startTypesPoll() { if (!TYPES_POLL) TYPES_POLL = setInterval(refreshTypesPill, 2500); }
function stopTypesPoll() { if (TYPES_POLL) { clearInterval(TYPES_POLL); TYPES_POLL = null; } }

// Show the live install log while preparing (and on failure, so the error is
// visible); hide it once basic/ready.
// Render one log line, styled by its kind marker: "● " agent narration,
// "$ " a shell command, "» " another tool call, otherwise tool output.
function typesLogLineHTML(line) {
  if (line.startsWith("● ")) return `<span class="tl-text">${esc(line.slice(2))}</span>`;
  if (line.startsWith("$ ")) return `<span class="tl-cmd">${esc(line)}</span>`;
  if (line.startsWith("» ")) return `<span class="tl-call">${esc(line)}</span>`;
  return `<span class="tl-out">${esc(line)}</span>`;
}
function updateTypesLog(state, tail) {
  const box = document.getElementById("typesLog");
  if (!box) return;
  if (state === "installing" || state === "failed") {
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 24;
    if (tail) box.innerHTML = tail.split("\n").map(typesLogLineHTML).join("\n");
    else box.textContent = state === "installing" ? "Starting…" : "";
    box.hidden = false;
    if (atBottom) box.scrollTop = box.scrollHeight;  // keep pinned to newest unless scrolled up
  } else {
    box.hidden = true;
    box.textContent = "";
  }
}

async function refreshTypesPill() {
  const pill = document.getElementById("typesPill");
  if (!pill || !DETAIL) return;
  let st;
  try { st = await api(`${typesBase()}/status`); } catch (e) { return; }
  const state = st.state || "absent";
  if (TYPES_LAST_STATE === "installing" && state === "ready") flashNote("Rich types are ready — hover to see resolved types.");
  TYPES_LAST_STATE = state;
  updateTypesLog(state, st.log_tail);
  pill.hidden = false;
  pill.className = "types-pill " + state;
  if (state === "ready") {
    pill.innerHTML = "Types: rich";
    pill.title = "Real type resolution (JavaScript/TypeScript, Python, C/C++) is active for this repo. Click to rebuild or clear.";
    pill.onclick = typesReadyMenu;
    stopTypesPoll();
  } else if (state === "installing") {
    pill.innerHTML = "Types: preparing…";
    pill.title = "Installing dependencies and starting a type server; this can take a few minutes.";
    pill.onclick = () => flashNote("Still preparing rich types…");
    startTypesPoll();
  } else if (state === "failed") {
    pill.innerHTML = "Types: setup failed";
    pill.title = (st.error || "Preparation failed") + " — click to retry.";
    pill.onclick = () => enableRichTypes(true);
    stopTypesPoll();
  } else {
    pill.innerHTML = 'Types: basic <span class="types-cta">Enable rich</span>';
    pill.title = "Basic syntax types. Enable rich types to set this repo up (JavaScript/TypeScript and Python dependencies, C/C++ build flags) and resolve real types, including third-party libraries.";
    pill.onclick = () => enableRichTypes(false);
    stopTypesPoll();
  }
}

// The models an agent here can run on: the chat app's picker, which the backend
// reads from the chat (models.py). Fetched once per page load; the backend keeps
// it fresh and falls back to its own copy when the chat doesn't answer.
let AGENT_MODELS_PROMISE = null;
function agentModels() {
  if (!AGENT_MODELS_PROMISE) {
    AGENT_MODELS_PROMISE = api("api/agent-models").catch(e => { AGENT_MODELS_PROMISE = null; throw e; });
  }
  return AGENT_MODELS_PROMISE;
}
// <option>s for the models, preselecting the last pick stored under ``key`` --
// or the default when there is none or it names a model no longer offered.
async function agentModelOptions(key) {
  const offered = await agentModels();
  let stored = null;
  try { stored = localStorage.getItem(key); } catch (_e) { /* not persisted */ }
  const selected = offered.models.some(m => m.id === stored) ? stored : offered.default;
  return offered.models.map(m => `<option value="${attr(m.id)}"${m.id === selected ? " selected" : ""}>${esc(m.label)}${m.id === offered.default ? " (default)" : ""}</option>`).join("");
}
async function enableRichTypes(isRetry) {
  // Use the in-app modal, not window.confirm() -- the app runs in a sandboxed
  // iframe (no allow-modals), so confirm()/alert()/prompt() are ignored.
  let opts;
  try { opts = await agentModelOptions("prr.typesModel"); }
  catch (e) { flashNote("Couldn't load the model list: " + e.message); return; }
  const model = await confirmDialog({
    title: "Enable rich types?",
    message: "This launches an agent that sets this repo up for real type resolution: it installs JavaScript/TypeScript and Python dependencies (running their install scripts) and works out how C/C++ code is compiled, so hover and go-to-definition resolve exactly, including third-party libraries. It can take a few minutes and uses your Claude usage.",
    confirmLabel: "Enable",
    extraHTML: `<label class="modal-field">Model for the setup agent
      <select data-modal-input>${opts}</select></label>`,
  });
  if (!model) return;
  try { localStorage.setItem("prr.typesModel", model); } catch (_e) { /* not persisted */ }
  try { await api2(typesBase(), { model, force: !!isRetry }); }
  catch (e) { flashNote("Couldn't start: " + e.message); return; }
  flashNote("Preparing rich types — installing dependencies…");
  refreshTypesPill();
}

function typesReadyMenu() {
  flashAction("Rich types are active for this repo.", "Clear", async () => {
    try { await api2(`${typesBase()}/clear`, {}); flashNote("Cleared prepared data."); TYPES_LAST_STATE = null; refreshTypesPill(); }
    catch (e) { flashNote("Clear failed: " + e.message); }
  });
}

// The two tabs want opposite scroll models. Files is an editor layout: the
// panes size themselves to the window and scroll internally, so the page must
// not scroll at all. Conversation is a document: the page itself scrolls, so
// the title row travels away with the content and only the tab strip stays
// pinned -- which is where the reading room comes from. ``scrolls`` is the
// switch between the two (see app.css).
function switchDetailTab(which) {
  document.querySelectorAll(".dtab").forEach(t => t.classList.toggle("on", t.dataset.dtab === which));
  document.getElementById("pane-files").classList.toggle("hidden", which !== "files");
  document.getElementById("pane-conversation").classList.toggle("hidden", which !== "conversation");
  const d = document.getElementById("detail");
  d.classList.toggle("scrolls", which === "conversation");
  if (which === "conversation") d.scrollTop = 0;
}

// ---- conversation: comments, reviews, title/description editing ----
// GitHub-flavored markdown (tables, task lists, strikethrough, autolinks, raw HTML like
// <details>) for PR descriptions, comments and reviews. marked parses; DOMPurify strips
// anything executable, since bodies are written by whoever opened or commented on the PR.
const REPO_FILE_IMG = /^https:\/\/(github\.com\/[\w.-]+\/[\w.-]+\/(blob|raw)\/|raw\.githubusercontent\.com\/)/;
function renderMarkdown(s) {
  if (!window.marked || !window.DOMPurify) return mdFallback(s);
  const html = marked.parse(s || "", { gfm: true, breaks: true });
  const frag = DOMPurify.sanitize(html, { RETURN_DOM_FRAGMENT: true, ADD_ATTR: ["target"] });
  frag.querySelectorAll("a[href]").forEach(a => { a.target = "_blank"; a.rel = "noopener noreferrer"; });
  frag.querySelectorAll("img").forEach(img => {
    img.loading = "lazy"; img.referrerPolicy = "no-referrer";
    // A screenshot committed to a private repo only loads for a browser signed in to GitHub;
    // the service reads it with the user's access instead (api/repo-image).
    if (REPO_FILE_IMG.test(img.getAttribute("src") || "")) img.src = `api/repo-image?url=${encodeURIComponent(img.getAttribute("src"))}`;
  });
  frag.querySelectorAll("table").forEach(t => {
    const gallery = imageTableGallery(t);
    if (gallery) { t.replaceWith(gallery); return; }
    const wrap = document.createElement("div"); wrap.className = "md-table";
    t.replaceWith(wrap); wrap.appendChild(t);
  });
  const box = document.createElement("div");
  box.className = "md"; box.appendChild(frag);
  return box.outerHTML;
}
// ---- image-table galleries ----
// PR descriptions often lay screenshots out as a table: a header row of captions
// ("Before | After | While asking") over a row of images. As a table every image
// is squeezed onto one line; shown as a gallery each gets a readable size, its
// caption as a label, and a click opens it full screen. A table qualifies when
// it holds at least two images and every body cell is images only, empty, or a
// text label in the first column (the row's name, for a grid of screenshots).
function cellImages(cell) {
  const imgs = [...cell.querySelectorAll("img")];
  const textless = cell.textContent.trim() === "";
  return { imgs, imageOnly: imgs.length > 0 && textless, empty: imgs.length === 0 && textless };
}
function imageTableGallery(table) {
  const headers = [...table.querySelectorAll("thead th")].map(th => th.textContent.trim());
  const rows = [...table.querySelectorAll("tbody tr")];
  if (!rows.length) return null;
  const slides = [];
  for (const tr of rows) {
    const cells = [...tr.children];
    let rowLabel = "";
    for (let i = 0; i < cells.length; i++) {
      const c = cellImages(cells[i]);
      if (c.imageOnly) {
        for (const img of c.imgs) {
          const link = img.closest("a");
          slides.push({ img, href: link ? link.getAttribute("href") : null,
                        caption: [rowLabel, headers[i] || ""].filter(Boolean).join(" · ") });
        }
      } else if (!c.empty) {
        if (i === 0 && c.imgs.length === 0) rowLabel = cells[i].textContent.trim();
        else return null;   // prose or mixed content: a real table, keep it
      }
    }
  }
  if (slides.length < 2) return null;
  const g = document.createElement("div");
  g.className = "md-gallery";
  const head = document.createElement("div"); head.className = "mg-head";
  const tabs = document.createElement("div"); tabs.className = "mg-tabs";
  const track = document.createElement("div"); track.className = "mg-track";
  slides.forEach((s, i) => {
    const label = s.caption || `Image ${i + 1}`;
    const tab = document.createElement("button");
    tab.type = "button"; tab.className = "mg-tab" + (i === 0 ? " on" : ""); tab.dataset.mgGo = String(i);
    tab.innerHTML = `<span class="mg-n">${i + 1}</span>`;
    tab.appendChild(document.createTextNode(label));
    tabs.appendChild(tab);
    const fig = document.createElement("figure"); fig.className = "mg-slide"; fig.dataset.mgIdx = String(i);
    const img = s.img.cloneNode(false);
    img.removeAttribute("width"); img.removeAttribute("height"); img.removeAttribute("style");
    img.alt = img.alt || label; img.dataset.mgOpen = String(i);
    const frame = document.createElement("div"); frame.className = "mg-frame"; frame.appendChild(img);
    const cap = document.createElement("figcaption");
    cap.textContent = label;
    fig.append(frame, cap);
    track.appendChild(fig);
  });
  const nav = document.createElement("div"); nav.className = "mg-nav";
  nav.innerHTML = `<button type="button" class="mg-arrow" data-mg-step="-1" title="Previous">&#8249;</button>`
    + `<button type="button" class="mg-arrow" data-mg-step="1" title="Next">&#8250;</button>`;
  head.append(tabs, nav);
  g.append(head, track);
  return g;
}
function galleryScrollTo(g, i) {
  const slides = g.querySelectorAll(".mg-slide");
  i = Math.max(0, Math.min(slides.length - 1, i));
  const track = g.querySelector(".mg-track");
  track.scrollTo({ left: slides[i].offsetLeft - track.offsetLeft, behavior: "smooth" });
  galleryMark(g, i);
}
function galleryMark(g, i) {
  g.querySelectorAll(".mg-tab").forEach((t, k) => t.classList.toggle("on", k === i));
  g.dataset.mgAt = String(i);
}
function galleryCurrent(g) {
  const track = g.querySelector(".mg-track");
  const slides = [...g.querySelectorAll(".mg-slide")];
  let best = 0, bestD = Infinity;
  slides.forEach((s, k) => {
    const d = Math.abs(s.offsetLeft - track.offsetLeft - track.scrollLeft);
    if (d < bestD) { bestD = d; best = k; }
  });
  return best;
}
// Full-screen viewer over one gallery's images, stepped with the arrows or keys.
let LIGHTBOX = null;   // { g, i, el }
function lightboxOpen(g, i) {
  const el = document.createElement("div");
  el.className = "mg-lightbox";
  el.innerHTML = `<div class="mg-lb-top"><span class="mg-lb-cap"></span><span class="mg-lb-count"></span>
      <a class="mg-lb-raw" target="_blank" rel="noopener noreferrer">Open original &#8599;</a>
      <button type="button" class="mg-lb-close" title="Close (Esc)">&times;</button></div>
    <button type="button" class="mg-lb-arrow prev" title="Previous">&#8249;</button>
    <div class="mg-lb-stage"><img alt=""></div>
    <button type="button" class="mg-lb-arrow next" title="Next">&#8250;</button>`;
  document.body.appendChild(el);
  LIGHTBOX = { g, i, el };
  el.addEventListener("click", (e) => {
    if (e.target.closest(".mg-lb-close") || e.target === el || e.target.classList.contains("mg-lb-stage")) lightboxClose();
    else if (e.target.closest(".mg-lb-arrow.prev")) lightboxStep(-1);
    else if (e.target.closest(".mg-lb-arrow.next")) lightboxStep(1);
  });
  lightboxShow();
}
function lightboxShow() {
  const { g, i, el } = LIGHTBOX;
  const slides = g.querySelectorAll(".mg-slide");
  const img = slides[i].querySelector("img");
  const cap = slides[i].querySelector("figcaption").textContent;
  el.querySelector(".mg-lb-stage img").src = img.currentSrc || img.src;
  el.querySelector(".mg-lb-stage img").alt = cap;
  el.querySelector(".mg-lb-cap").textContent = cap;
  el.querySelector(".mg-lb-count").textContent = `${i + 1} / ${slides.length}`;
  el.querySelector(".mg-lb-raw").href = img.src;
  el.querySelector(".prev").disabled = i === 0;
  el.querySelector(".next").disabled = i === slides.length - 1;
}
function lightboxStep(d) {
  const n = LIGHTBOX.g.querySelectorAll(".mg-slide").length;
  const i = Math.max(0, Math.min(n - 1, LIGHTBOX.i + d));
  if (i === LIGHTBOX.i) return;
  LIGHTBOX.i = i;
  lightboxShow();
  galleryScrollTo(LIGHTBOX.g, i);   // the gallery follows, so closing lands where you were
}
function lightboxClose() {
  if (!LIGHTBOX) return;
  LIGHTBOX.el.remove();
  LIGHTBOX = null;
}
// Rendered markdown is inserted as HTML strings, so galleries are driven by
// delegated listeners rather than handlers bound at render time.
document.addEventListener("click", (e) => {
  const g = e.target.closest && e.target.closest(".md-gallery");
  if (!g) return;
  const go = e.target.closest("[data-mg-go]");
  if (go) { galleryScrollTo(g, Number(go.dataset.mgGo)); return; }
  const step = e.target.closest("[data-mg-step]");
  if (step) { galleryScrollTo(g, galleryCurrent(g) + Number(step.dataset.mgStep)); return; }
  const open = e.target.closest("[data-mg-open]");
  if (open) { e.preventDefault(); lightboxOpen(g, Number(open.dataset.mgOpen)); }
});
document.addEventListener("scroll", (e) => {
  const track = e.target;
  if (!(track instanceof Element) || !track.classList.contains("mg-track")) return;
  const g = track.closest(".md-gallery");
  const i = galleryCurrent(g);
  if (String(i) !== g.dataset.mgAt) galleryMark(g, i);
}, true);
document.addEventListener("keydown", (e) => {
  if (!LIGHTBOX) return;
  if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); lightboxClose(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); lightboxStep(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); lightboxStep(1); }
}, true);

// Used only if the bundled markdown libraries failed to load.
function mdFallback(s) {
  let h = esc(s);
  h = h.replace(/```([\s\S]*?)```/g, (m, c) => "<pre class=\"md-pre\">" + c.replace(/^\n/, "") + "</pre>");
  h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
  h = h.replace(/\n/g, "<br>");
  return h;
}
function avatarFor(user) {
  const bot = /\[bot\]$/.test(user);
  return `<span class="avatar-sm ${bot ? "bot" : ""}">${esc(user.replace(/\[bot\]$/, "").slice(0, 2).toUpperCase())}</span>`;
}
function reviewStateLabel(s) {
  return { APPROVED: "approved", CHANGES_REQUESTED: "changes requested", COMMENTED: "reviewed", DISMISSED: "dismissed" }[s] || (s || "").toLowerCase();
}

function renderConversation() {
  const pr = DETAIL.pr;
  const conv = DETAIL.conversation || { comments: [], reviews: [], review_comments: [] };
  const items = [];
  for (const c of conv.comments) items.push({ t: c.created_at, html: commentCard(c) });
  for (const r of conv.reviews) {
    if (!r.body && r.state === "COMMENTED") continue; // a bare "commented" review with no body is noise
    items.push({ t: r.submitted_at, html: reviewCard(r) });
  }
  for (const thread of reviewCommentThreads(conv)) {
    items.push({ t: thread.root.created_at, html: codeThreadCard(thread) });
  }
  items.sort((a, b) => new Date(a.t || 0) - new Date(b.t || 0));
  const pane = document.getElementById("pane-conversation");
  pane.innerHTML = `<div class="conv-col">
    ${descCard(pr)}
    ${items.map(i => i.html).join("")}
    <div class="composer-card">
      <div class="h">Add a comment</div>
      <textarea class="composer" id="generalComposer" placeholder="Leave a comment on this pull request…"></textarea>
      <div class="composer-actions"><span class="status" id="generalStatus"></span>
        <button class="btn primary" id="generalSubmit">Comment</button></div>
    </div>
  </div>`;
  // onclick for the same reason as #editTitleBtn: editDesc swaps this slot for its save handler.
  pane.querySelector("#editDescBtn").onclick = editDesc;
  pane.querySelector("#generalSubmit").addEventListener("click", submitGeneralComment);
  pane.querySelectorAll(".ct-jump").forEach(btn => btn.addEventListener("click", () => {
    const card = btn.closest(".codethread");
    jumpToDiffLine(card.dataset.path, card.dataset.line ? +card.dataset.line : null, card.dataset.side);
  }));
  pane.querySelectorAll(".ct-resolve").forEach(btn => btn.addEventListener("click", () => {
    const resolve = btn.dataset.resolved !== "1";
    withButtonLoading(btn, resolve ? "Resolving…" : "Reopening…", () => setThreadResolved(btn.dataset.thread, resolve));
  }));
}

function descCard(pr) {
  return `<div class="cmt-card desc">
    <div class="chead">${avatarFor(pr.author)}<span class="who">${esc(pr.author)}</span><span class="when">opened this PR</span>
      <span class="spacer" style="flex:1"></span><button class="btn ghost sm" id="editDescBtn">Edit description</button></div>
    <div class="cbody" id="descBody">${pr.body ? renderMarkdown(pr.body) : '<span style="color:var(--faint)">No description.</span>'}</div>
  </div>`;
}
function commentCard(c) {
  return `<div class="cmt-card">
    <div class="chead">${avatarFor(c.user)}<span class="who">${esc(c.user)}</span><span class="when">${relTime(c.created_at)}</span></div>
    <div class="cbody">${renderMarkdown(c.body)}</div></div>`;
}
function reviewCard(r) {
  const st = (r.state || "").toLowerCase();
  return `<div class="cmt-card review">
    <div class="chead">${avatarFor(r.user)}<span class="who">${esc(r.user)}</span>
      <span class="pill ${st}">${reviewStateLabel(r.state)}</span><span class="when">${relTime(r.submitted_at)}</span></div>
    ${r.body ? `<div class="cbody">${renderMarkdown(r.body)}</div>` : ""}</div>`;
}

// ---- line-level (code-localized) review comments in the conversation view ----
// Group each root comment with its replies (linked by in_reply_to_id) into one
// thread, anchored at the root's file/line/diff snippet -- mirroring how GitHub
// surfaces code comments on the conversation page.
function reviewCommentThreads(conv) {
  const all = conv.review_comments || [];
  const byId = new Map(all.map(c => [c.id, c]));
  const rootOf = (c) => {
    let cur = c, guard = 0;
    while (cur.in_reply_to_id && byId.has(cur.in_reply_to_id) && guard++ < 100) cur = byId.get(cur.in_reply_to_id);
    return cur;
  };
  const threads = new Map();
  for (const c of all) {
    const root = rootOf(c);
    if (!threads.has(root.id)) threads.set(root.id, { root, comments: [] });
    threads.get(root.id).comments.push(c);
  }
  const out = [...threads.values()];
  for (const t of out) t.comments.sort((a, b) => new Date(a.created_at || 0) - new Date(b.created_at || 0));
  return out;
}

// The number the Conversation tab shows: one per rendered card -- issue
// comments, reviews with a body (or a non-"commented" verdict), and one per
// code-comment thread (not per individual reply, so it matches the cards shown).
function conversationItemCount(conv) {
  const comments = (conv.comments || []).length;
  const reviews = (conv.reviews || []).filter(r => r.body || r.state !== "COMMENTED").length;
  return comments + reviews + reviewCommentThreads(conv).length;
}

// The last few lines of a diff hunk (nearest the commented line), sign-colored.
function diffHunkSnippet(hunk, maxLines = 4) {
  if (!hunk) return "";
  let lines = hunk.split("\n");
  if (lines[0] && lines[0].startsWith("@@")) lines = lines.slice(1);
  lines = lines.slice(-maxLines);
  return lines.map(l => {
    const cls = l.startsWith("+") ? "add" : l.startsWith("-") ? "del" : "ctx";
    return `<span class="hl ${cls}">${esc(l) || " "}</span>`;
  }).join("");
}

// Resolve or reopen a review-comment thread (GraphQL), then refresh both the
// conversation pane and the in-diff view zones so the new state shows everywhere.
async function setThreadResolved(threadId, resolve) {
  const action = resolve ? "resolve" : "unresolve";
  try {
    await api2(`api/pr/${repoPath()}/${DETAIL.pr.number}/thread/${action}`, { thread_id: threadId });
  } catch (e) { flashNote("Couldn't " + action + " thread: " + e.message); return; }
  flashNote(resolve ? "Thread resolved" : "Thread reopened");
  await reloadConversation();
  if (activeFile) renderFileComments(activeFile);
}

function codeThreadCard(thread) {
  const root = thread.root;
  const loc = esc(root.path) + (root.line ? ":" + root.line : "");
  const resolved = !!root.is_resolved;
  const comments = thread.comments.map(c => `
    <div class="ct-cmt">
      <div class="chead">${avatarFor(c.user)}<span class="who">${esc(c.user)}</span><span class="when">${relTime(c.created_at)}</span></div>
      <div class="cbody">${renderMarkdown(c.body)}</div>
    </div>`).join("");
  // The resolve/unresolve control only appears when we know the thread's GraphQL
  // id (present once thread state has been fetched).
  const resolveBtn = root.thread_id
    ? `<button class="btn ghost sm ct-resolve" data-thread="${attr(root.thread_id)}" data-resolved="${resolved ? "1" : "0"}">${resolved ? "Unresolve" : "Resolve"}</button>`
    : "";
  return `<div class="cmt-card codethread ${resolved ? "resolved" : ""}" data-path="${attr(root.path)}" data-line="${root.line || ""}" data-side="${attr(root.side || "RIGHT")}">
    <div class="ct-loc">
      <span class="ct-file mono" title="${attr(root.path)}">${loc}</span>
      ${resolved ? '<span class="pill resolved">resolved</span>' : ""}
      <span class="spacer" style="flex:1"></span>
      ${resolveBtn}
      <button class="btn ghost sm ct-jump">View in diff &rarr;</button>
    </div>
    ${root.diff_hunk ? `<pre class="ct-snippet mono">${diffHunkSnippet(root.diff_hunk)}</pre>` : ""}
    <div class="ct-comments">${comments}</div>
  </div>`;
}

function revealDiffLine(line, side) {
  if (!diffEditor || !line) return;
  const ed = side === "LEFT" ? diffEditor.getOriginalEditor() : diffEditor.getModifiedEditor();
  ed.revealLineInCenter(line);
  ed.setPosition({ lineNumber: line, column: 1 });
  ed.focus();
}

// Jump from a conversation code-thread to that line in the Files tab.
function jumpToDiffLine(path, line, side) {
  switchDetailTab("files");
  if (DETAIL.files.some(f => f.path === path)) {
    switchSidebar("changed");
    Promise.resolve(selectChangedFile(path)).then(() => revealDiffLine(line, side));
  } else {
    switchSidebar("browse");
    Promise.resolve(openRepoFile(path, line));
  }
}

function editTitle() {
  const h = document.getElementById("dtitle");
  const btn = document.getElementById("editTitleBtn");
  const input = document.createElement("input");
  input.className = "detail-title-edit";
  input.id = "dtitle";
  input.value = DETAIL.pr.title;
  h.replaceWith(input);
  input.focus();
  btn.textContent = "Save title";
  btn.onclick = async () => {
    const newTitle = input.value.trim();
    if (!newTitle || newTitle === DETAIL.pr.title) { cancelTitleEdit(input); return; }
    btn.disabled = true; btn.textContent = "Saving…";
    try {
      await api2(`api/pr/${repoPath()}/${DETAIL.pr.number}/edit`, { title: newTitle });
      DETAIL.pr.title = newTitle;
      flashNote("Title updated on GitHub");
    } catch (e) { flashNote("Couldn't update title: " + e.message); }
    btn.disabled = false;
    cancelTitleEdit(input);
  };
}
function cancelTitleEdit(input) {
  const h = document.createElement("h2");
  h.className = "detail-title"; h.id = "dtitle"; h.textContent = DETAIL.pr.title;
  input.replaceWith(h);
  const btn = document.getElementById("editTitleBtn");
  btn.textContent = "Edit title"; btn.onclick = editTitle;
}

function editDesc() {
  const body = document.getElementById("descBody");
  const btn = document.getElementById("editDescBtn");
  const ta = document.createElement("textarea");
  ta.className = "desc-edit composer"; ta.id = "descBody"; ta.style.minHeight = "200px";
  ta.value = DETAIL.pr.body || "";
  body.replaceWith(ta);
  ta.focus();
  btn.textContent = "Save description";
  btn.onclick = async () => {
    btn.disabled = true; btn.textContent = "Saving…";
    try {
      await api2(`api/pr/${repoPath()}/${DETAIL.pr.number}/edit`, { body: ta.value });
      DETAIL.pr.body = ta.value;
      flashNote("Description updated on GitHub");
    } catch (e) { flashNote("Couldn't update description: " + e.message); }
    btn.disabled = false;
    renderConversation();
  };
}

async function submitGeneralComment() {
  const ta = document.getElementById("generalComposer");
  const status = document.getElementById("generalStatus");
  const btn = document.getElementById("generalSubmit");
  const body = ta.value.trim();
  if (!body) return;
  btn.disabled = true; status.textContent = "Posting…";
  try {
    await api2(`api/pr/${repoPath()}/${DETAIL.pr.number}/comment`, { body });
    await reloadConversation();
    flashNote("Comment posted to GitHub");
  } catch (e) { status.textContent = "Failed: " + e.message; btn.disabled = false; }
}

async function reloadConversation() {
  try {
    DETAIL.conversation = await api(`api/pr/${repoPath()}/${DETAIL.pr.number}/conversation`);
  } catch (e) { /* keep old */ }
  // refresh the conversation tab count + pane
  const conv = DETAIL.conversation;
  const convCount = conversationItemCount(conv);
  const tab = document.querySelector('.dtab[data-dtab="conversation"] .tcount');
  if (tab) tab.textContent = convCount;
  renderConversation();
}

function repoPath() { return DETAIL.pr.repo; }

// Count published review comments (code-localized, incl. replies) per file path,
// so the changed-files list can show how many comments each file carries.
function commentCountByPath() {
  const conv = DETAIL.conversation || { review_comments: [] };
  const counts = {};
  for (const c of (conv.review_comments || [])) {
    if (c.path) counts[c.path] = (counts[c.path] || 0) + 1;
  }
  return counts;
}

// The changed files as a folder tree, GitHub-style: folders first, then files,
// each alphabetical; a folder holding only one folder folds into it
// ("src/pr_review"), so deep paths don't spend a row per level.
function changedFilesTree(files) {
  const root = { dirs: new Map(), files: [] };
  for (const f of files) {
    const parts = f.path.split("/");
    let node = root;
    for (const part of parts.slice(0, -1)) {
      if (!node.dirs.has(part)) node.dirs.set(part, { dirs: new Map(), files: [] });
      node = node.dirs.get(part);
    }
    node.files.push(f);
  }
  const build = (node, prefix) => {
    const dirs = [...node.dirs.keys()].sort((a, b) => a.localeCompare(b)).map(name => {
      let child = node.dirs.get(name), label = name, path = prefix + name;
      while (child.files.length === 0 && child.dirs.size === 1) {
        const [only] = child.dirs.keys();
        label += "/" + only; path += "/" + only;
        child = child.dirs.get(only);
      }
      return { label, path, ...build(child, path + "/") };
    });
    const leaves = [...node.files].sort((a, b) => a.path.localeCompare(b.path));
    return { dirs, files: leaves };
  };
  return build(root, "");
}

// Files in the order the tree shows them, so "open the first file" opens the
// top row rather than whichever file GitHub listed first.
function changedFilesInTreeOrder() {
  const out = [];
  const walk = node => { node.dirs.forEach(walk); out.push(...node.files); };
  walk(changedFilesTree(DETAIL.files));
  return out;
}

// Folders the reviewer folded, by path; kept across re-renders of the same PR.
const COLLAPSED_DIRS = new Set();

function changedFileRowHTML(f, depth, counts, caretGap) {
  const stBadge = f.dropped
    ? '<span class="badge-st dropped" title="This PR no longer changes this file -- it is back to the base branch\'s version">x</span>'
    : ["added", "removed", "renamed"].includes(f.status)
      ? `<span class="badge-st ${f.status}">${f.status[0]}</span>` : "";
  const n = counts[f.path] || 0;
  const cmt = n
    ? `<span class="fcomments" title="${n} comment${n === 1 ? "" : "s"} on this file">&#128172; ${n}</span>`
    : "";
  const name = f.path.slice(f.path.lastIndexOf("/") + 1);
  // Files line up with the folder names beside them, past the folders' caret
  // (no gap when the PR has no folders at all).
  return `<div class="fitem" data-path="${attr(f.path)}" style="padding-left:${10 + depth * 14 + caretGap}px">
      ${stBadge}
      <span class="fpath fname" title="${attr(f.path)}">${esc(name)}</span>
      ${cmt}
      <span class="fstat"><span class="add">+${f.additions}</span> <span class="del">&minus;${f.deletions}</span></span>
    </div>`;
}

function changedFilesHTML() {
  const counts = commentCountByPath();
  const render = (node, depth) => node.dirs.map(d => {
    const closed = COLLAPSED_DIRS.has(d.path);
    return `<div class="fdir${closed ? " closed" : ""}" data-dir="${attr(d.path)}" title="${attr(d.path)}" style="padding-left:${10 + depth * 14}px">
        <span class="fcaret"></span><span class="fdname">${esc(d.label)}</span>
      </div>
      <div class="fdir-body"${closed ? " hidden" : ""}>${render(d, depth + 1)}</div>`;
  }).join("") + node.files.map(f => changedFileRowHTML(f, depth, counts, caretGap)).join("");
  const tree = changedFilesTree(DETAIL.files);
  const caretGap = tree.dirs.length ? 21 : 0;
  return render(tree, 0);
}

// Folder rows fold and unfold in place; file rows keep their own click wiring.
function wireChangedTree(container) {
  container.querySelectorAll(".fdir").forEach(row => row.addEventListener("click", () => {
    const closed = !row.classList.contains("closed");
    row.classList.toggle("closed", closed);
    row.nextElementSibling.hidden = closed;
    if (closed) COLLAPSED_DIRS.add(row.dataset.dir); else COLLAPSED_DIRS.delete(row.dataset.dir);
  }));
}

function switchSidebar(which) {
  document.querySelectorAll(".sidebar-tab").forEach(t => t.classList.toggle("on", t.dataset.stab === which));
  document.getElementById("sb-changed").classList.toggle("hidden", which !== "changed");
  document.getElementById("sb-browse").classList.toggle("hidden", which !== "browse");
  if (which === "browse") loadBrowseTree();
}

function setActiveFitem(container, path) {
  document.querySelectorAll(`#${container} .fitem`).forEach(it => it.classList.toggle("on", it.dataset.path === path));
  // A file opened from elsewhere (a comment, a reference) unfolds the folders it sits in.
  const row = document.querySelector(`#${container} .fitem.on`);
  for (let body = row && row.closest(".fdir-body"); body; body = body.parentElement.closest(".fdir-body")) {
    if (!body.hidden) continue;
    body.hidden = false;
    const head = body.previousElementSibling;
    head.classList.remove("closed");
    COLLAPSED_DIRS.delete(head.dataset.dir);
  }
}

function disposeEditors() {
  if (diffEditor) { diffEditor.dispose(); diffEditor = null; }
  if (plainEditor) { plainEditor.dispose(); plainEditor = null; }
  for (const m of CREATED_MODELS) { MODEL_META.delete(m.uri.toString()); m.dispose(); }
  CREATED_MODELS = [];
  CZ_MOD = []; CZ_ORIG = [];   // zones die with their editor
  AZ_MOD = []; AZ_ORIG = [];
  ZONES.clear();
  closeCommentDock();
  closeAskDock();
  document.getElementById("editor").innerHTML = "";
}

// ---- inline review line comments (view zones on the diff) ----
// A view zone's height is fixed in pixels, so it must be measured at the width
// the zone will actually render at -- the editor pane's content width, which in
// the side-by-side diff is about half the editor. Measuring any wider wraps the
// text into fewer lines than it really takes, and the overflow paints over the
// code below. Measures a clone so a zone already mounted in Monaco stays put.
function measureZoneHeight(node, editor) {
  const width = editor.getLayoutInfo().contentWidth || 400;
  const probe = document.createElement("div");
  probe.style.cssText = "position:absolute;visibility:hidden;left:-9999px;top:0;width:" + width + "px";
  document.body.appendChild(probe);
  const clone = node.cloneNode(true);
  clone.style.cssText = "";   // drop the height/position Monaco set on a mounted zone
  probe.appendChild(clone);
  const h = clone.offsetHeight;
  document.body.removeChild(probe);
  return h;
}

// zone id -> { editor, zone, node }, so a zone can be re-measured after its
// pane changes width or its content changes (a resolved thread expanding).
const ZONES = new Map();

// Monaco stretches a zone to the editor's scroll width, which on a file with
// long unwrapped lines runs thousands of pixels past the visible pane; cap it
// at the pane so the comment wraps where it can be read.
function capZoneWidth(node, editor) {
  node.style.maxWidth = editor.getLayoutInfo().contentWidth + "px";
}

function relayoutZone(id) {
  const rec = ZONES.get(id);
  if (!rec) return;
  capZoneWidth(rec.node, rec.editor);
  const h = measureZoneHeight(rec.node, rec.editor) + 2;
  if (h === rec.zone.heightInPx) return;
  rec.zone.heightInPx = h;
  rec.editor.changeViewZones((acc) => acc.layoutZone(id));
}

// Re-measure every zone in an editor when its width changes (window resize,
// sidebar toggle, word-wrap switch), coalesced to one pass per frame.
function watchZoneLayout(editor) {
  let width = editor.getLayoutInfo().contentWidth;
  let queued = false;
  editor.onDidLayoutChange((info) => {
    if (info.contentWidth === width || queued) return;
    width = info.contentWidth;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      for (const [id, rec] of ZONES) if (rec.editor === editor) relayoutZone(id);
    });
  });
}

function cmtNode(user, when, bodyHtml, pending) {
  const el = document.createElement("div");
  el.className = "cz-cmt";
  el.innerHTML = `<div class="h"><span class="who">${esc(user)}</span>` +
    (pending ? '<span class="pending">pending</span>' : `<span class="when">${esc(when)}</span>`) +
    `</div><div class="b">${bodyHtml}</div>`;
  return el;
}

// One line's comments. Several threads can start on the same line (one
// resolved, one still open), so each published thread gets its own block, its
// own fold, and its own Resolve button; new comments not yet submitted come last.
function threadNode(existing, pending) {
  const wrap = document.createElement("div");
  wrap.className = "cz";
  const threads = new Map();   // thread id (or comment id if unknown) -> comments
  for (const c of existing) {
    const k = c.thread_id || "c" + c.id;
    if (!threads.has(k)) threads.set(k, []);
    threads.get(k).push(c);
  }
  for (const comments of threads.values()) wrap.appendChild(threadBlock(wrap, comments));
  if (pending.length) {
    const t = document.createElement("div");
    t.className = "cz-thread";
    for (const c of pending) t.appendChild(cmtNode(VIEWER || "you", "", esc(c.body), true));
    wrap.appendChild(t);
  }
  return wrap;
}

function threadBlock(wrap, comments) {
  const block = document.createElement("div");
  block.className = "cz-th";
  const t = document.createElement("div");
  t.className = "cz-thread";
  for (const c of comments) t.appendChild(cmtNode(c.user, relTime(c.created_at), renderMarkdown(c.body), false));
  block.appendChild(t);
  // Resolve/unresolve control for a published thread (identified by its GraphQL
  // id); without one (thread state couldn't be read) there is no control.
  const root = comments.find(c => c.thread_id);
  if (!root) return block;
  const resolved = !!root.is_resolved;
  block.classList.toggle("resolved", resolved);
  // A resolved thread folds to one line so it stops pushing the code apart; a
  // click unfolds it (remembered per thread for the rest of the session).
  if (resolved) {
    const fold = document.createElement("div");
    fold.className = "cz-fold";
    const snippet = (comments[0].body || "").replace(/\s+/g, " ").trim();
    fold.innerHTML = `<span class="pill resolved">resolved</span>` +
      `<span class="who">${esc(comments[0].user)}</span>` +
      `<span class="snippet">${esc(snippet)}</span>` +
      (comments.length > 1 ? `<span class="count">${comments.length} comments</span>` : "") +
      `<span class="chev"></span>`;
    const setFolded = (folded) => {
      block.classList.toggle("folded", folded);
      fold.querySelector(".chev").textContent = folded ? "Show" : "Hide";
      fold.title = folded ? "Show this resolved thread" : "Hide this resolved thread";
    };
    setFolded(!EXPANDED_THREADS.has(root.thread_id));
    fold.onclick = () => {
      const folded = !block.classList.contains("folded");
      if (folded) EXPANDED_THREADS.delete(root.thread_id);
      else EXPANDED_THREADS.add(root.thread_id);
      setFolded(folded);
      relayoutZone(wrap.zoneId);
    };
    block.insertBefore(fold, t);
  }
  const bar = document.createElement("div");
  bar.className = "cz-resolve";
  bar.innerHTML = `${resolved ? '<span class="pill resolved">resolved</span>' : ""}<span class="spacer" style="flex:1"></span>`;
  const btn = document.createElement("button");
  btn.className = "btn ghost sm";
  btn.textContent = resolved ? "Unresolve" : "Resolve";
  btn.onclick = () => withButtonLoading(btn, resolved ? "Reopening…" : "Resolving…", () => setThreadResolved(root.thread_id, !resolved));
  bar.appendChild(btn);
  block.appendChild(bar);
  return block;
}

function clearZones(editor, ids) {
  editor.changeViewZones((acc) => { for (const id of ids) acc.removeZone(id); });
  for (const id of ids) ZONES.delete(id);
  ids.length = 0;
}

function addZone(editor, afterLine, node, ids) {
  const zone = { afterLineNumber: afterLine, heightInPx: measureZoneHeight(node, editor) + 2, domNode: node };
  editor.changeViewZones((acc) => {
    const id = acc.addZone(zone);
    ids.push(id);
    ZONES.set(id, { editor, zone, node });
    node.zoneId = id;   // a property, not a data- attribute: keeps the id's type for the ZONES lookup
  });
  capZoneWidth(node, editor);
}

function renderFileComments(path) {
  if (!diffEditor) return;
  const me = diffEditor.getModifiedEditor();
  const orig = diffEditor.getOriginalEditor();
  clearZones(me, CZ_MOD);
  clearZones(orig, CZ_ORIG);
  const conv = DETAIL.conversation || { review_comments: [] };
  const groups = {};
  for (const c of conv.review_comments.filter(c => c.path === path && c.line)) {
    const k = (c.side || "RIGHT") + ":" + c.line;
    (groups[k] = groups[k] || { existing: [], pending: [] }).existing.push(c);
  }
  for (const c of pendingComments.filter(c => c.path === path)) {
    const k = c.side + ":" + c.line;
    (groups[k] = groups[k] || { existing: [], pending: [] }).pending.push(c);
  }
  for (const k of Object.keys(groups)) {
    const side = k.slice(0, k.indexOf(":"));
    const line = +k.slice(k.indexOf(":") + 1);
    // Base-branch lines have no place on an earlier head's side (see selectChangedFile).
    if (side === "LEFT" && DETAIL.since) continue;
    const ed = side === "LEFT" ? orig : me;
    const ids = side === "LEFT" ? CZ_ORIG : CZ_MOD;
    addZone(ed, line, threadNode(groups[k].existing, groups[k].pending), ids);
  }
}

function attachCommentAction(editor, side) {
  editor.addAction({
    id: "pr-add-comment-" + side,
    label: "Add review comment on this line",
    contextMenuGroupId: "1_modification",
    contextMenuOrder: 0,
    run: (ed) => openCommentComposer(ed, ed.getPosition().lineNumber, side),
  });
}

// The composer is a normal DOM panel docked below the editor -- a textarea
// inside a Monaco view zone can't receive keyboard focus (Monaco intercepts it).
function openCommentComposer(editor, line, side) {
  closeCommentDock();
  const dock = document.createElement("div");
  dock.id = "commentDock";
  dock.className = "comment-dock";
  dock.innerHTML = `<div class="cd-head">Comment on <code>${esc(activeFile)}:${line}</code> · ${side === "LEFT" ? "old" : "new"} side
      <span class="spacer" style="flex:1"></span><button class="btn ghost sm" id="cdCancel">Cancel</button></div>
    <textarea class="composer" id="cdText" placeholder="Comment on this line…"></textarea>
    <div class="composer-actions"><button class="btn primary sm" id="cdAdd">Add to review</button></div>`;
  document.querySelector(".editor-wrap").appendChild(dock);
  // The pending-review bar is fixed to the bottom of the editor area; lift the
  // dock above it so its "Add to review" button isn't hidden behind the bar.
  const reviewBar = document.getElementById("reviewBar");
  if (reviewBar) dock.style.marginBottom = reviewBar.offsetHeight + 10 + "px";
  const ta = dock.querySelector("#cdText");
  ta.focus();
  dock.querySelector("#cdCancel").onclick = closeCommentDock;
  dock.querySelector("#cdAdd").onclick = () => {
    const body = ta.value.trim();
    if (!body) { closeCommentDock(); return; }
    pendingComments.push({ path: activeFile, line, side, body });
    saveDrafts();
    closeCommentDock();
    renderFileComments(activeFile);
    updateReviewBar();
  };
}

function closeCommentDock() {
  const dock = document.getElementById("commentDock");
  if (dock) dock.remove();
}

// Unsubmitted comments are saved on the server after every change, so a reload,
// an app restart, or a refused submit never loses what was written.
function saveDrafts() {
  if (!DETAIL) return;
  api2(`api/pr/${repoPath()}/${DETAIL.pr.number}/drafts`, { comments: pendingComments })
    .catch(e => flashNote("Couldn't save your draft comments: " + e.message));
}

function updateReviewBar() {
  let bar = document.getElementById("reviewBar");
  if (!pendingComments.length) { if (bar) bar.remove(); return; }
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "reviewBar";
    bar.className = "review-bar";
    document.getElementById("detail").appendChild(bar);
  }
  const n = pendingComments.length;
  bar.innerHTML = `<span class="n">${n} pending comment${n > 1 ? "s" : ""}</span>
    <input class="summary" id="reviewSummary" placeholder="Overall review summary (optional)…">
    <select id="reviewEvent"><option value="COMMENT">Comment</option><option value="APPROVE">Approve</option><option value="REQUEST_CHANGES">Request changes</option></select>
    <button class="btn ghost sm" id="reviewDiscard">Discard</button>
    <button class="btn primary sm" id="reviewSubmit">Submit review</button>`;
  bar.querySelector("#reviewDiscard").onclick = () => { pendingComments = []; saveDrafts(); updateReviewBar(); if (activeFile) renderFileComments(activeFile); };
  bar.querySelector("#reviewSubmit").onclick = submitReview;
}

async function submitReview() {
  const summary = (document.getElementById("reviewSummary") || {}).value || "";
  const event = (document.getElementById("reviewEvent") || {}).value || "COMMENT";
  const btn = document.getElementById("reviewSubmit");
  btn.disabled = true; btn.textContent = "Submitting…";
  try {
    await api2(`api/pr/${repoPath()}/${DETAIL.pr.number}/review`, {
      commit_id: DETAIL.pr.head_sha, body: summary, event,
      comments: pendingComments.map(c => ({ path: c.path, line: c.line, side: c.side, body: c.body })),
    });
    pendingComments = [];
    saveDrafts();
    flashNote("Review submitted to GitHub");
    await reloadConversation();
    updateReviewBar();
    if (activeFile) renderFileComments(activeFile);
  } catch (e) {
    // GitHub only accepts comments on lines that are part of the PR's diff. A
    // comment on an unchanged line comes back as "Line could not be resolved" --
    // translate that jargon into something a reviewer can act on.
    const offDiff = /line could not be resolved|must be part of the diff/i.test(e.message || "");
    flashNote(offDiff
      ? "GitHub only accepts comments on lines that are part of this PR's changes. One or more comments is on an unchanged line -- remove or move it and try again."
      : "Couldn't submit review: " + e.message);
    btn.disabled = false; btn.textContent = "Submit review";
  }
}

// ---- ask an agent (per-line questions answered by a read-only local agent) ----
// A right-click "Ask an agent" opens a composer; on submit the backend launches
// a read-only agent inside the PR checkout, and its streamed investigation +
// answer show inline at the line (persisted, so they survive a reopen).
function attachAskAction(editor, side) {
  editor.addAction({
    id: "pr-ask-agent-" + side,
    label: "Ask an agent",
    contextMenuGroupId: "1_modification",
    contextMenuOrder: 1,
    run: (ed) => openAskComposer(ed, ed.getPosition().lineNumber, side),
  });
}

function closeAskDock() {
  const dock = document.getElementById("askDock");
  if (dock) dock.remove();
}

// Docked below the editor -- a textarea inside a Monaco view zone can't take
// keyboard focus -- mirroring the review-comment composer.
async function openAskComposer(editor, line, side) {
  let opts;
  try { opts = await agentModelOptions("prr.askModel"); }
  catch (e) { flashNote("Couldn't load the model list: " + e.message); return; }
  closeCommentDock();
  closeAskDock();
  const dock = document.createElement("div");
  dock.id = "askDock";
  dock.className = "comment-dock ask-dock";
  dock.innerHTML = `<div class="cd-head">Ask an agent about <code>${esc(activeFile)}:${line}</code> · ${side === "LEFT" ? "old" : "new"} side
      <span class="spacer" style="flex:1"></span><button class="btn ghost sm" id="adCancel">Cancel</button></div>
    <textarea class="composer" id="adText" placeholder="Ask a question about this line — a local agent reads the code and answers here…"></textarea>
    <div class="composer-actions">
      <select id="adModel" class="ask-model">${opts}</select>
      <button class="btn primary sm" id="adAsk">Ask agent</button>
    </div>`;
  document.querySelector(".editor-wrap").appendChild(dock);
  const reviewBar = document.getElementById("reviewBar");
  if (reviewBar) dock.style.marginBottom = reviewBar.offsetHeight + 10 + "px";
  const ta = dock.querySelector("#adText");
  ta.focus();
  dock.querySelector("#adCancel").onclick = closeAskDock;
  dock.querySelector("#adAsk").onclick = () => submitAsk(line, side);
}

async function submitAsk(line, side) {
  const dock = document.getElementById("askDock");
  if (!dock) return;
  const question = dock.querySelector("#adText").value.trim();
  if (!question) { closeAskDock(); return; }
  const model = dock.querySelector("#adModel").value;
  try { localStorage.setItem("prr.askModel", model); } catch (_e) { /* not persisted */ }
  const pr = DETAIL.pr;
  const path = activeFile;
  let rec;
  try {
    rec = await api2(`api/pr/${repoPath()}/${pr.number}/ask`, {
      path, line, side, head_repo: pr.head_repo, head_sha: pr.head_sha, question, model,
    });
  } catch (e) { flashNote("Couldn't ask the agent: " + e.message); return; }
  closeAskDock();
  ASK_QUESTIONS.push(rec);
  renderFileAsks(path);
  startAskPoll(rec.id);
  flashNote("The agent is investigating your question…");
}

// Render one investigation log line, styled by its kind marker (shared with the
// rich-types log): "● " narration, "$ " a command, "» " a call, else output.
function askBodyHTML(rec) {
  const logHtml = rec.log_tail ? rec.log_tail.split("\n").map(typesLogLineHTML).join("\n") : "";
  if (rec.state === "running") {
    return `<div class="az-status">Investigating…</div><pre class="az-log types-log">${logHtml || "Starting…"}</pre>`;
  }
  if (rec.state === "failed") {
    return `<div class="az-status az-fail">Couldn't finish${rec.error ? ": " + esc(rec.error) : ""}.</div>`
      + (logHtml ? `<details class="az-details"><summary>Investigation log</summary><pre class="az-log types-log">${logHtml}</pre></details>` : "");
  }
  return `<div class="az-answer">${renderMarkdown(rec.answer || "(no answer)")}</div>`
    + (logHtml ? `<details class="az-details"><summary>Investigation</summary><pre class="az-log types-log">${logHtml}</pre></details>` : "");
}

function askNode(rec) {
  const wrap = document.createElement("div");
  wrap.className = "cz az" + (rec.state === "running" ? " running" : "");
  wrap.dataset.qid = rec.id;
  wrap.innerHTML = `<div class="az-head"><span class="az-badge">Agent</span>
      <span class="az-q">${esc(rec.question)}</span>
      <span class="spacer" style="flex:1"></span>
      <button class="btn ghost sm az-remove" title="Remove this question">&times;</button></div>
    <div class="az-body">${askBodyHTML(rec)}</div>`;
  wrap.querySelector(".az-remove").onclick = () => removeAsk(rec.id);
  return wrap;
}

function renderFileAsks(path) {
  if (!diffEditor) return;
  const me = diffEditor.getModifiedEditor();
  const orig = diffEditor.getOriginalEditor();
  clearZones(me, AZ_MOD);
  clearZones(orig, AZ_ORIG);
  for (const rec of ASK_QUESTIONS.filter(q => q.path === path && q.line)) {
    const onLeft = rec.side === "LEFT";
    if (onLeft && DETAIL.since) continue;
    addZone(onLeft ? orig : me, rec.line, askNode(rec), onLeft ? AZ_ORIG : AZ_MOD);
  }
  // Pin any running log to its newest line once the zone is laid out.
  requestAnimationFrame(() => document.querySelectorAll(".az.running .az-log").forEach(l => { l.scrollTop = l.scrollHeight; }));
}

async function removeAsk(qid) {
  stopAskPoll(qid);
  const idx = ASK_QUESTIONS.findIndex(q => q.id === qid);
  const path = idx >= 0 ? ASK_QUESTIONS[idx].path : activeFile;
  if (idx >= 0) ASK_QUESTIONS.splice(idx, 1);
  renderFileAsks(path);
  try { await api2(`api/pr/${repoPath()}/${DETAIL.pr.number}/questions/${qid}/delete`, {}); }
  catch (e) { flashNote("Couldn't remove: " + e.message); }
}

function startAskPoll(qid) {
  if (ASK_POLLS[qid]) return;
  ASK_POLLS[qid] = setInterval(() => pollAsk(qid), 2500);
}
function stopAskPoll(qid) {
  if (ASK_POLLS[qid]) { clearInterval(ASK_POLLS[qid]); delete ASK_POLLS[qid]; }
}
function stopAllAskPolls() { Object.keys(ASK_POLLS).forEach(stopAskPoll); }
function resumeAskPolls() {
  for (const rec of ASK_QUESTIONS) if (rec.state === "running") startAskPoll(rec.id);
}

async function pollAsk(qid) {
  if (!DETAIL) { stopAskPoll(qid); return; }
  let rec;
  try { rec = await api(`api/pr/${repoPath()}/${DETAIL.pr.number}/questions/${qid}`); }
  catch (e) { return; }
  const i = ASK_QUESTIONS.findIndex(q => q.id === qid);
  if (i >= 0) ASK_QUESTIONS[i] = rec; else ASK_QUESTIONS.push(rec);
  if (rec.path === activeFile) renderFileAsks(activeFile);
  if (rec.state !== "running") {
    stopAskPoll(qid);
    flashNote(rec.state === "done" ? "The agent answered your question." : "The agent couldn't finish investigating.");
  }
}

async function selectChangedFile(path) {
  activeFile = path;
  setActiveFitem("sb-changed", path);
  const file = DETAIL.files.find(f => f.path === path);
  const pr = DETAIL.pr;
  const bar = document.getElementById("editorBar");
  const since = DETAIL.since;
  const against = since ? `changes since ${esc(since.label)}` : `diff vs ${esc(pr.base)}`;
  // The switch already says when every file shows the base's changes; a tag
  // marks only a file that differs: its base copies could not be read, or the
  // base touched the same lines the PR had.
  const noisy = since && !DETAIL.sinceWithBase && file.with_base_changes
    ? `<span class="etag warn" title="${attr(`${pr.base}'s copies of this file could not be read, so this diff also shows ${pr.base}'s changes, not only this PR's`)}">includes ${esc(pr.base)} changes</span>`
    : since && !DETAIL.sinceWithBase && file.overlaps_base
      ? `<span class="etag" title="${attr(`${pr.base} also changed some of the lines this PR had changed. There the diff is against ${pr.base}'s version, so it can also show this PR's earlier work on them, but none of ${pr.base}'s changes.`)}">overlaps ${esc(pr.base)}</span>` : "";
  bar.innerHTML = `<span class="epath">${esc(path)}</span><span class="etag">${file.status}</span>${noisy}
    <span class="spacer"></span><span class="mono ${since ? "since-on" : ""}" style="color:var(--faint)">${against}</span>${wrapBtnHTML()}`;
  bindWrapBtn();
  disposeEditors();
  document.getElementById("editor").innerHTML = '<div class="editor-empty"><div class="inner">Loading diff…</div></div>';
  const [owner, name] = pr.repo.split("/");
  const qs = new URLSearchParams({
    path, head_repo: pr.head_repo, head_sha: pr.head_sha, base_sha: pr.merge_base_sha || pr.base_sha,
    status: file.status, previous_path: (since ? file.base_path : file.previous_path) || "",
  });
  // Against an earlier head the left side is that commit's copy of the file.
  // Its fork point then and now let the server keep the base branch's own
  // changes in between out of the diff.
  if (since) {
    qs.set("since_sha", since.sha);
    // Where the file sits on the base branch: its old name, for a file the PR moves.
    qs.set("base_branch_path", file.previous_path || file.path);
    qs.set("since_base", since.oldBase);
    qs.set("merge_base_sha", pr.merge_base_sha || "");
    if (DETAIL.sinceWithBase) qs.set("with_base", "1");
  }
  let content;
  try {
    content = await api(`api/pr/${owner}/${name}/${pr.number}/file?${qs.toString()}`);
  } catch (e) {
    document.getElementById("editor").innerHTML = `<div class="editor-empty"><div class="inner err-note">${esc(e.message)}</div></div>`;
    return;
  }
  // Trust the content-derived flag (the server read the file and checked for a
  // null byte), not the changed-files list hint -- GitHub omits `patch` for a
  // pure rename too, which the list hint can't distinguish from binary.
  if (content.binary) {
    document.getElementById("editor").innerHTML = '<div class="editor-empty"><div class="inner"><div class="big">Binary file</div>Not shown as text.</div></div>';
    return;
  }
  document.getElementById("editor").innerHTML = "";
  const original = makeModel(content.base, path, "base");
  const modified = makeModel(content.head, path, "head");
  diffEditor = monaco.editor.createDiffEditor(document.getElementById("editor"), {
    theme: "cockpit", readOnly: true, automaticLayout: true,
    renderSideBySide: true, fontFamily: '"IBM Plex Mono", monospace', fontSize: 12.5,
    hideUnchangedRegions: { enabled: true, contextLineCount: 3, minimumLineCount: 4 },
    scrollBeyondLastLine: false, renderOverviewRuler: true, wordWrap: wrapValue(),
  });
  // Inline overlays (review-comment threads + agent Q&A) attach as Monaco view
  // zones. The diff editor discards modified-side view zones added before its
  // first diff computation completes, so (re)render them whenever the diff
  // updates. Subscribe BEFORE setModel so the first diff event is never missed.
  const renderOverlays = () => { renderFileComments(path); renderFileAsks(path); };
  // One-shot: render once the first diff computation lands (repeated re-renders
  // would churn the zones), then stop listening. Subscribe before setModel so
  // the event is never missed.
  const diffSub = diffEditor.onDidUpdateDiff(() => { diffSub.dispose(); renderOverlays(); });
  diffEditor.setModel({ original, modified });
  watchZoneLayout(diffEditor.getModifiedEditor());
  watchZoneLayout(diffEditor.getOriginalEditor());
  diffEditor.getOriginalEditor().onDidLayoutChange(syncOriginalWrap);
  syncOriginalWrap();
  attachUsageAction(diffEditor.getModifiedEditor());
  attachUsageAction(diffEditor.getOriginalEditor());
  attachPyDefAction(diffEditor.getModifiedEditor());
  attachCommentAction(diffEditor.getModifiedEditor(), "RIGHT");
  attachAskAction(diffEditor.getModifiedEditor(), "RIGHT");
  // A left-side comment or question is anchored to the base branch's lines, so
  // it only makes sense while the left side *is* the base branch.
  if (!since) {
    attachCommentAction(diffEditor.getOriginalEditor(), "LEFT");
    attachAskAction(diffEditor.getOriginalEditor(), "LEFT");
  }
  renderOverlays();
  resumeAskPolls();
}

// ---- go-to-definition (Python via Jedi, JS/TS and C/C++ via tree-sitter) ----
// Which backend endpoint answers go-to-definition for a given file, or null if
// the language has no code intelligence.
const DEF_ENDPOINT = { python: "pydef", javascript: "jsdef", typescript: "jsdef", c: "cdef", cpp: "cdef" };
function attachPyDefAction(editor) {
  editor.addAction({
    id: "pr-review-pydef",
    label: "Go to definition",
    contextMenuGroupId: "navigation",
    contextMenuOrder: 0.5,
    keybindings: [monaco.KeyCode.F12],
    run: (ed) => runPyDef(ed, ed.getPosition()),
  });
  // Cmd/Ctrl-click is the natural gesture for go-to-definition.
  editor.onMouseDown((e) => {
    if (!(e.event.ctrlKey || e.event.metaKey)) return;
    if (e.target.type !== monaco.editor.MouseTargetType.CONTENT_TEXT || !e.target.position) return;
    runPyDef(editor, e.target.position);
  });
}

async function runPyDef(ed, pos) {
  const model = ed.getModel();
  const meta = MODEL_META.get(model.uri.toString());
  if (!meta || meta.side !== "head" || !DETAIL) return;
  const endpoint = DEF_ENDPOINT[langFor(meta.path)];
  if (!endpoint) return;
  const pr = DETAIL.pr;
  const [owner, name] = pr.head_repo.split("/");
  let d;
  try {
    d = await api(`api/repo/${owner}/${name}/${pr.head_sha}/${endpoint}?path=${encodeURIComponent(meta.path)}&line=${pos.lineNumber}&col=${pos.column}`);
  } catch (e) { flashNote("Definition lookup failed: " + e.message); return; }
  if (!d || d.found === false) { flashNote("No definition found"); return; }
  if (d.in_repo) {
    flashNote(`${d.name} — ${d.type} · ${d.path}:${d.line}`);
    openRepoFile(d.path, d.line);
  } else {
    flashNote(`${d.name} — ${d.type} in ${d.path.split("/").pop()}:${d.line} (outside this repo)`);
  }
}

function ensureToast() {
  let t = document.getElementById("defToast");
  if (!t) { t = document.createElement("div"); t.id = "defToast"; t.className = "def-toast"; document.body.appendChild(t); }
  return t;
}
function flashNote(msg) {
  const t = ensureToast();
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._hide);
  t._hide = setTimeout(() => t.classList.remove("show"), 3800);
}
// A toast with a single inline action (e.g. "Undo"). The action stays available
// a little longer than a plain note.
function flashAction(msg, actionLabel, onAction) {
  const t = ensureToast();
  t.textContent = "";
  const span = document.createElement("span");
  span.textContent = msg;
  const btn = document.createElement("button");
  btn.className = "toast-act";
  btn.textContent = actionLabel;
  btn.onclick = () => { t.classList.remove("show"); onAction(); };
  t.append(span, btn);
  t.classList.add("show");
  clearTimeout(t._hide);
  t._hide = setTimeout(() => t.classList.remove("show"), 7000);
}

// ---- code navigation: find usages / go to definition ----
function attachUsageAction(editor) {
  editor.addAction({
    id: "pr-review-find-usages",
    label: "Find usages / definition in repo",
    contextMenuGroupId: "navigation",
    contextMenuOrder: 0,
    keybindings: [monaco.KeyMod.Shift | monaco.KeyCode.F12],
    run: (ed) => {
      const pos = ed.getPosition();
      const word = ed.getModel().getWordAtPosition(pos);
      if (word && word.word) findUsages(word.word);
    },
  });
}

async function findUsages(symbol) {
  const pr = DETAIL.pr;
  const [owner, name] = pr.head_repo.split("/");
  const panel = document.getElementById("refsPanel");
  panel.classList.remove("hidden");
  panel.innerHTML = `<div class="refs-head"><span class="rtitle">Usages of <code>${esc(symbol)}</code></span>
    <span class="rmeta">searching…</span><span class="spacer" style="flex:1"></span>
    <button class="btn ghost sm" id="refsClose">Close</button></div>`;
  panel.querySelector("#refsClose").addEventListener("click", hideRefs);
  let data;
  try {
    data = await api(`api/repo/${owner}/${name}/${pr.head_sha}/usages?name=${encodeURIComponent(symbol)}`);
  } catch (e) {
    panel.querySelector(".rmeta").textContent = "error: " + e.message;
    return;
  }
  renderRefs(symbol, data);
}

function hideRefs() {
  const panel = document.getElementById("refsPanel");
  panel.classList.add("hidden");
  panel.innerHTML = "";
}

function refLineHTML(r) {
  return `<div class="ref-line ${r.is_def ? "isdef" : ""}" data-path="${attr(r.path.replace(/^\.\//, ""))}" data-line="${r.line}">
    <span class="lno">${r.line}</span><span class="src">${esc(r.text.replace(/\t/g, "  "))}</span>
    ${r.is_def ? '<span class="defbadge">def</span>' : ""}</div>`;
}

function renderRefs(symbol, data) {
  const panel = document.getElementById("refsPanel");
  const defs = data.results.filter(r => r.is_def);
  const refs = data.results;
  // group all references by file (preserving line order)
  const byFile = {};
  for (const r of refs) (byFile[r.path] = byFile[r.path] || []).push(r);
  let html = `<div class="refs-head"><span class="rtitle">Usages of <code>${esc(symbol)}</code></span>
    <span class="rmeta">${data.total}${data.truncated ? "+" : ""} in ${Object.keys(byFile).length} files · ${data.definitions} likely def${data.definitions === 1 ? "" : "s"}</span>
    <span class="spacer" style="flex:1"></span><button class="btn ghost sm" id="refsClose">Close</button></div>
    <div class="refs-scroll">`;
  if (defs.length) {
    html += `<div class="refs-section">Likely definition${defs.length === 1 ? "" : "s"}</div>`;
    html += defs.map(refLineHTML).join("");
  }
  html += `<div class="refs-section">All references</div>`;
  for (const path of Object.keys(byFile).sort()) {
    html += `<div class="ref-file">${esc(path.replace(/^\.\//, ""))}</div>`;
    html += byFile[path].sort((a, b) => a.line - b.line).map(refLineHTML).join("");
  }
  html += "</div>";
  panel.innerHTML = html;
  panel.querySelector("#refsClose").addEventListener("click", hideRefs);
  panel.querySelectorAll(".ref-line").forEach(el =>
    el.addEventListener("click", () => openRepoFile(el.dataset.path, +el.dataset.line)));
}

// ---- open-any-file ----
let BROWSE_FILES = null;
async function loadBrowseTree() {
  if (BROWSE_FILES) return;
  const pr = DETAIL.pr;
  const [owner, name] = pr.head_repo.split("/");
  try {
    const data = await api(`api/repo/${owner}/${name}/${pr.head_sha}/tree`);
    BROWSE_FILES = data.files;
  } catch (e) {
    document.getElementById("browse-list").innerHTML = `<div class="err-note">${esc(e.message)}</div>`;
    return;
  }
  renderBrowse("");
  document.getElementById("fileFilter").addEventListener("input", (e) => renderBrowse(e.target.value));
}

function renderBrowse(filter) {
  const f = filter.toLowerCase();
  const matched = BROWSE_FILES.filter(p => p.toLowerCase().includes(f)).slice(0, 400);
  const list = document.getElementById("browse-list");
  list.className = "";
  list.innerHTML = matched.map(p =>
    `<div class="fitem" data-path="${attr(p)}"><span class="fpath" title="${attr(p)}">${esc(p)}</span></div>`).join("")
    + (BROWSE_FILES.filter(p => p.toLowerCase().includes(f)).length > 400 ? '<div class="loading-note" style="padding:12px">Refine filter to see more…</div>' : "");
  list.querySelectorAll(".fitem").forEach(it => it.addEventListener("click", () => openRepoFile(it.dataset.path)));
}

async function openRepoFile(path, line) {
  activeFile = null;
  setActiveFitem("browse-list", path);
  const pr = DETAIL.pr;
  const [owner, name] = pr.head_repo.split("/");
  const bar = document.getElementById("editorBar");
  bar.innerHTML = `<span class="epath">${esc(path)}</span><span class="etag">context</span>
    <span class="spacer"></span><span class="mono" style="color:var(--faint)">read-only @ ${esc(pr.head.slice(0, 24))}</span>${wrapBtnHTML()}`;
  bindWrapBtn();
  disposeEditors();
  document.getElementById("editor").innerHTML = '<div class="editor-empty"><div class="inner">Loading file…</div></div>';
  let content;
  try {
    content = await api(`api/repo/${owner}/${name}/${pr.head_sha}/file?path=${encodeURIComponent(path)}`);
  } catch (e) {
    document.getElementById("editor").innerHTML = `<div class="editor-empty"><div class="inner err-note">${esc(e.message)}</div></div>`;
    return;
  }
  document.getElementById("editor").innerHTML = "";
  const model = makeModel(content.content, path, "head");
  plainEditor = monaco.editor.create(document.getElementById("editor"), {
    model, theme: "cockpit", readOnly: true, automaticLayout: true,
    fontFamily: '"IBM Plex Mono", monospace', fontSize: 12.5, scrollBeyondLastLine: false, minimap: { enabled: true },
    wordWrap: wrapValue(),
  });
  attachUsageAction(plainEditor);
  attachPyDefAction(plainEditor);
  if (line) {
    plainEditor.revealLineInCenter(line);
    plainEditor.setPosition({ lineNumber: line, column: 1 });
    plainEditor.createDecorationsCollection([{
      range: new monaco.Range(line, 1, line, 1),
      options: { isWholeLine: true, className: "ref-hit-line", linesDecorationsClassName: "ref-hit-gutter" },
    }]);
  }
}

function closeDetail() {
  disposeEditors();
  stopTypesPoll();
  TYPES_LAST_STATE = null;
  const bar = document.getElementById("reviewBar");
  if (bar) bar.remove();
  pendingComments = [];
  stopAllAskPolls();
  ASK_QUESTIONS = [];
  DETAIL = null; BROWSE_FILES = null; activeFile = null; COLLAPSED_DIRS.clear();
  document.getElementById("detail").classList.add("hidden");
  document.getElementById("list").classList.remove("hidden");
  document.getElementById("brandctx").textContent = "all open work";
  // A window opened on one PR (?pr=, see openLinkedPr) is the list window once
  // the user leaves it, so a reload shows the list rather than that PR again.
  if (new URLSearchParams(location.search).has("pr")) history.replaceState(null, "", location.pathname);
}

// Another app links a PR here as ?pr=<owner>/<repo>/<number> (the work list's
// PR links do), and the shell opens that link as this app's window. Open its
// detail at once: the detail fetches what it needs itself, so it does not wait
// for the list.
function openLinkedPr() {
  const m = /^([^/]+\/[^/]+)\/(\d+)$/.exec(new URLSearchParams(location.search).get("pr") || "");
  if (m) openDetail(m[1], +m[2]);
}

// ===================================================================
// boot
// ===================================================================
// Branches nothing is stacked on: a PR onto the trunk is the bottom of its
// stack, so there is no point asking GitHub what it merges into.
const TRUNK_BRANCHES = new Set(["main", "master", "develop", "trunk"]);

// The stage labels the strip shows, named once so the place that announces a
// stage and the places that count it off or take it down cannot drift apart.
// The first one has a fourth copy that cannot share the constant -- index.html
// serves this stage already showing, as markup, before any script runs -- and
// the strip is patched rather than rebuilt only while the label is unchanged,
// so a drift there restarts the sweep the served markup exists to preserve.
// test_pr_review.py pins the two together.
const LIST_FETCH_STAGE_LABEL = "Fetching your pull requests from GitHub";
const STATUS_STAGE_LABEL = "Checking each pull request's status";
const STACK_WALK_LABEL = "Following the branches your pull requests merge into";

// Walk each stack down: whenever a listed PR merges into a branch no listed PR
// owns, ask GitHub whether an open PR owns it, and pull that one in as context.
// Repeats until nothing new turns up (a stack can be several deep), capped so a
// pathological chain can't loop forever.
//
// boot walks the stacks only after a status pass that takes about a minute, so
// the group toggle can ask for a walk while that one is still pending. Two
// overlapping walks stay safe because a round claims every base it is about to
// ask about before any of them is fetched, so the second one finds nothing left
// to ask -- but the strip they share is not theirs alone, hence the guarded
// teardown below.
async function walkStacks() {
  let announced = false;
  const failures = [];
  try {
    await walkStackRounds(() => { announced = true; }, failures);
  } finally {
    // Only take the strip down if this walk is what put it up and it is still
    // showing this walk's stage -- when there was nothing to follow, or another
    // stage has since claimed the strip, whatever is up there stays.
    if (announced) clearLoadingIfStage(STACK_WALK_LABEL);
  }
  // A base whose lookup failed is claimed like any other, so the stack it would
  // have completed is short for the rest of the session -- and a stack missing
  // its bottom reads exactly like a stack that has none. Say so, once, counting
  // the branches left unanswered rather than the rounds that failed: a round is
  // one request covering many branches, and the branches are what the user
  // would otherwise be missing without being told.
  if (failures.length) {
    const branches = failures.reduce((n, failure) => n + failure.branches, 0);
    flashNote(`Couldn't follow ${branches === 1 ? "a branch" : branches + " branches"} your PRs merge into: ${failures[0].message}`);
  }
}

// ``failuresOut`` collects one message per round that failed, for the single
// report above. A round asks about every base it wants in one request, so the
// walk costs one request per level of the deepest stack.
async function walkStackRounds(announce, failuresOut) {
  for (let depth = 0; depth < 6; depth++) {
    const known = [
      ...LIST_DATA.authored, ...LIST_DATA.review_requested, ...(LIST_DATA.tracked || []),
      ...Object.values(STACK_CONTEXT),
    ];
    const heads = new Set(known.map(pr => branchKey(pr.repo, branchOf(pr))));
    const wanted = new Map();
    for (const pr of known) {
      const base = baseOf(pr);
      if (!base || TRUNK_BRANCHES.has(base)) continue;
      const want = branchKey(pr.repo, base);
      if (heads.has(want) || WALKED_BASES.has(want)) continue;
      wanted.set(want, { repo: pr.repo, branch: base });
    }
    if (!wanted.size) return;
    // The whole round is claimed before the request goes out, which is what
    // makes two overlapping walks ask each base only once, and what stops a
    // lookup that failed from being retried for the rest of the session.
    for (const key of wanted.keys()) WALKED_BASES.add(key);
    let found = 0;
    announce();
    setLoading(STACK_WALK_LABEL, 0, wanted.size);
    let parents;
    try {
      // Caught rather than thrown on: a failed round (rate limit, revoked
      // access) is reported instead of being taken for the bottom of a stack,
      // which it is otherwise indistinguishable from. Its bases stay claimed,
      // so the stacks they would have completed are short until the next load.
      parents = (await api2("api/stack/parents", { wanted: [...wanted.values()] })).parents;
    } catch (e) {
      // Counted before returning: a round that failed still has to read as
      // dealt with, or a finished stage sticks short of its total and looks
      // stuck -- exactly the moment the strip is there to explain.
      failuresOut.push({ branches: wanted.size, message: e.message });
      setLoading(STACK_WALK_LABEL, wanted.size, wanted.size);
      return;
    }
    for (const parent of parents) {
      if (!parent.pr) continue;
      const key = keyFor(parent.pr.repo, parent.pr.number);
      if (known.some(pr => keyFor(pr.repo, pr.number) === key)) continue;
      STACK_CONTEXT[key] = parent.pr;
      // The row arrives with its own status, which is both what fills it in and
      // what reveals the next base down -- no follow-up fetch per borrowed PR.
      if (parent.pr.status) STATUS_CACHE[key] = parent.pr.status;
      found++;
    }
    setLoading(STACK_WALK_LABEL, wanted.size, wanted.size);
    if (!found) return;
    renderResults();
  }
}

async function boot() {
  if (BOOT_RUNNING) return;
  BOOT_RUNNING = true;
  _pairSig = "";   // statuses reload from scratch, so the pairs re-form from scratch too
  STACK_CONTEXT = {};
  WALKED_BASES = new Set();
  setLoading(LIST_FETCH_STAGE_LABEL);
  try {
    const me = await api("api/prs");
    me.tracked = me.tracked || [];
    LIST_DATA = me;
    MARKS = me.marks || {};
    KNOWN_REPOS = me.known_repos || [];
    VIEWER = me.viewer || "";
    document.getElementById("viewer").innerHTML =
      `<span class="avatar">${esc((me.viewer || "?").slice(0, 2).toUpperCase())}</span><span>${esc(me.viewer)}</span>`;
    const all = [...me.authored, ...me.review_requested, ...me.tracked];
    // Authored and review-requested rows arrive with their status already on
    // them, so the list paints complete -- branch names included, which is what
    // lets pairs and stacks form on the first paint instead of settling later.
    for (const pr of all) {
      if (pr.status) STATUS_CACHE[keyFor(pr.repo, pr.number)] = pr.status;
    }
    renderList();
    // Only manually-tracked PRs come without one (they are fetched per entry,
    // over REST, and there are few of them).
    const unenriched = all.filter(pr => !pr.status);
    if (unenriched.length) {
      let read = 0;
      STATUS_PASS_RUNNING = true;
      setLoading(STATUS_STAGE_LABEL, 0, unenriched.length);
      try {
        await pool(unenriched, 6, async (pr) => {
          // Counted in a ``finally`` -- see the stack walk for why.
          try {
            const [owner, name] = pr.repo.split("/");
            const st = await api(`api/pr/${owner}/${name}/${pr.number}/status`);
            STATUS_CACHE[keyFor(pr.repo, pr.number)] = st;
            const rowEl = document.querySelector(`.row[data-key="${cssEsc(keyFor(pr.repo, pr.number))}"]`);
            if (rowEl) { rowEl.outerHTML = rowHTML(pr); rebindRow(pr); }
            updateChipCounts();
            scheduleStatusReflow();
          } finally {
            setLoading(STATUS_STAGE_LABEL, ++read, unenriched.length);
          }
        });
      } finally {
        // Cleared before the walk below, which is the one this pass owes the page.
        STATUS_PASS_RUNNING = false;
      }
      renderResults();
    }
    if (CURRENT_GROUP === "grouped") await walkStacks();
    setLoading(null);
  } catch (e) {
    setLoading(null);
    document.getElementById("list").innerHTML = `<div class="err-note">Couldn't load your pull requests: ${esc(e.message)}</div>`;
  } finally {
    // In a ``finally`` so a load that failed still releases the next one. Every
    // fetch a load makes is caught -- the pool swallows a worker's error, the
    // catch above takes the list fetch -- so a load always reaches here.
    BOOT_RUNNING = false;
  }
}

// ---- the Paseo agent signal ----
// Polled on its own short cycle, separately from the PR list: which branches have
// an agent running changes minute to minute, and the list is expensive to reload.
// The page only redraws when the set of lifted PRs actually moves.
const PASEO_POLL_MS = 60 * 1000;
async function loadPaseo() {
  const paseoBefore = DETAIL ? paseoAction(DETAIL.pr).title : null;
  try {
    PASEO = await api("api/paseo");
  } catch (_e) {
    return;  // a side signal: an unreachable backend just leaves the last answer
  }
  if (LIST_DATA && sectionsShifted()) renderResults();
  // The detail page's Open in Paseo button reads the snapshot; redraw the header
  // only when what it says moved (its target, or why it has none), so a minute
  // tick never resets a busy button.
  if (DETAIL && paseoAction(DETAIL.pr).title !== paseoBefore) refreshHeaderActions();
}
setInterval(() => { if (!document.hidden) loadPaseo(); }, PASEO_POLL_MS);
loadAgentOptions();
document.addEventListener("visibilitychange", () => { if (!document.hidden) loadPaseo(); });
loadPaseo();

document.getElementById("homeLink").addEventListener("click", () => { if (DETAIL) closeDetail(); });
document.getElementById("addPrBtn").addEventListener("click", () => { if (DETAIL) closeDetail(); actionAddTracked(); });
document.getElementById("refreshBtn").addEventListener("click", () => {
  // A click that lands mid-load is a no-op, so it must neither throw the status
  // cache away for a load that is not going to happen nor pass in silence: the
  // strip above the list is already saying where the load in progress is up to.
  if (BOOT_RUNNING) { flashNote("Already refreshing -- the strip above the list shows how far along it is."); return; }
  STATUS_CACHE = {};
  boot();
});
openLinkedPr();
boot();
