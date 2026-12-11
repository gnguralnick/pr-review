# PR Review

A code-aware place to review your GitHub pull requests: every changed file in full, inside the whole repository, with hover, go-to-definition and find-usages.

<p align="center">
  <a href="https://studio.imbue.com/open?kind=app&amp;git_url=https://github.com/gnguralnick/pr-review"><img alt="Open in Imbue Studio" height="64" src="https://img.shields.io/badge/Open%20in%20Imbue%20Studio-D8D1C0?style=for-the-badge"></a>
</p>

Or paste this into a workspace's chat:

    /install-app https://github.com/gnguralnick/pr-review

![A pull request open in PR Review: the changed-file tree on the left, and a side-by-side diff of the whole file with a resolved review thread shown inline](docs/images/diff-view-demo.png)

## Why you would want it

GitHub's review page shows the changed lines and a few around them, so for anything non-trivial you end up opening the repository in another tab to see what a function does or who calls it. PR Review fetches the whole repository at the PR's head commit, so the context is one click away and the review stays in one place.

## How to use it

Open **PR Review** from your desktop. It has two screens.

**The dashboard** lists your open pull requests and the ones waiting on your review, split by what each is waiting on: *Waiting on your review*, *To review*, *To test*, *Ready to send*, *In review*, *Reviewer replied* and *Agent working on it*. Each row shows its CI verdict, review state, merge conflicts and size. PRs that merge into each other are drawn as a stack, and the same branch open in two repositories is shown as one change. Mark a PR **code reviewed** or **tested** (right-click a row) to move it along; a mark counts only for the commit it was made at, so new commits send it back to *To review*. Add any other PR by its URL with **Add PR**.

![The PR dashboard: open pull requests with CI, review and draft status, cross-repo pairs and stacks drawn as their own blocks](docs/images/pr-list.png)

**A pull request** opens as a full-file, side-by-side diff in the same editor as VS Code:

- open any file in the repository, not just the changed ones;
- hover a symbol for its signature and documentation, and jump to its definition (Python, JavaScript, TypeScript, C and C++);
- find every use of a symbol across the repository;
- after new commits land, diff against the commit you last looked at or marked, and read only what changed;
- right-click a line and ask an agent a question about it ("what calls this?", "is this safe?"); it reads the code and answers at that line;
- comment, submit a review (comment, approve, request changes), resolve or reopen review threads, edit the title and description, switch between draft and ready, and merge or close, each behind a confirmation.

![Hovering a call in the diff shows the function's signature, where it is defined and its documentation, even when it lives in another file](docs/images/code-intelligence-demo.png)

![A review thread on the Conversation tab: the lines it is about, the comments, and a button to resolve or reopen it](docs/images/thread-resolution-demo.png)

**Enable rich types** in a PR's header has an agent install the repository's dependencies once, so hover also resolves library types. The setup is reused until the dependencies change.

## What it needs

PR Review runs only inside an Imbue Studio workspace: it uses libraries the workspace provides.

- **Your GitHub account.** It reads your pull requests, their files, reviews and comments, and fetches each repository you review. It writes only when you click: reviews, comments, edits, merges, closes.
- **An AI model**, through the workspace's Claude Code sign-in, for rich-type setup and for questions you ask about a line. No API key is needed.
- **Optional: Slack.** Set the channel you post PRs in for review, and PRs you have posted get an *In review* badge, while finished PRs you have not posted get *Not sent*. Off until a channel is set.
- **Optional: Paseo on your laptop.** Paired with the workspace, it shows which PRs an agent is working on and can start an agent to fix merge conflicts or address review comments. The rest of the app works without it.

Its settings live in `settings.json` in the app's data folder, and the agent that installs the app asks about them:

```json
{
  "slack_channel": "eng-reviews",
  "slack_channel_id": "C0123456789",
  "lgtm_reviewer": "octocat"
}
```

`lgtm_reviewer` is a teammate who approves by commenting "lgtm" rather than with a GitHub approval; their comment then counts as a review. Restart the app after changing a setting.

## Ideas for making it yours

- Add a section for PRs that touch files you own, read from the repository's CODEOWNERS.
- Show a PR's open review threads on its dashboard row, so you can see what is left before opening it.
- Post to your review channel from the app, in your team's format, when you mark a PR ready to send.
- Teach the code intelligence another language your team uses.
- Send yourself a notification when a reviewer replies on a PR of yours.

## License

MIT
