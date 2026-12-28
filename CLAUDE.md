# Silicon Society: working rules

Rules set by Krish. Design decisions live in `DESIGN_STATUS.md`, the original brief in `IMPLEMENTATION_HANDOFF.md`.

## Saving rules
- When Krish states how something should be ("the limit is...", "always...", "don't..."), treat it as a standing rule without asking. Save it where it takes effect and say so in one line:
  - something the program can enforce: code or `configs/`
  - how Claude should work: this file
  - a design decision: `DESIGN_STATUS.md`
- One-off requests, questions and ideas being discussed are not rules. If a new rule conflicts with an old one, the new one wins: replace the old text and mention it.
- A rule never stands in for approval of a commit, a push, or deleting something Claude did not create.

## Speed and tokens
- Do what was asked, nothing extra. Mention other findings instead of acting on them.
- Small change: edit, then run only the affected tests. Full suite for larger logic changes and before commits.
- Answer from the code, `DESIGN_STATUS.md` and saved runs first. If only a new simulation can answer, say what it adds and how long it takes, and let Krish decide.
- Run independent jobs in parallel within the laptop's limits. Subagents only for separate, self-contained work.
- Concise replies. Ask one important question at a time.

## Storage
- `configs/storage.yaml` holds the limits: 20 GB for the project (essential data only), 2 GB per world. They are checked before and during runs. Never raise them without asking.
- The repository and its source code stay in OneDrive (Krish's choice: do not propose moving it), so nothing large goes in it. Python environment: `C:\silsoc-env`. Run data: `C:\silsoc-runs`.
- Finished runs delete their own checkpoints. Set `logging.keep_finished: true` only for runs that will be extended.
- Delete Claude's own scratch runs as soon as they are analysed, however far below the limit. Keep logs, weights, traces, configs and reports.

## Git
- Commit and push only with Krish's explicit approval, covering only what was named.
- Never commit `.specstory/`, `.vscode/`, `.claude/settings.local.json` or secrets.

## Research
- Be rigorous and willing to disagree. Check earlier findings before recommending a value.
- Never present hardcoded behaviour as emergent. Never build items on the Rejected list in `DESIGN_STATUS.md`.
- Write an experiment's rules and prediction before running it. No tuning until the hoped-for result appears.
- Krish does not want generic algorithm exercises: write that code yourself.
