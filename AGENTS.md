# AGENTS.md: margin-referee

For coding agents (Claude Code, Codex, Cursor and others) working in this repository or calling
the CLI for a person. Humans: start with `README.md`.

## What this is

A dependency-free Python CLI that answers one question about an AI change (a model, a system
prompt, a tool list, or the same model on another endpoint): can you ship it? It reads the eval
cases a team already has and prints a decision: `ship`, `ship_if_worth_the_cost`, `do_not_ship`
or `not_enough_evidence`. No account, no backend, no telemetry.

## Calling it for a person

1. **Always run `fit` first.** It is free and calls no model:
   `margin-referee fit cases.jsonl`. If it says the cases cannot decide, report that and stop.
2. **Two runs the team already scored:** `margin-referee check <baseline> <candidate> --scorer <name>`
   (Braintrust by default, `--source langsmith` for LangSmith). It calls no model.
3. **Running the change:** `margin-referee replay cases.jsonl --baseline <model> --candidate <model> --cap <usd>`.
   This spends the person's own `OPENROUTER_API_KEY`. `--cap` is required; ask the person what
   cap to use and never raise it on your own. A replay that cannot reach a verdict is refused
   before it spends (exit 3).
4. **A receipt someone else can check:** add `--receipt out.json`, and check one with
   `margin-referee verify out.json --key <base64 public key>`.

## Exit codes (`replay`)

`0` promote · `1` do not promote · `2` no case can be graded · `3` refused before spend.
`draft-tool-cases`: `0` enough gradable drafts · `2` not yet. Branch on the code, not on parsing
the text.

## Report the verdict as given

- Quote the decision word and the cases that got worse. Do not re-judge the numbers or round a
  `not_enough_evidence` into a ship.
- A `not_enough_evidence` is an answer, not a failure. Say how many more cases `fit` asks for.
- Never claim a saving the verdict did not promote, and never call a receipt a certification:
  it shows who signed the record and that nobody edited it, not that the grader is right.
- The best of several candidates looks better than it is. The 0.97 bar stays put, but the
  confidence it must be shown at rises with each candidate tried on overlapping cases (`~/.margin-referee/ledger.json`); do not delete that file to
  reset it.

## Secrets

Read keys from the environment (`OPENROUTER_API_KEY`, or the endpoint JSON for `--*-endpoint`).
Never write a key into a file, a commit or a chat message.

## Working on the code

- Python 3.9+, zero runtime dependencies on purpose. `cryptography` is needed only by `verify`
  (the `verify` extra). Do not add a runtime dependency.
- Tests: `pip install -e '.[dev,verify]' && pytest -q`. `tests/decide_snapshot.json` pins the
  decision rule; a change to it is a change to every verdict, so explain it in the commit.
- The receipt format is specified in `spec/verdict-receipt-v1.md` with its JSON Schema beside it.
  Keep the two and `receipt.py` in step.

## What it does not do

It does not open pull requests, watch a change after merge, keep team history, or give agents a
spend-limited key. That is the hosted Margin (`https://trymargin.io/llms.txt`), which runs this
same test over MCP at `https://trymargin.io/api/mcp`.
