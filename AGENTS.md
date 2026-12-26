# AGENTS.md: margin-referee

For coding agents (Claude Code, Codex, Cursor and others) working in this repository or calling
the CLI for a person. Humans: start with `README.md`.

## What this is

A dependency-free Python CLI that answers one question about an AI change (a model, a system
prompt, a tool list, or the same model on another endpoint): can you ship it? It reads the eval
cases a team already has and prints a decision: `ship`, `ship_if_worth_the_cost`, `do_not_ship`
or `not_enough_evidence`. No account, no backend, no telemetry.

## Calling it for a person

The whole product, and how to choose from it: `margin-referee skill`. Its reference files are
generated from this CLI and Margin's other packages, so do not edit them here.

0. **New to the repository?** `margin-referee start` lists the cases, saved runs and model names
   it finds and prints the next command. It only reads files. `margin-referee suggest <model>`
   names models to try; say they are untested until `replay` or `check` gives a verdict.
1. **Always run `fit` first.** It is free and calls no model:
   `margin-referee fit cases.jsonl`. If it says the cases cannot decide, report that and stop.
2. **Two runs the team already scored:** `margin-referee check <baseline> <candidate> --scorer <name>`
   (Braintrust by default, `--source langsmith` for LangSmith). It calls no model. For promptfoo
   results: `margin-referee check results.json --source promptfoo --baseline-provider <id>
   --candidate-provider <id>` (no `--scorer`). For DeepEval test runs: `margin-referee check
   <baseline run.json> <candidate run.json> --source deepeval [--scorer <metric name>]`
   (without `--scorer`, every metric must pass).
3. **Running the change:** `margin-referee replay cases.jsonl --baseline <model> --candidate <model> --cap <usd>`.
   This spends the person's own `OPENROUTER_API_KEY`. `--cap` is required; ask the person what
   cap to use and never raise it on your own. A replay that cannot reach a verdict is refused
   before it spends (exit 3).
4. **After a change to a job:** `margin-referee job <name> cases.jsonl --run "<command>" --against last.json
   --json` puts correct inputs and planted mistakes through the whole job. 1 means something new gets
   through: each entry in `misses` with `"status": "new"` has the input and a `replay` command. 2 is not
   a pass. Never add to the accepted list or delete a case to turn a 1 into a 0; that is the
   person's call. Suggest new cases in a separate file passed with `--proposed`. Report `false_alarms`,
   `accepted_list` and `proposed` too.
5. **A receipt someone else can check:** add `--receipt out.json`, and check one with
   `margin-referee verify out.json --key <base64 public key>`.

## Exit codes (`replay`, `check`, `hurdle`, `ontology-sql`)

`0` holds up (with or without a cost saving) · `1` got worse · `2` too close to call or not
enough evidence (`replay`: also no case can be graded) · `3` nothing judged: refused before
spend, or the input refused (the reason is on stderr).
A saving is `promoted: true` in the JSON, not a code. `draft-tool-cases`: `0` enough gradable
drafts · `2` not yet. Branch on the code, not on parsing the text.

## Report the verdict as given

- `--max-drop POINTS` sets the bar. Use it only when the person names the drop their team
  accepts, before the run; never loosen it to turn an answer into a ship. Report the bar the
  verdict prints.
- Quote the decision word and the cases that got worse. Do not re-judge the numbers or round a
  `not_enough_evidence` into a ship.
- A `not_enough_evidence` is an answer, not a failure. Report its `next` step and the cases in
  `changed_cases`. Pass `--forced` only when the person says the current model is being retired.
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
