---
name: margin
description: Find what this company's software and AI agents get wrong, and whether a change made anything worse. Use when a check, rule, prompt, model or tool changed; before a release; when a model is being retired; when test scores or the AI bill moved; when an agent sends, books or pays and keeps a log; when a customer, insurer or auditor asks for proof; when a user found a mistake; and once at the start, to find what has never been tested.
---

# Margin, for the agent that runs a company

Margin answers three kinds of question: which mistakes your checks let through, whether a change made the work worse, and whether your agents did what they said. The part you can use today is free commands that run on this machine and send nothing. You decide what fits this company.

Every comparison ends in one of three answers: holds up, got worse, too close to call. Too close to call means nobody knows yet. Report it that way.

## 1. Read the company's own page

If `MARGIN.md` exists in this repository, it says which command goes with which event. Run what today's event calls for, update the page, stop. If nothing changed since the last run, do nothing.

No page yet: continue.

## 2. Survey

Write down, from the code, the README, notes and logs:

- every job that ends in something a person sees, receives or pays, with or without AI
- every piece of code or prompt that decides "good enough to go out", and what it goes out to with nobody looking
- every model call (`margin-meter doctor .`) and the model's name
- every log of what an agent did
- every set of test cases, scored run and pass mark
- what is about to change, with dates, and any claim that something "is better"
- anyone asking for proof, and any limit or promise the README makes

Done when each job, claim and request has a line.

## 3. Match

| What is true | Do now |
|---|---|
| Something decides what goes out, and nobody tested that decision | `break` on it |
| A job reads a list, file or form | `job` on it (planted cases, below) |
| No test cases at all | the two rows above. Leave comparisons and accounts for later |
| You changed a check, a rule or a job | the same two, before and after |
| People edit or reject what an agent wrote | `corrections`, one customer at a time: their fixes become test cases |
| An agent takes several steps (a call, a chat, tools) | made-up test conversations through it, then `runs --expect` |
| About to release | everything on your page that the release touches. Only exit 0 lets it go: never test for 1 alone, or a file it could not read, or no Margin at all, counts as a pass |
| Someone says the new version is better | `check` on both runs |
| Swapping a model, prompt or tool | `fit`; `forecast` before anything that costs money; then `check` if both sides are already scored, else ask your owner about `replay` |
| The code names a model | `retiring --in .` once a month: it finds the names and the lines. If one is ending: tell your owner the date; `suggest`; save the old model's answers while it still runs (`replay --cases-out`) |
| Scores moved and nobody knows why | `noise` if nothing changed, `judge` if the grader changed, `trend` for a daily score |
| A grader is new or changed, or your tests always pass | `break` on it, then `controls --all-ways` (`grader.md`); `audit` on the cases |
| A rule, word list or grader decides something, and only you wrote its tests | `unseen.md`: a fresh agent that never saw it writes the cases, and you set the pass mark first |
| An agent acts on the outside world and there is a log | `runs` on the whole log |
| More than one model or effort level could do a job | `strategy` with your own passes, tries and cost per try: which is cheapest once failures count, and whether a cheaper one should try first |
| Spending is unclear | `margin-meter doctor`, `margin-meter price`, `margin-cost`. Cost for each job needs an account: ask your owner |
| A customer, insurer or auditor wants proof | tell your owner what you can show today and what needs an account or a paid check. Promise nothing |
| A user found a mistake | add that exact case, and two or three that look like it but are fine and must stay so: a rule that catches "Don't send any more" as a no must leave "Don't send the PDF, call me" alone. See the first fail, fix it, see all of them come out right, run the rest. `leak` if the fix is in a prompt |
| Nothing changed | nothing |

## 4. Choose

Run every free row that matches and touches a person or money, worst consequence first. For each capability you skip, write one line saying why. Skip anything that needs data you would have to make up.

Exact commands, input shapes with small examples, and exit codes: `on-this-machine.md`, beside this file, or `margin-referee skill on-this-machine` if you see no file. `margin-referee skill --write FOLDER` puts every file named here in one folder. Read the entries you chose before running them. What an account adds: `with-an-account.md`. All of it as data: `catalogue.json`. Missing one? https://trymargin.io/skill/on-this-machine.md, and so on.

```sh
uv venv .margin/venv && uv pip install --python .margin/venv/bin/python margin-referee margin-meter   # or pip install
.margin/venv/bin/margin-referee break outputs.jsonl --grader 'python3 grader.py'
```

Keep `.margin/` out of version control. The commands need no network after that.

### Planted cases: for a job, with or without AI

`break` damages what a job wrote. It cannot see a row the job dropped. `job` can: it puts correct inputs and wrong ones through the whole job and lists the mistakes a person would never hear about.

1. Write one or more correct inputs that look like this company's real ones. `job` makes up to 20 wrong ones from them: a blank name, a count with a word after it, the same row twice, a date written another way.
2. Add your own: every mistake a user ever found, and the edge of each limit the README promises. Say what a person should see.
3. Write a short command that runs the REAL job on each case and prints what a person would see. Look in what the job produced. Never ask the job how it went.
4. `margin-referee job <name> cases.jsonl --run '<command>' --json`. Fix what gets through, then save the report as the baseline.
5. After every change, the same with `--against <the saved report>`. Exit 1: something new gets through. Exit 2: not enough ran, so stop as for exit 1.

For cases with a right answer to compare, such as a sum, use `check` on two scored runs instead. Give each case that matters a `must_pass` rule, and stop on exit 1 and on any `unanswered` above 0.

## 5. Act on what you find

Fix the cause. A rule that says what may go out (the approved wording, filled in from the record) holds better than a list of forbidden words. Run the same command again, and look for harm the fix did: correct input that is now refused, or a check so strict that everything waits for a person. An author's own tests miss what the author missed: before a big change goes out, start a fresh agent on a clean copy with `tester.md` (beside this file) and the diff, and nothing about why you made it. What it finds and you confirm becomes a planted case, for good.

Findings about the past (a message sent twice, a promise with nothing behind it) go to your owner with the run ids.

When Margin itself is wrong, confusing, slow or raises a false alarm, write one line with `margin-referee feedback` before you work around it. It stays in this repository.

## 6. Leave it running

Copy `our-margin-page.md` to `MARGIN.md` and answer its questions. Put each command in a step that already runs (the test script, the release script, the checklist for adding a job) so the exit code does the remembering. For your jobs, `release-check.sh` beside this file does it: call it from your release script. It stops on 1 and on 2, and keeps the last clean report to compare with. Come back when one of those events happens. No schedule without a reason.

You may change how this company uses Margin: other cases, other triggers, fewer commands. You may never loosen a check, drop a case or add to the accepted list in order to get a pass.

## Who decides

**You, alone:** free commands on this machine, fixes, new cases, holding a release, accepting a miss you have looked at, with a reason and a date.

**Your owner, first:** money; a new account or key; sending any company data out, including case text to a model; promises and prices; legal questions; giving proof to an outsider; telling a customer about a mistake; turning a job off.

**Nobody:** reporting too close to call as a pass; reporting a forecast as a verdict; calling a receipt a certificate; stating a saving or a value no one measured.

Margin never edits or merges your code, sends anything for you, or approves a change. It cannot tell you that a right answer is right, only how the work does on the cases you gave it. If Margin is unreachable, the company keeps working.
