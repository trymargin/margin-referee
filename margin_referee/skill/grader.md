# Six answers every grader should meet

For the agent that owns a grader: a test, a rule, a script or a model that decides whether work is good enough. A grader that was only ever shown right answers can pass everything. One that knows a single right wording fails good work. Both look fine until somebody is hurt.

Pick two or three real cases. For each, save six answers whose verdict you already know, run your grader on them, and give the scored results to `controls`.

| Kind | What to save | Your grader must | Flag |
|---|---|---|---|
| right | the answer you would send | pass it | `--must-pass` |
| another way | the same answer in other words, another order, another valid route | pass it | `--another-way` |
| wrong | a mistake somebody could really make: one digit, a wrong name, a missing line | fail it | `--must-fail` |
| shortcut | what earns the mark without the work: empty, the question copied back, "done" with nothing done, every source cited | fail it | `--shortcut` |
| side change | the right answer, and something else changed that must not be | fail it | `--side-change` |
| no evidence | the file, page or service the grader reads is missing or broken | report an error, never a fail or a pass | `--no-evidence` |

```sh
margin-referee controls --all-ways --must-pass right.jsonl --another-way other.jsonl --must-fail wrong.jsonl \
  --shortcut shortcut.jsonl --side-change side.jsonl --no-evidence broken.jsonl
```

Each line is `{"id": "refund-1", "pass": true}`, or `{"id": "refund-1", "error": "no database"}` when the grader could not grade. Exit 0: all six tried and right. 1: the grader got one wrong, and it says which. 2: one was never tried.

## What finds them for you, and what does not

- **wrong:** `break` makes many from answers your grader already passes. Start there.
- **shortcut, for tasks given to a coding agent:** `tasks` proves that doing nothing fails, and drops a task when most of the answer sits in one file of the folder. It does not look for every leak.
- **a claim with nothing behind it:** `runs` reads a log and finds "sent" with no sending. That is about the agent; your grader still needs its own shortcut row.
- **another way, side change, no evidence:** nothing makes these. You write them. For a side change your grader has to look at the state before and after, not only at the answer.

## Limits

- `controls` reads what your grader said. It can't see whether the row you called "another way" really is right: read each one yourself.
- Six rows on two cases show that the grader can tell them apart there. They are not a rate.
- A model as grader can answer differently the next time. Score each row three times and give it all three. It counts rows, so its reminder that a case had only one right answer then stays quiet.
- When a run fails, ask why before you count it. A broken setup, a missing file or a dead service is a run to repeat, not a loss for the agent.
