"""The verdict on two sets of GetStream "agents" simulation runs: before a change to the agent and
after it. Nothing is re-run.

    margin-referee check before.json after.json --source stream

A run is one ``SimulationRun``, ``GET /v1/agents/simulation-runs/{id}`` (read 2026-12-31 from
GetStream/Vision-Agents, ``acceleration/internal/api/simulations/payload`` and
``internal/simulation``). Only that call returns ``conversations``; the list call does not. One
file per side: a run, a JSON list of runs, or JSON lines. ⚠ No file from a real account was read:
the shape comes from their source code alone.

The rules:

* A case is one simulation (``simulation_id``) and its conversations are tries of it, held to the
  bar like any case tried more than once (:func:`margin_referee.decide.rates_of`): how often it
  passes counts, and every simulation weighs the same however many conversations it has.
* With ``variations`` above 1 the wordings after the first are written anew by a model in every
  run, so conversation 3 of one run and conversation 3 of another are different questions. They are
  never compared one to one.
* A conversation passes only on ``passed: true``. One with no ruling, one still running or
  cancelled, and one an error stopped (``ended: failed``: the agent did not answer, or the
  simulated caller broke) has no answer: never a pass and never a fail.
* A simulation where one is without an answer blocks "holds up", unless another of its
  conversations failed: then that failure counts. So does a conversation the other side has and
  this one lacks.
* A changed ``assertion``, ``scenario``, ``mode`` or ``judge_target`` is a changed ruler or
  question: the case is unanswered. When that is every shared simulation, the check stops.
* The ruling is a model's, so the verdict asks for that judge's measured TPR and TNR (MAR-2383).
* A run stores only ``config_id``, which does not change when the agent is edited: nothing here
  says which version of the agent a file tested. The same run on both sides is refused.
* Runs carry no price, so no saving is claimed.
"""
from __future__ import annotations

import json

from margin_referee import experiments, files, scoring

SAVE = "GET /v1/agents/simulation-runs/{id}"
#: What must be the same on both sides, with what an absent value means in their code.
RULER = {"assertion": None, "scenario": None, "mode": "text", "judge_target": "llm-judge"}


def parse(text: str) -> list:
    text = (text or "").strip()
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = [json.loads(line) for line in text.splitlines() if line.strip()]
    runs = doc if isinstance(doc, list) else [doc]
    if not runs or not all(isinstance(r, dict) and r.get("id") and r.get("simulation_id")
                           for r in runs):
        raise ValueError(f"not Stream simulation runs: save the response of {SAVE}")
    seen: set = set()
    for r in runs:
        if not isinstance(r.get("conversations"), list):
            raise ValueError(f"run {r['id']} has no conversations (the list call leaves them "
                             f"out): save the response of {SAVE} for each run")
        if r["id"] in seen:
            raise ValueError(f"run {r['id']} is in one file twice")
        seen.add(r["id"])
    return runs


def load(path: str) -> list:
    return parse(files.text(path))


def _outcome(conversation: dict):
    state = conversation.get("state")
    why = conversation.get("error_code") or conversation.get("error")
    why = f" ({why})" if why else ""
    if state in ("errored", "cancelled", "running", "pending"):
        return f"a conversation is {state}{why}"
    if conversation.get("ended") == "failed":
        return f"an error stopped a conversation{why}"
    if isinstance(conversation.get("passed"), bool):
        return 1.0 if conversation["passed"] else 0.0
    return f"a conversation has no ruling{why}"


def outcomes(runs: list) -> dict:
    """``{simulation: [1.0, 0.0 or why it has no answer, for each conversation]}``."""
    per: dict = {}
    for r in runs:
        talks = r["conversations"]
        got = [_outcome(c) if isinstance(c, dict) else "a conversation cannot be read"
               for c in talks]
        if isinstance(r.get("cases"), int) and r["cases"] > len(talks):
            got += [f"the run had {r['cases']} conversations and the file holds {len(talks)}"
                    ] * (r["cases"] - len(talks))
        per.setdefault(str(r["simulation_id"]), []).extend(
            got or ["a run has no conversations"])
    return per


def _ruler(runs: list) -> dict:
    out: dict = {}
    for r in runs:
        got = out.setdefault(str(r["simulation_id"]), {f: set() for f in RULER})
        for field, default in RULER.items():
            got[field].add(str(r.get(field) or default))
    return out


def _detail(k: str, runs: list, was: list, now: list) -> dict:
    mine = [r for r in runs if str(r["simulation_id"]) == k]
    said = [str(c["verdict"]) for r in mine for c in r["conversations"]
            if isinstance(c, dict) and _outcome(c) == 0.0 and c.get("verdict")]

    def passed(got: list) -> str:
        answered = [o for o in got if not isinstance(o, str)]
        return f"{answered.count(1.0)} of {len(answered)}" + (
            f" ({len(got) - len(answered)} more had no answer)" if len(answered) < len(got) else "")
    return {"input": mine[0].get("scenario"), "expected": mine[0].get("assertion"),
            "passed": {"before": passed(was), "after": passed(now)},
            "reason": " | ".join(dict.fromkeys(said))}


def compare(baseline: list, candidate: list, *, scorer=None, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0, max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two sets of runs. ``scorer`` and ``threshold`` do nothing: the judge's
    ``passed`` is the only score a run holds."""
    if rules is not None:
        raise ValueError("--rules cannot be checked on Stream simulation runs: a conversation "
                         "has no single final answer")
    if same := {r["id"] for r in baseline} & {r["id"] for r in candidate}:
        raise ValueError(f"both files hold run {sorted(same)[0]}: that is the same run twice")
    was, now = _ruler(baseline), _ruler(candidate)
    shared = was.keys() & now.keys()
    changed = {k: got for k in shared
               if (got := [f for f in RULER if len(was[k][f] | now[k][f]) > 1])}
    if shared and len(changed) == len(shared):
        fields = ", ".join(f for f in RULER if any(f in got for got in changed.values()))
        raise ValueError(f"nothing can be compared: every simulation in both files differs in its "
                         f"{fields}, so the question or the ruler changed between the runs")
    per = {"baseline": outcomes(baseline), "candidate": outcomes(candidate)}
    for k in shared:  # what one side never ran has no answer there
        most = max(len(got[k]) for got in per.values())
        for got in per.values():
            got[k] += [f"the other side has {most} conversations of it and this one {len(got[k])}"
                       ] * (most - len(got[k]))
    sides, reasons = {}, {}
    for side, got in per.items():
        sides[side], reasons[side] = experiments.combine(
            {k: [(o, None) for o in v] for k, v in got.items() if k not in changed})
        reasons[side].update({k: f"the {', '.join(fields)} differs between the runs"
                              for k, fields in changed.items()})
    v = experiments.judge(
        sides["baseline"], sides["candidate"], reasons=reasons, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged,
        labels=labels, scored_by=scoring.MODEL_JUDGE, critical=critical, stopped=stopped,
        cost_missing="not_recorded", cost_missing_why="Stream simulation runs carry no cost")
    configs = [sorted({str(r["config_id"]) for r in runs if r.get("config_id")})
               for runs in (baseline, candidate)]
    notes = ["These files do not say which version of the agent was tested (config_id stays the "
             "same after an edit): check that you know which file is which."]
    if configs[0] != configs[1] or len(configs[0]) > 1:
        notes.append(f"The files name different agents: {', '.join(configs[0]) or 'none'} before "
                     f"and {', '.join(configs[1]) or 'none'} after.")
    if any(len(got) > 1 for side in per.values() for got in side.values()):
        notes.append("Some simulations hold several conversations. Wordings after the first are "
                     "written anew in every run, so what is compared is how often each simulation "
                     "passes, never one conversation with another.")
    b, c = per["baseline"], per["candidate"]
    v.update(notes=notes, scorer="passed", threshold=1.0, source="stream", spend_usd=0.0,
             case_details={k: _detail(k, candidate, b[k], c[k]) for k in v["worse_cases"]},
             unscored={s: len(r) for s, r in reasons.items()},
             counts={s: {"rows": len(runs), "cases": len(per[s])}
                     for s, runs in (("baseline", baseline), ("candidate", candidate))})
    return v
