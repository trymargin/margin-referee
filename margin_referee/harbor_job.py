"""The verdict on two Harbor jobs you already ran on the same tasks: say a coding agent with no
skill and with a candidate skill (``harbor run --skill``), or two models. Nothing is re-run.

    margin-referee check jobs/no-skill jobs/skill-v2 --source harbor --scorer reward

Read from a Harbor job directory (Harbor's ``TrialResult``, read 2026-12-03 from
harbor-framework/harbor ``src/harbor/models/trial/result.py`` and its docs): every
``<job>/<trial>/result.json`` with ``task_name``, ``task_checksum``, ``verifier_result.rewards``
(``{"reward": 1.0}``, or several keys from ``reward.json``), ``exception_info`` and
``agent_result.cost_usd``. A path to one ``result.json``, or a JSON list of trial results, is
read too.

The rules:

* A case is one task: its ``task_name`` together with its ``task_checksum``. A task whose
  checksum differs between the two jobs was changed, so it is not paired.
* When a job ran more than one agent (Claude Code, Codex, Cursor...), a case is one task on one
  agent (``agent_info.name``), and each agent is a segment: a change proven worse on any one
  agent does not ship, whatever the pooled reading. With one agent a side, two different agents
  still pair task by task.
* Repeats (``-k`` trials of a task): the case passes only if every trial passed.
* A trial passes on ``rewards[scorer]`` at or above ``threshold`` (default 1.0).
* Nothing is guessed. A trial with no reward (the verifier broke, or the container never
  started), a reward without that key, or any exception other than the agent timing out leaves
  the case UNANSWERED with its reason. An agent timeout that the verifier still graded counts as
  graded: running out of time is the agent's result, not the machine's.
* A trial stopped at its time or cost limit is said to be (``limits``, and the verdict's
  reason): the agent did not choose to stop there.
* The verdict lists each side's skills: the content digest from each trial's ``lock.json``
  when present, else the ``config.agent.skills`` entries.
* Cost per case is the sum of each trial's ``agent_result.cost_usd``; when any trial lacks it, no
  saving is claimed.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Optional

from margin_referee import experiments, files as files_mod, scoring
from margin_referee.mlflow_eval import value

#: The one exception after which the verifier's reward still says something about the agent.
GRADED_DESPITE = {"AgentTimeoutError"}
#: Harbor's exception names for a run cut off from outside (``trial/errors.py``; LiteLLM's
#: ``BudgetExceededError``). A verifier timeout is the grader's limit, not the agent's.
LIMITS = {"AgentTimeoutError": "time", "BudgetExceededError": "cost"}


def load(path: str) -> list:
    p = pathlib.Path(path)
    if p.is_dir():
        dirs = sorted(d for d in p.iterdir() if d.is_dir())
        files = [d / "result.json" for d in dirs if (d / "result.json").is_file()]
        if not files:
            raise ValueError(f"no <trial>/result.json under {p}: point at a Harbor job directory")
        missing = [d.name for d in dirs if not (d / "result.json").is_file()]
        if missing:  # a crashed repeat must not vanish and let its task pass on the rest
            raise ValueError(f"{len(missing)} trial directories have no result.json (first: "
                             f"{missing[0]}): finish or remove them before judging the job")
        done = p / "result.json"  # the job's own record: how many trials it set out to run
        total = (json.loads(files_mod.text(done)) or {}).get("n_total_trials") if done.is_file() else 0
        if isinstance(total, int) and total > len(files):
            # Stopped early on both sides, the tasks that ran still pair and could read as a pass.
            raise ValueError(f"{p} ran {len(files)} of {total} planned trials: finish it "
                             f"(harbor job resume -p {p}) before judging the job")
        trials = [json.loads(files_mod.text(f)) for f in files]
        for f, t in zip(files, trials):  # the skill digests Harbor resolved (lock.json)
            lock = f.parent / "lock.json"
            if lock.is_file() and isinstance(t, dict):
                t["_lock_skills"] = (json.loads(files_mod.text(lock)) or {}).get("skills") or []
    else:
        doc = json.loads(files_mod.text(p))
        trials = doc if isinstance(doc, list) else [doc]
    if not all(isinstance(t, dict) and "task_name" in t for t in trials):
        raise ValueError("not Harbor trial results: each needs task_name")
    return trials


def agent(trial: dict) -> str:
    return str((trial.get("agent_info") or {}).get("name") or "")


def versions(trials: list) -> list:
    """Each agent program with its version, as "claude-code 2.1.318"."""
    seen = {(agent(t), str((t.get("agent_info") or {}).get("version") or "")) for t in trials}
    return sorted(f"{name} {version}" for name, version in seen if name and version)


def key(trial: dict, by_agent: bool = False) -> Optional[str]:
    if not trial.get("task_name"):
        return None
    task = f"{trial['task_name']}@{trial.get('task_checksum') or ''}"
    return f"{agent(trial)}|{task}" if by_agent else task


def limit(trial: dict) -> Optional[str]:
    """"time" or "cost" when the trial (or one of its steps) was cut off at that limit."""
    for part in [trial, *(trial.get("step_results") or [])]:
        kind = LIMITS.get((part.get("exception_info") or {}).get("exception_type"))
        if kind:
            return kind
    return None


def _outcome(trial: dict, scorer: str, threshold: float):
    exc = (trial.get("exception_info") or {}).get("exception_type")
    rewards = (trial.get("verifier_result") or {}).get("rewards")
    if exc in LIMITS and (not rewards or exc not in GRADED_DESPITE):
        return f"stopped at its {LIMITS[exc]} limit, not graded"
    if not rewards:
        return f"no reward ({exc or 'the verifier wrote none'})"
    if exc and exc not in GRADED_DESPITE:
        return f"the trial raised {exc}"
    if scorer not in rewards:
        return f"the reward has no '{scorer}' key"
    v = value(rewards[scorer])
    if v is None:
        return f"the '{scorer}' reward is not a number"
    return 1.0 if v >= threshold else 0.0


def skills(trials: list) -> list:
    """The skills each side's agent was given, so a skill comparison names what it compared:
    ``name@sha256:<first 12 hex>`` from the trial's ``lock.json`` (Harbor's ``AgentSkillLock``:
    the digest of the skill's content), else the ``config.agent.skills`` entries as recorded."""
    out = set()
    for t in trials:
        locked = [x for x in t.get("_lock_skills") or [] if isinstance(x, dict) and x.get("digest")]
        if locked:
            out |= {f"{x.get('name')}@{str(x['digest'])[:19]}" for x in locked}
        else:
            agent_cfg = (t.get("config") or {}).get("agent") or {}
            out |= {str(s) for s in agent_cfg.get("skills") or []}
    return sorted(out)


def _cost(trial: dict) -> Optional[float]:
    c = (trial.get("agent_result") or {}).get("cost_usd")
    ok = isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) and c >= 0
    return float(c) if ok else None


def cases(trials: list, scorer: str, threshold: float, by_agent: bool = False) -> tuple:
    per: dict = {}
    unkeyed = 0
    for t in trials:
        k = key(t, by_agent)
        if k is None:
            unkeyed += 1
            continue
        per.setdefault(k, []).append((_outcome(t, scorer, threshold), _cost(t)))
    out, reasons = experiments.combine(per)
    return out, reasons, {"rows": len(trials), "unkeyed": unkeyed, "cases": len(per),
                          "repeated": sum(len(v) > 1 for v in per.values())}


def _changed(mine: list, other: list, by_agent: bool) -> set:
    """Keys of tasks on both sides under different checksums: edited between the jobs."""
    theirs = {k for t in other if (k := key(t))}
    names = {t.get("task_name") for t in other}
    return {key(t, by_agent) for t in mine
            if key(t) and key(t) not in theirs and t.get("task_name") in names}


def compare(baseline: list, candidate: list, *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0, max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two jobs' trials. Release ``rules`` are not checked here: a trial result
    holds no final answer to check them on."""
    if rules is not None:
        raise ValueError("--rules cannot be checked on Harbor trial results: they hold no answer")
    by_agent = any(len({agent(t) for t in side}) > 1 for side in (baseline, candidate))
    b, b_why, b_n = cases(baseline, scorer, threshold, by_agent)
    c, c_why, c_n = cases(candidate, scorer, threshold, by_agent)
    seg_of = ({k: agent(t) for t in baseline + candidate if (k := key(t, True))}
              if by_agent else {})
    for k in _changed(baseline, candidate, by_agent) | _changed(candidate, baseline, by_agent):
        # say so, rather than the generic "not in export"; the case stays unanswered
        for out, why in ((b, b_why), (c, c_why)):
            out.pop(k, None)
            why[k] = "the task changed between the jobs (its checksum differs)"
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels,
        scored_by=scoring.UNKNOWN,  # a verifier may be a test script or a model judge
        critical=critical, stopped=stopped, seg_of=seg_of,
        cost_missing="not_recorded", cost_missing_why="a trial has no agent_result.cost_usd")
    v.update(skills={"baseline": skills(baseline), "candidate": skills(candidate)})
    cut = {side: {kind: n for kind in ("time", "cost")
                  if (n := sum(limit(t) == kind for t in trials))}
           for side, trials in (("baseline", baseline), ("candidate", candidate))}
    if any(cut.values()):
        said = ", ".join(f"{n} {side} trial(s) at the {kind} limit"
                         for side, kinds in cut.items() for kind, n in kinds.items())
        v["limits"] = cut
        v["why"] += f". Stopped by a limit, not by the agent: {said}"
    ran = {"baseline": versions(baseline), "candidate": versions(candidate)}
    v["agent_versions"] = ran
    names = [{x.rsplit(" ", 1)[0] for x in side} for side in ran.values()]
    if names[0] == names[1] and ran["baseline"] != ran["candidate"]:   # another agent is no surprise
        v["why"] += (". The agent program changed too, so this compares both changes at once: "
                     f"{', '.join(ran['baseline'])} against {', '.join(ran['candidate'])}")
    v.update(scorer=scorer, threshold=threshold, source="harbor", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n})
    return v
