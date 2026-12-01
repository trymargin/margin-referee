"""The verdict on a Hurdle suite you already ran: baseline vs a condition, or one model vs another.

Hurdle (Together AI, open source) runs Claude Code or Codex on your tasks under conditions (say
``baseline`` and ``with-skill``) and repeats each, then shows pass rates. It does not say whether
the difference is real. This reads the runs it saved and answers that, without running anything:

    margin-referee hurdle .hurdle --compare condition --baseline baseline --candidate with-skill
    margin-referee hurdle .hurdle --compare model \
        --baseline claude-opus-4-8 --candidate claude-sonnet-4-6

Read from Hurdle's local result store: ``<root>/runs/run_*/revisions/NNNNNN.json``, the
highest revision being the run's record. Only ``state == "complete"`` records count.

Verified against Hurdle's own source (read 2026-11-30, ``togethercomputer/hurdle``):

* ``harness/types/result-store.d.ts`` — ``RunId = "run_${string}"``, ``RunState`` includes
  ``"complete"``, ``RunVerdict = "pass" | "fail" | "incomplete" | "unknown"``, and a complete
  record carries ``snapshot``, ``execution`` and ``metrics.common``.
* ``harness/types/run-plan.d.ts`` — ``snapshot.target.id``, ``snapshot.task.id``,
  ``snapshot.condition.id``, ``snapshot.agent.adapterId`` / ``.requestedModel`` unchanged in
  schema V2.
* ``viewer/lib/run-cost.mjs`` — the cost key is ``metrics.common.reportedCostUsd`` first, then
  ``costUsd``.

* A case is one task (with its target), compared within the same agent runner and, for a
  condition comparison, the same model; for a model comparison, the same condition.
* Repeats: a case passes only if every repeat passed (the strict pass^k), which is what "it
  works" means for an agent you ship. pass@1 (the share of repeats that passed) is reported too.
* A run whose verdict is ``incomplete`` or ``unknown`` leaves its case unanswered, never failed
  and never passed, and an unanswered case blocks a promotion. So does a run whose
  ``runTrust.status`` is anything but ``"trusted"``.
* An observation-only task (``snapshot.task.observationOnly`` / ``snapshot.evaluation.taskKind ==
  "observation"``) is never scored — Hurdle sets its verdict to ``unknown`` by design — so it is
  excluded from the comparison and counted in ``observation_runs_skipped``, rather than blocking
  every promotion.
* Cost: read from ``metrics.common.reportedCostUsd`` then ``costUsd``. Without it no saving is
  claimed. (Tolerated aliases below are unverified fallbacks, not Hurdle keys.)
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Optional

from margin_referee.decide import Evidence, decide

#: ``reportedCostUsd`` then ``costUsd`` are Hurdle's own keys (viewer/lib/run-cost.mjs).
#: The rest are unverified conveniences; the first two are the ones to trust.
_COST_KEYS = ("reportedCostUsd", "costUsd", "cost_usd", "totalCostUsd", "agentCostUsd")


def load_runs(root: str) -> list[dict]:
    """The latest complete record of every run under a Hurdle result-store root."""
    base = pathlib.Path(root)
    runs_dir = base / "runs" if (base / "runs").is_dir() else base
    out = []
    for run in sorted(runs_dir.glob("run_*")):
        revs = sorted((run / "revisions").glob("[0-9][0-9][0-9][0-9][0-9][0-9].json"))
        if not revs:
            continue
        try:
            rec = json.loads(revs[-1].read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(rec, dict) and rec.get("state") == "complete"
                and isinstance(rec.get("snapshot"), dict)):
            out.append(rec)
    return out


def _model(rec: dict) -> str:
    agent = (rec.get("snapshot") or {}).get("agent") or {}
    execution = rec.get("execution") or {}
    return str(agent.get("requestedModel") or execution.get("observedModel") or "default")


def _cost(rec: dict) -> Optional[float]:
    common = (rec.get("metrics") or {}).get("common") or {}
    for k in _COST_KEYS:
        v = common.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0:
            return float(v)
    return None


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _observation(rec: dict) -> bool:
    """An observation-only task. Hurdle marks its verdict ``unknown`` by design, so it carries
    no pass/fail signal and must not be paired as a case."""
    snap = _d(rec.get("snapshot"))
    return (_d(snap.get("task")).get("observationOnly") is True
            or _d(snap.get("evaluation")).get("taskKind") == "observation")


def _trusted(rec: dict) -> bool:
    """False when Hurdle recorded the run as not trusted (record v3 ``runTrust``)."""
    status = _d(rec.get("runTrust")).get("status")
    return status in (None, "trusted")


def _arm(rec: dict, compare: str) -> str:
    snap = _d(rec.get("snapshot"))
    return str(_d(snap.get("condition")).get("id")) if compare == "condition" else _model(rec)


def _case(rec: dict, compare: str) -> str:
    snap = _d(rec.get("snapshot"))
    held = _model(rec) if compare == "condition" else str(_d(snap.get("condition")).get("id"))
    return "/".join([str(_d(snap.get("target")).get("id")),
                     str(_d(snap.get("task")).get("id")),
                     str(_d(snap.get("agent")).get("adapterId")), held])


def tally(runs: list[dict], compare: str, arm: str) -> dict:
    """``{case: {"passed": n, "failed": n, "undecided": n, "cost": [..]}}`` for one arm."""
    out: dict = {}
    for rec in runs:
        if _arm(rec, compare) != arm:
            continue
        t = out.setdefault(_case(rec, compare), {"passed": 0, "failed": 0, "undecided": 0,
                                                 "cost": []})
        verdict = rec.get("verdict") if _trusted(rec) else None
        t["passed" if verdict == "pass" else "failed" if verdict == "fail" else "undecided"] += 1
        t["cost"].append(_cost(rec))
    return out


def compare(runs: list[dict], *, by: str, baseline: str, candidate: str,
            candidates: int = 1) -> dict:
    if by not in ("condition", "model"):
        raise ValueError("compare is condition or model")
    observed = sum(1 for r in runs if _observation(r))
    scored = [r for r in runs if not _observation(r)]
    b, c = tally(scored, by, baseline), tally(scored, by, candidate)
    pairs, unanswered, cost, costed = [], [], {"baseline": 0.0, "candidate": 0.0}, True
    reliability = {}
    for k in sorted(b.keys() | c.keys()):
        if k not in b or k not in c:
            unanswered.append((k, "baseline" if k not in b else "candidate", "no runs"))
            continue
        if b[k]["undecided"] or c[k]["undecided"]:
            unanswered.append((k, "both", "a run was incomplete or unknown"))
            continue
        strict = {s: 1.0 if t["failed"] == 0 else 0.0 for s, t in (("baseline", b[k]),
                                                                   ("candidate", c[k]))}
        pairs.append((k, strict["baseline"], strict["candidate"]))
        reliability[k] = {s: f"{t['passed']}/{t['passed'] + t['failed']}"
                          for s, t in (("baseline", b[k]), ("candidate", c[k]))}
        costs = b[k]["cost"] + c[k]["cost"]
        if any(x is None for x in costs):
            costed = False
        else:
            cost["baseline"] += sum(b[k]["cost"]) / len(b[k]["cost"])
            cost["candidate"] += sum(c[k]["cost"]) / len(c[k]["cost"])
    v = decide(Evidence(
        pairs=pairs, unanswered=unanswered, candidates_tried=candidates,
        cost={s: x / len(pairs) for s, x in cost.items()} if costed and pairs else None,
        cost_missing_why="the runs carry no cost"))
    v.update(compare=by, baseline=baseline, candidate=candidate, spend_usd=0.0,
             runs_read=len(runs), observation_runs_skipped=observed,
             repeats_passed=reliability,
             arms_seen=sorted({_arm(r, by) for r in runs}))
    return v


def _demo() -> None:
    def rec(task, cond, model, verdict, i):
        return {"state": "complete", "verdict": verdict, "id": f"run_{task}{cond}{model}{i}",
                "snapshot": {"target": {"id": "api"}, "task": {"id": task},
                             "condition": {"id": cond},
                             "agent": {"adapterId": "claude-code", "requestedModel": model}}}
    runs = [rec(f"t{t}", cond, "m", "pass", i) for t in range(120)
            for cond in ("baseline", "with-skill") for i in range(3)]
    v = compare(runs, by="condition", baseline="baseline", candidate="with-skill")
    assert v["quality"] == "holds" and v["cost"] == "unknown" and not v["promoted"], v
    runs[1]["verdict"] = "fail"  # one repeat of t0 on baseline fails: t0 fails strictly
    v = compare(runs, by="condition", baseline="baseline", candidate="with-skill")
    assert v["repeats_passed"]["api/t0/claude-code/m"]["baseline"] == "2/3"
    runs[2]["verdict"] = "incomplete"
    assert compare(runs, by="condition", baseline="baseline",
                   candidate="with-skill")["unanswered"] == 1


if __name__ == "__main__":
    _demo()
