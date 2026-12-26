"""A second opinion on two Inspect (UK AISI ``inspect_ai``) eval logs you already ran: the baseline
and the candidate on the same task. Nothing is re-run and nothing is spent. The verdict is
:func:`margin_referee.decide.decide`'s, reached through the same pairing as a Braintrust check
(:func:`experiments.judge`).

A log is read as Inspect writes it. Field names are from ``inspect_ai`` 0.3.292's own source
(``inspect_ai/log/_log.py``, ``inspect_ai/log/_recorders/eval.py``,
``inspect_ai/scorer/_metric.py``, read 2026-11-28):

* A ``.json`` log is one ``EvalLog``: ``status`` (``started``, ``success``, ``cancelled``,
  ``error``), ``eval`` (``task``, ``model``, ...) and ``samples``.
* A ``.eval`` log is a zip: ``header.json`` (the ``EvalLog`` without samples;
  ``_journal/start.json`` while a run is still going) and one ``samples/<id>_epoch_<n>.json``
  per sample and epoch. Inspect compresses it with zstd, which Python's own ``zipfile`` reads
  from 3.14. On older Pythons it is read through ``zipfile_zstd`` when that is installed
  (``inspect_ai`` installs it); otherwise run ``inspect log convert --to json`` first.
* A sample (``EvalSample``) carries ``id``, ``epoch``, ``scores`` (``{scorer: Score}``, a Score's
  ``value`` a string, number, boolean, list or dict), ``output`` (``completion``, ``choices``),
  ``metadata``, ``model_usage`` (``{model: {..., total_cost}}``) and ``error``.

The rules:

* Cases are paired across the two logs by sample ``id``. Epochs are repeats of one case: it passes
  only if every epoch passed (Inspect itself reports the mean over epochs; the referee is stricter).
* A sample passes on a determined score for ``scorer`` at or above ``threshold`` (default 1.0).
  A score value is read the way Inspect's ``value_to_float`` reads it: ``C`` 1, ``P`` 0.5, ``I``
  and ``N`` (no answer) 0, ``yes``/``true`` 1, ``no``/``false`` 0, a numeric string as its number.
* Nothing is guessed. A sample with no such score, a list or dict value, or an error is UNANSWERED,
  each with its reason. Unanswered is never a fail and never a pass, and it blocks a promotion.
* Cost is the sample's ``model_usage`` ``total_cost`` summed over models and epochs. A model with
  none (or zero) leaves the case with no recorded cost, and then no saving is claimed.
* A log whose ``status`` is not ``success`` is incomplete evidence: the verdict says why.
"""
from __future__ import annotations

import json
import math
import zipfile
from typing import Optional

from margin_referee import decide, endpoints, experiments, scoring

_WORDS = {"c": 1.0, "p": 0.5, "i": 0.0, "n": 0.0, "yes": 1.0, "true": 1.0, "no": 0.0,
          "false": 0.0}
ZSTD = ("this .eval log is zstd-compressed and this Python cannot read zstd zips: run "
        "`inspect log convert --to json <log>` (or `pip install zipfile-zstd`) and pass the "
        ".json log")


def parse(text: str) -> dict:
    """A ``.json`` log's text, as a dict (``{}`` when empty)."""
    text = (text or "").strip()
    doc = json.loads(text) if text else {}
    if not isinstance(doc, dict):
        raise ValueError("an Inspect log is one JSON object (an EvalLog)")
    return doc


def _read_zip(path: str) -> dict:
    try:
        import zipfile_zstd  # noqa: F401  (registers zstd with zipfile; inspect_ai installs it)
    except ImportError:
        pass
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        try:
            head = next((n for n in ("header.json", "_journal/start.json") if n in names), None)
            log = json.loads(z.read(head)) if head else {}
            log["samples"] = [json.loads(z.read(n)) for n in sorted(names)
                              if n.startswith("samples/") and n.endswith(".json")]
        except NotImplementedError:  # the compression method this zipfile cannot read
            raise ValueError(ZSTD)
    if head != "header.json":
        log.setdefault("status", "started")  # no header yet: the run never finished writing
    return log


def load(path: str) -> dict:
    """An ``.eval`` (zip) or ``.json`` Inspect log from disk."""
    if zipfile.is_zipfile(path):
        return _read_zip(path)
    with open(path) as f:
        return parse(f.read())


def value(v) -> Optional[float]:
    """A Score value as a number, or None when it is not one determined value."""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str):
        w = v.strip().lower()
        if w in _WORDS:
            return _WORDS[w]
        try:
            f = float(w)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _cost(sample: dict) -> Optional[float]:
    usage = sample.get("model_usage")
    if not isinstance(usage, dict) or not usage:
        return None
    total = 0.0
    for u in usage.values():
        c = u.get("total_cost") if isinstance(u, dict) else None
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) \
                or c <= 0:
            return None  # an unpriced model is not a free one
        total += c
    return total


def _outcome(sample: dict, scorer: str, threshold: float):
    if sample.get("error"):
        return "the sample errored"
    scores = sample.get("scores") if isinstance(sample.get("scores"), dict) else {}
    if scorer not in scores:
        return f"the sample has no '{scorer}' score"
    s = scores[scorer]
    f = value(s.get("value") if isinstance(s, dict) else None)
    if f is None:
        return f"the '{scorer}' score is not one value"
    return 1.0 if f >= threshold else 0.0


def key(sample: dict) -> str:
    return f"sample:{sample.get('id')}"


def _sent(x):
    """A sample's input without what Inspect fills in anew on every run: a chat message's ``id``,
    ``source`` and ``metadata``. Everything else stays, so a field not known here (a tool
    message's ``error`` is sent to the model in place of its content, and so is some of a content
    part's ``internal``) reads as a changed question, never as the same one."""
    if not isinstance(x, list):
        return x
    return [{k: v for k, v in m.items() if v is not None and k not in ("id", "source", "metadata")}
            if isinstance(m, dict) and "role" in m else m for m in x]


def per_sample(log: dict, scorer: str, threshold: float) -> dict:
    """``{case: [(outcome, cost, epoch), ...]}``, one entry per epoch. The outcome is 1.0, 0.0,
    or the reason the sample is unanswered."""
    out: dict = {}
    for s in log.get("samples") or []:
        if isinstance(s, dict) and s.get("id") is not None:
            out.setdefault(key(s), []).append(
                (_outcome(s, scorer, threshold), _cost(s), s.get("epoch", 1)))
    return out


def cases(log: dict, scorer: str, threshold: float) -> tuple:
    """``({case: (passed, cost)}, {case: why unanswered}, counts)`` for one log."""
    per = per_sample(log, scorer, threshold)
    out, reasons = experiments.combine({k: [(o, c) for o, c, _ in v] for k, v in per.items()})
    return out, reasons, {"samples": sum(len(v) for v in per.values()), "cases": len(per),
                          "repeated": sum(len(v) > 1 for v in per.values()),
                          "costed": sum(1 for _, c in out.values() if c is not None)}


def model(log: dict) -> str:
    ev = log.get("eval") if isinstance(log.get("eval"), dict) else {}
    return str(ev.get("model") or "")


def answered_by_others(log: dict) -> dict:
    """``{model: samples}`` for the samples another model answered: a sample's
    ``output.model`` ("Model used for generation" in Inspect's source) against ``eval.model``. Only
    the sample's last answer is recorded there."""
    asked = model(log)
    if not asked or asked.startswith("mockllm/"):
        return {}
    names = [o["model"] for s in log.get("samples") or [] if isinstance(s, dict)
             and isinstance(o := s.get("output"), dict) and isinstance(o.get("model"), str)
             and endpoints._NAME.fullmatch(o["model"])]
    return endpoints.others(asked, names)


def _labels(log: dict, of) -> dict:
    return {key(s): of(s) for s in log.get("samples") or []
            if isinstance(s, dict) and s.get("id") is not None and of(s)}


def outputs(log: dict) -> list:
    """``(case, output)`` per sample: the completion text and the first choice's tool calls."""
    out = []
    for s in log.get("samples") or []:
        o = s.get("output") if isinstance(s, dict) else None
        if not isinstance(o, dict) or s.get("id") is None:
            continue
        choices = o.get("choices") or [{}]
        msg = (choices[0] or {}).get("message") if isinstance(choices[0], dict) else {}
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        out.append((key(s), {"content": o.get("completion") or "", "tool_calls": calls}))
    return out


def compare(baseline: dict, candidate: dict, *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0,
            max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two Inspect logs. ``rules`` are release rules, checked on each sample's
    output."""
    b, b_why, b_n = cases(baseline, scorer, threshold)
    c, c_why, c_n = cases(candidate, scorer, threshold)
    notes = [stopped] if stopped else []
    for side, log in (("baseline", baseline), ("candidate", candidate)):
        if log.get("status") != "success":
            notes.append(f"the {side} log's status is {log.get('status') or 'not recorded'}")
    nothing = not b_n["costed"] or not c_n["costed"]
    fails = None if rules is None else experiments.paired_fails(
        *(experiments.output_fails(outputs(side), rules) for side in (baseline, candidate)),
        rules=rules)
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels,
        scored_by=scoring.UNKNOWN,  # an Inspect scorer is a code check or a model grader, and the log does not say which
        critical=critical, stopped="; ".join(notes), rules=rules, rule_fails=fails,
        questions=tuple(experiments.asked(
            (key(s), [_sent(s["input"]), s["choices"]] if s.get("choices")
             else _sent(s.get("input")),
             s.get("target")) for s in log.get("samples") or []
            if isinstance(s, dict) and s.get("id") is not None) for log in (baseline, candidate)),
        cost_missing="not_recorded" if nothing else "unknown",
        cost_missing_why=("the logs carry no total_cost" if nothing
                          else "some samples carry no total_cost"),
        seg_of={**_labels(baseline, experiments.segment_of),
                **_labels(candidate, experiments.segment_of)},
        group_of={**_labels(baseline, experiments.group_of),
                  **_labels(candidate, experiments.group_of)})
    v.update(scorer=scorer, threshold=threshold, source="inspect", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n},
             models={"baseline": model(baseline), "candidate": model(candidate)})
    others = {side: got for side, log in (("baseline", baseline), ("candidate", candidate))
              if (got := answered_by_others(log))}
    if others:
        v = decide.answered(v, others, str(model(baseline)), str(model(candidate)), tuple(
            side for side, log in (("baseline", baseline), ("candidate", candidate)) if "azure" in str(model(log)).lower()))
    return v
