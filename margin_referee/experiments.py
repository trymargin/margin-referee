"""A second opinion on a comparison you already ran: two scored Braintrust experiments in, the
switch verdict out. Nothing is re-run and nothing is spent.

An experiment is read as Braintrust stores it: a list of events (a JSON array, JSONL, or the
``{"events": [...]}`` page that ``/v1/experiment/<id>/fetch`` returns). One case is one root span
(``span_id == root_span_id``; every event when there are no span ids). Cases are paired across the
two experiments by dataset record (``origin.id``, else ``dataset_record_id``), else by ``input``, else
by the row's own ``id``. Several rows with none of these cannot be told apart and are refused.

A case passes when the named score is at least ``threshold`` (default 1.0: full credit only). A
case with no such score is left out and counted. A case one experiment has and the other lacks is
unanswered, and an unanswered case blocks a promotion. Cost is ``metrics.estimated_cost`` summed
per case when both experiments logged it; without it the verdict says the saving is unknown.
"""
from __future__ import annotations

import json
import math
import re
import os
import pathlib
import urllib.parse
import urllib.request
import zipfile
from typing import Iterable, Optional

from margin_referee import files, flags, labels as labels_mod, rules as rules_mod, scoring
from margin_referee.decide import MIN_SEGMENT_CASES, OPTIONAL_NEXT, Evidence, decide

API = "https://api.braintrust.dev"


def parse_events(text: str) -> list[dict]:
    text = (text or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except ValueError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        # a file with one row in it is one row, not a page of events
        data = [data] if "events" not in data and "scores" in data else data.get("events", [])
    return [e for e in data if isinstance(e, dict)] if isinstance(data, list) else []


def fetch(experiment_id: str, api_key: str, base: str = API, page: int = 1000) -> list[dict]:
    """Every event of one experiment, through Braintrust's REST API, cursor-paged.

    ponytail: never run against a live key yet; the shape is Braintrust's published OpenAPI
    (``/v1/experiment/{id}/fetch`` -> ``{"events", "cursor"}``). Export to a file if it differs."""
    out, cursor = [], None
    while True:
        q = {"limit": page, **({"cursor": cursor} if cursor else {})}
        req = urllib.request.Request(
            f"{base}/v1/experiment/{urllib.parse.quote(experiment_id)}/fetch?"
            + urllib.parse.urlencode(q), headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.load(r)
        events = body.get("events") or []
        out.extend(e for e in events if isinstance(e, dict))
        cursor = body.get("cursor")
        if not events or not cursor:
            return out


class UnmatchedRows(ValueError):
    """Rows that cannot be matched between two runs: the file's shape, never a result."""


def _key(e: dict) -> str:
    origin = e.get("origin") if isinstance(e.get("origin"), dict) else {}
    rid = origin.get("id") or e.get("dataset_record_id")
    if rid:
        return f"record:{rid}"
    if e.get("input") is None and isinstance(e.get("id"), (str, int)) and str(e["id"]).strip():
        return f"id:{e['id']}"
    return "input:" + json.dumps(e.get("input"), sort_keys=True, default=str)


def _roots(events: Iterable[dict]) -> list[dict]:
    events = list(events)
    with_ids = [e for e in events if e.get("span_id") and e.get("root_span_id")]
    if not with_ids:
        return events
    return [e for e in with_ids if e["span_id"] == e["root_span_id"]]


def segment_of(e: dict) -> str:
    """An event's segment label: ``metadata.segment``, else ``metadata.category``, else a plain ``segment`` on the
    row, which is where a case file has it."""
    meta = e.get("metadata") if isinstance(e.get("metadata"), dict) else {}
    for v in (meta.get("segment"), meta.get("category"), e.get("segment")):
        if isinstance(v, (str, int)) and str(v).strip():
            return str(v).strip()[:64]
    return ""


def group_of(e: dict) -> str:
    """An event's declared group (``metadata.group``): the cluster the case belongs to. Never a plain ``group`` on
    the row, which may be anything: one value on every row would make one case of them all."""
    meta = e.get("metadata") if isinstance(e.get("metadata"), dict) else {}
    v = meta.get("group")
    return str(v).strip()[:128] if isinstance(v, (str, int)) and not isinstance(v, bool) \
        and str(v).strip() else ""


def _number(v) -> Optional[float]:
    """``v`` as a finite figure of zero or more, else None. An integer can be too big for one."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except OverflowError:
        return None
    return v if math.isfinite(v) and v >= 0 else None


def metrics_of(events: Iterable[dict], scorer: str) -> dict:
    """``{case key: {metric: mean over its repeats}}`` from each scored root span's ``metrics``,
    with ``estimated_cost`` as ``cost``. A mean, so one side run three times is not three times the
    work. A metric that any repeat lacks is left out: a partial figure is not a figure."""
    seen: dict = {}
    for e in _roots(events):
        if _score(e, scorer) is None:
            continue  # ``cases`` leaves it out too
        m = e.get("metrics") if isinstance(e.get("metrics"), dict) else {}
        got = {"cost" if k == "estimated_cost" else k: _number(v) for k, v in m.items()}
        seen.setdefault(_key(e), []).append({k: v for k, v in got.items() if v is not None})
    return {k: {m: sum(r[m] for r in rows) / len(rows)
                for m in rows[0] if all(m in r for r in rows)} for k, rows in seen.items()}


def groups(events: Iterable[dict]) -> dict:
    """``{case key: group}`` for the root spans that declare one."""
    return {_key(e): group_of(e) for e in _roots(events) if group_of(e)}


def critical_keys(events: Iterable[dict]) -> tuple:
    """The case keys whose root span says ``metadata.critical`` is ``true`` (MAR-1778)."""
    return marked_keys(events, "critical")


def marked_keys(events: Iterable[dict], name: str) -> tuple:
    """The case keys whose root span says ``metadata.<name>`` is ``true``."""
    return tuple(sorted({_key(e) for e in _roots(events) if isinstance(e.get("metadata"), dict)
                         and e["metadata"].get(name) is True}))


def segments(events: Iterable[dict]) -> dict:
    """``{case key: segment}`` for the root spans that carry one."""
    return {_key(e): segment_of(e) for e in _roots(events) if segment_of(e)}


def _score(e: dict, scorer: str) -> Optional[float]:
    """A row's score between 0 and 1, or None. The one test of whether a row is scored. A score kept on
    the row itself (``{"id": "c1", "correct": true}``) is read when "scores" does not have that name."""
    held = e["scores"] if isinstance(e.get("scores"), dict) else {}
    s = held[scorer] if scorer in held else e.get(scorer)
    return float(s) if isinstance(s, (int, float)) and 0.0 <= s <= 1.0 else None


def nothing_scored(sides: dict, scorer: str) -> Optional[tuple]:
    """``(why, next)`` when a side has rows and none of them carries the named score, else None.
    2026-12-29: 240 rows with the score outside "scores" were told that the gap was too close and
    to write other cases, though not one score had been read."""
    bare = {s: rows for s, rows in sides.items()
            if rows and not any(_score(e, scorer) is not None for e in rows)}
    if not bare:
        return None
    rows = [e for r in bare.values() for e in r]
    names = sorted({str(n) for e in rows if isinstance(e.get("scores"), dict)
                    for n in e["scores"] if _score(e, n) is not None})
    why = f"no row in the {' or the '.join(bare)} has a score named {scorer!r} between 0 and 1"
    odd = next((x for e in rows for x in ((e.get("scores") if isinstance(e.get("scores"), dict) else {}).get(scorer),
                                          e.get(scorer)) if x is not None), None)
    if odd is not None:
        fix = f"{scorer!r} is there with values such as {repr(odd)[:40]}. Write each one as a number from 0 to 1"
    elif names:
        fix = f"The scores there are: {', '.join(names[:8])}. Name one of them"
    elif named := sorted({k for e in rows for k in ("pass", "passed", "success", "correct", "score")
                          if _score(e, k) is not None}):
        fix = f"The rows have {', '.join(named)}. Name one of them"
    else:
        fix = f'Give each row its score like this: {{"{scorer}": 1}}'
    zero = (" If the model itself never finished a case, score that case 0." if len(bare) < 2 else "")
    return why, (f"{fix}, then run it again.{zero} No comparison was made, so this says nothing "
                 "about the change.")


class Cases(dict):
    """``{case: (passed 0/1, cost or None)}``, with ``tries``: ``{case: [1.0, 0.0 or why it has no
    answer, for each repeat]}``, which the strict result alone would hide (decide.rates_of)."""
    def __init__(self, out: dict, tries: dict):
        super().__init__(out)
        self.tries = tries


def cases(events: Iterable[dict], scorer: str, threshold: float) -> tuple[dict, int]:
    """``{case key: (passed 0/1, cost or None)}`` and how many rows had no usable score. A case run
    several times passes only if every run did, and ``tries`` keeps each of them: one run with no score leaves it out, unless
    another run failed it (as :func:`combine` does)."""
    out, unscored, half, tries = {}, 0, set(), {}
    roots = _roots(events)
    if (nameless := sum(_key(e) == "input:null" for e in roots)) > 1:
        raise UnmatchedRows(f"{nameless} rows have no input, no id and no dataset_record_id, so the cases "
                         "cannot be told apart or matched. Give each row an id")
    for e in roots:
        s = _score(e, scorer)
        if s is None:
            unscored += 1
            half.add(_key(e))
            tries.setdefault(_key(e), []).append("no usable score")
            continue
        metrics = e.get("metrics") if isinstance(e.get("metrics"), dict) else {}
        cost = metrics.get("estimated_cost")
        numeric = (isinstance(cost, (int, float)) and not isinstance(cost, bool)
                   and math.isfinite(cost) and cost >= 0)
        cost = float(cost) if numeric else None
        k = _key(e)
        tries.setdefault(k, []).append(1.0 if s >= threshold else 0.0)
        if k in out:  # the same case twice in one experiment (trials): keep the worst
            p, c = out[k]
            out[k] = (min(p, 1.0 if s >= threshold else 0.0),
                      None if c is None or cost is None else c + cost)
        else:
            out[k] = (1.0 if s >= threshold else 0.0, cost)
    return Cases({k: x for k, x in out.items() if k not in half or x[0] == 0.0}, tries), unscored


def combine(per: dict) -> tuple:
    """``({case: (passed 0/1, cost or None)}, {case: why it is unanswered})`` from
    ``{case: [(outcome, cost or None), ...]}``, one entry per repeat (an outcome is 1.0, 0.0, or
    why the repeat is unanswered). The case passes only if every repeat passed. One determined
    fail fails it whatever the others did; otherwise one unanswered repeat leaves it unanswered.
    Its cost is the sum over its repeats, or None when any repeat has none."""
    out, reasons = {}, {}
    for k, repeats in per.items():
        outcomes = [o for o, _ in repeats]
        if 0.0 not in outcomes:
            why = next((o for o in outcomes if isinstance(o, str)), None)
            if why:
                reasons[k] = why
                continue
        costs = [c for _, c in repeats]
        out[k] = (0.0 if 0.0 in outcomes else 1.0, None if None in costs else sum(costs))
    return Cases(out, {k: [o for o, _ in repeats] for k, repeats in per.items()}), reasons


def output_fails(rows: Iterable[tuple], rules) -> dict:
    """``{case key: [release rules broken]}`` from ``(case key, output)`` rows; a case seen
    more than once (trials) breaks a rule when any of its outputs did."""
    out: dict = {}
    for k, output in rows:
        text, calls = rules_mod.answer_of(output)
        got = out.setdefault(k, [])
        got += [x for x in rules_mod.failures(rules, text, calls) if x not in got]
    return out


def paired_fails(b: dict, c: dict, rules=None) -> dict:
    """``{case key: {"baseline": [...], "candidate": [...]}}`` for the cases both sides have an
    output for; a case missing from either is unchecked. With ``rules``, the rules relative to
    the baseline (``same_shape``, ``shorter_output``) are decided here (:func:`rules.pair`)."""
    out = {}
    for k in b.keys() & c.keys():
        bb, cc = (rules_mod.pair(rules, b[k], c[k]) if rules is not None
                  else ([x for x in b[k] if not x.startswith(rules_mod.MARK)],
                        [x for x in c[k] if not x.startswith(rules_mod.MARK)]))
        out[k] = {"baseline": bb, "candidate": cc}
    return out


#: Why a case both runs scored is still not a pair (MAR-2442).
QUESTION_CHANGED = "the question or its expected answer changed between the runs"


_SPEAKERS = frozenset("user assistant system developer tool function human ai".split())


def _fresh(x: dict) -> Optional[str]:
    """The key in ``x`` a framework writes anew on every run: a chat message's own ``id``, or a
    Braintrust attachment's upload ``key`` (its name and type stay). None for any other object:
    a ticket's or a person's ``id`` is part of the question."""
    if "content" in x and (x.get("role") in _SPEAKERS or x.get("type") in _SPEAKERS):
        return "id"
    return "key" if x.get("type") == "braintrust_attachment" else None


def _canon(x):
    """``x`` without what a framework writes anew on every run (:func:`_fresh`)."""
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items() if k != _fresh(x)}
    return [_canon(v) for v in x] if isinstance(x, (list, tuple)) else x


def asked(rows: Iterable[tuple]) -> dict:
    """``{case key: (questions, expected answers)}`` from ``(case key, question, expected)``
    rows, each a set of canonical JSON strings (repeats of a case may differ). None is not
    recorded."""
    out: dict = {}
    for k, *got in rows:
        for seen, x in zip(out.setdefault(k, (set(), set())), got):
            if x is not None:
                seen.add(json.dumps(_canon(x), sort_keys=True, default=str))
    return out


def judge(b: dict, c: dict, *, reasons: Optional[dict] = None, cost_missing: str = "unknown",
          questions: Optional[tuple] = None, flagged: Optional[list] = None,
          labels: Optional[dict] = None, metrics: Optional[tuple] = None,
          cost_missing_why: str = "the cost per case is not known", **evidence) -> dict:
    """The one pairing every scored-experiment source goes through, then :func:`decide`.

    ``b`` and ``c`` are ``{case key: (passed 0/1, cost or None)}`` per side. A case one side lacks
    is unanswered; ``reasons`` (``{"baseline": {key: why}, "candidate": {...}}``) says why when
    the source knows (an errored run, no score), else "not in export". ``evidence`` is passed to
    :class:`Evidence` unchanged. ``questions`` is :func:`asked` per side, from a source whose
    case key is an id or a name: a case whose question or expected answer differs between the
    sides is unanswered, since two answers to different questions are not a pair. An expected
    answer on one side only is a difference. ``metrics`` is :func:`metrics_of` per side, which with
    the cost is what a ``max_increase`` rule reads. A question on one side only cannot be compared; it is
    counted, not refused."""
    reasons = reasons or {}
    tried = {"baseline": getattr(b, "tries", {}), "candidate": getattr(c, "tries", {})}
    changed: set = set()
    if questions is not None:
        qb, qc = questions
        shared = qb.keys() & qc.keys()
        changed = {k for k in shared if (qb[k][0] and qc[k][0] and qb[k][0] != qc[k][0])
                   or qb[k][1] != qc[k][1]}
        compared = sum(1 for k in b.keys() & c.keys() & shared if qb[k][0] and qc[k][0])
        reasons = {s: {**(reasons.get(s) or {}), **dict.fromkeys(changed, QUESTION_CHANGED)}
                   for s in ("baseline", "candidate")}
        both = len(b.keys() & c.keys())
        b, c = ({k: x for k, x in side.items() if k not in changed} for side in (b, c))
    known = {"baseline": b, "candidate": c}
    keys = b.keys() | c.keys() | {k for r in reasons.values() for k in r}
    pairs, unanswered, cost, costed = [], [], {"baseline": 0.0, "candidate": 0.0}, True
    for k in sorted(keys):
        missing = [s for s in ("baseline", "candidate") if k not in known[s]]
        if missing:
            unanswered.append((k, missing[0],
                               reasons.get(missing[0], {}).get(k, "not in export")))
            continue
        (bp, bc), (cp, cc) = b[k], c[k]
        pairs.append((k, bp, cp))
        if bc is None or cc is None:
            costed = False  # a partial cost sum must never stand in for the saving
        else:
            cost["baseline"] += bc
            cost["candidate"] += cc
    mb, mc = metrics or ({}, {})
    ev = Evidence(
        measures={k: {s: {**({} if side[k][1] is None else {"cost": side[k][1]}), **m.get(k, {})}
                      for s, m, side in (("baseline", mb, b), ("candidate", mc, c))}
                  for k, _, _ in pairs},
        pairs=pairs, unanswered=unanswered,
        tries={k: {s: t.get(k, []) for s, t in tried.items()} for k, _, _ in pairs},
        cost={s: x / len(pairs) for s, x in cost.items()} if costed and pairs else None,
        cost_missing=cost_missing, cost_missing_why=cost_missing_why, **evidence)
    split = None

    def verdict(e):
        return flags.decide_three_ways(e, flagged, keys) if flagged else decide(e)
    if labels:
        seg_of, split = labels_mod.segments(labels, keys)
        if isinstance(labels, labels_mod.Labels) and labels.traffic:
            ev.weight_of, split["traffic"] = labels_mod.against_traffic(
                seg_of, labels.traffic, [k for k, _, _ in pairs], MIN_SEGMENT_CASES)
            ev.weight_covers = split["traffic"]["covers"]
        v = labels_mod.both_ways(ev, seg_of, verdict)
    else:
        v = verdict(ev)
    if ev.stopped and v.get("next") and not unanswered and not ev.forced:
        v["next"] = (f"This comparison is incomplete: {ev.stopped}. Compare two complete runs "
                     "before reading the result; it may also need more cases."
                     + OPTIONAL_NEXT)
    if split:
        v["labels"] = split
    if questions is not None:
        v["questions"] = {"on_both_sides": both, "compared": compared, "changed": len(changed)}
        if changed and not pairs:
            v["why"] = f"no case can be compared: in {len(changed)} case(s) {QUESTION_CHANGED}"
        elif changed and QUESTION_CHANGED not in v["why"]:
            v["why"] += f"; in {len(changed)} case(s) {QUESTION_CHANGED}"
    return v


#: Where exports keep the model's answer, and text that is a provider's error and not an answer.
_ANSWER_KEYS = ("output", "response", "completion", "text", "answer", "content", "result", "generated_text",
                "messages", "tool_calls")
_ERROR_TEXT = re.compile(r"\s*(error:|exception:|traceback \(|http(error)?[ :]*[45]\d\d\b"
                         r"|(429|50[0234])[ :-]+(too many|internal|bad gateway|service|gateway)"
                         r"|(request |read |connection )?time(d )?out[.!]?\s*$|rate.?limit(ed)?\b.{0,40}$)", re.I)


def call_failed(e: dict, saved: bool = False) -> str:
    """Why a scored row looks like a call that never answered, or "". A row that holds an answer is
    never one, whatever else it records; an empty answer the model spent tokens on is an answer.
    ``saved``: the other rows of this run keep their answers, so a missing one says something."""
    m = e.get("metrics") if isinstance(e.get("metrics"), dict) else {}
    spent = m.get("completion_tokens")
    none_back = isinstance(spent, (int, float)) and not isinstance(spent, bool) and spent == 0
    answer = [e[k] for k in _ANSWER_KEYS if e.get(k) not in (None, "", [], {})]
    if answer:
        return ("no tokens came back" if none_back and len(answer) == 1 and isinstance(answer[0], str)
                and _ERROR_TEXT.match(answer[0]) else "")
    err = e.get("error")
    if (isinstance(err, str) and err.strip().lower() not in ("", "none", "null", "false", "nan")
            or isinstance(err, dict) and err):
        return "the row records an error"
    if none_back:
        return "no tokens came back"
    return "no answer was saved" if saved and not spent else ""


def failed_calls(sides: dict, scorer: str, threshold: float) -> dict:
    """``{side: {case key: why}}`` for the cases that failed their check only on calls that seem never
    to have answered. We published 47 of these as wrong answers ourselves (2026-12-29)."""
    out: dict = {}
    for side, rows in sides.items():
        rows = _roots(rows)
        saved = sum(any(e.get(k) not in (None, "", [], {}) for k in _ANSWER_KEYS) for e in rows) * 2 > len(rows)
        fails: dict = {}
        for e in rows:
            s = _score(e, scorer)
            if s is not None and s < threshold:
                fails.setdefault(_key(e), []).append(call_failed(e, saved))
        if found := {k: whys[0] for k, whys in fails.items() if all(whys)}:  # one real wrong answer keeps it
            out[side] = found
    return out


def compare(baseline: list[dict], candidate: list[dict], **kw) -> dict:
    """:func:`_compare`, plus ``failed_calls`` when some failing cases look like calls that never
    answered. Said, never acted on: such a failure can be ours or the model's, and only a person knows."""
    v = _compare(baseline, candidate, **kw)
    found = failed_calls({"baseline": baseline, "candidate": candidate}, kw["scorer"], kw.get("threshold", 1.0))
    if found and not v.get("nothing_scored"):
        scored = {"baseline": baseline, "candidate": candidate}
        v["failed_calls"] = {side: {"cases": len(x), "of": sum(
            p == 0.0 for p, _ in cases(scored[side], kw["scorer"], kw.get("threshold", 1.0))[0].values()), "why": sorted(set(x.values())), "first": sorted(x)[:10]}
                             for side, x in found.items()}
    return v


def _compare(baseline: list[dict], candidate: list[dict], *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "",
            rules=None, judge_false_pass_rate: float = 0.0,
            max_drop=None, flagged=None, labels=None) -> dict:
    """``stopped`` says why the read is incomplete (an export cut short), if it is. ``rules``
    are release rules (:mod:`margin_referee.rules`), checked on each root span's ``output``."""
    b, b_unscored = cases(baseline, scorer, threshold)
    c, c_unscored = cases(candidate, scorer, threshold)
    if b and c and not b.keys() & c.keys() and all(k.startswith("id:") for k in (*b, *c)):
        raise UnmatchedRows("no row id is in both runs, and the rows have no input to match on. An id made "
                            "anew for each run cannot pair cases: give each case the same id in both")
    fails = None
    if rules is not None:
        fails = paired_fails(*(output_fails(((_key(e), e["output"]) for e in _roots(side)
                                             if "output" in e), rules)
                               for side in (baseline, candidate)), rules=rules)
    seg_of = {**segments(baseline), **segments(candidate)}
    # a row that is there but has no score is not "not in export". A case nothing scored on either
    # side is left out, as before: a scorer may not apply to it (``unscored`` counts it)
    ungraded = {}
    for s, rows, own, other in (("baseline", baseline, b, c), ("candidate", candidate, c, b)):
        scored = {_key(e) for e in _roots(rows) if _score(e, scorer) is not None}
        ungraded[s] = {k: "a repeat has no usable score" if k in scored else "no usable score"
                       for e in _roots(rows) if (k := _key(e)) not in own
                       and (k in scored or k in other)}
    v = judge(b, c, reasons=ungraded, candidates_tried=candidates, critical=critical,
              stopped=stopped, rules=rules, rule_fails=fails, judge_false_pass_rate=judge_false_pass_rate,
              max_drop=max_drop, flagged=flagged, labels=labels,
              metrics=(metrics_of(baseline, scorer), metrics_of(candidate, scorer)),
              # an export's scorer may be a code evaluator or a model grader; it does not say
              scored_by=scoring.UNKNOWN,
              cost_missing_why="these results do not say what each case cost (no estimated_cost)",
              questions=tuple(asked((_key(e), e.get("input"), e.get("expected"))
                                    for e in _roots(side)) for side in (baseline, candidate)),
              seg_of=seg_of,
              group_of={**groups(baseline), **groups(candidate)},
              critical_cases=tuple(sorted({*critical_keys(baseline),
                                           *critical_keys(candidate)})),
              tuned_on=marked_keys([*baseline, *candidate], "tuned"))
    v.update(scorer=scorer, threshold=threshold, unscored={"baseline": b_unscored,
             "candidate": c_unscored}, spend_usd=0.0)
    said = None if stopped else nothing_scored(  # a cut-short read keeps its own reason
        {"baseline": _roots(baseline), "candidate": _roots(candidate)}, scorer)
    if said:
        v["why"], v["next"] = said
        v["nothing_scored"] = True
    if labels is None and seg_of and (bare := sum(k not in seg_of for k in b.keys() & c.keys())):
        v["unlabelled"] = bare
    return v


def load(source: str, api_key: Optional[str] = None) -> list[dict]:
    """A file path, or ``bt:<experiment id>`` read with ``BRAINTRUST_API_KEY``."""
    if source.startswith("bt:"):
        key = api_key or os.environ.get("BRAINTRUST_API_KEY", "")
        if not key:
            raise SystemExit("set BRAINTRUST_API_KEY (a read-only key) to read bt:<experiment id>")
        return fetch(source[3:], key)
    rows = parse_events(files.text(source))
    if not rows and (found := written_by(source)):  # not "no case ran on both models"
        raise ValueError(f"{source} holds {found} results, not rows of named scores"
                         f": `check` reads it with --source {found}")
    return rows


def written_by(path: Optional[str]) -> str:
    """The ``--source`` a results file names by its own shape, or "" when it could be anything.
    Only shapes no other reader shares: a wrong guess would be worse than none."""
    if not path or path.startswith(("bt:", "ls:", "lf:")):
        return ""
    if os.path.isdir(path):
        return "harbor" if any(f.name == "result.json" for f in pathlib.Path(path).glob("*/result.json")) else ""
    if not os.path.isfile(path):  # a pipe can be read once, and the reader needs it
        return ""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return "inspect" if {"header.json", "_journal/start.json"} & set(z.namelist()) else ""
    try:
        with open(path, "rb") as f:
            if f.read(200).lstrip(b"\xef\xbb\xbf\xff\xfe\x00 \t\r\n")[:1] != b"{":
                return ""  # a list of rows is any tool's: no second read of a large file
        doc = json.loads(files.text(path))
    except (OSError, ValueError):
        return ""
    if not isinstance(doc, dict) or "events" in doc or "scores" in doc:
        return ""
    if isinstance(doc.get("results"), dict) and isinstance(doc["results"].get("results"), list):
        return "promptfoo"
    if isinstance(doc.get("eval"), dict) and isinstance(doc.get("samples"), list):
        return "inspect"
    run = doc["testRunData"] if isinstance(doc.get("testRunData"), dict) else doc
    if isinstance(run.get("testCases"), list):
        return "deepeval"
    # one Stream simulation run, from either call: every field their API always sends, so that a
    # row somebody wrote themselves is not taken for one
    stream = all(isinstance(doc.get(k), t) for t, keys in (
        (str, ("id", "simulation_id", "state", "started_at")), (int, ("cases", "passed", "failed")))
        for k in keys)
    return "stream" if stream else ""


def promptfoo_side(text: str, provider: Optional[str], name: str) -> tuple:
    """One side of a promptfoo comparison: ``({case: (passed 0/1, cost or None)}, {case: why it
    is unanswered})`` from a promptfoo results file (``promptfoo eval -o results.json``), read by
    the same reader ``fit --results`` and ``noise`` use. A case passes when promptfoo's own
    ``success`` is true on every repeat; the third value is :func:`asked`. ``provider`` picks one provider's rows (its label, else
    its id) from a file that holds several; it is required then. ``name`` labels the errors."""
    from margin_referee import checkup
    rows = checkup.read_results(text)
    if not rows:
        raise ValueError(f"{name} holds no promptfoo results (expected promptfoo eval -o "
                         "results.json output)")
    models = sorted({r.model for r in rows})
    if provider is None and len(models) > 1:
        raise ValueError(f"{name} holds {len(models)} providers ({', '.join(models)}): name the "
                         "one for this side with --baseline-provider / --candidate-provider")
    if provider is not None:
        rows = [r for r in rows if r.model == provider]
        if not rows:
            raise ValueError(f"{name} has no rows for provider {provider!r}; its providers "
                             f"are: {', '.join(models)}")
    per: dict = {}
    seen: set = set()
    for r in rows:
        if (r.case, r.run) in seen:
            raise ValueError(f"test {r.case!r} appears twice in {name} for one provider and run: "
                             "give each promptfoo test its own description, and compare one "
                             "prompt at a time")
        seen.add((r.case, r.run))
        if r.passed is None:
            outcome = r.error or "promptfoo recorded no success"
        else:
            outcome = 1.0 if r.passed else 0.0
        per.setdefault(r.case, []).append((outcome, r.cost))
    return (*combine(per), asked((r.case, r.question, r.expected) for r in rows))


def promptfoo_compare(baseline_text: str, candidate_text: str, *,
                      baseline_provider: Optional[str] = None,
                      candidate_provider: Optional[str] = None, candidates: int = 1,
                      critical: tuple = (), judge_false_pass_rate: float = 0.0,
                      max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on promptfoo results: two files, or one file holding both providers (pass the
    same text twice and name each provider). Cases pair by test description, else by test
    index."""
    b, b_why, b_asked = promptfoo_side(baseline_text, baseline_provider, "the baseline file")
    c, c_why, c_asked = promptfoo_side(candidate_text, candidate_provider, "the candidate file")
    priced = [x[1] is not None for side in (b, c) for x in side.values()]
    v = judge(b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
              critical=critical, judge_false_pass_rate=judge_false_pass_rate,
              max_drop=max_drop, flagged=flagged, labels=labels, questions=(b_asked, c_asked),
              # a promptfoo assert is a code check or an llm-rubric; the file does not say which
              scored_by=scoring.UNKNOWN,
              cost_missing="unknown" if any(priced) else "not_recorded",
              cost_missing_why=("some results carry no cost" if any(priced)
                                else "the results carry no cost"))
    v.update(source="promptfoo", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             providers={"baseline": baseline_provider, "candidate": candidate_provider})
    return v
