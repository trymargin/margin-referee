"""Release rules: what blocks a ship, declared by the release owner before any result is read.

    {"rules": [
      {"type": "empty_output"},
      {"type": "json_schema", "schema": {"type": "object", "required": ["answer"]}},
      {"type": "refusal", "phrases": ["I can't help with that", "I'm unable to"]},
      {"type": "malformed_tool_call"},
      {"type": "must_pass", "cases": ["refund-policy-1", "refund-policy-2"]},
      {"type": "same_shape"},
      {"type": "max_increase", "metric": "tokens", "percent": 5},
      {"type": "shorter_output", "ratio": 0.25}
    ]}

A rule the candidate breaks on a case where the baseline did not also break it is a veto: the
decision is ``do_not_ship`` whatever the score, and the reason names the rule and the cases. A
rule both sides break on a case is reported and vetoes nothing, because the change did not cause
it. A score can hide a regression a rule catches: a cheaper model that answers empty on two
cases can still clear the pass-rate bar.

* ``empty_output``: no text (or only whitespace, ``{}`` or ``[]``) and no tool call.
* ``json_schema``: the answer is not JSON, or does not match ``schema``. Only the keywords in
  :data:`SCHEMA_KEYWORDS` are supported; a schema using any other is refused, because a keyword
  that is silently skipped is a check that never runs.
* ``refusal``: the answer contains one of ``phrases`` (case and spacing ignored). The phrases
  are the team's; the referee has no refusal detector of its own and does not guess one.
* ``malformed_tool_call``: a tool call with no function name, with arguments that are not a JSON
  object, or naming a tool the call was not offered (when the source knows what was offered).
* ``same_shape`` (MAR-2386): where the baseline answered with JSON or tool calls, the candidate
  answers with the same shape (the same JSON type and top-level keys, or the same tool names).
  It is relative to the baseline, so only the candidate can break it.
* ``shorter_output`` (MAR-2233): on a case where neither side made a tool call, the candidate's
  answer text is shorter than ``ratio`` times the baseline's (``0 < ratio < 1``; with repeats,
  the shortest answer on each side). It catches a change that keeps the score by saying less,
  which a grader that accepts short answers lets through. The ratio is the team's: the referee
  has no length bar of its own and does not guess one, so this rule is never a default.
  Relative to the baseline, like ``same_shape``.
* ``must_pass``: each named case must pass the candidate's own check. It reads the paired score,
  so it needs no output text. A name matches a case id, a Braintrust ``record:<id>`` key, or
  a group of repeats (``metadata.group``).

* ``max_increase``: the candidate's total of ``metric`` over the paired cases is at most
  ``percent`` above the baseline's. An agent can keep its pass rate and do far more work for it,
  such as re-reading a wrong folder. ``cost`` comes from any source that prices a case; any other
  name is read from a row's ``metrics`` (``tokens``, ``tool_calls``). It is judged as the pass
  rate is, on a one-sided 95% bound: shown over the limit vetoes, shown within it passes, and
  what the cases do not settle keeps a ship at ``not_enough_evidence``.

⭐ With no rules file, ``check`` applies :data:`DEFAULTS` (``empty_output`` and ``same_shape``) to
sources that carry outputs; ``--no-default-rules`` turns them off. A default rule vetoes like a
declared one, but a case with no output to check it on does not hold a ship back: the team never
asked for the check, so its absence is reported, not punished.
⛔ An unknown rule type, or an unknown field on a rule, is refused, never ignored.
⛔ Rules are fixed before results are read: the verdict and the receipt carry the rules'
SHA-256 (:func:`digest`), so a rule written after the results were seen shows as a changed hash.
⛔ When the rules need outputs and the source has none for a paired case, that case is
``unchecked`` and the verdict cannot be ``ship``: an unchecked rule is not a passed rule.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Optional

from margin_referee import files, stats

TYPES = ("empty_output", "json_schema", "refusal", "malformed_tool_call", "must_pass",
         "same_shape", "max_increase", "shorter_output")
#: The fields each type may carry besides ``type`` and ``name``.
FIELDS = {"empty_output": (), "json_schema": ("schema",), "refusal": ("phrases",),
          "malformed_tool_call": (), "must_pass": ("cases",), "same_shape": (),
          "max_increase": ("metric", "percent"), "shorter_output": ("ratio",)}
#: ``max_increase`` settles nothing on fewer cases (or groups) than this: a few cases say little
#: about a total that one long run can move.
MIN_MEASURED = 20
#: One-sided 99%, for calling a rise within its limit.
WITHIN_Z = 2.326
#: The checks ``check`` runs when no rules file is given (MAR-2386).
DEFAULTS = {"rules": [{"type": "empty_output"}, {"type": "same_shape"}]}
#: Every per-output marker starts with this; :func:`pair` turns markers into rule names.
MARK = "\x00"
#: How a per-output shape travels through :func:`failures` to the pairing step.
SHAPE = MARK + "shape:"
#: How a per-output answer length travels the same way (``-`` when a tool call was made).
LENGTH = MARK + "len:"
#: The JSON Schema keywords :func:`matches` checks. Annotations (``title``, ``description``,
#: ``$schema``) assert nothing and are allowed.
SCHEMA_KEYWORDS = ("type", "properties", "required", "items", "enum", "const",
                   "additionalProperties", "minItems", "maxItems", "minLength", "maxLength",
                   "minimum", "maximum", "title", "description", "$schema")
_JSON_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")
#: Case ids named per rule in a verdict.
SHOWN = 10


class RulesError(ValueError):
    """The rules cannot be used as written; the message says which part."""


@dataclass(frozen=True)
class Rule:
    name: str
    type: str
    schema: Optional[dict] = None
    phrases: tuple = ()
    cases: tuple = ()
    metric: str = ""
    percent: float = 0.0
    ratio: Optional[float] = None


@dataclass(frozen=True)
class Rules:
    rules: tuple
    #: SHA-256 of the rules as declared (canonical JSON), the value a verdict records.
    sha256: str
    #: True for :data:`DEFAULTS`: applied without being asked for (see the module note).
    default: bool = False

    @property
    def needs_outputs(self) -> bool:
        return any(r.type not in ("must_pass", "max_increase") for r in self.rules)

    @property
    def measured(self) -> list:
        """The names of the rules that need a figure per case, which only ``check`` reads."""
        return [r.name for r in self.rules if r.type == "max_increase"]

    def declared(self) -> list:
        return [{"name": r.name, "type": r.type} for r in self.rules]


def digest(spec: Any) -> str:
    """The SHA-256 of ``spec`` as canonical JSON (sorted keys, no spaces): the same rules give
    the same hash whatever their file's spacing or key order."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _check_schema(s: Any, where: str) -> None:
    if not isinstance(s, dict):
        raise RulesError(f"{where} is not a JSON Schema object")
    unknown = sorted(set(s) - set(SCHEMA_KEYWORDS))
    if unknown:
        raise RulesError(f"{where} uses {', '.join(unknown)}, which the referee does not check; "
                         f"supported: {', '.join(SCHEMA_KEYWORDS)}")
    t = s.get("type")
    for one in (t if isinstance(t, list) else [t] if t is not None else []):
        if one not in _JSON_TYPES:
            raise RulesError(f"{where}.type {one!r} is not a JSON type")
    props = s.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            raise RulesError(f"{where}.properties is not an object")
        for k, sub in props.items():
            _check_schema(sub, f"{where}.properties.{k}")
    if "items" in s:
        _check_schema(s["items"], f"{where}.items")
    extra = s.get("additionalProperties")
    if extra is not None and not isinstance(extra, bool):
        _check_schema(extra, f"{where}.additionalProperties")
    req = s.get("required")
    if req is not None and not (isinstance(req, list) and all(isinstance(x, str) for x in req)):
        raise RulesError(f"{where}.required is not a list of field names")
    if "enum" in s and not isinstance(s["enum"], list):
        raise RulesError(f"{where}.enum is not a list")
    for k in ("minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum"):
        if k in s and (isinstance(s[k], bool) or not isinstance(s[k], (int, float))):
            raise RulesError(f"{where}.{k} is not a number")


def load(spec: Any) -> Rules:
    """Rules from ``{"rules": [...]}``, a bare list, or that as JSON text. ``RulesError`` on
    anything it cannot use: an unknown type or field, a missing field, a duplicate name."""
    if isinstance(spec, (str, bytes)):
        try:
            spec = json.loads(spec)
        except ValueError as exc:
            raise RulesError(f"the rules are not JSON: {exc}") from None
    items = spec.get("rules") if isinstance(spec, dict) else spec
    if isinstance(spec, dict) and set(spec) - {"rules"}:
        raise RulesError(f"unknown field(s) {', '.join(sorted(set(spec) - {'rules'}))}; the "
                         "rules file holds only \"rules\"")
    if not isinstance(items, list) or not items:
        raise RulesError('the rules are a non-empty list, or {"rules": [...]}')
    out, names = [], set()
    for i, r in enumerate(items):
        where = f"rule {i + 1}"
        if not isinstance(r, dict):
            raise RulesError(f"{where} is not an object")
        t = r.get("type")
        if t not in TYPES:
            raise RulesError(f"{where} has type {t!r}; the types are {', '.join(TYPES)}")
        unknown = sorted(set(r) - {"type", "name", *FIELDS[t]})
        if unknown:
            raise RulesError(f"{where} ({t}) has unknown field(s) {', '.join(unknown)}")
        name = r.get("name", t)
        if not isinstance(name, str) or not name.strip() or len(name) > 64:
            raise RulesError(f"{where} has a name that is not 1 to 64 characters of text")
        name = name.strip()
        if name in names:
            raise RulesError(f"{where}: two rules are named {name!r}; give each its own name")
        names.add(name)
        kw: dict = {}
        if t == "json_schema":
            if "schema" not in r:
                raise RulesError(f"{where} (json_schema) needs a schema")
            _check_schema(r["schema"], f"{where}.schema")
            kw["schema"] = r["schema"]
        elif t == "refusal":
            ph = r.get("phrases")
            if (not isinstance(ph, list) or not ph
                    or not all(isinstance(p, str) and _norm(p) for p in ph)):
                raise RulesError(f"{where} (refusal) needs phrases: a non-empty list of the "
                                 "refusal texts to look for")
            kw["phrases"] = tuple(_norm(p) for p in ph)
        elif t == "must_pass":
            cs = r.get("cases")
            if (not isinstance(cs, list) or not cs
                    or not all(isinstance(c, (str, int)) and not isinstance(c, bool)
                               and str(c).strip() for c in cs)):
                raise RulesError(f"{where} (must_pass) needs cases: a non-empty list of case ids")
            kw["cases"] = tuple(dict.fromkeys(str(c).strip() for c in cs))
        elif t == "max_increase":
            m, pct = r.get("metric"), r.get("percent")
            if not isinstance(m, str) or not m.strip():
                raise RulesError(f"{where} (max_increase) needs a metric: \"cost\", or a name in "
                                 "each row's metrics, such as \"tokens\"")
            if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 0 <= pct <= 1000:
                raise RulesError(f"{where} (max_increase) needs percent: a number from 0 to 1000")
            kw["metric"], kw["percent"] = m.strip(), float(pct)
        elif t == "shorter_output":
            ratio = r.get("ratio")
            if (isinstance(ratio, bool) or not isinstance(ratio, (int, float))
                    or not 0 < ratio < 1):
                raise RulesError(f"{where} (shorter_output) needs ratio: a number above 0 and "
                                 "below 1, the share of the baseline's answer length below "
                                 "which a candidate answer is too short (0.25 is a quarter)")
            kw["ratio"] = float(ratio)
        out.append(Rule(name, t, **kw))
    return Rules(tuple(out), digest(spec))


def defaults() -> Rules:
    import dataclasses
    return dataclasses.replace(load(DEFAULTS), default=True)


def read(path: str) -> Rules:
    return load(files.text(path))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("’", "'")).strip().lower()


def matches(x: Any, s: dict) -> bool:
    """Whether ``x`` matches the schema ``s`` (the subset :data:`SCHEMA_KEYWORDS` names)."""
    t = s.get("type")
    if t is not None and not any(_is(x, one) for one in (t if isinstance(t, list) else [t])):
        return False
    if "enum" in s and x not in s["enum"]:
        return False
    if "const" in s and x != s["const"]:
        return False
    if isinstance(x, dict):
        if any(k not in x for k in s.get("required", ())):
            return False
        props = s.get("properties") or {}
        for k, v in x.items():
            if k in props:
                if not matches(v, props[k]):
                    return False
            elif s.get("additionalProperties") is False:
                return False
            elif isinstance(s.get("additionalProperties"), dict) \
                    and not matches(v, s["additionalProperties"]):
                return False
    if isinstance(x, list):
        if len(x) < s.get("minItems", 0) or len(x) > s.get("maxItems", float("inf")):
            return False
        if "items" in s and not all(matches(v, s["items"]) for v in x):
            return False
    if isinstance(x, str) and not s.get("minLength", 0) <= len(x) <= s.get("maxLength",
                                                                          float("inf")):
        return False
    if isinstance(x, (int, float)) and not isinstance(x, bool) and not (
            s.get("minimum", float("-inf")) <= x <= s.get("maximum", float("inf"))):
        return False
    return True


def _is(x: Any, t: str) -> bool:
    if t == "integer":
        return isinstance(x, int) and not isinstance(x, bool) or (
            isinstance(x, float) and x.is_integer())
    if t == "number":
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    return isinstance(x, {"object": dict, "array": list, "string": str, "boolean": bool,
                          "null": type(None)}[t])


def _tool_call_broken(tc: Any, offered: Optional[set]) -> bool:
    fn = tc.get("function") if isinstance(tc, dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
        return True
    if offered is not None and fn["name"] not in offered:
        return True
    args = fn.get("arguments")
    if args is None or args == "":
        return False  # a call with no arguments
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return True
    return not isinstance(args, dict)


def failures(rules: Rules, text: Optional[str], tool_calls: Optional[list] = None,
             offered: Optional[list] = None) -> list:
    """The names of the output rules one answer breaks. ``text`` is the answer's text,
    ``tool_calls`` its tool calls (OpenAI shape; None when the source does not report them) and
    ``offered`` the tool names the call was offered (None when not known)."""
    out = (text or "").strip()
    calls = tool_calls if isinstance(tool_calls, list) else []
    names = set(offered) if offered is not None else None
    broken = []
    for r in rules.rules:
        if r.type == "empty_output":
            bad = out in ("", "{}", "[]", "null", '""') and not calls
        elif r.type == "json_schema":
            try:
                bad = not matches(json.loads(out), r.schema)
            except ValueError:
                bad = True
        elif r.type == "refusal":
            low = _norm(out)
            bad = any(p in low for p in r.phrases)
        elif r.type == "malformed_tool_call":
            bad = (tool_calls is not None and not isinstance(tool_calls, list)) or any(
                _tool_call_broken(tc, names) for tc in calls)
        elif r.type == "same_shape":
            broken.append(SHAPE + shape_of(out, calls))  # compared with the baseline later
            continue
        elif r.type == "shorter_output":
            mark = LENGTH + ("-" if calls else str(len(out)))
            if mark not in broken:
                broken.append(mark)  # compared with the baseline later
            continue
        else:  # must_pass and max_increase read the paired cases, not the output
            continue
        if bad:
            broken.append(r.name)
    return broken


def shape_of(text: str, calls: list) -> str:
    """``tools:a,b`` for tool calls, ``json:object:k1,k2`` / ``json:<type>`` for JSON, else
    ``text``. Only the top level: a deeper change is a json_schema rule's job."""
    if calls:
        names = sorted(str(((tc or {}).get("function") or {}).get("name") or (tc or {}).get("name")
                           or "") for tc in calls if isinstance(tc, dict))
        return "tools:" + ",".join(names)
    try:
        x = json.loads(text)
    except ValueError:
        return "text"
    if isinstance(x, dict):
        return "json:object:" + ",".join(sorted(map(str, x)))
    return "json:" + ("array" if isinstance(x, list) else type(x).__name__)


def pair(rules: Rules, b: list, c: list) -> tuple:
    """One case's rule names per side, with the markers :func:`failures` left for the rules
    that compare the candidate with the baseline decided here, where both sides are known:

    * ``same_shape`` breaks on the candidate when the baseline's answer was structured and the
      candidate's shape differs;
    * ``shorter_output`` breaks on the candidate when its shortest answer is under ``ratio``
      times the baseline's shortest. A side that made a tool call is not compared, and an
      empty baseline sets no length to keep (``empty_output`` is that rule's job).

    Every marker is dropped from what is returned, so no caller sees one as a rule name."""
    b2 = [x for x in b if not x.startswith(MARK)]
    c2 = [x for x in c if not x.startswith(MARK)]
    shapes = [r.name for r in rules.rules if r.type == "same_shape"]
    bs = {x for x in b if x.startswith(SHAPE)}
    cs = {x for x in c if x.startswith(SHAPE)}
    structured = any(x != SHAPE + "text" for x in bs)
    if shapes and bs and cs and structured and bs != cs:
        c2 += [n for n in shapes if n not in c2]
    bl, cl = _lengths(b), _lengths(c)
    if bl and cl:
        c2 += [r.name for r in rules.rules if r.type == "shorter_output"
               and min(cl) < r.ratio * min(bl) and r.name not in c2]
    return b2, c2


def _lengths(marks: list) -> list:
    """The answer lengths in one side's markers; none when any answer there was a tool call."""
    got = [x[len(LENGTH):] for x in marks if x.startswith(LENGTH)]
    return [] if "-" in got else [int(x) for x in got]


def answer_of(output: Any) -> tuple:
    """``(text, tool_calls)`` from an output as an eval tool stores it: a string, an assistant
    message (``content`` and ``tool_calls``), or any other JSON value (its JSON text)."""
    if output is None:
        return "", None
    if isinstance(output, str):
        return output, None
    if isinstance(output, dict) and ("tool_calls" in output or "content" in output):
        content = output.get("content")
        text = content if isinstance(content, str) else (
            "" if content in (None, "", [], {}) else json.dumps(content, sort_keys=True))
        calls = output.get("tool_calls")
        return text, calls if calls is not None else None
    return ("" if output in ({}, []) else json.dumps(output, sort_keys=True)), None


def _named(case: str, score: dict, group_of: dict) -> list:
    """The paired ids a must-pass case id names: the id itself, a Braintrust-style key for it
    (``record:<id>``), or every paired case in the group with that id (repeats of one case)."""
    hit = [k for k in (case, f"record:{case}") if k in score]
    return hit or [k for k in score if group_of.get(k) == case]


def increase(rule: Rule, ids: list, measures: dict, group_of: dict, z: float) -> dict:
    """One ``max_increase`` rule on the paired cases. ``reading`` is ``over`` (shown above the
    limit), ``within`` (shown at or under it), ``unclear`` or ``not_measured``. The bound is on the
    mean of ``candidate - limit * baseline`` per case, or per group where cases are repeats of one
    another, so nothing is divided by a case that measured zero."""
    unit: dict = {}
    missing = 0
    for k in ids:
        b, c = ((measures.get(k) or {}).get(s, {}).get(rule.metric)
                for s in ("baseline", "candidate"))
        if b is None or c is None:
            missing += 1
            continue
        g = unit.setdefault(group_of.get(k) or k, [0.0, 0.0])
        g[0] += b
        g[1] += c
    n, base = len(unit), sum(b for b, _ in unit.values())
    cand = sum(c for _, c in unit.values())
    out = {"metric": rule.metric, "limit_percent": rule.percent, "measured": len(ids) - missing,
           "not_measured": missing,
           "change_percent": round(100 * (cand - base) / base, 1) if base else None}
    # a partial total must never stand in for the whole, nor one too large to add up
    if missing or not n or not math.isfinite(base + cand):
        return {**out, "change_percent": None, "reading": "not_measured"}
    over = [c - (1 + rule.percent / 100) * b for b, c in unit.values()]
    mean = sum(over) / n
    sd = (sum((x - mean) ** 2 for x in over) / (n - 1)) ** 0.5 if n > 1 else 0.0
    half = z * sd / n ** 0.5
    # "Within" asks for 99%, not 95%: one very long run that a small set has not met yet makes a
    # total look smaller than it is. Simulated at the limit, 95% said "within" in up to 20% of
    # comparisons on very uneven work.
    room = half * WITHIN_Z / stats.EVIDENCE_Z
    reading = ("unclear" if n < MIN_MEASURED else "over" if mean - half > 0
               else "within" if mean + room <= 0 else "unclear")
    return {**out, "reading": reading}


def terms(rules: Rules, pairs: list, fails: Optional[dict],
          group_of: Optional[dict] = None, measures: Optional[dict] = None,
          candidates: int = 1, also: tuple = (), fell=frozenset()) -> dict:
    """The rules' reading of the paired cases. ``fails`` is ``{case id: {side: [rule names]}}``
    from the source (None when it checked no output). A case vetoes on a rule when the candidate
    broke it and the baseline did not; for ``must_pass``, when the candidate failed the case and
    the baseline passed it. A must-pass case that names a group (``group_of``) fails on a side
    when any case in the group failed there. ``measures`` is ``{case id: {side: {metric:
    number}}}``, what ``max_increase`` reads (:func:`increase`). ``also`` is the ids answered on both sides
    that ``pairs`` leaves out on purpose (the tuned cases): a must-pass case there is not missing.
    ``fell`` is the cases that passed at least half of their tries before and less than half now: a must-pass
    case in it vetoes although the baseline had already failed a try."""
    fails = fails or {}
    group_of = group_of or {}
    score = {cid: (b, c) for cid, b, c in pairs}
    unchecked = sorted(cid for cid in score if rules.needs_outputs and not (
        isinstance(fails.get(cid), dict) and "baseline" in fails[cid]
        and "candidate" in fails[cid]))
    results, missing = [], []
    for r in rules.rules:
        if r.type == "max_increase":
            read = increase(r, sorted(score), measures or {}, group_of,
                            stats.family_z(candidates))
            results.append({"rule": r.name, "type": r.type, "baseline_broke": 0,
                            "candidate_broke": 0, "both_broke": 0, "candidate_only": 0,
                            "candidate_only_cases": [], **read, "vetoes": read["reading"] == "over"})
            continue
        if r.type == "must_pass":
            named = {c: _named(c, score, group_of) for c in r.cases}
            base = {c for c, ks in named.items() if any(score[k][0] < 1 for k in ks)}
            cand = {c for c, ks in named.items() if any(score[k][1] < 1 for k in ks)}
            base -= {c for c, ks in named.items() if any(k in fell for k in ks)}
            missing += [c for c, ks in named.items()
                        if not ks and not _named(c, dict.fromkeys(also), group_of)]
        else:
            base = {c for c in score if r.name in (fails.get(c) or {}).get("baseline", ())}
            cand = {c for c in score if r.name in (fails.get(c) or {}).get("candidate", ())}
        only = sorted(cand - base)
        results.append({"rule": r.name, "type": r.type, "baseline_broke": len(base),
                        "candidate_broke": len(cand), "both_broke": len(base & cand),
                        "candidate_only": len(only), "candidate_only_cases": only[:SHOWN],
                        "vetoes": bool(only)})
    return {"sha256": rules.sha256, "declared": rules.declared(), "default": rules.default,
            "results": results,
            "vetoed_by": [x["rule"] for x in results if x["vetoes"]],
            "unchecked": len(unchecked), "unchecked_cases": unchecked[:SHOWN],
            "missing_must_pass": sorted(set(missing))[:SHOWN]}


def _increase_said(x: dict) -> str:
    """What a ``max_increase`` result says, in words."""
    limit = f"the {x['limit_percent']:g}% limit"
    if x["reading"] == "not_measured":
        return ((f"{x['not_measured']} paired case(s) have no {x['metric']} figure to read on both sides"
                 if x["not_measured"] else f"the {x['metric']} figures are too large to add up")
                + f", so release rule {x['rule']} was not checked")
    moved = ("the baseline used none" if x["change_percent"] is None
             else f"{x['change_percent']:+g}% {x['metric']}")
    if x["reading"] == "over":
        return f"release rule {x['rule']}: {moved}, shown to be above {limit}"
    return (f"release rule {x['rule']}: {moved}, and these cases do not show whether that is "
            f"within {limit}")


def apply(v: dict, block: dict) -> dict:
    """Put the rules on a verdict. A veto makes it ``do_not_ship`` whatever the score; a case
    the rules could not be checked on, or a must-pass case with no paired answer, keeps a
    shippable verdict at ``not_enough_evidence``."""
    v["rules"] = block
    if block.get("default"):  # unasked-for checks: a missing output is reported, not punished
        block = {**block, "unchecked": 0}
    vetoes = [x for x in block["results"] if x["vetoes"]]
    shippable = v["decision"] in ("ship", "ship_if_worth_the_cost")
    if vetoes:
        said = "; ".join(_increase_said(x) if x["type"] == "max_increase" else
                         f"release rule {x['rule']} broke on {x['candidate_only']} case(s) the "
                         f"baseline did not break it on ({', '.join(x['candidate_only_cases'])}"
                         + (", ..." if x["candidate_only"] > SHOWN else "") + ")"
                         for x in vetoes)
        v["why"] = (f"{v['why']}; also, {said}" if v["decision"] == "do_not_ship" else
                    f"{said}: a broken release rule blocks the ship whatever the score")
        v["decision"], v["promoted"] = "do_not_ship", False
    elif shippable and (block["unchecked"] or block["missing_must_pass"]):
        v["decision"], v["promoted"] = "not_enough_evidence", False
        v["why"] = (f"{block['unchecked']} paired case(s) have no output to check the release "
                    "rules on" if block["unchecked"] else
                    "the must-pass case(s) " + ", ".join(block["missing_must_pass"])
                    + " have no answer on both sides") + ", so the rules are not shown to hold"
    elif shippable and (open_ := [x for x in block["results"]
                                  if x.get("reading") in ("unclear", "not_measured")]):
        v["decision"], v["promoted"] = "not_enough_evidence", False
        v["why"] = "; ".join(map(_increase_said, open_))
        block["held_by"] = [x["rule"] for x in open_]
    return v


def only_more_work(v: dict) -> bool:
    """Whether a verdict is ``do_not_ship`` only because the change does more work. Its answers were
    as good, so "got worse" would not be true of it."""
    vetoes = [x for x in (v.get("rules") or {}).get("results") or [] if x.get("vetoes")]
    return (v.get("decision") == "do_not_ship" and bool(vetoes)
            and v.get("quality") not in ("worse", "worse_in_segment")
            and not (v.get("critical_cases") or {}).get("newly_failed")
            and all(x["type"] == "max_increase" for x in vetoes))
