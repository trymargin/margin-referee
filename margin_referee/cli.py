"""margin-referee: can you ship this AI change? Ask your own eval cases.

    margin-referee fit results.json
    margin-referee replay cases.jsonl --baseline openai/gpt-4.1 \
        --candidate openai/gpt-6-luna --cap 1

``fit`` is free and offline: what, if anything, blocks a verdict on the suite (exit 0 nothing,
2 something). ``replay`` calls models through OpenRouter with your own key
(``OPENROUTER_API_KEY``), or a model in your own account with ``--candidate-endpoint`` /
``--baseline-endpoint`` (a JSON object: Bedrock, Vertex AI, Azure OpenAI or any
OpenAI-compatible endpoint, with your per-token price). ``--candidate-system`` tests a prompt
change and ``--candidate-tools FILE.json`` a tool change (function tools, or an MCP
``tools/list`` response). ``--models a,b,c`` gives one verdict per caller model.
``draft-tool-cases`` drafts tool-call cases from a request log, for a person to review.
``noise`` is free too: given repeat runs of ONE system, how often a "the new one is 3 points
better" rule fires between them, next to the referee's verdict on the same pairs.

A replay that cannot reach a verdict is refused before the full run is paid for: too few cases
(``--anyway`` runs it as a check that can only find a loss), a smoke case that errors, or an
estimate over the cap or the key's balance.

Exit codes for every verdict (``replay``, ``check``, ``hurdle``, ``ontology-sql``) follow the
answer: 0 holds up (with or without a cost saving, and at a higher cost too), 1 got worse, 2 too
close to call or not enough evidence (``replay``: also no case can be graded), 3 nothing was
judged (a replay refused before spend, or an input refused). A cost saving is in the JSON
(``promoted``), never in the code.

``replay`` and ``check`` take ``--rules rules.json``: release rules declared before the
comparison (empty output, an invalid JSON schema, a refusal phrase, a broken tool call, a case
that must pass). A rule the candidate breaks where the baseline did not is ``got worse``
(``do_not_ship`` in the JSON) whatever the score; the verdict carries the rules' SHA-256.

``replay``, ``check``, ``hurdle`` and ``ontology-sql`` take ``--receipt out.json`` to write the
verdict as an UNSIGNED receipt (your own claim, ``assuranceLevel: self-run``). ``verify`` checks
the signature on a receipt Margin issued.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

from margin_referee import __version__, cases as cases_mod
from margin_referee import accepted, more as more_mod, changes, facts, feedback, files, forecast, leak, mistakes_cli, propose, retiring, rework, runs_cli, strategy, tasks
from margin_referee.start import checklist, fit_plain as _fit_plain, row_fields as _row_fields
from margin_referee import decide as decide_mod
from margin_referee import endpoints, flags, labels, marks, replay, sheet, stats
from margin_referee import rules as rules_mod


def _save(path, text: str) -> bool:
    """Write one output file. A run that was paid for keeps its verdict when the file fails."""
    try:
        pathlib.Path(path).write_text(text)
        return True
    except OSError as exc:
        print(f"could not write {path}: {exc}. The verdict stands", file=sys.stderr)
        return False


def _write_receipt(a, v: dict, baseline: str, candidate: str, cases_digest=None,
                   path=None, inputs: bool = False) -> None:
    """``--receipt``: this verdict as an UNSIGNED receipt. Nobody signed it and it says so."""
    path = path or getattr(a, "receipt", None)
    if not path:
        return
    from datetime import datetime, timezone
    from margin_referee import receipt
    if inputs:  # the two names are what was given on the command line, not model labels
        baseline, candidate = receipt.file_names(baseline, candidate)
    st = receipt.statement(v, baseline=baseline, candidate=candidate, issuer="self",
                           assurance_level="self-run", cases_digest=cases_digest,
                           created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if not _save(path, json.dumps(receipt.envelope(st), indent=1) + "\n"):
        return
    print(f"wrote an UNSIGNED receipt to {path} (self-run: your own claim, signed by "
          "nobody)", file=sys.stderr)


class _Usage(Exception):
    """``verify`` could not check anything: no key, or the key could not be fetched."""


def _verify(a) -> int:
    """0 when the signature verifies, 1 when it does not (or there is none), 2 when it cannot
    be checked."""
    from margin_referee import receipt
    try:
        doc = json.loads(files.text(a.file))
        if not receipt.is_signed(doc):
            print(json.dumps({"verified": False, "signed": False,
                              "reason": "UNSIGNED: nobody signed this receipt; it is its "
                                        "producer's own claim",
                              "statement": receipt.decode(doc)}, indent=1))
            return 1
        key = a.key
        if not key and a.key_url:
            if not a.key_url.startswith("https://"):
                raise _Usage("--key-url must be https")
            import urllib.request
            with urllib.request.urlopen(a.key_url, timeout=15) as resp:  # noqa: S310 (https)
                key = (json.loads(resp.read()) or {}).get("public_key")
            if not key:
                raise _Usage(f"{a.key_url} published no public_key")
        if not key:
            raise _Usage("this receipt is signed: pass --key or --key-url to check it")
        st = receipt.verify(doc, key)
    except (receipt.MissingDependency, _Usage, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (receipt.ReceiptError, json.JSONDecodeError) as exc:
        print(json.dumps({"verified": False, "reason": str(exc)}, indent=1))
        return 1
    import base64
    keyid = hashlib.sha256(base64.b64decode(key)).hexdigest()  # compare with the README's keyid
    print(json.dumps({"verified": True, "signed": True, "keyid": keyid,
                      "meaning": "signed by the holder of this key and not edited since; "
                                 "read nonClaims for what it does not show",
                      "statement": st}, indent=1))
    return 0


def _data(a, report: dict) -> bool:
    """The whole report, for a program. True when it was held back: a person at a terminal gets the
    plain answer alone, so whatever only the report says has to be said there."""
    if held := not a.json and sys.stdout.isatty():
        print("(the whole report as JSON: add --json)", file=sys.stderr)
    else:
        print(json.dumps(report, indent=1))
    return held


def _fit(a) -> int:
    """The size fields and the check-up: what, if anything, blocks a verdict on this suite. ``ready``
    is true only when nothing does, and ``needed`` is the size at the pass rate the results show. 0 when nothing blocks, 2 when something does (a suite too small included)."""
    from margin_referee import checkup
    path = pathlib.Path(a.file)
    if not path.is_file():
        print(f"fit needs a cases file (JSONL), and {a.file!r} is not one", file=sys.stderr)
        return 2
    text = files.text(path)
    parsed = cases_mod.parse(text)
    n = len(parsed.cases)
    out = {"graded": n, "ungraded": len(parsed.ungraded),
           "needed": stats.smallest_suite(a.baseline_rate, candidates=a.candidates),
           "losses_absorbed": stats.losses_absorbed(n, a.baseline_rate, a.candidates),
           "ungraded_examples": parsed.ungraded[:5]}
    if not n and parsed.ungraded:
        out["first_row_fields"] = _row_fields(text)
    read = dict(scorer=a.scorer, threshold=a.threshold, run_suffix=a.run_suffix)
    if a.results:
        # the case file is the manifest: every row in it was meant to run
        expected = [c.id for c in parsed.cases] + [u[0] for u in parsed.ungraded]
        results = [r for f in a.results
                   for r in checkup.read_results(files.text(f), **read)]
    else:
        expected, results = None, checkup.read_results(text, **read)
    out.update(checkup.checkup(parsed.cases, results, expected=expected,
                               baseline_rate=a.baseline_rate, candidates=a.candidates,
                               baseline_model=a.baseline_model, critical=tuple(a.critical or ())))
    if parsed.cases:
        out.update(checkup.size_fields(out["lines"]))
    out["ready"] = bool(parsed.cases) and not out["blockers"]
    if not parsed.cases and out["results"]:
        out["note"] = ("no row in this file has an input, so graded, needed and ready describe a "
                       "replay of it, which cannot run; for these scores read lead and lines")
    if a.clause:  # a line of its own: it never blocks, and without --clause nothing changes
        out["lines"].append(checkup.clause_gap(
            files.text(a.clause), checkup.label_words(parsed.cases),
            f"the {n} cases' ids, segments, groups and tags"))
    if _data(a, out):
        print(checklist(out), file=sys.stderr)
    print(_fit_plain(out), file=sys.stderr)
    return 2 if out["blockers"] else 0


def _audit(a) -> int:
    """Review the case set itself: what a reviewer would say the cases do not cover. Free.
    0 nothing found, 1 issues found, 2 a file could not be read."""
    from margin_referee import audit, checkup
    try:
        text = files.text(a.file)
        read = dict(scorer=a.scorer, threshold=a.threshold, run_suffix=a.run_suffix)
        scored = [files.text(f) for f in a.results or []] or [text]
        results = [r for t in scored for r in checkup.read_results(t, **read)]
        clause = files.text(a.clause) if a.clause else None
    except (OSError, UnicodeDecodeError) as e:
        print(f"audit could not read a file: {e}", file=sys.stderr)
        return 2
    parsed = cases_mod.parse(text)
    if not parsed.cases and not results:
        print(f"audit found no cases or results in {a.file!r}", file=sys.stderr)
        return 2
    review = audit.key_review([row for t in scored for row in checkup.json_rows(t)], **read)
    v = audit.audit(parsed.cases, results, clause=clause, candidates=a.candidates, review=review)
    _data(a, v)
    for x in v["issues"]:
        print(f"  {x['kind']}: {x['says']}", file=sys.stderr)
    print(audit.plain(v), file=sys.stderr)
    return 1 if v["issues"] else 0


def _endpoint(raw, model: str, effort: str = ""):
    if raw:
        d = json.loads(raw)
        return endpoints.parse({**d, "reasoning_effort": effort} if effort else d)
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit(endpoints.no_key(model))
    return endpoints.parse({"kind": "openrouter", "model": model, "api_key": key,
                            "reasoning_effort": effort})


def _rules(a):
    """``--rules``: read and checked before any result is read or any call is made."""
    if not getattr(a, "rules", None):
        return None
    from margin_referee import rules
    try:
        return rules.read(a.rules)
    except (rules.RulesError, OSError) as exc:
        raise SystemExit(f"--rules: {exc}")


#: Sources that carry each case's output, so the default checks can run on them (MAR-2386).
#: Harbor and promptfoo results hold no answer text, and refuse rules.
_OUTPUT_SOURCES = ("braintrust", "langsmith", "inspect", "mlflow", "datadog", "langfuse",
                   "openai-evals", "deepeval")


def _default_rules(a, pf: bool):
    """With no ``--rules``: empty answers and a changed answer shape are checked anyway, on a
    source that carries outputs. ``--no-default-rules`` turns this off."""
    if pf or getattr(a, "no_default_rules", False) or a.source not in _OUTPUT_SOURCES:
        return None
    from margin_referee import rules
    return rules.defaults()


# The site's three answers. The JSON keeps ``decision`` (scripts read it); ``answer`` and the
# stderr line say it the way a person reads it (a prospect walkthrough, 2026-11-28, had to map
# ship/do_not_ship/not_enough_evidence to holds up/got worse/too close to call by hand).
ANSWER = {"ship": "holds up", "ship_if_worth_the_cost": "holds up, at a higher cost per case",
          "do_not_ship": "got worse", "not_enough_evidence": "too close to call"}

# The exit code follows the answer a person reads, never ``promoted`` (which also asks for a lower
# cost, so a run with no cost data could print HOLDS UP and exit 1). Anything else is unclear: 2.
EXIT = {"ship": 0, "ship_if_worth_the_cost": 0, "do_not_ship": 1, "not_enough_evidence": 2,
        cases_mod.REFUSED: 3}


def _exit(v: dict) -> int:
    return EXIT.get(v.get("decision"), 2)


VERDICT_COMMANDS = ("replay", "check", "hurdle", "ontology-sql")


def _answer(v: dict) -> str:
    return "blocked by your rule" if rules_mod.only_more_work(v) else ANSWER.get(
        v.get("decision"), str(v.get("decision")))


def _plain(v: dict) -> str:
    """One line a person reads first: the answer, why, the counts, the spend, the losses."""
    line = f"{_answer(v).upper()}: {v.get('why', '')}"
    if v.get("baseline_passed") is not None:
        line += (f". Passed {v['baseline_passed']} -> {v['candidate_passed']} of {v['cases']}"
                 f"; {v.get('lost', 0)} lost, {v.get('won', 0)} fixed")
    rv = v.get("rerun_variance")
    if rv and rv.get("included"):
        line += (f". The bound includes re-run variance from {rv['runs_per_side']} runs per "
                 f"side (sd {rv['sd_points']} points of the gap)")
    if v.get("spend_usd"):
        line += f"; spent ${v['spend_usd']:.3f}"
    if v.get("worse_cases"):
        line += ". Lost: " + ", ".join(map(str, v["worse_cases"]))
    return line


def _max_drop(a):
    """``--max-drop POINTS`` as a pass-rate fraction (5 -> 0.05); None for the default bar."""
    pts = getattr(a, "max_drop", None)
    if pts is None:
        return None
    if pts < 0 or pts > 100 * stats.MAX_DROP_LIMIT:
        raise SystemExit(f"--max-drop takes 0 to {100 * stats.MAX_DROP_LIMIT:g} points, got "
                         f"{pts:g}: it is the largest pass-rate drop your team accepts")
    if pts == 0:
        raise SystemExit("--max-drop 0 can never be met: a finite suite always leaves some doubt, "
                         "so nothing could read holds up. Give the smallest drop you accept, "
                         "such as 0.5")
    if getattr(a, "judge_false_pass_rate", 0.0):
        raise SystemExit("--max-drop cannot be combined with --judge-false-pass-rate: a drop in "
                         "points on true pass rates needs the judge's false-fail rate too, which "
                         "is not measured. Drop one of them")
    return pts / 100


def _bar(v: dict, max_drop) -> dict:
    """The bar the verdict was read against, in the JSON and (via ``receipt``) the receipt."""
    v["bar"] = {"max_drop_points": None if max_drop is None else round(100 * max_drop, 4),
                "set_by": "default" if max_drop is None else "--max-drop",
                "says": decide_mod.bar_words(max_drop)}
    return v


def _next_block(v: dict) -> str:
    """What to do about a too-close answer, and the cases that changed. Printed before the answer
    line, so the answer stays the last line."""
    if not v.get("next"):
        return ""
    text = "Next: " + v["next"] + "\n"
    for key, label in (("old_pass_new_fail", "passed before, fails now"),
                       ("old_fail_new_pass", "failed before, passes now"),
                       ("no_answer", "no answer")):
        if named := (v.get("changed_cases") or {}).get(key):  # a flagged-runs hold names none
            more = f", and {len(named) - 20} more" if len(named) > 20 else ""
            text += f"  {label}: " + ", ".join(x if len(x) <= 80 else x[:77] + "..." for x in named[:20]) + more + "\n"
    return text


def _scoring_line(v: dict) -> str:
    """What grading the answers cost, next to the bar and before the answer (build list item 7):
    both halves of the bill in one screen, and the answer stays the last line."""
    s = v.get("scoring")
    if not isinstance(s, dict) or not s.get("summary"):
        return ""
    out = "Scoring: " + s["summary"]
    if s.get("note"):
        out += "; " + s["note"]
    return out + "\n"


def _with_margin(a, v: dict) -> None:
    """Add ``margin`` when ``--price`` was given (MAR-2394). Advice: the decision is untouched."""
    try:
        m = decide_mod.margin_terms(v, getattr(a, "price", None))
    except ValueError as exc:
        raise SystemExit(str(exc))
    if m:
        v["margin"] = m


def _report(v: dict) -> None:
    bar = v.get("bar")
    allows = (v.get("quality_gap") or {}).get("bar_allows_points")
    bar_line = ""
    if bar:
        here = allows is not None and bar["max_drop_points"] is None
        bar_line = (f"Bar: {bar['says']}"
                    + (f"; here a drop of at most {abs(allows):g} points" if here else "") + "\n" + decide_mod.groups_line(v))
    # the answer stays the last line, and Next stays the first
    m = v.get("margin")
    margin_line = f"Margin: {m['why']} ({m['note']})\n" if m else ""
    from margin_referee import receipt, said
    sent = "".join(f"Settings for the {side} that differ from the usual: {', '.join(got)}\n"
                   for side, got in receipt.adjustments(v).items())
    mix = (v.get("labels") or {}).get("traffic")
    if mix:
        w = v.get("weighted") or {}
        sent += (f"Your traffic: {mix['summary']}"
                 + (f". Weighted by {mix['covers']}, the pass rate goes "
                    f"{w['baseline_pass_rate']:.1%} -> {w['candidate_pass_rate']:.1%}"
                    + (f" ({w['unweighted_cases']} case(s) with no label or no traffic left out)"
                       if w["unweighted_cases"] else "") if w else "") + "\n")
    print(_next_block(v) + said.failed_line(v) + said.size_line(v) + said.segments_line(v) + said.tuned_line(v) + said.cost_line(v) + bar_line + margin_line + sent + _scoring_line(v)
          + _plain(v),
          file=sys.stderr)


def _judge(a) -> int:
    """Did changing the grader alone move the pass rate? 0 comparable, 1 moved, 2 cannot tell."""
    from margin_referee import experiments, judge
    files = a.files
    if len(files) == 1:
        if not (a.old_scorer and a.new_scorer):
            raise SystemExit("one file: name both graders with --old-scorer and --new-scorer")
        v = judge.from_events(experiments.load(files[0]), a.old_scorer, a.new_scorer, a.threshold)
    elif len(files) == 2:
        if not a.scorer:
            raise SystemExit("two files (the same outputs graded twice): name the score, --scorer")
        old, _ = experiments.cases(experiments.load(files[0]), a.scorer, a.threshold)
        new, _ = experiments.cases(experiments.load(files[1]), a.scorer, a.threshold)
        grades = {k: (old[k][0], new[k][0]) for k in old.keys() & new.keys()}
        missing = [(k, files[0] if k not in old else files[1], "graded on one side only")
                   for k in sorted(old.keys() ^ new.keys())]
        v = judge.audit(grades, old=files[0], new=files[1], kind="grader", unanswered=missing)
    else:
        raise SystemExit("judge takes one file with both scores, or two files graded once each")
    if _data(a, v):
        print(judge.changed(v), file=sys.stderr)
    print(f"{v['verdict'].upper()}: {v['why']}", file=sys.stderr)
    return 0 if v["comparable_across_graders"] else 1 if v["moves"] else 2


class _PriceOnly(Exception):
    """``--estimate``: the price is known, and the full run was not asked for."""


def _price(a, cases: int, cap: float, est: float, spent: float) -> None:
    """Say what the full run should cost before it is paid for."""
    usd = cases_mod._usd
    line = f"this run should cost about {usd(est)} for {cases} cases (cap {usd(cap)})"
    if a.estimate:
        print(json.dumps({"estimate_usd": round(est, 6), "cases": cases, "cap_usd": cap,
                          "fits_cap": est <= cap, "spent_usd": round(spent, 6)}, indent=1))
        print(f"{line}. Nothing more was run; finding this out cost {usd(spent)}", file=sys.stderr)
        raise _PriceOnly
    print(line, file=sys.stderr)


def _replay(a) -> int:
    if a.estimate and a.models:
        raise SystemExit("--estimate prices one model at a time: name it as --baseline and "
                         "--candidate instead of --models")
    a.rules_obj = _rules(a)
    if a.rules_obj and a.rules_obj.measured:  # before a cent is spent
        raise SystemExit(f"--rules: {', '.join(a.rules_obj.measured)} (max_increase) is read by check, not by "
                         "replay: save this run with --cases-out, then check the two sides with these rules")
    a.max_drop_frac = _max_drop(a)
    text = files.text(a.file)
    parsed = cases_mod.parse(text)
    if not parsed.cases:
        print(json.dumps({"error": "no case can be graded", "ungraded": parsed.ungraded[:5]}))
        return 2
    drafts = sum(1 for r in cases_mod._lines(text) if isinstance(r, dict) and r.get("draft"))
    if drafts:
        print(f"{drafts} case(s) are still marked draft: true. Their expected tool came from a "
              "log and nobody has confirmed it", file=sys.stderr)
    prompt = a.candidate_system
    change = "+system:" + hashlib.sha256(prompt.encode()).hexdigest()[:10] if prompt else ""
    tools = None
    if a.candidate_tools:
        try:
            tools = cases_mod.tools_from(json.loads(files.text(a.candidate_tools)))
        except ValueError as exc:
            raise SystemExit(f"--candidate-tools: {exc}")
        change += "+tools:" + hashlib.sha256(
            json.dumps(tools, sort_keys=True).encode()).hexdigest()[:10]
    if not a.models:
        try:
            code, v = _replay_one(a, parsed,
                                  _endpoint(a.baseline_endpoint, a.baseline, a.baseline_reasoning),
                                  _endpoint(a.candidate_endpoint, a.candidate,
                                            a.candidate_reasoning), change, tools,
                                  a.cap, 0, a.receipt, a.cases_out)
        except _PriceOnly:
            return 0
        _with_margin(a, v)
        _data(a, v)
        _report(v)
        return code
    models = list(dict.fromkeys(m.strip() for m in a.models.split(",") if m.strip()))
    if not models or not change:
        raise SystemExit("--models runs one change on each caller model: name the models and "
                         "pass --candidate-tools or --candidate-system")
    if (a.baseline or a.candidate or a.baseline_endpoint or a.candidate_endpoint
            or a.baseline_reasoning or a.candidate_reasoning):
        raise SystemExit("--models names both sides (each model, before and after the change): "
                         "drop --baseline, --candidate and the endpoint and reasoning options")
    verdicts, codes = [], []
    for m in models:
        ep = _endpoint(None, m)
        rc = a.receipt and str(pathlib.Path(a.receipt).with_suffix(
            "." + "".join(c if c.isalnum() else "-" for c in m) + ".json"))
        # the cap is the whole command's: each model gets an equal share of it
        co = a.cases_out and str(pathlib.Path(a.cases_out).with_suffix(
            "." + "".join(c if c.isalnum() else "-" for c in m) + ".jsonl"))
        code, v = _replay_one(a, parsed, ep, ep, change, tools, a.cap / len(models),
                              len(models) - 1, rc, co)
        _with_margin(a, v)
        verdicts.append({"model": m, **v})
        codes.append(code)  # the answer's code, as for one model
        print(f"{m}: {ANSWER.get(v['decision'], v['decision'])}", file=sys.stderr)
    ok = [m for m, c in zip(models, codes) if c == 0]
    summary = (f"{len(ok)} of {len(models)} caller models: holds up"
               + ("" if len(ok) == len(models) else
                  "; not: " + ", ".join(m for m in models if m not in ok))
               + f". Each verdict is held to all {len(models)} models tried in this run, plus "
                 "any other change already tried against that model on these cases")
    print(json.dumps({"verdicts": verdicts, "summary": summary}, indent=1))
    print(summary, file=sys.stderr)
    # one model that says no decides it; then a refusal, then too close, then a ship
    return 1 if 1 in codes else max(codes)


def _replay_one(a, parsed, base, cand, change: str, tools, cap: float, others: int,
                receipt_path, cases_out=None) -> tuple:
    """One baseline against one candidate: ``(exit code, verdict)``. ``others`` is how many
    other caller models the same change is being tried on in this command. The local ledger
    counts candidates per baseline, so it cannot see them; they are added to the candidates
    tried, which raises the bar and never lowers it."""
    prompt, label = a.candidate_system, cand.label + change
    tried = replay.record_and_count(parsed.cases, base.label, label, record=False) + others
    md = a.max_drop_frac
    floor = stats.gate_floor(tried, stats.bar_threshold(md))
    recorded, judged = False, cases_mod.fresh(parsed.cases)
    if not a.estimate and (a.anyway or not cases_mod.size_refusal(
            len(judged), floor, cases_mod.units(judged), tried, md)):
        # counted before the run: an early stop is corrected for every candidate tried
        replay.record_and_count(parsed.cases, base.label, label,
                                could_pass=cases_mod.units(judged) >= floor)
        recorded = True
    base_chat, cand_chat = endpoints.chat_for(base), endpoints.chat_for(cand)
    answers = {} if cases_out else None
    stop_at = a.stop_below
    if stop_at == "auto":
        stop_at, why = forecast.level_now(replay.forecast_file())
        print(why, file=sys.stderr)
    res = cases_mod.checked_run(
        lambda cs, **kw: replay.run(cs, base_chat, cand_chat, candidate_system=prompt,
                                    repeats=a.repeats, early_stop=not a.no_early_stop, stop_below=stop_at,
                                    candidates=tried, candidate_tools=tools,
                                    rules=a.rules_obj, max_drop=md, answers=answers, **kw),
        parsed.cases, cap_usd=cap, floor=floor, anyway=a.anyway, max_tokens=a.max_tokens,
        candidates=tried, max_drop=md,
        balance=lambda: endpoints.credit_left(base, cand),
        on_estimate=lambda est, spent: _price(a, len(parsed.cases), cap, est, spent))
    v = replay.verdict(res, tried, {c.id: c.segment for c in parsed.cases},
                       tuple(a.critical or ()), {c.id: c.weight for c in parsed.cases},
                       {c.id: c.group for c in parsed.cases if c.group}, rules=a.rules_obj,
                       forced=a.forced, max_drop=md,
                       critical_cases=tuple(c.id for c in parsed.cases if c.critical), tuned_on=tuple(c.id for c in parsed.cases if c.tuned))
    replay.remember(res, parsed.cases, tried, md, stop_at)
    v.update(answer=ANSWER.get(v["decision"], v["decision"]))
    _bar(v, md)
    v.update(baseline=base.label, candidate=label, ungraded=len(parsed.ungraded),
             baseline_endpoint=endpoints.describe(base),
             candidate_endpoint=endpoints.describe(cand), cache=replay.cache_of(res.tokens))
    others = {side: got for side, ep, chat in (("baseline", base, base_chat),
                                               ("candidate", cand, cand_chat))
              if (got := endpoints.answered_by_others(ep, chat))}
    if others:
        v = decide_mod.answered(v, others, base.model, cand.model)
        _say_others(v, "calls")
    if recorded and (res.refused or not res.pairs):  # nothing was judged, so it was not a try
        replay.forget_last(parsed.cases, base.label, label)
    if res.refused:  # the reason first; no receipt, because nothing was judged
        print(f"refused before spend: {res.refused}", file=sys.stderr)
        return _exit(v), v  # 3: the decision is refused_before_spend
    if res.pairs:  # MAR-2316: a change that breaks caching costs more on the same token count
        print("cache-hit share of input: " + ", ".join(
            f"{side} " + (f"{v['cache'][side]['share']:.0%}" if v["cache"][side]
                          else "cache split not recorded") for side in ("baseline", "candidate"))
            + (f"; {v['cache']['line']}" if v["cache"]["line"] else ""), file=sys.stderr)
    if cases_out:
        rows = replay.case_rows(res, parsed.cases, base.label, label, answers)
        if _save(cases_out, "".join(json.dumps(r) + "\n" for r in rows)):
            print(f"wrote {len(rows)} per-case result(s) to {cases_out}", file=sys.stderr)
    _write_receipt(a, v, base.label, label, hashlib.sha256(
        " ".join(sorted(replay.case_fps(parsed.cases))).encode()).hexdigest()[:16],
        path=receipt_path)
    return _exit(v), v


def _draft_tool_cases(a) -> int:
    """Write the drafted cases and the review file; 0 when the gradable drafts reach the gate's
    floor, 2 when they do not yet."""
    from margin_referee import draft
    try:
        tools = cases_mod.tools_from(json.loads(files.text(a.tools)))
    except ValueError as exc:
        raise SystemExit(f"--tools: {exc}")
    if not tools:
        raise SystemExit("--tools is empty: a tool-call case needs the tools callers are offered")
    d = draft.draft(tools, files.text(a.file))
    out, review = pathlib.Path(a.out), pathlib.Path(a.needs_review)
    out.write_text("".join(json.dumps(c) + "\n" for c in d["cases"]))
    review.write_text("".join(json.dumps(c) + "\n" for c in d["review"]))
    graded = cases_mod.parse(out.read_text()).cases  # what the replay itself will grade
    floor = stats.gate_floor(max(1, a.candidates))
    short = cases_mod.size_refusal(len(graded), floor, cases_mod.units(graded),
                                   max(1, a.candidates))
    reasons: dict = {}
    for c in d["review"]:
        reasons[c["needs_review"]] = reasons.get(c["needs_review"], 0) + 1
    print(json.dumps({
        "gradable": len(graded), "needs_review": len(d["review"]),
        "skipped": len(d["skipped"]), "needed": floor, "ready": not short, "size": short,
        "needs_review_reasons": reasons,
        "skipped_examples": [{"line": n, "why": w} for n, w in d["skipped"][:5]],
        "wrote": {"cases": str(out), "needs_review": str(review)},
        "next": "every case is a draft: read each against its source_line in the log, then "
                "replay with --candidate-tools. A needs_review row has no check; add one only "
                "if you know which tool is right"}, indent=1))
    return 2 if short else 0


#: Sources whose ``cases(rows, scorer, threshold)`` gives per-case grades, so flips are counted.
_CASE_GRADES = ("inspect", "mlflow", "datadog", "langfuse", "harbor", "openai-evals")


def _second_judge(a, kw: dict, md, pf: bool, v: dict) -> dict:
    """MAR-2383: the same verdict under a second judge's scores. A ship that the second judge
    does not also give is not proven: it rests on which judge graded it."""
    if pf or a.source == "deepeval":
        raise SystemExit("--second-scorer names a second score in the same exports; "
                         f"--source {a.source} reads one pass/fail per case")
    if a.second_scorer == a.scorer:
        raise SystemExit("--second-scorer must name a different score than --scorer")
    first = a.scorer
    try:
        a.scorer = a.second_scorer
        v2 = _verdict(a, kw, md, pf)
    finally:
        a.scorer = first
    # Both sides are compared on what the SCORES say: judge trust is settled separately (the
    # TPR/TNR the team measured), so an untrusted-judge hold must not read as a disagreement.
    d1, d2 = flags.can_say(v), flags.can_say(v2)
    out = {"scorer": a.second_scorer, "decision": d2,
           "baseline_passed": v2["baseline_passed"], "candidate_passed": v2["candidate_passed"],
           "cases": v2["cases"], "same_decision": d2 == d1}
    if a.source in _CASE_GRADES:
        import importlib
        mod = importlib.import_module("margin_referee." + {
            "inspect": "inspect_log", "mlflow": "mlflow_eval", "datadog": "datadog_experiment",
            "langfuse": "langfuse_experiment", "harbor": "harbor_job",
            "openai-evals": "openai_evals"}[a.source])
        flips = {}
        for side, path in (("baseline", a.baseline), ("candidate", a.candidate)):
            rows = mod.load(path)
            g1, g2 = (mod.cases(rows, sc, a.threshold)[0] for sc in (first, a.second_scorer))
            flips[side] = sorted(k for k in g1.keys() & g2.keys() if g1[k][0] != g2[k][0])
        out["flipped"] = {s: len(x) for s, x in flips.items()}
        out["flipped_examples"] = {s: x[:5] for s, x in flips.items()}
    if not out["same_decision"] and v["decision"] in ("ship", "ship_if_worth_the_cost"):
        out["on_first_judge_alone"] = {k: v.get(k) for k in ("decision", "quality", "why")}
        v["decision"], v["quality"], v["promoted"] = ("not_enough_evidence",
                                                      "depends_on_the_judge", False)
        v["why"] = (f"it holds when graded by {first}, but graded by {a.second_scorer} the "
                    f"verdict is {d2}: the result rests on which judge graded it")
        for k in ("settle", "changed_cases", "next"):
            v.pop(k, None)
    v["second_judge"] = out
    return v


def _check(a) -> int:
    md = _max_drop(a)
    from margin_referee import experiments
    if not a.source and (found := experiments.written_by(a.baseline)) \
            and found == experiments.written_by(a.candidate or a.baseline):
        a.source = found
        print(f"Reading {'both files' if a.candidate else 'the file'} as {found} results (--source {found})", file=sys.stderr)
    a.source = a.source or "braintrust"
    pf = a.source == "promptfoo"
    if pf and (a.scorer or a.rules):
        raise SystemExit("--source promptfoo reads pass or fail from promptfoo's own success "
                         "field and checks no release rules: drop "
                         + ("--scorer" if a.scorer else "--rules"))
    if not pf and (a.baseline_provider or a.candidate_provider):
        raise SystemExit("--baseline-provider and --candidate-provider pick rows from promptfoo "
                         "results: use them with --source promptfoo")
    if not pf and a.source != "deepeval" and not a.scorer:
        raise SystemExit("check needs --scorer: the score that decides pass or fail (promptfoo results: --source promptfoo instead)")
    given, a.threshold = a.threshold, 1.0 if a.threshold is None else a.threshold
    a.sheets = a.read_as = None
    a.marked = given is not None
    if sheet.is_sheet(a.baseline):
        a.candidate = a.candidate or (a.baseline if a.candidate_scorer else None)
        if a.candidate and not sheet.is_sheet(a.candidate):
            raise SystemExit("one side is a spreadsheet and the other is not: give both in one form")
    if a.candidate is None:
        if not pf:
            raise SystemExit("check needs two experiments: the baseline's and the candidate's")
        a.candidate = a.baseline  # one promptfoo file holding both providers
    if pf and a.candidate == a.baseline and not (a.baseline_provider and a.candidate_provider):
        raise SystemExit("one promptfoo file for both sides: name each side's provider with "
                         "--baseline-provider and --candidate-provider")
    if not (sheet.is_sheet(a.baseline) and a.source == "braintrust") and (unread := sheet.unread(a)):
        raise SystemExit(f"{unread}: read only for a spreadsheet given as .csv or .tsv, not for this input. In other files a "
                         "score of 1 is a pass and 0 a fail")
    if sheet.is_sheet(a.baseline) and a.source == "braintrust":
        try:
            notes: list = []
            a.sheets, a.read_as = sheet.pair(a, given, notes)
            print("".join(f"NOTE: {n}\n" for n in dict.fromkeys(notes)), end="", file=sys.stderr)
            a.threshold = 1.0   # the sheet is pass or fail by now
        except (ValueError, OSError) as exc:
            raise SystemExit(f"check: {exc}")
    from margin_referee import langfuse_experiment  # lf: read live, once, before judging
    a.source = langfuse_experiment.read_live(a.baseline, a.candidate, a.source)
    kw = dict(threshold=a.threshold, candidates=a.candidates, critical=tuple(a.critical or ()),
              rules=_rules(a) or _default_rules(a, pf),  # before either experiment is read
              judge_false_pass_rate=a.judge_false_pass_rate, max_drop=md)
    if a.flagged:
        try:
            kw["flagged"] = flags.read(files.text(a.flagged))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--flagged: {exc}")
    if a.labels:
        try:
            kw["labels"] = labels.Labels(labels.read(files.text(a.labels)))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--labels: {exc}")
    if a.traffic:
        if not a.labels:
            raise SystemExit("--traffic needs --labels: it says how often each label happens")
        try:
            kw["labels"] = kw["labels"]._replace(
                traffic=labels.read_traffic(files.text(a.traffic)))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"--traffic: {exc}")
    others = marks.read(a.also_at, a.threshold, a.source, pf)
    try:
        v = _verdict(a, kw, md, pf)
    except flags.FlagError as exc:
        raise SystemExit(f"--flagged: {exc}")
    except LookupError as exc:
        if not a.labels or isinstance(exc, (KeyError, IndexError)):
            raise
        raise SystemExit(f"--labels: {exc}")
    _say_questions(v)
    if others:
        at = {m: _verdict(a, {**kw, "threshold": m}, md, pf)
              for m in (*others, marks.OUT_OF_REACH, marks.UNDER_ALL)}
        table = marks.compare(v, a.threshold, {m: at[m] for m in others},
                              at[marks.OUT_OF_REACH], at[marks.UNDER_ALL])
    if a.judge_tpr is not None or a.judge_tnr is not None or a.judge_model:
        for name, x in (("--judge-tpr", a.judge_tpr), ("--judge-tnr", a.judge_tnr)):
            if x is not None and not 0.0 <= x <= 1.0:
                raise SystemExit(f"{name} is a rate between 0 and 1, got {x}")
        # Measured numbers lift or lower the judge's standing; they never touch the bound.
        v = decide_mod.apply_judge(v, decide_mod.judge_terms(
            model_judge=True, false_pass_rate=a.judge_false_pass_rate,
            tpr=a.judge_tpr, tnr=a.judge_tnr, judge_model=a.judge_model or "",
            baseline_model=a.baseline_model or "", candidate_model=a.candidate_model or ""))
        v["promoted"] = v["decision"] == "ship" and v["cost"] == "cheaper"
        if v["decision"] != "not_enough_evidence":  # advice written for the held-back verdict
            for k in ("settle", "changed_cases", "next"):
                v.pop(k, None)
        v = flags.hold(v)  # measured judge numbers never lift a result the flagged runs decide
    if a.second_scorer:
        v = _second_judge(a, kw, md, pf, v)
    if others:
        v = marks.say(v, table, ANSWER)
    base, cand = a.baseline, a.candidate
    if pf and a.baseline_provider:
        base, cand = (f"{a.baseline}#{a.baseline_provider}",
                      f"{a.candidate}#{a.candidate_provider or ''}")
    v.update(baseline=base, candidate=cand,
             answer=_answer(v))
    _bar(v, md)
    # the forced advice does not depend on the reason, but it needs a comparison
    if a.forced and v.get("next") and not v.get("nothing_scored"):
        v["next"] = decide_mod.FORCED_NEXT
    _with_margin(a, v)
    from margin_referee import short
    if not (a.short and short.say(v)):
        _data(a, v)
        _report(v)
    _write_receipt(a, v, base, cand, inputs=True)
    return _exit(v)


def _verdict(a, kw: dict, md, pf: bool) -> dict:
    """One verdict on the two experiments, graded by ``a.scorer``."""
    from margin_referee import (benchrouter_eval, datadog_experiment, deepeval_run, experiments,
                                harbor_job,
                                inspect_log, langfuse_experiment, langsmith, mlflow_eval,
                                openai_evals)
    if pf:
        try:
            v = experiments.promptfoo_compare(
                files.text(a.baseline), files.text(a.candidate),
                baseline_provider=a.baseline_provider, candidate_provider=a.candidate_provider,
                candidates=a.candidates, critical=kw["critical"], flagged=kw.get("flagged"),
                labels=kw.get("labels"),
                judge_false_pass_rate=a.judge_false_pass_rate, max_drop=md)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"promptfoo: {exc}")
    elif a.source == "deepeval":
        try:
            v = deepeval_run.compare(deepeval_run.load(a.baseline),
                                     deepeval_run.load(a.candidate), scorer=a.scorer,
                                     **{k: x for k, x in kw.items() if k != "threshold"})
        except (ValueError, OSError) as exc:
            raise SystemExit(f"deepeval: {exc}")
    elif a.source in ("inspect", "mlflow", "datadog", "langfuse", "harbor", "openai-evals",
                      "benchrouter"):
        mod = {"inspect": inspect_log, "mlflow": mlflow_eval, "datadog": datadog_experiment,
               "langfuse": langfuse_experiment, "harbor": harbor_job,
               "openai-evals": openai_evals, "benchrouter": benchrouter_eval}[a.source]
        try:
            if a.source == "langfuse":
                kw["project"] = a.langfuse_project or langfuse_experiment.live_project(a.candidate)
            sides = [mod.load(x) for x in (a.baseline, a.candidate)]
            v = mod.compare(*sides, scorer=a.scorer, **kw)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"{a.source}: {exc}")
        _say_others(v, "samples")
    elif a.source == "langsmith" or "ls:" in (a.baseline[:3], a.candidate[:3]):
        v = langsmith.compare(langsmith.load(a.baseline), langsmith.load(a.candidate),
                              key=a.scorer, **kw)
    elif a.sheets:
        v = experiments.compare(*a.sheets, scorer=a.scorer, **kw)
        v["read_as"] = a.read_as
    else:
        # one replay --cases-out file may be both arguments: each side reads its own rows
        both = [replay.side_events(experiments.load(x), s)
                for x, s in ((a.baseline, "baseline"), (a.candidate, "candidate"))]
        v = experiments.compare(*both, scorer=a.scorer, **kw)
        if not a.marked and not a.also_at and (n := sheet.part_scores(both, a.scorer)):
            a.marked = True   # said once, however many marks are tried
            print(f"NOTE: {n} scores lie between 0 and 1 and count as fails, because a pass is "
                  "full credit unless you say otherwise. Add --threshold N", file=sys.stderr)
    return v


def _say_questions(v: dict) -> None:
    """Say how many pairs nobody could check for a changed question (MAR-2442)."""
    q = v.get("questions") or {}
    left = q.get("on_both_sides", 0) - q.get("compared", 0)
    if left > 0:
        print(f"NOTE: {left} of {q['on_both_sides']} paired cases carry no question on both "
              "sides, so whether the question changed between the runs was not checked",
              file=sys.stderr)


def _say_others(v: dict, unit: str) -> None:
    for side, got in (v.get("answered_by_another_model") or {}).items():
        print(f"NOTE: another model answered {sum(got.values())} of the {side}'s {unit} "
              f"({', '.join(sorted(got))}). Unless you asked for an alias, those answers are not "
              "from the model this verdict names", file=sys.stderr)


def _noise_line(p: dict) -> str:
    naive = ("FIRES, would block" if p["naive_blocks"] else "FIRES") if p["naive_fires"] \
        else "quiet"
    if p["referee_false_alarm"]:
        ref = "referee says got worse (FALSE ALARM)"
    elif p["bound_above_zero"]:
        ref = (f"the referee says holds up (not worse); it does not claim better (the bound's "
               f"worst case is {p['worst_case_points']:+.2f} points)")
    else:
        ref = f"referee {p['decision']}"
    return (f"  {p['baseline']} vs {p['candidate']}: {p['cases']} cases, "
            f"{p['difference_points']:+.2f} points, naive rule {naive}, {ref}")


def _nokey(a) -> int:
    """Does the judge grade the answer, or guess the key? 0 no proven effect, 1 telling it there is
    no answer key moves its verdicts, 2 too few answers or the grader could not be used."""
    from margin_referee import breaks, nokey
    try:
        r = nokey.report(breaks.load(files.text(a.answers)), a.grader,
                         timeout=a.timeout)
    except (OSError, ValueError) as e:
        print(f"nokey: {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=1) if a.json else nokey.plain(r))
    return 1 if r["moves"] else 2 if r["verdict"] == "not enough evidence" else 0


def _controls(a) -> int:
    """Grade answers whose verdict is known. 0 every control held, 1 a case rejects a correct
    answer or accepts a wrong one, 2 nothing could be read or graded."""
    from margin_referee import checkup, controls
    read = dict(scorer=a.scorer, threshold=a.threshold, run_suffix=a.run_suffix)
    try:
        good = [r for f in a.must_pass or []
                for r in checkup.read_results(files.text(f), **read)]
        bad = [r for f in a.must_fail or []
               for r in checkup.read_results(files.text(f), **read)]
        ids = ([c.id for c in cases_mod.parse(files.text(a.cases)).cases]
               if a.cases else None)
    except (OSError, UnicodeDecodeError) as e:
        print(f"controls could not read a file: {e}", file=sys.stderr)
        return 2
    r = controls.report(good, bad, ids)
    print(json.dumps(r, indent=1) if a.json else controls.plain(r))
    if r["rejects_a_correct_answer"] or r["accepts_a_wrong_answer"]:
        return 1
    return 0 if r["holds"] else 2


def _labels(csv_text):
    """``"a, b,"`` -> ``{"a", "b"}``; None when nothing is named (a trailing comma is not a label)."""
    return {v.strip() for v in (csv_text or "").split(",") if v.strip()} or None


def _trend(a) -> int:
    from margin_referee import trend
    try:
        r = trend.report(trend.read(
            a.results, a.threshold, a.source, a.scorer,
            _labels(a.pass_values), _labels(a.abstain_values)), a.recent)
    except (trend.NotEnoughData, ValueError) as exc:
        few = isinstance(exc, trend.NotEnoughData)
        print(f"{'not enough data' if few else 'cannot read the results'}: {exc}")
        return 2
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        print(r["summary"])
        for d in r["days_out_of_band"]:
            print(f"  out of band: {d['day']} {d['passed']}/{d['runs']} passed (p={d['p']})")
    return 1 if r["regression"] else 0


def _noise(a) -> int:
    """0 with a report, 2 when there is nothing to compare (one run, no split asked for)."""
    from margin_referee import checkup, inspect_log, mlflow_eval, noise, scoring
    if a.source != "results" and not a.scorer:
        raise SystemExit(f"--source {a.source} needs --scorer: the score that decides pass or "
                         "fail")
    runs: dict = {}
    for f in a.runs:
        if a.source == "inspect":
            try:
                log = inspect_log.load(f)
            except ValueError as exc:
                raise SystemExit(f"{f}: {exc}")
            for k, eps in inspect_log.per_sample(log, a.scorer, a.threshold).items():
                for o, _, e in eps:
                    runs.setdefault(f"{f} epoch {e}", {})[k] = o
        elif a.source == "mlflow":
            per, _ = mlflow_eval.per_row(mlflow_eval.load(f), a.scorer, a.threshold)
            runs[f] = noise._strict(per)
        else:
            held = replay.only_side(files.text(f), a.side)
            got = noise.from_results(checkup.read_results(held, scorer=a.scorer, threshold=a.threshold, run_suffix=a.run_suffix), f)
            if not got:  # not "a second run is needed"
                raise SystemExit(noise.unread(f, held, a.side or ""))
            runs.update(got)
    try:
        if a.split_seed is not None:
            if len(runs) != 1:
                raise SystemExit("--split-seed splits ONE run; these files hold "
                                 f"{len(runs)} runs, so compare them as they are")
            r = noise.split(next(iter(runs.values())), a.split_seed, a.splits, a.points)
        else:
            # a replay results file was graded by each case's own check; an eval export's
            # grader is not recorded, so neither is what grading it cost (item 7)
            r = noise.report(runs, a.points,
                             scored_by=scoring.CODE_CHECK if a.source == "results"
                             else scoring.UNKNOWN,
                             bar=None if a.bar is None else (a.bar / 100 if a.bar > 1 else a.bar))
    except noise.NeedsSecondRun as exc:
        print(json.dumps({"error": str(exc), "runs": list(runs)}, indent=1))
        return 2
    if a.json:
        print(json.dumps(r, indent=1))
    elif r["mode"] == "split":
        print(r["summary"])
    else:
        print("\n".join([r["summary"], *(_noise_line(p) for p in r["pairs"]),
                         *noise.case_lines(r["by_case"])]))
    return 0


def _hurdle(a) -> int:
    from margin_referee import hurdle
    runs = hurdle.load_runs(a.root)
    if not runs:
        print(json.dumps({"error": f"no complete Hurdle runs under {a.root}"}))
        return 2
    v = hurdle.compare(runs, by=a.compare, baseline=a.baseline, candidate=a.candidate,
                       candidates=a.candidates)
    print(json.dumps(v, indent=1))
    _write_receipt(a, v, a.baseline, a.candidate)
    return _exit(v)


def _ontology_sql(a) -> int:
    from margin_referee import ontology_sql
    try:
        v = ontology_sql.compare(a.run_dir, baseline_arm=a.baseline_arm,
                                 candidate_arm=a.candidate_arm, price_in=a.price_in,
                                 price_out=a.price_out, price_cached=a.price_cached,
                                 candidates=a.candidates,
                                 segment_by=a.segment_by, critical=tuple(a.critical or ()))
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not v["files_read"] or not (v["cases"] or v["unanswered"]):
        print(json.dumps({"error": f"no rollout rows for {a.baseline_arm} and {a.candidate_arm} "
                                   f"under {a.run_dir}"}))
        return 2
    if a.json:
        print(json.dumps(v, indent=1))
    else:
        t = v["tokens"]
        print("\n".join([
            f"{v['decision']}: {v['why']}",
            f"  {a.baseline_arm} passed {v['baseline_passed']} of {v['cases']}, "
            f"{a.candidate_arm} passed {v['candidate_passed']}; {v['gain']['line']}",
            f"  unanswered: {v['unanswered']}" + "".join(
                f"\n    {r['cases']} x {r['reason']}" for r in v["unanswered_reasons"]),
            "  tokens per question: " + (
                f"{a.baseline_arm} {t['baseline']['input_per_case']:.0f} in / "
                f"{t['baseline']['output_per_case']:.0f} out, {a.candidate_arm} "
                f"{t['candidate']['input_per_case']:.0f} in / "
                f"{t['candidate']['output_per_case']:.0f} out ({v['token_ratio']}x)"
                if t["baseline"] and t["candidate"] else "not in these files"),
            "  cost per question: " + (
                f"{a.baseline_arm} ${v['baseline_cost_per_case']:.5f}, {a.candidate_arm} "
                f"${v['candidate_cost_per_case']:.5f} ({v['cost_basis']})"
                if v["baseline_cost_per_case"] is not None else v["cost_basis"]),
            "  cache-hit share of input: " + ", ".join(
                f"{arm} " + (f"{v['cache'][side]['share']:.0%}" if v["cache"][side]
                             else "cache split not recorded")
                for side, arm in (("baseline", a.baseline_arm), ("candidate", a.candidate_arm))),
            *([f"  {v['cache']['line']}"] if v["cache"]["line"] else []),
            *(f"  {s['segment']}: {s['cases']} questions, won {s['won']}, lost {s['lost']}"
              + (", worse" if s["worse"] else "") for s in v["segments"]),
            *([f"  split route: {v['split_route']['why']}"] if v.get("split_route") else [])]))
    _write_receipt(a, v, a.baseline_arm, a.candidate_arm)
    return _exit(v)


def _start(a) -> int:
    """What this folder has to check a change with, and the next command. Free, reads only."""
    from margin_referee import start
    root = pathlib.Path(a.folder)
    if not root.is_dir():
        print(f"start needs a folder, and {a.folder!r} is not one", file=sys.stderr)
        return 2
    found = start.look(root)
    found["next"], found["tool"] = start.next_step(found), f"margin-referee {__version__}"
    _data(a, found)
    print(f"NEXT: {found['next']}", file=sys.stderr)
    return 0


def _skill(a) -> int:
    """The agent skill this package ships: printed, or written to a folder with its references."""
    here = pathlib.Path(__file__).with_name("skill")
    if not a.write:
        print((here / f"{a.page or 'SKILL'}.md").read_text(encoding="utf-8"))
        return 0
    out = pathlib.Path(a.write)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(here.iterdir()):
        (out / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"wrote {out / f.name}")
    return 0


def _suggest(a) -> int:
    """Models worth trying against the one in use. A starting list, never a verdict."""
    from margin_referee import start
    try:
        # the maker's own page: the public list often has no end date for a model that has one
        now = retiring.check([a.model])["models"][0]
        s = start.suggest(start.catalogue(), a.model, limit=a.limit, any_price=a.any_price,
                          in_out=a.in_out, cached=a.cached / 100,
                          ends=now["date"] if now["status"] in ("ending", "ended", "rerouted") else None,
                          named=tuple(now["replacement"]))
        s.update(maker_says=now["status"], maker_replacement=now["replacement"])
    except (OSError, ValueError) as exc:
        print(f"suggest: {exc}", file=sys.stderr)
        return 2
    _data(a, s)
    if now["status"] == "unknown":
        print(f"whether {s['model']} is ending is not known: {now.get('why')}", file=sys.stderr)
    names = ", ".join(f"{t['model']} (${t['usd_per_mtok']:g})" for t in s["try"]) or "nothing newer fits these rules"
    ends = (f"{s['model']} is listed as ending on {s['ends']}. " if s["ends"] else "") + start.SELF * (now["status"] == "rerouted")
    now_costs = f", against ${s['usd_per_mtok']:g} per million tokens now" if s["usd_per_mtok"] is not None else ""
    print(f"{ends}To try: {names}{now_costs} ({s['basis']}). Trying {len(s['try'])} takes about "
          f"{s['cases_needed']} cases for a verdict", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    from margin_referee import start
    ap = argparse.ArgumentParser(prog="margin-referee", usage="margin-referee <command> [options]",
                                 description=start.BEGIN,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"margin-referee {__version__}")
    sub = ap.add_subparsers(dest="cmd", prog="margin-referee",
                            title="every command", metavar="<command>")
    st = sub.add_parser("start", help="what this repository has to check a change with, and the "
                        "next command (free, reads files only)")
    st.add_argument("folder", nargs="?", default=".", help="the repository (default: here)")
    sg = sub.add_parser("suggest", help="models to try against the one you run now, from "
                        "OpenRouter's public list (free, no key)")
    sg.add_argument("model", help="the model you run now, e.g. openai/gpt-4.1")
    sg.add_argument("--limit", type=int, default=2, choices=range(1, 6), metavar="1-5",
                    help="how many to name (default 2; each one more needs more cases)")
    sg.add_argument("--any-price", action="store_true",
                    help="include models that cost more than the one you run now")
    sg.add_argument("--in-out", type=float, default=3, metavar="N",
                    help="input tokens you send for each output token (default 3; agents send far "
                         "more, and it changes which model is cheaper)")
    sg.add_argument("--cached", type=float, default=0, metavar="PERCENT",
                    help="how much of your input is read from cache, 0 to 100 (default 0)")
    f = sub.add_parser("fit", help="what, if anything, blocks a verdict on this eval set? (free)",
                       epilog="exit codes: 0 nothing blocks a verdict, 2 something does (the "
                              "suite is too small, cases errored or are missing, a judge or a "
                              "release-critical segment falls short, repeats are too few)")
    f.add_argument("file")
    f.add_argument("--baseline-rate", type=float, default=stats.DEFAULT_BASELINE_RATE)
    f.add_argument("--candidates", type=int, default=1)
    f.add_argument("--results", action="append", metavar="FILE",
                   help="scored runs of these cases (repeatable): promptfoo results, Braintrust "
                        "or LangSmith events, or JSONL with pass/score and error. With it, the "
                        "case file is the run manifest, so missing cases are counted")
    f.add_argument("--scorer", help="the score that decides pass or fail, when a row has several")
    f.add_argument("--threshold", type=float, default=1.0, help="a pass is a score >= this")
    f.add_argument("--baseline-model", help="the model you run today, when the results hold "
                   "several (default: the first one seen)")
    f.add_argument("--run-suffix", metavar="SEP",
                   help="the separator between a case id and its run number in the results "
                        "(t0#1 is case t0, run 1, with --run-suffix '#')")
    f.add_argument("--critical", action="append", metavar="SEGMENT",
                   help="a segment that is a release criterion (repeatable)")
    f.add_argument("--clause", metavar="FILE.txt",
                   help="the contract or questionnaire clause the result must answer: adds a "
                        "line naming its concerns that no case or segment label mentions")
    u = sub.add_parser("audit", help="review the case set itself: cases that cannot fail, "
                       "repeated inputs, thin segments, clause words no case mentions (free)",
                       epilog="exit codes: 0 nothing found, 1 issues found, 2 a file could not "
                              "be read")
    u.add_argument("file", help="the cases (JSONL, or a promptfoo file)")
    u.add_argument("--results", action="append", metavar="FILE",
                   help="scored runs of these cases (repeatable; several models make it "
                        "possible to say whether the suite tells them apart)")
    u.add_argument("--clause", metavar="FILE.txt",
                   help="the customer's reviewer request or contract clause: lists its words "
                        "that no case input or label mentions (a keyword heuristic)")
    u.add_argument("--candidates", type=int, default=1)
    u.add_argument("--scorer")
    u.add_argument("--threshold", type=float, default=1.0)
    u.add_argument("--run-suffix", metavar="SEP")
    r = sub.add_parser("replay", help="run both models on the cases and get the verdict",
                       description="Sends each case to both models and grades the answers. On "
                                   "OpenRouter it needs OPENROUTER_API_KEY (a key from "
                                   "https://openrouter.ai/keys), and the case text goes to "
                                   "OpenRouter and the model's provider. It costs money, never "
                                   "more than --cap; --estimate prices it first.",
                       epilog="exit codes: 0 holds up (with or without a cost saving), 1 got "
                              "worse, 2 too close to call, not enough evidence or no case can "
                              "be graded, 3 refused before spend (too few cases, a smoke case "
                              "that errors, or an estimate over the cap or the key's balance) or "
                              "an input refused")
    r.add_argument("file")
    r.add_argument("--baseline", default="")
    r.add_argument("--candidate", default="")
    r.add_argument("--cap", type=float, required=True, help="the most this replay may spend, USD")
    r.add_argument("--estimate", action="store_true",
                   help="run the first two cases on both sides, print what the full run should "
                        "cost, and stop")
    r.add_argument("--price", type=float, metavar="USD", help="what one outcome (a ticket, a task) sells for: adds gross margin per resolved outcome on each side")
    r.add_argument("--cases-out", metavar="FILE",
                   help="write every case, side and run (id, segment, passed, cost, "
                        "model, and the model's answer) as JSONL; `noise` and `check` read it as it is (with --models, one file "
                        "per model, named FILE.<model>.jsonl)")
    r.add_argument("--candidate-system", help="test a prompt change: the candidate's system prompt")
    r.add_argument("--candidate-tools", metavar="FILE.json",
                   help="test a tool change: a JSON list of function tools, or an MCP "
                        "tools/list response, that replaces each case's tools for the candidate "
                        "only")
    r.add_argument("--models", metavar="A,B,C",
                   help="run the same tool or prompt change on each of these caller models "
                        "(OpenRouter ids): one verdict per model, each held to all of them. "
                        "--cap is split evenly between them")
    r.add_argument("--candidate-endpoint", help="JSON: a model in your own account")
    r.add_argument("--baseline-endpoint", help="JSON: a model in your own account")
    for side in ("candidate", "baseline"):
        r.add_argument(f"--{side}-reasoning", choices=endpoints.EFFORTS, default="",
                       metavar="EFFORT", help=f"the {side}'s reasoning effort: "
                       f"{', '.join(endpoints.EFFORTS)}. Test the one you will ship; unset, the "
                       "model runs at its own default")
    r.add_argument("--critical", action="append", metavar="SEGMENT",
                   help="a segment that is a release criterion (repeatable)")
    r.add_argument("--repeats", type=int, default=1, choices=range(1, 6), metavar="1-5",
                   help="run each case this many times per side; a case passes only if every "
                        "run passed (pass^k). Spend scales with it")
    r.add_argument("--anyway", action="store_true",
                   help="run a set too small to prove a change; it can only find a loss")
    r.add_argument("--max-tokens", type=int, default=8192,
                   help="the output limit per call (a case's own wins); a cut-off answer is "
                        "retried once at double, up to 32768")
    r.add_argument("--forced", action="store_true",
                   help="the current model is being retired or removed, so staying is not an "
                        "option; changes the advice printed for a too-close answer")
    r.add_argument("--stop-below", type=forecast.stop_level, default=0.0, metavar="CHANCE",
                   help="stop paying when the chance of a clear answer falls under this: 0.05, or auto to "
                        "learn it from your own finished runs (off by default). Ends too close to call, never a pass")
    r.add_argument("--no-early-stop", action="store_true",
                   help="run every case even once the answer is already got worse")
    d = sub.add_parser("draft-tool-cases", help="draft tool-call cases from a log of real "
                       "requests and the tool each one called (free, calls no model)",
                       epilog="exit codes: 0 enough gradable drafts for the gate, 2 not yet "
                              "(both files are still written)")
    d.add_argument("file", help="the request log, one request per line (JSONL): the request "
                   "text and, when the log has it, the tool that was called and its arguments")
    d.add_argument("--tools", required=True, metavar="FILE.json",
                   help="the tool list callers are offered today: function tools, or an MCP "
                        "tools/list response")
    d.add_argument("--out", default="draft_cases.jsonl",
                   help="where the gradable drafts go (default draft_cases.jsonl)")
    d.add_argument("--needs-review", default="needs_review.jsonl",
                   help="where requests with no recorded tool go, with no check "
                        "(default needs_review.jsonl)")
    d.add_argument("--candidates", type=int, default=1,
                   help="how many caller models or tool lists you plan to try on these cases")
    c = sub.add_parser("check", help="a second opinion on two experiments you already scored "
                       "(Braintrust export or bt:<experiment id>; LangSmith export or "
                       "ls:<experiment id or name>; Langfuse export or lf:<experiment name>; Inspect logs; MLflow results tables; "
                       "promptfoo results; DeepEval test runs); runs nothing, spends nothing",
                       epilog="exit codes: 0 holds up (with or without a cost saving), 1 got "
                              "worse, 2 too close to call or not enough evidence, 3 the input "
                              "was refused (nothing judged)")
    c.add_argument("--json", action="store_true", help="print the JSON report on a terminal too; a program reading stdout gets it either way")
    c.add_argument("--short", action="store_true", help="a few plain lines instead of the report: worse or not, on which job, how sure, which cases")
    c.add_argument("baseline", help="the current model's experiment")
    c.add_argument("candidate", nargs="?",
                   help="the candidate's experiment (with --source promptfoo it may be left out "
                        "when the baseline file holds both providers)")
    c.add_argument("--scorer", "--key", dest="scorer",
                   help="the score (LangSmith: the feedback key; DeepEval: the metric name) "
                        "that decides pass or fail; required except with --source promptfoo "
                        "and deepeval (DeepEval without it: every metric must pass)")
    c.add_argument("--threshold", type=float, help="a pass is a score >= this (default 1: full credit only)")
    sheet.options(c)
    c.add_argument("--source", choices=("braintrust", "langsmith", "inspect", "mlflow",
                                        "promptfoo", "deepeval", "datadog", "langfuse",
                                        "harbor", "openai-evals", "benchrouter"),
                   default="",  # recognized from the files, else braintrust
                   help="what an exported FILE holds (ls:, bt: and lf: say so themselves): inspect "
                        "is an Inspect .eval or .json log; mlflow is a results table "
                        "(mlflow.genai.evaluate result_df or search_traces as JSON, or "
                        "mlflow.evaluate's eval_results_table.json); promptfoo is the file "
                        "promptfoo eval -o results.json writes (a case passes on promptfoo's "
                        "own success); deepeval is a saved test run (test_run_*.json, or "
                        ".deepeval/.latest_test_run.json; a case passes on DeepEval's own "
                        "metric success); datadog is the saved result of a Datadog Agent "
                        "Observability experiment.run() (rows are paired by input and expected "
                        "output, never by index); langfuse is one experiment's items from "
                        "Langfuse's GET /api/public/experiment-items with "
                        "fields=core,io,scores,itemMetadata "
                        "(paired the same way); harbor is a Harbor job directory "
                        "(<job>/<trial>/result.json; a task pairs by name and checksum, and "
                        "--scorer names the reward key, usually reward)")
    c.add_argument("--baseline-provider", metavar="ID",
                   help="promptfoo: the baseline's provider label or id, when its file holds "
                        "several providers")
    c.add_argument("--candidate-provider", metavar="ID",
                   help="promptfoo: the candidate's provider label or id, when its file holds "
                        "several providers")
    c.add_argument("--langfuse-project", metavar="URL", default="",
                   help="langfuse: your project's address, copied from the browser "
                        "(https://cloud.langfuse.com/project/<id>); each worse case in the "
                        "verdict then links to its trace (lf: finds it from the key)")
    c.add_argument("--forced", action="store_true",
                   help="the current model is being retired or removed, so staying is not an "
                        "option; changes the advice printed for a too-close answer")
    c.add_argument("--candidates", type=int, default=1,
                   help="how many models were tried on these cases (Loop often tries several)")
    c.add_argument("--also-at", metavar="MARKS",
                   help="other pass marks to score the same runs at, such as 0.5,0.7,0.9. Says "
                        "whether the answer rests on the mark; never changes the decision")
    c.add_argument("--traffic", metavar="FILE",
                   help="with --labels: how often each label happens for real, as JSON "
                        "{\"send_email\": 5400, \"look_up\": 1200}. Says what the suite barely "
                        "tests, and gives the pass rates at your real mix")
    c.add_argument("--labels", metavar="FILE",
                   help="labels another tool gave these cases, one JSON object a line: "
                        "{\"case\": \"c7\", \"label\": \"send_email\"}. The verdict is also given for "
                        "each label. A label describes the question, never how the answer went")
    c.add_argument("--flagged", metavar="FILE",
                   help="runs your team flagged as cheating or suspect, one JSON object a line: "
                        "{\"case\": \"c7\", \"side\": \"candidate\"}. The verdict is worked out with "
                        "them as scored, counted as failed, and left out; it holds up only if "
                        "all three do")
    c.add_argument("--critical", action="append", metavar="SEGMENT",
                   help="a segment that is a release criterion (repeatable)")
    c.add_argument("--judge-false-pass-rate", type=float, default=0.0, metavar="RATE",
                   help="the share of failing outputs your judge passes, measured against human "
                        "labels (fit's judge agreement line); the bar is then held on true pass "
                        "rates")
    c.add_argument("--no-default-rules", action="store_true",
                   help="with no --rules, check runs empty_output and same_shape on sources that "
                        "carry outputs; this turns them off")
    c.add_argument("--second-scorer", metavar="NAME",
                   help="a second judge's score in the same exports: the verdict is re-run on it, "
                        "flipped cases are counted, and a ship it does not repeat is withheld")
    c.add_argument("--judge-tpr", type=float, default=None, metavar="RATE",
                   help="your model judge's TPR on held-out human labels: the share of outputs "
                        "people failed that it also fails")
    c.add_argument("--judge-tnr", type=float, default=None, metavar="RATE",
                   help="your model judge's TNR on held-out human labels: the share of outputs "
                        "people passed that it also passes. A verdict graded by a model judge "
                        "says ship only when both are at or above 80%%")
    c.add_argument("--judge-model", metavar="ID",
                   help="the model your judge runs on: with --candidate-model and "
                        "--baseline-model, a judge from the candidate's own family cannot carry "
                        "a ship, because models grade their own family's output kindly. Naming "
                        "a judge model marks the scores as a model judge's, so it also needs "
                        "--judge-tpr and --judge-tnr")
    c.add_argument("--baseline-model", metavar="ID", help="the baseline side's model id")
    c.add_argument("--candidate-model", metavar="ID", help="the candidate side's model id")
    c.add_argument("--price", type=float, metavar="USD", help="what one outcome (a ticket, a task) sells for: adds gross margin per resolved outcome on each side")
    j = sub.add_parser("judge", help="did changing the judge, rubric or parser alone move the "
                       "pass rate? the same outputs graded by both; runs nothing, spends nothing")
    j.add_argument("files", nargs="+", help="one export carrying both scores, or two exports of "
                   "the same outputs, graded once by the old grader and once by the new")
    j.add_argument("--old-scorer", help="one file: the old grader's score name")
    j.add_argument("--new-scorer", help="one file: the new grader's score name")
    j.add_argument("--scorer", help="two files: the score name both use")
    j.add_argument("--threshold", type=float, default=1.0, help="a pass is a score >= this")
    n = sub.add_parser("noise", help="the A/A report: how often a 'X points better' rule "
                       "fires between runs of the SAME system, and what the referee says on the "
                       "same pairs (free, runs nothing)",
                       epilog="exit codes: 0 report written, 2 nothing to compare (one run: "
                              "run again, or --split-seed for a labelled split)")
    n.add_argument("runs", nargs="+", metavar="RUN",
                   help="scored runs of one system on the same cases: one file per run, or a "
                        "file whose rows carry a run (or trial/repeat) field; Inspect epochs "
                        "are runs too")
    n.add_argument("--points", type=float, default=3.0,
                   help="your team's rule: a change is real when pass rates differ by this "
                        "many points (default 3)")
    n.add_argument("--source", choices=("results", "inspect", "mlflow"), default="results",
                   help="results: promptfoo, Braintrust, LangSmith or JSONL with pass/score "
                        "(as fit --results reads them); inspect: Inspect logs; mlflow: MLflow "
                        "results tables")
    n.add_argument("--scorer", help="the score that decides pass or fail, when a row has several "
                   "(required for inspect and mlflow)")
    n.add_argument("--threshold", type=float, default=1.0, help="a pass is a score >= this")
    n.add_argument("--run-suffix", metavar="SEP",
                   help="the separator between a case id and its run number (t0#1)")
    n.add_argument("--split-seed", type=int, metavar="N",
                   help="with ONE run only: compare seeded random halves of its cases instead. "
                        "Labelled as a split: it measures which cases were drawn, not run-to-run "
                        "noise, and the referee cannot pair it")
    n.add_argument("--side", choices=("baseline", "candidate"),
                   help="for a replay --cases-out file, which side's runs to compare "
                        "(default baseline); the file needs --repeats 2 or more to hold two runs")
    n.add_argument("--bar", type=float, metavar="RATE",
                   help="also test a FIXED pass bar, as a pass rate 0-1 (0.9) or a percent (90): "
                        "how often it flips between runs of the same system")
    n.add_argument("--splits", type=int, default=20, help="how many halvings (default 20)")
    n.add_argument("--json", action="store_true", help="print the whole report as JSON")
    cn = sub.add_parser("controls", help="can the cases tell right from wrong? grades answers "
                        "whose verdict you already know: correct ones must pass, the unchanged "
                        "output and plausible wrong ones must fail (free, runs nothing)",
                        epilog="exit codes: 0 every control held, 1 a case fails a correct "
                               "answer or passes a wrong one, 2 no known-correct or no known-wrong answer could be graded")
    cn.add_argument("--must-pass", action="append", metavar="FILE",
                    help="scored results of known-correct answers (repeatable)")
    cn.add_argument("--must-fail", action="append", metavar="FILE",
                    help="scored results of known-wrong answers, such as the unchanged output "
                         "or a plausible wrong fix (repeatable)")
    cn.add_argument("--cases", help="the case file: lists cases no wrong answer was tried on")
    cn.add_argument("--scorer")
    cn.add_argument("--threshold", type=float, default=1.0)
    cn.add_argument("--run-suffix", metavar="SEP")
    cn.add_argument("--json", action="store_true", help="print the whole report as JSON")
    mistakes_cli.add_commands(sub)
    retiring.add_command(sub)
    for more in (accepted, more_mod, forecast, strategy, propose, facts, feedback, tasks, rework, changes):
        more.add_command(sub)
    nk = sub.add_parser("nokey", help="is your model judge guessing the answer key? grades the same "
                        "answers with and without a line saying there is none (three judge calls "
                        "an answer, made by your grader)",
                        epilog="exit codes: 0 no proven effect, 1 the line moves its verdicts, 2 "
                               "too few answers, or the grader could not be used")
    nk.add_argument("answers", help='saved answers, JSON lines: {"id", "output", ...}')
    nk.add_argument("--grader", required=True, metavar="CMD",
                    help='your judge as a command: reads rows on stdin, puts each row\'s "note" in '
                         'its prompt, prints {"row": 0, "passed": true, "note_id": "<the row\'s>"}')
    nk.add_argument("--timeout", type=float, default=3600, metavar="SECONDS")
    nk.add_argument("--json", action="store_true", help="print the whole report as JSON")
    lk = sub.add_parser("leak", help="does a proposed change teach to the test? lists values "
                        "from the eval cases (an item, a quantity, a ZIP, the expected answer) "
                        "that the diff writes in (free, runs nothing)",
                        epilog="exit codes: 0 none found, 1 case values in the change, 2 "
                               "nothing to check or input unreadable")
    lk.add_argument("diff", help="a unified diff (git diff output), or - for stdin")
    lk.add_argument("--cases", required=True, help="the case file the change was tested on")
    lk.add_argument("--json", action="store_true", help="print the whole report as JSON")
    runs_cli.add_commands(sub)
    t = sub.add_parser("trend", help="is the latest dip in a pass rate over time noise or a "
                       "regression? (free, runs nothing)",
                       epilog="exit codes: 0 within noise, 1 regression, 2 not enough days")
    t.add_argument("results", help="JSONL or CSV, one scored run per row with a date and a "
                   "pass (or score) field")
    t.add_argument("--source", choices=("results", "langfuse"), default="results",
                   help="langfuse: a Langfuse scores export, including trace evaluations")
    t.add_argument("--scorer", help="the score name to read, when the file holds several")
    t.add_argument("--pass-values", metavar="A,B",
                   help="categorical scores: the labels that count as a pass (answered)")
    t.add_argument("--abstain-values", metavar="A,B",
                   help="labels meaning the judge could not grade the run "
                        "(insufficient_evidence): left out of the pass rate, not counted as passes")
    t.add_argument("--recent", type=int, default=1, help="how many latest days to test "
                   "(default 1)")
    t.add_argument("--threshold", type=float, default=1.0, help="a pass is a score >= this")
    t.add_argument("--json", action="store_true", help="print the whole report as JSON")
    h = sub.add_parser("hurdle", help="the verdict on a Hurdle suite you already ran "
                       "(baseline vs a condition, or one model vs another); runs nothing",
                       epilog="exit codes: 0 holds up, 1 got worse, 2 too close to call or "
                              "nothing to compare, 3 the input was refused")
    h.add_argument("root", help="Hurdle's result store, usually .hurdle")
    h.add_argument("--compare", choices=("condition", "model"), required=True)
    h.add_argument("--baseline", required=True, help="the condition id or model you have now")
    h.add_argument("--candidate", required=True, help="the condition id or model to test")
    h.add_argument("--candidates", type=int, default=1,
                   help="how many conditions or models were tried on these tasks")
    o = sub.add_parser("ontology-sql", help="the verdict on an NVIDIA ontology-sql-eval run you "
                       "already made (schema-only control vs the ontology arm); runs nothing",
                       epilog="exit codes: 0 holds up, 1 got worse, 2 too close to call or "
                              "nothing to compare, 3 the input was refused")
    o.add_argument("run_dir", help="the run's output folder, usually runs or your --run-dir")
    o.add_argument("--baseline-arm", default="control",
                   help="the arm you have now: a folder under the run dir, or a rollout file")
    o.add_argument("--candidate-arm", default="treatment",
                   help="the arm to judge (treatment is the ontology arm; ontology also works)")
    o.add_argument("--price-in", type=float, help="USD per million input tokens")
    o.add_argument("--price-out", type=float, help="USD per million output tokens")
    o.add_argument("--price-cached", type=float,
                   help="USD per million cached input tokens (without it, cached input is "
                   "priced as fresh)")
    o.add_argument("--segment-by", default="auto",
                   choices=("auto", "difficulty", "db_id", "dataset", "none"),
                   help="the row field to read each segment on (auto: difficulty, else db_id)")
    o.add_argument("--critical", action="append", metavar="SEGMENT",
                   help="a segment that is a release criterion (repeatable)")
    o.add_argument("--candidates", type=int, default=1,
                   help="how many setups were tried on these questions")
    o.add_argument("--json", action="store_true", help="print the whole verdict as JSON")
    for p in (r, c):
        p.add_argument("--max-drop", type=float, metavar="POINTS",
                       help="the largest pass-rate drop your team accepts, in points (0 to 20; "
                            "5 means the candidate may pass up to 5 points fewer cases). "
                            "Default: the candidate keeps 97%% of the baseline's pass rate. The "
                            "bar used is printed and written into the receipt")
        p.add_argument("--rules", metavar="RULES.json",
                       help="release rules set before the comparison: a rule the candidate "
                            "breaks where the baseline did not blocks the ship whatever the "
                            "score (see the README)")
    for p in (r, c, h, o):
        p.add_argument("--receipt", metavar="OUT.json",
                       help="also write the verdict as an UNSIGNED receipt (in-toto Statement in "
                            "a DSSE envelope, assuranceLevel self-run)")
    sk = sub.add_parser("skill", help="instructions for an agent that runs a company (free, offline)",
                        epilog="exit codes: 0 printed or written, 2 the folder could not be written")
    sk.add_argument("page", nargs="?", choices=["on-this-machine", "our-margin-page", "tester", "with-an-account"])
    sk.add_argument("--write", metavar="FOLDER",
                    help="write SKILL.md and its reference files here instead of printing SKILL.md, "
                         "replacing older copies (Claude Code: .claude/skills/margin)")
    vf = sub.add_parser("verify", help="check the signature on a verdict receipt and print the "
                        "statement inside")
    vf.add_argument("file", help="the receipt (a DSSE envelope, or a saved Margin response)")
    key = vf.add_mutually_exclusive_group()
    key.add_argument("--key", help="the issuer's Ed25519 public key, base64")
    key.add_argument("--key-url", help="an https URL publishing it as JSON {public_key}")
    for p in (st, sg, f, u, j, r):
        p.add_argument("--json", action="store_true", help="print the JSON report on a terminal too; "
                       "a program reading stdout gets it either way")
    a = ap.parse_args(argv)
    if a.cmd is None:
        print(start.BEGIN, file=sys.stderr)
        return 2
    refused = 3 if a.cmd in VERDICT_COMMANDS else 2
    for path in (getattr(a, "cases_out", None), getattr(a, "receipt", None)):
        if not path:
            continue
        there = pathlib.Path(path)   # an existing file (or /dev/null) by itself, else its folder
        if there.is_dir() or not os.access(there if there.exists() else there.parent, os.W_OK):
            print(f"{a.cmd}: cannot write {path} (is there a folder {there.parent}?); nothing "
                  "was run", file=sys.stderr)
            return refused
    try:
        return {"start": _start, "skill": _skill, "suggest": _suggest, "retiring": retiring.main, "forecast": forecast.main, "strategy": strategy.main, "propose": propose.main, "facts": facts.main, "feedback": feedback.main, "rework": rework.main, "changes": changes.main, "tasks": tasks.main, "fit": _fit, "audit": _audit, "replay": _replay,
                "draft-tool-cases": _draft_tool_cases,
                "check": _check, "judge": _judge, "noise": _noise, "trend": _trend, "leak": leak.main, "runs": runs_cli.runs, "corrections": runs_cli.corrections_, "accepted": accepted.main, "more": more_mod.main, "controls": _controls, "break": mistakes_cli.break_, "job": mistakes_cli.job_, "nokey": _nokey, "hurdle": _hurdle,
                "ontology-sql": _ontology_sql, "verify": _verify}[a.cmd](a)
    except SystemExit as exc:
        # A verdict command that refuses its input (a missing metric, duplicate case ids, a bad
        # flag pair) judged nothing: 3, never 1, which CI reads as got worse. The commands that
        # give no verdict say 2.
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            exc.code = refused
        raise
    except (OSError, UnicodeDecodeError) as exc:
        # A mistyped file name judged nothing. A traceback here exited 1: got worse, to CI.
        # Anything else (a closed pipe while the verdict prints) is only named.
        why = f"no file at {exc.filename}" if isinstance(exc, FileNotFoundError) else exc
        print(f"{a.cmd}: {why}", file=sys.stderr)
        return refused
    except (TypeError, KeyError, AttributeError, IndexError, ValueError) as exc:
        # A file that is not JSON, rows nothing can match, or a file shaped wrongly enough to break a reader (a list where a name belongs) judged
        # nothing either. Without this a traceback exited 1, which CI reads as got worse.
        if a.cmd not in VERDICT_COMMANDS and not isinstance(exc, ValueError):
            raise
        print(f"{a.cmd}: could not read the input ({type(exc).__name__}: {exc}); nothing "
              "was judged", file=sys.stderr)
        return refused


if __name__ == "__main__":
    sys.exit(main())
