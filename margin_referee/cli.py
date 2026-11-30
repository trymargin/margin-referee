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
estimate over the cap or the key's balance. Exit codes for ``replay``: 0 holds up (and costs no
more), 1 got worse, too close to call, or holds up at a higher cost, 2 no case can be
graded, 3 refused before spend.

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

from margin_referee import cases as cases_mod
from margin_referee import endpoints, replay, stats


def _write_receipt(a, v: dict, baseline: str, candidate: str, cases_digest=None,
                   path=None) -> None:
    """``--receipt``: this verdict as an UNSIGNED receipt. Nobody signed it and it says so."""
    path = path or getattr(a, "receipt", None)
    if not path:
        return
    from datetime import datetime, timezone
    from margin_referee import receipt
    st = receipt.statement(v, baseline=baseline, candidate=candidate, issuer="self",
                           assurance_level="self-run", cases_digest=cases_digest,
                           created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    pathlib.Path(path).write_text(json.dumps(receipt.envelope(st), indent=1) + "\n")
    print(f"wrote an UNSIGNED receipt to {path} (self-run: your own claim, signed by "
          "nobody)", file=sys.stderr)


class _Usage(Exception):
    """``verify`` could not check anything: no key, or the key could not be fetched."""


def _verify(a) -> int:
    """0 when the signature verifies, 1 when it does not (or there is none), 2 when it cannot
    be checked."""
    from margin_referee import receipt
    try:
        doc = json.loads(pathlib.Path(a.file).read_text())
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


def _fit_plain(out: dict) -> str:
    """The one line a person reads first, the way the verdict commands have one: the lead, then
    the first blocker in plain words."""
    first = next((x["says"] for x in out["lines"] if x["kind"] == "blocker"), "")
    return f"{out['lead']}" + (f": {first}" if first else "") + (
        "" if out["blockers"] else f" ({out['graded']} cases, ready to replay)")


def _fit(a) -> int:
    """The old size fields, unchanged, plus the check-up: what, if anything, blocks a verdict on
    this suite. 0 when nothing blocks, 2 when something does (a suite too small included)."""
    from margin_referee import checkup
    path = pathlib.Path(a.file)
    if not path.is_file():
        print(f"fit needs a cases file (JSONL), and {a.file!r} is not one", file=sys.stderr)
        return 2
    text = path.read_text()
    parsed = cases_mod.parse(text)
    n = len(parsed.cases)
    need = stats.smallest_suite(a.baseline_rate, candidates=a.candidates)
    out = {"graded": n, "ungraded": len(parsed.ungraded), "needed": need,
           "ready": n >= need,
           "losses_absorbed": stats.losses_absorbed(n, a.baseline_rate, a.candidates),
           "ungraded_examples": parsed.ungraded[:5]}
    read = dict(scorer=a.scorer, threshold=a.threshold, run_suffix=a.run_suffix)
    if a.results:
        # the case file is the manifest: every row in it was meant to run
        expected = [c.id for c in parsed.cases] + [u[0] for u in parsed.ungraded]
        results = [r for f in a.results
                   for r in checkup.read_results(pathlib.Path(f).read_text(), **read)]
    else:
        expected, results = None, checkup.read_results(text, **read)
    out.update(checkup.checkup(parsed.cases, results, expected=expected,
                               baseline_rate=a.baseline_rate, candidates=a.candidates,
                               baseline_model=a.baseline_model, critical=tuple(a.critical or ())))
    if not parsed.cases and out["results"]:
        out["note"] = ("no row in this file has an input, so graded, needed and ready describe a "
                       "replay of it, which cannot run; for these scores read lead and lines")
    if a.clause:  # a line of its own: it never blocks, and without --clause nothing changes
        out["lines"].append(checkup.clause_gap(
            pathlib.Path(a.clause).read_text(), checkup.label_words(parsed.cases),
            f"the {n} cases' ids, segments, groups and tags"))
    print(json.dumps(out, indent=1))
    print(_fit_plain(out), file=sys.stderr)
    return 2 if out["blockers"] else 0


def _audit(a) -> int:
    """Review the case set itself: what a reviewer would say the cases do not cover. Free.
    0 nothing found, 1 issues found, 2 a file could not be read."""
    from margin_referee import audit, checkup
    try:
        text = pathlib.Path(a.file).read_text()
        read = dict(scorer=a.scorer, threshold=a.threshold, run_suffix=a.run_suffix)
        results = ([r for f in a.results
                    for r in checkup.read_results(pathlib.Path(f).read_text(), **read)]
                   if a.results else checkup.read_results(text, **read))
        clause = pathlib.Path(a.clause).read_text() if a.clause else None
    except (OSError, UnicodeDecodeError) as e:
        print(f"audit could not read a file: {e}", file=sys.stderr)
        return 2
    parsed = cases_mod.parse(text)
    if not parsed.cases and not results:
        print(f"audit found no cases or results in {a.file!r}", file=sys.stderr)
        return 2
    v = audit.audit(parsed.cases, results, clause=clause, candidates=a.candidates)
    print(json.dumps(v, indent=1))
    print(audit.plain(v), file=sys.stderr)
    return 1 if v["issues"] else 0


def _endpoint(raw, model: str):
    if raw:
        return endpoints.parse(json.loads(raw))
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("set OPENROUTER_API_KEY, or pass an endpoint for a model in your account")
    return endpoints.parse({"kind": "openrouter", "model": model, "api_key": key})


def _rules(a):
    """``--rules``: read and checked before any result is read or any call is made."""
    if not getattr(a, "rules", None):
        return None
    from margin_referee import rules
    try:
        return rules.read(a.rules)
    except (rules.RulesError, OSError) as exc:
        raise SystemExit(f"--rules: {exc}")


# The site's three answers. The JSON keeps ``decision`` (scripts read it); ``answer`` and the
# stderr line say it the way a person reads it (a prospect walkthrough, 2026-11-28, had to map
# ship/do_not_ship/not_enough_evidence to holds up/got worse/too close to call by hand).
ANSWER = {"ship": "holds up", "ship_if_worth_the_cost": "holds up, at a higher cost per case",
          "do_not_ship": "got worse", "not_enough_evidence": "too close to call"}


def _plain(v: dict) -> str:
    """One line a person reads first: the answer, why, the counts, the spend, the losses."""
    line = f"{ANSWER.get(v.get('decision'), v.get('decision')).upper()}: {v.get('why', '')}"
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
    print(json.dumps(v, indent=1))
    print(f"{v['verdict'].upper()}: {v['why']}", file=sys.stderr)
    return 0 if v["comparable_across_graders"] else 1 if v["moves"] else 2


def _replay(a) -> int:
    a.rules_obj = _rules(a)
    text = pathlib.Path(a.file).read_text()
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
            tools = cases_mod.tools_from(json.loads(pathlib.Path(a.candidate_tools).read_text()))
        except ValueError as exc:
            raise SystemExit(f"--candidate-tools: {exc}")
        change += "+tools:" + hashlib.sha256(
            json.dumps(tools, sort_keys=True).encode()).hexdigest()[:10]
    if not a.models:
        code, v = _replay_one(a, parsed, _endpoint(a.baseline_endpoint, a.baseline),
                              _endpoint(a.candidate_endpoint, a.candidate), change, tools,
                              a.cap, 0, a.receipt, a.cases_out)
        print(json.dumps(v, indent=1))
        print(_plain(v), file=sys.stderr)
        return code
    models = list(dict.fromkeys(m.strip() for m in a.models.split(",") if m.strip()))
    if not models or not change:
        raise SystemExit("--models runs one change on each caller model: name the models and "
                         "pass --candidate-tools or --candidate-system")
    if a.baseline or a.candidate or a.baseline_endpoint or a.candidate_endpoint:
        raise SystemExit("--models names both sides (each model, before and after the change): "
                         "drop --baseline, --candidate and the endpoint options")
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
        verdicts.append({"model": m, **v})
        # The question here is "can this change ship to callers on this model", so the gate's
        # own decision answers it. ``promoted`` also asks for a lower cost, which a tool or
        # prompt change on the same model does not have.
        codes.append(3 if code == 3 else 0 if v["decision"] == "ship" else 1)
        print(f"{m}: {ANSWER.get(v['decision'], v['decision'])}", file=sys.stderr)
    ok = [m for m, c in zip(models, codes) if c == 0]
    summary = (f"{len(ok)} of {len(models)} caller models: holds up"
               + ("" if len(ok) == len(models) else
                  "; not: " + ", ".join(m for m in models if m not in ok))
               + f". Each verdict is held to all {len(models)} models tried in this run, plus "
                 "any other change already tried against that model on these cases")
    print(json.dumps({"verdicts": verdicts, "summary": summary}, indent=1))
    print(summary, file=sys.stderr)
    # one model that says no decides it; a refusal outranks a ship
    return 1 if 1 in codes else max(codes)


def _replay_one(a, parsed, base, cand, change: str, tools, cap: float, others: int,
                receipt_path, cases_out=None) -> tuple:
    """One baseline against one candidate: ``(exit code, verdict)``. ``others`` is how many
    other caller models the same change is being tried on in this command. The local ledger
    counts candidates per baseline, so it cannot see them; they are added to the candidates
    tried, which raises the bar and never lowers it."""
    prompt, label = a.candidate_system, cand.label + change
    tried = replay.record_and_count(parsed.cases, base.label, label, record=False) + others
    floor = stats.gate_floor(tried)
    if a.anyway or not cases_mod.size_refusal(len(parsed.cases), floor,
                                              cases_mod.units(parsed.cases), tried):
        # counted before the run: an early stop is corrected for every candidate tried
        replay.record_and_count(parsed.cases, base.label, label)
    base_chat, cand_chat = endpoints.chat_for(base), endpoints.chat_for(cand)
    res = cases_mod.checked_run(
        lambda cs, **kw: replay.run(cs, base_chat, cand_chat, candidate_system=prompt,
                                    repeats=a.repeats, early_stop=not a.no_early_stop,
                                    candidates=tried, candidate_tools=tools,
                                    rules=a.rules_obj, **kw),
        parsed.cases, cap_usd=cap, floor=floor, anyway=a.anyway, max_tokens=a.max_tokens,
        candidates=tried,
        balance=lambda: endpoints.credit_left(base, cand))
    v = replay.verdict(res, tried, {c.id: c.segment for c in parsed.cases},
                       tuple(a.critical or ()), {c.id: c.weight for c in parsed.cases},
                       {c.id: c.group for c in parsed.cases if c.group}, rules=a.rules_obj)
    v.update(answer=ANSWER.get(v["decision"], v["decision"]))
    v.update(baseline=base.label, candidate=label, ungraded=len(parsed.ungraded),
             baseline_endpoint=endpoints.describe(base),
             candidate_endpoint=endpoints.describe(cand))
    if res.refused:  # the reason first; no receipt, because nothing was judged
        print(f"refused before spend: {res.refused}", file=sys.stderr)
        return 3, v
    if cases_out:
        pathlib.Path(cases_out).write_text("".join(
            json.dumps(r) + "\n" for r in replay.case_rows(res, parsed.cases, base.label, label)))
        print(f"wrote {len(res.records)} per-case result(s) to {cases_out}", file=sys.stderr)
    _write_receipt(a, v, base.label, label, hashlib.sha256(
        " ".join(sorted(replay.case_fps(parsed.cases))).encode()).hexdigest()[:16],
        path=receipt_path)
    return (0 if v["promoted"] else 1), v


def _draft_tool_cases(a) -> int:
    """Write the drafted cases and the review file; 0 when the gradable drafts reach the gate's
    floor, 2 when they do not yet."""
    from margin_referee import draft
    try:
        tools = cases_mod.tools_from(json.loads(pathlib.Path(a.tools).read_text()))
    except ValueError as exc:
        raise SystemExit(f"--tools: {exc}")
    if not tools:
        raise SystemExit("--tools is empty: a tool-call case needs the tools callers are offered")
    d = draft.draft(tools, pathlib.Path(a.file).read_text())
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


def _check(a) -> int:
    from margin_referee import experiments, inspect_log, langsmith, mlflow_eval
    kw = dict(threshold=a.threshold, candidates=a.candidates, critical=tuple(a.critical or ()),
              rules=_rules(a),  # before either experiment is read
              judge_false_pass_rate=a.judge_false_pass_rate)
    if a.source in ("inspect", "mlflow"):
        mod = inspect_log if a.source == "inspect" else mlflow_eval
        try:
            sides = [mod.load(x) for x in (a.baseline, a.candidate)]
        except ValueError as exc:
            raise SystemExit(f"{a.source}: {exc}")
        v = mod.compare(*sides, scorer=a.scorer, **kw)
    elif a.source == "langsmith" or "ls:" in (a.baseline[:3], a.candidate[:3]):
        v = langsmith.compare(langsmith.load(a.baseline), langsmith.load(a.candidate),
                              key=a.scorer, **kw)
    else:
        # one replay --cases-out file may be both arguments: each side reads its own rows
        v = experiments.compare(replay.side_events(experiments.load(a.baseline), "baseline"),
                                replay.side_events(experiments.load(a.candidate), "candidate"),
                                scorer=a.scorer, **kw)
    v.update(baseline=a.baseline, candidate=a.candidate,
             answer=ANSWER.get(v["decision"], v["decision"]))
    print(json.dumps(v, indent=1))
    print(_plain(v), file=sys.stderr)
    _write_receipt(a, v, a.baseline, a.candidate)
    return 0 if v["promoted"] else 1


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


def _noise(a) -> int:
    """0 with a report, 2 when there is nothing to compare (one run, no split asked for)."""
    from margin_referee import checkup, inspect_log, mlflow_eval, noise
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
            runs.update(noise.from_results(checkup.read_results(
                replay.only_side(pathlib.Path(f).read_text(), a.side),
                scorer=a.scorer, threshold=a.threshold,
                run_suffix=a.run_suffix), f))
    try:
        if a.split_seed is not None:
            if len(runs) != 1:
                raise SystemExit("--split-seed splits ONE run; these files hold "
                                 f"{len(runs)} runs, so compare them as they are")
            r = noise.split(next(iter(runs.values())), a.split_seed, a.splits, a.points)
        else:
            r = noise.report(runs, a.points)
    except noise.NeedsSecondRun as exc:
        print(json.dumps({"error": str(exc), "runs": list(runs)}, indent=1))
        return 2
    if a.json:
        print(json.dumps(r, indent=1))
    elif r["mode"] == "split":
        print(r["summary"])
    else:
        print("\n".join([r["summary"], *(_noise_line(p) for p in r["pairs"])]))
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
    return 0 if v["promoted"] else 1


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
              + (", worse" if s["worse"] else "") for s in v["segments"])]))
    _write_receipt(a, v, a.baseline_arm, a.candidate_arm)
    return 0 if v["promoted"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="margin-referee", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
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
                       epilog="exit codes: 0 holds up (and costs no more), 1 got worse, too close "
                              "to call or holds up at a higher cost, 2 no case can be "
                              "graded, 3 refused before spend (too few cases, a smoke case "
                              "that errors, or an estimate over the cap or the key's balance)")
    r.add_argument("file")
    r.add_argument("--baseline", default="")
    r.add_argument("--candidate", default="")
    r.add_argument("--cap", type=float, required=True, help="the most this replay may spend, USD")
    r.add_argument("--cases-out", metavar="FILE",
                   help="write every case, side and run (id, segment, passed, cost, model) as "
                        "JSONL; `noise` and `check` read it as it is (with --models, one file "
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
                       "ls:<experiment id or name>; Inspect logs; MLflow results tables); runs "
                       "nothing, spends nothing")
    c.add_argument("baseline", help="the current model's experiment")
    c.add_argument("candidate", help="the candidate's experiment")
    c.add_argument("--scorer", "--key", required=True, dest="scorer",
                   help="the score (LangSmith: the feedback key) that decides pass or fail")
    c.add_argument("--threshold", type=float, default=1.0, help="a pass is a score >= this")
    c.add_argument("--source", choices=("braintrust", "langsmith", "inspect", "mlflow"),
                   default="braintrust",
                   help="what an exported FILE holds (ls: and bt: say so themselves): inspect "
                        "is an Inspect .eval or .json log; mlflow is a results table "
                        "(mlflow.genai.evaluate result_df or search_traces as JSON, or "
                        "mlflow.evaluate's eval_results_table.json)")
    c.add_argument("--candidates", type=int, default=1,
                   help="how many models were tried on these cases (Loop often tries several)")
    c.add_argument("--critical", action="append", metavar="SEGMENT",
                   help="a segment that is a release criterion (repeatable)")
    c.add_argument("--judge-false-pass-rate", type=float, default=0.0, metavar="RATE",
                   help="the share of failing outputs your judge passes, measured against human "
                        "labels (fit's judge agreement line); the bar is then held on true pass "
                        "rates")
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
    n.add_argument("--splits", type=int, default=20, help="how many halvings (default 20)")
    n.add_argument("--json", action="store_true", help="print the whole report as JSON")
    h = sub.add_parser("hurdle", help="the verdict on a Hurdle suite you already ran "
                       "(baseline vs a condition, or one model vs another); runs nothing")
    h.add_argument("root", help="Hurdle's result store, usually .hurdle")
    h.add_argument("--compare", choices=("condition", "model"), required=True)
    h.add_argument("--baseline", required=True, help="the condition id or model you have now")
    h.add_argument("--candidate", required=True, help="the condition id or model to test")
    h.add_argument("--candidates", type=int, default=1,
                   help="how many conditions or models were tried on these tasks")
    o = sub.add_parser("ontology-sql", help="the verdict on an NVIDIA ontology-sql-eval run you "
                       "already made (schema-only control vs the ontology arm); runs nothing")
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
        p.add_argument("--rules", metavar="RULES.json",
                       help="release rules set before the comparison: a rule the candidate "
                            "breaks where the baseline did not blocks the ship whatever the "
                            "score (see the README)")
    for p in (r, c, h, o):
        p.add_argument("--receipt", metavar="OUT.json",
                       help="also write the verdict as an UNSIGNED receipt (in-toto Statement in "
                            "a DSSE envelope, assuranceLevel self-run)")
    vf = sub.add_parser("verify", help="check the signature on a verdict receipt and print the "
                        "statement inside")
    vf.add_argument("file", help="the receipt (a DSSE envelope, or a saved Margin response)")
    key = vf.add_mutually_exclusive_group()
    key.add_argument("--key", help="the issuer's Ed25519 public key, base64")
    key.add_argument("--key-url", help="an https URL publishing it as JSON {public_key}")
    a = ap.parse_args(argv)
    return {"fit": _fit, "audit": _audit, "replay": _replay,
            "draft-tool-cases": _draft_tool_cases,
            "check": _check, "judge": _judge, "noise": _noise, "hurdle": _hurdle,
            "ontology-sql": _ontology_sql, "verify": _verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
