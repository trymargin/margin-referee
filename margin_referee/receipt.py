"""A verdict as a receipt: an in-toto Statement v1 in a DSSE envelope.

    margin-referee replay cases.jsonl ... --receipt receipt.json   # your own verdict, UNSIGNED
    margin-referee verify receipt.json --key <base64 Ed25519 public key>

A receipt you write yourself is unsigned and says ``assuranceLevel: self-run``: it is your own
claim in a format others can read. A receipt Margin issues is signed with Ed25519; ``verify``
checks that signature against a public key you supply. A valid signature shows who issued the
record and that it was not edited since. It is not a certification, and it does not show that the
grader is fit for purpose, that the cases cover production, or what a person decided to ship.

Building and writing a receipt needs only the standard library. Verifying a signature needs the
``cryptography`` package (``pip install 'margin-referee[verify]'``).
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
from typing import Optional

from margin_referee import __version__
from margin_referee.stats import PARITY_THRESHOLD

STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PREDICATE_TYPE = "https://trymargin.io/verdict-receipt/v1"
PAYLOAD_TYPE = "application/vnd.in-toto+json"
#: The bar the verdict was judged against: the candidate holds 97% of the baseline's pass rate.
PARITY_BAR = PARITY_THRESHOLD
NON_CLAIMS = (
    "This receipt does not prove the grader is fit for purpose: a pass means the check attached to "
    "the case passed, not that a person would accept the work.",
    "It does not prove the suite covers the situations the change will meet in production.",
    "It does not record or replace the human decision to ship.",
    "It is not a certification or an attestation of compliance.",
)

#: Who ran the check, who paid, who chose what it was judged on and who saw it first, for each
#: assurance level. It is the same for every receipt of that level, so it is said here once and
#: signed, not left for the reader to ask.
_TEAM = "the team being checked"
_SHARED = ("nobody can tell from this receipt whether the team ran other checks and did not share "
           "them: the number of tries counts only what this tool saw")
_MARGIN_PAID = (f"not recorded for this check. When it is paid for, {_TEAM} pays Margin, at a price "
                "set before the answer is known; when it is free, nobody pays Margin")
_MARGIN_CASES = (f"not recorded for this check: {_TEAM} may have brought them, or Margin may have "
                 "built or drafted some of them")
_SAW = (f"Margin and {_TEAM}. The team cannot edit a signed receipt, but it can choose not to "
        "share one")
INDEPENDENCE = {
    "self-run": {"ranBy": _TEAM, "paidBy": f"nobody: {_TEAM} ran the open-source tool itself",
                 "casesAndGraderFrom": f"not recorded: {_TEAM} ran the tool, which does not "
                                       "ask who wrote them",
                 "sawTheResultFirst": _TEAM,
                 "notKnown": f"{_SHARED}; nothing here was checked by anyone else"},
    "run-by-margin": {"ranBy": "Margin", "paidBy": _MARGIN_PAID,
                      "casesAndGraderFrom": _MARGIN_CASES, "sawTheResultFirst": _SAW,
                      "notKnown": _SHARED},
    "scored-by-customer": {"ranBy": f"{_TEAM}; Margin judged the results it was given",
                           "paidBy": _MARGIN_PAID, "casesAndGraderFrom": _MARGIN_CASES,
                           "sawTheResultFirst": _SAW,
                           "notKnown": f"{_SHARED}; Margin did not see the runs happen"},
}


#: One run per side: the bound counts case-to-case variation only, and the receipt says so in
#: words, not only by the absence of ``rerunVariance`` (owner 2026-11-29: say the limit plainly,
#: and remove it where the data allows, which RERUN_NON_CLAIM below does).
CASE_ONLY_NON_CLAIM = (
    "Its 95% bound counts case-to-case variation only. It leaves out variation from re-running "
    "the grader, judge, rubric or harness, which does not shrink with more cases. Running "
    "each side two or more times (--repeats) measures it and includes it.")

#: Added when the verdict's bound includes re-run variance.
RERUN_NON_CLAIM = (
    "The bound includes the variance between re-runs of each side, measured from the runs "
    "given. It does not cover variation the runs did not show: a grader, rubric or harness "
    "that was the same in every run.")


class ReceiptError(ValueError):
    """The receipt cannot be read or does not verify."""


class MissingDependency(ReceiptError):
    """``cryptography`` is not installed, so no signature can be checked."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def release_rules(v: dict) -> Optional[dict]:
    """The release rules the verdict was judged under, by hash; None when it had none."""
    r = v.get("rules")
    if not isinstance(r, dict):
        return None
    return {"sha256": r.get("sha256"), "declared": r.get("declared") or [],
            "vetoedBy": r.get("vetoed_by") or [], "unchecked": r.get("unchecked")}


def scoring(v: dict) -> Optional[dict]:
    """Both halves of the bill: what the models cost, and what grading them cost.

    Present only when the verdict carries it, so a receipt written before this field existed
    still reads. A number that was not recorded stays null: a reader must be able to tell
    "grading cost nothing" from "grading spend was not measured" (build list item 7)."""
    s = v.get("scoring")
    if not isinstance(s, dict):
        return None
    by = s.get("graded_by") or {}
    return {"graded": s.get("graded"),
            "gradedBy": {"codeCheck": by.get("code_check"),
                         "modelJudge": by.get("model_judge")},
            "samplingRate": s.get("sampling_rate"),
            "applicationSpendUsd": s.get("application_spend_usd"),
            "scorerSpendUsd": s.get("scorer_spend_usd"),
            "scorerShare": s.get("scorer_share"),
            "says": s.get("summary")}


def flagged(v: dict) -> dict:
    """The verdict each way the runs the team flagged can be counted."""
    f = v["flagged"]
    return {"runs": f["runs"], "asScored": f["as_scored"], "countedAsFailed":
            f["counted_as_failed"], "leftOut": f["left_out"], "agree": f["agree"]}


def adjustments(v: dict) -> dict:
    """``{side: [changes]}`` for each side whose requests differ from the usual ones."""
    ends = {s: v.get(f"{s}_endpoint") for s in ("baseline", "candidate")}
    return {s: list(e["adjusted"]) for s, e in ends.items()
            if isinstance(e, dict) and e.get("adjusted")}


#: Who can have supplied the cases or the grader (``supplied`` on a verdict).
SUPPLIERS = {"team": _TEAM, "margin": "Margin", "both": f"Margin and {_TEAM}"}


def clean_supplied(said) -> dict:
    """``said`` checked: who wrote the cases and the grader. ``{}`` when not said; ``ValueError``
    when it names anything else."""
    if said is None:
        return {}
    if not isinstance(said, dict) or not said or set(said) - {"cases", "grader"} or not all(
            isinstance(x, str) and x in SUPPLIERS for x in said.values()):
        raise ValueError("supplied names who wrote the cases and the grader: "
                         "{\"cases\": ..., \"grader\": ...}, each team, margin or both")
    return dict(said)


def supplied(v: dict) -> Optional[str]:
    """Who wrote the cases and the grader, when whoever ran the check said so; else None."""
    try:
        said = clean_supplied(v.get("supplied"))
    except ValueError:  # a hand-made file: nothing readable was stated
        return None
    who = {k: SUPPLIERS[x] for k, x in said.items()}
    if not who:
        return None
    text = "stated by whoever ran the check, not verified: " + "; ".join(
        f"the {k} came from {who[k]}" if k in who else f"who supplied the {k} is not recorded"
        for k in ("cases", "grader"))
    margin = [k for k in ("cases", "grader") if said.get(k) in ("margin", "both")]
    return text + (". Margin supplied part or all of the test this verdict rests on" if margin else "")


def _independence(v: dict, level: str) -> Optional[dict]:
    base, said = INDEPENDENCE.get(level), supplied(v)
    return {**base, "casesAndGraderFrom": said} if base and said else base


def file_names(baseline: str, candidate: str) -> list:
    """The two inputs of a comparison, fit to send: a results file or folder by its own name,
    because a full path carries the user's name and folders into a receipt made for somebody
    else. What is not on this disk (``bt:<id>``) stays. One name twice is told apart by side."""
    short = [_input_name(baseline), _input_name(candidate)]
    if short[0] == short[1] and baseline != candidate:
        short = [f"{short[0]} (baseline)", f"{short[1]} (candidate)"]
    return short


def _input_name(name: str) -> str:
    # the whole string first: a file's own name may hold a "#"; then "results.json#provider"
    head, _, provider = name.rpartition("#")
    if pathlib.Path(name).exists():
        return pathlib.Path(name).resolve().name if name.endswith(("/", ".")) else pathlib.Path(name).name
    return f"{pathlib.Path(head).name}#{provider}" if head and pathlib.Path(head).exists() else name


def statement(v: dict, *, baseline: str, candidate: str, issuer: str, assurance_level: str,
              created_at: str, verdict_id: Optional[str] = None,
              cases_digest: Optional[str] = None) -> dict:
    """The verdict ``v`` as an in-toto Statement. Every figure is read from ``v``; a figure the
    verdict does not carry is null, never a default."""
    gap = v.get("quality_gap") or {}
    rerun = v.get("rerun_variance")
    bill = scoring(v)
    adjusted = adjustments(v)
    rule = {
        "metric": "pass rate on the same cases, candidate against baseline",
        "bar": PARITY_BAR,
        "direction": "the candidate must hold at least the bar's share of the "
                     "baseline's pass rate, shown by a one-sided 95% bound; the bar "
                     "stays fixed and the confidence the bound is taken at rises with "
                     "each candidate tried (Bonferroni)",
    }
    drop = (v.get("bar") or {}).get("max_drop_points")
    if drop is not None:  # a bar the team set (--max-drop): a reader verifying this sees it
        rule.update(bar=None, maxDropPoints=drop, setBy="--max-drop",
                    direction=f"the candidate's pass rate may fall at most {drop:g} points below "
                              "the baseline's, shown by a one-sided 95% bound; this bar was set "
                              f"by the team, not the default ({PARITY_BAR:.0%} of the "
                              "baseline's pass rate); the confidence rises with each candidate "
                              "tried (Bonferroni)")
    return {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": "baseline", "digest": {"sha256": _sha256(baseline)}},
                    {"name": "candidate", "digest": {"sha256": _sha256(candidate)}}],
        "predicateType": PREDICATE_TYPE,
        "predicate": {
            "verdictId": verdict_id,
            "decision": v.get("decision"),
            "why": v.get("why"),
            "decisionRule": rule,
            "setups": {"baseline": baseline, "candidate": candidate},
            "paired": {
                "cases": v.get("cases"), "won": v.get("won"), "lost": v.get("lost"),
                "baselinePassed": v.get("baseline_passed"),
                "candidatePassed": v.get("candidate_passed"),
                # cases with no gradable answer: in neither count above, and why
                "unanswered": v.get("unanswered"),
                "unansweredReasons": v.get("unanswered_reasons") or [],
                "stopped": v.get("stopped") or None,
                "qualityGap": {"estimatePoints": gap.get("estimate_points"),
                               "worstCasePoints": gap.get("worst_case_points"),
                               "barAllowsPoints": gap.get("bar_allows_points")},
            },
            # MAR-2317: with declared groups the bound is taken over groups, not cases, and
            # ``paired.cases`` alone would let a reader assume the narrower case-level bound
            "boundBasis": v.get("basis"),
            "candidatesTried": v.get("candidates_tried"),
            "costPerCase": {"baseline": v.get("baseline_cost_per_case"),
                            "candidate": v.get("candidate_cost_per_case")},
            **({"scoring": bill} if bill else {}),
            "segments": v.get("segments") or [],
            "worseCases": v.get("worse_cases") or [],
            # Present only when some cases were marked as tuned on: ``paired`` may then leave them out.
            **({"tunedOn": {"cases": t["cases"], "changePoints": t["change_points"],
                            "neverSawCases": t["never_saw"]["cases"],
                            "decidedBy": t["decided_by"]}} if (t := v.get("tuned_on")) else {}),
            # Present only when a case was tried more than once: ``paired`` counts a case as passed
            # only when every try did, and cannot show a case that passes less often than before.
            **({"everyTry": {"baselinePassRate": t["baseline_pass_rate"],
                             "candidatePassRate": t["candidate_pass_rate"],
                             "casesPassingLessOften": t["fell"], "casesPassingMoreOften": t["rose"], "triesWithoutAnswer": t["without_an_answer"],
                             "decided": t["decided"]}} if (t := v.get("every_try")) else {}),
            "releaseRules": release_rules(v),
            "casesDigest": cases_digest,
            "refereeVersion": __version__,
            "independence": _independence(v, assurance_level),
            # Present only when the source could compare them (MAR-2442).
            **({"questions": {"onBothSides": q.get("on_both_sides"),
                              "compared": q.get("compared"), "changed": q.get("changed")}}
               if (q := v.get("questions")) else {}),
            **({"flaggedRuns": flagged(v)} if v.get("flagged") else {}),
            "issuer": issuer,
            "createdAt": created_at,
            "assuranceLevel": assurance_level,
            "nonClaims": list(NON_CLAIMS) + [RERUN_NON_CLAIM if rerun else CASE_ONLY_NON_CLAIM]
            + ([str(v["scope"])] if v.get("scope") and not v.get("scope_complete") else []),
            **({"rerunVariance": {"included": bool(rerun.get("included")),
                                  "runsPerSide": rerun.get("runs_per_side"),
                                  "sdPoints": rerun.get("sd_points")}} if rerun else {}),
            # Present only when a side's requests differ from the usual ones: the two sides may then
            # not have been sent the same settings, which a reader of the receipt has to know.
            **({"requestAdjustments": adjusted} if adjusted else {}),
            # Present only when a reply named a model other than the one asked for.
            **({"answeredByAnotherModel": v["answered_by_another_model"]}
               if v.get("answered_by_another_model") else {}),
            # Present only when the issuer meters the project and its cases left steps out
            # (MAR-2339): the verdict says nothing about these steps.
            **({"notCovered": {"steps": list(v["uncovered_steps"]),
                               "note": v.get("coverage_note")}}
               if v.get("uncovered_steps") else {}),
        },
    }


def payload_bytes(st: dict) -> bytes:
    return json.dumps(st, sort_keys=True, separators=(",", ":")).encode()


def pae(payload_type: str, payload: bytes) -> bytes:
    """DSSE pre-authentication encoding: what is actually signed."""
    t = payload_type.encode()
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def envelope(st: dict, signatures: tuple = ()) -> dict:
    """A DSSE envelope. With no ``signatures`` it is unsigned, and a reader can see that."""
    return {"payloadType": PAYLOAD_TYPE,
            "payload": base64.b64encode(payload_bytes(st)).decode(),
            "signatures": list(signatures)}


def _parts(doc) -> tuple[dict, bytes]:
    """The envelope and its payload bytes. Accepts the envelope, or a saved Margin response
    that carries it under ``receipt``."""
    env = doc.get("receipt", doc) if isinstance(doc, dict) else None
    if not isinstance(env, dict) or not isinstance(env.get("payload"), str):
        raise ReceiptError("not a receipt: expected a DSSE envelope with a payload")
    if env.get("payloadType") != PAYLOAD_TYPE:
        raise ReceiptError(f"payloadType is {env.get('payloadType')!r}, expected {PAYLOAD_TYPE}")
    try:
        return env, base64.b64decode(env["payload"], validate=True)
    except ValueError:
        raise ReceiptError("the payload is not base64") from None


def decode(doc) -> dict:
    """The statement inside, WITHOUT checking any signature."""
    try:
        return json.loads(_parts(doc)[1])
    except json.JSONDecodeError:
        raise ReceiptError("the payload is not JSON") from None


def is_signed(doc) -> bool:
    return bool(_parts(doc)[0].get("signatures"))


def verify(doc, public_key_b64: str) -> dict:
    """The statement, once one signature over it verifies against the Ed25519 public key.
    ``ReceiptError`` otherwise: unsigned, edited, or signed by another key."""
    env, payload = _parts(doc)
    sigs = env.get("signatures")
    if not isinstance(sigs, list) or not sigs:
        raise ReceiptError("unsigned: this receipt carries no signature")
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        raise MissingDependency("checking a signature needs the cryptography package: "
                                "pip install 'margin-referee[verify]'") from None
    try:
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key_b64, validate=True))
    except ValueError:
        raise ReceiptError("the key is not a base64 Ed25519 public key (32 bytes)") from None
    signed = pae(PAYLOAD_TYPE, payload)
    for s in sigs:
        try:
            key.verify(base64.b64decode(s["sig"], validate=True), signed)
        except (InvalidSignature, ValueError, KeyError, TypeError):
            continue
        return decode(env)
    raise ReceiptError("the signature does not match: the receipt was edited, or this is not "
                       "the key that signed it")


def _demo() -> None:
    st = statement({"decision": "ship", "cases": 120, "lost": 0, "won": 1}, baseline="a",
                   candidate="b", issuer="self", assurance_level="self-run",
                   created_at="2026-11-26T00:00:00+00:00")
    env = envelope(st)
    assert decode(env) == st and not is_signed(env)
    assert pae("t", b"xy") == b"DSSEv1 1 t 2 xy"
    try:
        verify(env, "")
        raise AssertionError("an unsigned receipt verified")
    except ReceiptError:
        pass


if __name__ == "__main__":
    _demo()
    print("ok")
