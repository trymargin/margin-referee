"""What scoring a verdict cost, next to what the models cost (build list item 7, 2026-12-01).

A verdict's bill has two halves: the calls the replay made to the models under test, and the calls
that graded the answers. The second half is usually invisible. A team running a model judge can
spend more on grading than on the change it is testing, and that share grows with the suite,
because every added case is judged again -- so a switch that looks cheap per case gets dearer the
more carefully it is checked.

This reports both halves and the sampling rate between them, from numbers the caller actually
has. ⛔ It never assumes a scorer was free, and it never guesses WHAT graded an answer: a source
that does not say whether its scores came from a code check or a model judge is reported as not
recorded. "$0.00" and "not measured" are different claims and only one is true.

⭐ The rule this makes visible (Braintrust cost docs, read 2026-12-01): a code check should grade
whatever a code check can grade, because it costs nothing per case and does not drift; a model
judge is for the open-ended answers a check cannot settle, and it earns its spend only once its
own false-pass rate is measured. The report says which grader produced the score, never that one
is more honest than the other.
"""
from __future__ import annotations

from typing import Optional

CODE_CHECK = "code_check"
MODEL_JUDGE = "model_judge"
#: The source does not record which grader produced its scores (an eval-platform export whose
#: asserts may be code or a model judge). Never reported as either.
UNKNOWN = "unknown"


def _usd(x: float) -> str:
    """Money as a reader expects it: cents, and four places when the amount is under a cent."""
    return f"${x:,.4f}" if 0 < x < 0.01 else f"${x:,.2f}"


def _share(part: float, whole: float) -> Optional[float]:
    return round(part / whole, 6) if whole > 0 else None


def report(graded: int, *, scored_by: str = CODE_CHECK, judged: Optional[int] = None,
           application_spend_usd: Optional[float] = None,
           scorer_spend_usd: Optional[float] = None) -> dict:
    """The scoring half of a verdict's bill.

    ``graded`` is how many answers were graded (both sides, on the cases that ran).
    ``scored_by`` says what graded them: ``code_check`` (the case's own check), ``model_judge``
    (an LLM scored them), or ``unknown`` when the source does not record which.
    ``judged`` is how many a model judge scored; with ``scored_by="model_judge"`` it defaults to
    every graded answer, which is what a judged source means unless it says otherwise.
    ``application_spend_usd`` and ``scorer_spend_usd`` are None when not recorded -- never
    substituted with 0.0, which would read as a measurement.
    """
    if scored_by not in (CODE_CHECK, MODEL_JUDGE, UNKNOWN):
        raise ValueError(f"scored_by must be {CODE_CHECK!r}, {MODEL_JUDGE!r} or {UNKNOWN!r}, "
                         f"got {scored_by!r}")
    graded = max(0, int(graded))
    app = None if application_spend_usd is None else round(float(application_spend_usd), 6)

    if scored_by == UNKNOWN:
        summary = ("the source does not record whether these answers were graded by a code check "
                   "or a model judge")
        summary += (", so no scoring share of the bill is claimed" if app is not None else
                    "; the models' own spend was not recorded either, so no share of the bill is "
                    "claimed")
        return _block(graded, {CODE_CHECK: None, MODEL_JUDGE: None}, None, app, None, None,
                      summary, "a source that names its grader (or a replay, which grades with "
                               "each case's own check) makes this number possible")

    if scored_by == CODE_CHECK:  # every grade came from a code check: scoring cost nothing
        summary = (f"every one of the {graded} graded answer(s) was graded by its case's own "
                   "code check, so scoring added $0.00")
        if app is None:
            summary += ("; the models' own spend was not recorded, so no share of the bill is "
                        "claimed")
            return _block(graded, {CODE_CHECK: graded, MODEL_JUDGE: 0}, 0.0, app, 0.0, None,
                          summary, "")
        summary += f" to the {_usd(app)} the models spent"
        return _block(graded, {CODE_CHECK: graded, MODEL_JUDGE: 0}, 0.0, app, 0.0, 0.0,
                      summary, "")

    judged = graded if judged is None else max(0, min(int(judged), graded))
    graded_by = {CODE_CHECK: graded - judged, MODEL_JUDGE: judged}
    rate = _share(judged, graded) if graded else None
    scored = (f"a model judge scored {judged} of the {graded} graded answer(s)"
              f"{f' ({rate:.1%} sampling rate)' if rate is not None else ''}")

    if not judged:  # a judged source that judged nothing is reported as such, not as free
        return _block(graded, graded_by, rate, app, None, None,
                      "no answer was scored by a model judge, so no scoring spend was incurred",
                      "")

    if scorer_spend_usd is None:
        return _block(graded, graded_by, rate, app, None, None,
                      f"{scored} and its spend was not recorded, so no share of the bill is "
                      "claimed",
                      "give the judge's own spend to have the scoring half of this bill counted")

    scorer = round(float(scorer_spend_usd), 6)
    total = None if app is None else round(app + scorer, 6)
    share = _share(scorer, total) if total else None
    summary = f"the model judge spent {_usd(scorer)}, {scored}"
    if total:
        summary += f": {share:.1%} of the {_usd(total)} this run cost"
        if app is not None and scorer > app:
            summary += (f". Grading cost more than the models did ({_usd(app)}), which is what a "
                        "suite checked entirely by a judge looks like")
    else:
        summary += "; the models' own spend was not recorded, so no share of the bill is claimed"
    return _block(graded, graded_by, rate, app, scorer, share, summary, "")


def _block(graded, graded_by, rate, app, scorer, share, summary, note) -> dict:
    return {"graded": graded, "graded_by": graded_by, "sampling_rate": rate,
            "application_spend_usd": app, "scorer_spend_usd": scorer, "scorer_share": share,
            "summary": summary, **({"note": note} if note else {})}


def code_only(graded: int, application_spend_usd: Optional[float] = None) -> dict:
    """The replay's common case, named: every grade came from a case's own code check."""
    return report(graded, scored_by=CODE_CHECK, application_spend_usd=application_spend_usd)
