"""The switch gate's statistics: a paired comparison with a best-of-N correction.

Ported from Margin's hosted product (``src/margin/autoroute.py`` and ``src/margin/fit_check.py``);
a test in the product repo runs both on the same inputs and fails if they ever disagree.

The question it answers: could the candidate be WORSE than the model you run today by more than
the bar allows (3% of your current pass rate), given the cases both ran? Cases both passed, or
both failed, say nothing about the gap; only the cases they disagree on do (McNemar). Two floors
keep a small panel from clearing on almost nothing: the half-width never falls below the
"rule of three" (3/n), and the panel must be at least as large as an all-passing absolute test
would need. Trying several candidates and keeping the best raises the bar (Bonferroni), because
the best of several looks better than it is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
from typing import Iterable, Optional, Sequence

#: The bar: the candidate must hold at least 97% of the current model's pass rate.
PARITY_THRESHOLD = 0.97
#: One-sided 95% normal quantile.
EVIDENCE_Z = 1.645
#: The 95% upper bound on a rate after observing ZERO events in n trials is ~3/n (the "rule of
#: three", -ln(0.05)/n = 2.996). The half-width never falls below it, so an all-agreeing panel
#: still has to be big to prove parity. Do not lower it to make a panel pass: it is what stands
#: between "the two never disagreed" and "the two are equivalent", which differ on a small sample.
_ZERO_EVENT_BOUND = 3.0
DEFAULT_BASELINE_RATE = 0.9
#: Half a case added to the upper bound's normal half-width, a continuity correction (MAR-2328).
#: Disagreements are whole cases and the normal curve is not: without it a candidate sitting
#: exactly at the bar shipped 5.4% to 5.8% of the time against a 95% current pass rate, over the
#: 5% the bound states (docs/research/METHOD_AUDIT_2026_11_28.md). It widens only the side a ship
#: is read from; the proven-worse side, already under 5%, is untouched, so no loss goes unproven.
#: An all-agreeing panel is held by the rule-of-three floor, so the size floors (100, 125, 147,
#: 163) do not move. Do not remove it to make a panel pass.
CONTINUITY = 0.5
#: The largest bar a team may set with ``max_drop`` (``--max-drop``), in pass-rate units: a
#: 20-point drop. Past it the comparison no longer asks "did quality hold".
MAX_DROP_LIMIT = 0.20


def bar_threshold(max_drop: Optional[float] = None) -> float:
    """The share-of-baseline threshold the size floors are read at. With no ``max_drop`` it is
    the default bar (0.97). With one it is ``1 - max_drop``: against a baseline that passes
    every case, where the floors are measured, a drop of ``max_drop`` and a share of
    ``1 - max_drop`` are the same bar."""
    return PARITY_THRESHOLD if max_drop is None else 1.0 - max_drop


def check_max_drop(max_drop: Optional[float]) -> None:
    """``ValueError`` unless ``max_drop`` is None or in (0, MAX_DROP_LIMIT]."""
    if max_drop is not None and not 0.0 < max_drop <= MAX_DROP_LIMIT:
        raise ValueError(f"max_drop must be in (0, {MAX_DROP_LIMIT}], got {max_drop}")


def family_z(candidates: int, base_z: float = EVIDENCE_Z) -> float:
    """The z that holds 95% confidence across ``candidates`` tried (Bonferroni)."""
    if candidates < 1:
        raise ValueError(f"candidates must be >= 1, got {candidates}")
    if candidates == 1:
        return base_z
    norm = NormalDist()
    return norm.inv_cdf(1.0 - (1.0 - norm.cdf(base_z)) / candidates)


def trials_needed(threshold: float = PARITY_THRESHOLD, z: float = EVIDENCE_Z) -> int:
    """Fewest all-passing trials whose Wilson lower bound clears ``threshold`` (88 at 0.97)."""
    if not 0.0 <= threshold < 1.0:
        raise ValueError(f"threshold must be in [0, 1), got {threshold}")
    return math.ceil(z * z * threshold / (1.0 - threshold))


@dataclass(frozen=True)
class Paired:
    """Two setups compared case by case. ``shortfall`` is how much worse the candidate is, in
    pass-rate points; ``upper`` its one-sided upper bound at the z used; ``margin`` what the bar
    allows in the same units. ``supported`` needs ``upper <= margin`` AND at least
    :func:`trials_needed` paired cases."""
    paired: int
    ties: int
    baseline_only: int
    candidate_only: int
    shortfall: float
    upper: float
    margin: float
    supported: bool
    #: Independent units the bound was taken over: ``paired`` when no case declares a group,
    #: else the number of groups (a case with no group is its own group).
    groups: int
    #: The one-sided lower bound on the shortfall: the reading most favourable to the candidate.
    #: Past ``margin`` the candidate is proven worse. It carries no continuity correction: the
    #: correction guards a ship, and a loss is held to the same bound it always was (MAR-2328).
    lower: float = 0.0

    @property
    def worse(self) -> bool:
        """Proven worse than the bar allows, even read in the candidate's favour."""
        return self.lower > self.margin


def exact_upper(lost: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial share: the p where
    P(X <= lost | n, p) = alpha, by bisection on the binomial cdf (stdlib only)."""
    def cdf(p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0 if lost < n else 1.0
        # the largest term first, then each smaller one from its neighbour
        term = math.exp(top + lost * math.log(p) + (n - lost) * math.log1p(-p))
        total, odds = term, (1.0 - p) / p
        for i in range(lost, 0, -1):
            term *= odds * i / (n - i + 1)
            total += term
            if term < total * 1e-17:  # p >= lost/n here, so the terms only shrink
                break
        return total
    top = math.lgamma(n + 1) - math.lgamma(lost + 1) - math.lgamma(n - lost + 1)
    lo, hi = lost / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > alpha else (lo, mid)
    return hi


def bound_from_counts(paired: int, baseline_passes: float, lost: int, won: int, *,
                      threshold: float = PARITY_THRESHOLD, z: float = EVIDENCE_Z,
                      groups: Optional[int] = None,
                      sum_sq: Optional[float] = None,
                      net: Optional[float] = None,
                      judge_false_pass: float = 0.0,
                      rerun_var: float = 0.0,
                      max_drop: Optional[float] = None,
                      exact: bool = True) -> Optional[Paired]:
    """The paired bound from the numbers it depends on: cases paired, the baseline's passes on
    them, cases the candidate lost (baseline better) and won (candidate better). None when nothing
    is paired: no evidence, no claim. Every caller with pairs, rows or bare counts ends here, so
    the arithmetic exists once.

    Clustering (MAR-2317). The half-width's variance term is the sum over independent units of
    the squared per-unit difference (baseline minus candidate). With one case per unit that is
    the discordant count, McNemar's term, which is what an ungrouped call uses. When cases come in
    declared groups (cases from one conversation, one player, one document), ``sum_sq`` is the sum
    over groups of the squared group SUM of differences and ``groups`` their number: the
    cluster-robust form of the same estimator, uncentred like the original. The two evidence
    floors count groups too: the rule-of-three floor is ``3/groups`` and ``supported`` needs
    ``groups >= trials_needed``. Singleton groups give exactly the ungrouped result.

    Graded scores (MAR-2325). ``net`` is the sum over cases of (baseline minus candidate). With
    0/1 scores it is ``lost - won`` and changes nothing; with a graded or repeat-averaged score it
    is the real gap, so a case one repeat lower weighs a third of a case, not a whole one. Counting
    a strict difference as a full loss made the shortfall a sign count against a margin in mean
    units: a candidate that broke one case in ten and gained a repeat on many more shipped while
    3.7% behind the baseline (docs/research/METHOD_AUDIT_2026_11_28.md).

    A noisy judge (MAR-2326). ``judge_false_pass`` is the share of truly failing outputs the
    grader passes, measured against human labels. A grader that errs the same way on both sides
    shrinks the observed gap by (1 - false pass - false fail) but the baseline's observed pass
    rate by less, so the bar, read on observed rates, lets a candidate that is really beyond it
    ship, and ever more surely as the suite grows (a judge erring 20% each way shipped a candidate
    3.75% behind 7.6% of the time at 4,000 cases, tending to 100%). On true rates the bar is
    ``gap <= (1 - threshold) * true rate``, which in observed units is ``(1 - threshold) *
    (observed baseline rate - judge_false_pass)``: that is the margin used. 0 for a check that
    cannot pass a wrong answer (an exact match, a tool-call check).

    Rerun variance. ``rerun_var`` is the variance of the gap estimate (in pass-rate units, so
    points squared / 10,000) that comes from re-running the system, not from which cases were
    drawn: :func:`rerun_variance` estimates it from repeated runs. The case term above is the
    variance of a mean over ``paired`` cases, so it shrinks as 1/paired; the rerun term does not
    (a judge, a rubric, a harness or a sampler that drifts between runs drifts the same way on
    every case, and a larger suite averages none of it away). The two are independent, so they
    add under the root: ``z * sqrt(var / paired**2 + rerun_var)``. 0 (the default) is exactly the
    case-only bound, to the last bit.

    A team's own bar (``max_drop``). None is the default bar: the candidate keeps ``threshold``
    of the baseline's pass rate. A number is the largest drop the team accepts, in pass-rate
    units (0.05 is 5 points), whatever the baseline's rate: ``margin`` is ``max_drop`` and the
    case floor is read at ``1 - max_drop``. It is not combined with ``judge_false_pass``: an
    absolute bar on true rates needs the judge's false-fail rate too, which is not measured."""
    if paired <= 0:
        return None
    check_max_drop(max_drop)
    if max_drop is not None:
        if judge_false_pass:
            raise ValueError("max_drop cannot be combined with judge_false_pass: an absolute "
                             "bar on true pass rates needs the judge's false-fail rate too")
        threshold = bar_threshold(max_drop)
    discordant = lost + won
    units = paired if groups is None else groups
    var = discordant if sum_sq is None else sum_sq
    shortfall = (lost - won if net is None else net) / paired
    root = z * (var ** 0.5)
    spread = root / paired  # the case term
    if rerun_var:
        spread = z * (var / (paired * paired) + rerun_var) ** 0.5
        root = spread * paired
    half = max((root + CONTINUITY) / paired, _ZERO_EVENT_BOUND / units)
    lower = shortfall - max(spread, _ZERO_EVENT_BOUND / units)
    if not 0.0 <= judge_false_pass < 1.0:
        raise ValueError(f"judge_false_pass must be in [0, 1), got {judge_false_pass}")
    margin = (max_drop if max_drop is not None else
              max(0.0, baseline_passes / paired - judge_false_pass) * (1.0 - threshold))
    upper = shortfall + half
    # With 0/1 scores, one case per unit and no rerun or judge term, the stricter of the normal and
    # the exact reading decides: the exact upper on the lost share, less the cases won. The normal
    # one can clear a bar the exact one does not: 1 lost of 150 (-2.67 against -3.12, bar -3.0) and
    # 10 lost of 525 (-2.99 against -3.21). MAR-2315 (owner, 2026-12-02) applied it below ten
    # differing cases; MAR-2391 (owner, 2026-12-22) at every count, because from ten up a candidate
    # exactly at the bar that only lost cases still shipped up to 8.3% of the time. Now about 5.5%
    # at worst (GATE_POWER_STUDY_2026_12_06.md in the product repo), when it also wins about 1%.
    # ``exact=False`` is the normal bound alone, kept only to re-read a verdict given under it.
    if (exact and lost > 0 and units == paired and not rerun_var
            and not judge_false_pass and float(lost).is_integer() and float(won).is_integer()
            and (net is None or net == lost - won)
            and (sum_sq is None or sum_sq == discordant)):
        alpha = NormalDist().cdf(-z)
        upper = max(upper, exact_upper(int(lost), paired, alpha) - won / paired)
    return Paired(paired, paired - discordant, lost, won, shortfall, upper, margin,
                  units >= trials_needed(threshold, z) and upper <= margin, units, lower)


def paired_bound(pairs: Iterable[tuple[float, float]], *, threshold: float = PARITY_THRESHOLD,
                 z: float = EVIDENCE_Z,
                 groups: Optional[Sequence[Optional[str]]] = None,
                 judge_false_pass: float = 0.0,
                 rerun_var: float = 0.0,
                 max_drop: Optional[float] = None) -> Optional[Paired]:
    """``pairs`` is one ``(baseline_score, candidate_score)`` per case, each in [0, 1]. None when
    there are no pairs: no evidence, no claim. ``groups`` is each pair's declared group, in the
    same order (None or "" for a case with no group, which is then a group of its own). A group
    is only ever what the case file or importer declared; it is never read out of a case id."""
    n = lost = won = 0
    baseline_passes = net = 0.0
    sums: dict = {}
    for i, (b, c) in enumerate(pairs):
        n += 1
        baseline_passes += b
        net += b - c
        lost += b > c
        won += c > b
        g = groups[i] if groups is not None else None
        key = ("group", g) if g else ("case", i)
        sums[key] = sums.get(key, 0.0) + (b - c)
    sum_sq = sum(v * v for v in sums.values())
    if groups is None or not any(groups):
        # 0/1 scores: net is lost - won and sum_sq the discordant count, McNemar's terms exactly
        return bound_from_counts(n, baseline_passes, lost, won, threshold=threshold, z=z,
                                 sum_sq=sum_sq, net=net, judge_false_pass=judge_false_pass,
                                 rerun_var=rerun_var, max_drop=max_drop)
    return bound_from_counts(n, baseline_passes, lost, won, threshold=threshold, z=z,
                             groups=len(sums), sum_sq=sum_sq, net=net,
                             judge_false_pass=judge_false_pass, rerun_var=rerun_var,
                             max_drop=max_drop)


def bound_over(cases: Iterable[tuple[str, float, float]], *, z: float = EVIDENCE_Z,
               group_of: Optional[dict] = None,
               threshold: float = PARITY_THRESHOLD,
               judge_false_pass: float = 0.0,
               rerun_var: float = 0.0,
               max_drop: Optional[float] = None) -> Optional[Paired]:
    """:func:`paired_bound` on ``(case id, baseline score, candidate score)`` triples, taken over
    the groups ``group_of`` declares (``{case id: group}``); a case it does not name is its own
    group, and with no groups at all this is exactly the ungrouped bound."""
    cases = list(cases)
    groups = [(group_of or {}).get(cid) or None for cid, _, _ in cases]
    return paired_bound([(b, c) for _, b, c in cases], threshold=threshold, z=z,
                        groups=groups if any(groups) else None,
                        judge_false_pass=judge_false_pass, rerun_var=rerun_var,
                        max_drop=max_drop)


def rerun_variance(runs: dict, case_ids: Iterable[str]) -> Optional[dict]:
    """The variance of the gap estimate that comes from re-running each side, from repeated runs
    on the same cases. ``runs`` is ``{case id: {side: [score of run 1, run 2, ...]}}``; None when
    no case in ``case_ids`` has two or more runs on both sides (one run shows no rerun spread).

    Derivation. The cases are the same in every run, so run j's pass rate on a side,
    ``p_j = mean over the cases of that run's score``, differs from run i's only through the
    re-run (judge, rubric, harness, sampling), never through which cases were drawn. Across
    ``k`` runs the sample variance ``s^2 = sum_j (p_j - mean p)^2 / (k - 1)`` is therefore an
    unbiased estimate of the variance of ONE run's pass rate from rerun alone. The two sides are
    run separately, so the gap's rerun variance is the sum ``s_baseline^2 + s_candidate^2``
    (no covariance term, so runs that share conditions across sides are treated as independent).
    It is the variance of a single run's gap, not of the k-run mean: the verdict's own statistic
    is strict (a case passes only if all k runs did), whose rerun spread k runs do not measure.
    So this is a heuristic margin that widens the bound by the spread the runs showed, NOT a
    calibrated coverage guarantee for the strict statistic. It is not divided by the number of
    cases: see :func:`bound_from_counts`.

    Runs are cut to the fewest any case has, so every p_j covers the same runs. ``k`` and each
    side's variance are returned with the total ``var``."""
    rows = [runs[c] for c in case_ids if c in runs]
    k = min((min(len(r["baseline"]), len(r["candidate"])) for r in rows), default=0)
    if k < 2:
        return None
    out: dict = {"k": k}
    for side in ("baseline", "candidate"):
        p = [sum(float(r[side][j]) for r in rows) / len(rows) for j in range(k)]
        m = sum(p) / k
        out[side] = sum((x - m) ** 2 for x in p) / (k - 1)
    out["var"] = out["baseline"] + out["candidate"]
    return out


def basis(pb: Optional[Paired]) -> Optional[str]:
    """What a verdict's bound was taken over, in words: ``bound over 120 cases``, or with
    declared groups ``bound over 30 groups (120 cases)``. None with no pairs."""
    if pb is None:
        return None
    if pb.groups == pb.paired:
        return f"bound over {pb.paired} cases"
    return f"bound over {pb.groups} groups ({pb.paired} cases)"


def losses_absorbed(n: int, baseline_rate: float = DEFAULT_BASELINE_RATE,
                    candidates: int = 1, max_drop: Optional[float] = None) -> Optional[int]:
    """The most cases a candidate may lose (and win none) on an ``n``-case suite and still
    clear the bar; None when even a clean sweep cannot."""
    passes = round(n * baseline_rate)
    z = family_z(max(1, candidates))
    best = None
    for k in range(0, passes + 1):
        pb = bound_from_counts(n, passes, k, 0, z=z, max_drop=max_drop)
        if pb is None or not pb.supported:
            break
        best = k
    return best


def first_size(ok, lo: int, hi: Optional[int] = None) -> Optional[int]:
    """The smallest ``n >= lo`` with ``ok(n)``, for an ``ok`` that stays true once true (every
    "how many cases" question asked of a bound that only tightens as the suite grows). With
    ``hi`` the search stops there (None when ``ok(hi)`` is false); without it the range doubles
    until ``ok`` holds. The one monotone size search: the suite floors, the face-off's "evals to
    switch" and the change record's sensitivity all use it. (:func:`reach` scans instead, because
    rounding counts to whole cases is not monotone.)"""
    if hi is None:
        hi = max(1, lo)
        while not ok(hi):
            hi *= 2
    elif lo > hi or not ok(hi):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid + 1, hi)
    return lo


@lru_cache(maxsize=64)
def smallest_suite(baseline_rate: float = DEFAULT_BASELINE_RATE, limit: int = 2000,
                   candidates: int = 1, max_drop: Optional[float] = None) -> int:
    """The fewest cases that can prove a switch at this current pass rate, with no
    disagreement (100 against a perfect current model, 111 against one passing 90%)."""
    found = first_size(
        lambda n: losses_absorbed(n, baseline_rate, candidates, max_drop) is not None,
        trials_needed(bar_threshold(max_drop)), limit)
    return limit if found is None else found


def needed_words(units: int, candidates: int = 1, rate: float = DEFAULT_BASELINE_RATE,
                 rate_from: str = "assumed; supply results to measure it",
                 max_drop: Optional[float] = None) -> tuple:
    """``(cases needed, sentence)`` for ``units`` independent cases: the ONE statement of how many
    a switch needs, read by ``fit`` and by the replay's size refusal so they cannot disagree
    (MAR-2331). The number depends on how often the baseline passes: the gate floor (100 for one
    candidate) holds only against a baseline that passes every case, and a baseline that passes
    90% needs 111, because its misses leave less room under the bar."""
    need = smallest_suite(round(rate, 4), candidates=candidates, max_drop=max_drop)
    floor = gate_floor(candidates, bar_threshold(max_drop))
    if max_drop is not None:  # a drop in points: the baseline's misses leave the room unchanged
        return need, (f"at the bar you set (a drop of at most {100 * max_drop:g} points) the "
                      f"gate needs {need}")
    return need, (f"the gate needs {floor} even when the current model passes every case, and "
                  f"{need} at a {rate:.0%} pass rate ({rate_from}): the more the current model "
                  "misses, the more cases it takes")


@lru_cache(maxsize=256)
def gate_floor(candidates: int = 1, threshold: float = PARITY_THRESHOLD) -> int:
    """Cases (or declared groups) needed to prove a switch when ``candidates`` models were tried
    on the same cases: the fewest on which even a perfect, all-agreeing result clears the bound
    (100 at 0.97; 125, 147, 163 for 2, 3, 4 candidates). Read off :func:`bound_from_counts`
    itself, so it cannot drift from the bound by a rounding. The one floor every verdict and
    every promotion is held to (release-gate step 12)."""
    z = family_z(max(1, candidates))
    # At a bar of 0, trials_needed is 0 and an empty panel has no bound: start the search at one
    # case, where the rule-of-three floor gives the answer (3). A bar outside [0, 1) raises there.
    n = max(1, trials_needed(threshold, z))
    while not bound_from_counts(n, n, 0, 0, threshold=threshold, z=z).supported:
        n += 1
    return n


@dataclass(frozen=True)
class Reach:
    """What a suite with these counts can conclude (see :func:`reach`)."""
    #: Units (cases, or declared groups) the gate needs for the candidates tried.
    floor: int
    #: The bound is supported AND there are at least ``floor`` units: the verdict can be ship.
    holds: bool
    #: Even the reading most favourable to the candidate misses the bar: a proven loss.
    worse: bool
    #: The smallest suite with the same per-unit rates (lost, won, baseline passes, each rounded
    #: to a whole number of cases against the candidate) that would hold; ``n`` itself when it
    #: holds now; None when no suite up to ``limit`` would. Never optimistic: that panel clears.
    settles_at: Optional[int]
    #: The same for a proven loss: the smallest suite at these rates on which even the reading
    #: most favourable to the candidate misses the bar, every count rounded IN the candidate's
    #: favour; ``n`` when it does now; None when none up to ``limit`` would. At most one of
    #: ``settles_at`` and ``worse_at`` is set.
    worse_at: Optional[int] = None


def _proven_worse(pb: Optional[Paired]) -> bool:
    return bool(pb is not None and pb.worse)


def _clears(n: float, baseline_passes: float, lost: float, won: float, z: float,
            floor: int, max_drop: Optional[float] = None, exact: bool = True) -> bool:
    if n < floor:
        return False
    # the exact reading only ever tightens the bound, so it is worked out only when the normal
    # one clears: the size scans ask this at thousands of sizes
    for ex in ((False, True) if exact else (False,)):
        pb = bound_from_counts(n, baseline_passes, lost, won, z=z, max_drop=max_drop, exact=ex)
        if pb is None or not pb.supported:
            return False
    return True


def reach(n: int, baseline_passes: float, lost: float = 0, won: float = 0, *,
          candidates: int = 1, looks: int = 1, limit: int = 2000,
          max_drop: Optional[float] = None, exact: bool = True) -> Reach:
    """Every "how many cases would it take" question asked of the gate, answered from counts.

    ``n`` independent units (cases, or declared groups), the baseline's passes on them, the
    units the candidate lost and won. ``holds`` and ``worse`` are the verdict's own tests at
    these counts (``holds`` includes the gate's floor, as the verdict does); ``settles_at`` keeps
    the per-unit rates and grows the suite, so it is the honest answer to "would more cases
    settle it": a candidate that loses too often settles at no size. ``worse_at`` asks the same
    of a proven loss. Pure arithmetic on counts:
    nothing builds a panel of fake cases. The preflight's size check is ``reach(n, n)`` (could a
    perfect result ship on this many?), and the fit check, the replay's "cases to settle" and the
    change record's sensitivity all read this one function. ``looks`` is how many times an early
    stop looked: the bound is held to that family too, as the verdict holds it. ``max_drop`` is
    the team's own bar (:func:`bound_from_counts`); None is the default."""
    k = max(1, candidates)
    z, floor = family_z(k * max(1, looks)), gate_floor(k, bar_threshold(max_drop))
    pb = bound_from_counts(n, baseline_passes, lost, won, z=z, max_drop=max_drop, exact=exact)
    holds = _clears(n, baseline_passes, lost, won, z, floor, max_drop, exact)
    worse = bool(pb is not None and pb.worse)
    settles = None
    if n > 0:
        rates = (baseline_passes / n, lost / n, won / n)

        def ok(m: int) -> bool:
            # a real panel of m cases, every count a whole number, each rounded AGAINST the
            # candidate: baseline passes and wins down, losses up. Rounding to nearest let a
            # loss round away and named a size the exact rates did not clear.
            return _clears(m, math.floor(rates[0] * m + 1e-9), math.ceil(rates[1] * m - 1e-9),
                           math.floor(rates[2] * m + 1e-9), z, floor, max_drop, exact)
        if holds:
            settles = n
        else:
            # The first size whose whole-number panel clears. Rounding makes this not monotone,
            # so it is a scan, not a bisection: a bisection on fractional counts named sizes at
            # which the real panel still failed, by up to 19 cases (review of step 7).
            settles = next((m for m in range(n + 1, max(n, limit) + 1) if ok(m)), None)
    worse_at = None
    if n > 0:
        def bad(m: int, whole: bool = False) -> bool:
            b, lo, w = rates[0] * m, rates[1] * m, rates[2] * m
            if whole:  # rounded IN the candidate's favour, so a named size is a real loss
                b, lo, w = math.ceil(b - 1e-9), math.floor(lo + 1e-9), math.ceil(w - 1e-9)
            # a proven loss reads the lower bound, which the exact upper reading never touches
            return _proven_worse(bound_from_counts(m, b, lo, w, z=z, max_drop=max_drop,
                                                   exact=False))
        # exact rates are monotone, so the one size search finds where to start; whole-number
        # rounding is not, so the answer is the first whole panel from there that is worse (n
        # itself when it is worse now: its counts are already whole)
        start = first_size(bad, n, max(n, limit))
        worse_at = None if start is None else next(
            (m for m in range(start, max(n, limit) + 1) if bad(m, True)), None)
    return Reach(floor, holds, worse, settles, worse_at)
