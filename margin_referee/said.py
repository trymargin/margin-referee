"""Lines of the report a person reads that only repeat what the verdict already holds."""


def tuned_line(v: dict) -> str:
    """How the change did on the cases it was tuned on, beside the ones it never saw."""
    return v["tuned_on"]["line"] + "\n" if v.get("tuned_on") else ""


def segments_line(v: dict) -> str:
    """Each labelled part of the cases, for a person. It was only in the JSON, and somebody with a "Topic" column asked
    twice for it and was told nothing (2026-12-27)."""
    from margin_referee.decide import moved
    segs = v.get("segments") or []
    here = [s for s in segs if s["cases"]]
    out = ""
    bare = v.get("unlabelled") or 0
    if len(here) > 1 or any(s.get("critical") for s in here):
        first = sorted(here, key=lambda s: (not s["worse"], s["won"] - s["lost"], s["segment"]))
        out = "By group: " + "; ".join(f"{s['segment']} {moved(s)} of {s['cases']}"
                                       + (f" ({s['unanswered']} more had no answer)" if s.get("unanswered") else "")
                                       + (" (PROVEN WORSE)" if s["worse"] else "") for s in first[:12])
        out += (f"; and {len(first) - 12} more" if len(first) > 12 else "") + ("" if any(s["worse"] for s in here) else
                                                                              ". None is proven worse on its own") + "\n"
    if bare and len(here) < 2:
        out += (f"{bare} cases have no group" + (", so no group was judged on its own" if not here else "")
                + '. Give the rest one too, such as "other"\n')
    if empty := [s["segment"] for s in segs if s.get("critical") and not s["cases"]]:
        out += (f"No case is in {', '.join(empty)}, which --critical names, so this can never read holds up. The groups here: "
                f"{', '.join(s['segment'] for s in here) or 'none'}\n")
    return out


def cost_line(v: dict) -> str:
    """Cost per case and per right answer, both sides. The screen never said it, so a change that doubled the bill read
    like one that did not (2026-12-27)."""
    b, c, n = v.get("baseline_cost_per_case"), v.get("candidate_cost_per_case"), v.get("cases")
    if b is None or c is None or not n or not (b or c):
        return ""
    line = f"Cost per case: ${b:.4g} -> ${c:.4g}" + (f" ({c / b - 1:+.0%})" if b else "")
    if v.get("baseline_passed") and v.get("candidate_passed"):
        line += f"; per right answer: ${b * n / v['baseline_passed']:.4g} -> ${c * n / v['candidate_passed']:.4g}"
    return line + "\n"


def size_line(v: dict) -> str:
    """Why a too-close answer is too close, when the reason is the suite's size at this bar: how
    many cases at these rates would read holds up. Empty for any other reason."""
    plan, settle = v.get("plan") or {}, v.get("settle") or {}
    if v.get("decision") != "not_enough_evidence" or v.get("unanswered") or \
            (settle.get("gap_vs_noise") or {}).get("gap_smaller_than_noise"):
        return ""
    n, hold = v.get("cases"), plan.get("cases_to_hold")
    if not n or hold is None or hold <= n:
        return ""
    if plan.get("groups_needed"):
        return f"Why too close to call: {plan['summary'].split(': ', 1)[1]}\n"
    return (f"Why too close to call: {n} cases are too few for this bar. At the rates seen here, "
            f"about {hold} cases would read holds up ({hold - n} more)\n")


def failed_line(v: dict) -> str:
    """Before the answer: some failing cases look like calls that never answered."""
    out = ""
    for side, f in (v.get("failed_calls") or {}).items():
        n, one = f["cases"], f["cases"] == 1
        out += (f"Check first: {n} of the {f['of']} cases the {side} failed look{'s' if one else ''} like a call that never answered "
                f"({'; '.join(f['why'])}): {', '.join(f['first'][:3])}{' and more' if n > 3 else ''}. If that was your "
                f"key, network or limit, run {'it' if one else 'them'} again: the result below counts {'it as a wrong answer' if one else 'them as wrong answers'}. "
                "If the model or its host fails like that, it is a real reason not to use it.\n")
    return out
