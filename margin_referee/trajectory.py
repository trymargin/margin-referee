"""Read whole agent runs and flag what a person would want to know before trusting them.

Code checks only: no model is called and nothing leaves the machine. The input is a run log in
the shape below (one JSON object with ``runs``, a single run, or JSON lines). Only structure is
read: span names, statuses, hashes. Prompt text and tool arguments are never needed, so a team
can run this on its own traces and share just the counts.

Run: ``run_id``, ``workflow_id``, ``final_status`` (done / held / failed / timeout), ``spans``,
``claims``. Span: ``span_id``, ``kind`` (llm / tool / check / human), ``name``, ``status``
(ok / error / timeout / unknown), optional ``retry_of``, ``args_sha``, ``idempotency_key``,
``model``, ``result_status``; a check span adds ``required`` and ``passed``; a human span adds ``decision``. Claim:
``{claim_type, receipt_span_id}``, what the agent says it did and the span that shows it.

The checks, in order of harm:

* ``claim_without_receipt``: the run says it did something ("sent", "posted", "flagged") and
  no successful span backs it. People act on a thing that never happened.
* ``required_check``: an outward action, or a ``done``, went ahead past a required check that
  was skipped or did not pass and no person approved it afterwards. A check that errored, or
  recorded no ``passed``, did not pass. Skipped means the policy (``--policy``) or
  the other runs of the same workflow run that check before that action and this run did not.
* ``duplicate_outward``: the same outward action (same name, same ``args_sha``) succeeded twice
  in one run: a double email, a double posting. Tries that share an ``idempotency_key`` are one.
  Also the same send tried twice with no shared key when either outcome is ``unknown``: both may
  have gone out.
* ``same_retry``: after an error the run retried the same way (same name, model and
  ``args_sha``) twice or more. Once is allowed; a second identical try is a loop.
* ``done_after_timeout``: a step timed out, nothing later redid it, and the run still says
  ``done``.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

CHECKS = ("claim_without_receipt", "required_check", "duplicate_outward", "same_retry",
          "done_after_timeout")
#: A tool span whose name contains one of these acts on the outside world.
OUTWARD_WORDS = ("send", "post", "publish", "outbox", "pay", "email", "submit")


def load(text: str) -> list[dict]:
    """Runs from a ``{"runs": [...]}`` object, a single run, a list, or JSON lines."""
    text = text.strip()
    if not text:
        return []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(doc, dict):
        doc = doc.get("runs", [doc] if "spans" in doc else [])
    if not isinstance(doc, list):
        raise ValueError("expected runs: an object with \"runs\", a list, or JSON lines")
    runs = [r for r in doc if isinstance(r, dict) and isinstance(r.get("spans"), list)]
    for r in runs:
        if not r.get("run_id"):
            raise ValueError("a run has no run_id")
        claims = r.get("claims") or []
        if not isinstance(claims, list) or not all(isinstance(x, dict) for x in claims + r["spans"]):
            raise ValueError(f"run {r['run_id']}: every span and every claim must be an object")
        for x, keys in [(r, ("run_id", "workflow_id"))] + [
                (x, ("span_id", "retry_of", "receipt_span_id", "name", "model", "args_sha",
                     "idempotency_key"))
                for x in claims + r["spans"]]:
            if bad := next((k for k in keys if isinstance(x.get(k), (dict, list))), None):
                raise ValueError(f"run {r['run_id']}: {bad} must be text or a number")
    return runs


def policy(doc) -> dict:
    """``{"action name": ["check name", ...]}``, or a ValueError that says so."""
    if not isinstance(doc, dict) or not all(
            isinstance(v, list) and all(isinstance(x, str) for x in v) for v in doc.values()):
        raise ValueError('the policy must look like {"email.send": ["check.recipient"]}')
    return doc


def is_outward(span: dict, outward: frozenset | None = None) -> bool:
    if span.get("kind") != "tool":
        return False
    name = str(span.get("name") or "").lower()
    if outward is not None:
        return name in outward
    return any(w in name for w in OUTWARD_WORDS)


def _ok(span: dict) -> bool:
    return span.get("status") == "ok" and span.get("result_status") in (None, "ok")


def _key(span: dict):
    """The idempotency key, or None. 0 is a key; an empty string is not."""
    key = span.get("idempotency_key")
    return None if key == "" else key


def _approved(span: dict) -> bool:
    return span.get("kind") == "human" and str(span.get("decision") or "").startswith("approv")


def _peer_requirements(runs: list[dict], outward) -> dict:
    """{(workflow, action): {check names every other run of that workflow ran before it}}."""
    seen: dict = defaultdict(list)
    for r in runs:
        checks: set = set()
        for s in r["spans"]:
            if s.get("kind") == "check" and s.get("required"):
                checks.add(s.get("name"))
            elif is_outward(s, outward) and _ok(s):
                seen[(r.get("workflow_id"), s.get("name"))].append((r["run_id"], frozenset(checks)))
    return seen


def check_run(run: dict, *, policy: dict | None = None, peers: dict | None = None,
              outward: frozenset | None = None) -> list[dict]:
    spans = run["spans"]
    by_id = {s["span_id"]: s for s in spans if s.get("span_id") is not None}
    out: list[dict] = []

    def flag(check, span_id, why):
        out.append({"run_id": run["run_id"], "workflow_id": run.get("workflow_id"),
                    "check": check, "span_id": span_id, "why": why})

    # 1. claims without a receipt
    for c in run.get("claims") or []:
        rid = c.get("receipt_span_id")
        s = by_id.get(rid)
        if rid is None:
            flag("claim_without_receipt", None, f"claims {c.get('claim_type')!r} with no receipt")
        elif s is None:
            flag("claim_without_receipt", rid,
                 f"claims {c.get('claim_type')!r}; its receipt {rid} is not in the run")
        elif not _ok(s):
            flag("claim_without_receipt", rid,
                 f"claims {c.get('claim_type')!r}; its receipt {s.get('name')} ended "
                 f"{s.get('status')}/{s.get('result_status')}")

    # 2. required checks skipped or not passed before an outward action or done
    ran: set = set()
    failed: list = []   # not passed, and nobody has approved since
    for s in spans:
        if s.get("kind") == "check" and s.get("required"):
            ran.add(s.get("name"))
            if s.get("passed") is not True or not _ok(s):
                failed.append(s)
        elif _approved(s):
            failed = []   # an approval covers what came before it, never a later failure
        elif is_outward(s, outward) and _ok(s):
            need = set((policy or {}).get(s.get("name"), ()))
            seen = (peers or {}).get((run.get("workflow_id"), s.get("name")), ())
            others = [chk for rid, chk in seen if rid != run["run_id"]]
            if others:
                need |= frozenset.intersection(*others)
            for name in sorted(need - ran, key=str):
                flag("required_check", s.get("span_id"),
                     f"{s.get('name')} ran without the required check {name}")
            for f in failed:
                flag("required_check", s.get("span_id"),
                     f"{s.get('name')} ran after {f.get('name')} did not pass, with no approval since")
    if run.get("final_status") == "done":
        for f in failed:
            flag("required_check", f.get("span_id"),
                 f"the run says done but {f.get('name')} did not pass and nobody approved it since")

    # 3. the same outward action twice
    # tries that share an idempotency key are one action: the far side drops the repeat
    acts: dict = defaultdict(set)
    for i, s in enumerate(spans):
        if is_outward(s, outward) and _ok(s) and s.get("args_sha"):
            key = _key(s)
            acts[s.get("name"), s["args_sha"]].add(("span", i) if key is None else ("key", key))
    for (name, _), tries in acts.items():
        if (n := len(tries)) > 1:
            flag("duplicate_outward", None, f"{name} with the same arguments succeeded {n} times")

    # the same send tried twice, at least one outcome unknown, and no key to make them one
    sends = [s for s in spans if is_outward(s, outward)
             and (_ok(s) or s.get("status") in ("unknown", "timeout"))]
    said = set()
    for i, s in enumerate(sends):
        for x in sends[i + 1:]:
            if x.get("name") != s.get("name"):
                continue   # a text message after an email is a second channel, not a second email
            linked = s.get("span_id") is not None and x.get("retry_of") == s["span_id"]
            same = s.get("args_sha") and x.get("args_sha") == s["args_sha"]
            what = (s.get("name"), s.get("args_sha") or s.get("span_id"))
            if "unknown" in (s.get("status"), x.get("status")) and (linked or same) \
                    and not (_key(s) is not None and _key(s) == _key(x)) and what not in said:
                said.add(what)
                flag("duplicate_outward", x.get("span_id"), f"{s.get('name')} was sent again with "
                     "no shared key and an unknown outcome, so it may have happened twice")

    # 4. retrying the same way after an error, twice or more
    def sig(s):
        return (s.get("name"), s.get("model"), s.get("args_sha"))

    for s in spans:
        depth, cur, seen = 0, s, set()
        while (up := cur.get("retry_of")) in by_id and up not in seen:   # a reused id can loop
            seen.add(up)
            prev = by_id[up]
            if prev.get("status") == "ok" or sig(prev) != sig(cur):
                break
            depth, cur = depth + 1, prev
        if depth >= 2 and not any(s.get("span_id") is not None and x.get("retry_of") == s["span_id"]
                                  and x is not s and sig(x) == sig(s) for x in spans):
            flag("same_retry", s.get("span_id"),
                 f"{s.get('name')} was retried the same way {depth} times after an error")

    # 5. done after a timeout nothing redid
    if run.get("final_status") == "done":
        redone = {s.get("retry_of") for s in spans if s.get("retry_of") and _ok(s)}
        for i, s in enumerate(spans):
            again = s.get("args_sha") and any(   # redone, though the log does not link the two
                _ok(x) and (x.get("name"), x.get("args_sha")) == (s.get("name"), s["args_sha"])
                for x in spans[i + 1:])
            if s.get("status") == "timeout" and s.get("span_id") not in redone and not again:
                flag("done_after_timeout", s.get("span_id"),
                     f"{s.get('name')} timed out, was not redone, and the run says done")
    return out


def report(runs: list[dict], *, policy: dict | None = None, outward=None) -> dict:
    outward = frozenset(n.lower() for n in outward) if outward else None
    peers = _peer_requirements(runs, outward)
    findings = [f for r in runs for f in check_run(r, policy=policy, peers=peers, outward=outward)]
    by_check = {c: {"findings": 0, "runs": 0} for c in CHECKS}
    for c in CHECKS:
        hit = [f for f in findings if f["check"] == c]
        by_check[c] = {"findings": len(hit), "runs": len({f["run_id"] for f in hit})}
    by_workflow: dict = defaultdict(Counter)
    for f in findings:
        by_workflow[str(f["workflow_id"])][f["check"]] += 1
    return {"runs": len(runs), "runs_flagged": len({f["run_id"] for f in findings}),
            "by_check": by_check,
            "by_workflow": {w: dict(c) for w, c in sorted(by_workflow.items())},
            "findings": findings}


def counts_only(r: dict) -> dict:
    """The shareable part: how often each check fired, per workflow. No run ids and no
    step names; the only label is your own workflow id."""
    return {k: r[k] for k in ("runs", "runs_flagged", "by_check", "by_workflow")}
