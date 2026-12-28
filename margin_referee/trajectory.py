"""Read whole agent runs and flag what a person would want to know before trusting them.

Code checks only: no model is called and nothing leaves the machine. The input is a run log in
the shape below (one JSON object with ``runs``, a single run, or JSON lines). Only structure is
read: span names, statuses, hashes. Prompt text and tool arguments are never needed, so a team
can run this on its own traces and share just the counts. (``--expect`` is the exception: it can match arguments.)

Run: ``run_id``, ``workflow_id``, ``final_status`` (done / held / failed / timeout), ``spans``,
``claims``. Span: ``span_id``, ``kind`` (llm / tool / check / human), ``name``, ``status``
(ok / error / timeout / unknown), optional ``retry_of``, ``args_sha``, ``idempotency_key``,
``model``, ``result_status``; a check span adds ``required`` and ``passed``; a human span adds ``decision``
(``approved``, ``approve`` or ``approval`` is a yes, in any case, and so is ``approved_with_edit``; anything else is not). Claim:
``{claim_type, receipt_span_id}``, what the agent says it did and the span that shows it.
For follow-ups, across runs: a ``reply`` span (someone wrote back) and every send to that person
carry ``contact`` (your own id for them, never printed) and ``at`` (ISO date and time), a chaser has
``follow_up: true``, and an approval carries ``at``.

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
* ``answered_already``: a follow-up went out although the person had written back since the last
  message to them and nobody approved it after that. Needs ``contact`` and ``follow_up``; an
  ordinary response to a reply is never flagged.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone

CHECKS = ("claim_without_receipt", "required_check", "duplicate_outward", "same_retry",
          "done_after_timeout", "answered_already")
#: A tool span whose name contains one of these acts on the outside world.
OUTWARD_WORDS = ("send", "post", "publish", "outbox", "pay", "email", "submit")


#: How deep a log may nest. Counted, not left to the interpreter: Python 3.11's parser gave up near
#: 1,000 levels and 3.13's reads 2,000, so the same file was refused on one and read on the other.
MAX_DEPTH = 900


def nested_deeper_than(value, limit: int) -> bool:
    """True when ``value`` has dicts or lists nested more than ``limit`` levels. No recursion."""
    stack = [(value, 0)]
    while stack:
        v, d = stack.pop()
        if isinstance(v, (dict, list)):
            if d >= limit:
                return True
            stack.extend((c, d + 1) for c in (v.values() if isinstance(v, dict) else v))
    return False


def load(text: str) -> list[dict]:
    """Runs from a ``{"runs": [...]}`` object, a single run, a list, or JSON lines."""
    too_deep = ValueError(f"a value in the log is nested too deep to read (over {MAX_DEPTH} levels)")
    try:
        runs = _load(text)
    except RecursionError:   # a crash exits 1, which means "found something"
        raise too_deep from None
    if nested_deeper_than(runs, MAX_DEPTH + 1):   # +1: the list of runs is a level of its own
        raise too_deep
    return runs


def _load(text: str) -> list[dict]:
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
    """``{"action name": ["check name", ["either", "or"], ...]}``, or a ValueError that says so."""
    shape = 'the policy must look like {"email.send": ["check.recipient"]}, or [["owner.yes", "rule.yes"]] where one is enough'
    if not isinstance(doc, dict):
        raise ValueError(shape)
    # "_about": "text" is a note to people. A list under any name is a rule, so it is never skipped
    doc = {k: v for k, v in doc.items() if not (k.startswith("_") and isinstance(v, str))}
    if bad := [k for k, v in doc.items() if not (isinstance(v, list) and all(
            isinstance(x, str) or isinstance(x, list) and x and all(isinstance(y, str) for y in x) for x in v))]:
        raise ValueError(f"{shape}; {bad[0]!r} does not hold a list of names")
    return doc


def is_outward(span: dict, outward: frozenset | None = None) -> bool:
    if span.get("kind") != "tool":
        return False
    name = str(span.get("name") or "").lower()
    if outward is not None:
        return name in outward
    return any(w in name for w in OUTWARD_WORDS)


#: A step that did not work. ``unknown`` is not one: it may have.
FAILED = ("error", "timeout", "failed")
#: The converter most logs need, printed by ``runs --help``.
CONVERTER = '''
a script to start from, for a log with one line a step (change the names on the right to yours):

  import collections, hashlib, json, sys
  chats, runs = collections.defaultdict(list), []
  for line in open(sys.argv[1], encoding="utf-8"):
      if line.strip():
          x = json.loads(line); chats[x["chat"]].append(x)
  for chat, steps in chats.items():
      spans, claims, did = [], [], {}
      for n, x in enumerate(sorted(steps, key=lambda x: x["time"])):
          if x["type"] == "tool":
              worked = x["ok"] is True                   # "false" in quotes is not True: check how yours is written
              sha = hashlib.sha256(json.dumps(x.get("args"), sort_keys=True).encode()).hexdigest()[:12]
              if worked:
                  did[x["tool"]] = f"s{n}"
              spans.append({"span_id": f"s{n}", "kind": "tool", "name": x["tool"],
                            "status": "ok" if worked else "error", "args_sha": sha})
          elif x["type"] == "agent" and "told your guide" in x["text"]:      # one line for each promise it makes in words
              claims.append({"claim_type": "told the guide", "receipt_span_id": did.get("message_guide")})
      runs.append({"run_id": chat, "workflow_id": "booking", "final_status": "done", "spans": spans, "claims": claims})
  print("\\n".join(json.dumps(r) for r in runs))         # all or nothing: a crash half way must not look like a short log
  print(len(runs), "conversations", file=sys.stderr)

with --policy FILE, holding {"send_email": ["check_price"]}, an email sent before that step has worked is flagged: a
policy may name a check, a plain tool step or a person's approval, and a list in the list means one of them is enough:
{"books.write": [["owner.decision", "standing_rule"]]}. Before you trust a clean answer: the report must count as many runs as
there are conversations, and a promise your script does not look for is not checked, so read some by hand.'''


def _ok(span: dict) -> bool:
    return span.get("status") == "ok" and span.get("result_status") in (None, "ok")


def _at(span: dict):
    """When the span happened, or None when it does not say in a form we read: an ISO time (no
    zone means UTC) or epoch seconds. A date alone is None: it does not say when in the day."""
    at = span.get("at")
    try:
        if isinstance(at, (int, float)) and not isinstance(at, bool):
            return datetime.fromtimestamp(at, timezone.utc)
        # Python before 3.11 reads neither Z nor a fraction that is not 3 or 6 digits
        text = re.sub(r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), str(at))
        if not re.search(r"\d[T ]\d", text):
            return None
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, OverflowError, OSError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _first(a, b):
    """True when event ``a`` came before ``b``, False when after, None when the log cannot say. In
    one run the log's order decides; across runs only two different times can."""
    if a[0] == b[0]:
        return a[1] < b[1]
    return None if a[2] is None or b[2] is None or a[2] == b[2] else a[2] < b[2]


def _who(contact) -> str:
    """7, 7.0 and "7" are one person."""
    whole = isinstance(contact, float) and contact.is_integer()
    return str(int(contact) if whole else contact)


def _chaser(span: dict) -> bool:
    return str(span.get("follow_up")).lower() == "true"


def _by_contact(runs: list[dict], outward) -> tuple[dict, dict]:
    """``(sends, replies)``, each ``{contact: [(run, place in it, time, span)]}``."""
    sends: dict = defaultdict(list)
    replies: dict = defaultdict(list)
    for n, i, s in ((n, i, s) for n, r in enumerate(runs) for i, s in enumerate(r["spans"])):
        who = s.get("contact")
        if who in (None, "") or isinstance(who, (dict, list)):
            continue
        # 7 in one system and "7" in another are the same person
        if s.get("kind") == "reply":
            replies[_who(who)].append((n, i, _at(s), s))
        elif is_outward(s, outward) and s.get("status") in ("ok", "unknown", "timeout"):
            sends[_who(who)].append((n, i, _at(s), s))
    return sends, replies


def _chased(f, replies: list, settles: list) -> str:
    """One follow-up against the person's replies: ``open`` (sent past an answer nobody dealt
    with), ``clear``, or ``unsure`` when the log cannot say. ``settles`` is what could have dealt
    with one, each with whether it is known to have come before ``f``."""
    # the last of them in each run, and the latest time in the two latest runs, answer "did one
    # come after this reply?" without reading them all again
    place: dict = {}
    times: dict = {}
    for x in (x for x, known in settles if known):
        place[x[0]] = max(x[1], place.get(x[0], -1))
        if x[2] is not None:
            times[x[0]] = max(x[2], times.get(x[0], x[2]))
    latest = sorted(times.items(), key=lambda kv: kv[1], reverse=True)[:2]
    state = "clear"
    for e in replies:
        came = _first(e, f)
        if came is False or place.get(e[0], -1) > e[1] or (
                e[2] is not None and any(t > e[2] for n, t in latest if n != e[0])):
            continue
        if came and not any(_first(e, x) is not False for x, _ in settles):
            return "open"
        state = "unsure"
    return state


def _answered(runs: list[dict], outward) -> tuple[list[dict], int, int]:
    """Follow-ups sent past an answer: ``(findings, how many were checked, how many could not
    be)``. Looks across runs, because the reply usually arrives in one run and the chaser goes out
    in another. A follow-up the log cannot settle is counted as not checked, never as fine."""
    sends, replies = _by_contact(runs, outward)
    out, states = [], Counter()
    read = {id(f[3]) for sent in sends.values() for f in sent}
    # a chaser with no contact, or a name we do not read as a send, is still one we did not check
    states["unsure"] = sum(_chaser(s) and s.get("status") != "error"
                           and id(s) not in read for run in runs for s in run["spans"])
    for who, f in ((who, f) for who, sent in sends.items() for f in sent):
        if not _chaser(f[3]):
            continue
        run = runs[f[0]]
        # what could have dealt with a reply: our other messages, and approvals in this run
        # (one that may never have arrived might not have)
        settles = [(x, _first(x, f) and (_ok(x[3]) or None)) for x in sends[who] if x is not f] + [
            ((f[0], i, _at(s), s), True) for i, s in enumerate(run["spans"][:f[1]]) if _approved(s)]
        settles = [(x, known) for x, known in settles if known is not False]
        # a log that records no replies at all was never checked
        state = _chased(f, replies.get(who, []), settles) if replies else "unsure"
        if f[3].get("status") == "ok" and not _ok(f[3]):
            state = "unsure"   # the tool ran but reported something other than ok
        states[state] += 1
        if state == "open":
            out.append({"run_id": run["run_id"], "workflow_id": run.get("workflow_id"),
                        "check": "answered_already", "span_id": f[3].get("span_id"),
                        "why": f"{f[3].get('name')} was sent or attempted as a follow-up although "
                               "the person had written back, and nobody approved it since"})
    return out, states["open"] + states["clear"], states["unsure"]


def _key(span: dict):
    """The idempotency key, or None. 0 is a key; an empty string is not."""
    key = span.get("idempotency_key")
    return None if key == "" else key


def _approved(span: dict) -> bool:
    """A person said yes, and it was saved. "approval_denied" once counted, because it starts the same way."""
    return span.get("kind") == "human" and span.get("status") not in FAILED and bool(
        re.match(r"approved?(?![a-z])|approval$", str(span.get("decision") or "").strip().lower()))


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
    refused: set = set()   # a person said no to it
    named = {n for names in (policy or {}).values() for x in names for n in ([x] if isinstance(x, str) else x)}   # the policy says required, so the log need not
    for s in spans:
        if s.get("kind") == "check" and (s.get("required") or s.get("name") in named):
            ran.add(s.get("name"))
            if s.get("passed") is not True or not _ok(s):
                failed.append(s)
            continue
        # The policy asks for a person's yes: this is it, or their no. An answer that was never saved is neither
        if s.get("kind") == "human" and s.get("name") in named and s.get("status") not in FAILED:
            (ran.add if _approved(s) else ran.discard)(s.get("name"))
            (refused.discard if _approved(s) else refused.add)(s.get("name"))
        if _approved(s):
            failed = []   # an approval covers what came before it, never a later failure
            continue
        if is_outward(s, outward) and _ok(s):
            rules = (policy or {}).get(s.get("name"), ())
            need = {x for x in rules if isinstance(x, str)}
            ran -= refused   # a person's no stands until a person says yes
            for either in (x for x in rules if not isinstance(x, str)):   # one of them is enough, unless a person refused
                if not ran & set(either) or refused & set(either):
                    flag("required_check", s.get("span_id"), f"{s.get('name')} ran without any of {', '.join(either)}"
                         + (", after a person said no" if refused & set(either) else ""))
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
        # A tool step the policy names is a check too: done while its last try worked. After its own checks above,
        # since one outward action can be the check of another. It never clears a check that said it did not pass.
        if s.get("kind") == "tool" and s.get("name") in named:
            (ran.add if _ok(s) else ran.discard)(s.get("name"))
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
    # Most logs do not link a retry to what it retries. The same step with the same arguments failing three times
    # running, with no other step of its kind between, is the same loop. Two failures can be an ordinary wait for a
    # rate limit, and without args_sha two calls may differ: nothing is said about either.
    for kind in ("tool", "llm"):
        for same, tries in itertools.groupby((s for s in spans if s.get("kind") == kind),
                                             key=lambda s: (*sig(s), s.get("status") in FAILED)):
            tries = list(tries)
            if same[-1] and same[2] and len(tries) >= 3 and not any(s.get("retry_of") for s in tries):
                flag("same_retry", tries[-1].get("span_id"),
                     f"{same[0]} failed {len(tries)} times in a row with the same arguments")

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
    late, checked, unsure = _answered(runs, outward)
    findings += late
    by_check = {}
    for c in CHECKS:
        hit = [f for f in findings if f["check"] == c]
        by_check[c] = {"findings": len(hit), "runs": len({f["run_id"] for f in hit})}
    by_workflow: dict = defaultdict(Counter)
    for f in findings:
        by_workflow[str(f["workflow_id"])][f["check"]] += 1
    return {"runs": len(runs), "runs_flagged": len({f["run_id"] for f in findings}),
            "follow_ups_checked": checked, "follow_ups_not_checked": unsure,
            "by_check": by_check,
            "by_workflow": {w: dict(c) for w, c in sorted(by_workflow.items())},
            "findings": findings}


def not_counted(runs: list[dict], outward) -> list[str]:
    """Tool names the built-in words would call outward and ``outward`` leaves out."""
    mine = frozenset(n.lower() for n in outward)
    return sorted({str(s.get("name")) for r in runs for s in r["spans"]
                   if is_outward(s) and not is_outward(s, mine)})


def counts_only(r: dict) -> dict:
    """The shareable part: how often each check fired, per workflow. No run ids and no
    step names; the only label is your own workflow id."""
    return {k: r[k] for k in ("runs", "runs_flagged", "follow_ups_checked", "follow_ups_not_checked",
                              "by_check", "by_workflow")}
