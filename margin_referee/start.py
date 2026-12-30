"""``start``: what a repository already has to check an AI change with, and the next command.
``suggest``: which models to try against the one it runs today.

``start`` reads files on this machine only: no model is called, nothing is sent and nothing is
written. ``suggest`` downloads OpenRouter's public model list, which needs no key. Neither one
judges a model: that is what ``replay`` and ``check`` are for.
"""
from __future__ import annotations

import csv
import http.client
import json
import os
import pathlib
import re
import shlex
import time
import urllib.request
from collections import Counter
from typing import Optional

from margin_referee import cases, files, stats, trajectory

#: What the bare command prints, and the top of ``--help``: the first command for each way in.
BEGIN = """margin-referee: can you ship this AI change? Ask your own eval cases.

  where to begin       margin-referee start
  a model is ending    margin-referee retiring --in .
  two scored runs      margin-referee check old.jsonl new.jsonl --scorer NAME
  cases, no runs yet   margin-referee fit cases.jsonl

These four are free and need no key. Every command: margin-referee --help"""
MODELS_URL = "https://openrouter.ai/api/v1/models"
#: Folders that hold other people's code or build output.
SKIP = {"node_modules", "venv", "env", "dist", "build", "target", "vendor", "site-packages",
        "__pycache__"}
MAX_FILES, MAX_BYTES = 20_000, 20_000_000
#: Any of these anywhere, and "you may not need this" is not ours to say. Wide on purpose: said to a project
#: that does use AI, that sentence is harmful; not said to one that does not, it costs a paragraph.
_AI = tuple("""openai anthropic claude gemini generativeai genai gpt llm bedrock ollama langchain llama mistral groq
            grok cohere deepseek qwen transformers hugging openrouter vertex copilot chatbot prompt embedding completion inference agent""".split())
_AI_WORD = re.compile(r"\b(?:ai|ml)\b")
#: Files that cannot call a model, and hidden folders that say nothing either way.
_INERT = {".css", ".scss", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".woff", ".woff2", ".ttf", ".pdf", ".pyc"}
_QUIET = {".git", ".venv", ".idea", ".vscode", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".next"}
CODE = {".py", ".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs", ".go",
        ".rb", ".java", ".kt", ".rs", ".cs",
        ".php", ".yaml", ".yml", ".toml", ".json"}
_MODEL = re.compile(r"""["'`:=\s/](gpt-\d[\w.\-]*|o[134](?:-mini|-pro)?|claude-(?=\d|v\d|opus|sonnet|haiku|fable|mythos|instant)[\w.\-]*\d[\w.\-]*(?:@\d{8})?|"""
                    r"""gemini-\d[\w.\-]*)(?=["'`\s,;)\]}]|$)""", re.M)
#: The labs a suggestion may come from; the public list also carries many tiny and free models.
LABS = ("openai", "anthropic", "google", "mistralai", "meta-llama", "deepseek", "qwen", "x-ai",
        "z-ai", "moonshotai")
_NOT_CHAT = re.compile(r"preview|guard|audio|image|embed|transcribe|tts|search|realtime|codex|cyber|latest")
#: Where a team keeps its own test cases and saved results, by the words in the path.
_TESTS = re.compile(r"(?<![a-z])(?:evals?|evaluations?|golden|benchmarks?|test.?(?:cases|set|data)|cases|results|runs)(?![a-z])", re.I)
#: ...and a field that only a test case or a scored answer has. A sales table in results.csv has none.
_TEST_FIELD = re.compile(r"input|question|prompt|query|messages|expect|answer|output|response|must|should|score|correct|"
                         r"pass|grade|label|ideal|reference|target|completion", re.I)
#: A log of what an agent did, in the team's own shape: the path says so, and some lines name a tool.
_LOGS = re.compile(r"(?<![a-z])(?:logs?|traces?|events?|sessions?|transcripts?)(?![a-z])", re.I)
_TOOL_FIELD = re.compile(r"^(?:tools?|tool_?(?:name|calls?|use)|spans?)$", re.I)
_TALK_FIELD = re.compile(r"chat|conversation|session|thread|run|trace|call|ticket", re.I)   # a log of programs has neither
RUN_LINE = '{"run_id": "chat-7", "workflow_id": "booking", "final_status": "done", "spans": [{"span_id": "s1", ' \
           '"kind": "tool", "name": "email.send", "status": "ok", "args_sha": "a hash of what was sent"}], ' \
           '"claims": [{"claim_type": "sent", "receipt_span_id": "s1"}]}'
RESULT_LINE = '{"id": "refund-1", "input": "what the model was sent", "scores": {"correct": 1}, ' \
              '"metrics": {"estimated_cost": 0.0031}, "metadata": {"segment": "the kind of case"}}'
SELF = "Its maker already answers this name with the replacement, so testing one against the other compares a model with itself. "
CASE_LINE = '{"id": "refund-1", "input": "what the model is sent", "check": "contains", ' \
            '"expected": "the right answer"}'


def _files(root: pathlib.Path, found: dict):
    """Files under ``root`` in a stable order, without hidden or vendored folders. A file that
    could matter but whose name we will not print is only counted, in ``found["unread"]``: the
    name is the repository's text and an agent reads what we print."""
    n = 0
    for folder, dirs, names in os.walk(root):
        if any(d.startswith(".") and d not in _QUIET for d in dirs):
            found["no_ai"] = False   # .claude and the like: we do not look inside
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith("."))
        for name in sorted(names):
            n += 1
            if n > MAX_FILES:
                found["no_ai"] = False   # the rest was never read
                return
            path = pathlib.Path(folder, name)
            if not str(path.relative_to(root)).isprintable():   # a line break in a name could pose as our text
                if path.suffix.lower() in {".jsonl", ".json", ".eval", ".csv"} or name.startswith("promptfooconfig"):
                    found["unread"] += 1
                found["no_ai"] = False
                continue
            try:
                if path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BYTES:
                    yield path
                else:
                    found["no_ai"] = False
            except OSError:
                found["no_ai"] = False
                continue


def _saved_run(text: str) -> Optional[str]:
    """The eval tool whose saved results this JSON file is, or None."""
    if '"results"' not in text and '"testCases"' not in text:
        return None
    try:
        doc = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(doc, dict):
        return None
    inner = doc.get("results")
    if isinstance(inner, dict) and isinstance(inner.get("results"), list) and inner["results"] \
            and isinstance(inner["results"][0], dict) and "provider" in inner["results"][0]:
        return "promptfoo"
    if isinstance(doc.get("testCases"), list):
        return "deepeval"
    return None


def _runs(text: str) -> int:
    """How many agent runs ``runs`` can read in this file, 0 when it is not a run log."""
    if '"spans"' not in text:
        return 0
    try:
        return len(trajectory.load(text))
    except (ValueError, RecursionError):
        return 0


def _own(name: str, text: str) -> Optional[dict]:
    """A data file that looks like a team's own test cases or results: how many rows, and its fields.
    Only plain field names are repeated, since an agent reads what we print."""
    log = bool(_LOGS.search(name))
    if not log and not _TESTS.search(name):
        return None
    try:
        rows = list(csv.DictReader(text.splitlines())) if name.lower().endswith(".csv") else \
            [json.loads(line) for line in text.splitlines() if line.strip()]
    except (ValueError, RecursionError, csv.Error):
        return None
    if len(rows) < 5 or not all(isinstance(r, dict) for r in rows):
        return None
    fields = list(dict.fromkeys(k for r in rows[:50] for k in r if isinstance(k, str)))
    if log and any(_TOOL_FIELD.search(k) for k in fields) and any(
            _TALK_FIELD.search(k) and not _TOOL_FIELD.search(k) for k in fields):
        kind = "agent log"
    elif _TESTS.search(name) and any(_TEST_FIELD.search(k) for k in fields):
        kind = "tests or results"
    else:
        return None
    return {"file": name, "rows": len(rows),
            "fields": [k for k in fields if re.fullmatch(r"[\w-]{1,30}", k, re.A)][:8], "looks_like": kind}


def _no_ai(path: pathlib.Path) -> bool:
    """Read whole, and no sign of AI in it or in its name. A file nobody could read is not a no."""
    try:
        text = f"{path.name}\n{files.text(path)}".lower()   # plain words: 20 times faster than one pattern
        return not any(w in text for w in _AI) and not _AI_WORD.search(text)
    except (OSError, ValueError):
        return False


def look(root: pathlib.Path) -> dict:
    """What is here: case files with how many rows can be graded, saved eval runs, eval configs
    that have not been run, agent run logs, and the model names in the code."""
    found: dict = {"cases": [], "saved_runs": [], "configs": [], "run_logs": [], "own_format": [], "models": [], "unread": 0,
                   "no_ai": None}
    models: Counter = Counter()
    for path in _files(root, found):
        name = str(path.relative_to(root))
        suffix = path.suffix.lower()
        if found["no_ai"] is not False and suffix not in _INERT:
            found["no_ai"] = _no_ai(path) and (suffix in CODE or found["no_ai"])
        if path.name.startswith("promptfooconfig."):
            found["configs"].append({"file": name, "tool": "promptfoo"})
        if suffix == ".eval":
            found["saved_runs"].append({"file": name, "tool": "inspect"})
        if suffix not in (".jsonl", ".csv") and suffix not in CODE:
            continue
        try:
            text = files.text(path)
        except (OSError, UnicodeDecodeError):
            continue
        if suffix in (".jsonl", ".csv"):
            try:
                graded = len(cases.parse(text).cases) if suffix == ".jsonl" else 0
            except Exception:  # noqa: BLE001 - any .jsonl may be here; one we cannot read is not ours
                graded = 0
            if graded:
                found["cases"].append({"file": name, "cases": graded})
            elif _runs(text):
                found["run_logs"].append({"file": name, "runs": _runs(text)})
            elif own := _own(name, text):
                found["own_format"].append(own)
            continue
        tool = _saved_run(text) if suffix == ".json" else None
        if tool:
            found["saved_runs"].append({"file": name, "tool": tool})
        elif suffix == ".json" and _runs(text):
            found["run_logs"].append({"file": name, "runs": _runs(text)})
        elif "lock" not in path.name:
            models.update(set(_MODEL.findall(text)))
    found["cases"].sort(key=lambda c: -c["cases"])
    found["models"] = [{"model": m, "files": n} for m, n in models.most_common(5)]
    found["no_ai"] = found["no_ai"] is True and not models
    return found


def _me() -> str:
    """How the person can run this tool again: ``uvx`` leaves nothing on their PATH. uv names
    itself in ``UV`` for whatever it runs."""
    return "uvx margin-referee" if os.environ.get("UV") else "margin-referee"


def _ending(found: dict) -> str:
    """The free check that needs no test case: is a model this code names being switched off?"""
    if not found["models"]:
        return ""
    named = ", ".join(f"{m['model']} ({m['files']} file{'s' * (m['files'] != 1)})"
                      for m in found["models"][:3])
    # ``models`` holds the most used names only, so this never reads as the whole list
    many = "The models this code names most often are" if len(found["models"]) > 3 else "This code names"
    return (f"{many} {named}. `{_me()} retiring --in .` says, from the makers' own pages, "
            "whether any model named here is being switched off or already answered by another one")


def next_step(found: dict) -> str:
    """The one thing to do next (:func:`_step`), and the shutdown check when the code names a
    model: it needs no test case, so it is never left for later."""
    said = _step(found)
    ending = _ending(found)
    return said if not ending or ending in said else f"{said}.\nAlso free, with no key. {ending}"


def _step(found: dict) -> str:
    """The one thing to do next, in plain words with the command to run. File names come from the
    repository, so they are quoted: an agent is told to run what this prints."""
    need, me = stats.gate_floor(1), _me()
    model = found["models"][0]["model"] if found["models"] else "<the model you run now>"
    if found["cases"]:
        best = found["cases"][0]
        file = shlex.quote(best["file"])
        if best["cases"] < need:
            return (f"{file} has {best['cases']} cases that can be graded and a verdict "
                    f"needs {need}. Add {need - best['cases']} more from real use, then run "
                    f"`{me} fit {file}`")
        return (
            f"1. Free: `{me} fit {file}` says whether {best['cases']} cases are "
            f"enough. {need} is the least that can prove a switch, and only if the model you run "
            f"now gets every one right. 2. Free: `{me} suggest {model}` names models to "
            "try, in the provider/model form the next step needs. 3. Stop and ask the person: the "
            "next step sends the case text to OpenRouter and the models' providers and costs "
            "money (two cases on each model, usually under a cent or two). It needs a key from "
            "https://openrouter.ai/keys set as OPENROUTER_API_KEY. 4. Then price the full run: "
            f"`{me} replay {file} --baseline <model now> --candidate <one model "
            "to try> --cap 1 --estimate`. Ask again before running it without --estimate")
    if found["saved_runs"]:
        run = found["saved_runs"][0]
        return (f"{shlex.quote(run['file'])} is a saved {run['tool']} run. Two runs, before and after the "
                f"change, can be compared for free with `{me} check --source "
                f"{run['tool']}`; see `{me} check --help`")
    if found["configs"]:
        return (f"{shlex.quote(found['configs'][0]['file'])} has not been run here. Run it on the model you use "
                "now and the one you want, save the results as JSON, then "
                f"`{me} check results.json --source promptfoo`")
    if found["unread"]:
        return (f"no test cases found, but {found['unread']} data file(s) were skipped because their name "
                "or folder holds a character that cannot be shown safely. If one holds your cases or "
                f"saved results, rename it or its folder and run `{me} start` again")
    own = [o for o in found.get("own_format", []) if o["looks_like"] != "agent log"]
    if (acts := [o for o in found.get("own_format", []) if o not in own]) and not own:
        return (f"{shlex.quote(acts[0]['file'])} looks like a log of what an agent did ({acts[0]['rows']} lines: "
                f"{', '.join(acts[0]['fields'])}). `{me} runs` reads such a log and finds things said but never done, the "
                f"same message sent twice, and a required check that was skipped. It reads one JSON object per run, like "
                f"{RUN_LINE}. Write a small script that turns each conversation into one. Every promise the agent makes in "
                f"words (\"I told the guide\") is a claim; leave its receipt_span_id null when no step did it. Then "
                f"`{me} runs --help` for the rest")
    if own:
        seen = "; ".join(f"{shlex.quote(o['file'])}, {o['rows']} rows ({', '.join(o['fields'])})" for o in own[:4]) + (
            "; and others" if len(own) > 4 else "")
        return (f"these look like your own test cases or results: {seen}. Read them first. Results of two versions on "
                f"the same cases can be compared for free, with no model called: score each answer with your own check, "
                f"write one line per case for each version, like {RESULT_LINE}, and run "
                f"`{me} check --scorer correct before.jsonl after.jsonl`. Keep what kind of case each one is as its "
                f"segment: a total can look fine while one kind gets worse. First find out what your own check lets "
                f"through: `{me} break --help`. To run the cases on another model, write them as {CASE_LINE}"
                + (f". Also, {shlex.quote(acts[0]['file'])} looks like a log of what an agent did: `{me} runs --help`" if acts else ""))
    if found["no_ai"] and not any(found[k] for k in ("models", "run_logs", "configs", "saved_runs")):
        # a customer asked for this answer (2026-12-29): the other answers are worth more when it exists
        return ("you may not need this yet. Nothing in this code mentions AI, and there are no test cases, no "
                "results and no log of what an agent did. Come back when one of these is true:\n"
                "1. An AI model writes, decides or sends something here, even when its name sits in a settings file "
                f"or in your host's settings, which this cannot see: `{me} skill` says where to begin\n"
                "2. A check of yours, AI or not, decides alone what reaches a person: "
                f"`{me} break --help` finds what it lets through\n"
                "Until then your own tests are enough")
    logs = ""
    if found["run_logs"]:
        logs = (f"`{me} runs {shlex.quote(found['run_logs'][0]['file'])}` reads your agent log for "
                "double sends and claims with nothing behind them")
    steps = [x for x in (
        _ending(found),
        logs,
        "If any code or prompt here decides that a message, record or answer is good enough, find "
        "out what it lets through. Save a few outputs it passes today, one per line, as "
        '{"id": "1", "input": {}, "output": "what went out"} in outputs.jsonl, wrap it as a '
        'command that reads those lines and prints {"row": 0, "passed": true} for each, and run '
        f"`{me} break outputs.jsonl --grader 'python3 grader.py'`",
        "" if logs else f"If agents act for you and keep a log: `{me} runs --help`",
        "If they write messages from records (quotes, invoices, replies): "
        f"`{me} facts --help`") if x]
    return ("there are no test cases here yet. What you can do now, free and with no key:\n"
            + "\n".join(f"{n}. {x}" for n, x in enumerate(steps, 1))
            + f"\nTo compare two models later, save about {need} real inputs with the right answer for "
            f"each, one JSON object per line in cases.jsonl, like {CASE_LINE}, and have a person "
            f"confirm the answers. `{me} skill` explains the rest and how to choose")


def row_fields(text: str) -> list[str]:
    """The field names of a file of rows: "expected_category" tells the reader what to rename.

    A name can be data, as in {"where is order 88 for jane@x": "30 days"}. So only a plain word is given, and only
    when at least three rows all carry it; a file that is one object gives nothing."""
    try:
        rows = json.loads(text)
    except ValueError:
        try:
            rows = [json.loads(x) for x in text.splitlines()[:50] if x.strip()]
        except ValueError:
            return []
    if not isinstance(rows, list) or len(rows := rows[:50]) < 3 or not all(isinstance(x, dict) for x in rows):
        return []
    return [k for k in rows[0] if re.fullmatch(r"[A-Za-z][A-Za-z_]{0,29}", k) and all(k in x for x in rows)][:12]


def checklist(out: dict) -> str:
    """``fit``'s lines for a person: what blocks, what was measured, and the names of what was not."""
    lines = out["lines"]
    said = [f"  {'blocks' if x['kind'] == 'blocker' else 'seen'}: {x['line']}: {x['says']}"
            for x in sorted(lines, key=lambda x: x["kind"] != "blocker") if x["kind"] != "not_measured"]
    for key, label in (("errored_cases", "errored"), ("missing_cases", "missing"),
                       ("not_in_manifest_cases", "in the results, not in the cases")):
        for x in lines:
            if ids := x.get(key):
                said.append(f"  {label}, the first {len(ids[:5])}: " + ", ".join(str(i)[:80] for i in ids[:5]))
    bare = [x["line"] for x in lines if x["kind"] == "not_measured"]
    return "\n".join(said + ([f"  not measured (--json says what each needs): {', '.join(bare)}"] if bare else []))


def fit_plain(out: dict) -> str:
    """The one line a person reads first, the way the verdict commands have one: the lead, then
    the first blocker in plain words."""
    first = next((x["says"] for x in out["lines"] if x["kind"] == "blocker"), "")
    if (bad := out.get("ungraded_examples")) and not out["graded"] and not out.get("results"):   # not "0 cases, add 111"
        return f"none of the {out['ungraded']} rows can be read as a case. The first: {bad[0][1]}. " + (
            f"Its fields are {', '.join(names)}. " if (names := out.get("first_row_fields")) else "") + f"A row looks like {CASE_LINE}"
    return f"{out['lead']}" + (f": {first}" if first else "") + (
        "" if out["blockers"] else f" ({out['graded']} cases, ready to replay)" if out["ready"] else
        " for these scores; there are no inputs here to replay")


def whole(r, seconds: float = 60, most: int = 20_000_000) -> bytes:
    """A reply read under ONE time limit. urlopen's own limit is for each read, so a page that arrives a few
    bytes at a time would never reach it."""
    end, parts, size = time.monotonic() + seconds, [], 0
    while True:
        try:
            part = r.read1(65536)
        except http.client.HTTPException as e:   # cut off half way: not an OSError by itself
            raise OSError(f"the page broke off: {type(e).__name__}") from e
        if not part:
            break
        parts.append(part)
        size += len(part)
        if time.monotonic() > end:
            raise OSError(f"the page was still arriving after {seconds:.0f} seconds")
        if size > most:
            raise OSError("the page is far larger than it should be")
    return b"".join(parts)


def catalogue(more: str = "") -> list[dict]:
    """OpenRouter's public model list, of models that write text unless ``more`` asks for others. No key is sent."""
    req = urllib.request.Request(MODELS_URL + more, headers={"User-Agent": "margin-referee"})
    with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310 (fixed https URL)
        rows = json.loads(whole(r)).get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the public model list came back empty")
    return rows


def _price(row: dict, in_out: float = 3, cached: float = 0) -> Optional[float]:
    """USD per million tokens at ``in_out`` input tokens to one output, ``cached`` of the input
    (0 to 1) read from cache, or None when not listed. No cached price listed: billed as fresh."""
    p = row.get("pricing") or {}
    try:
        fresh = float(p["prompt"])
        read = float(p.get("input_cache_read") or fresh)
        cost = (in_out * ((1 - cached) * fresh + cached * read) + float(p["completion"])) \
            / (in_out + 1) * 1e6
    except (KeyError, TypeError, ValueError):
        return None
    return cost if cost > 0 else None


def _same(name: str) -> str:
    """``claude-haiku-4-5-20251001`` and ``claude-haiku-4.5`` are one model."""
    return re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2})$", "", name).replace(".", "-")


def _find(rows: list[dict], model: str) -> Optional[dict]:
    """The row for ``provider/model``, or for a bare name only one provider has."""
    def named(r):
        return r["id"] if "/" in model else r["id"].split("/")[-1]
    hits = [r for r in rows if named(r) == model] or \
        [r for r in rows if _same(named(r)) == _same(model)]
    return hits[0] if len(hits) == 1 else None


def suggest(rows: list[dict], model: str, *, limit: int = 2, any_price: bool = False,
            in_out: float = 3, cached: float = 0, ends: Optional[str] = None,
            named: tuple = ()) -> dict:
    """Up to ``limit`` models to try against ``model``: its own lab's newest, then the newest from
    others, one per lab, from the known labs, text answers, no listed end date, and no dearer than
    ``model`` unless ``any_price``.
    ``model`` having an end date of its own also lifts the price rule: it has to be replaced.
    ``ends`` is that date when its maker has announced one the public list does not carry, and
    ``named`` the replacements the maker names: they come first, and with one to try the rest keep to
    the price rule.
    Which model is dearer depends on the traffic, so ``in_out`` and ``cached`` describe it."""
    if not 0 < in_out < float("inf") or not 0 <= cached <= 1:
        raise ValueError("--in-out must be above 0, and --cached a percentage from 0 to 100")
    base = _find(rows, model)
    if base is None:
        raise ValueError(f"{model!r} is not in OpenRouter's public list; use its "
                         "provider/model name from https://openrouter.ai/models")
    ends, price = ends or base.get("expiration_date"), _price(base, in_out, cached)
    out, labs, own = [], set(), base["id"].split("/")[0]
    for name in named:
        r = _find(rows, f"{own}/{name}")
        if r and len(out) < limit and (cost := _price(r, in_out, cached)) is not None:
            labs.add(own)
            out.append({"model": r["id"], "usd_per_mtok": round(cost, 4), "named_by_its_maker": True})
    by_maker = bool(out)
    capped = price is not None and not any_price and (not ends or by_maker)
    for r in sorted(rows, key=lambda r: (r["id"].split("/")[0] != own, -(r.get("created") or 0))):
        lab, _, name = r["id"].partition("/")
        cost = _price(r, in_out, cached)
        if len(out) == limit:
            break
        if (lab not in LABS or lab in labs or ":" in name or _NOT_CHAT.search(name)
                or r["id"] == base["id"] or r.get("expiration_date") or cost is None
                or (r.get("created") or 0) <= (base.get("created") or 0)
                or (capped and cost > price)
                or (r.get("architecture") or {}).get("output_modalities") != ["text"]):
            continue
        labs.add(lab)
        out.append({"model": r["id"], "usd_per_mtok": round(cost, 4)})
    return {"model": base["id"], "ends": ends,
            "usd_per_mtok": None if price is None else round(price, 4), "try": out,
            "cases_needed": stats.gate_floor(max(1, len(out))),
            "basis": ("the replacement its maker names, then " if by_maker else "") + "the same lab's newest, then the newest from others"
                     + (", no dearer than what you run now" if capped else "")
                     + f"; price is {in_out:g} input tokens to one output"
                     + (f", {cached:.0%} of input read from cache" if cached else "")
                     + ". Quality is not judged here"}
