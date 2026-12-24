"""``start``: what a repository already has to check an AI change with, and the next command.
``suggest``: which models to try against the one it runs today.

``start`` reads files on this machine only: no model is called, nothing is sent and nothing is
written. ``suggest`` downloads OpenRouter's public model list, which needs no key. Neither one
judges a model: that is what ``replay`` and ``check`` are for.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import urllib.request
from collections import Counter
from typing import Optional

from margin_referee import cases, stats

MODELS_URL = "https://openrouter.ai/api/v1/models"
#: Folders that hold other people's code or build output.
SKIP = {"node_modules", "venv", "env", "dist", "build", "target", "vendor", "site-packages",
        "__pycache__"}
MAX_FILES, MAX_BYTES = 20_000, 20_000_000
CODE = {".py", ".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs", ".go",
        ".rb", ".java", ".kt", ".rs", ".cs",
        ".php", ".yaml", ".yml", ".toml", ".json"}
_MODEL = re.compile(r"""["'`:=\s/](gpt-\d[\w.\-]*|o[134](?:-mini|-pro)?|claude-[\w.\-]*\d[\w.\-]*|"""
                    r"""gemini-\d[\w.\-]*)(?=["'`\s,;)\]}]|$)""", re.M)
#: The labs a suggestion may come from; the public list also carries many tiny and free models.
LABS = ("openai", "anthropic", "google", "mistralai", "meta-llama", "deepseek", "qwen", "x-ai",
        "z-ai", "moonshotai")
_NOT_CHAT = re.compile(r"preview|guard|audio|image|embed|transcribe|tts|search|realtime|codex|cyber|latest")
CASE_LINE = '{"id": "refund-1", "input": "what the model is sent", "check": "contains", ' \
            '"expected": "the right answer"}'


def _files(root: pathlib.Path, found: dict):
    """Files under ``root`` in a stable order, without hidden or vendored folders. A file that
    could matter but whose name we will not print is only counted, in ``found["unread"]``: the
    name is the repository's text and an agent reads what we print."""
    n = 0
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith("."))
        for name in sorted(names):
            n += 1
            if n > MAX_FILES:
                return
            path = pathlib.Path(folder, name)
            if not str(path.relative_to(root)).isprintable():   # a line break in a name could pose as our text
                if path.suffix.lower() in {".jsonl", ".json", ".eval"} or name.startswith("promptfooconfig"):
                    found["unread"] += 1
                continue
            try:
                if path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BYTES:
                    yield path
            except OSError:
                continue


def _saved_run(path: pathlib.Path, text: str) -> Optional[str]:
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


def look(root: pathlib.Path) -> dict:
    """What is here: case files with how many rows can be graded, saved eval runs, eval configs
    that have not been run, and the model names in the code."""
    found: dict = {"cases": [], "saved_runs": [], "configs": [], "models": [], "unread": 0}
    models: Counter = Counter()
    for path in _files(root, found):
        name = str(path.relative_to(root))
        suffix = path.suffix.lower()
        if path.name.startswith("promptfooconfig."):
            found["configs"].append({"file": name, "tool": "promptfoo"})
        if suffix == ".eval":
            found["saved_runs"].append({"file": name, "tool": "inspect"})
        if suffix != ".jsonl" and suffix not in CODE:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if suffix == ".jsonl":
            try:
                graded = len(cases.parse(text).cases)
            except Exception:  # noqa: BLE001 - any .jsonl may be here; one we cannot read is not ours
                continue
            if graded:
                found["cases"].append({"file": name, "cases": graded})
            continue
        tool = _saved_run(path, text) if suffix == ".json" else None
        if tool:
            found["saved_runs"].append({"file": name, "tool": tool})
        elif "lock" not in path.name:
            models.update(set(_MODEL.findall(text)))
    found["cases"].sort(key=lambda c: -c["cases"])
    found["models"] = [{"model": m, "files": n} for m, n in models.most_common(5)]
    return found


def _me() -> str:
    """How the person can run this tool again: ``uvx`` leaves nothing on their PATH. uv names
    itself in ``UV`` for whatever it runs."""
    return "uvx margin-referee" if os.environ.get("UV") else "margin-referee"


def next_step(found: dict) -> str:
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
    return (f"there are no test cases here yet. Save about {need} real inputs with the right "
            f"answer for each, one JSON object per line in cases.jsonl, like {CASE_LINE}. Have a "
            f"person confirm the answers, then run `{me} start` again")


def catalogue() -> list[dict]:
    """OpenRouter's public model list. No key is sent."""
    req = urllib.request.Request(MODELS_URL, headers={"User-Agent": "margin-referee"})
    with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310 (fixed https URL)
        rows = json.load(r).get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the public model list came back empty")
    return rows


def _price(row: dict) -> Optional[float]:
    """USD per million tokens at three input tokens to one output, or None when not listed."""
    p = row.get("pricing") or {}
    try:
        cost = (3 * float(p["prompt"]) + float(p["completion"])) / 4 * 1e6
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


def suggest(rows: list[dict], model: str, *, limit: int = 2, any_price: bool = False) -> dict:
    """Up to ``limit`` models to try against ``model``: its own lab's newest, then the newest from
    others, one per lab, from the known labs, text answers, no listed end date, and no dearer than
    ``model`` unless ``any_price``.
    ``model`` having an end date of its own also lifts the price rule: it has to be replaced."""
    base = _find(rows, model)
    if base is None:
        raise ValueError(f"{model!r} is not in OpenRouter's public list; use its "
                         "provider/model name from https://openrouter.ai/models")
    ends, price = base.get("expiration_date"), _price(base)
    capped = price is not None and not any_price and not ends
    out, labs, own = [], set(), base["id"].split("/")[0]
    for r in sorted(rows, key=lambda r: (r["id"].split("/")[0] != own, -(r.get("created") or 0))):
        lab, _, name = r["id"].partition("/")
        cost = _price(r)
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
            "basis": "the same lab's newest, then the newest from others"
                     + (", no dearer than what you run now" if capped else "")
                     + "; price is three input tokens to one output. Quality is not judged here"}
