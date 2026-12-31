"""``fields``: two document readers against the right answers, value by value.

An average over documents hides the one bill whose total is wrong. This marks every value and names the
documents that got worse. Any reader's output will do. No model is called and nothing leaves the machine.

    margin-referee fields truth/ old/ new/        two readers, or two versions of one
    margin-referee fields truth/ reader/          one reader

Each is a folder with one JSON file for each document, named alike, or a file of JSON lines
{"id": "bill-7", "fields": {"total": 41.5, "due": null}}. Lists and objects inside are compared too.

* right      the same value. 41.5, 41.50 and "41.50" are the same, and so are 1200 and "1,200"; "007" and 7 are
             not, nor are "$5", "(5)" or "1e3" and their numbers. A comma is never a decimal point. Capitals count.
             Spaces are evened out.
* wrong      another value
* missing    nothing where there is a value: null, empty, or the field left out
* made up    a value where the right answer is nothing, and every value of a row the right list does not have

A field name the truth does not use is not judged, and is counted. A document counts as right when every value
is. A line may say "flagged": true when the reader itself asked for a person: a mistake it flagged is
counted apart from one nobody was warned about.

With two readers the last lines are `check`'s verdict on the documents, with its exit code: 0 holds up, 1 got
worse, 2 cannot say. --strict also exits 1 when any value was right and no longer is, or a silent mistake is new.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import pathlib
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from decimal import Decimal

from margin_referee import files, short

MARKS = ("right", "wrong", "missing", "made up")
NUMBER = re.compile(r"-?(0|[1-9]\d*|[1-9]\d{0,2}(,\d{3})+)(\.\d+)?")   # no leading zero: that is a code, not a number


def read(path: str) -> tuple:
    """{document: (fields by path, the lists in it, flagged)}, and what in the folder was not read."""
    p, out, skipped = pathlib.Path(path), {}, []
    rows = []
    if p.is_dir():
        for f in sorted(p.iterdir()):
            if f.is_file() and f.suffix.lower() == ".json":
                rows.append((f.stem, f.name, {"fields": json_of(files.text(f), f.name)}))
            elif not f.name.startswith("."):
                skipped.append(f.name + ("/" if f.is_dir() else ""))
    else:
        for n, line in enumerate(files.text(path).splitlines(), 1):
            if line.strip():
                row = json_of(line, f"{path} line {n}")
                if not isinstance(row, dict) or row.get("id") in (None, ""):
                    raise ValueError(f"{path} line {n} has no \"id\"")
                rows.append((str(row["id"]), f"{path} line {n}", row))
    for name, where, row in rows:
        if not isinstance(row.get("fields"), dict) or row.get("flagged") not in (None, True, False):
            raise ValueError(f"{where}: needs an object of fields"
                             + ("" if p.is_dir() else ', {"id", "fields": {...}}, and "flagged" is true or false'))
        if name in out:
            raise ValueError(f"{where}: document {name} is there twice")
        lists: dict = {}
        out[name] = (dict(flat(row["fields"], (), lists)), lists, bool(row.get("flagged")))
    if not out:
        raise ValueError(f"no documents in {path}")
    return out, skipped


def json_of(text: str, where: str):
    def once(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("one name is there twice in the same object")
        return dict(pairs)

    def never(word):
        raise ValueError(f"{word} is not a value")
    try:
        return json.loads(text, parse_float=Decimal, parse_int=Decimal, parse_constant=never, object_pairs_hook=once)
    except json.JSONDecodeError:
        raise ValueError(f"{where} is not JSON") from None
    except (ValueError, ArithmeticError, RecursionError) as exc:
        raise ValueError(f"{where}: {exc}") from None


def flat(x, at: tuple, lists: dict):
    """Every value with its path, ("lines", 2, "amount"). An empty list or object is nothing."""
    # ponytail: list items pair by position, so one skipped row makes the later ones wrong too. Pair by content if it bites.
    if isinstance(x, list):
        lists[at] = len(x)
    if isinstance(x, dict) and x:
        for k, v in x.items():
            yield from flat(v, (*at, k), lists)
    elif isinstance(x, list) and x:
        for i, v in enumerate(x, 1):
            yield from flat(v, (*at, i), lists)
    else:
        yield at, x


def written(path: tuple) -> str:
    return "".join(f"[{k}]" if isinstance(k, int) else f".{k}" for k in path).lstrip(".") or "the whole document"


def value(x):
    """What is compared: a number, a text with its spaces evened out, or None for nothing."""
    if isinstance(x, (bool, int, Decimal)):
        return x if isinstance(x, bool) else Decimal(x)
    text = " ".join(unicodedata.normalize("NFC", str(x)).split()) if x not in (None, [], {}) else ""
    return Decimal(text.replace(",", "")) if NUMBER.fullmatch(text) else text or None


def mark(want, got) -> str:
    a, b = value(want), value(got)
    if a is None:
        return "right" if b is None else "made up"
    if b is None:
        return "missing"
    return "right" if type(a) is type(b) and a == b else "wrong"


def judge(truth: dict, run: dict) -> dict:
    """{document: {"marks": {path: mark}, "flagged", "extra": paths the truth does not use}}"""
    out = {}
    for name, (want, lists, _) in truth.items():
        if name not in run:
            continue
        got, _, flagged = run[name]
        filled = [f for f in got if value(got[f]) is not None]
        inside = {f[:i] for f in filled for i in range(len(f))}      # paths that hold a list or an object with something in it
        marks, extra = {}, []
        for f, v in want.items():
            # a list or an object where one value belongs is something, not nothing
            marks[f] = mark(v, got.get(f)) if f not in inside else "wrong" if value(v) is not None else "made up"
        for f in filled:
            if f in want or any(f[:i] in want for i in range(len(f))):
                continue
            row = any(isinstance(k, int) and k > lists.get(f[:i], k) for i, k in enumerate(f))
            if row:
                marks[f] = "made up"
            else:
                extra.append(f)
        out[name] = {"marks": marks, "flagged": flagged, "extra": extra}
    return out


def count(judged: dict) -> dict:
    marks = Counter(m for d in judged.values() for m in d["marks"].values())
    bad = {n: d for n, d in judged.items() if set(d["marks"].values()) - {"right"}}
    return {"documents": len(judged), "documents_right": len(judged) - len(bad),
            "documents_wrong_and_flagged": sum(d["flagged"] for d in bad.values()),
            "documents_wrong_and_nobody_warned": sorted(n for n, d in bad.items() if not d["flagged"]),
            "values": {m: marks[m] for m in MARKS}, "values_not_in_the_truth": sum(len(d["extra"]) for d in judged.values())}


def compare(truth: dict, old: dict, new: dict, a: dict, b: dict) -> dict:
    lost, won = [], 0
    for n in truth:
        if n not in a or n not in b:
            continue
        for f in {**a[n]["marks"], **b[n]["marks"]}:      # a made-up row is in one of them only; without it, that was right
            before, now = a[n]["marks"].get(f, "right"), b[n]["marks"].get(f, "right")
            won += before != "right" == now
            if before == "right" != now:
                lost.append({"document": n, "field": written(f), "should_be": shown(truth[n][0].get(f)),
                             "is_now": shown(new[n][0].get(f)), "mark": now})
    silent = set(count(a)["documents_wrong_and_nobody_warned"])
    return {"lost": lost, "won": won, "silent_now": [n for n in count(b)["documents_wrong_and_nobody_warned"] if n not in silent]}


def shown(x):
    """A number as JSON can carry it exactly, else its own text: two long numbers must not look alike."""
    if not isinstance(x, Decimal):
        return x
    if x == x.to_integral_value() and abs(x) < 10 ** 15:
        return int(x)
    return float(x) if len(x.as_tuple().digits) <= 15 and abs(x.adjusted()) < 300 else str(x)


def rows(judged: dict) -> str:
    return "".join(json.dumps({"id": n, "input": n, "scores": {"right": int(set(d["marks"].values()) <= {"right"})}}) + "\n"
                   for n, d in judged.items())


def verdict(a: dict, b: dict) -> tuple:
    """`check` itself, on documents fully right or not."""
    from margin_referee import cli
    with tempfile.TemporaryDirectory() as t:
        paths = [pathlib.Path(t, n) for n in ("old.jsonl", "new.jsonl")]
        for p, x in zip(paths, (a, b)):
            p.write_text(rows(x))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["check", *map(str, paths), "--scorer", "right", "--short"])
    return code, out.getvalue().strip()


def said(name: str, c: dict) -> list:
    v, silent = c["values"], c["documents_wrong_and_nobody_warned"]
    out = [f"{name}: {c['documents_right']:,} of {c['documents']:,} documents fully right. Values: "
           + ", ".join(f"{v[m]:,} {m}" for m in MARKS) + "."]
    if silent:
        out.append(f"  Wrong and nobody warned: {short.some(silent)}.")
    if c["values_not_in_the_truth"]:
        out.append(f"  Not judged, because the right answers do not list them: {short.count(c['values_not_in_the_truth'], 'value')}.")
    return out


def main(a) -> int:
    try:
        paths = [p for p in (a.truth, a.reader, a.new) if p]
        (truth, *runs), skipped = zip(*(read(p) for p in paths))
        for path, run in zip(paths[1:], runs):
            if stray := sorted(set(run) - set(truth)):
                raise ValueError(f"{len(stray)} documents in {path} have no right answers, such as {stray[0]}")
    except (OSError, ValueError) as exc:
        print(f"fields: {exc}", file=sys.stderr)
        return 3
    judged = [judge(truth, r) for r in runs]
    gone = [sorted(set(truth) - set(r)) for r in runs]
    r = {"readers": [{**count(j), "documents_not_read": g} for j, g in zip(judged, gone)]}
    code, out = 0, []
    r["not_read_as_documents"] = {p: x for p, x in zip(paths, skipped) if x}
    for p, x in r["not_read_as_documents"].items():
        out.append(f"Not read in {p}, only .json files are: {short.some(x)}.")
    for name, c, g in zip(("Reader",) if len(runs) == 1 else ("Before", "Now"), r["readers"], gone):
        out += said(name, c) + ([f"  Not read at all: {short.some(g)}."] if g else [])
    if len(runs) == 2:
        r["change"] = c = compare(truth, *runs, *judged)
        code, words = verdict(*judged)
        for x in c["lost"][:a.show]:
            out.append(f"was right, now {x['mark']}: {x['document']} {x['field']}: should be {json.dumps(x['should_be'], ensure_ascii=False)}, "
                       f"is {json.dumps(x['is_now'], ensure_ascii=False)}")
        if len(c["lost"]) > a.show:
            out.append(f"and {len(c['lost']) - a.show:,} more values lost (--show {len(c['lost'])} lists them all)")
        out.append(f"Values lost: {len(c['lost']):,}. Values gained: {c['won']:,}.")
        out.append(words)
        r["verdict"], r["verdict_exit"] = words, code
        if a.strict and (c["lost"] or c["silent_now"]):
            code = 1
    if any(gone) and code == 0:
        code = 2
        out.append("Some documents were not read, so this is not a pass.")
    r["exit"] = code
    print(json.dumps(r, indent=1, ensure_ascii=False) if a.json else "\n".join(out))
    return code


def add_command(sub) -> None:
    p = sub.add_parser("fields", help="two document readers against the right answers: every value right, wrong, missing or "
                       "made up, and which documents got worse (free, no network)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="exit codes: one reader 0; two readers as `check`: 0 holds up, 1 got worse, 2 cannot say; "
                              "2 when a document was not read; 3 a file it could not use")
    p.add_argument("truth", help="the right answers")
    p.add_argument("reader", help="what a reader returned; with two, the one you run now")
    p.add_argument("new", nargs="?", help="what the other reader returned")
    p.add_argument("--strict", action="store_true", help="exit 1 when any value was right and no longer is, or a silent mistake is new")
    p.add_argument("--show", type=int, default=20, metavar="N", help="how many lost values to list (default 20)")
    p.add_argument("--json", action="store_true")
