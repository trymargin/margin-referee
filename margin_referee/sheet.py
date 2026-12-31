"""A spreadsheet of scored cases, saved as CSV or TSV, for ``check``: one row a case, a column that names the case and one that scores it.

The website's two-file box reads files by the same rules (web/lib/scoredFile.ts, held to the same answers by
tests/test_sheet_parity.py). Where the box asks a person, this stops and names the option to add: a guess about what "yes"
means once turned "hallucinated: yes" into a pass."""
from __future__ import annotations

import csv
import io
import math
import pathlib
import re
from typing import Optional

SUFFIXES = (".csv", ".tsv")
_X = re.I
PASS = re.compile(r"(pass|passed|true|yes|y|correct|right|ok|good|success|succeeded|✓|✔️?|✅|s[ií]|ja|tak|oui|sim|aprobado|aprovado|correcto|correto|"
                  r"bestanden|richtig|zaliczon[aey]|poprawn[aey])", _X)
FAIL = re.compile(r"(fail|failed|false|no|n|not ok|bad|incorrect|wrong|failure|✗|✘|❌|nein|nie|non|não|reprobado|reprovado|incorrecto|incorreto|"
                  r"durchgefallen|nicht bestanden|nicht ok|falsch|niezaliczon[aey]|niepoprawn[aey])", _X)
NONE = re.compile(r"(|-|n/?a|null|none|nan|error|skipped|tbd|pending|\?+)", _X)
#: Passed or failed under any column name. "yes", "correct" and 1 depend on the column: "bug found: correct" is not good.
SURE = re.compile(r"(pass|passed|fail|failed|✓|✔️?|✅|✗|✘|❌|bestanden|nicht bestanden|durchgefallen|zaliczon[aey]|niezaliczon[aey]|aprobado|aprovado|"
                  r"reprobado|reprovado)", _X)
ID = re.compile(r"(id|case|case[ _-]?name|test|test[ _-]?name|key|name|number|no\.?|nr\.?|lp\.?|n°|#|row|caso|fall|przypadek)"
                r"|(.*[ _.-])?(case|test|example|item|record|question)[ _.-]?(id|no|nr|number)", _X)
ASKED = re.compile(r"(input|inputs|question|prompt|q|query|message|request|task|instruction|(customer|user|client|test)([ _-]?s)?[ _-]?(input|message|question|prompt|query|request)|frage|anfrage|pregunta|consulta|"
                   r"pergunta|pytanie)", _X)
PART = re.compile(r"(segment|category|topic)", _X)
TOTALS = re.compile(r"(grand )?(totals?|sum|average|avg|mean|overall|gesamt|summe|suma|razem|promedio)( (passed|failed|pass rate|rate|scores?|cases|correct|accuracy|rows|count|results?|points))*"
                    r"( ?\(n ?= ?\d+\))?\s*[:.]?(\s*\d+([.,]\d+)?\s*(/\s*\d+|%)|: *\d+([.,]\d+)?)?", _X)
COUNTER = re.compile(r"(row|number|no\.?|nr\.?|lp\.?|n°|#)", _X)
GOOD = frozenset("correct correctness accuracy accurate pass passed passes success ok okay good score result results grade verdict rating stars points "
                 "marks agreed approved quality correcto aprobado resultado puntuacion richtig bestanden ergebnis bewertung punkte poprawne poprawna "
                 "wynik ocena".split())
PLAIN = frozenset("bot answer answers reply response client customer reviewer judge human manual auto final overall is was the a of out it our my eval "
                  "test case ai".split())


def plainly_good(name: str) -> bool:
    """More is better only where every word of the column's name says so or says nothing. A list of bad words is never long enough."""
    words = re.findall(r"[^\W\d_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower())
    return any(w in GOOD for w in words) and all(w in GOOD or w in PLAIN for w in words)


def text_of(path: str) -> str:
    raw = pathlib.Path(path).read_bytes()
    if raw[:2] == b"PK":
        raise ValueError(f"{path} is an Excel workbook. Save the sheet as CSV and give that")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def _totals(row: list[str]) -> bool:
    """A sheet's own last line ("Total, 41/50"), never a case: "sum-01", "sum of two numbers", or a plain "mean" that passed. Until
    0.1.90 those were dropped in silence, and a loss among them read as "not worse". In doubt it is a case: an extra row is seen."""
    first, *rest = [c for c in row if c]
    case = any(PASS.fullmatch(c) or FAIL.fullmatch(c) or c in ("0", "1") for c in rest) or (not rest and first.isalpha() and len(row) > 1 and bool(row[0]))
    return bool(TOTALS.fullmatch(first)) and not case


def rows_of(text: str, path: str = "the sheet", left: Optional[list] = None) -> tuple[list[dict], bool]:
    """The rows by column name, and whether a comma is the decimal mark (it is where semicolons part the cells)."""
    bare, within = [], False
    for c in text[:20_000]:
        if c == '"':
            within = not within
        elif not within:
            bare.append(c)
    first = [x for x in re.split(r"\r\n|\n|\r", "".join(bare)) if x.strip()][:10]
    cut = max(",;\t", key=lambda d: (sum(d in x for x in first), -",;\t".index(d)))
    if text.count('"') % 2:
        raise ValueError(f"{path}: a quote mark is opened and never closed, so the rows cannot be told apart. Save it as CSV again")
    csv.field_size_limit(max(csv.field_size_limit(), len(text) + 1))   # an answer can be longer than the default allows
    try:
        lines = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text, newline=""), delimiter=cut) if any(c.strip() for c in r)]
    except csv.Error as exc:
        raise ValueError(f"{path} cannot be read as a sheet: {exc}") from None
    wide = [i for i, r in enumerate(lines) if sum(map(bool, r)) > 1]
    known = [i for i in wide if i < 6 and any(not FAIL.fullmatch(c) and (ID.fullmatch(c) or ASKED.fullmatch(c) or plainly_good(c)) for c in lines[i])]
    if not wide:
        raise ValueError(f"{path} has no row with two cells, so it is not a table of cases")
    top = (known or wide)[0]   # a title can stand above the column names
    names, body = lines[top], [r for r in lines[top + 1:] if r != lines[top]]
    if twice := next((n for i, n in enumerate(names) if n and n in names[:i]), None):
        raise ValueError(f'{path}: two columns are called "{twice}". Give each its own name')
    if any(any(r[len(names):]) for r in body):
        raise ValueError(f"{path}: a row has more cells than the first row has names. Save it as CSV again, with a name on every column")
    i = len(body) - 1
    at = lambda r, k: r[k] if k < len(r) else ""  # noqa: E731
    cases = [r for r in body if not TOTALS.fullmatch(next(c for c in r if c))]
    named = [k for k, n in enumerate(names) if (ID.fullmatch(n) or ASKED.fullmatch(n)) and cases and all(at(r, k) for r in cases)]
    while i > 0 and TOTALS.fullmatch(name := next(c for c in body[i] if c)):   # "Total, 150" stands above "Average, 1"
        whole = all(at(body[i], k) for k in named)   # a footer leaves the id or the question blank, a case fills both
        if not whole or (_totals(body[i]) and len(named) < 2):
            body.pop(i)
            if left is not None:
                left.insert(0, name)
        i -= 1
    if not body:
        raise ValueError(f"{path} has no rows under the column names")
    return [dict(zip(names, r + [""] * (len(names) - len(r)))) for r in body], cut == ";"


def number(cell: str, commas: bool) -> Optional[float]:
    if m := re.fullmatch(r"(\d+)\s?/\s?(\d+)", cell):
        return int(m[1]) / int(m[2]) if int(m[2]) else None
    m = re.fullmatch(r"(-?\d*\.?\d+)\s?(%?)", cell.replace(",", ".", 1) if commas else cell)
    got = float(m[1]) / (100 if m[2] else 1) if m else None
    return got if got is not None and math.isfinite(got) else None


def _column(rows: list[dict], want: str, path: str) -> str:
    for c in rows[0]:
        if c == want or c.strip().lower() == want.strip().lower():
            return c
    raise ValueError(f'{path} has no column "{want}". It has: {", ".join(c or "(no name)" for c in rows[0])}')


def _names(rows: list[dict], path: str, given: str) -> tuple[Optional[str], Optional[str]]:
    """The column that names each case, and the one that holds what was asked."""
    if given:
        return _column(rows, given, path), None
    full = [c for c in rows[0] if c and all(r[c] for r in rows)]
    asked = next((c for c in full if ASKED.fullmatch(c)), None)
    ids = [c for c in full if ID.fullmatch(c)]
    one = next((c for c in ids if len({r[c] for r in rows}) == len(rows) or (not asked and len({r[c] for r in rows}) > 1)), None)
    if not one and not asked:
        raise ValueError(f'{path}: which column names each case? Add --id-column NAME, the same in both files. It has: {", ".join(filter(None, rows[0]))}')
    return one, asked


def side(path: str, scorer: str, a, given: Optional[float], notes: Optional[list] = None, left: Optional[list] = None) -> tuple[list[dict], float]:
    """One side's cases as ``check`` reads them, scored 0 to 1, and the highest part-score, or 0 where there is only pass and
    fail. What a person should know and need not stop for goes to ``notes``."""
    notes, left = [] if notes is None else notes, [] if left is None else left
    rows, commas = rows_of(text_of(path), path, left)
    if left:
        notes.append(f'{path}: left out as totals at the end: {", ".join(x[:40] for x in left)}. If one is a case, give it another id')
    col = _column(rows, scorer, path)
    one, asked = _names(rows, path, a.id_column or "")
    part = next((c for c in rows[0] if PART.fullmatch(c) and c != col), None)
    if one and COUNTER.fullmatch(one) and not a.id_column and (named := next((c for c in rows[0] if c.lower() == "id"), None)):
        notes.append(f'{path}: cases are matched by "{one}". If the rows are not in the same order in both files, add --id-column {named}')
    says = {w.strip().lower(): v for words, v in ((a.pass_words, 1.0), (a.fail_words, 0.0)) for w in (words or "").split(",") if w.strip()}
    if both := {w.strip().lower() for w in (a.pass_words or "").split(",")} & {w.strip().lower() for w in (a.fail_words or "").split(",")} - {""}:
        raise ValueError(f"{', '.join(sorted(both))} cannot mean both a pass and a fail")
    way = "higher" if a.higher_is_better else "lower" if a.lower_is_better else "higher" if plainly_good(col) else ""
    got, unknown, turns = [], [], []
    for r in rows:
        x = r[col]
        if x.lower() in says:
            got.append((says[x.lower()], True))
        elif NONE.fullmatch(x):
            got.append((None, True))
        elif PASS.fullmatch(x) or FAIL.fullmatch(x):
            got.append((float(bool(PASS.fullmatch(x))), bool(SURE.fullmatch(x))))
            turns += [] if SURE.fullmatch(x) else [x]
        elif (n := number(x, commas)) is not None:
            got.append((n, False))
            turns.append(x)
        else:
            got.append((None, True))
            unknown += [x] if x not in unknown else []
    if unknown and not says:
        raise ValueError(f'{path}: "{col}" holds words we do not know: {", ".join(unknown[:6])}{" and more" if len(unknown) > 6 else ""}. Say which mean a '
                         "pass and which a fail: --pass-words A,B --fail-words C. A word in neither leaves its case without a score")
    if unknown:
        notes.append(f'{path}: {sum(r[col] in unknown for r in rows)} rows say {", ".join(unknown[:6])}, which is in neither --pass-words nor --fail-words, '
                     "so those cases have no score")
    if any("%" in r[col] for r in rows) and any(n is not None and n > 1 for n, _ in got):
        raise ValueError(f'{path}: "{col}" holds both percentages and plain numbers above 1, so one pass mark cannot fit both')
    if again := len(rows) - len({r[one or asked] for r in rows}):
        notes.append(f"{path}: {again} rows repeat a case; it passes only if every one passed, and each one counts too")
    if turns and not way:
        raise ValueError(f'{path}: in "{col}", does yes, 1 or a high number mean the case passed? Add --higher-is-better if it does, '
                         "or --lower-is-better if it is bad news")
    parts = any(n not in (None, 0.0, 1.0) for n, _ in got)
    if parts and given is None:
        nums = [n for n, _ in got if n is not None]
        raise ValueError(f'{path}: "{col}" runs from {min(nums):g} to {max(nums):g}. From where does a case pass? Add --threshold N')
    out = []
    for r, (n, sure) in zip(rows, got):
        if n is not None and not sure and parts:
            n = float(n <= given if way == "lower" else n >= given)
        elif n is not None and not sure and way == "lower":
            n = 1.0 - n
        out.append({**({"id": r[one], "dataset_record_id": r[one]} if one else {}), **({"input": r[asked]} if asked else {}),
                    "scores": {} if n is None else {scorer: n}, **({"metadata": {"segment": r[part]}} if part and r[part] else {})})
    return out, max(n for n, _ in got if n is not None) if parts else 0.0


def part_scores(sides, scorer: str) -> int:
    """How many scores are neither 0 nor 1: at the default mark they are fails, and nobody was told (2026-12-27)."""
    return sum(isinstance(s := (e.get("scores") or {}).get(scorer), float) and 0.0 < s < 1.0 for side_ in sides for e in side_
               if isinstance(e.get("scores"), dict))


def unread(a) -> str:
    """The options that only a sheet reads, when they are given for something else: ignored, one of them turned a verdict round."""
    return ", ".join("--" + n.replace("_", "-") for n in ("id_column", "candidate_scorer", "higher_is_better", "lower_is_better", "pass_words",
                                                             "fail_words") if getattr(a, n, None))


def _also_total(path: str, cases: list[dict], left_there: list, notes: list) -> None:
    """"Average, 1" where every case passed, beside "Average, 0.99" in the other file: the same footer, not a case only one file has."""
    names = {x.lower() for x in left_there}
    name = lambda e: str(e.get("id") or e.get("input") or "")  # noqa: E731
    while len(cases) > 1 and name(cases[-1]).lower() in names and all(e["scores"] == cases[-1]["scores"] for e in cases[:-1]):
        notes.append(f'{path}: "{name(cases.pop())[:40]}" was left out too, since it is a total in the other file')


def pair(a, given: Optional[float], notes: list) -> tuple[tuple[list[dict], list[dict]], str]:
    """Both sides of ``check`` and how the column was read, or a ``ValueError`` that says what to add or change."""
    other = a.candidate_scorer or a.scorer
    if a.higher_is_better and a.lower_is_better:
        raise ValueError("--higher-is-better and --lower-is-better cannot both be true")
    if a.baseline == a.candidate and other == a.scorer:
        raise ValueError(f'both sides are the column "{a.scorer}" of one sheet, so there is nothing to compare. Name the change\'s with --candidate-scorer')
    if a.also_at or a.second_scorer:
        raise ValueError("--also-at and --second-scorer do not read a sheet: run check again with another --threshold or --scorer")
    if a.candidate_scorer and a.candidate_scorer != a.scorer and plainly_good(a.scorer) != plainly_good(other) and not (a.higher_is_better or a.lower_is_better):
        raise ValueError(f'"{a.scorer}" and "{other}" may not measure the same thing: say --higher-is-better if more is better in both')
    gone: tuple[list, list] = ([], [])
    (old, high), (new, high2) = side(a.baseline, a.scorer, a, given, notes, gone[0]), side(a.candidate, other, a, given, notes, gone[1])
    for path, mine, theirs in ((a.baseline, old, gone[1]), (a.candidate, new, gone[0])):
        _also_total(path, mine, theirs, notes)
    if (high > 1) != (high2 > 1):
        raise ValueError(f"one side holds numbers above 1 and the other pass or fail, so {a.scorer!r} is not one score in both")
    if high or high2:
        if len(all_ := {v for e in (*old, *new) for v in e["scores"].values()}) == 1:
            notes.append(f"at {given:g} every case on both sides {'passes' if 1.0 in all_ else 'fails'}, so this says nothing of changes "
                         f"{'above' if (1.0 in all_) != a.lower_is_better else 'below'} that mark")
    elif given is not None:
        notes.append("--threshold was not used: the column holds only pass and fail")
    way = "or less" if a.lower_is_better else "or more"
    read = f'"{a.scorer}"' + (f' against "{other}"' if other != a.scorer else "") + (
        f": a case passes at {given:g} {way}" if high or high2 else ": yes and 1 mean a fail" if a.lower_is_better else "")
    return (old, [{**e, "scores": {a.scorer: v for v in e["scores"].values()}} for e in new]), read


def is_sheet(path: Optional[str]) -> bool:
    return str(path or "").lower().endswith(SUFFIXES)


def options(p) -> None:
    g = p.add_argument_group("a spreadsheet saved as .csv or .tsv", "one row a case; --scorer names the column that decides")
    g.add_argument("--id-column", metavar="NAME", help="the column that names each case, when it is not plain (id, question, prompt...)")
    g.add_argument("--candidate-scorer", metavar="NAME", help="the change's column, when it is called something else, or when one sheet holds both "
                                                              "versions (then give the file once)")
    g.add_argument("--higher-is-better", action="store_true", help="yes, 1 and high numbers are good in this column")
    g.add_argument("--lower-is-better", action="store_true", help="yes, 1 and high numbers are bad (hallucinated, error rate)")
    g.add_argument("--pass-words", metavar="A,B", help="words in the column that mean a pass, such as Green")
    g.add_argument("--fail-words", metavar="A,B", help="words that mean a fail, such as Red")
