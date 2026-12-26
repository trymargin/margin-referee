"""Is a model you run being switched off, or answered by another one? Read live from the makers.

OpenAI, Anthropic and Google each publish one page of dates. This downloads those pages, finds your
models in them on this machine and says what each page says today, so no list of ours can go stale
and nobody learns which models you run.

``ending`` is a date the maker gave, ``rerouted`` means the old name still answers but another model
does the work, with no error. A page that cannot be read, or one whose shape has changed, is refused:
"nothing found" on a page we misread would be the worst answer here.
"""
from __future__ import annotations

import json
import re
import urllib.request
from datetime import date, datetime

#: maker -> (the page, the fewest models it names if we still read it right)
PAGES = {
    "OpenAI": ("https://developers.openai.com/api/docs/deprecations.md", 60),
    "Anthropic": ("https://platform.claude.com/docs/en/about-claude/model-deprecations.md", 12),
    "Google": ("https://ai.google.dev/gemini-api/docs/deprecations.md.txt", 40),
}
_MAKER = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google"}
_LOOKS = ((r"claude-", "Anthropic"), (r"(?:gemini|imagen|veo)-", "Google"),
          (r"(?:gpt|chatgpt|tts|whisper|dall-e|sora)-|o\d(?:-|$)", "OpenAI"))
_DAY = r"[A-Z][a-z]{2,8} \d{1,2}, \d{4}"
_NAME = re.compile(r"`([a-z0-9][\w.\-]*)`")
#: Statuses that mean something has to be done, whatever the date.
NOW = ("ended", "rerouted", "ending, no date yet")
OK = ("no end announced", "not listed")


def fetch(url: str) -> str:
    """One public page. Nothing about you is in the request."""
    req = urllib.request.Request(url, headers={"User-Agent": "margin-referee"})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 (fixed https URL)
        return r.read(5_000_000).decode("utf-8")


def _day(text: str) -> date | None:
    m = re.search(_DAY, text)
    for form in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(m[0], form).date() if m else None
        except ValueError:
            pass
    return None


def _row(said: str, when: str, to: str, *, moves: bool = False) -> dict:
    return {"said": said, "date": _day(when), "moves": moves, "to": _NAME.findall(re.split(r"\s\(", to)[0])}


def openai(text: str) -> dict[str, dict]:
    """Only models with an end date are on this page."""
    out: dict = {}
    for line in text.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(c) < 3 or not _day(c[0]) or "Fine-tuning" in c[1]:
            continue
        # the live table has a status before the replacement, the history table does not
        row = _row("ends", c[0], c[3] if c[2] in ("Deprecated", "Retired") and len(c) > 3 else c[2])
        for name in _NAME.findall(c[1]):
            if name not in out or out[name]["date"] < row["date"]:
                out[name] = row
    return out


def anthropic(text: str) -> dict[str, dict]:
    out, to = {}, {}
    for line in text.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(c) < 3:
            continue
        name = c[0].strip("`")
        if len(c) == 4 and name.startswith("claude-"):
            out[name] = _row({"Active": "not before", "Legacy": "not before"}.get(c[1], "ends"), c[3], "")
        elif _day(c[0]):   # the history below it names the replacement
            to.update({n: _NAME.findall(c[2]) for n in _NAME.findall(c[1])})
    for name, row in out.items():
        row["to"] = to.get(name, [])
    return out


def google(text: str) -> dict[str, dict]:
    out: dict = {}
    for tr in re.findall(r"<tr>(.*?)</tr>", text, re.S):
        c = [" ".join(re.sub(r"<[^>]+>", "", x).split())
             for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)]
        if len(c) < 4 or not (names := _NAME.findall(c[0])):
            continue
        moves = bool(re.search(r"\broutes?\b", c[3]))
        said = "ends" if _day(c[2]) or moves else "none" if "No shutdown date" in c[2] else "unclear"
        out[names[0]] = _row(said, c[2], c[3], moves=moves)
    return out


READ = {"OpenAI": openai, "Anthropic": anthropic, "Google": google}


def _bare(model: str) -> tuple[str | None, str]:
    """(whose model it is, its name): ``google/gemini-4-hydrogen:free`` and ``ft:gpt-4o:us::1`` too."""
    lab, _, name = model.strip().rpartition("/")
    name = name.split(":")[1] if name.startswith("ft:") else name.split(":")[0]
    if lab:
        return _MAKER.get(lab.split("/")[-1].lstrip("~")), name
    return next((who for look, who in _LOOKS if re.match(look, name)), None), name


def _plain(name: str) -> str:
    """``claude-haiku-5.5-20261007`` and ``claude-haiku-5-5`` are one model."""
    return re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2})$", "", name).replace(".", "-")


def _known() -> list[dict]:
    from margin_referee import start
    return start.catalogue()


def check(models: list[str], *, within: int = 90, today: date | None = None, get=fetch, known=_known) -> dict:
    """What each maker's page says today about each model. OpenAI's page names only models that are
    ending, so a name it lacks is looked up in ``known`` (OpenRouter's public list): a misspelled name
    must not read as nothing announced."""
    today, pages, out, named = today or date.today(), {}, [], None
    for who in {w for w, _ in map(_bare, models) if w}:
        url, least = PAGES[who]
        try:
            pages[who] = READ[who](get(url))
            if len(pages[who]) < least:
                raise ValueError("its layout has changed, so nothing on it can be trusted here")
        except (OSError, ValueError) as e:
            pages[who] = f"could not read {who}'s page: {e}"
    for model in dict.fromkeys(models):
        who, name = _bare(model)
        r: dict = {"model": model, "maker": who, "status": "unknown", "date": None, "days": None,
                   "replacement": [], "read_as": None, "page": PAGES[who][0] if who else None, "why": None}
        out.append(r)
        page = pages.get(who)
        if not isinstance(page, dict):
            r["why"] = page or "no page is read for this maker; look at its own notice of model changes"
            continue
        found = name if name in page else max(
            (n for n in page if _plain(n) == _plain(name)), default=None,
            key=lambda n: page[n]["date"] or date.max)
        if found is None:
            r["why"] = f"{who}'s page does not name it; check the spelling"
            if who == "OpenAI":
                try:
                    named = named if named is not None else {_plain(x["id"].split("/")[-1]) for x in known()}
                except (OSError, ValueError, KeyError) as e:
                    r["why"] = f"OpenAI's page does not name it, and the list of models that exist could not be read: {e}"
                    continue
                if _plain(name) in named:
                    r.update(status="not listed", why="OpenAI lists only models that are ending, so nothing is announced")
            continue
        row = page[found]
        r.update(read_as=found, replacement=row["to"], date=row["date"] and row["date"].isoformat())
        r["days"] = row["date"] and (row["date"] - today).days
        if row["said"] == "unclear":
            r["why"] = "the page names it, but its date could not be read"
        elif row["said"] == "none":
            r["status"] = "no end announced"
        elif row["said"] == "not before":
            r["status"] = "no end announced"
            r["why"] = "its maker says it stays at least until that date" if r["days"] and r["days"] > 0 else (
                "the date its maker promised to keep it until has passed, so notice can come any day")
        elif row["moves"] and (r["days"] is None or r["days"] <= 0):
            r["status"] = "rerouted"
        elif r["days"] is None:
            r["status"] = "ending, no date yet"
        else:
            r["status"] = "ended" if r["days"] <= 0 else "ending"
            if row["moves"]:
                r["why"] = "after that the old name still answers, but another model does the work"
            elif who == "Google" and r["days"] > 0:
                r["why"] = "Google gives the earliest day it could happen"
    return {"read": today.isoformat(), "within_days": within, "models": out}


def exit_code(r: dict) -> int:
    """1 something needs doing, 2 a model could not be looked up, 0 neither."""
    if any(m["status"] in NOW or m["status"] == "ending" and m["days"] <= r["within_days"] for m in r["models"]):
        return 1
    return 2 if any(m["status"] == "unknown" for m in r["models"]) else 0


def plain(r: dict) -> str:
    out = []
    for m in r["models"]:
        when = {"ended": f"SWITCHED OFF on {m['date']}", "ending": f"ends {m['date']}, in {m['days']} days",
                "rerouted": "STILL ANSWERS, BUT ANOTHER MODEL DOES THE WORK" + (
                    f", since {m['date']}" if m["date"] else ""),
                "ending, no date yet": "ENDING, no date given yet", "unknown": "NOT KNOWN",
                "no end announced": "no end announced" + (f" (not before {m['date']})" if m["date"] else ""),
                "not listed": "not on the list of models that are ending"}[m["status"]]
        out.append(f"{m['model']}: {when}."
                   + (f" Replacement its maker names: {' or '.join(m['replacement'])}." if m["replacement"] else "")
                   + (f" {m['why'][0].upper()}{m['why'][1:]}." if m["why"] else ""))
    out.append(f"Read from the makers' own pages on {r['read']}. Amazon Bedrock, Google Cloud and Azure set "
               "their own dates. A host such as OpenRouter may switch a model off sooner.")
    return "\n".join(out)


def add_command(sub) -> None:
    p = sub.add_parser("retiring", help="is a model you run being switched off, or answered by another "
                       "one? reads the makers' own pages now (free, no key; your model names stay here)",
                       epilog="exit codes: 0 nothing to do, 1 a model has ended, ends soon or is answered by "
                              "another one, 2 a page could not be read or a model is not on it (never a pass)")
    p.add_argument("models", nargs="+", metavar="MODEL",
                   help="the names you call, such as openai/gpt-4.1 or claude-haiku-4-5")
    p.add_argument("--within", type=int, default=90, metavar="DAYS",
                   help="how soon an end date counts as something to do (default 90)")
    p.add_argument("--json", action="store_true", help="print the answer as JSON")


def main(a) -> int:
    r = check(a.models, within=a.within)
    print(json.dumps(r, indent=1) if a.json else plain(r))
    return exit_code(r)
