"""Is a model you run being switched off, or answered by another one? Read live from the makers.

OpenAI, Anthropic and Google each publish one page of dates. This downloads those pages, finds your
models in them on this machine and says what each page says today, so no list of ours can go stale
and nobody learns which models you run.

``ending`` is a date the maker gave, ``rerouted`` means the old name still answers but another model
does the work, with no error. A page that cannot be read, or one whose shape has changed, is refused:
"nothing found" on a page we misread would be the worst answer here.
"""
from __future__ import annotations

import http.client
import json
import re
import sys
import urllib.request
from collections import Counter
from datetime import date, datetime

from margin_referee.model_names import AWS
from margin_referee.start import whole

#: maker -> (the page, the fewest models it names if we still read it right)
PAGES = {
    "OpenAI": ("https://developers.openai.com/api/docs/deprecations.md", 60),
    "Anthropic": ("https://platform.claude.com/docs/en/about-claude/model-deprecations.md", 12),
    "Google": ("https://ai.google.dev/gemini-api/docs/deprecations.md.txt", 40),
    # Google's own cloud ends the same models on other days. The older /vertex-ai/ copy of this page is stale.
    "Google Cloud": ("https://docs.cloud.google.com/gemini/platform/models/model-versions.md.txt", 30),
    # Only models that are ending or gone, each with its regions. Newer models' dates are on their model cards.
    "Amazon Bedrock": ("https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle-legacy.md", 40),
    # Every model Azure sells, each version with its own date.
    "Azure": ("https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule?accept=text/markdown", 40),
}
#: Google Cloud gives each Claude model a page of its own. All of them are read, whichever you call: asking
#: for one page would tell Google which model you run.
CLAUDE_CLOUD = "Claude on Google Cloud"
PAGES[CLAUDE_CLOUD] = ("https://docs.cloud.google.com/gemini/platform/models/partner-models/claude.md.txt", 8)
CLAUDE_GONE = "https://docs.cloud.google.com/gemini/platform/models/deprecations/partner-models.md.txt"
_AZURE = {"azure", "azure_ai", "azure-openai", "azure_openai"}
_CLOUD = {"vertex_ai", "vertex_ai_beta", "vertex", "google-vertex", "google_vertexai", "publishers"}
_MAKER = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google"}
_LOOKS = ((r"claude-", "Anthropic"), (r"(?:gemini|imagen|veo)-", "Google"),
          (r"(?:gpt|chatgpt|tts|whisper|dall-e|sora|text-embedding-(?:3|ada))-|o\d(?:-|$)", "OpenAI"))
_DAY = r"[A-Z][a-z]{2,8} \d{1,2}, \d{4}"
_DATED = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")
_NAME = re.compile(r"`([a-z0-9][\w.\-]*)`")
#: Statuses that mean something has to be done, whatever the date.
NOW = ("ended", "rerouted", "ending, no date yet")
OK = ("no end announced", "not listed")


def fetch(url: str) -> str:
    """One public page. Nothing about you is in the request."""
    req = urllib.request.Request(url, headers={"User-Agent": "margin-referee"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 (fixed https URL)
            return whole(r, most=5_000_000).decode("utf-8")
    except http.client.HTTPException as e:
        raise OSError(f"no proper reply: {type(e).__name__}") from e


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
    out, to, gone = {}, {}, {}
    for line in text.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(c) < 3:
            continue
        name = c[0].strip("`")
        if len(c) == 4 and name.startswith("claude-"):
            out[name] = _row({"Active": "not before", "Legacy": "not before"}.get(c[1], "ends"), c[3], "")
        elif _day(c[0]):   # the history below it: the replacement, and models long gone from the first table
            for n in _NAME.findall(c[1]):
                to[n] = _NAME.findall(c[2])
                gone[n] = _row("ends", c[0], c[2])
    for name, row in out.items():
        row["to"] = to.get(name, [])
    return {**gone, **out}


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


def cloud(text: str) -> dict[str, dict]:
    out: dict = {}
    listed, _, _ = text.partition("# Retired models")
    for line in text.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(c) < 4 or not (names := _NAME.findall(c[0])):
            continue
        said = ("not before" if re.search(r"or later|(?:not|no) (?:before|sooner|earlier)", c[2], re.I) else "ends" if _day(c[2])
                else "none" if "No retirement date" in c[2] else "unclear")
        # past its date but still among the models on offer: the page says a date can be extended
        out.setdefault(names[0], {**_row(said, c[2], c[3]), "offered": line in listed})
    return out


def claude_cloud(text: str, get) -> dict[str, dict]:
    from concurrent.futures import ThreadPoolExecutor
    urls = {m[1]: m[0] for m in re.finditer(r"https://docs\.cloud\.google\.com/[\w/.-]+/claude/((?:opus|sonnet|haiku|fable|mythos)-[\w-]+)\.md\.txt", text)}

    if len(urls) < PAGES[CLAUDE_CLOUD][1]:   # before the list below adds to it
        raise ValueError("its layout has changed, so nothing on it can be trusted here")

    def one(url: str) -> dict:
        try:
            m = re.search(r"\*\*Retirement date:?\*\*:?\s*([^\n]+)", get(url), re.I)
        except Exception:  # noqa: BLE001 (one page of many: only its own model goes unanswered)
            m = None
        if not m or not _day(m[1]):
            return _row("unclear", "", "")
        return _row("not before" if re.search(r"(?:not|no) (?:before|sooner|earlier)", m[1], re.I) else "ends", m[1], "")
    with ThreadPoolExecutor(6) as pool:
        out = dict(zip((f"claude-{n}" for n in urls), pool.map(one, urls.values())))
    try:
        gone = get(CLAUDE_GONE)
    except Exception:  # noqa: BLE001 (then a model that is gone reads as unknown, never as fine)
        return out
    for part in re.split(r"^## ", gone, flags=re.M)[1:]:
        title, day = part.partition("\n")[0], re.search(rf"shut\s+down\s+on\s+({_DAY})", part)
        name = re.search(r"Claude\s+([\w. ]+?)\s+on Google Cloud", title)
        if name and day:
            key, row = "claude-" + re.sub(r"[ .]", "-", name[1].lower()), _row("ends", day[1], "")
            had = out.get(key)   # where the two pages differ, the earlier day is the safe one to give
            out[key] = had if had and had["said"] == "ends" and had["date"] < row["date"] else row
    return out


def azure(text: str) -> dict[str, dict]:
    """Its own table of OpenAI models. The fine-tuned ones below it retire later and are not read."""
    part = re.search(r"^### Azure OpenAI$(.*?)^#{3,4} ", text, re.S | re.M)
    if not part or "Fine-tuned models" not in text:
        raise ValueError("its table of OpenAI models is not where it was")
    out: dict = {}
    for line in part[1].splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(c) < 5 or c[0] == "Model" or not c[0].strip("- "):
            continue
        when = re.match(r"\d{4}-\d{2}-\d{2}(?!\d)", c[3])   # a row without a plain date is kept, and said
        out.setdefault(c[0], {"versions": []})["versions"].append(
            (date.fromisoformat(when[0]) if when else None, c[1], list(dict.fromkeys(re.findall(r"\b(?:gpt|o\d)-[\w.]+(?:-[\w.]+)*", c[4])))))
    return out


def bedrock(text: str) -> dict[str, dict]:
    """A model has one date, or one for each group of regions: ``regions`` keeps them all, soonest first."""
    if "scheduled EOL date" not in text or "have reached EOL" not in text:
        raise ValueError("one of its two lists is missing, so a model may be missing from what we read")
    ends: dict[str, dict[date, list[str]]] = {}
    ids: list[str] = []
    regions: list[str] = []
    for line in text.splitlines():
        if m := re.search(r"\*\*Model ID:\*\*(.*)", line):   # some have a second ID for another endpoint
            ids, regions = re.findall(r"[a-z0-9]+\.[\w.:\-]+", m[1]), []
        if m := re.search(r"\*\*Regions:\*\*\s*([a-z0-9, \-]+)", line):
            regions = [x.strip() for x in m[1].split(",") if x.strip()]
        if ids and (m := re.search(r"\*\*EOL date:\*\*\s*(.*)", line)) and (day := _day(m[1])):
            if not regions:
                raise ValueError("it gives a date without its regions, so its layout has changed")
            for n in ids:
                ends.setdefault(n, {}).setdefault(day, []).extend(regions)
    return {n: {"said": "ends", "date": min(d), "moves": False, "to": [], "regions": sorted(d.items())}
            for n, d in ends.items()}


#: The region group in a Bedrock ID -> how its regions start. global. runs anywhere, so nothing is ruled out.
_GROUP = {"us": r"us-(?!gov)", "us-gov": "us-gov", "eu": "eu-", "ap": "ap-", "apac": "ap-", "jp": "ap-northeast",
          "au": "ap-southeast", "ca": "ca-"}


def _on_bedrock(model: str, page: dict, own) -> dict:
    """What Amazon's page says of one ID: its row for that ID's regions, or why there is none."""
    group, name, version = AWS.fullmatch(model.rpartition("/")[2]).groups()
    name, version = name.lower(), re.sub(r"^(:\d+):\w+$", r"\1", version)
    ids = [n for n in page if n == name + version] or [n for n in page if n.startswith((f"{name}:", f"{name}-v"))]
    if ids:
        by_day: dict[date, list[str]] = {}
        for d, at in [x for n in ids for x in page[n]["regions"]]:   # v1:0 and v1:1 may share a day
            by_day.setdefault(d, []).extend(a for a in at if a not in by_day.get(d, ()))
        rows = list(by_day.items())
        near = [(d, [x for x in at if re.match(_GROUP.get(group or "", ""), x)]) for d, at in rows]
        if near := sorted((d, at) for d, at in near if at):
            return {"read_as": ids[0], "regions": near}
        return {"why": f"Amazon gives {ids[0]} an end date in other regions only ({rows[0][1][0]} and the like), so look at your own"}
    row = own().get(_plain(re.sub(r"^anthropic\.|-v\d+$", "", name))) if name.startswith("anthropic.") else None
    if row is None:
        return {"why": "Amazon's list of ending models does not name it, which does not show that it exists. Its model card gives its date"}
    if row["said"] == "ends":
        return {"why": f"Anthropic ends it on {row['date']} and Amazon's list does not name it, so try a call and look at its model card"}
    return {"listed": False}


READ = {"OpenAI": openai, "Anthropic": anthropic, "Google": google, "Google Cloud": cloud, "Amazon Bedrock": bedrock, "Azure": azure}


def _bare(model: str) -> tuple[str | None, str]:
    """(whose model it is, its name): ``google/gemini-4-hydrogen:free`` and ``ft:gpt-4o:us::1`` too."""
    if AWS.fullmatch(model.strip().rpartition("/")[2]):
        return "Amazon Bedrock", model.strip()
    lab, _, name = model.strip().rpartition("/")
    if re.match(r"google[-_]vertex(?:ai)?:|(?:gemini|imagen|veo)-[^/]*@", model):   # as code writes them
        lab, name = "vertex_ai", re.sub(r"^[\w-]+:", "", name)
    if _AZURE & set(lab.lower().split("/")) and re.match(_LOOKS[2][0], name):
        return "Azure", re.sub(r"[:@](?=\d{4}-\d{2}-\d{2}$)", "-", name).split(":")[0].split("@")[0]
    if name.startswith("claude-") and ("@" in name and not lab or _CLOUD & set(lab.lower().split("/"))):
        return CLAUDE_CLOUD, name.split("@")[0]
    if _CLOUD & set(lab.lower().split("/")) and re.match(_LOOKS[1][0], name):
        return "Google Cloud", name.split("@")[0]
    name = name.split(":")[1] if name.startswith("ft:") else name.split(":")[0]
    if lab:
        return _MAKER.get(lab.split("/")[-1].lstrip("~")), name
    return next((who for look, who in _LOOKS if re.match(look, name)), None), name


def _plain(name: str) -> str:
    """``claude-haiku-5.5-20261007`` and ``claude-haiku-5-5`` are one model, and so are Anthropic's own
    short names for a dated one, ``claude-sonnet-4-0`` and ``claude-3-5-haiku-latest``."""
    name = re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2})$", "", name).replace(".", "-")
    return re.sub(r"-(?:0|latest)$", "", name) if name.startswith("claude-") else name


def _known() -> list[dict]:
    from margin_referee import start
    return start.catalogue("?output_modalities=all")   # speech, images and embeddings end too


def _say_azure(r: dict, name: str, page: dict, today: date) -> None:
    base, _, day = re.fullmatch(r"(.+?)(-(\d{4}-\d{2}-\d{2}))?", name).groups()
    rows = page.get(name, page.get(base, {})).get("versions", [])
    rows = [x for x in rows if day is None or x[1] == day]
    if odd := [x[1] for x in rows if x[0] is None]:
        r.update(read_as=base, why=f"Azure's schedule names it, but gives no plain date for version {' and '.join(odd)}, so read it there")
        return
    rows = sorted(rows)
    if not rows:
        r["why"] = "Azure's schedule does not name it. A deployment can have any name, so look up the model and version behind it"
        return
    first, last = rows[0][0], rows[-1][0]
    by_day: dict[str, list[str]] = {}
    for d, version, _ in rows:
        by_day.setdefault(d.isoformat(), []).append(version)
    r.update(read_as=base, date=first.isoformat(), days=(first - today).days, replacement=rows[0][2], versions=by_day,
             status="ended" if first <= today else "ending", past="some versions" if first <= today < last else None)
    each = "; ".join(f"{d} for version {' and '.join(v)}" for d, v in by_day.items())
    r["why"] = f"Azure gives {each}. A deployment can have any name, so check the model and version behind yours"


def _say_bedrock(r: dict, got: dict, today: date) -> None:
    if not (rows := got.get("regions")):
        r["why"] = got.get("why") or ("Amazon lists only models that are ending. For one that came to Bedrock after "
                                      "September 7, 2026, look at its model card as well")
        r["status"] = "unknown" if "why" in got else "not listed"
        return
    first, last = rows[0][0], rows[-1][0]
    r.update(read_as=got["read_as"], date=first.isoformat(), days=(first - today).days,
             regions={d.isoformat(): at for d, at in rows}, status="ended" if first <= today else "ending",
             past="some regions" if first <= today < last else None)
    some = [f"{d} for {', '.join(at[:3])}" + (f" and {len(at) - 3} more" if len(at) > 3 else "")
            for d, at in r["regions"].items()]
    r["why"] = f"Amazon gives {'; '.join(some)}. In a region it does not list, the model may still run (--json lists them all)"


def check(models: list[str], *, within: int = 90, today: date | None = None, get=fetch, known=_known) -> dict:
    """What each maker's page says today about each model. OpenAI's page names only models that are
    ending, so a name it lacks is looked up in ``known`` (OpenRouter's public list): a misspelled name
    must not read as nothing announced."""
    today, pages, out, named = today or date.today(), {}, [], None

    def own() -> dict:
        """Anthropic's page by plain name, to tell a Claude model that exists from a misspelled one."""
        if "Anthropic" not in pages:
            try:
                pages["Anthropic"] = anthropic(get(PAGES["Anthropic"][0]))
            except (OSError, ValueError) as e:
                pages["Anthropic"] = f"could not read Anthropic's page: {e}"
        got = pages["Anthropic"]
        return {_plain(n): x for n, x in got.items()} if isinstance(got, dict) else {}

    for who in {w for w, _ in map(_bare, models) if w}:
        url, least = PAGES[who]
        try:
            text = get(url).replace("\r\n", "\n")
            pages[who] = claude_cloud(text, get) if who == CLAUDE_CLOUD else READ[who](text)
            if len(pages[who]) < least:
                raise ValueError("its layout has changed, so nothing on it can be trusted here")
        except (OSError, ValueError) as e:
            pages[who] = f"could not read {who}'s page: {e}"
    for model in dict.fromkeys(models):
        who, name = _bare(model)
        r: dict = {"model": model, "maker": who, "status": "unknown", "date": None, "days": None,
                   "past": None, "replacement": [], "read_as": None, "page": PAGES[who][0] if who else None, "why": None}
        out.append(r)
        page = pages.get(who)
        if not isinstance(page, dict):
            r["why"] = page or "no page is read for this maker; look at its own notice of model changes"
            continue
        if who == "Amazon Bedrock":
            _say_bedrock(r, _on_bedrock(name, page, own), today)
            continue
        if who == "Azure":
            _say_azure(r, name, page, today)
            continue
        found = name if name in page else max(
            (n for n in page if _plain(n) == _plain(name)), default=None,
            key=lambda n: page[n]["date"] or date.max)
        if found is None and who == "Google Cloud":   # gemini-2.0-flash-001 is a version of gemini-2.0-flash
            found = re.sub(r"-\d{3}$", "", name) if re.sub(r"-\d{3}$", "", name) in page else None
        if found is None:
            r["why"] = f"{who}'s page does not name it: it may be gone already, or misspelled"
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
            if row.get("offered") and r["days"] <= 0:
                r["past"] = "still offered"
                r["why"] = "Google Cloud still lists it and says a date can be extended, so try a call"
            if row["moves"]:
                r["why"] = "after that the old name still answers, but another model does the work"
            elif who == "Google" and r["days"] > 0:
                r["why"] = "Google gives the earliest day it could happen"
        if found != name and (_DATED.search(name) or who == "Google Cloud"):
            r["why"] = f"the page has {found}, not this exact version" + (f"; {r['why']}" if r["why"] else "")
    return {"read": today.isoformat(), "within_days": within, "models": out}


def _act(m: dict, within: int) -> bool:
    return m["status"] in NOW or m["status"] == "ending" and m["days"] <= within


def _by_chance(m: dict) -> bool:
    """``amazon.linux-2`` has the shape of a Bedrock ID. In a program, one without ``-v1`` counts only when
    Amazon's page names it."""
    return (m["maker"] == "Amazon Bedrock" and (m["why"] or "").startswith("Amazon's list of ending models does not name it")
            and not re.search(r"(?:^|[./])anthropic\.claude-|-v\d+(?::\w+)*$|-\d+:\d+(?::\w+)*$", m["model"]))


def in_folder(folder: str, **how) -> dict:
    """:func:`check` for every model a project names, each with the lines that name it."""
    from margin_referee import model_names
    got = model_names.find(folder)
    on_cloud = got["hosted"].get("Google Cloud", {})
    for name in list(on_cloud):   # vertex_ai/NAME, google_vertexai:NAME, NAME@default. Claude on it has another page
        bare = re.sub(r"^.*/|^[\w-]+:|@.*$", "", name)
        if re.match(f"{_LOOKS[0][0]}|{_LOOKS[1][0]}", bare):
            got["models"].setdefault(f"vertex_ai/{bare}", []).extend(on_cloud.pop(name))
    got["hosted"] = {host: x for host, x in got["hosted"].items() if x}
    for name, where in got["hosted"].pop("Amazon Bedrock", {}).items():
        got["models"].setdefault(name, []).extend(where)
    for name, where in list(got["hosted"].get("Azure", {}).items()):
        if _bare(name)[0] == "Azure":
            got["models"].setdefault(name, []).extend(where)
            del got["hosted"]["Azure"][name]
    got["hosted"] = {host: x for host, x in got["hosted"].items() if x}
    live = {host: at for host, x in got["cloud"].items() if (at := [w for w in x if not w["test"]])}
    for host, maker, lab in (("Google Cloud", "Google", "vertex_ai"), ("Azure", "OpenAI", "azure"),
                             (CLAUDE_CLOUD, "Anthropic", "vertex_ai")):
        for name, where in list(got["models"].items()) if host in live else ():   # plain names: that host's dates too
            if _bare(name)[0] == maker and not name.startswith("ft:"):
                got["models"].setdefault(f"{lab}/{_bare(name)[1]}", []).extend(where)
    one: dict = {}   # one model under several spellings is one thing to change
    for name, where in sorted(got["models"].items(), key=lambda x: -len(x[1])):
        who, bare = _bare(name)
        bare = bare.rpartition("/")[2] if who == "Amazon Bedrock" else bare   # an ARN and its ID are one model
        one.setdefault((who, _plain(bare)), {"name": name, "where": []})["where"] += where
    listed = {n for x in got["lists"].values() for n in x["names"]}
    r = check([x["name"] for x in one.values()] + sorted(listed - {x["name"] for x in one.values()}), **how)
    done = {m["model"] for m in r["models"] if _act(m, r["within_days"])}
    r["models"] = r["models"][:len(one)]
    keep = [not _by_chance(m) for m in r["models"]]
    r["models"] = [m for m, k in zip(r["models"], keep) if k]
    one = {i: x for i, (x, k) in enumerate(zip(one.values(), keep)) if k}
    lists = [{"file": f, "test": x["test"], "models": len(x["names"]), "ending": sorted(done & set(x["names"]))}
             for f, x in got["lists"].items()]
    for m, x in zip(r["models"], one.values()):
        # a call a customer reaches comes first, and the project's own default before the rest
        lines = {(w["test"], w["example"], not w["default"], w["file"], w["line"]): w for w in x["where"]}
        seen: Counter = Counter()
        for k in sorted(lines):   # each file once before any file twice: four lines of one hid the rest
            seen[k[:4]] += 1
            lines[k]["nth"] = seen[k[:4]]
        m["where"] = sorted((lines[k] for k in sorted(lines)), key=lambda w: (w["test"], w["example"], not w["default"], w.pop("nth")))
        m["only_in_tests"] = all(w["test"] for w in m["where"])
        m["is_default"] = any(w["default"] and not w["test"] and not w["example"] for w in m["where"])
        m["only_in_examples"] = not m["only_in_tests"] and all(w["test"] or w["example"] for w in m["where"])
    return {**r, "folder": folder, "files": got["files"], "hosted": got["hosted"], "lists": lists, "unread": got["unread"], "skipped": got["skipped"],
            "cloud": live}


def folder_exit(r: dict) -> int:
    """As :func:`exit_code`, for what a customer can reach: a name only in tests does not decide. Nothing
    found, a name no page has, a host with dates of its own, or a list holding models that are ending
    is 2: a program may be calling one, and only its owner can say. So is code that could not be read."""
    if any(_act(m, r["within_days"]) and not m["only_in_tests"] for m in r["models"]):
        return 1
    live = any(not w["test"] for x in r["hosted"].values() for at in x.values() for w in at)
    lists = any(x["ending"] and not x["test"] for x in r["lists"])
    lost = any(m["status"] == "unknown" and not m["only_in_tests"] for m in r["models"])
    blind = any(why != "links" for why in r["skipped"])   # a link's own file is read where it lives
    return 2 if live or lists or lost or blind or not (r["models"] or r["hosted"] or r["lists"]) else 0


def _under(where: list[dict]) -> str:
    """The folders that made us say examples, by name: a product can live in demo/, and its owner sees why at once."""
    from margin_referee import model_names
    return ", ".join(sorted({model_names._EXAMPLE.search(w["file"])[0].strip("/") + "/" for w in where if w["example"]}))


def _spots(where: list[dict], most: int = 30) -> str:
    more = f" and {len(where) - most} more" if len(where) > most else ""
    said = [f"{w['file']}:{w['line']}" + (" (a default)" if w.get("default") else "") for w in where[:most]]
    where_from = ["in tests: " if w["test"] else "in examples or docs: " if w.get("example") else "" for w in where[:most]]
    if where_from and not where_from[0]:   # the product's own come first, then each other kind is named once
        said = [s if x in where_from[:i] else x + s for i, (s, x) in enumerate(zip(said, where_from))]
    return ", ".join(said) + more


def folder_plain(r: dict) -> str:
    act = sorted((m for m in r["models"] if _act(m, r["within_days"])),
                 key=lambda m: (
        m["only_in_tests"], m["only_in_examples"], not m["is_default"], m["date"] or ""))
    out = []
    for m in act:
        out += [plain({**r, "models": [m]}).splitlines()[0] + (
            " ONLY IN TESTS." if m["only_in_tests"] else f" ONLY UNDER {_under(m['where'])}." if m["only_in_examples"] else ""),
                f"    {_spots(m['where'])}"]
    later = [m for m in r["models"] if m["status"] == "ending" and m not in act]
    out += [f"{m['model']}: ends {m['date']}, in {m['days']} days, past your {r['within_days']}." for m in later]
    quiet = sum(m["status"] in OK for m in r["models"])
    if quiet:
        out.append(f"{quiet} other model name{'s' if quiet > 1 else ''}: no end announced.")
    odd = [m for m in r["models"] if m["status"] == "unknown"]
    if odd:
        out.append(f"Not placed ({len(odd)}), so look at these yourself:")
        out += [f"    {m['model']} ({_spots(m['where'], 1)}): {m['why']}" for m in odd[:12]]
        out += [f"    and {len(odd) - 12} more (--json has them all)"] if len(odd) > 12 else []
    for host, x in r["hosted"].items():
        out.append(f"Called through {host}, which sets its own dates and is not read here. Look there:")
        out += [f"    {n} ({_spots(at, 2)})" for n, at in list(x.items())[:8]] + (
            [f"    and {len(x) - 8} more"] if len(x) > 8 else [])
    for host, at in (r.get("cloud") or {}).items():
        lab, whose = {"Google Cloud": ("vertex_ai", "Gemini"), CLAUDE_CLOUD: ("vertex_ai", "Claude")}.get(host, ("azure", "OpenAI"))
        out.append(f"This project calls {host} ({_spots(at, 2)}), so each plain {whose} name is answered twice: {lab}/NAME is "
                   f"{host}'s date, the plain name the {whose} API's. Act on the one you call.")
    if r["lists"]:
        out.append("Lists of models, not counted as calls. If a program picks from one, change these too:")
        out += [f"    {x['file']}: {x['models']} names, {len(x['ending'])} ended, ending or rerouted"
                + (f" ({', '.join(x['ending'][:4])}{', ...' if len(x['ending']) > 4 else ''})" if x["ending"] else "")
                for x in r["lists"][:6]]
        out += [f"    and {len(r['lists']) - 6} more files"] if len(r["lists"]) > 6 else []
    if r["unread"]:
        out.append(f"Not opened because the file's name holds an unprintable character: {r['unread']}.")
    if r["skipped"]:
        out.append("Not read: " + ", ".join(f"{n} {why}" for why, n in r["skipped"].items()) + ".")
    if not (r["models"] or r["hosted"] or r["lists"]):
        out.append(f"No OpenAI, Anthropic or Google model name found in {r['files']} files. That is not a pass: only code "
                   "and settings files are read. If a document or a host's setting names them, give the names: "
                   "margin-referee retiring openai/gpt-4.1")
    if any(not m["only_in_tests"] and m["replacement"] for m in act):
        out.append("Is the replacement as good on your work? That takes your own test cases, about 100 or more: "
                   "`margin-referee fit cases.jsonl` says how many, for free.")
    out.append("Not seen: names in .env files, in your host's settings, or put together while the program runs.")
    out.append("Nothing about your project was sent: the only calls out fetch the makers' public pages.")
    return "\n".join(out + [plain({**r, "models": []})])


def exit_code(r: dict) -> int:
    """1 something needs doing, 2 a model could not be looked up, 0 neither."""
    if any(_act(m, r["within_days"]) for m in r["models"]):
        return 1
    return 2 if any(m["status"] == "unknown" for m in r["models"]) else 0


def plain(r: dict) -> str:
    out = []
    for m in r["models"]:
        gone = {"still offered": "PAST ITS RETIREMENT DATE,", "some regions": "SWITCHED OFF IN SOME REGIONS, first on",
                "some versions": "SOME VERSIONS SWITCHED OFF, first on"}
        when = {"ended": f"{gone.get(m['past'], 'SWITCHED OFF on')} {m['date']}", "ending": f"ends {m['date']}, in {m['days']} days",
                "rerouted": "STILL ANSWERS, BUT ANOTHER MODEL DOES THE WORK" + (
                    f", since {m['date']}" if m["date"] else "") + ", so your results may already have changed",
                "ending, no date yet": "ENDING, no date given yet", "unknown": "NOT KNOWN",
                "no end announced": "no end announced" + (f" (not before {m['date']})" if m["date"] else ""),
                "not listed": "not on the list of models that are ending"}[m["status"]]
        out.append(f"{m['model']}: {when}."
                   + (f" Replacement its maker names: {' or '.join(m['replacement'])}." if m["replacement"] else "")
                   + (f" {m['why'][0].upper()}{m['why'][1:]}." if m["why"] else ""))
    out.append(f"Read from the makers' own pages on {r['read']}. Google Cloud, Azure and Amazon "
               "Bedrock have their own dates: name a model there as vertex_ai/NAME, azure/NAME or its Bedrock ID. "
               "A host such as OpenRouter may switch a model off sooner.")
    return "\n".join(out)


def add_command(sub) -> None:
    p = sub.add_parser("retiring", help="is a model you run being switched off, or answered by another "
                       "one? reads the makers' own pages now (free, no key; your model names stay here)",
                       epilog="exit codes: 0 nothing to do, 1 a model has ended, ends soon or is answered by "
                              "another one, 2 a page could not be read or a model is not on it (never a pass)")
    p.add_argument("models", nargs="*", metavar="MODEL",
                   help="the names you call, such as openai/gpt-4.1 or claude-haiku-4-5")
    p.add_argument("--in", dest="folder", metavar="FOLDER",
                   help="instead of names: find every model this project names, with the lines to change")
    p.add_argument("--within", type=int, default=90, metavar="DAYS",
                   help="how soon an end date counts as something to do (default 90)")
    p.add_argument("--json", action="store_true", help="print the answer as JSON")


def main(a) -> int:
    if bool(a.folder) == bool(a.models):
        print("margin-referee retiring: give model names, or --in FOLDER to find them", file=sys.stderr)
        return 2
    if a.folder:
        try:
            r = in_folder(a.folder, within=a.within)
        except OSError as e:
            print(f"margin-referee retiring: {e}", file=sys.stderr)
            return 2
        print(json.dumps(r, indent=1) if a.json else folder_plain(r))
        return folder_exit(r)
    r = check(a.models, within=a.within)
    print(json.dumps(r, indent=1) if a.json else plain(r))
    return exit_code(r)
