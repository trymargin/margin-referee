"""Which models does this project name, and on which lines? For ``retiring --in FOLDER``.

Reads code and config on this machine and keeps only names shaped like OpenAI's, Anthropic's or
Google's. A comment is not a call, and a name used only in tests breaks no customer, so tests are told
apart. What it cannot see: a name built at run time, or kept in ``.env`` or a host's settings. Those
files hold secrets, so they are not opened; the answer says so. A file that names many models is a list
(prices, a menu), not a call: it is named apart, so it cannot bury the one line that matters.
"""
from __future__ import annotations

import ast
import bisect
import collections
import json
import os
import pathlib
import re
import subprocess
import warnings

_SKIP = {".git", ".hg", "node_modules", "bower_components", ".venv", "venv", "site-packages",
         "__pycache__", ".next", ".nuxt", ".tox", ".mypy_cache", ".pytest_cache", "vendor"}
_KINDS = {".py", ".ipynb", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx", ".go", ".rb",
          ".java", ".kt", ".scala", ".rs", ".php", ".cs", ".swift", ".ex", ".exs", ".sh", ".vue", ".svelte",
          ".json", ".jsonc", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".properties", ".tf",
          ".prisma", ".bicep", ".baml", ".prompty", ".tfvars", ".mk", ".bash", ".zsh", ".ps1", ".gradle", ".http",
          ".sql", ".graphql", ".gql", ".dart", ".lua", ".r", ".jl", ".groovy", ".c", ".cc", ".cpp", ".h", ".hpp",
          ".m", ".mm", ".astro", ".hcl", ".fs"}
#: Pages and prompt files: only the settings between the two ``---`` at the top are read, never the text.
_PAGES = {".md", ".mdx", ".mdc", ".prompt"}
_LOCKS = {"package-lock.json", "pnpm-lock.yaml", "npm-shrinkwrap.json", "composer.lock"}
_BIG = 5_000_000
LIST = 12   # this many different models in one file make it a list of models, not a program that calls them
#: One written name, with whatever a library or a host puts around it.
_TOKEN = re.compile(r"[\w~][\w./:@~-]*")
_MODEL = re.compile(
    r"claude-[a-z0-9.-]*\d[\w.-]*|gemini-(?:\d|embedding|robotics|pro|flash)[\w.-]*|(?:imagen|veo)-\d[\w.-]*"
    r"|(?:gpt|sora|dall-e|tts|whisper)-\d[\w.-]*|chatgpt-[a-z0-9][\w.-]*|text-embedding-[\w.-]+"
    r"|o\d(?:-(?:mini|pro|preview|deep-research)[\w.-]*)?")
_WHO = "anthropic|amazon|meta|mistral|cohere|ai21|deepseek|openai|qwen|writer|stability|google|minimax|moonshot(?:ai)?|nvidia|twelvelabs|zai"
#: A Bedrock ID: a region group perhaps, the maker, a dot, then a name with a dash and a digit. amazon.com is neither.
AWS = re.compile(rf"(?:(us-gov|[a-z]{{2,6}})\.)?((?:{_WHO})\.(?=[\w.:-]*\d)(?:[a-z][\w.]*-[\w.-]*|v\d[\w.]*))((?::\w+)*)", re.I)
_HINT = re.compile(rf"claude|gemini|imagen|veo|gpt|sora|dall-e|tts|whisper|text-embedding|o\d|(?:{_WHO})\.[a-z]")
#: What may stand before the name: a maker, a router or a library's word for a host. A folder is none of these.
_BEFORE = {"openai", "anthropic", "google", "openrouter", "litellm", "models", "publishers", "azure", "azure_ai",
           "vertex_ai", "vertex_ai_beta", "vertex", "gemini", "google-gla", "google-vertex", "google_genai",
           "google-genai", "google_vertexai", "google-ai-studio", "openai-chat", "openai-responses", "openai_responses",
           "bedrock", "bedrock_converse", "converse", "amazon-bedrock", "azure-openai", "azure_openai", "gateway"}
_SHORT = re.compile(r"o\d")
_FILE = re.compile(r"\.(?:py|[cm]?[jt]sx?|jsonl?|ya?ml|toml|md|txt|csv|html|png|svg)$")
_STRING = re.compile(r"""(["'`])(?:\\.|(?!\1).)*\1""")
#: Where a name stands bare. In a program it is a whole quoted word, so a sentence about a model is not a call.
_BARE = {".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".properties", ".sh", ".prompty", ".mk", ".bash", ".zsh"}
_HASH = {".py", ".rb", ".sh", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".properties", ".tf", ".ex",
         ".exs", ".baml", ".php", ".tfvars", ".mk", ".bash", ".zsh", ".ps1", ".graphql", ".gql", ".r", ".jl", ".hcl"}
_DASHES = {".sql", ".lua"}
_SHELL = {".sh", ".bash", ".zsh", ".conf"}
#: A list of bare words: Ruby's %w[a b], Elixir's ~w(a b).
_WORDS = re.compile(r"[%~][wWiI](?:\[[^\]\n]{0,2000}\]|\([^)\n]{0,2000}\)|\{[^}\n]{0,2000}\}|<[^>\n]{0,2000}>|\|[^|\n]{0,2000}\|)")
#: A name inside an address that calls it. A link to a page about the model is not a call.
_CALLED = re.compile(r"(publishers/google/)?models/([\w.-]+)(?=:(?:stream|batch|count|raw|"
                     r"generate|predict|embed)[A-Za-z]{0,40}(?![\w-]))")
#: A setting with a value to fall back on, as Spring writes it: ${ai.model:gpt-4o}.
_ELSE = re.compile(r"\$\{[\w.-]{1,80}:([\w./:@-]{1,120})\}")
_DEPLOYED = re.compile(r"openai/deployments/([\w.-]+)/")
_NO_COMMENT = {".json"}
#: Only names that mean test code everywhere: ``mocks/`` and ``specs/`` hold real code in real projects.
_TEST = re.compile(r"(?:^|/)(?:tests?|__tests__|testdata|__mocks__)/"
                   r"|(?:^|/)(?:test_[^/]*|conftest\.py|[^/]*[._-](?:test|spec|stories)\.[^/]*)$")


def _code(line: str, kind: str) -> str:
    """The line without its comment. A mark inside quotes is text, not a comment."""
    if kind in _NO_COMMENT:
        return line
    if re.match(r"\s*(?:\*|/\*|<!--)", line):
        return ""
    if kind == ".sql":
        line = re.sub(r"/\*.*?\*/", " ", line)
    mark, quote, i = ("#",) if kind in _HASH else ("//",), "", 0
    if kind in _DASHES:
        mark = ("--",)
    if kind in (".tf", ".php", ".baml", ".hcl"):
        mark = ("#", "//")
    while i < len(line):
        c = line[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = ""
        elif c in "\"'`" and not (c == "'" and i and line[i - 1].isalnum()):   # don't: no quote opens there
            quote = c
        elif line.startswith(mark, i) and (c in "/-" or not i or line[i - 1].isspace()):
            return line[:i]
        i += 1
    return line


def _read(token: str) -> tuple[str, str] | None:
    """``(the name to look up, whose dates it follows: "" its maker's, else the host's)`` or None."""
    token = token.strip(".-:/")
    if "://" in token:
        return None
    if token.startswith("ft:"):
        return (token, "") if _MODEL.fullmatch(token.split(":")[1]) else None
    parts = [x for x in re.split(r"/", token) if x]
    last, before = parts[-1], [x.lstrip("~").lower() for x in parts[:-1]]
    if "publishers" in before:                       # projects/P/locations/L/publishers/google/models/NAME
        before = before[before.index("publishers"):]
    if AWS.fullmatch(last) and not _FILE.search(last):
        return token, "Amazon Bedrock"
    lib, colon, rest = last.partition(":")
    if colon and lib.lower() in _BEFORE:             # openai:gpt-4o
        before, last = [*before, lib.lower()], rest
    name, _, at = last.partition("@")                # Google Cloud: claude-sonnet-4@20250514. Others put a mode there
    at = re.fullmatch(r"\d{8}|default|latest", at)
    name = name.split(":")[0].rstrip(".-")
    if AWS.fullmatch(name) and not _FILE.search(name):
        return token, "Amazon Bedrock"
    if not _MODEL.fullmatch(name) or _FILE.search(name) or any(x not in _BEFORE for x in before[:1] + before[-1:]):
        return None
    if at and not _HOSTS & set(before) or {"vertex_ai", "vertex_ai_beta", "vertex", "google-vertex", "google_vertexai", "publishers"} & set(before):
        return token, "Google Cloud"
    if {"azure", "azure_ai", "azure-openai", "azure_openai"} & set(before):
        return token, "Azure"
    if {"bedrock", "bedrock_converse", "amazon-bedrock"} & set(before):
        return token, "Amazon Bedrock"
    return name, ""


#: A quoted value that starts like this is a command, however plain its words: "npm run eval gpt-4o". No word that
#: also opens an English sentence, such as "make sure", "go back" or "node owners".
_COMMAND = re.compile(r"\s*(?:\w+=\S+\s+)*(?:npm|npx|pnpm|yarn|uvx?|pipx?|poetry|kubectl|dotnet|cargo|bundle|gcloud"
                      r"|(?:docker|podman) (?:run|compose|exec|build)|(?:go|bun|deno) run|(?:python3?|node|bash|sh|ruby|php) [\w.-]+\.\w+)\s")


def _sentence(text: str) -> bool:
    """Words about a model, such as a description. In doubt it is not one: a list or a command names a call."""
    if re.search(r"[;|=/]|(?:^|\s)-", text) or _COMMAND.match(text):
        return False
    parts = [sum(x.strip(".!?()'").isalpha() for x in part.split()) for part in text.split(",")]
    return sum(parts) > 2 and max(parts) > 1


def _inside(spans, at: int) -> bool:
    """Is ``at`` in one of these spans? They stand in order, and a line can hold a hundred thousand of them."""
    i = bisect.bisect_left(spans, (at,)) - 1 if spans else -1
    return i >= 0 and spans[i][0] < at < spans[i][1]


def names(line: str, kind: str) -> list[tuple[str, str]]:
    """Every model this line of a file of that kind (``.py``) calls, as :func:`_read` gives them."""
    if not _HINT.search(line):   # nearly every line, and all of most built files
        return []
    line, out = _code(line, kind), []
    if kind in _BARE:
        line = line.replace(":-", ": ")   # a shell default, ${MODEL:-gpt-4o}
    for m in _CALLED.finditer(line):
        if got := _read(f"{m[1] or ''}models/{m[2]}"):
            out.append(got)
    for m in _DEPLOYED.finditer(line):
        if got := _read(f"azure/{m[1]}"):   # a deployment may have any name: only one named for its model tells
            out.append(got)
    for m in _ELSE.finditer(line):
        if _HINT.search(m[1]) and (got := _read(m[1])):
            out.append(got)
    words = [m.span() for m in _WORDS.finditer(line)] if kind in (".rb", ".ex", ".exs") else ()
    said = [m.span() for m in _STRING.finditer(line) if _sentence(m[0][1:-1])] if kind in _BARE - _SHELL else ()
    for m in _TOKEN.finditer(line):
        if not _HINT.search(m[0]):
            continue
        left, right = line[m.start() - 1:m.start()], line[m.end():m.end() + 1]
        quoted = bool(left) and left in "\"'`" and left == right
        flag = re.search(r"--?m(?:odel)?[ =]\"?'?$", line[max(0, m.start() - 12):m.start()])
        bare = kind in _BARE and (not left or left in " \t=:[,\"'") and (
            not right or right in " \t,]}\"'") and not _inside(said, m.start())
        bare = bare or _inside(words, m.start()) or (
            kind in _SHELL and (not left or left in " \t(\"'") and (not right or right in " \t;)\"'"))
        if not (quoted or flag or bare):
            continue
        got = _read(m[0])
        # "o3" alone is as likely an id: only on a line about a model
        if got and not (_SHORT.fullmatch(got[0]) and not re.search(r"model|openai|llm|reasoning", line, re.I)):
            out.append(got)
    return out


#: The line hands a model to something: ``model="..."``, ``"model": "..."``, ``modelId: ...``.
_ASKS = re.compile(r"""\bmodel(?:_?(?:name|id))?["']?\s*(?:=(?!=)|:)""", re.I)


def _files(root: pathlib.Path) -> list[str]:
    """What git would keep, so an ignored build or a secret file is never opened; else every file."""
    try:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
                            "--exclude-standard"], capture_output=True, timeout=60)
        if r.returncode == 0:
            return sorted({f for f in r.stdout.decode("utf-8", "replace").split("\0") if f})
    except (OSError, subprocess.SubprocessError):
        pass
    out = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP)
        out += [os.path.relpath(os.path.join(folder, n), root) for n in sorted(names)]
    return out


def _kind(p: pathlib.Path) -> str:
    if p.name in ("Rakefile", "Gemfile", "Fastfile", "Guardfile"):
        return ".rb"
    if p.name == "Jenkinsfile":
        return ".groovy"
    bare = p.name.startswith(("Dockerfile", "Containerfile", "Makefile", "Procfile")) or p.name.lower() == "justfile"
    return ".conf" if bare else p.suffix.lower()


def _settings(text: str) -> str:
    """The lines at the top of a page that choose a model (``model: x``, and a list under it), the rest blank."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return ""
    out, under, block = [""], False, None
    for line in lines[1:400]:
        if line.strip() in ("---", "..."):
            return "\n".join(out)
        deep = len(line) - len(line.lstrip())
        if block is not None and (not line.strip() or deep > block):   # the text under ``summary: |``
            out.append("")
            continue
        block = deep if re.search(r":\s*[|>][+-]?\s*$", line) else None
        under = bool(re.match(r"\s*[\w.-]{0,60}model[\w.-]{0,60}\s*:", line, re.I)) or under and bool(re.match(r"\s*-\s", line))
        out.append(line if under and not _sentence(_code(line, ".yaml").partition(":")[2]) else "")
    return ""   # never closed: a page that opens with a rule, not settings


def _text(raw: bytes) -> str:
    return raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "replace")


def _cell(line: str) -> str:
    """The code on one line of a notebook file, which keeps each line as a JSON string."""
    try:
        got = json.loads(line.strip().rstrip(","))
    except ValueError:
        return ""
    return got if isinstance(got, str) else ""


def _docs(text: str) -> set[int]:
    """The lines of a Python file that are docstrings: an example in one is not a call."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set()
    return {n for x in ast.walk(tree) if isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)
            and isinstance(x.value.value, str) for n in range(x.lineno, (x.end_lineno or x.lineno) + 1)}


_HOSTS = {"azure", "azure_ai", "azure-openai", "azure_openai", "bedrock", "bedrock_converse", "amazon-bedrock"}
#: Code that sends plain Gemini names to Google Cloud. The setting read but not set counts: its value may be in .env.
_ON_CLOUD = re.compile(r"""\bvertexai["']?\s*[=:]\s*(?!["'\s]*(?:false|none|null|undefined|0)\b)\S | \bvertexai\.init\( | \bfrom\s+vertexai\b
    | \bGOOGLE_GENAI_USE_(?:VERTEXAI|ENTERPRISE)\b(?!["'\])]*\s*[=:,]\s*["']?(?:false|0|no|off)\b)
    | (?<![\w.])(?:Chat)?VertexAI\w*\s*\( | \.vertexAI\(\s*true | \bgoogle[-_]vertexai\b | \blangchain_google_vertexai\b
    | \bcreateVertex\b | @ai-sdk/google-vertex""", re.I | re.X)


#: Code that sends plain OpenAI names to Azure.
_ON_AZURE = re.compile(r"""\b(?:Async)?Azure(?:Chat)?OpenAI\w*\s*\( | \bcreateAzure\b | @ai-sdk/azure\b | \.openai\.azure\.com\b
    | (?:["'.]|\$\{?)AZURE_OPENAI_\w+ | ^[\s\-]*(?:export\s+|ENV\s+)?["']?AZURE_OPENAI_\w+["']?\s*[=:]
    | \b(?:api_type|provider|model_provider)["']?\s*[=:]\s*["']?azure(?:_openai)?\b
    | \bazurerm_cognitive_deployment\b | \bMicrosoft\.CognitiveServices/accounts/deployments\b""", re.I | re.X)
_A_NAME = re.compile(r"""["'`][\w.:/@\-]*["'`]""")


#: Code that sends plain Claude names to Google Cloud.
_ON_CLAUDE_CLOUD = re.compile(r"""\b(?:Async)?AnthropicVertex\s*\( | \bChatAnthropicVertex\b | \bvertexAnthropic\b | \bcreateVertexAnthropic\b
    | @anthropic-ai/vertex-sdk | \banthropic\[vertex\] | \bCLAUDE_CODE_USE_VERTEX\b""", re.X)


#: Shown to readers, not run by customers.
_EXAMPLE = re.compile(r"(?:^|/)(?:examples?|cookbooks?|docs?|documentation|notebooks?|demos?|samples?|tutorials?|quickstarts?)/", re.I)
_KEY = r"(?:(?<![A-Za-z])(?i:default)|(?<=[a-z])Default)\w*"
#: What stands right before a name that is used when nobody chooses: DEFAULT_MODEL = "x", default="x", a typed parameter
#: or field (model: str = "x"), getenv("MODEL", "x"), getenv("MODEL") or "x", env.MODEL || "x", ${MODEL:-x}, MODEL ?= x.
_DEFAULT = re.compile(rf"""(?: {_KEY}["']?\s?(?::[^=(){{}}]{{1,80}})?\s?[:=]\s?\(? | {_KEY}\s?=\s?[\w.]+\([^()]{{0,120}}\w\s?=\s?
    | \w\s?:\s?(?:[\w|.\x20"']|\[[^\[\]]{{0,80}}\]){{1,80}}=\s? | (?:getenv|environ\.get)\s?\([^,()]{{1,80}},\s?
    | (?:getenv|environ\.get)\s?\([^()]{{0,80}}\)\s?or\s | \benv\b[\w.\[\]"']{{0,80}}\s?(?:\|\||\?\?)\s? | \$\{{\w{{1,60}}:?- | \?=\s?)$""", re.X)
_STATEMENT = re.compile(r"\s*(?:if|elif|else|for|while|with|try|finally|case)\b")   # else: m = "x" is no typed field
_DEF = re.compile(r"\s*(?:async\s)?def\s")
#: The line that opens a block of them: default_settings = Settings(    or, in YAML, defaults:
_DEFAULTS = re.compile(rf"{_KEY}[\"']?\s?[:=][^:=]{{0,120}}[({{\[]$")
_YAML_DEFAULTS = re.compile(rf"^\s*[\w.-]{{0,60}}?{_KEY}\s?:$")


def _is_default(line: str, name: str, inside: bool) -> bool:
    """Only the 200 characters before the name are read: a comment after it says nothing, and a line can be a megabyte."""
    at = line.find(name)
    while at >= 0:
        head = re.sub(r"\\?[\"'`]?[\w.:/@-]{0,60}$", "", line[max(0, at - 200):at]) if line[at - 1:at] not in (" ", "-", "") else (
            line[max(0, at - 200):at])
        typed = _DEFAULT.search(head)
        if typed and not (_STATEMENT.match(line[:40]) and not re.search(rf"{_KEY}(?!\w*\s?:)|env|\$|\?=", typed[0])):
            return True
        if head.rstrip()[-1:] in ("=", ":") and (inside or _DEF.match(line[:40]) and head.rstrip()[-1:] == "=" and "):" not in head):
            return True
        at = line.find(name, at + 1)
    return False


def _turns_on(on: re.Pattern, line: str) -> bool:
    """A sentence in quotes that mentions a client is not a call to it. A quoted name, address or package is kept."""
    return bool(on.search(_STRING.sub(lambda m: m[0] if _A_NAME.fullmatch(m[0]) else '""', line)))


def _without_long_strings(text: str) -> dict[int, str]:
    """``{line number: the line}`` for each line a triple-quoted Python string touches, with only the string's
    own words blanked: prompts and help text say things, and code before or after them on the line still counts."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {}
    lines, out = text.splitlines(), {}
    for x in ast.walk(tree):
        if not (isinstance(x, ast.JoinedStr) or isinstance(x, ast.Constant) and isinstance(x.value, str)):
            continue
        first, last = x.lineno, x.end_lineno or x.lineno
        if last == first or last > len(lines):
            continue
        head = lines[first - 1].encode()
        if not re.match(rb"""[rbfuRBFU]{0,2}(?:\"{3}|'{3})""", head[x.col_offset:]):
            continue   # short strings joined over several lines, such as an address
        for n in range(first, last + 1):
            out[n] = ""
        out[first] = head[:x.col_offset].decode("utf-8", "replace") + '""'
        out[last] = '""' + lines[last - 1].encode()[x.end_col_offset:].decode("utf-8", "replace")
    return out


def find(folder: str) -> dict:
    """``{"models": {name: [{"file", "line", "test", "example", "default"}]}, "hosted": {host: {name: [...]}}, "lists": {file: {"names", "test"}}, "files": how many were read,
    "unread": files with a name we will not print}``."""
    root = pathlib.Path(folder)
    if not root.is_dir():
        raise OSError(f"{folder} is not a folder")
    found: dict[str, list[dict]] = {}
    hosted: dict[str, dict[str, list[dict]]] = {}
    lists: dict[str, dict] = {}
    skipped: collections.Counter = collections.Counter()
    read = unread = 0
    cloud: dict[str, list[dict]] = {}
    for rel in _files(root):
        rel = rel.replace(os.sep, "/")
        p = root / rel
        kind = _kind(p)
        if not rel.isprintable():   # a line break in a file's name could pose as our text to an agent
            unread += kind in _KINDS | _PAGES
            continue
        if not kind and p.is_dir() and not p.is_symlink():   # git lists a submodule as one entry
            skipped["submodules"] += 1
            continue
        if kind not in _KINDS | _PAGES or p.name.startswith(".env") or p.name in _LOCKS or _SKIP & set(rel.split("/")[:-1]):
            continue
        try:
            if p.is_symlink():
                skipped["links"] += 1
                continue
            if p.stat().st_size > _BIG:
                skipped[f"files over {_BIG // 1_000_000} MB"] += 1
                continue
            text = _text(p.read_bytes())
        except OSError:
            skipped["files that would not open"] += 1
            continue
        if kind in _PAGES:
            text, kind = _settings(text), ".yaml"
            if not text:
                continue
        read += 1
        here: dict[tuple[str, str], list[dict]] = {}
        called: set[tuple[str, str]] = set()
        docs = _docs(text) if kind == ".py" and _HINT.search(text) else ()
        low = text.lower()   # nearly no file names either host, so nearly no line is searched for one
        hosts = [x for word, x in (("vert", ("Google Cloud", _ON_CLOUD)),
                                   ("vert", ("Claude on Google Cloud", _ON_CLAUDE_CLOUD)), ("azure", ("Azure", _ON_AZURE)),
                                   ("use_enterprise", ("Google Cloud", _ON_CLOUD)),
                                   ("cognitiveservices", ("Azure", _ON_AZURE))) if word in low]
        talk = _without_long_strings(text) if kind == ".py" and hosts else {}
        block = None   # how far in the line stands that opened a block of defaults
        for n, line in enumerate(text.splitlines(), 1):
            if n in docs:
                continue
            bare = line.strip()
            if bare:
                deep = len(line) - len(line.lstrip())
                block = None if block is not None and deep <= block else block
                if block is None and len(line) < 400 and (_DEFAULTS.search(line.rstrip()) or kind in (".yaml", ".yml") and (
                        _YAML_DEFAULTS.search(line.rstrip()))):
                    block = deep
            asks = bool(_ASKS.search(line))
            for host, on in dict(hosts).items():
                if on.search(line) and _turns_on(on, _code(talk.get(n, line), kind)):
                    cloud.setdefault(host, []).append({"file": rel, "line": n, "test": bool(_TEST.search(rel))})
            for name in dict.fromkeys(names(_cell(line), ".py") if kind == ".ipynb" else names(line, kind)):
                here.setdefault(name, []).append({"file": rel, "line": n, "test": bool(_TEST.search(rel)), "example": bool(
                    _EXAMPLE.search(rel)), "default": _is_default(line, name[0], block is not None)})
                called |= {name} if asks else set()
        own = [name for name, host in here if not host]
        if len(own) >= LIST:
            lists[rel] = {"names": own, "test": bool(_TEST.search(rel))}
            # A price list that also makes a call. When most rows read ``"model": "..."``, that is its layout
            here = {k: at for k, at in here.items() if k in called} if len(called) < LIST else {}
        for (name, host), at in here.items():
            (hosted.setdefault(host, {}) if host else found).setdefault(name, []).extend(at)
    return {"models": dict(sorted(found.items())), "hosted": hosted, "lists": lists, "files": read, "unread": unread,
            "cloud": cloud, "skipped": dict(skipped)}
