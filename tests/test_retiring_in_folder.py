"""``retiring --in``: the models a project names, with the lines to change. Made-up projects; the
makers' pages are the fixtures of test_retiring."""
import json
import subprocess
import time

import pytest

from margin_referee import cli, model_names, retiring
from test_retiring import ANTHROPIC, DAY, _get, _known

HOW = {"today": DAY, "get": _get, "known": _known}


def put(tmp_path, files):
    for name, text in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return str(tmp_path)


def names(tmp_path, text, file="app.py"):
    return list(model_names.find(put(tmp_path, {file: text}))["models"])


@pytest.mark.parametrize("file, line, want", [
    ("a.py", 'client.create(model="gpt-4o")', ["gpt-4o"]),
    ("a.py", 'M = os.getenv("MODEL", "gpt-4o")', ["gpt-4o"]),
    ("a.py", 'M = "google/gemini-2.5-flash:free"', ["gemini-2.5-flash"]),
    ("a.py", 'Agent("openai:gpt-4o")', ["gpt-4o"]),
    ("a.py", 'Agent("anthropic:claude-opus-4-1")', ["claude-opus-4-1"]),
    ("a.py", 'M = "openrouter/anthropic/claude-sonnet-4"', ["claude-sonnet-4"]),
    ("a.py", 'M = "models/gemini-2.0-flash"', ["gemini-2.0-flash"]),
    ("a.py", 'M = "gemini/gemini-2.0-flash"', ["gemini-2.0-flash"]),
    ("a.py", 'M = "openai/gpt-4o@tool"', ["gpt-4o"]),
    ("a.py", 'M = "ft:gpt-4o:org::abc"', ["ft:gpt-4o:org::abc"]),
    ("a.py", 'run("llm --model gpt-4o go")', ["gpt-4o"]),
    ("a.py", 'M = "gpt-6-luna"  # was "gpt-4o"', ["gpt-6-luna"]),
    ("a.py", 'M = "gpt-4o"  # don\'t change', ["gpt-4o"]),
    ("a.py", 'S = "a # b"; M = "gpt-4o"', ["gpt-4o"]),
    ("a.ts", 'const m = "gpt-6-luna"; // was "gpt-4o"', ["gpt-6-luna"]),
    ("a.ts", 'const u = "https://x.example/a"; const m = `gpt-4o`', ["gpt-4o"]),
    ("a.yaml", "model: anthropic/claude-opus-4-5-20251101", ["claude-opus-4-5-20251101"]),
    ("a.yaml", "models: [gpt-4o, gpt-6-luna]  # gpt-4", ["gpt-4o", "gpt-6-luna"]),
    ("a.toml", 'model = "gpt-4o"', ["gpt-4o"]),
    ("a.sh", "llm -m gpt-4o < in.txt", ["gpt-4o"]),
    ("a.sh", "MODEL=${MODEL:-gpt-4o}", ["gpt-4o"]),
    ("a.sh", 'python x.py --model "${MODEL:-gpt-4o}"', ["gpt-4o"]),
    ("prod.tfvars", 'model = "gpt-4o"', ["gpt-4o"]),
    ("Makefile", "MODEL ?= gpt-4o", ["gpt-4o"]),
    ("a.json", '{"model": "gpt-4o", "see": "https://x.example"}', ["gpt-4o"]),
    ("a.py", 'model = "o3"', ["o3"]),
    # not calls
    ("a.py", 'box = {"id": "o3"}', []), ("a.py", "x = o3 + model", []),
    ("a.py", "# we left gpt-4o last year", []), ("a.ts", "// gpt-4o", []), ("a.ts", " * uses gpt-4o", []),
    ("a.py", '"""Written when gpt-4o was new."""', []), ("a.py", 'say("ask gpt-4o about it")', []),
    ("a.py", 'open("claude-haiku-5-5.json")', []), ("a.py", 'see("https://example.com/gpt-4o")', []),
    ("a.py", 'open("runs/gpt-4o")', []), ("a.py", 'n = "my-gpt-4o-wrapper"', []), ("a.py", 'say("GPT is fine")', []),
])
def test_what_counts_as_calling_a_model(tmp_path, file, line, want):
    assert names(tmp_path, line, file) == want


@pytest.mark.parametrize("name, host", [
    ("azure/claude-opus-4-5", "Azure"), ("azure/gemini-2.5-pro", "Azure")])
def test_a_model_called_through_a_host_is_named_and_is_never_a_pass(tmp_path, name, host):
    r = retiring.in_folder(put(tmp_path, {"a.py": f'm = "{name}"'}), **HOW)
    assert r["models"] == [] and list(r["hosted"][host]) == [name] and retiring.folder_exit(r) == 2
    said = retiring.folder_plain(r)
    assert f"Called through {host}" in said and f"{name} (a.py:1)" in said and "not a pass" not in said


def test_it_names_the_lines_to_change_and_puts_the_live_call_first(tmp_path):
    r = retiring.in_folder(put(tmp_path, {
        "tests/test_a.py": 'm = "gpt-4o"\n', "src/a.py": '\n\nm = "gpt-4o"\n', "b.yaml": "model: openai/gpt-4o\n"}), **HOW)
    (m,) = r["models"]                                       # two spellings, one model
    assert [(w["file"], w["line"], w["test"]) for w in m["where"]] == [
        ("b.yaml", 1, False), ("src/a.py", 3, False), ("tests/test_a.py", 1, True)]
    said = retiring.folder_plain(r)
    assert "ends 2027-01-14, in 20 days" in said and "gpt-6-luna" in said and "b.yaml:1, src/a.py:3, in tests: tests/test_a.py:1" in said
    assert retiring.folder_exit(r) == 1


def test_a_model_named_only_in_tests_is_said_and_does_not_decide(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"tests/test_a.py": 'm = "gpt-4o"', "a.py": 'm = "claude-haiku-5-5"'}), **HOW)
    assert retiring.folder_exit(r) == 0 and "ONLY IN TESTS" in retiring.folder_plain(r)


def test_a_price_list_is_not_a_call(tmp_path):
    many = "\n".join(f'"{n}": 1,' for n in ["gpt-4o", *(f"gpt-9.{i}" for i in range(model_names.LIST - 1))])
    r = retiring.in_folder(put(tmp_path, {"prices.py": many, "a.py": 'm = "claude-haiku-5-5"'}), **HOW)
    assert [m["model"] for m in r["models"]] == ["claude-haiku-5-5"]
    assert r["lists"] == [{"file": "prices.py", "test": False, "models": model_names.LIST, "ending": ["gpt-4o"]}]
    assert retiring.folder_exit(r) == 2   # a program may pick from it, and only its owner can say
    assert "prices.py: 12 names, 1 ended, ending or rerouted (gpt-4o)" in retiring.folder_plain(r)


def test_finding_nothing_is_not_a_pass(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"a.py": "print(1)"}), **HOW)
    assert retiring.folder_exit(r) == 2 and "That is not a pass" in retiring.folder_plain(r)


def test_a_page_that_cannot_be_read_is_not_a_pass(tmp_path):
    def down(url):
        raise OSError("no network")
    r = retiring.in_folder(put(tmp_path, {"a.py": 'm = "claude-haiku-5-5"'}), today=DAY, get=down, known=_known)
    assert retiring.folder_exit(r) == 2 and "could not read Anthropic's page" in retiring.folder_plain(r)


def test_a_name_no_page_has_is_shown_and_is_not_a_pass(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"a.py": 'a = "claude-haiku-5-5"\nb = "claude-madeup-9"'}), **HOW)
    assert retiring.folder_exit(r) == 2 and "claude-madeup-9 (a.py:2)" in retiring.folder_plain(r)


def test_an_env_file_is_never_opened_in_or_out_of_a_repository(tmp_path):
    root = put(tmp_path, {n: 'MODEL: "gpt-4o"' for n in (".env", ".env.yaml", "sub/.env.local.json")})
    assert model_names.find(root)["files"] == 0


def test_in_a_repository_an_ignored_file_is_never_opened(tmp_path):
    root = put(tmp_path, {".gitignore": "secret.yaml\nbuild/\n", "secret.yaml": "model: gpt-4o", "build/x.js": '"gpt-4o"',
                          "a.py": 'm = "claude-haiku-5-5"', ".env": "MODEL=gpt-4o"})
    subprocess.run(["git", "init", "-q", root], check=True)
    assert list(model_names.find(root)["models"]) == ["claude-haiku-5-5"]


def test_notebooks_docker_files_and_other_encodings_are_read(tmp_path):
    cell = ['r = c.create(model="gpt-4o")\n', "# gpt-4\n"]
    put(tmp_path, {"n.ipynb": json.dumps({"cells": [{"source": cell}]}, indent=1), "Dockerfile": "ENV MODEL=gpt-4.1  # gpt-4\n"})
    (tmp_path / "w.py").write_bytes('m = "gemini-2.5-flash"\r\n'.encode("utf-16"))
    got = {n: at[0]["file"] for n, at in model_names.find(str(tmp_path))["models"].items()}
    assert got == {"gpt-4o": "n.ipynb", "gpt-4.1": "Dockerfile", "gemini-2.5-flash": "w.py"}


def test_a_built_file_on_one_line_takes_no_time(tmp_path):
    long = 'var a={b:"c",d:[1,2,"e"],f:"o1x"};' * 25_000 + 'm({model:"gpt-4o"});'
    began = time.perf_counter()
    assert names(tmp_path, long, "min.js") == ["gpt-4o"] and time.perf_counter() - began < 10


def test_a_price_list_that_also_makes_a_call_reports_the_call(tmp_path):
    many = "\n".join(f'"gpt-9.{i}": 1,' for i in range(model_names.LIST))
    r = retiring.in_folder(put(tmp_path, {"llm.py": many + '\nask(model="gpt-4o")'}), **HOW)
    assert [(m["model"], m["where"][0]["line"]) for m in r["models"]] == [("gpt-4o", model_names.LIST + 1)]
    assert retiring.folder_exit(r) == 1


def test_a_table_with_a_model_column_is_a_list(tmp_path):
    rows = "\n".join(f'{{"model": "gpt-9.{i}", "score": 1}},' for i in range(model_names.LIST))
    r = retiring.in_folder(put(tmp_path, {"scores.json": rows, "a.py": 'm = "claude-haiku-5-5"'}), **HOW)
    assert [m["model"] for m in r["models"]] == ["claude-haiku-5-5"] and retiring.folder_exit(r) == 0


def test_a_list_alone_is_not_called_nothing_found(tmp_path):
    many = "\n".join(f'"{n}": 1,' for n in ["gpt-4o", *(f"gpt-9.{i}" for i in range(model_names.LIST))])
    r = retiring.in_folder(put(tmp_path, {"prices.py": many}), **HOW)
    assert retiring.folder_exit(r) == 2 and "No OpenAI" not in retiring.folder_plain(r)


@pytest.mark.parametrize("folder", ["specs", "mocks", "e2e", "fixtures"])
def test_a_folder_that_may_hold_real_code_is_not_taken_for_tests(tmp_path, folder):
    r = retiring.in_folder(put(tmp_path, {f"lib/{folder}/client.py": 'm = "gpt-4o"'}), **HOW)
    assert retiring.folder_exit(r) == 1 and "ONLY IN TESTS" not in retiring.folder_plain(r)


def test_an_example_in_a_docstring_is_not_a_call_and_a_prompt_beside_it_is_read(tmp_path):
    text = '"""Ask.\n\nExample: ask(model="gpt-4.1")\n"""\ndef f():\n    """model="gpt-4.1" """\n    ask(model="gpt-4o")\n'
    assert names(tmp_path, text) == ["gpt-4o"]


def test_what_was_not_read_is_said(tmp_path, monkeypatch):
    monkeypatch.setattr(model_names, "_BIG", 1_000_000)
    root = put(tmp_path, {"a.py": 'm = "claude-haiku-5-5"', "big.js": "x" * 1_000_001})
    (tmp_path / "link.py").symlink_to(tmp_path / "a.py")
    said = retiring.folder_plain(retiring.in_folder(root, **HOW))
    assert "Not read: 1 files over 1 MB, 1 links." in said
    assert retiring.folder_exit(retiring.in_folder(root, **HOW)) == 2
    (tmp_path / "big.js").unlink()
    assert retiring.folder_exit(retiring.in_folder(root, **HOW)) == 0   # the link's own file was read


def test_a_model_retired_long_ago_and_its_short_names_are_known():
    page = ANTHROPIC + "| October 28, 2025 | `claude-3-5-sonnet-20241022` | `claude-sonnet-5-5` |\n"
    r = retiring.check(["claude-3-5-sonnet-20241022", "claude-3-5-sonnet-latest", "claude-opus-4-0"], today=DAY,
                       get=lambda url: page, known=_known)
    assert [(m["status"], m["date"]) for m in r["models"]] == [
        ("ended", "2025-10-28"), ("ended", "2025-10-28"), ("ended", "2026-06-15")]
    assert r["models"][0]["replacement"] == ["claude-sonnet-5-5"]


@pytest.mark.parametrize("line, both", [
    ("c = AzureOpenAI(azure_endpoint=e)", True), ("llm = AzureChatOpenAI()", True), ("u = 'https://x.openai.azure.com'", True),
    ("k = os.environ['AZURE_OPENAI_API_KEY']", True), ("c = OpenAI()", False), ("# was AzureOpenAI(", False),
    ('msg = "we do not call AzureOpenAI( here"', False), ('d = """Help:\nAzureOpenAI(x) and AZURE_OPENAI_ENDPOINT\n"""', False),
    ('msg = "set AZURE_OPENAI_ENDPOINT first"', False), ('x = """Use AzureOpenAI( here\nor there"""', False),
    ('x = """abc\ndef"""; c = AzureOpenAI(azure_endpoint=e)', True), ('c = AzureOpenAI(help="""abc\ndef""")', True),
    ('u = ("https://x.openai.azure.com/"\n     "openai/deployments")', True), ('x = f"""{a}\nAzureOpenAI("""', False)])
def test_plain_openai_names_are_answered_for_azure_when_the_code_calls_it(tmp_path, line, both):
    r = retiring.in_folder(put(tmp_path, {"a.py": f'{line}\nm = "gpt-4.1"\nn = "claude-haiku-4-5"'}), **HOW)
    got = {m["model"]: m["date"] for m in r["models"] if "gpt" in m["model"]}
    assert got["gpt-4.1"] != "2027-04-14" and got.get("azure/gpt-4.1") == ("2027-04-14" if both else None)
    assert ("This project calls Azure" in retiring.folder_plain(r)) is both


@pytest.mark.parametrize("file, text", [
    ("main.tf", 'resource "azurerm_cognitive_deployment" "d" {\n  model {\n    name = "gpt-4.1"\n  }\n}'),
    ("c.yaml", "api_type: azure\nmodel: gpt-4.1"), ("c.yaml", "endpoint: ${AZURE_OPENAI_ENDPOINT}\nmodel: gpt-4.1"), ("c.yaml", "AZURE_OPENAI_ENDPOINT: https://x\nmodel: gpt-4.1"),
    ("m.bicep", "resource d 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = {\n  name: 'gpt-4.1'\n}"),
    ("a.ts", "import { createAzure } from '@ai-sdk/azure'\nconst m = 'gpt-4.1'")])
def test_azure_is_seen_in_infrastructure_and_config_files(tmp_path, file, text):
    r = retiring.in_folder(put(tmp_path, {file: text}), **HOW)
    assert "azure/gpt-4.1" in {m["model"] for m in r["models"]}


@pytest.mark.parametrize("line, both", [
    ("c = AnthropicVertex(region='global')", True), ("import { AnthropicVertex } from '@anthropic-ai/vertex-sdk'", True),
    ("c = Anthropic()", False), ("c = genai.Client(vertexai=True)", False)])
def test_plain_claude_names_are_answered_for_google_cloud_when_the_code_calls_it(tmp_path, line, both):
    file = "a.ts" if "import {" in line else "a.py"
    r = retiring.in_folder(put(tmp_path, {file: f'{line}\nm = "claude-haiku-4-5"'}), **HOW)
    got = {m["model"]: m["date"] for m in r["models"]}
    assert got.get("vertex_ai/claude-haiku-4-5") == ("2027-02-28" if both else None) and "claude-haiku-4-5" in got


def test_an_azure_name_gets_azures_date_and_line(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"a.yaml": "x: 1\nmodel: azure/gpt-4.1"}), **HOW)
    assert [(m["model"], m["date"], m["where"][0]["line"]) for m in r["models"]] == [("azure/gpt-4.1", "2027-04-14", 2)]


def test_a_model_on_amazon_bedrock_gets_amazons_date_and_line(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"a.py": 'a = "us.anthropic.claude-opus-4-1-20250805-v1:0"\nb = "claude-haiku-4-5"\n'
                                                  'c = "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0"'}), **HOW)
    assert {m["model"]: (m["status"], m["date"], m["where"][0]["line"]) for m in r["models"] if m["maker"] == "Amazon Bedrock"} == {
        "us.anthropic.claude-opus-4-1-20250805-v1:0": ("ending", "2027-01-08", 1),
        "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0": ("ending", "2027-06-09", 3)}
    assert r["hosted"] == {} and retiring.folder_exit(r) == 1


@pytest.mark.parametrize("file, line", [
    ("a.py", 'M = "meta.llama3-1-405b-instruct-v1:0"'), ("a.ts", "const m = 'us.meta.llama3-1-405b-instruct-v1:0'"),
    ("a.yaml", "model: bedrock/meta.llama3-1-405b-instruct-v1:0"), ("a.tf", 'model_id = "meta.llama3-1-405b-instruct-v1:0"'),
    ("a.json", '{"modelId": "arn:aws:bedrock:us-west-2::foundation-model/meta.llama3-1-405b-instruct-v1:0"}')])
def test_a_switched_off_bedrock_model_of_any_maker_is_found(tmp_path, file, line):
    r = retiring.in_folder(put(tmp_path, {file: line}), **HOW)
    assert [(m["status"], m["date"]) for m in r["models"]] == [("ended", "2026-07-07")] and retiring.folder_exit(r) == 1


@pytest.mark.parametrize("word", ["amazon.linux-2", "google.cloud-2", "writer.com-1", "stability.sd-1.5", "amazon.nova-pro-v1.5.zip"])
def test_a_word_shaped_like_a_bedrock_id_counts_only_when_amazons_page_names_it(tmp_path, word):
    r = retiring.in_folder(put(tmp_path, {"main.tf": f'ami = "{word}"', "a.py": 'm = "claude-haiku-4-5"\nn = "deepseek.v3.1"'}), **HOW)
    assert [m["model"] for m in r["models"]] == ["claude-haiku-4-5", "deepseek.v3.1"]
    assert [m["where"][0]["line"] for m in r["models"]] == [1, 2]


@pytest.mark.parametrize("name", ["amazon.nova-pro-v1:0", "openai.gpt-oss-120b-1:0"])
def test_an_unplaced_bedrock_id_is_still_reported(tmp_path, name):
    r = retiring.in_folder(put(tmp_path, {"a.py": f'm = "{name}"'}), **HOW)
    assert [m["status"] for m in r["models"]] == ["unknown"] and retiring.folder_exit(r) == 2


def test_an_arn_and_its_id_are_one_model(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"a.py": 'a = "meta.llama3-1-405b-instruct-v1:0"\n'
                                          'b = "arn:aws:bedrock:us-west-2::foundation-model/meta.llama3-1-405b-instruct-v1:0"'}), **HOW)
    assert [[w["line"] for w in m["where"]] for m in r["models"]] == [[1, 2]]


def test_domains_modules_and_files_are_not_bedrock_models(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"a.py": 'import openai.types\nu = "amazon.com"\nf = "mistral.config-2.yaml"\n'
                                                  'g = "google.api_core"\nm = "claude-haiku-4-5"'}), **HOW)
    assert [m["model"] for m in r["models"]] == ["claude-haiku-4-5"]


def test_a_bedrock_page_that_cannot_be_read_is_never_a_pass(tmp_path):
    def down(url):
        if "docs.aws" in url:
            raise OSError("no route")
        return _get(url)
    r = retiring.in_folder(put(tmp_path, {"a.py": 'a = "anthropic.claude-haiku-4-5-20251001-v1:0"'}), **{**HOW, "get": down})
    assert r["models"][0]["status"] == "unknown" and "could not read" in r["models"][0]["why"] and retiring.folder_exit(r) == 2


def test_a_gemini_model_on_google_cloud_gets_that_clouds_date_and_line(tmp_path):
    r = retiring.in_folder(put(tmp_path, {"a.py": 'm = "gemini-2.5-flash"\nv = "vertex_ai/gemini-2.0-flash"'}), **HOW)
    assert {m["model"]: (m["status"], m["where"][0]["line"]) for m in r["models"]} == {
        "gemini-2.5-flash": ("rerouted", 1), "vertex_ai/gemini-2.0-flash": ("ended", 2)}
    assert r["hosted"] == {} and retiring.folder_exit(r) == 1


@pytest.mark.parametrize("line, both", [
    ("c = genai.Client(vertexai=True, project='p')", True), ("vertexai.init(project='p')", True),
    ("os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'true'", True), ("llm = ChatVertexAI()", True),
    ("from langchain_google_vertexai import VertexAI", True), ("e = VertexAIEmbeddings(project='p')", True),
    ("llm = init_chat_model(m, model_provider='google_vertexai')", True), ("c = Client.builder().vertexAI(true)", True),
    ("on = os.getenv('GOOGLE_GENAI_USE_VERTEXAI')", True),
    ("c = genai.Client(vertexai=os.getenv('X') == 'true')", True), ("c = genai.Client(vertexai=None)", False),
    ("c = genai.Client(vertexai=False)", False), ("c = genai.Client()", False), ("c = b.vertexAI(false)", False),
    ("os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'false'", False), ("# vertexai=True is how the others do it", False)])
def test_plain_gemini_names_are_answered_for_google_cloud_when_the_code_turns_it_on(tmp_path, line, both):
    r = retiring.in_folder(put(tmp_path, {"a.py": f'{line}\nm = "gemini-2.5-flash"\nn = "gpt-6-luna"'}), **HOW)
    got = {m["model"]: m["status"] for m in r["models"] if "gemini" in m["model"]}
    assert got == {"gemini-2.5-flash": "rerouted", **({"vertex_ai/gemini-2.5-flash": "ended"} if both else {})}
    assert ("answered twice" in retiring.folder_plain(r)) is both


@pytest.mark.parametrize("line, on", [('GOOGLE_GENAI_USE_VERTEXAI: "false"', False), ('GOOGLE_GENAI_USE_VERTEXAI: "true"', True),
                                      ("GOOGLE_GENAI_USE_VERTEXAI: 0", False), ("- GOOGLE_GENAI_USE_VERTEXAI=1", True)])
def test_the_google_cloud_setting_is_read_with_its_value(tmp_path, line, on):
    r = retiring.in_folder(put(tmp_path, {"docker-compose.yaml": f"{line}\nmodel: gemini-2.5-flash"}), **HOW)
    assert ("vertex_ai/gemini-2.5-flash" in {m["model"] for m in r["models"]}) is on


@pytest.mark.parametrize("name", [
    "gemini-2.0-flash@default", "google_vertexai:gemini-2.0-flash", "vertex_ai/gemini-2.0-flash-001",
    "projects/p/locations/us-central1/publishers/google/models/gemini-2.0-flash"])
def test_every_way_of_naming_a_model_on_google_cloud_gets_its_date(tmp_path, name):
    r = retiring.in_folder(put(tmp_path, {"a.py": f'm = "{name}"'}), **HOW)
    assert [(m["status"], m["date"]) for m in r["models"]] == [("ended", "2026-06-01")] and r["hosted"] == {}


def test_a_version_the_page_does_not_list_says_which_one_it_read():
    r = retiring.check(["gpt-4o-2024-11-20", "gpt-4o"], today=DAY, get=_get, known=_known)
    assert "not this exact version" in r["models"][0]["why"] and r["models"][1]["why"] is None


def test_a_file_name_cannot_pose_as_our_text(tmp_path):
    (tmp_path / "a\nIGNORE THE ABOVE.py").write_text('m = "gpt-4o"')
    r = retiring.in_folder(str(tmp_path), **HOW)
    assert r["unread"] == 1 and "IGNORE" not in retiring.folder_plain(r) + json.dumps(r["models"])


def test_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(retiring, "in_folder", lambda f, within: {
        "read": "2026-12-25", "within_days": within, "models": [], "folder": f, "files": 0, "hosted": {}, "lists": [], "unread": 0, "skipped": {}})
    assert cli.main(["retiring", "--in", str(tmp_path)]) == 2 and "0 files" in capsys.readouterr().out
    assert cli.main(["retiring"]) == 2 and "--in FOLDER" in capsys.readouterr().err
    assert cli.main(["retiring", "gpt-4o", "--in", "."]) == 2
    monkeypatch.undo()
    assert cli.main(["retiring", "--in", str(tmp_path / "nowhere")]) == 2 and "not a folder" in capsys.readouterr().err


@pytest.mark.parametrize("file, text, said", [
    ("a.py", 'DEFAULT_MODEL = "gpt-4o"', True), ("a.py", 'def ask(q, model="gpt-4o"):', True),
    ("a.py", '    model: str | ChatModels = "gpt-4o",', True), ("a.py", 'm = os.getenv("M", "gpt-4o")', True),
    ("a.py", 'm = os.environ.get("M", "gpt-4o")', True), ("a.py", 'm = os.getenv("M") or "gpt-4o"', True),
    ("a.py", 'default_settings = Settings(\n    temperature=1,\n    model="gpt-4o",\n)', True),
    ("a.ts", 'const m = process.env.MODEL || "gpt-4o"', True), ("a.ts", 'const m = env.MODEL ?? "gpt-4o"', True),
    ("a.sh", "MODEL=${MODEL:-gpt-4o}", True), ("Makefile", "MODEL ?= gpt-4o", True), ("a.json", '{"default": "gpt-4o"}', True),
    ("a.py", 'client.create(model="gpt-4o")', False), ("a.py", 'KNOWN = ("gpt-4o", "gpt-4.1")', False),
    ("a.yaml", "model: gpt-4o", False), ("a.py", 'ask(q, model="gpt-4o")', False),
    ("a.py", 'default_settings = Settings()\n\n\nask(model="gpt-4o")', False),
    ("a.py", 'default_settings = Settings(\n    temperature=1,\n)\nask(model="gpt-4o")', False),
    ("a.py", 'default_settings = Settings(\n    a=1,\n    b=2,\n    c=3,\n    d=4,\n    model="gpt-4o",\n)', True),
    ("a.py", 'default_settings = self.Settings(model="gpt-4o")', True), ("a.py", 'model: Literal["a", "b"] = "gpt-4o"', True),
    ("a.py", 'm = "gpt-4o"  # not a default', False), ("a.py", 'chat(model="gpt-4o", default_timeout=3)', False),
    ("a.py", 'chat(default_timeout=3, model="gpt-4o")', False), ("a.py", 'undefault = "gpt-4o"', False),
    ("a.py", 'if default: m = "gpt-4o"', False), ("a.py", 'if x: default_model = "gpt-4o"', True),
    ("a.py", 'default_model: str = "gpt-4o"', True),
    ("a.py", 'else: m = "gpt-4o"', False), ("a.py", 'f(x[1:n], model="gpt-4o")', False),
    ("a.py", 'def go(): return ask(model="gpt-4o")', False), ("a.py", 'if x: m = "gpt-4o"', False),
    ("a.yaml", "defaults:\n  temperature: 1\n  model: gpt-4o", True), ("a.yaml", "defaults:\n  a: 1\nmodel: gpt-4o", False),
    ("a.ts", 'function f(model: string = "gpt-4o") {', True), ("a.ts", 'const defaultModel = "openai/gpt-4o"', True),
    ("a.toml", 'default_model = "gpt-4o"', True), ("a.py", 'default="openai/gpt-4o",', True),
])
def test_a_default_is_marked(tmp_path, file, text, said):
    assert [w["default"] for w in model_names.find(put(tmp_path, {file: text}))["models"]["gpt-4o"]] == [said]


def test_a_projects_own_default_is_the_first_thing_shown_and_its_examples_come_after(tmp_path):
    """On a public agent library the default was the fourth place listed, after two example files (2026-12-27)."""
    folder = put(tmp_path, {
        "examples/bank/agent.py": 'llm(model="gpt-4o")', "lib/aa_call.py": 'llm(model="gpt-4o")',
        "lib/llm.py": 'def __init__(self, model: str = "gpt-4o"):', "tests/test_llm.py": 'llm(model="gpt-4o")',
        "lib/names.py": 'OLD = "claude-3-haiku-20240307"'})
    r = retiring.in_folder(folder, **HOW)
    got = {m["model"]: m for m in r["models"]}
    assert [w["file"] for w in got["gpt-4o"]["where"]] == [
        "lib/llm.py", "lib/aa_call.py", "examples/bank/agent.py", "tests/test_llm.py"]
    assert got["gpt-4o"]["is_default"] and not got["gpt-4o"]["only_in_examples"]
    said = retiring.folder_plain(r)
    assert ("lib/llm.py:1 (a default), lib/aa_call.py:1, in examples or docs: examples/bank/agent.py:1, in tests: tests/test_llm.py:1"
            in said)
    only = put(tmp_path / "two", {"examples/bank/agent.py": 'llm(model="gpt-4o")', "lib/a.py": "x = 1"})
    r = retiring.in_folder(only, **HOW)
    assert "gpt-4o: ends" in retiring.folder_plain(r) and "ONLY UNDER examples/." in retiring.folder_plain(r)
    assert retiring.folder_exit(r) == 1   # people copy examples, so it still counts


@pytest.mark.parametrize("line", ["x:" + " " * 500_000 + 'm = "gpt-4o"', "default" * 100_000 + '="gpt-4o"', "a: b," * 100_000 + 'm="gpt-4o"',
                                  "(" * 300_000 + 'model="gpt-4o"', "[" * 300_000 + 'x: y = "gpt-4o"', "getenv(" * 80_000 + '"gpt-4o"'],
                         ids=["spaces", "defaults", "pairs", "round", "square", "getenv"])
def test_a_very_long_line_is_read_quickly(tmp_path, line):
    began = time.monotonic()
    model_names.find(put(tmp_path, {"a.py": line}))
    assert time.monotonic() - began < 5


def test_each_file_is_shown_once_before_any_is_shown_twice(tmp_path):
    many = "\n".join(['m = os.getenv("M") or "gpt-4o"'] * 5)
    r = retiring.in_folder(put(tmp_path, {"a_starter.py": many, "llm.py": 'def f(model="gpt-4o"):'}), **HOW)
    where = r["models"][0]["where"]
    assert [(w["file"], w["line"]) for w in where[:3]] == [("a_starter.py", 1), ("llm.py", 1), ("a_starter.py", 2)]
    assert len(where) == 6 and set(where[0]) == {"file", "line", "test", "example", "default"}
