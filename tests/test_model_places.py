"""Places an outside tester put real model names that ``retiring --in`` did not read (2026-12-28)."""
import time

import pytest

from margin_referee import model_names


def _at(tmp_path, name, text):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    got = model_names.find(str(tmp_path))
    return {n: [w["line"] for w in at] for n, at in got["models"].items()}, got["hosted"]


@pytest.mark.parametrize("name, line, want", [
    ("seed.sql", "INSERT INTO m VALUES ('gpt-4o', 'chat'), ('gpt-4o-mini', 'x'); -- not 'gpt-4.1'", {"gpt-4o", "gpt-4o-mini"}),
    ("s.graphql", 'ask(q: String!, model: String = "gpt-4.1"): String  # was "gpt-4o"', {"gpt-4.1"}),
    ("a.rb", "MODELS = %w[gpt-4o-mini gpt-4.1].freeze", {"gpt-4o-mini", "gpt-4.1"}),
    ("a.ex", "@models ~w(gpt-4o gpt-6-luna)a", {"gpt-4o", "gpt-6-luna"}),
    ("Rakefile", 'sh "ruby bin/eval --model=gpt-4o"', {"gpt-4o"}),
    ("justfile", "  python eval.py --model gpt-4o", {"gpt-4o"}),
    ("run.sh", "for m in gpt-4o gpt-4o-mini; do", {"gpt-4o", "gpt-4o-mini"}),
    ("run.sh", "MODELS=(gpt-4o gpt-4.1)", {"gpt-4o", "gpt-4.1"}),
    ("a.py", 'U = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"', {"gemini-2.5-pro"}),
    ("a.ts", "fetch(`${BASE}/models/gemini-2.5-flash:streamGenerateContent?alt=sse`)", {"gemini-2.5-flash"}),
    ("a.dart", "final model = 'gpt-4o';", {"gpt-4o"}),
    ("A.java", '@Value("${ai.model:gpt-4o-mini}")', {"gpt-4o-mini"}), ("a.yaml", "model: ${AI_MODEL:gpt-4o}", {"gpt-4o"}),
    ("a.yaml", 'fallbacks: "gpt-4o, llama-3.3-70b-versatile, mixtral-8x7b-32768, qwen2.5-72b"', {"gpt-4o"}),
    ("a.toml", 'models = "gpt-4.1, deepseek-chat, my-local-alias, other"', {"gpt-4.1"}),
    ("a.yaml", 'cmd: "python eval.py --iters 5 --out x gpt-4o"', {"gpt-4o"}),
    ("a.dart", "\ufefffinal model = 'gpt-4o';", {"gpt-4o"}), ("p.md", "\ufeff---\r\nmodel: gpt-4o\r\n---\r\n", {"gpt-4o"}),
    ("a.yaml", 'run: "npm run eval gpt-4o"', {"gpt-4o"}), ("a.yaml", 'cmd: "docker run img gpt-4o"', {"gpt-4o"}),
    # not a use
    ("a.yaml", 'note: "node owners moved off gpt-4o"', set()), ("a.yaml", 'note: "go back to gpt-4o if it gets worse"', set()),
    ("a.yaml", 'note: "make sure the agent beats gpt-4o on this"', set()), ("a.yaml", 'note: "docker images still name gpt-4o"', set()),
    ("a.yaml", 'note: "python services still call gpt-4o"', set()),
    ("a.js", 'x = "https://blog.example/models/gemini-2.5-pro:embedContent-guide"', set()),
    ("a.toml", 'description = "Agent tooling, benchmarked against gpt-4o-mini"', set()),
    ("a.sql", "SELECT 1 /* 'gpt-4o' */;", set()),
    ("p.md", "---\nmodel_note: we moved from gpt-4o\nsummary: |\n  model: gpt-4o\n---\n", set()),
    ("a.py", 'DOCS = "https://aistudio.google.com/docs/models/gemini-2.5-flash"', set()),
    ("c.yaml", 'note: "we dropped gpt-4o after the Q3 review"', set()),
    ("c.yaml", 'models: "gpt-4o, gpt-4.1"', {"gpt-4o", "gpt-4.1"}),
    ("a.rb", 'puts "we like gpt-4o here"', set()),
    ("README.md", "model: gpt-4o\nUse `gpt-4o` for this.", set())])
def test_a_name_is_found_where_people_put_it(tmp_path, name, line, want):
    assert set(_at(tmp_path, name, line + "\n")[0]) == want


def test_a_prompt_file_is_read_for_the_model_it_chooses_and_not_for_its_text(tmp_path):
    page = ("---\ntitle: Moving off gpt-4o\ntags:\n  - gpt-4o-mini\nmodel: gpt-4.1\nfallback_models:\n  - gemini-2.5-flash\n"
            "  - gemini-2.5-pro\nowner: x\n---\nModel: gpt-4o is what we used.\nmodel: gpt-4o\n")
    for name in ("p.md", "p.mdx", "p.prompt"):
        got, _ = _at(tmp_path / name.replace(".", ""), name, page)
        assert got == {"gpt-4.1": [5], "gemini-2.5-flash": [7], "gemini-2.5-pro": [8]}
    assert _at(tmp_path / "open", "p.md", "---\nmodel: gpt-4o\nno end\n")[0] == {}


def test_an_address_gives_the_host_whose_dates_it_follows(tmp_path):
    got, hosted = _at(tmp_path, "a.go", 'u := "https://x-aiplatform.googleapis.com/v1/projects/p/locations/l/publishers/'
                      'google/models/gemini-2.5-flash:generateContent"\n'
                      'v := "https://r.openai.azure.com/openai/deployments/gpt-4o/chat/completions"\n'
                      'w := "https://r.openai.azure.com/openai/deployments/my-chat/chat/completions"\n')
    assert got == {} and set(hosted["Google Cloud"]) == {"publishers/google/models/gemini-2.5-flash"}
    assert set(hosted["Azure"]) == {"azure/gpt-4o"}


@pytest.mark.parametrize("name", ["a.yaml", "a.rb", "a.sh", "a.sql"])
@pytest.mark.parametrize("many", ['gpt-4o "q w e r" ', '"%w[ gpt-4o ', '"gpt-4o" ', "%w[gpt-4o] "])
# work done, not the clock: a busy machine failed these with nothing slow in the code (2026-12-31)
def test_many_names_on_one_line_do_not_take_long(tmp_path, name, many):
    (tmp_path / name).write_text("a: " + many * 40_000)
    start = time.process_time()
    model_names.find(str(tmp_path))
    assert time.process_time() - start < 8


@pytest.mark.parametrize("name", ["a.yaml", "a.rb", "a.sh", "a.sql"])
def test_a_very_long_line_does_not_take_long(tmp_path, name):
    (tmp_path / name).write_text('x: "gpt-4o ' + "a b ' \" %w[ models/ " * 60_000 + '"\n')
    start = time.process_time()
    model_names.find(str(tmp_path))
    assert time.process_time() - start < 8
