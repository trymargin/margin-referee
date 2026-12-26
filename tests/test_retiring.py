"""``retiring``: what the makers' own pages say about the models you run. The fixtures are rows in the
shape each page had on 2026-12-25, padded so a page still counts as read."""
from datetime import date

import pytest

from margin_referee import cli, retiring

DAY = date(2026, 12, 25)
OPENAI = """
| Shutdown date | Affected model | Status | Recommended replacement | Announced |
| ---- | ---- | ---- | ---- | ---- |
| **Jan 14, 2027** | <a id="x"></a>`gpt-4.1`, `gpt-4.1-2025-04-14` | Deprecated | `gpt-6-luna` | Oct 14, 2026 |
| **Jan 14, 2027** | `gpt-4o`, `gpt-4o-2024-08-06` | Deprecated | `gpt-6-luna` | Oct 14, 2026 |

| Shutdown date | Model | Recommended replacement |
| **Oct 23, 2026** | `gpt-4o-2024-05-13` | `gpt-5.6-sol` |
| **Mar 26, 2026** | `gpt-4-0314` | `gpt-5` or `gpt-4.1` |
| **Jun 13, 2024** Earliest estimate | `gpt-4-0314` Historical price $30.00 | `gpt-4o` |
| **Jan 4, 2024** | Fine-tuning on `gpt-6-luna` Training price | `x` |
""" + "".join(f"| **Jan 4, 2024** | `old-{i}` | `gpt-4o` |\n" for i in range(60))
ANTHROPIC = """
| API model name | Current state | Deprecated | Tentative retirement date |
| :---- | :---- | :---- | :---- |
| claude-haiku-5-5 | Active | N/A | Not sooner than October 7, 2027 |
| claude-haiku-4-5-20251001 | Active | N/A | Not sooner than October 15, 2026 |
| claude-mythos-preview | Deprecated | June 9, 2026 | To be announced |
| claude-opus-4-5-20251101 | Deprecated | November 23, 2026 | January 22, 2027 |
| claude-opus-4-20250514 | Retired | April 14, 2026 | June 15, 2026 |
""" + "".join(f"| claude-old-{i} | Retired | April 14, 2026 | June 15, 2026 |\n" for i in range(12)) + """
| Retirement date | Deprecated model | Recommended replacement |
| January 22, 2027 | `claude-opus-4-5-20251101` | `claude-opus-5-6` or `claude-opus-5-5` |
"""


def _g(*cells):
    return "<tr>\n" + "".join(f"<td>\n{c}\n</td>\n" for c in cells) + "</tr>\n"


GOOGLE = "".join([
    _g("`gemini-4-hydrogen`", "November 12, 2026", "No shutdown date announced", ""),
    _g("`gemini-3.1-flash-lite`", "May 7, 2026", "May 7, 2027", "`gemini-3.5-flash-lite`"),
    _g("`gemini-2.5-flash`", "June 17, 2025", "December 1, 2026", "`gemini-3.5-flash-lite` (`gemini-2.5-flash` is "
       "deprecated. The endpoint automatically routes API requests to `gemini-3.5-flash-lite`.)"),
    _g("`gemini-3.7-flash`", "August 13, 2026", "N/A", "`gemini-3.8-flash` (the endpoint is not shutting down and "
       "automatically routes API requests to `gemini-3.8-flash`)"),
    _g("`gemini-soon`", "May 1, 2026", "January 9, 2027", "`gemini-new` (it will route to `gemini-new`)"),
    _g("`gemini-odd`", "May 1, 2026", "when we say so", ""),
    *(_g(f"`gemini-old-{i}`", "", "June 1, 2026", "`gemini-3.6-flash`") for i in range(40))])
PAGE = {"openai": OPENAI, "claude": ANTHROPIC, "google": GOOGLE}


def _get(url):
    return next(v for k, v in PAGE.items() if k in url)


def _known():
    return [{"id": "openai/gpt-6-luna"}, {"id": "openai/gpt-6.2-sol"}]


def _one(model, **more):
    r = retiring.check([model], today=DAY, get=_get, known=_known, **more)
    return r["models"][0], retiring.exit_code(r), retiring.plain(r)


@pytest.mark.parametrize("model, status, code, to", [
    ("openai/gpt-4.1", "ending", 1, ["gpt-6-luna"]),
    ("gpt-4o-2024-05-13", "ended", 1, ["gpt-5.6-sol"]),              # not gpt-4o's date
    ("gpt-4-0314", "ended", 1, ["gpt-5", "gpt-4.1"]),                # the later of its two dates
    ("ft:gpt-4o:my-org::abc", "ending", 1, ["gpt-6-luna"]),
    ("openai/gpt-6-luna", "not listed", 0, []),                      # only its fine-tuning is
    ("anthropic/claude-haiku-5.5-20261007", "no end announced", 0, []),
    ("claude-haiku-4-5", "no end announced", 0, []),
    ("claude-mythos-preview", "ending, no date yet", 1, []),
    ("anthropic/claude-opus-4.5", "ending", 1, ["claude-opus-5-6", "claude-opus-5-5"]),
    ("claude-opus-4-20250514", "ended", 1, []),
    ("google/gemini-4-hydrogen-20261112:free", "no end announced", 0, []),
    ("gemini-3.1-flash-lite", "ending", 0, ["gemini-3.5-flash-lite"]),   # 133 days away
    ("gemini-2.5-flash", "rerouted", 1, ["gemini-3.5-flash-lite"]),
    ("gemini-3.7-flash", "rerouted", 1, ["gemini-3.8-flash"]),
    ("gemini-soon", "ending", 1, ["gemini-new"]),
    ("gemini-odd", "unknown", 2, []), ("claude-nope", "unknown", 2, []), ("gemini-nope", "unknown", 2, []),
    ("gpt-4o-mni", "unknown", 2, []), ("gpt-6-2-sol", "not listed", 0, []),   # misspelled; the other way to write it
    ("deepseek/deepseek-v4", "unknown", 2, []), ("amazon/claude-haiku-5-5", "unknown", 2, []), ("", "unknown", 2, [])])
def test_what_the_page_says_and_what_it_means(model, status, code, to):
    m, got, text = _one(model)
    assert (m["status"], got, m["replacement"]) == (status, code, to), text


def test_a_quiet_swap_and_a_passed_promise_are_said_in_words():
    assert "ANOTHER MODEL DOES THE WORK, since 2026-12-01" in _one("gemini-2.5-flash")[2]
    assert "notice can come any day" in _one("claude-haiku-4-5")[2]
    assert "still answers, but another model" in _one("gemini-soon")[2]
    assert "ends 2027-01-14, in 20 days" in _one("gpt-4.1")[2]


def test_within_sets_how_soon_counts():
    assert _one("gemini-3.1-flash-lite", within=133)[1] == 1 and _one("gemini-3.1-flash-lite", within=132)[1] == 0


@pytest.mark.parametrize("page", ["", "<html>Sign in</html>", OPENAI[:900]])
def test_a_page_that_changed_shape_is_never_nothing_announced(page):
    r = retiring.check(["gpt-6-luna", "claude-haiku-5-5"], today=DAY, known=_known,
                       get=lambda u: page if "openai" in u else _get(u))
    assert [m["status"] for m in r["models"]] == ["unknown", "no end announced"] and retiring.exit_code(r) == 2


def test_a_page_that_cannot_be_fetched_is_unknown_and_an_ending_model_still_exits_1():
    def get(url):
        if "openai" in url:
            raise OSError("no route")
        return _get(url)
    r = retiring.check(["gpt-6-luna", "claude-opus-4-5"], today=DAY, get=get)
    assert "no route" in r["models"][0]["why"] and retiring.exit_code(r) == 1


def test_only_the_pages_needed_are_fetched_and_no_model_name_is_sent():
    seen = []
    retiring.check(["gpt-4.1", "openai/gpt-4o", "mistral/x"], today=DAY, get=lambda u: seen.append(u) or _get(u))
    assert seen == [retiring.PAGES["OpenAI"][0]]


def test_the_command(monkeypatch, capsys):
    monkeypatch.setattr(retiring.check, "__kwdefaults__", {**retiring.check.__kwdefaults__, "get": _get, "today": DAY})
    assert cli.main(["retiring", "gpt-4.1"]) == 1 and "gpt-6-luna" in capsys.readouterr().out
    assert cli.main(["retiring", "gpt-4.1", "--within", "5", "--json"]) == 0
    assert '"days": 20' in capsys.readouterr().out


def test_when_the_list_of_names_cannot_be_read_an_openai_name_is_unknown():
    def down():
        raise OSError("no route")
    r = retiring.check(["gpt-6-luna", "gpt-4.1"], today=DAY, get=_get, known=down)
    assert [m["status"] for m in r["models"]] == ["unknown", "ending"] and "no route" in r["models"][0]["why"]
