"""``retiring``: what the makers' own pages say about the models you run. The fixtures are rows in the
shape each page had on 2026-12-25, padded so a page still counts as read."""
import http.client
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
_c = "| [`{0}`](https://docs.cloud.google.com/x/{0}.md.txt) | May 1, 2026 | {1} | {2} |\n".format
CLOUD = "".join([
    "| Model ID | Release date | Retirement date | Replacement model ID |\n",
    _c("gemini-3.8-flash", "September 2, 2027 or later", ""), _c("gemini-4-neon", "No retirement date announced", ""),
    _c("gemini-2.5-flash", "October 20, 2026", "[`gemini-3.8-flash`](https://x) or [`gemini-3.5-flash-lite`](https://x)"),
    _c("gemini-3.7-flash", "January 28, 2027", "[`gemini-3.8-flash`](https://x)"), _c("gemini-blank", "", ""),
    _c("gemini-embedding-001", "No sooner than January 20, 2027", ""),
    "### Retired models\n", _c("gemini-2.0-flash", "June 1, 2026", "`gemini-2.5-flash`"),
    *(_c(f"gemini-gone-{i}", "June 1, 2026", "") for i in range(30))])
def _b(model, *regions):
    many = len(regions) > 1
    return f"- **Anthropic**\n  - **Model name:** X\n  - **Model ID:** {model}\n" + "".join(
        f"  - **Regions:** {at} / **Legacy date:** May 1, 2026 / **EOL date:** {day} / **Public start date:** May 1, 2026\n" if many
        else f"  - **Regions:** {at}\n  - **Legacy date:** May 1, 2026\n  - **EOL date:** {day}\n" for at, day in regions)


BEDROCK = "".join([
    "**Models with a scheduled EOL date**\n",
    _b("anthropic.claude-sonnet-4-5-20250929-v1:0", ("us-east-1, eu-west-1", "April 8, 2027"), ("us-gov-west-1", "April 27, 2027")),
    _b("deepseek.v3-v1:0 (bedrock-runtime), deepseek.v3.1 (bedrock-mantle)", ("us-east-2", "March 30, 2027")),
    "**Models that have reached EOL**\n",
    _b("meta.llama3-1-405b-instruct-v1:0", ("us-west-2", "July 7, 2026")),
    _b("amazon.nova-reel-v1:0", ("us-east-1, eu-west-1", "March 1, 2027")), _b("amazon.nova-reel-v1:1", ("us-east-1", "March 1, 2027")),
    _b("anthropic.claude-opus-4-1-20250805-v1:0", ("us-east-1, us-west-2", "January 8, 2027")),
    _b("anthropic.claude-3-haiku-20240307-v1:0", ("us-east-1, us-east-2, us-west-2, eu-west-1", "September 10, 2026"),
       ("ca-central-1", "January 27, 2027")),
    _b("anthropic.claude-3-5-sonnet-20240620-v1:0", ("us-east-1", "June 1, 2026")),
    _b("anthropic.claude-3-5-sonnet-20241022-v2:0", ("us-east-1", "June 9, 2027")),
    *(_b(f"cohere.old-{i}-v1:0", ("us-east-1", "June 1, 2026")) for i in range(40))])
def _az(model, version, day, to="—"):
    return f"| {model} | {version} | GA | {day} | {to} |\r\n"


AZURE = "".join([
    "## Foundry Models sold by Azure\r\n\r\n### Azure OpenAI\r\n\r\n| Model | Version | Lifecycle | Retirement date | Replacement |\r\n",
    _az("gpt-4.1", "2025-04-14", "2027-04-14"),
    _az("gpt-4o", "2024-05-13", "2027-01-14^2^", "gpt-5.1 (2025-11-13)"),
    _az("gpt-4o", "2024-08-06", "2027-04-14^3^", "Global and Data Zone: gpt-6-luna (2026-09-22)Regional: gpt-5.1 (2025-11-13)"),
    _az("gpt-odd", "1", "2027-01-05"), _az("gpt-odd", "2", "No earlier than 2027-01-01"),
    _az("gpt-chat-latest", "2026-05-05", "2026-11-17"), _az("gpt-chat-latest", "2026-10-07", "2027-02-02"),
    _az("o3", "2025-04-16", "2026-11-19", "gpt-5.6-sol^4^"), _az("text-embedding-3-small", "1", "2028-02-09"),
    *(_az(f"old-{i}", "1", "2026-06-01") for i in range(40)),
    "#### Fine-tuned models\r\n\r\n| gpt-4.1 | 2025-04-14 | No earlier than 2027-04-14^1^ | 2027-10-14 |\r\n",
    "### Cohere\r\n", _az("gpt-9", "1", "2027-01-01")])
_CC = "https://docs.cloud.google.com/gemini/platform/models/partner-models/claude"
CLAUDE = {"opus-4-5": "**Retirement Date:** January 22, 2027.", "haiku-4-5": "**Retirement Date:** February 28, 2027.",
          "opus-5-6": "**Retirement date:** Not sooner than December 21, 2027.", "sonnet-4-6": "No date here.",
          **{f"opus-9-{i}": "**Retirement Date:** June 1, 2026." for i in range(5)}}
GONE = """# Partner model deprecations

## Anthropic's Claude Opus 4.5 on Google Cloud

It is **deprecated as of November 23, 2026** and will be
**shut down on January 22, 2027**.

## Claude Sonnet 4.5 on Google Cloud

It was **deprecated as of
September 29, 2026** and **shut down on December 8, 2026** .

## Claude 3.5 Sonnet v2 on Google Cloud

**shut down on February 19, 2026**
"""
PAGE = {"deprecations/partner-models": GONE, **{f"claude/{n}.md": x for n, x in CLAUDE.items()},
        "partner-models/claude.md": "\n".join(f"[Claude]({_CC}/{n}.md.txt) text" for n in CLAUDE),
        "microsoft": AZURE, "docs.aws": BEDROCK, "docs.cloud": CLOUD, "openai": OPENAI, "claude": ANTHROPIC, "google": GOOGLE}


def _get(url):
    return next(v for k, v in PAGE.items() if k in url)


@pytest.mark.parametrize("name, status, day, why", [
    ("vertex_ai/gemini-2.5-flash", "ended", "2026-10-20", "still lists it"),
    ("publishers/google/models/gemini-2.5-flash@default", "ended", "2026-10-20", "still lists it"),
    ("google-vertex/gemini-2.0-flash", "ended", "2026-06-01", None),
    ("google_vertexai:gemini-2.0-flash", "ended", "2026-06-01", None),
    ("gemini-2.0-flash@default", "ended", "2026-06-01", None),
    ("vertex_ai/gemini-2.0-flash-001", "ended", "2026-06-01", "not this exact version"),
    ("vertex_ai/gemini-3.7-flash", "ending", "2027-01-28", None),
    ("vertex_ai/gemini-3.8-flash", "no end announced", "2027-09-02", "stays at least"),
    ("vertex_ai/gemini-4-neon", "no end announced", None, None),
    ("vertex_ai/gemini-embedding-001", "no end announced", "2027-01-20", "stays at least"),
    ("vertex_ai/gemini-blank", "unknown", None, "could not be read"),
    ("vertex_ai/gemini-9", "unknown", None, "does not name it"),
    ("vertex_ai/gemini-10", "unknown", None, "does not name it")])
def test_google_cloud_has_its_own_dates(name, status, day, why):
    m = retiring.check([name], today=DAY, get=_get, known=_known)["models"][0]
    assert (m["status"], m["date"]) == (status, day) and (why in m["why"] if why else m["why"] is None)


@pytest.mark.parametrize("name, status, day, past, why", [
    ("anthropic.claude-opus-4-1-20250805-v1:0", "ending", "2027-01-08", None, "2027-01-08 for us-east-1, us-west-2"),
    ("bedrock/us.anthropic.claude-opus-4-1-20250805-v1:0", "ending", "2027-01-08", None, "us-east-1"),
    ("arn:aws:bedrock:us-east-1:1:inference-profile/us.anthropic.claude-opus-4-1-20250805-v1:0", "ending", "2027-01-08", None, "us"),
    ("anthropic.claude-3-haiku-20240307-v1:0", "ended", "2026-09-10", "some regions", "us-west-2 and 1 more; 2027-01-27 for ca-central-1"),
    ("anthropic.claude-3-5-sonnet-20240620-v1:0", "ended", "2026-06-01", None, "us-east-1"),
    ("anthropic.claude-3-5-sonnet-20241022-v2:0", "ending", "2027-06-09", None, "us-east-1"),
    ("us.anthropic.claude-3-haiku-20240307-v1:0", "ended", "2026-09-10", None, "us-west-2. In a region it does not list"),
    ("ca.anthropic.claude-3-haiku-20240307-v1:0", "ending", "2027-01-27", None, "ca-central-1"),
    ("apac.anthropic.claude-3-haiku-20240307-v1:0", "unknown", None, None, "other regions only"),
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "ending", "2027-04-08", None, "us-east-1"),
    ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", "ending", "2027-04-27", None, "us-gov-west-1"),
    ("anthropic.claude-opus-4-1-20250805", "ending", "2027-01-08", None, "us-east-1"),
    ("anthropic.claude-3-5-sonnet-20241022-v2:0:200k", "ending", "2027-06-09", None, "us-east-1"),
    ("amazon.nova-reel-v1", "ending", "2027-03-01", None, "us-east-1, eu-west-1. In"),
    ("deepseek.v3.1", "ending", "2027-03-30", None, "us-east-2"),
    ("meta.llama3-1-405b-instruct-v1:0", "ended", "2026-07-07", None, "us-west-2"),
    ("anthropic.claude-opus-4-5-20251101-v1:0", "unknown", None, None, "Anthropic ends it on"),
    ("cohere.old-3-v1:0", "ended", "2026-06-01", None, "us-east-1"),
    ("global.anthropic.claude-haiku-4-5-20251001-v1:0", "not listed", None, None, "model card"),
    ("anthropic.claude-opus-99-v1:0", "unknown", None, None, "does not show that it exists"),
    ("amazon.nova-pro-v1:0", "unknown", None, None, "does not show that it exists")])
def test_amazon_bedrock_has_its_own_dates_by_region(name, status, day, past, why):
    m = retiring.check([name], today=DAY, get=_get, known=_known)["models"][0]
    assert (m["maker"], m["status"], m["date"], m["past"]) == ("Amazon Bedrock", status, day, past) and why in m["why"], m


@pytest.mark.parametrize("name, status, day, past, why", [
    ("azure/gpt-4.1", "ending", "2027-04-14", None, "2027-04-14 for version 2025-04-14"),
    ("azure/gpt-4o", "ending", "2027-01-14", None, "2027-01-14 for version 2024-05-13; 2027-04-14 for version 2024-08-06"),
    ("azure/gpt-4o-2024-08-06", "ending", "2027-04-14", None, "for version 2024-08-06"),
    ("azure/gpt-4o:2024-08-06", "ending", "2027-04-14", None, "for version 2024-08-06"),
    ("azure/gpt-odd", "unknown", None, None, "no plain date for version 2"),
    ("azure_ai/gpt-chat-latest", "ended", "2026-11-17", "some versions", "2027-02-02"),
    ("azure-openai/o3", "ended", "2026-11-19", None, "any name"),
    ("azure/text-embedding-3-small", "ending", "2028-02-09", None, "version 1"),
    ("azure/gpt-4o-2023-01-01", "unknown", None, None, "does not name it"),
    ("azure/gpt-9", "unknown", None, None, "does not name it")])
def test_azure_has_its_own_dates_by_version(name, status, day, past, why):
    m = retiring.check([name], today=DAY, get=_get, known=_known)["models"][0]
    assert (m["maker"], m["status"], m["date"], m["past"]) == ("Azure", status, day, past) and why in m["why"], m


class _Slow:
    """A reply that arrives one byte at a time and never ends."""
    def read1(self, n):
        return b"x"


def test_a_page_cut_off_half_way_is_an_ordinary_read_failure():
    from margin_referee.start import whole

    class Cut:
        def read1(self, n):
            raise http.client.IncompleteRead(b"half")
    with pytest.raises(OSError, match="broke off"):
        whole(Cut())


def test_a_page_that_never_finishes_is_given_up_on():
    from margin_referee.start import whole
    with pytest.raises(OSError, match="still arriving"):
        whole(_Slow(), seconds=0.05)
    with pytest.raises(OSError, match="far larger"):
        whole(_Slow(), most=100)


def test_azures_replacements_are_the_models_it_names():
    r = retiring.check(["azure/gpt-4o-2024-08-06", "azure/o3"], today=DAY, get=_get, known=_known)
    assert [m["replacement"] for m in r["models"]] == [["gpt-6-luna", "gpt-5.1"], ["gpt-5.6-sol"]]


@pytest.mark.parametrize("change", [("### Azure OpenAI", "### OpenAI"), ("Fine-tuned models", "Tuned"), ("| 2027", "| in 2027")])
def test_an_azure_page_with_another_layout_is_refused(change):
    get = lambda url: AZURE.replace(*change).replace("| 2026", "| in 2026") if "microsoft" in url else _get(url)  # noqa: E731
    m = retiring.check(["azure/gpt-4.1"], today=DAY, get=get, known=_known)["models"][0]
    assert m["status"] == "unknown" and ("could not read" in m["why"] or "no plain date" in m["why"])


@pytest.mark.parametrize("change", [("**Regions:**", "**Where:**"), ("reached EOL", "gone"), ("scheduled EOL", "planned")])
def test_a_bedrock_page_with_another_layout_is_refused(change):
    get = lambda url: BEDROCK.replace(*change) if "docs.aws" in url else _get(url)  # noqa: E731
    m = retiring.check(["meta.llama3-1-405b-instruct-v1:0"], today=DAY, get=get, known=_known)["models"][0]
    assert m["status"] == "unknown" and "could not read" in m["why"]


@pytest.mark.parametrize("word", ["amazon.com", "meta.json", "openai.types", "mistral.yaml", "anthropic.com", "google.auth"])
def test_a_domain_or_a_module_is_not_a_bedrock_model(word):
    assert retiring.check([word], today=DAY, get=_get, known=_known)["models"][0]["maker"] is None


def test_a_model_gone_from_some_regions_is_not_called_switched_off():
    said = retiring.plain(retiring.check(["anthropic.claude-3-haiku-20240307-v1:0"], today=DAY, get=_get, known=_known))
    assert "SWITCHED OFF IN SOME REGIONS, first on 2026-09-10." in said


@pytest.mark.parametrize("name, status, day, why", [
    ("vertex_ai/claude-opus-4-5", "ending", "2027-01-22", None), ("claude-haiku-4-5@20251001", "ending", "2027-02-28", None),
    ("publishers/anthropic/models/claude-opus-4-5@20251101", "ending", "2027-01-22", None),
    ("vertex_ai/claude-opus-9-1", "ended", "2026-06-01", None),
    ("vertex_ai/claude-opus-5-6", "no end announced", "2027-12-21", "stays at least"),
    ("vertex_ai/claude-sonnet-4-6", "unknown", None, "date could not be read"),
    ("vertex_ai/claude-sonnet-4-5", "ended", "2026-12-08", None), ("claude-sonnet-4-5@20250929", "ended", "2026-12-08", None),
    ("claude-3-5-sonnet-v2@20241022", "ended", "2026-02-19", None),
    ("vertex_ai/claude-opus-99", "unknown", None, "may be gone already")])
def test_claude_on_google_cloud_has_its_own_dates(name, status, day, why):
    m = retiring.check([name], today=DAY, get=_get, known=_known)["models"][0]
    assert (m["maker"], m["status"], m["date"]) == ("Claude on Google Cloud", status, day) and (not why or why in m["why"]), m


def test_the_pages_asked_for_do_not_show_which_model_you_run():
    def asked(name):
        urls = []
        retiring.check([name], today=DAY, get=lambda u: urls.append(u) or _get(u), known=_known)
        return sorted(urls)
    assert asked("vertex_ai/claude-opus-4-5") == asked("vertex_ai/claude-haiku-4-5") and len(asked("vertex_ai/claude-opus-4-5")) == 11


def test_the_earlier_day_is_given_when_google_clouds_two_pages_differ():
    get = lambda u: GONE.replace("January 22, 2027", "March 1, 2027") if "deprecations/partner" in u else _get(u)  # noqa: E731
    assert retiring.check(["vertex_ai/claude-opus-4-5"], today=DAY, get=get, known=_known)["models"][0]["date"] == "2027-01-22"


def test_a_broken_list_of_claude_pages_is_refused():
    get = lambda u: "<html>blocked</html>" if u.endswith("partner-models/claude.md.txt") else _get(u)  # noqa: E731
    m = retiring.check(["vertex_ai/claude-opus-4-5"], today=DAY, get=get, known=_known)["models"][0]
    assert m["status"] == "unknown" and "could not read" in m["why"]


@pytest.mark.parametrize("how", [OSError("no route"), http.client.IncompleteRead(b""), RuntimeError("odd")])
def test_one_claude_page_down_is_said_for_that_model_only(how):
    def get(url):
        if "opus-5-6" in url or "deprecations/partner" in url:
            raise how
        return _get(url)
    r = retiring.check(["vertex_ai/claude-opus-5-6", "vertex_ai/claude-haiku-4-5"], today=DAY, get=get, known=_known)
    assert [m["status"] for m in r["models"]] == ["unknown", "ending"]


def test_one_model_has_two_answers_on_googles_two_services():
    r = retiring.check(["gemini-2.5-flash", "vertex_ai/gemini-2.5-flash"], today=DAY, get=_get, known=_known)
    assert [m["status"] for m in r["models"]] == ["rerouted", "ended"]
    said = retiring.plain(r)
    assert "vertex_ai/gemini-2.5-flash: PAST ITS RETIREMENT DATE, 2026-10-20." in said and "SWITCHED OFF" not in said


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
