"""`margin-referee check` on two LangSmith experiments: an Engine fix or a SmithTune model against
the baseline it was graded against.

The fixtures are shaped like LangSmith's API responses, per its published OpenAPI document
(https://api.smith.langchain.com/openapi.json, read 2026-11-27):

* ``GET /api/v2/sessions`` -> ``{"items": [Session], "next_cursor"}``
  (https://docs.langchain.com/langsmith/ , "Tracing projects").
* ``POST /api/v2/runs/query`` -> ``{"items": [RunResponse], "next_cursor"}``; a run carries
  ``id``, ``reference_example_id``, ``error``, ``status`` (SUCCESS, ERROR, PENDING, INTERRUPTED,
  CANCELLED), ``total_cost`` (a number), ``metadata``, ``is_root``.
* ``POST /api/v1/runs/query`` (deprecated) -> ``{"runs": [RunSchema], "cursors": {"next"}}``;
  ``total_cost`` is a decimal string, metadata is ``extra.metadata``, a root has
  ``parent_run_id: null``.
* ``GET /api/v1/feedback`` -> ``[FeedbackSchema]``: ``id``, ``run_id``, ``key``, ``score``
  (number, boolean or null), ``value``; ``limit`` at most 100, ``offset``.
* ``GET /api/v1/examples`` -> ``[Example]``: ``id``, ``metadata`` (``dataset_split`` is a list).

No test reaches LangSmith: the transport is a fake.
"""
import json

import pytest

from margin_referee import cli, experiments, langsmith

N = 120


def run(side, i, cost=0.01, rep=0, **extra):
    r = {"id": f"{side}-run-{i}-{rep}", "reference_example_id": f"ex-{i}", "is_root": True,
         "status": "SUCCESS", "error": None, "total_cost": cost, "metadata": {}}
    r.update(extra)
    return r


def fb(run_id, score, key="correctness", **extra):
    return {"id": f"fb-{run_id}-{key}", "run_id": run_id, "key": key, "score": score,
            "value": None, **extra}


def exp(side, passed, cost=0.01):
    """One experiment: ``passed[i]`` is example i's 0/1 score, or None for no feedback row."""
    runs = [run(side, i, cost) for i in range(len(passed))]
    return {"runs": runs, "feedback": [fb(r["id"], p) for r, p in zip(runs, passed)
                                       if p is not None], "examples": []}


BASE = exp("b", [1] * N)


def check(b, c, **kw):
    return langsmith.compare(b, c, key="correctness", **kw)


def test_cases_pair_by_reference_example_id_not_by_run_order():
    cand = exp("c", [1] * N, 0.002)
    cand["runs"].reverse()
    v = check(BASE, cand)
    assert v["cases"] == N and v["lost"] == 0 and v["promoted"] and v["spend_usd"] == 0.0


def test_a_root_run_with_no_example_is_left_out_and_counted():
    cand = exp("c", [1] * N, 0.002)
    cand["runs"].append(run("c", 999, reference_example_id=None))
    cand["runs"].append(run("c", 0, is_root=False))  # a child span is not a case
    v = check(BASE, cand)
    assert v["cases"] == N and v["counts"]["candidate"]["unlinked"] == 1
    assert v["counts"]["candidate"]["runs"] == N + 1


def test_a_missing_score_is_unanswered_never_a_fail():
    v = check(BASE, exp("c", [None, None] + [1] * (N - 2), 0.002))
    assert v["unanswered"] == 2 and v["lost"] == 0 and v["cases"] == N - 2
    assert not v["promoted"] and "no 'correctness' feedback" in v["why"]
    assert v["unscored"] == {"baseline": 0, "candidate": 2}


def test_a_category_label_with_no_score_is_unanswered():
    cand = exp("c", [1] * N, 0.002)
    cand["feedback"][0] = fb(cand["runs"][0]["id"], None, value="mostly right")
    v = check(BASE, cand)
    assert v["unanswered"] == 1 and v["lost"] == 0
    assert v["unanswered_reasons"][0]["reason"].endswith("has no numeric score")


@pytest.mark.parametrize("broken,why", [
    ({"error": "RateLimitError('429')", "status": "ERROR"}, "the run errored"),
    ({"status": "error"}, "the run errored"),
    ({"status": "PENDING"}, "the run did not finish (pending)")])
def test_an_errored_or_unfinished_run_is_unanswered_even_with_a_score(broken, why):
    cand = exp("c", [0] + [1] * (N - 1), 0.002)  # the evaluator scored the errored run 0
    cand["runs"][0].update(broken)
    v = check(BASE, cand)
    assert v["unanswered"] == 1 and v["lost"] == 0 and not v["promoted"]
    assert v["unanswered_reasons"][0]["reason"] == why


def test_a_numeric_score_passes_at_the_threshold():
    cand = exp("c", [0.8] * 60 + [0.79] * 60, 0.002)
    base = exp("b", [0.9] * N)
    assert check(base, cand)["cases"] == N and check(base, cand)["candidate_passed"] == 0
    v = check(base, cand, threshold=0.8)
    assert v["baseline_passed"] == N and v["candidate_passed"] == 60 and v["lost"] == 60


def test_a_boolean_score_is_a_determined_score():
    v = check(BASE, exp("c", [True] * (N - 1) + [False], 0.002))
    assert v["candidate_passed"] == N - 1 and v["lost"] == 1 and v["unanswered"] == 0


def test_only_the_named_key_decides():
    cand = exp("c", [1] * N, 0.002)
    cand["feedback"] += [fb(r["id"], 0, key="conciseness") for r in cand["runs"]]
    assert check(BASE, cand)["promoted"]
    assert langsmith.compare(BASE, cand, key="conciseness")["cases"] == 0


def test_repeats_pass_only_when_every_repeat_passed():
    cand = exp("c", [1] * N, 0.002)
    again = run("c", 0, 0.002, rep=1)
    cand["runs"].append(again)
    cand["feedback"].append(fb(again["id"], 0))
    v = check(BASE, cand)
    assert v["cases"] == N and v["lost"] == 1 and v["counts"]["candidate"]["repeated"] == 1


def test_a_repeat_with_no_score_leaves_the_case_unanswered_unless_another_failed():
    cand = exp("c", [1] * N, 0.002)
    cand["runs"] += [run("c", 0, 0.002, rep=1), run("c", 1, 0.002, rep=1)]  # neither is scored
    cand["feedback"][1]["score"] = 0  # example 1's first repeat failed outright
    v = check(BASE, cand)
    assert v["unanswered"] == 1 and v["lost"] == 1 and v["cases"] == N - 1


def test_recorded_cost_is_the_mean_total_cost_per_case():
    v = check(BASE, exp("c", [1] * N, 0.002))
    assert v["baseline_cost_per_case"] == pytest.approx(0.01)
    assert v["candidate_cost_per_case"] == pytest.approx(0.002) and v["cost"] == "cheaper"


def test_v1_decimal_string_cost_is_read():
    v = check(BASE, exp("c", [1] * N, "0.0020000"))
    assert v["candidate_cost_per_case"] == pytest.approx(0.002) and v["promoted"]


@pytest.mark.parametrize("cost", [None, 0, "0", "n/a", True])
def test_no_recorded_cost_is_not_recorded_and_never_a_saving(cost):
    v = check(BASE, exp("c", [1] * N, cost))
    assert v["quality"] == "holds" and not v["promoted"] and v["cost"] == "not_recorded"
    assert v["candidate_cost_per_case"] is None and "no total_cost" in v["why"]


def test_one_run_without_cost_means_no_saving_is_claimed():
    cand = exp("c", [1] * N, 0.002)
    cand["runs"][7]["total_cost"] = None
    v = check(BASE, cand)
    assert not v["promoted"] and v["cost"] == "unknown" and "some runs carry no" in v["why"]


def test_segments_come_from_run_metadata_then_the_dataset_split():
    base, cand = exp("b", [1] * N), exp("c", [0] * 30 + [1] * (N - 30), 0.002)
    split = [{"id": f"ex-{i}", "metadata": {"dataset_split": ["hard" if i < 60 else "easy"]}}
             for i in range(N)]
    for d in (base, cand):  # an example in two splits has no single segment
        d["examples"] = split + [{"id": "ex-x", "metadata": {"dataset_split": ["a", "b"]}}]
    cand["runs"][100]["metadata"] = {"segment": "vip"}  # a run's own label wins over the split
    v = check(base, cand)
    seg = {s["segment"]: s for s in v["segments"]}
    assert seg["hard"]["cases"] == 60 and seg["hard"]["lost"] == 30
    assert seg["easy"]["cases"] == 59 and seg["easy"]["lost"] == 0  # one case is "vip" instead


def test_v1_run_shape_reads_the_same():
    """A file exported from the deprecated v1 query: ``extra.metadata``, ``parent_run_id``."""
    v1 = {"runs": [{"id": f"c-{i}", "reference_example_id": f"ex-{i}", "parent_run_id": None,
                    "status": "success", "error": None, "total_cost": "0.002",
                    "extra": {"metadata": {"segment": "s"}}} for i in range(N)]
          + [{"id": "child", "reference_example_id": "ex-0", "parent_run_id": "c-0"}],
          "cursors": {"next": None},
          "feedback": [fb(f"c-{i}", 1) for i in range(N)]}
    v = check(BASE, langsmith.parse(json.dumps(v1)))
    assert v["cases"] == N and v["promoted"]


def test_jsonl_of_runs_and_feedback_rows_parses():
    cand = exp("c", [1] * N, 0.002)
    text = "\n".join(json.dumps(r) for r in cand["runs"] + cand["feedback"])
    got = langsmith.parse(text)
    assert len(got["runs"]) == N and len(got["feedback"]) == N
    assert langsmith.parse("") == {"runs": [], "feedback": [], "examples": []}


@pytest.mark.parametrize("cand_scores", [
    [1] * N, [0, 0] + [1] * (N - 2), [0] * 20 + [1] * (N - 20), [1] * 30, [1] * (N - 1)])
def test_the_verdict_equals_the_braintrust_path_on_the_same_pairs(cand_scores):
    """Known answer: the same pass/fail pairs and costs through both readers give one verdict."""
    def bt(scores, cost):
        return [{"span_id": f"s{i}", "root_span_id": f"s{i}", "origin": {"id": f"ex-{i}"},
                 "scores": {"correctness": s}, "metrics": {"estimated_cost": cost}}
                for i, s in enumerate(scores)]
    n = len(cand_scores)
    ls = check(exp("b", [1] * N if n == N - 1 else [1] * n), exp("c", cand_scores, 0.002))
    theirs = experiments.compare(bt([1] * N if n == N - 1 else [1] * n, 0.01),
                                 bt(cand_scores, 0.002), scorer="correctness")
    same = ("decision", "quality", "cost", "promoted", "cases", "lost", "won", "unanswered",
            "baseline_passed", "candidate_passed", "cases_needed", "basis", "quality_gap",
            "baseline_cost_per_case", "candidate_cost_per_case", "spend_usd")
    for k in same:
        assert ls[k] == theirs[k], k
    assert set(theirs) - set(ls) == set()  # the same verdict shape, plus LangSmith's counts
    if n != N - 1:
        assert ls["why"] == theirs["why"]


class FakeLangSmith:
    """The four endpoints, paged as the API pages them."""

    def __init__(self, runs, feedback, examples=(), dataset="ds-1", run_page=100):
        self.runs, self.feedback, self.examples = list(runs), list(feedback), list(examples)
        self.dataset, self.run_page, self.calls = dataset, run_page, []

    def __call__(self, method, path, payload):
        self.calls.append((method, path, dict(payload)))
        if (method, path) == ("GET", "/api/v2/sessions"):
            if payload.get("name") not in (None, "engine-fix") and "id" not in payload:
                return {"items": [], "next_cursor": None}
            return {"items": [{"id": "11111111-2222-3333-4444-555555555555",
                               "name": "engine-fix", "start_time": "2026-11-20T09:00:00Z",
                               "reference_dataset_id": self.dataset}], "next_cursor": None}
        if (method, path) == ("POST", "/api/v2/runs/query"):
            start = int(payload.get("cursor") or 0)
            end = start + self.run_page
            return {"items": self.runs[start:end],
                    "next_cursor": str(end) if end < len(self.runs) else None}
        rows = {"/api/v1/feedback": self.feedback, "/api/v1/examples": self.examples}[path]
        assert method == "GET" and payload["limit"] <= 100
        return rows[payload["offset"]:payload["offset"] + payload["limit"]]


def test_fetch_pages_runs_by_cursor_and_feedback_by_offset_to_the_end():
    cand = exp("c", [1] * 250, 0.002)
    examples = [{"id": f"ex-{i}", "metadata": {"dataset_split": ["base"]}} for i in range(250)]
    api = FakeLangSmith(cand["runs"], cand["feedback"], examples)
    got = langsmith.fetch("engine-fix", api)
    assert (len(got["runs"]), len(got["feedback"]), len(got["examples"])) == (250, 250, 250)
    assert not got["truncated"] and got["experiment"]["name"] == "engine-fix"
    paths = [p for _, p, _ in api.calls]
    assert paths.count("/api/v2/runs/query") == 3 and paths.count("/api/v1/feedback") == 3
    first = next(b for m, p, b in api.calls if p == "/api/v2/runs/query")
    assert first["project_ids"] == ["11111111-2222-3333-4444-555555555555"]
    assert first["is_root"] is True and first["min_start_time"] == "2026-11-20T09:00:00Z"
    assert "INPUTS" not in first["selects"] and "OUTPUTS" not in first["selects"]
    # a v2 run carries only what is selected: START_TIME dates the runs, METADATA the segment
    assert "START_TIME" in first["selects"] and "METADATA" in first["selects"]
    assert api.calls[0][2] == {"name": "engine-fix", "page_size": 2}
    assert [b["offset"] for _, p, b in api.calls if p == "/api/v1/feedback"] == [0, 100, 200]
    v = check(exp("b", [1] * 250), got)
    assert v["cases"] == 250 and v["promoted"] and v["segments"] == []


def test_fetch_by_id_asks_for_the_id_and_a_page_limit_says_truncated():
    cand = exp("c", [1] * 250, 0.002)
    api = FakeLangSmith(cand["runs"], cand["feedback"])
    got = langsmith.fetch("11111111-2222-3333-4444-555555555555", api, max_pages=2)
    assert api.calls[0][2]["id"] == ["11111111-2222-3333-4444-555555555555"]
    assert got["truncated"] and len(got["runs"]) == 200 and got["feedback"] == []


def test_an_unknown_experiment_is_refused_not_read_as_empty():
    with pytest.raises(ValueError, match="no LangSmith experiment"):
        langsmith.fetch("no-such", FakeLangSmith([], []))


def test_the_cli_reads_exported_files_and_exits_by_the_verdict(tmp_path, capsys):
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    b.write_text(json.dumps(BASE))
    c.write_text(json.dumps(exp("c", [1] * N, 0.002)))
    args = ["check", str(b), str(c), "--source", "langsmith", "--key", "correctness"]
    assert cli.main(args) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["promoted"] and v["source"] == "langsmith" and v["scorer"] == "correctness"
    c.write_text(json.dumps(exp("c", [None] + [1] * (N - 1), 0.002)))
    assert cli.main(args + ["--receipt", str(tmp_path / "r.json")]) == 2  # one unanswered
    assert json.loads((tmp_path / "r.json").read_text())


def test_ls_without_a_key_is_refused(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="LANGSMITH_API_KEY"):
        cli.main(["check", "ls:base", "ls:cand", "--key", "correctness"])
