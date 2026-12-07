"""MAR-2354: a worse case links to its candidate run in LangSmith, from LangSmith's own app_path."""
from margin_referee import langsmith


def _exp(passed, paths=True):
    runs = [{"id": f"r{i}", "reference_example_id": f"ex{i}", "status": "success",
             "total_cost": 0.01, **({"app_path": f"/o/t/projects/p/s/r/r{i}"} if paths else {})}
            for i in range(len(passed))]
    return {"runs": runs, "ui": "https://smith.langchain.com",
            "feedback": [{"run_id": f"r{i}", "key": "correct", "score": p}
                         for i, p in enumerate(passed)]}


def test_each_worse_case_links_to_its_candidate_run():
    v = langsmith.compare(_exp([1] * 120), _exp([0, 0] + [1] * 118), key="correct")
    assert set(v["worse_cases"]) == {"example:ex0", "example:ex1"}
    assert v["case_links"] == {"example:ex0": "https://smith.langchain.com/o/t/projects/p/s/r/r0",
                               "example:ex1": "https://smith.langchain.com/o/t/projects/p/s/r/r1"}


def test_no_app_path_or_no_ui_means_no_link_never_a_guess():
    v = langsmith.compare(_exp([1] * 120), _exp([0] + [1] * 119, paths=False), key="correct")
    assert "case_links" not in v
    cand = _exp([0] + [1] * 119)
    cand.pop("ui")
    assert "case_links" not in langsmith.compare(_exp([1] * 120), cand, key="correct")


def test_the_app_host_is_mapped_from_the_api_base_as_the_sdk_does():
    assert langsmith.ui_host("https://api.smith.langchain.com") == "https://smith.langchain.com"
    assert langsmith.ui_host("https://eu.api.smith.langchain.com") == "https://eu.smith.langchain.com"
    assert langsmith.ui_host("https://ls.acme.dev/api") == "https://ls.acme.dev"
