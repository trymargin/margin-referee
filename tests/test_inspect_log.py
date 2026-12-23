"""`margin-referee check --source inspect`: the verdict on two Inspect eval logs.

The fixtures are shaped like Inspect's own log format, per ``inspect_ai`` 0.3.292's source
(``inspect_ai/log/_log.py``: ``EvalLog``, ``EvalSpec``, ``EvalSample``;
``inspect_ai/log/_recorders/eval.py``: the ``.eval`` zip with ``header.json`` and
``samples/<id>_epoch_<n>.json``; ``inspect_ai/scorer/_metric.py``: ``Score`` and the C/I/P/N
values).
"""
import json
import zipfile

import pytest

from margin_referee import cli, inspect_log

N = 120


def sample(i, value, cost=0.01, epoch=1, **extra):
    s = {"id": i, "epoch": epoch, "input": f"question {i}", "target": "x",
         "messages": [], "metadata": {},
         "output": {"model": "", "choices": [{"message": {"role": "assistant",
                                                           "content": "x"}}],
                    "completion": "x"},
         "scores": {"match": {"value": value, "answer": "x"}} if value is not None else {},
         "model_usage": {"openai/m": {"input_tokens": 10, "output_tokens": 2,
                                      "total_tokens": 12, "total_cost": cost}}}
    s.update(extra)
    return s


def log(values, cost=0.01, model="openai/gpt-4.1", status="success", epochs=1):
    samples = [sample(i, v, cost, e) for e in range(1, epochs + 1)
               for i, v in enumerate(values)]
    return {"version": 2, "status": status,
            "eval": {"task": "qa", "model": model, "created": "2026-11-28T00:00:00+00:00"},
            "plan": {}, "results": {"scores": []}, "stats": {}, "samples": samples}


BASE = log(["C"] * N)


def check(b, c, **kw):
    return inspect_log.compare(b, c, scorer="match", **kw)


def test_samples_pair_by_id_not_by_order_and_a_cheaper_held_candidate_promotes():
    cand = log(["C"] * N, cost=0.002, model="openai/gpt-4.1-mini")
    cand["samples"].reverse()
    v = check(BASE, cand)
    assert v["cases"] == N and v["lost"] == 0 and v["promoted"]
    assert v["models"] == {"baseline": "openai/gpt-4.1", "candidate": "openai/gpt-4.1-mini"}


def test_an_unpaired_id_is_unanswered_and_blocks_the_promotion():
    cand = log(["C"] * N, cost=0.002)
    cand["samples"] = cand["samples"][1:]  # sample 0 is missing from the candidate's log
    v = check(BASE, cand)
    assert v["unanswered"] == 1 and v["cases"] == N - 1 and not v["promoted"]
    assert v["unanswered_reasons"][0]["reason"] == "not in export"


def test_a_missing_score_is_unanswered_never_a_pass_or_a_fail():
    v = check(BASE, log([None, None] + ["C"] * (N - 2), cost=0.002))
    assert v["unanswered"] == 2 and v["lost"] == 0 and not v["promoted"]
    assert "no 'match' score" in v["unanswered_reasons"][0]["reason"]
    assert v["unscored"] == {"baseline": 0, "candidate": 2}


def test_an_errored_sample_and_a_list_value_are_unanswered():
    cand = log(["C"] * N, cost=0.002)
    cand["samples"][0]["error"] = {"message": "boom", "traceback": "", "traceback_ansi": ""}
    cand["samples"][1]["scores"]["match"]["value"] = [1, 0]
    v = check(BASE, cand)
    assert v["unanswered"] == 2 and v["lost"] == 0
    assert {r["reason"] for r in v["unanswered_reasons"]} == {
        "the sample errored", "the 'match' score is not one value"}


def test_score_values_read_as_inspect_reads_them():
    for raw, want in (("C", 1.0), ("I", 0.0), ("P", 0.5), ("N", 0.0), ("yes", 1.0),
                      ("false", 0.0), ("0.75", 0.75), (True, 1.0), (3, 3.0)):
        assert inspect_log.value(raw) == want, raw
    for raw in ("maybe", [1], {"a": 1}, None, float("nan")):
        assert inspect_log.value(raw) is None, raw
    partial = log(["P"] * N, cost=0.002)
    assert check(BASE, partial)["lost"] == N  # partial credit is not a pass at 1.0
    assert check(log(["P"] * N), partial, threshold=0.5)["lost"] == 0


def test_one_failed_epoch_fails_the_case():
    base, cand = log(["C"] * N, epochs=2), log(["C"] * N, cost=0.002, epochs=2)
    cand["samples"][N]["scores"]["match"]["value"] = "I"  # sample 0, epoch 2
    v = check(base, cand)
    assert v["lost"] == 1 and v["counts"]["candidate"]["repeated"] == N


def test_an_unfinished_log_is_incomplete_evidence():
    v = check(BASE, log(["C"] * N, cost=0.002, status="cancelled"))
    assert not v["promoted"] and "status is cancelled" in v["stopped"]


def test_no_total_cost_claims_no_saving():
    v = check(BASE, log(["C"] * N, cost=None))
    assert v["quality"] == "holds" and not v["promoted"] and v["cost"] == "not_recorded"


def _eval_zip(path, lg):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("header.json", json.dumps({k: v for k, v in lg.items() if k != "samples"}))
        for s in lg["samples"]:
            z.writestr(f"samples/{s['id']}_epoch_{s['epoch']}.json", json.dumps(s))


def test_the_cli_reads_an_eval_zip_and_a_json_log_and_exits_by_the_verdict(tmp_path, capsys):
    _eval_zip(tmp_path / "base.eval", BASE)
    (tmp_path / "cand.json").write_text(json.dumps(log(["C"] * N, cost=0.002)))
    args = ["check", str(tmp_path / "base.eval"), str(tmp_path / "cand.json"),
            "--source", "inspect", "--scorer", "match"]
    assert cli.main(args) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["promoted"] and v["source"] == "inspect" and v["cases"] == N
    (tmp_path / "lost.json").write_text(json.dumps(log(["I"] * 20 + ["C"] * (N - 20), 0.002)))
    assert cli.main(args[:2] + [str(tmp_path / "lost.json")] + args[3:]) == 1
    assert json.loads(capsys.readouterr().out)["decision"] == "do_not_ship"


def test_a_zstd_eval_log_this_python_cannot_read_says_what_to_do(tmp_path, monkeypatch):
    _eval_zip(tmp_path / "z.eval", BASE)

    def unreadable(self, name, *a, **k):
        raise NotImplementedError("That compression method is not supported")
    monkeypatch.setattr(zipfile.ZipFile, "read", unreadable)
    with pytest.raises(ValueError, match="inspect log convert --to json"):
        inspect_log.load(str(tmp_path / "z.eval"))


def test_a_sample_another_model_answered_is_named_and_the_verdict_stands(tmp_path, capsys):
    cand = log(["C"] * N, model="openrouter/anthropic/claude-opus-5.6")
    for i, s in enumerate(cand["samples"]):
        s["output"]["model"] = "claude-opus-5-5" if i < 7 else "claude-opus-5-6"
    v = check(BASE, cand)
    assert v["answered_by_another_model"] == {"candidate": {"claude-opus-5-5": 7}}
    clean = check(BASE, log(["C"] * N, model="openrouter/anthropic/claude-opus-5.6"))
    assert "answered_by_another_model" not in clean and clean["decision"] == v["decision"]
    paths = [tmp_path / "b.json", tmp_path / "c.json"]
    for p, x in zip(paths, (BASE, cand)):
        p.write_text(json.dumps(x))
    cli.main(["check", *map(str, paths), "--source", "inspect", "--scorer", "match"])
    assert "another model answered 7 of the candidate's samples" in capsys.readouterr().err
