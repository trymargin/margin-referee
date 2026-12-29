"""A receipt is made to be sent: it names the results files, never the folders they sit in."""
import argparse
import base64
import json

from margin_referee import cli, receipt


def test_a_receipt_carries_file_names_and_no_folder(tmp_path, capsys):
    home = tmp_path / "Users" / "someone" / "secret-client"
    home.mkdir(parents=True)
    for name in ("before", "after"):
        (home / f"{name}.jsonl").write_text("\n".join(
            json.dumps({"id": f"c{i}", "scores": {"ok": 1}}) for i in range(120)))
    out = tmp_path / "receipt.json"
    cli.main(["check", str(home / "before.jsonl"), str(home / "after.jsonl"),
              "--scorer", "ok", "--receipt", str(out)])
    capsys.readouterr()
    body = base64.b64decode(json.loads(out.read_text())["payload"]).decode()
    assert "someone" not in body and "secret-client" not in body and str(tmp_path) not in body
    assert json.loads(body)["predicate"]["setups"] == {"baseline": "before.jsonl",
                                                       "candidate": "after.jsonl"}


def test_every_kind_of_input_goes_by_its_own_name(tmp_path, monkeypatch):
    client = tmp_path / "client"
    (client / "job-a").mkdir(parents=True)
    (tmp_path / "old").mkdir()
    a, b, odd, bare = (tmp_path / "old/r.jsonl", client / "r.jsonl", client / "a#b.jsonl",
                       client / "results")
    for f in (a, b, odd, bare):
        f.write_text("{}")
    names = receipt.file_names
    assert names(str(a), str(b)) == ["r.jsonl (baseline)", "r.jsonl (candidate)"]
    assert names(str(odd), str(b)) == ["a#b.jsonl", "r.jsonl"]
    assert names(f"{a}#gpt-x", f"{a}#gpt-y") == ["r.jsonl#gpt-x", "r.jsonl#gpt-y"]
    assert names(str(a), str(a)) == ["r.jsonl", "r.jsonl"]
    assert names(str(client / "job-a"), f"{client}/job-a/") == ["job-a (baseline)",
                                                               "job-a (candidate)"]
    monkeypatch.chdir(tmp_path)
    assert names("client/results", "bt:1234") == ["results", "bt:1234"]
    assert names("client/r.jsonl", "missing/r.jsonl") == ["r.jsonl", "missing/r.jsonl"]


def test_model_names_are_never_shortened_even_beside_a_file_of_that_name(tmp_path, monkeypatch):
    (tmp_path / "openai").mkdir()
    (tmp_path / "openai" / "gpt-4.1").write_text("x")
    monkeypatch.chdir(tmp_path)
    seen = {}
    monkeypatch.setattr(receipt, "statement", lambda v, **k: seen.update(k) or {})
    monkeypatch.setattr(receipt, "envelope", lambda st: {})
    args = argparse.Namespace(receipt=str(tmp_path / "out.json"))
    cli._write_receipt(args, {}, "openai/gpt-4.1", "openai/gpt-4.1-mini")
    assert (seen["baseline"], seen["candidate"]) == ("openai/gpt-4.1", "openai/gpt-4.1-mini")
    cli._write_receipt(args, {}, "openai/gpt-4.1", "bt:1", inputs=True)
    assert seen["baseline"] == "gpt-4.1"
