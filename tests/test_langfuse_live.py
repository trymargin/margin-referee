"""`margin-referee check lf:<name> lf:<name>` reads two Langfuse experiments live (MAR-2444).

The fake server answers on the shapes in Langfuse's published OpenAPI spec (read 2026-12-24):
``GET /api/public/experiment-items`` (Basic auth, ``fromStartTime`` required, ``limit`` at most
100, ``meta.cursor`` omitted on the last page) and ``GET /api/public/projects``. The requests go
over real HTTP through the same transport a user's run takes.
"""
import base64
import http.server
import json
import threading
import urllib.parse

import pytest

from margin_referee import cli, langfuse_experiment as lf

PK, SK = "pk-lf-test", "sk-lf-test"
N = 120


def item(name, i, value, eid=None):
    return {"id": f"{name}-{i}", "traceId": f"t-{name}-{i}", "level": "DEFAULT",
            "experimentName": name, "experimentId": eid or f"exp-{name}", "input": {"task": f"t{i}"}, "expectedOutput": f"e{i}",
            "output": "done", "scores": [{"name": "correct", "dataType": "BOOLEAN",
                                          "value": value}]}


EXPERIMENTS = {
    "no-skill": [item("no-skill", i, True) for i in range(N)],
    # the candidate loses 30 cases: a clear "got worse"
    "skill-v2": [item("skill-v2", i, i >= 30) for i in range(N)],
}


class Fake(http.server.BaseHTTPRequestHandler):
    seen: list = []
    project_id = "proj-1"
    cut_off = False
    redirect_to = ""

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        want = "Basic " + base64.b64encode(f"{PK}:{SK}".encode()).decode()
        if self.headers.get("Authorization") != want:
            return self._send(401, {"message": "Invalid credentials"})
        url = urllib.parse.urlsplit(self.path)
        q = dict(urllib.parse.parse_qsl(url.query))
        Fake.seen.append((url.path, q))
        if Fake.redirect_to:
            self.send_response(302)
            self.send_header("Location", Fake.redirect_to + self.path)
            self.end_headers()
            return
        if url.path == "/api/public/projects":
            return self._send(200, {"data": [{"id": Fake.project_id, "name": "demo"}]})
        if Fake.cut_off:  # a body shorter than its Content-Length
            self.send_response(200)
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(b'{"data": [')
            return
        if url.path != "/api/public/experiment-items" or "fromStartTime" not in q:
            return self._send(400, {"message": "fromStartTime is required"})
        rows = EXPERIMENTS.get(q.get("experimentName"), [])
        start, limit = int(q.get("cursor") or 0), int(q["limit"])
        meta = {"cursor": str(start + limit)} if start + limit < len(rows) else {}
        return self._send(200, {"data": rows[start:start + limit], "meta": meta})


@pytest.fixture
def server(monkeypatch):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setenv("LANGFUSE_HOST", host)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", PK)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SK)
    monkeypatch.setattr(lf, "_LIVE", {})
    Fake.seen, Fake.project_id, Fake.cut_off, Fake.redirect_to = [], "proj-1", False, ""
    yield host
    srv.shutdown()


def run(capsys, *args):
    code = cli.main(["check", *args, "--scorer", "correct"])
    return code, json.loads(capsys.readouterr().out)


def test_live_read_gives_the_saved_file_verdict_and_links_the_lost_cases(server, capsys,
                                                                         tmp_path):
    code, live = run(capsys, "lf:no-skill", "lf:skill-v2")
    pages = [q for p, q in Fake.seen if p == "/api/public/experiment-items"]
    assert len(pages) == 4  # two cursor pages per experiment, each side read once
    assert all(q["limit"] == "100" and q["fromStartTime"] == lf.EPOCH
               and q["fields"] == "core,io,scores,itemMetadata" for q in pages)
    assert live["decision"] == "do_not_ship" and code == 1
    assert live["counts"]["baseline"]["rows"] == live["counts"]["candidate"]["rows"] == N
    assert live["case_links"] and all(
        u.startswith(f"{server}/project/proj-1/traces/t-skill-v2-")
        for u in live["case_links"].values())

    files = []
    for name in ("no-skill", "skill-v2"):
        f = tmp_path / f"{name}.json"
        f.write_text(json.dumps({"data": EXPERIMENTS[name], "meta": {}}))
        files.append(str(f))
    _, saved = run(capsys, *files, "--source", "langfuse")
    for k in ("decision", "baseline_passed", "candidate_passed", "cases", "worse_cases"):
        assert live[k] == saved[k], k


def test_two_experiments_sharing_a_name_are_refused_not_merged(server, monkeypatch, tmp_path):
    other = [item("skill-v2", i, True, eid="exp-other") for i in range(N, N + 1500)]
    monkeypatch.setitem(EXPERIMENTS, "skill-v2", EXPERIMENTS["skill-v2"] + other)
    with pytest.raises(SystemExit, match="2 experiments .* share a name"):
        cli.main(["check", "lf:no-skill", "lf:skill-v2", "--scorer", "correct"])
    f = tmp_path / "mixed.json"
    f.write_text(json.dumps({"data": EXPERIMENTS["skill-v2"]}))
    with pytest.raises(ValueError, match="share a name"):
        lf.load(str(f))


def test_a_cut_off_response_is_refused_with_exit_3_not_got_worse(server, capsys):
    Fake.cut_off = True
    with pytest.raises(SystemExit) as e:
        cli.main(["check", "lf:no-skill", "lf:skill-v2", "--scorer", "correct"])
    assert e.value.code == 3 and "could not be read" in capsys.readouterr().err


def test_a_redirect_is_refused_so_the_key_never_follows_it(server, capsys):
    got = []

    class Elsewhere(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            got.append(self.headers.get("Authorization"))
            self.send_response(404)
            self.end_headers()
    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Elsewhere)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    Fake.redirect_to = f"http://127.0.0.1:{other.server_address[1]}"
    try:
        with pytest.raises(SystemExit, match="could not be read"):
            cli.main(["check", "lf:no-skill", "lf:skill-v2", "--scorer", "correct"])
    finally:
        other.shutdown()
    assert got == []  # the redirect's target never saw a request, so never saw the key


def test_a_project_id_a_link_cannot_carry_drops_the_links_not_the_verdict(server, capsys):
    Fake.project_id = "my.proj"
    code, v = run(capsys, "lf:no-skill", "lf:skill-v2")
    assert v["decision"] == "do_not_ship" and code == 1 and not v.get("case_links")


def test_a_wrong_key_is_refused_not_judged(server, monkeypatch):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-wrong")
    with pytest.raises(SystemExit, match="could not be read"):
        cli.main(["check", "lf:no-skill", "lf:skill-v2", "--scorer", "correct"])


def test_no_keys_says_which_to_set(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(lf, "_LIVE", {})
    with pytest.raises(SystemExit, match="LANGFUSE_PUBLIC_KEY"):
        lf.load("lf:no-skill")


def test_an_unknown_experiment_is_refused(server):
    with pytest.raises(SystemExit, match="no experiment items with that name"):
        cli.main(["check", "lf:no-skill", "lf:typo", "--scorer", "correct"])


def test_a_comma_in_the_name_is_refused_before_any_request(server):
    with pytest.raises(SystemExit, match="comma"):
        cli.main(["check", "lf:no-skill", "lf:a,b", "--scorer", "correct"])
    assert not any(q.get("experimentName") == "a,b" for _, q in Fake.seen)


def test_a_read_that_would_need_more_pages_is_refused():
    def get(path, params):
        return {"data": [item("x", int(params["cursor"] or 0), True)],
                "meta": {"cursor": str(int(params["cursor"] or 0) + 1)}}
    with pytest.raises(ValueError, match="part of an experiment is not judged"):
        lf.fetch("x", get, max_pages=3)


def test_an_organization_key_reads_but_links_nothing():
    def get(path, params):
        if path == "/api/public/projects":
            raise OSError("HTTP Error 403")
        return {"data": [], "meta": {}}
    assert lf.project_of(get, "https://h") == ""


def test_lf_with_another_source_is_refused(server):
    with pytest.raises(SystemExit, match="drop --source inspect"):
        cli.main(["check", "lf:no-skill", "lf:skill-v2", "--scorer", "correct",
                  "--source", "inspect"])


def test_an_empty_name_says_a_name_is_missing(server):
    with pytest.raises(SystemExit, match="needs an experiment name"):
        cli.main(["check", "lf:", "lf:skill-v2", "--scorer", "correct"])
