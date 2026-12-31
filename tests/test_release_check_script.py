"""The release script we ship: it stops on anything but a clean run, and never loses the last report."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import margin_referee

PKG = pathlib.Path(margin_referee.__file__).parent
EXAMPLES = PKG.parent / "examples" / "job"


def _setup(tmp_path, fixed):
    shutil.copytree(EXAMPLES, tmp_path / "job", ignore=shutil.ignore_patterns("__pycache__"))
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    exe = bin_ / "margin-referee"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m margin_referee.cli "$@"\n')
    exe.chmod(0o755)
    (tmp_path / "margin").mkdir()
    _job(tmp_path, fixed)


def _job(tmp_path, fixed):
    run = f'"{sys.executable}" job/run_job.py' + (" --fixed" if fixed else "")
    (tmp_path / "margin" / "jobs.jsonl").write_text(
        json.dumps({"name": "packing", "cases": "job/cases.jsonl", "run": run}) + "\n")


def _release(tmp_path, **more):
    env = {**os.environ, **more, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
           "PYTHONPATH": str(PKG.parent)}
    r = subprocess.run(["sh", str(PKG / "skill" / "release-check.sh")], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120)
    return r.returncode, r.stderr


LAST = pathlib.Path("margin/last-report.json")


def test_a_clean_run_is_kept_and_the_next_one_is_compared_with_it(tmp_path):
    _setup(tmp_path, fixed=True)
    assert _release(tmp_path)[0] == 0
    first = json.loads((tmp_path / LAST).read_text())
    assert first and not (tmp_path / "margin" / "last-report.json.new").exists()
    assert _release(tmp_path)[0] == 0
    json.loads((tmp_path / LAST).read_text())


def test_a_job_that_starts_dropping_rows_stops_the_release_and_the_good_report_stays(tmp_path):
    _setup(tmp_path, fixed=True)
    assert _release(tmp_path)[0] == 0
    good = (tmp_path / LAST).read_text()
    _job(tmp_path, fixed=False)
    code, err = _release(tmp_path)
    assert code == 1 and "Release stopped" in err
    assert (tmp_path / LAST).read_text() == good
    assert _release(tmp_path)[0] == 1, "a second try must not turn the miss into the new normal"


def test_what_could_not_be_checked_stops_it_too(tmp_path):
    _setup(tmp_path, fixed=True)
    (tmp_path / "margin" / "jobs.jsonl").write_text(json.dumps({"name": "refunds", "run": "true"}) + "\n")
    assert _release(tmp_path)[0] == 2
    (tmp_path / "bin" / "margin-referee").unlink()  # not installed at all
    env = {**os.environ, "PATH": "/usr/bin:/bin"}
    r = subprocess.run(["sh", str(PKG / "skill" / "release-check.sh")], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode not in (0, 1)


def test_the_off_switch_lets_the_release_go_and_says_nothing_was_checked(tmp_path):
    _setup(tmp_path, fixed=False)
    code, err = _release(tmp_path, MARGIN_OFF="1")
    assert code == 0 and "SKIPPED" in err and "Nothing was checked" in err
    assert not (tmp_path / LAST).exists()
    code, err = _release(tmp_path)
    assert code == 1 and "seconds" in err


def test_every_release_leaves_one_line_that_can_be_counted(tmp_path):
    _setup(tmp_path, fixed=True)
    _release(tmp_path)
    _job(tmp_path, fixed=False)
    _release(tmp_path)
    _release(tmp_path, MARGIN_OFF="1")
    rows = [json.loads(x) for x in (tmp_path / "margin" / "history.jsonl").read_text().splitlines()]
    assert [r["exit"] for r in rows] == [0, 1, "off"]
    assert all(r["date"].startswith("20") and r["seconds"] >= 0 for r in rows)


def test_the_tester_page_ships_and_names_nobody():
    page = (PKG / "skill" / "tester.md").read_text()
    assert "CHANGE.diff" in page and "proposed.jsonl" in page and "Use it beside a review" in page


def test_the_page_for_an_outsider_ships_and_says_what_to_do_when_the_check_fails():
    page = (PKG / "skill" / "unseen.md").read_text()
    assert "BEFORE you ask for cases" in page and "ONCE" in page and "Ask for a new set" in page
    assert "`unseen.md`" in (PKG / "skill" / "SKILL.md").read_text()
    assert page.count("GAP") == 3 and "three gaps" in page


def test_off_means_off_and_zero_means_on(tmp_path):
    _setup(tmp_path, fixed=False)
    for off in ("0", "false", ""):
        assert _release(tmp_path, MARGIN_OFF=off)[0] == 1, off
    assert _release(tmp_path, MARGIN_OFF="1")[0] == 0


def test_a_job_taken_off_the_list_stops_it_and_says_what_to_do(tmp_path):
    _setup(tmp_path, fixed=True)
    jobs = tmp_path / "margin" / "jobs.jsonl"
    one = jobs.read_text()
    jobs.write_text(one + one.replace('"packing"', '"second"'))
    assert _release(tmp_path)[0] == 0
    jobs.write_text(one)
    code, err = _release(tmp_path)
    assert code == 2 and "no longer in margin/jobs.jsonl" in err and "delete margin/last-report.json" in err
    (tmp_path / LAST).unlink()
    assert _release(tmp_path)[0] == 0


def test_every_page_of_the_guide_opens_by_name(capsys):
    from margin_referee import cli
    pages = sorted(p for p in (PKG / "skill").glob("*.md") if p.stem != "SKILL")
    assert {"grader", "unseen", "tester"} <= {p.stem for p in pages}
    for p in pages:
        assert cli.main(["skill", p.stem]) == 0 and capsys.readouterr().out.strip() == p.read_text().strip()


def test_the_grader_page_names_the_six_flags_the_command_has():
    from margin_referee import controls
    page = (PKG / "skill" / "grader.md").read_text()
    for flag in ("must-pass", "another-way", "must-fail", "shortcut", "side-change", "no-evidence"):
        assert f"`--{flag}`" in page
    assert all(f"| {kind} |" in page for kind in controls.KINDS)
    assert "`grader.md`" in (PKG / "skill" / "SKILL.md").read_text()
