"""`margin-referee check --source harbor`: the verdict on two Harbor jobs.

Fixtures follow Harbor's ``TrialResult`` (harbor-framework/harbor, read 2026-12-03): one
``<job>/<task>__<suffix>/result.json`` per trial with ``task_name``, ``task_checksum``,
``verifier_result.rewards``, ``exception_info`` and ``agent_result.cost_usd``.
"""
import json

import pytest

from margin_referee import cli, harbor_job as hj

N = 120


def trial(i, reward, *, rep=0, cost=0.01, exc=None, checksum="c", key="reward",
          agent="claude-code"):
    return {"task_name": f"task-{i}", "trial_name": f"task-{i}__{agent}__{rep}",
            "task_checksum": checksum, "agent_info": {"name": agent, "version": "1"},
            "verifier_result": None if reward is None else {"rewards": {key: reward}},
            "exception_info": exc and {"exception_type": exc, "exception_message": "x"},
            "agent_result": {"cost_usd": cost}}


def job(tmp_path, name, trials):
    d = tmp_path / name
    for t in trials:
        (d / t["trial_name"]).mkdir(parents=True)
        (d / t["trial_name"] / "result.json").write_text(json.dumps(t))
    (d / "result.json").write_text("{}")  # the job-level result is not a trial
    return str(d)


def check(tmp_path, b, c, **kw):
    return hj.compare(hj.load(job(tmp_path, "b", b)), hj.load(job(tmp_path, "c", c)),
                      scorer="reward", **kw)


BASE = [trial(i, 1.0, cost=0.02) for i in range(N)]


def test_tasks_pair_by_name_and_costs_are_read(tmp_path):
    v = check(tmp_path, BASE, [trial(i, 1.0) for i in range(N)])
    assert v["cases"] == N and v["lost"] == 0 and v["unanswered"] == 0
    assert v["cost"] == "cheaper"  # 0.01 a case against 0.02, read from agent_result.cost_usd


def test_a_changed_task_is_not_paired(tmp_path):
    v = check(tmp_path, BASE, [trial(i, 1.0, checksum="other") for i in range(N)])
    assert v["cases"] == 0 and v["unanswered"] == 2 * N
    assert {r["reason"] for r in v["unanswered_reasons"]} == {
        "the task changed between the jobs (its checksum differs)"}


def test_a_trial_with_no_result_refuses_the_job_rather_than_vanishing(tmp_path):
    d = job(tmp_path, "b", BASE)
    (tmp_path / "b" / "task-0__crashed").mkdir()
    with pytest.raises(ValueError, match="1 trial directories have no result.json"):
        hj.load(d)


def test_a_job_stopped_early_is_refused_rather_than_read_on_the_tasks_that_ran(tmp_path):
    """Both jobs stopped at 120 of 300 used to read "holds up" on the 120 (2026-12-22)."""
    path = job(tmp_path, "half", [trial(i, 1.0) for i in range(3)])
    record = tmp_path / "half" / "result.json"
    record.write_text(json.dumps({"n_total_trials": 5}))
    with pytest.raises(ValueError, match="ran 3 of 5 planned trials"):
        hj.load(path)
    record.write_text(json.dumps({"n_total_trials": 3}))
    assert len(hj.load(path)) == 3


def test_a_negative_or_nan_cost_is_no_cost():
    assert hj._cost({"agent_result": {"cost_usd": float("nan")}}) is None
    assert hj._cost({"agent_result": {"cost_usd": -1}}) is None
    assert hj._cost({"agent_result": {"cost_usd": 0}}) == 0.0


def test_infra_errors_and_missing_rewards_are_unanswered_but_a_graded_timeout_counts(tmp_path):
    cand = [trial(i, 1.0) for i in range(N)]
    cand[0] = trial(0, None, exc="RewardFileNotFoundError")
    cand[1] = trial(1, 1.0, exc="EnvironmentStartTimeoutError")
    cand[2] = trial(2, 1.0, key="accuracy")
    cand[3] = trial(3, 0.0, exc="AgentTimeoutError")  # timed out and failed: a real fail
    v = check(tmp_path, BASE, cand)
    assert v["unanswered"] == 3 and v["lost"] == 1
    assert {r["reason"] for r in v["unanswered_reasons"]} == {
        "no reward (RewardFileNotFoundError)", "the trial raised EnvironmentStartTimeoutError",
        "the reward has no 'reward' key"}


def test_repeats_must_all_pass_and_a_real_loss_reads_do_not_ship(tmp_path):
    cand = [trial(i, 1.0, rep=r) for i in range(N) for r in range(2)]
    for r in cand[:24:2]:
        r["verifier_result"]["rewards"]["reward"] = 0.0  # 12 tasks fail one of two trials
    v = check(tmp_path, BASE, cand)
    assert v["lost"] == 12 and v["decision"] == "do_not_ship"


def test_rules_are_refused_and_an_empty_dir_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no answer"):
        hj.compare([], [], scorer="reward", rules=[])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="Harbor job directory"):
        hj.load(str(tmp_path / "empty"))


def test_the_cli_reads_two_job_directories(tmp_path, capsys):
    b = job(tmp_path, "b", BASE)
    c = job(tmp_path, "c", [trial(i, 1.0) for i in range(N)])
    code = cli.main(["check", b, c, "--source", "harbor", "--scorer", "reward"])
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "harbor" and out["cases"] == N and code in (0, 2)


def test_each_agent_is_a_segment_and_a_loss_on_one_agent_does_not_ship(tmp_path):
    agents = ("claude-code", "codex")
    base = [trial(i, 1.0, agent=a) for a in agents for i in range(N)]
    cand = [trial(i, 0.0 if a == "codex" and i < 20 else 1.0, agent=a)
            for a in agents for i in range(N)]
    v = check(tmp_path, base, cand)
    assert v["cases"] == 2 * N and v["lost"] == 20
    segs = {s["segment"]: s for s in v["segments"]}
    assert segs["codex"]["worse"] and not segs["claude-code"]["worse"]
    assert v["decision"] == "do_not_ship"


def test_one_agent_a_side_still_pairs_two_different_agents(tmp_path):
    v = check(tmp_path, BASE, [trial(i, 1.0, agent="codex") for i in range(N)])
    assert v["cases"] == N and v["segments"] == []


def test_the_verdict_names_each_sides_skills(tmp_path):
    cand = [dict(trial(i, 1.0), config={"agent": {"skills": ["skills/langfuse"]}})
            for i in range(N)]
    v = check(tmp_path, BASE, cand)
    assert v["skills"] == {"baseline": [], "candidate": ["skills/langfuse"]}


def test_a_lock_json_skill_digest_names_the_version(tmp_path):
    d = job(tmp_path, "c", [trial(i, 1.0) for i in range(N)])
    for tdir in (tmp_path / "c").iterdir():
        if tdir.is_dir():
            skill = {"name": "langfuse", "source": "skills/langfuse",
                     "digest": "sha256:" + "ab" * 32}
            (tdir / "lock.json").write_text(json.dumps({"skills": [skill]}))
    v = hj.compare(hj.load(job(tmp_path, "b", BASE)), hj.load(d), scorer="reward")
    assert v["skills"] == {"baseline": [], "candidate": ["langfuse@sha256:abababababab"]}


def test_a_trial_cut_off_at_a_limit_says_so(tmp_path, capsys):
    cand = [trial(i, 1.0) for i in range(N)]
    cand[0] = trial(0, 0.0, exc="AgentTimeoutError")  # graded, and a fail
    cand[1] = trial(1, None, exc="BudgetExceededError")  # no grade
    v = check(tmp_path, BASE, cand)
    assert v["limits"] == {"baseline": {}, "candidate": {"time": 1, "cost": 1}}
    assert "1 candidate trial(s) at the time limit" in v["why"]
    assert v["lost"] == 1 and v["unanswered"] == 1
    assert hj._outcome(cand[1], "reward", 1.0) == "stopped at its cost limit, not graded"


def test_an_agent_that_stopped_by_itself_is_not_a_limit(tmp_path):
    cand = [trial(i, 1.0) for i in range(N)]
    cand[0] = trial(0, 0.0)
    cand[1] = trial(1, 0.0, exc="NonZeroAgentExitCodeError")
    cand[2] = trial(2, None, exc="VerifierTimeoutError")  # the grader's limit, not the agent's
    v = check(tmp_path, BASE, cand)
    assert "limits" not in v and "limit" not in v["why"]


def test_a_new_version_of_the_same_agent_is_said_and_changes_no_decision(tmp_path):
    old, new = ([trial(i, 1.0) for i in range(120)] for _ in "ab")
    same = check(tmp_path, old, new)
    assert "agent program" not in same["why"]
    for t in new:
        t["agent_info"] = {**t["agent_info"], "version": "2"}
    v = check(tmp_path / "x", old, new)
    name = old[0]["agent_info"]["name"]
    assert v["agent_versions"] == {"baseline": [f"{name} 1"], "candidate": [f"{name} 2"]}
    assert f"{name} 1 against {name} 2" in v["why"] and v["decision"] == same["decision"]
    for t in new:
        t["agent_info"] = None   # nothing recorded: nothing claimed
    assert "agent program" not in check(tmp_path / "y", old, new)["why"]
