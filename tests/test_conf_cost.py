"""conf_pipeline.cost: what a planned run would cost, from what measured runs cost."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conf_pipeline import cost as K

REPO = Path(__file__).resolve().parent.parent


def _runs(tmp_path, rows):
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps({"kind": "run", "status": "ok",
                                                               "n_samples_cap": 1000, **r}) for r in rows) + "\n")
    return tmp_path


def test_a_cell_costs_its_mean_measured_wall_time_over_seeds(tmp_path):
    src = _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": s, "wall_s": w}
                           for s, w in ((1, 10.0), (2, 20.0))])
    table = K.cell_costs(src)
    assert table[("A", "f", "confstream")] == (pytest.approx(15.0), 1000)


def test_a_planned_job_reads_its_proxy_arm_scaled_by_the_cap_and_a_factor(tmp_path):
    src = _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 1, "wall_s": 10.0}])
    jobs = K.plan(src, algos=["A"], folds=["f"], arms=["frozen_reinit"], seeds=[1, 2], n_samples=2000,
                  proxy={"frozen_reinit": "confstream"}, factor=1.5)
    assert [j["cost_s"] for j in jobs] == [pytest.approx(30.0)] * 2
    assert all(j["source"] == "confstream" for j in jobs)


def test_a_cell_never_measured_is_unknown_not_guessed(tmp_path):
    src = _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "default", "seed": 1, "wall_s": 1.0}])
    (job,) = K.plan(src, algos=["B"], folds=["f"], arms=["default"], seeds=[1], n_samples=1000)
    assert job["cost_s"] is None
    summary = K.summarise(K.plan(src, algos=["A", "B"], folds=["f"], arms=["default"], seeds=[1],
                                 n_samples=1000), workers=2)
    assert summary["n_jobs"] == 2 and summary["n_unknown"] == 1 and summary["cpu_h"] == pytest.approx(1 / 3600)


def test_the_wall_time_schedules_the_longest_jobs_first_on_the_workers():
    jobs = [{"cost_s": c} for c in (10.0, 9.0, 8.0, 3.0, 3.0, 3.0)]
    s = K.summarise(jobs, workers=2)
    assert s["makespan_h"] == pytest.approx(19.0 / 3600)          # LPT: {10, 3, 3, 3} and {9, 8}
    assert s["lower_bound_h"] == pytest.approx(18.0 / 3600)       # max(sum / workers, longest job)


def test_the_cli_prints_a_projection(tmp_path):
    _runs(tmp_path, [{"algo": "DenStream", "fold": "covtype", "arm": "default", "seed": 1, "wall_s": 36.0}])
    proc = subprocess.run([sys.executable, "-m", "conf_pipeline.cost", "--from", str(tmp_path),
                           "--algos", "DenStream", "--folds", "covtype", "--arms", "default", "--seeds", "1,2",
                           "--workers", "1", "--n-samples", "1000"], cwd=REPO, capture_output=True, text=True,
                          env={**os.environ, "PYTHONHASHSEED": "0"})
    assert proc.returncode == 0, proc.stderr
    assert "2 jobs" in proc.stdout and "0.02 CPU-h" in proc.stdout


def test_an_exact_inventory_is_projected_job_by_job_with_its_proxy_and_arm_factor(tmp_path):
    src = _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 1, "wall_s": 10.0},
                           {"algo": "A", "fold": "f", "arm": "default", "seed": 1, "wall_s": 2.0}])
    inventory = [{"algo": "A", "fold": "f", "arm": "random_online", "seed": s, "model_seed": None, "n_samples": 2000}
                 for s in (101, 102)]
    inventory += [{"algo": "A", "fold": "f", "arm": "default", "seed": None, "model_seed": None, "n_samples": 1000},
                  {"algo": "B", "fold": "f", "arm": "default", "seed": None, "model_seed": None, "n_samples": 1000}]
    jobs = K.project(src, inventory, proxy={"random_online": "confstream"}, arm_factor={"random_online": 1.5})
    assert [j["cost_s"] for j in jobs] == [pytest.approx(30.0), pytest.approx(30.0), pytest.approx(2.0), None]
    assert jobs[0]["proxied"] and jobs[0]["source"] == "confstream" and not jobs[2]["proxied"]
    assert [j["seed"] for j in K.over_timeout(jobs, 25.0)] == [101, 102]
    s = K.summarise(jobs, workers=2)
    assert s["n_jobs"] == 4 and s["n_unknown"] == 1


def test_an_algorithm_factor_and_the_slowest_run_change_the_projection_of_that_algorithm_only(tmp_path):
    src = _runs(tmp_path, [{"algo": a, "fold": "f", "arm": "confstream", "seed": s, "wall_s": w}
                           for a, s, w in (("A", 1, 10.0), ("A", 2, 30.0), ("B", 1, 4.0))])
    inventory = [{"algo": a, "fold": "f", "arm": "confstream", "seed": 101, "model_seed": None, "n_samples": 1000}
                 for a in ("A", "B")]
    mean = K.project(src, inventory, arm_factor={"confstream": 2.0}, algo_factor={"A": 1.5})
    assert [j["cost_s"] for j in mean] == [pytest.approx(20.0 * 2.0 * 1.5), pytest.approx(4.0 * 2.0)]
    assert mean[0]["factor"] == pytest.approx(3.0) and mean[1]["factor"] == pytest.approx(2.0)
    slowest = K.project(src, inventory, stat="max")
    assert [j["cost_s"] for j in slowest] == [pytest.approx(30.0), pytest.approx(4.0)]


def test_the_cli_projects_a_campaign_inventory(tmp_path):
    # measured at a cap of 1 000: 500 s x 100 (to the campaign's 100 000) x 1.2 = 60 000 s, past the 12 h timeout
    _runs(tmp_path, [{"algo": "DenStream", "fold": "covtype", "arm": "confstream", "seed": 1, "wall_s": 500.0}])
    out = tmp_path / "proj.csv"
    proc = subprocess.run([sys.executable, "-m", "conf_pipeline.cost", "--from", str(tmp_path), "--campaign",
                           str(REPO / "conf_pipeline" / "campaigns" / "mechanism_pilot.json"), "--workers", "8",
                           "--arm-factor", "confstream=1.2", "--out", str(out)],
                          cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"})
    assert proc.returncode == 0, proc.stderr
    # the campaign's inventory with the three E3 branches (2026-11-09): 1 848 jobs
    assert "1848 runnable jobs" in proc.stdout and "1848 jobs (" in proc.stdout and "unmeasured cells" in proc.stdout
    assert "jobs projected past the timeout 43200 s: 3" in proc.stdout       # the three tuner seeds
    assert "DenStream covtype confstream seed=101: 16.67 h" in proc.stdout
    assert len(out.read_text().splitlines()) == 1849


def test_an_algorithm_the_measured_dir_never_ran_is_read_through_a_stated_proxy(tmp_path):
    from conf_pipeline import cost

    _runs(tmp_path, [{"algo": "HPStream", "fold": "covtype", "arm": "confstream", "seed": 1, "wall_s": 100.0}])
    job = {"algo": "HPStreamStableLabels", "fold": "covtype", "arm": "confstream", "seed": 101, "n_samples": None}
    (bare,) = cost.project(tmp_path, [job])
    assert bare["cost_s"] is None                                    # never measured: unknown, not guessed
    (row,) = cost.project(tmp_path, [job], algo_proxy={"HPStreamStableLabels": "HPStream"})
    assert row["cost_s"] == 100.0 and row["algo_source"] == "HPStream" and row["algo_proxied"] is True


# --- the longest job and the proposed timeout (plan 4b) --------------------------------------------------------

def _probe_rows(tmp_path):
    """Measured at the cap the plan projects to: A's job is the longest ok one (10 000 s); C's error and D's
    timeout ran longer and are no measurement of a whole job; E's row has no wall time."""
    return _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 10000.0},
                            {"algo": "B", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 2000.0},
                            {"algo": "C", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 50000.0,
                             "status": "error"},
                            {"algo": "D", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 60000.0,
                             "status": "timeout"},
                            {"algo": "E", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": None}])


def test_every_projection_names_its_longest_job(tmp_path, capsys):
    src = _probe_rows(tmp_path)
    argv = ["--from", str(src), "--algos", "A,B,Z", "--folds", "f", "--arms", "confstream", "--seeds", "101"]
    assert K.main([*argv, "--n-samples", "2000"]) == 0
    # projected to twice the measured cap: 10 000 s x 2 = 5.56 h
    assert "longest projected job: A f confstream seed=101: 5.56 h\n" in capsys.readouterr().out
    assert K.main([*argv[:3], "Z", *argv[4:]]) == 0
    assert "longest projected job: none (no job of the projection was measured)\n" in capsys.readouterr().out


def test_the_proposed_timeout_is_the_factor_times_the_longest_measured_job_rounded_up_to_an_hour(tmp_path, capsys):
    src = _probe_rows(tmp_path)
    # the projection is scaled to another cap; the proposal reads the measured job itself
    assert K.main(["--from", str(src), "--algos", "A,B", "--folds", "f", "--arms", "confstream", "--seeds", "101",
                   "--n-samples", "2000", "--propose-timeout", "3"]) == 0
    out = capsys.readouterr().out
    # 3 x 10 000 s = 8.33 h, rounded up to 9 h
    # D's timeout: the job ran past its limit, so the proposal is a lower bound, and its line says so
    assert ("proposed timeout_s: 32400 (= 3 x the longest measured job, 10000.0 s, rounded up to a whole hour; a "
            "lower bound: 1 job was stopped by its limit and did not finish)\n" in out)
    assert "the longest measured job: A f confstream seed=101" in out
    assert "2 jobs of" in out and "error 1, timeout 1" in out                 # what the proposal could not read
    assert K.proposed_timeout(10000.0, 3) == 32400 and K.proposed_timeout(4 * 3600.0, 3) == 12 * 3600
    assert K.proposed_timeout(1200.0, 3) == 3600 and K.proposed_timeout(1201.0, 3) == 7200
    assert (K.longest_measured(src)["algo"], K.longest_measured(src)["wall_s"]) == ("A", 10000.0)


def test_the_proposed_timeout_is_the_one_the_plans_rule_accepts(tmp_path, monkeypatch):
    from conf_pipeline.campaigns import build_v2 as B

    # a filled measurement needs a timeout_source that is no longer the placeholder's (closed_conditions)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    # 2.2 x 54 000 s is 33 h exactly, but 2.2 * 54000.0 / 3600 is 33.00000000000001 in floats: still 33 h
    assert K.proposed_timeout(54000.0, 2.2) == 33 * 3600
    for longest, factor in ((10000.0, B.TIMEOUT_FACTOR), (57000.0, B.TIMEOUT_FACTOR), (4 * 3600.0, B.TIMEOUT_FACTOR),
                            (54000.0, 2.2)):
        monkeypatch.setitem(B.OPERATIONAL, "timeout_s", K.proposed_timeout(longest, factor))
        monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": "x", "longest_s": longest, "factor": factor})
        assert "timeout_measured" in B.closed_conditions()                    # refused when the two disagree


def test_with_no_ok_job_measured_the_proposal_says_why_and_exits_1(tmp_path, capsys):
    src = _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 9.0,
                            "status": "timeout"}])
    assert K.main(["--from", str(src), "--arms", "confstream", "--algos", "A", "--folds", "f", "--seeds", "101",
                   "--propose-timeout", "3"]) == 1
    assert f"no timeout proposed: no ok job of {src} has a measured wall_s" in capsys.readouterr().out
    assert K.longest_measured(tmp_path / "nothing_here") is None


def test_the_cli_proposes_a_timeout_and_exits_1_when_nothing_was_measured(tmp_path):
    ok, bad = tmp_path / "ok", tmp_path / "bad"
    ok.mkdir()
    bad.mkdir()
    _probe_rows(ok)
    _runs(bad, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 101, "status": "error"}])
    runs = {}
    for name, d in (("ok", ok), ("bad", bad)):
        runs[name] = subprocess.run([sys.executable, "-m", "conf_pipeline.cost", "--from", str(d), "--algos", "A",
                                     "--folds", "f", "--arms", "confstream", "--seeds", "101", "--n-samples", "1000",
                                     "--propose-timeout", "3"], cwd=REPO, capture_output=True, text=True,
                                    env={**os.environ, "PYTHONHASHSEED": "0"})
    assert runs["ok"].returncode == 0, runs["ok"].stderr
    assert "proposed timeout_s: 32400 (= 3 x the longest measured job, 10000.0 s" in runs["ok"].stdout
    assert "longest projected job: A f confstream seed=101: 2.78 h" in runs["ok"].stdout
    assert runs["bad"].returncode == 1 and "no timeout proposed" in runs["bad"].stdout


# --- a proposal is a lower bound when the limit stopped a job, and only then (fix round of plan 4b) --------------

def test_the_proposal_is_called_a_lower_bound_when_jobs_were_stopped_by_their_limit_and_only_then(tmp_path, capsys):
    argv = ["--algos", "A", "--folds", "f", "--arms", "confstream", "--seeds", "101", "--n-samples", "1000",
            "--propose-timeout", "3"]
    rows = [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 10000.0}]
    stopped = [{"algo": a, "fold": "f", "arm": "confstream", "seed": 101, "status": "timeout"} for a in ("B", "C")]
    crashed = [{"algo": a, "fold": "f", "arm": "confstream", "seed": 101, "status": s} for a, s in (("D", "error"),
                                                                                                   ("E", "oom"))]
    proposals = {}
    for name, extra in (("stopped", stopped), ("crashed", crashed)):
        (tmp_path / name).mkdir()
        assert K.main(["--from", str(_runs(tmp_path / name, rows + extra)), *argv]) == 0
        (proposals[name],) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("proposed timeout_s")]
    assert proposals["stopped"] == ("proposed timeout_s: 32400 (= 3 x the longest measured job, 10000.0 s, rounded "
                                    "up to a whole hour; a lower bound: 2 jobs were stopped by their limit and did "
                                    "not finish)")
    # a job that crashed says nothing of how long a whole job takes: the proposal is no lower bound for it
    assert proposals["crashed"] == ("proposed timeout_s: 32400 (= 3 x the longest measured job, 10000.0 s, rounded "
                                    "up to a whole hour)")
