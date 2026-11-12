"""runall: one command over a plan of campaign stages and checks (spec 2026-11-12, section 5.2)."""
import json
import sys
from pathlib import Path

import pytest

from conf_pipeline import _common as C
from conf_pipeline import campaign as K
from conf_pipeline import runall

BASE = json.loads((Path(K.__file__).parent / "campaigns" / "e3_mechanism.json").read_text())


def _plan(tmp_path, extra_steps=(), **cfg_over):
    cfg = {**BASE, "name": "tiny", "out_dir": str(tmp_path / "out"), "folds": ["scale_drift"],
           "arms": ["default", "confstream"], "locked_to_repo_constants": [],
           "groups": [{"name": "g", "algos": ["DBSTREAM"], "tuner_seeds": [101, 102]}],
           "protocol": {**BASE["protocol"], "data_seed": "per_run", "h": 300, "n_samples": 2400, "e_size": 2,
                        "e_test": 1, "freeze_after_window": 2, "log_members": False, "cmm": False},
           "operational": {"timeout_s": 600, "workers": 1},
           "reference": {"n_points": 2, "sobol_seed": 1, "model_seeds": [301], "incumbents": True}, **cfg_over}
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    steps = [{"name": f"tiny {s}", "campaign": str(cfg_path), "stage": s} for s in K.STAGES] + list(extra_steps)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"name": "p", "state_dir": str(tmp_path / "state"), "steps": steps}))
    return plan_path, cfg


def _py(code):
    return {"module": "timeit", "args": ["-n", "1", "-r", "1", code]}       # a module that runs a statement


def test_merge_replaces_scalars_and_lists_and_descends_into_dicts():
    assert runall.merge({"a": {"x": 1, "y": [1]}, "b": 2}, {"a": {"y": [2]}, "c": 3}) == {
        "a": {"x": 1, "y": [2]}, "b": 2, "c": 3}


def test_a_plan_needs_named_steps_of_one_kind(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"name": "p", "state_dir": "s", "steps": [{"name": "a", "campaign": "x", "stage": "nope"}]}))
    with pytest.raises(SystemExit, match="stage"):
        runall.load_plan(p)
    p.write_text(json.dumps({"name": "p", "state_dir": "s", "steps": [{"name": "a"}, {"name": "a"}]}))
    with pytest.raises(SystemExit, match="name"):
        runall.load_plan(p)


def test_a_dry_run_lists_the_steps_and_runs_nothing(tmp_path, capsys):
    plan_path, cfg = _plan(tmp_path)
    assert runall.main(["--plan", str(plan_path)]) == 0
    out = capsys.readouterr().out
    assert "[todo] tiny runs" in out and "4 missing of 4" in out and not Path(cfg["out_dir"]).exists()


def test_the_plan_runs_in_order_resumes_and_stops_on_a_blocking_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    extra = [{"name": "check ok", **_py("pass")},
             {"name": "soft fail", **_py("raise SystemExit(3)"), "blocking": False},
             {"name": "hard fail", **_py("raise SystemExit(4)")},
             {"name": "never", **_py("pass")}]
    plan_path, cfg = _plan(tmp_path, extra)
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1          # stops at the blocking failure
    out = capsys.readouterr().out
    assert "[ok  ] tiny oracle" in out and "[ok  ] check ok" in out and "[STOP] hard fail" in out
    assert "soft fail: exit 1 (not blocking, recorded)" in out and "never" not in out
    ref = [r for r in C.read_jsonl(Path(cfg["out_dir"]) / "runs.jsonl") if r["arm"] == "oracle_static"]
    assert sorted(r["data_seed"] for r in ref) == [1001, 1002]
    n_rows = sum(1 for _ in C.read_jsonl(Path(cfg["out_dir"]) / "runs.jsonl"))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1          # the resume: nothing is rerun
    out = capsys.readouterr().out
    assert out.count("[skip]") == 4 and "[STOP] hard fail" in out
    assert sum(1 for _ in C.read_jsonl(Path(cfg["out_dir"]) / "runs.jsonl")) == n_rows
    status = json.loads((runall.main(["--plan", str(plan_path), "--status"]), capsys.readouterr().out)[1])
    assert status["steps"]["tiny sweep"]["done"] and not status["steps"]["hard fail"]["done"]


def test_an_override_derives_a_config_of_its_own(tmp_path):
    plan_path, cfg = _plan(tmp_path)
    plan = runall.load_plan(plan_path)
    step = {**plan["steps"][0], "name": "budget e10", "override": {"out_dir": str(tmp_path / "b"),
                                                                    "protocol": {"e_size": 3}}}
    derived = json.loads(runall.step_config(plan, step).read_text())
    assert derived["protocol"]["e_size"] == 3 and derived["protocol"]["h"] == 300 and derived["out_dir"].endswith("b")
    assert runall.step_config(plan, plan["steps"][0]) == Path(plan["steps"][0]["campaign"])


def test_a_stage_without_one_ok_job_stops_the_plan_and_require_ok_stops_on_any_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    plan = json.loads(plan_path.read_text())
    plan["steps"] = [plan["steps"][0]]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True)
    inv = K.inventory(K.load_config(Path(plan["steps"][0]["campaign"])), out)["jobs"]
    rows = [{"algo": j["algo"], "fold": j["fold"], "arm": j["arm"], "seed": j["seed"], "model_seed": j["model_seed"],
             "config_id": j["config_id"], "status": "error"} for j in inv]
    assert runall.verdict({"error": 4}, {}) == (False, "no job of the stage succeeded (error 4)")
    assert runall.verdict({"ok": 3, "timeout": 1}, {}) == (True, "ok 3, timeout 1")
    assert runall.verdict({"ok": 3, "timeout": 1}, {"require_ok": True})[0] is False
    assert runall.verdict({"ok": 4}, {"require_ok": True}) == (True, "ok 4")
    (out / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert K.stage_counts(K.load_config(Path(plan["steps"][0]["campaign"])), out, "runs") == {"error": 4}


def test_a_plan_naming_a_missing_campaign_file_is_refused_with_a_message(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"name": "p", "state_dir": str(tmp_path / "s"),
                             "steps": [{"name": "a", "campaign": str(tmp_path / "nope.json"), "stage": "runs"}]}))
    with pytest.raises(SystemExit, match="nope.json"):
        runall.load_plan(p)
