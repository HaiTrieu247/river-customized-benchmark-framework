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


# --- phases, markers that answer for the code, the placeholder gate (plan 4 of 2026-11-20) ----------------

def _command_plan(tmp_path, steps, **extra):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"name": "p", "state_dir": str(tmp_path / "state"), "steps": steps, **extra}))
    return plan_path


def test_a_phase_selects_its_steps_and_an_unknown_phase_is_refused(tmp_path, capsys):
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])           # no phase: a run step
    assert runall.main(["--plan", str(plan_path), "--phase", "prelock"]) == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" not in out
    assert runall.main(["--plan", str(plan_path), "--phase", "run"]) == 0
    out = capsys.readouterr().out
    assert "beta" in out and "alpha" not in out
    bad = _command_plan(tmp_path, [{"name": "x", **_py("pass"), "phase": "soon"}])
    with pytest.raises(SystemExit, match="phase must be one of"):
        runall.load_plan(bad)


def test_a_prelock_step_runs_again_once_the_code_has_changed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    marker = tmp_path / "state" / "done" / "alpha.json"
    assert json.loads(marker.read_text())["code"] == runall._code()
    plan = runall.load_plan(plan_path)
    assert all(runall.step_state(plan, s)["done"] for s in plan["steps"])
    monkeypatch.setattr(runall, "_code", lambda: "other code")                         # the commit that locks the code
    alpha, beta = (runall.step_state(plan, s) for s in plan["steps"])
    assert (alpha["done"], alpha.get("stale"), beta["done"]) == (False, True, True)    # a run step keeps its marker
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "[stale] alpha" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1                    # beta ran: the run phase has begun
    out = capsys.readouterr().out
    assert "[STOP] alpha" in out and "phase run has begun ('beta' has left a result)" in out
    assert "--phase prelock" in out and "--phase run" in out and "[run ]" not in out
    assert json.loads(marker.read_text())["code"] != "other code"                       # nothing was made again
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 0     # asked for by name
    assert "[run ] alpha" in capsys.readouterr().out
    assert json.loads(marker.read_text())["code"] == "other code"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                    # and the plain command goes on
    assert "[skip] alpha" in capsys.readouterr().out


def test_no_run_step_is_executed_while_the_declared_analysis_lists_placeholders(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    declared = tmp_path / "declared.json"
    declared.write_text(json.dumps({"schema": 1, "placeholders": ["headroom.gap"], "families": []}))
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}], declared=str(declared))
    assert runall.undecided(runall.load_plan(plan_path)) == ["headroom.gap"]
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "1 placeholders of" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1
    out = capsys.readouterr().out
    assert "[ok  ] alpha" in out and "[STOP] beta" in out and "still lists placeholders (headroom.gap)" in out
    assert not (tmp_path / "state" / "done" / "beta.json").exists()
    declared.write_text(json.dumps({"schema": 1, "placeholders": [], "families": []}))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                    # decided: the plan goes on
    assert (tmp_path / "state" / "done" / "beta.json").exists()
    assert runall.undecided({"steps": []}) == []                                        # a plan that names no file


def test_the_dir_of_a_prelock_campaign_stage_made_under_other_code_is_stale_and_set_aside(tmp_path):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    for s in raw["steps"]:
        s["phase"] = "prelock"
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    out = Path(cfg["out_dir"])
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    state = runall.step_state(plan, plan["steps"][0])
    assert (state["done"], state["stale"], state["made_under"]) == (False, True, "0123456789abcdef")
    aside = runall.set_aside(out, state["made_under"])
    assert aside.name == "out.stale-01234567" and (aside / "campaign" / "manifest.json").exists() and not out.exists()
    assert "stale" not in runall.step_state(plan, plan["steps"][0])                     # no dir: nothing stale
    out.mkdir()
    assert runall.set_aside(out, "0123456789abcdef").name == "out.stale-01234567-2"     # the name was taken
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    plan["steps"][0]["phase"] = "run"
    assert "stale" not in runall.step_state(plan, plan["steps"][0])                     # a run step is never stale


def test_executing_a_stale_prelock_campaign_stage_sets_its_dir_aside_first(tmp_path, monkeypatch, capsys):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    seen = []
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (seen.append(out.exists()), (True, "stub"))[1])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[stale] tiny runs" in printed and "set aside as" in printed
    assert seen == [False]                                              # out of the way before the stage ran
    assert (out.parent / "out.stale-01234567" / "campaign" / "manifest.json").exists()


# --- a prelock step answers for what stands before it; the run phase guards the prelock phase (fix round of plan 4) ---

def test_a_prelock_reader_runs_again_after_the_dir_it_read_is_made_again(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}, {"name": "reader", **_py("pass"), "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])

    def manifest(code):
        (out / "campaign").mkdir(parents=True, exist_ok=True)
        (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": code}}))

    manifest("0123456789abcdef")                                  # the miniature, made under the code before the lock
    real, ran = runall.run_step, []

    def stub(plan, step, workers):                                # the command runs for real, the stage is stubbed
        ran.append(step["name"])
        if "module" in step:
            return real(plan, step, workers)
        manifest(runall._code())
        return True, "stub"

    monkeypatch.setattr(runall, "run_step", stub)
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0     # read alone, on the old dir
    marker = tmp_path / "state" / "done" / "reader.json"
    assert json.loads(marker.read_text())["code"] == runall._code()
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[stale] tiny runs" in printed and "[redo ] tiny runs" in printed and "(reader)" in printed
    assert "[run ] reader" in printed and "[skip] reader" not in printed          # not taken for done on the new dir
    assert ran == ["reader", "tiny runs", "reader"]
    assert "redo" not in json.loads(marker.read_text())                             # a new marker, not the marked one
    rows = [json.loads(line) for line in (tmp_path / "state" / "runall.jsonl").read_text().splitlines()]
    aside = [r for r in rows if "set_aside" in r]
    assert len(aside) == 1 and aside[0]["step"] == "tiny runs" and aside[0]["made_under"] == "0123456789abcdef"
    assert Path(aside[0]["set_aside"]).name == "out.stale-01234567"


def test_running_a_prelock_step_marks_the_prelock_commands_after_it_and_no_other(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "make", **_py("pass"), "phase": "prelock"},
                                         {"name": "reader", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader,beta"]) == 0
    plan = runall.load_plan(plan_path)
    make, reader, beta = plan["steps"]
    assert runall.redo_after(plan, reader) == []                                     # nothing of the phase stands after it
    assert runall.redo_after(plan, make) == ["reader"] and runall.redo_after(plan, make) == []     # marked once
    state = runall.step_state(plan, reader)
    assert (state["done"], state["redo"], "stale" in state) == (False, "make", False)
    assert runall.step_state(plan, beta)["done"]                                     # a run step keeps its marker
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path)]) == 0
    listed = capsys.readouterr().out
    assert "[todo] make" in listed and "[redo] reader" in listed and "[done] beta" in listed
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 0
    printed = capsys.readouterr().out
    assert "[run ] make" in printed and "[run ] reader" in printed
    assert all(runall.step_state(plan, s)["done"] for s in plan["steps"])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                 # nothing ran: nothing is marked
    assert "[run ]" not in capsys.readouterr().out


def test_the_run_phase_has_begun_once_one_of_its_steps_left_a_result(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path, extra_steps=[{"name": "late", **_py("pass")}])
    raw = json.loads(plan_path.read_text())
    raw["steps"][0]["phase"] = "prelock"                           # tiny runs: prelock; tiny sweep, tiny oracle, late: run
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    assert runall.begun(plan) is None
    out = Path(cfg["out_dir"])
    assert runall.run_steps_under(plan, out) == ["tiny sweep", "tiny oracle"]
    assert runall.run_steps_under(plan, out.parent) == ["tiny sweep", "tiny oracle"]         # a dir that holds theirs
    assert runall.run_steps_under(plan, tmp_path / "elsewhere") == []
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "late"]) == 0
    assert runall.begun(plan) == "late"                            # a command of the run phase with a marker
    (tmp_path / "state" / "done" / "late.json").unlink()
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    assert runall.begun(plan) == "tiny sweep"                      # a stage of the run phase whose dir has a manifest


def test_a_dir_that_holds_results_of_the_run_phase_is_never_set_aside(tmp_path, monkeypatch, capsys):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"][0]["phase"] = "prelock"                           # the same out dir serves a stage of each phase
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    ran = []
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (ran.append(step["name"]), (True, "stub"))[1])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1                 # the plain command: the run phase has begun
    assert "phase run has begun ('tiny sweep' has left a result)" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 1     # asked for: still not renamed
    printed = capsys.readouterr().out
    assert "[STOP] tiny runs" in printed and "holds the results of phase run (tiny sweep, tiny oracle)" in printed
    assert ran == [] and (out / "campaign" / "manifest.json").exists()
    assert [p.name for p in tmp_path.iterdir() if "stale" in p.name] == []


def test_the_prelock_phase_runs_while_placeholders_remain_and_a_lost_declared_file_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    declared = tmp_path / "declared.json"
    declared.write_text(json.dumps({"schema": 1, "placeholders": ["headroom.gap"], "families": []}))
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}], declared=str(declared))
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 0
    printed = capsys.readouterr().out
    assert "[ok  ] alpha" in printed and "beta" not in printed and "plan complete" in printed
    declared.write_text("{ not json")
    with pytest.raises(SystemExit, match="declared analysis .* cannot be read"):
        runall.load_plan(plan_path)
    declared.unlink()
    with pytest.raises(SystemExit, match="declared analysis .* cannot be read"):
        runall.main(["--plan", str(plan_path), "--execute"])
    assert not (tmp_path / "state" / "done" / "beta.json").exists()                  # the gate did not fail open


# --- a prelock step answers for the declared analysis as well as for the code (fix wave of plan 4) -----------

def test_a_prelock_command_made_before_the_declared_file_was_regenerated_is_stale(tmp_path, monkeypatch, capsys):
    import hashlib

    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    declared = tmp_path / "declared.json"
    declared.write_text(json.dumps({"schema": 1, "placeholders": ["headroom.gap"], "headroom": {"gap": 0.05}}))
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}], declared=str(declared))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1                    # alpha runs, the gate stops beta
    marker = tmp_path / "state" / "done" / "alpha.json"
    first = json.loads(marker.read_text())
    assert first["declared"] == hashlib.sha256(declared.read_bytes()).hexdigest() and first["code"] == runall._code()
    plan = runall.load_plan(plan_path)
    assert runall.step_state(plan, plan["steps"][0])["done"]
    # the decision, then the regeneration: no .py file moved, the declared file did
    declared.write_text(json.dumps({"schema": 1, "placeholders": [], "headroom": {"gap": 0.07}}))
    state = runall.step_state(plan, plan["steps"][0])
    assert (state["done"], state.get("stale")) == (False, True)
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "[stale] alpha" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[run ] alpha" in printed and "[ok  ] beta" in printed                       # tried again before the run phase
    assert printed.index("[run ] alpha") < printed.index("[run ] beta")
    assert json.loads(marker.read_text())["declared"] == hashlib.sha256(declared.read_bytes()).hexdigest()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[run ]" not in capsys.readouterr().out


def test_a_prelock_stage_made_under_another_config_is_stale_and_set_aside(tmp_path, monkeypatch, capsys):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    step, out = plan["steps"][0], Path(cfg["out_dir"])
    present = K.config_sha256(K.load_config(runall.step_config(plan, step)))

    def manifest(**fields):
        (out / "campaign").mkdir(parents=True, exist_ok=True)
        (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": runall._code()}, **fields}))

    manifest(config_sha256=present)                                # this code, this config
    assert "stale" not in runall.step_state(plan, step)
    manifest()                                                     # no config recorded: nothing to compare
    assert "stale" not in runall.step_state(plan, step)
    manifest(config_sha256="another config")                       # for instance one that names another declared analysis
    state = runall.step_state(plan, step)
    assert (state["done"], state["stale"], state["made_under"]) == (False, True, runall._code())
    assert "stale" not in runall.step_state(plan, {**step, "phase": "run"})             # a run step is never stale
    seen = []
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (seen.append(out.exists()), (True, "stub"))[1])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[stale] tiny runs" in printed and "other code or another campaign config" in printed
    assert seen == [False]                                         # out of the way before the stage ran
    assert (out.parent / f"out.stale-{runall._code()[:8]}" / "campaign" / "manifest.json").exists()
