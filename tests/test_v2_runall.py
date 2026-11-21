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
    assert runall.protected_steps_under(plan, out) == ["tiny sweep", "tiny oracle"]
    assert runall.protected_steps_under(plan, out.parent) == ["tiny sweep", "tiny oracle"]   # a dir that holds theirs
    assert runall.protected_steps_under(plan, tmp_path / "elsewhere") == []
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
    assert "[stale] tiny runs" in printed and "other code, other packages or another campaign config" in printed
    assert seen == [False]                                         # out of the way before the stage ran
    assert (out.parent / f"out.stale-{runall._code()[:8]}" / "campaign" / "manifest.json").exists()


# --- the phase probe: a measurement for a decision of the author's, run once and never made again (plan 4b) ----

def _probe_plan(tmp_path, placeholders=()):
    """alpha (prelock), probe (probe) and beta (run), and a declared file that lists ``placeholders``."""
    declared = tmp_path / "declared.json"
    declared.write_text(json.dumps({"schema": 1, "placeholders": list(placeholders), "headroom": {"gap": 0.05}}))
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "probe", **_py("pass"), "phase": "probe"},
                                         {"name": "beta", **_py("pass")}], declared=str(declared))
    return plan_path, declared


def test_the_plain_command_passes_a_probe_step_by_and_the_plan_goes_on_to_the_run_phase(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, _ = _probe_plan(tmp_path)
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "[todo] probe" in capsys.readouterr().out                                   # listed like the others
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                    # the exit code is not affected
    printed = capsys.readouterr().out
    assert ("[probe] probe: not run or not complete; it informs a decision of the author's and runs with --phase "
            "probe\n" in printed)
    assert "[ok  ] alpha" in printed and "[ok  ] beta" in printed and "plan complete" in printed
    assert "[run ] probe" not in printed and not (tmp_path / "state" / "done" / "probe.json").exists()
    assert printed.index("[probe] probe") < printed.index("[run ] beta")
    status = json.loads((runall.main(["--plan", str(plan_path), "--status"]), capsys.readouterr().out)[1])
    assert not status["steps"]["probe"]["done"] and status["steps"]["beta"]["done"]


def test_phase_probe_runs_a_probe_step_while_placeholders_remain_and_it_is_never_made_again(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, declared = _probe_plan(tmp_path, placeholders=["headroom.gap"])
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0   # the gate holds run only
    printed = capsys.readouterr().out
    assert "[run ] probe" in printed and "[ok  ] probe" in printed and "[run ] alpha" not in printed
    assert "beta" not in printed and "note: 1 step of phase prelock is not done" in printed   # alpha is not made
    marker = tmp_path / "state" / "done" / "probe.json"
    made = marker.read_text()
    plan = runall.load_plan(plan_path)
    assert runall.begun(plan) is None                                  # a probe's result does not begin the run phase
    # the decision the probe informed: the declared file regenerated, and the code changed with it
    declared.write_text(json.dumps({"schema": 1, "placeholders": [], "headroom": {"gap": 0.07}}))
    monkeypatch.setattr(runall, "_code", lambda: "other code")
    state = runall.step_state(plan, plan["steps"][1])
    assert state["done"] and "stale" not in state and "redo" not in state
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "[done] probe" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    # alpha is made again as the code now stands (the run phase had not begun), the probe is not
    assert "[run ] alpha" in printed and "[skip] probe: done" in printed and "[ok  ] beta" in printed
    assert marker.read_text() == made
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "probe"]) == 0   # named: still done
    assert "[skip] probe: done" in capsys.readouterr().out and marker.read_text() == made


def test_a_probe_step_named_by_only_runs_and_running_a_prelock_step_before_it_does_not_mark_it(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "make", **_py("pass"), "phase": "prelock"},
                                         {"name": "probe", **_py("pass"), "phase": "probe"},
                                         {"name": "reader", **_py("pass"), "phase": "prelock"}])
    done = tmp_path / "state" / "done"
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "probe"]) == 0
    assert "[run ] probe" in capsys.readouterr().out
    assert "redo" not in json.loads((done / "reader.json").read_text())               # running it marks nothing
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 0
    printed = capsys.readouterr().out
    assert "[redo ] make: the prelock commands after it run again (reader)" in printed      # the probe is not one
    assert "[run ] make" in printed and "[run ] reader" in printed and "probe" not in printed
    plan = runall.load_plan(plan_path)
    assert "redo" not in json.loads((done / "probe.json").read_text())
    assert runall.step_state(plan, plan["steps"][1])["done"]


def test_a_stale_prelock_dir_that_holds_a_probe_dir_is_not_set_aside_and_the_probe_stage_is_never_stale(
        tmp_path, monkeypatch, capsys):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    out = Path(cfg["out_dir"])
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"},
                    {**raw["steps"][0], "name": "probe runs", "phase": "probe", "config_name": "probe",
                     "override": {"out_dir": str(out / "probe")}}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    for d in (out, out / "probe"):                                  # both made under other code and another config
        (d / "campaign").mkdir(parents=True)
        (d / "campaign" / "manifest.json").write_text(json.dumps(
            {"code": {"code_sha256": "0123456789abcdef"}, "config_sha256": "another config"}))
    # the probe stage complete, a row for every job: only a probe stage that is not complete can be stale
    jobs = K.inventory(K.load_config(runall.step_config(plan, plan["steps"][1])), out / "probe")["jobs"]
    (out / "probe" / "runs.jsonl").write_text("".join(json.dumps(
        {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")}, "status": "ok"}) + "\n"
        for j in jobs))
    assert runall.step_state(plan, plan["steps"][0])["stale"]
    assert "stale" not in runall.step_state(plan, plan["steps"][1])
    assert runall.protected_steps_under(plan, out) == ["probe runs"]
    assert runall.protected_steps_under(plan, out / "probe") == ["probe runs"]
    ran = []
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (ran.append(step["name"]), (True, "stub"))[1])
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 1
    printed = capsys.readouterr().out
    assert "[STOP] tiny runs" in printed and "holds the results of phase probe (probe runs)" in printed
    assert ran == [] and (out / "probe" / "campaign" / "manifest.json").exists()
    assert [p.name for p in tmp_path.iterdir() if "stale" in p.name] == []


def test_the_phases_are_prelock_probe_and_run_and_an_unknown_phase_is_still_refused(tmp_path):
    assert runall.PHASES == ("prelock", "probe", "run")
    bad = _command_plan(tmp_path, [{"name": "x", **_py("pass"), "phase": "probes"}])
    with pytest.raises(SystemExit, match="phase must be one of"):
        runall.load_plan(bad)
    with pytest.raises(SystemExit):
        runall.main(["--plan", str(_command_plan(tmp_path, [{"name": "x", **_py("pass")}])), "--phase", "probes"])


# --- a reading answers for the dirs it read; packages; one note; markers written whole; a step run always (plan 4b) ---

def _made(d, created, *later):
    """A campaign manifest in ``d`` that holds a code and a history of the shape ``campaign.check_resume`` makes:
    opened by the event ``created`` at the time ``created``, then the events named in ``later`` (resumed, extended)."""
    (Path(d) / "campaign").mkdir(parents=True, exist_ok=True)
    events = [{"event": "created", "time": created}, *({"event": e, "time": f"{created} +{i}"}
                                                       for i, e in enumerate(later, 1))]
    (Path(d) / "campaign" / "manifest.json").write_text(json.dumps(
        {"code": {"code_sha256": "0123456789abcdef"}, "history": events}))


def test_a_reading_is_not_made_again_by_the_later_stages_of_its_dir_nor_by_a_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    out = cfg["out_dir"]
    raw = json.loads(plan_path.read_text())
    runs, sweep, oracle = raw["steps"]
    # as in the real plan: full_v2 runs, the audits, full_v2 sweep and full_v2 oracle into the same dir, a report
    raw["steps"] = [runs, {"name": "audit", **_py("pass"), "reads": [out]}, sweep, oracle,
                    {"name": "report", **_py("pass"), "reads": [out]}]
    plan_path.write_text(json.dumps(raw))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    history = K.load_manifest(Path(out))["history"]
    assert [e["event"] for e in history] == ["created"]                  # the sweep and the oracle do not write it
    done = tmp_path / "state" / "done"
    assert json.loads((done / "audit.json").read_text())["reads"] == {out: history[0]["time"]}
    assert json.loads((done / "report.json").read_text())["reads"] == {out: history[0]["time"]}
    assert runall.dir_identity(out) == history[0]["time"]
    K.main(["--config", str(tmp_path / "cfg.json"), "--stage", "runs", "--execute"])     # a resume of the dir
    assert [e["event"] for e in K.load_manifest(Path(out))["history"]] == ["created", "resumed"]
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path)]) == 0
    listed = capsys.readouterr().out
    assert "[done] audit" in listed and "[done] report" in listed and "[reread]" not in listed
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("[skip]") == 5 and "[run ]" not in printed and "[reread]" not in printed


def test_a_reading_runs_again_once_a_dir_it_read_is_made_again_and_only_then(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    _made(a, "2026-11-21T10:00:00")
    _made(b, "2026-11-21T10:00:00")
    plan_path = _command_plan(tmp_path, [{"name": "pre", **_py("pass"), "phase": "prelock", "reads": [b]},
                                         {"name": "probe", **_py("pass"), "phase": "probe", "reads": [b]},
                                         {"name": "one", **_py("pass"), "reads": [a]},
                                         {"name": "two", **_py("pass"), "reads": [a, b]}])
    done = tmp_path / "state" / "done"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    assert json.loads((done / "two.json").read_text())["reads"] == {a: "2026-11-21T10:00:00", b: "2026-11-21T10:00:00"}
    assert "reads" not in json.loads((done / "pre.json").read_text())         # a prelock command keeps its own rule
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0          # nothing moved: nothing runs
    printed = capsys.readouterr().out
    assert printed.count("[skip]") == 4 and "[run ]" not in printed
    Path(b).rename(tmp_path / "b.before")                                    # the author starts b afresh
    _made(b, "2026-11-21T11:00:00")
    plan = runall.load_plan(plan_path)
    pre, probe, one, two = (runall.step_state(plan, s) for s in plan["steps"])
    assert (pre["done"], one["done"], probe["done"], probe["reread"], two["done"], two["reread"]) == (
        True, True, False, [b], False, [b])
    assert runall.main(["--plan", str(plan_path)]) == 0
    listed = capsys.readouterr().out
    assert "[done] pre" in listed and "[reread] probe" in listed and "[done] one" in listed and "[reread] two" in listed
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert f"[reread] two: its marker does not answer for the dirs it reads as they stand now ({b})" in printed
    assert "[run ] two" in printed and "[skip] one" in printed and "[skip] pre" in printed
    assert "[probe] probe: not run" in printed                               # the plain command still passes it by
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    assert "[run ] probe" in capsys.readouterr().out
    assert json.loads((done / "two.json").read_text())["reads"] == {a: "2026-11-21T10:00:00", b: "2026-11-21T11:00:00"}
    assert all("redo" not in json.loads(m.read_text()) for m in done.iterdir())          # nothing is marked
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["a", "b", "b.before", "state"]  # or renamed
    Path(a).rename(tmp_path / "a.before")
    _made(a, "2026-11-21T12:00:00")
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0          # either dir of a reading of two
    printed = capsys.readouterr().out
    assert "[run ] one" in printed and "[run ] two" in printed and "[run ] pre" not in printed


def test_a_reading_of_a_dir_not_made_yet_runs_again_once_it_is_made_and_an_older_marker_answers_for_nothing(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    d = str(tmp_path / "d")
    plan_path = _command_plan(tmp_path, [{"name": "reader", **_py("pass"), "reads": [d]},
                                         {"name": "none", **_py("pass"), "reads": []}])
    plan = runall.load_plan(plan_path)
    marker = tmp_path / "state" / "done" / "reader.json"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert json.loads(marker.read_text())["reads"] == {d: None} and runall.step_state(plan, plan["steps"][0])["done"]
    _made(d, "2026-11-21T10:00:00")
    assert runall.step_state(plan, plan["steps"][0])["reread"] == [d]
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[run ] reader" in capsys.readouterr().out
    assert json.loads(marker.read_text())["reads"] == {d: "2026-11-21T10:00:00"}
    for name in ("reader", "none"):                                           # markers written before the rule
        m = tmp_path / "state" / "done" / f"{name}.json"
        m.write_text(json.dumps({k: v for k, v in json.loads(m.read_text()).items() if k != "reads"}))
    reader, none = (runall.step_state(plan, s) for s in plan["steps"])
    assert (reader["done"], reader["reread"], none["done"], "reread" in none) == (False, [d], True, False)


def test_a_reading_made_by_only_before_its_dir_is_complete_runs_again_once_the_dir_is_complete(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    out = cfg["out_dir"]
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [raw["steps"][0], {"name": "reader", **_py("pass"), "reads": [out]}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    _made(out, "2026-11-21T10:00:00")                       # the runs stage has begun: no job has a row yet
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0
    marker = tmp_path / "state" / "done" / "reader.json"
    assert json.loads(marker.read_text())["reads"] == {out: None}   # it answers for no state of an unfinished dir
    assert runall.step_state(plan, plan["steps"][1])["reread"] == [out]
    # the stage is resumed and completes: every job has its row, the dir keeps its identity
    jobs = K.inventory(K.load_config(Path(raw["steps"][0]["campaign"])), Path(out))["jobs"]
    (Path(out) / "runs.jsonl").write_text("".join(json.dumps(
        {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")}, "status": "ok"}) + "\n"
        for j in jobs))
    _made(out, "2026-11-21T10:00:00", "resumed")
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[skip] tiny runs: done (ok 4)" in printed and "[run ] reader" in printed
    assert json.loads(marker.read_text())["reads"] == {out: "2026-11-21T10:00:00"}
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[skip] reader" in capsys.readouterr().out


def test_a_prelock_step_is_stale_once_the_installed_packages_changed_and_a_run_step_is_not(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    present = runall._packages()
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    marker = tmp_path / "state" / "done" / "alpha.json"
    assert json.loads(marker.read_text())["packages"] == present
    plan = runall.load_plan(plan_path)
    monkeypatch.setattr(runall, "_packages", lambda: "other packages")          # an upgrade, no .py file moved
    alpha, beta = (runall.step_state(plan, s) for s in plan["steps"])
    assert (alpha["done"], alpha.get("stale"), beta["done"], "stale" in beta) == (False, True, True, False)
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1                # beta ran: the run phase has begun
    assert "[STOP] alpha: made under other code, other packages, another declared analysis" in capsys.readouterr().out
    # a prelock campaign stage whose manifest records other packages than the present
    (tmp_path / "s").mkdir()
    plan_path, cfg = _plan(tmp_path / "s")
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    step, out = plan["steps"][0], Path(cfg["out_dir"])
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"code": {"code_sha256": runall._code(), "packages_sha256": present}}))
    state = runall.step_state(plan, step)
    assert (state["done"], state["stale"], state["made_under"]) == (False, True, runall._code())
    assert "stale" not in runall.step_state(plan, {**step, "phase": "run"})              # a run stage is never stale
    monkeypatch.setattr(runall, "_packages", lambda: present)
    assert "stale" not in runall.step_state(plan, step)
    monkeypatch.setattr(runall, "_packages", lambda: "other packages")
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (True, "stub"))
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[stale] tiny runs: " + str(out) + " was made under other code, other packages or another campaign config" \
        in capsys.readouterr().out
    assert (out.parent / f"out.stale-{runall._code()[:8]}" / "campaign" / "manifest.json").exists()


def test_a_selection_that_leaves_out_prelock_steps_not_done_says_so_in_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [*({"name": f"p{i}", **_py("pass"), "phase": "prelock"} for i in range(1, 5)),
                                         {"name": "probe", **_py("pass"), "phase": "probe"},
                                         {"name": "beta", **_py("pass")}])
    note = ("note: {} steps of phase prelock are not done or did not pass under the present code, packages and "
            "declared analysis ({}); this command does not make them\n")
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith(note.format(4, "p1, p2, p3, ...")) and printed.count("note:") == 1
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "probe"]) == 0
    assert note.format(4, "p1, p2, p3, ...") in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "p1"]) == 0
    assert note.format(3, "p2, p3, p4") in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                 # the plain command: no note
    printed = capsys.readouterr().out
    assert "note:" not in printed and "[run ] p2" in printed
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0   # the prelock phase is done
    assert "note:" not in capsys.readouterr().out
    monkeypatch.setattr(runall, "_code", lambda: "other code")                         # stale counts as not done
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    assert note.format(4, "p1, p2, p3, ...") in capsys.readouterr().out


def test_a_marker_is_written_whole_and_one_that_cannot_be_parsed_stops_every_mode_with_a_message(
        tmp_path, monkeypatch, capsys):
    import os

    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "make", **_py("pass"), "phase": "prelock"},
                                         {"name": "reader", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    done = tmp_path / "state" / "done"
    real, replaced = os.replace, []
    monkeypatch.setattr(os, "replace", lambda src, dst: (replaced.append((Path(src), Path(dst))), real(src, dst))[1])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    plan = runall.load_plan(plan_path)
    assert runall.redo_after(plan, plan["steps"][0]) == ["reader"]
    marked = [(src.parent, dst) for src, dst in replaced if dst.parent == done]       # each through a rename
    assert marked == [(done, done / f"{n}.json") for n in ("make", "reader", "beta", "reader")]
    assert sorted(p.name for p in done.iterdir()) == ["beta.json", "make.json", "reader.json"]   # no temporary left
    (done / "beta.json").write_text('{"exit": 0, "seconds"')                        # a marker that does not parse
    for argv in ([], ["--status"], ["--execute"]):
        with pytest.raises(SystemExit, match=r"the marker .*beta\.json cannot be parsed .*move it aside"):
            runall.main(["--plan", str(plan_path), *argv])
    (done / "beta.json").write_text("[]")                                            # parsed, but not an object
    with pytest.raises(SystemExit, match=r"the marker .*beta\.json is not a JSON object \(it holds \[\]\): move it"):
        runall.main(["--plan", str(plan_path)])


def test_a_real_prelock_stage_made_once_is_done_on_the_next_execution(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[ok  ] tiny runs: ok 4" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[skip] tiny runs: done (ok 4)" in printed and "[run ]" not in printed and "[stale]" not in printed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg.json", "out", "plan.json", "state"]   # nothing renamed
    plan = runall.load_plan(plan_path)
    state = runall.step_state(plan, plan["steps"][0])
    assert state["done"] and "stale" not in state
    # what the campaign wrote is what runall compares: the config hash, the code and the packages
    made = K.load_manifest(Path(cfg["out_dir"]))
    assert made["config_sha256"] == K.config_sha256(K.load_config(runall.step_config(plan, plan["steps"][0])))
    assert (made["code"]["code_sha256"], made["code"]["packages_sha256"]) == (runall._code(), runall._packages())


def test_an_always_step_runs_first_at_every_execution_whatever_the_selection(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    count = tmp_path / "count.txt"
    plan_path = _command_plan(tmp_path, [{"name": "make", **_py("pass"), "phase": "prelock"},
                                         {"name": "check", **_py(f"open(r'{count}', 'a').write('x')"),
                                          "phase": "prelock", "always": True},
                                         {"name": "reader", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    ran = lambda: len(count.read_text()) if count.exists() else 0  # noqa: E731
    assert runall.main(["--plan", str(plan_path)]) == 0                                # the dry run runs nothing
    listed = capsys.readouterr().out
    assert "   1. [always] check: timeit -n 1" in listed and "   2. [todo] make" in listed and ran() == 0
    assert runall.main(["--plan", str(plan_path), "--phase", "run"]) == 0
    assert "[always] check" in capsys.readouterr().out and ran() == 0
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert ran() == 1 and printed.index("[always] check") < printed.index("[run ] make")   # before any other step
    assert "[run ] check" not in printed
    done = tmp_path / "state" / "done"
    assert not (done / "check.json").exists()                                           # no marker makes it done
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                    # twice in two executions
    printed = capsys.readouterr().out
    assert ran() == 2 and "[ok  ] check" in printed and "[run ]" not in printed and "[redo ]" not in printed
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0
    assert ran() == 4
    plan = runall.load_plan(plan_path)
    assert all(runall.step_state(plan, s)["done"] for s in plan["steps"] if s["name"] != "check")   # nothing marked
    assert "redo" not in json.loads((done / "reader.json").read_text())
    (done / "check.json").write_text(json.dumps({"exit": 0}))           # a marker left from before the step was always
    assert runall.step_state(plan, plan["steps"][1]) == {"kind": "command", "done": False, "always": True}
    assert runall.redo_after(plan, plan["steps"][0]) == ["reader"]      # a step made again does not mark it either


def test_a_failing_always_step_stops_the_command_before_anything_else_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "check", **_py("raise SystemExit(5)"), "phase": "prelock",
                                          "always": True, "blocking": False},
                                         {"name": "beta", **_py("pass")}])
    for argv in ([], ["--phase", "run"], ["--only", "beta"]):
        assert runall.main(["--plan", str(plan_path), "--execute", *argv]) == 1
        printed = capsys.readouterr().out
        assert "[STOP] check: exit 1: a blocking step failed" in printed and "beta" not in printed
    assert not (tmp_path / "state" / "done").exists()


def test_always_is_refused_on_a_campaign_stage_and_the_plan_runs_only_the_check_of_the_campaign_files_always(
        tmp_path):
    plan_path, _ = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"][0]["always"] = True
    plan_path.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match="'tiny runs': always is given to a command"):
        runall.load_plan(plan_path)
    real = runall.load_plan(Path(K.__file__).parent / "campaigns" / "v2_all.json")
    assert [s["name"] for s in real["steps"] if s.get("always")] == ["precheck campaign files"]
    assert real["steps"][0]["always"] is True and real["steps"][0]["args"] == ["--check"]


# --- the placeholder message; an unfinished probe made again; a broken probe named (fix round of plan 4b) ---------

def test_the_placeholder_stop_names_the_phases_that_run_before_the_decisions(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, _ = _probe_plan(tmp_path, placeholders=["headroom.gap"])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1
    printed = capsys.readouterr().out
    assert ("Only the steps of phases prelock and probe run before that (--phase probe: the measurements the timeout "
            "and the headroom thresholds are decided from).") in printed
    assert "[STOP] beta" in printed and "Only the steps of phase prelock run" not in printed


def _probe_stages(tmp_path, **made):
    """A plan of two probe campaign stages of the tiny config, ``timeout probe runs`` and ``headroom probe runs``,
    each into a dir of its own; ``made``: stage key -> how many jobs of it have an ok row, its dir's manifest naming
    other code and another config (the code before an edit of the builder and a regeneration)."""
    plan_path, _ = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    runs = raw["steps"][0]
    raw["steps"] = [{**runs, "name": f"{key} probe runs", "phase": "probe", "config_name": f"{key}_probe",
                     "override": {"out_dir": str(tmp_path / key)}} for key in ("timeout", "headroom")]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    for step in plan["steps"]:
        key = step["name"].split()[0]
        if key not in made:
            continue
        out = tmp_path / key
        (out / "campaign").mkdir(parents=True)
        (out / "campaign" / "manifest.json").write_text(json.dumps(
            {"code": {"code_sha256": "0123456789abcdef"}, "config_sha256": "another config",
             "history": [{"event": "created", "time": "2026-11-20T10:00:00"}]}))
        jobs = K.inventory(K.load_config(runall.step_config(plan, step)), out)["jobs"][:made[key]]
        (out / "runs.jsonl").write_text("".join(json.dumps(
            {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")}, "status": "ok"}) + "\n"
            for j in jobs))
    return plan_path, plan


def test_an_unfinished_probe_made_under_other_code_is_made_again_when_asked_and_a_finished_one_never(
        tmp_path, monkeypatch, capsys):
    """The timeout probe finished; the author edits the builder and regenerates while the headroom probe is half run.
    --phase probe skips the timeout probe as done and sets the headroom probe's dir aside, which held no finished
    measurement, then makes the stage again under the present code and config."""
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, plan = _probe_stages(tmp_path, timeout=4, headroom=2)
    timeout, headroom = (runall.step_state(plan, s) for s in plan["steps"])
    assert (timeout["done"], "stale" in timeout) == (True, False)                     # complete: whatever changed
    assert (headroom["done"], headroom["stale"], headroom["n_missing"]) == (False, True, 2)
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                  # the plain command passes it by
    printed = capsys.readouterr().out
    assert "[skip] timeout probe runs: done" in printed
    assert "[probe] headroom probe runs: not run or not complete" in printed
    assert (tmp_path / "headroom" / "campaign" / "manifest.json").exists() and "[stale]" not in printed
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    printed = capsys.readouterr().out
    aside = tmp_path / "headroom.stale-01234567"
    assert "[skip] timeout probe runs: done (ok 4)" in printed
    assert (f"[stale] headroom probe runs: {tmp_path / 'headroom'} is not complete for the inventory of the present "
            "config (2 jobs of it have no row) and was made under other code, other packages or another campaign "
            f"config, and is set aside as {aside}") in printed
    assert "[ok  ] headroom probe runs" in printed
    assert json.loads((aside / "campaign" / "manifest.json").read_text())["config_sha256"] == "another config"
    made = K.load_manifest(tmp_path / "headroom")
    cfg = K.load_config(runall.step_config(plan, plan["steps"][1]))
    assert made["code"]["code_sha256"] == runall._code() and made["config_sha256"] == K.config_sha256(cfg)
    assert runall.step_state(plan, plan["steps"][1])["done"]
    # the finished probe is where it was, under the code it was made under
    assert K.load_manifest(tmp_path / "timeout")["code"]["code_sha256"] == "0123456789abcdef"
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["headroom", "headroom.stale-01234567",
                                                                         "state", "timeout"]
    rows = [json.loads(line) for line in (tmp_path / "state" / "runall.jsonl").read_text().splitlines()]
    assert [(r["step"], r["made_under"]) for r in rows if "set_aside" in r] == [("headroom probe runs",
                                                                                 "0123456789abcdef")]
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    assert capsys.readouterr().out.count("[skip]") == 2


def test_a_complete_probe_in_which_no_job_succeeded_is_not_set_aside_and_the_stop_says_how_to_make_it_again(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, plan = _probe_stages(tmp_path, timeout=4)
    out = tmp_path / "timeout"
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    (out / "runs.jsonl").write_text("".join(json.dumps({**r, "status": "error"}) + "\n" for r in rows))
    state = runall.step_state(plan, plan["steps"][0])
    assert state["done"] and "stale" not in state                         # complete, under other code: never stale
    for mode in (["--phase", "probe"], []):
        assert runall.main(["--plan", str(plan_path), "--execute", *mode]) == 1
        printed = capsys.readouterr().out
        assert (f"[STOP] timeout probe runs: done (no job of the stage succeeded (error 4)). runall never sets a "
                f"complete probe dir aside: for the probe to be made again, rename {out} by hand and run with "
                "--phase probe") in printed
    assert (out / "runs.jsonl").exists() and not [p for p in tmp_path.iterdir() if "stale" in p.name]


# --- a step that failed without blocking; always for prelock only; the note of one step (fix round of plan 4b) ---

def test_a_command_that_fails_without_blocking_is_printed_fail_and_named_in_the_last_line(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "first", **_py("pass")},
                                         {"name": "soft a", **_py("raise SystemExit(3)"), "blocking": False},
                                         {"name": "soft b", **_py("raise SystemExit(3)"), "blocking": False},
                                         {"name": "last", **_py("pass")}])
    log = tmp_path / "state" / "runall.jsonl"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0           # not blocking: the exit code is 0
    printed = capsys.readouterr().out
    assert "[fail] soft a: exit 1 (not blocking, recorded)\n" in printed and "[fail] soft b: exit 1" in printed
    assert "[ok  ] soft" not in printed and "[ok  ] last" in printed and "plan complete" not in printed
    assert printed.endswith(f"plan ended with 2 steps that failed without blocking (soft a, soft b); {log} holds "
                            f"the row of each\n")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["step"], r["passed"]) for r in rows] == [("first", True), ("soft a", False), ("soft b", False),
                                                        ("last", True)]
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0           # not done: tried again
    printed = capsys.readouterr().out
    assert printed.count("[fail]") == 2 and "[skip] first" in printed and "[skip] last" in printed


def test_a_reading_refused_when_it_must_read_again_shows_reread_then_fail_until_its_target_is_moved_aside(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    d, target = str(tmp_path / "d"), tmp_path / "target"
    _made(d, "2026-11-21T10:00:00")
    # as the release: it writes its target once and is refused while the target is there
    plan_path = _command_plan(tmp_path, [{"name": "release", "blocking": False, "reads": [d],
                                          **_py(f"import os; assert not os.path.exists(r'{target}'); "
                                                f"os.mkdir(r'{target}')")}])
    log = tmp_path / "state" / "runall.jsonl"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[ok  ] release" in capsys.readouterr().out and target.is_dir()
    Path(d).rename(tmp_path / "d.before")                                     # a dir it read is made again
    _made(d, "2026-11-21T11:00:00")
    for _ in range(2):                                                        # at every execution, until moved
        assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
        printed = capsys.readouterr().out
        assert printed.index("[reread] release") < printed.index("[fail] release: exit 1 (not blocking, recorded)")
        assert printed.endswith(f"plan ended with 1 step that failed without blocking (release); {log} holds its "
                                f"row\n")
        assert runall.main(["--plan", str(plan_path)]) == 0
        assert "[reread] release" in capsys.readouterr().out                  # the marker kept its old record
    target.rename(tmp_path / "target.before")
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[ok  ] release" in printed and printed.endswith("plan complete\n")


def test_always_is_refused_on_a_command_of_phase_probe_or_run(tmp_path):
    # one of phase run would run past the placeholders, one of phase probe would measure at every execution
    for phase in ("probe", "run", None):
        step = {"name": "x", **_py("pass"), "always": True, **({"phase": phase} if phase else {})}
        with pytest.raises(SystemExit, match="'x': always is given to a command of phase prelock only"):
            runall.load_plan(_command_plan(tmp_path, [step]))
    plan = runall.load_plan(_command_plan(tmp_path, [{"name": "x", **_py("pass"), "always": True, "phase": "prelock"}]))
    assert plan["steps"][0]["always"] is True


def test_the_note_counts_a_complete_prelock_stage_whose_jobs_do_not_pass_and_says_one_step(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock", "require_ok": True}, {"name": "beta", **_py("pass")}]
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True)
    jobs = K.inventory(K.load_config(Path(raw["steps"][0]["campaign"])), out)["jobs"]
    (out / "runs.jsonl").write_text("".join(json.dumps(                       # a miniature with one failed job
        {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")},
         "status": "error" if i == 0 else "ok"}) + "\n" for i, j in enumerate(jobs)))
    plan = runall.load_plan(plan_path)
    assert runall.step_state(plan, plan["steps"][0])["done"]                  # every job has its row
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1           # yet the plain command stops at it
    assert "[STOP] tiny runs: done (1 jobs did not succeed" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("note: 1 step of phase prelock is not done or did not pass under the present code, "
                              "packages and declared analysis (tiny runs); this command does not make it\n")
    assert "[ok  ] beta" in printed


def test_a_reading_of_an_unfinished_dir_without_a_manifest_is_done_until_its_campaign_writes_one(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    out = cfg["out_dir"]
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [raw["steps"][0], {"name": "reader", **_py("pass"), "reads": [out]}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    Path(out).mkdir(parents=True)
    (Path(out) / "label_reach.jsonl").write_text("")        # a file another step writes there before the campaign
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0
    marker = tmp_path / "state" / "done" / "reader.json"
    assert json.loads(marker.read_text())["reads"] == {out: None} and runall.dir_identity(out) is None
    assert runall.step_state(plan, plan["steps"][1])["done"]                  # None equals None
    _made(out, "2026-11-21T10:00:00")                                         # the campaign writes its manifest
    state = runall.step_state(plan, plan["steps"][1])
    assert (state["done"], state["reread"]) == (False, [out])


# --- the release waits for every step before it; a failed prelock stage says how to make it again (plan 4b) ------

def _release_plan(tmp_path, before):
    """The steps ``before``, then a release stand-in that waits for them and leaves a trace when it runs."""
    trace = tmp_path / "bundled.txt"
    release = {"name": "release", **_py(f"open(r'{trace}', 'a').write('x')"), "blocking": False,
               "waits_for_all": True}
    return _command_plan(tmp_path, [*before, release]), trace


def test_the_release_waits_for_a_reading_that_failed_and_runs_once_it_passes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    flag = tmp_path / "reading may pass"
    # an always step is never done: the release does not wait for it
    plan_path, trace = _release_plan(tmp_path, [{"name": "check", **_py("pass"), "phase": "prelock", "always": True},
                                                {"name": "reading", "blocking": False,
                                                 **_py(f"import os; assert os.path.exists(r'{flag}')")}])
    log = tmp_path / "state" / "runall.jsonl"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0            # nothing blocks: exit 0
    printed = capsys.readouterr().out
    assert "[fail] reading" in printed and "[run ] release" not in printed and not trace.exists()
    assert ("[wait] release: 1 step before it is not done or did not pass (reading); it bundles what they make, and "
            "runs once they are done and pass, or by itself with --only release\n") in printed
    assert printed.endswith(f"plan ended with 1 step that failed without blocking (reading) and 1 step that waited "
                            f"for the steps before it (release); {log} holds the row of each\n")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert {k: v for k, v in rows[-1].items() if k != "at"} == {"step": "release", "waited_for": ["reading"]}
    assert not (tmp_path / "state" / "done" / "release.json").exists()           # no marker: it is not done
    flag.write_text("")
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0            # every step before it is done now
    printed = capsys.readouterr().out
    assert "[ok  ] reading" in printed and "[ok  ] release" in printed and trace.exists()
    assert "[wait]" not in printed and "note:" not in printed and printed.endswith("plan complete\n")


def test_only_runs_the_release_while_a_step_before_it_is_not_done_and_says_so_first(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, trace = _release_plan(tmp_path, [{"name": "reading", **_py("raise SystemExit(3)"), "blocking": False}])
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "release"]) == 0
    printed = capsys.readouterr().out
    line = ("note: release is run by --only while 1 step before it is not done or did not pass (reading): it bundles "
            "what is there now, writes no marker and stays not done, and the plan runs it again once they are done "
            "and pass\n")
    assert line in printed and printed.index(line) < printed.index("[run ] release")
    assert "[ok  ] release" in printed and trace.exists() and printed.endswith("plan complete\n")


def test_the_release_waits_for_prelock_steps_under_phase_run_and_for_a_probe_the_plain_command_passes_by(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, trace = _release_plan(tmp_path, [*({"name": f"p{i}", **_py("pass"), "phase": "prelock"}
                                                  for i in (1, 2, 3)),
                                                {"name": "probe", **_py("pass"), "phase": "probe"}])
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0
    printed = capsys.readouterr().out
    assert "[wait] release: 4 steps before it are not done or did not pass (p1, p2, p3, ...); it bundles" in printed
    assert printed.endswith("waited for the steps before it (release); "
                            f"{tmp_path / 'state' / 'runall.jsonl'} holds its row\n") and not trace.exists()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0             # the prelock phase is made
    printed = capsys.readouterr().out
    assert "[run ] p3" in printed and "[probe] probe" in printed and not trace.exists()
    assert "[wait] release: 1 step before it is not done or did not pass (probe); it bundles" in printed
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[ok  ] release" in printed and trace.exists() and printed.endswith("plan complete\n")


def test_waits_for_all_is_refused_on_a_campaign_stage_and_on_an_always_step_and_the_plan_gives_it_to_the_release(
        tmp_path):
    plan_path, _ = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"][0]["waits_for_all"] = True
    plan_path.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match="'tiny runs': waits_for_all is given to a command that is not always"):
        runall.load_plan(plan_path)
    check = {"name": "check", **_py("pass"), "phase": "prelock", "always": True, "waits_for_all": True}
    with pytest.raises(SystemExit, match="'check': waits_for_all is given to a command that is not always"):
        runall.load_plan(_command_plan(tmp_path, [check]))
    real = runall.load_plan(Path(K.__file__).parent / "campaigns" / "v2_all.json")
    assert [s["name"] for s in real["steps"] if s.get("waits_for_all")] == ["release"]
    assert real["steps"][-1]["name"] == "release"


def test_a_complete_prelock_stage_whose_jobs_do_not_pass_says_that_only_a_rename_by_hand_makes_it_again(
        tmp_path, monkeypatch, capsys):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock", "require_ok": True}]
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True)
    jobs = K.inventory(K.load_config(Path(raw["steps"][0]["campaign"])), out)["jobs"]
    (out / "runs.jsonl").write_text("".join(json.dumps(                       # a job killed for its memory, say
        {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")},
         "status": "error" if i == 0 else "ok"}) + "\n" for i, j in enumerate(jobs)))
    ran = []
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (ran.append(step["name"]), (True, "stub"))[1])
    for _ in range(2):                                                        # at every execution, and nothing moves
        assert runall.main(["--plan", str(plan_path), "--execute"]) == 1
        assert ("[STOP] tiny runs: done (1 jobs did not succeed and the step requires every job ok (error 1, ok 3)). "
                "runall sets a prelock dir aside only when it is stale (made under other code, other packages or "
                f"another campaign config), and this one is not: to make the stage again, rename {out} by hand and "
                "run again\n") in capsys.readouterr().out
    assert ran == [] and out.exists()
    out.rename(tmp_path / "out.failed")                                       # what the line asks
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert ran == ["tiny runs"]


def test_a_probe_complete_for_the_inventory_it_was_made_for_is_set_aside_once_that_inventory_grows(
        tmp_path, monkeypatch, capsys):
    plan_path, plan = _probe_stages(tmp_path, timeout=4)          # complete for its 4 jobs, under the code before
    assert runall.step_state(plan, plan["steps"][0])["done"]
    cfg = json.loads((tmp_path / "cfg.json").read_text())          # the author adds a tuner seed and regenerates
    cfg["groups"][0]["tuner_seeds"] = [101, 102, 103]
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    state = runall.step_state(plan, plan["steps"][0])
    assert (state["done"], state["stale"], state["n_missing"]) == (False, True, 2)
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (True, "stub"))
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    printed = capsys.readouterr().out
    assert (f"[stale] timeout probe runs: {tmp_path / 'timeout'} is not complete for the inventory of the present "
            "config (2 jobs of it have no row) and was made under other code, other packages or another campaign "
            f"config, and is set aside as {tmp_path / 'timeout.stale-01234567'}\n") in printed
    assert "finished measurement" not in printed                  # it holds one, of the inventory it was made for
    assert len((tmp_path / "timeout.stale-01234567" / "runs.jsonl").read_text().splitlines()) == 4


# --- the release: a stage that did not pass, a run by --only that leaves no marker, a wait that must reread too -----

def test_under_phase_run_the_release_waits_for_a_complete_prelock_stage_whose_jobs_did_not_pass(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    trace = tmp_path / "bundled.txt"
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock", "require_ok": True},
                    {"name": "release", **_py(f"open(r'{trace}', 'a').write('x')"), "blocking": False,
                     "waits_for_all": True}]
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True)
    jobs = K.inventory(K.load_config(Path(raw["steps"][0]["campaign"])), out)["jobs"]
    (out / "runs.jsonl").write_text("".join(json.dumps(                       # a miniature with one failed job
        {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")},
         "status": "error" if i == 0 else "ok"}) + "\n" for i, j in enumerate(jobs)))
    plan = runall.load_plan(plan_path)
    assert runall.step_state(plan, plan["steps"][0])["done"]                  # done for step_state, yet it fails
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0
    printed = capsys.readouterr().out
    assert "note: 1 step of phase prelock is not done or did not pass" in printed
    assert "[wait] release: 1 step before it is not done or did not pass (tiny runs); it bundles" in printed
    assert "[run ] release" not in printed and not trace.exists()


def test_only_runs_the_release_without_a_marker_while_a_step_before_it_is_not_done_and_the_plan_runs_it_again(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    flag = tmp_path / "reading may pass"
    plan_path, trace = _release_plan(tmp_path, [{"name": "reading", "blocking": False,
                                                 **_py(f"import os; assert os.path.exists(r'{flag}')")}])
    marker = tmp_path / "state" / "done" / "release.json"
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "release"]) == 0
    printed = capsys.readouterr().out
    assert ("note: release is run by --only while 1 step before it is not done or did not pass (reading): it bundles "
            "what is there now, writes no marker and stays not done, and the plan runs it again once they are done "
            "and pass\n" in printed)
    assert "[ok  ] release" in printed and trace.read_text() == "x" and not marker.exists()
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "   2. [todo] release" in capsys.readouterr().out                 # still not done
    flag.write_text("")
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0          # the reading passes: made again
    printed = capsys.readouterr().out
    assert "[ok  ] reading" in printed and "[ok  ] release" in printed and trace.read_text() == "xx"
    assert marker.exists() and printed.endswith("plan complete\n")
    # every step before it done: --only writes the marker, as for any step
    (tmp_path / "b").mkdir()
    plan_path, trace = _release_plan(tmp_path / "b", [{"name": "first", **_py("pass")}])
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "first"]) == 0
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "release"]) == 0
    assert "note:" not in capsys.readouterr().out and (tmp_path / "b" / "state" / "done" / "release.json").exists()


def test_a_release_that_waits_and_must_also_read_again_says_both_in_its_wait_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    d, flag, trace = str(tmp_path / "d"), tmp_path / "reading may pass", tmp_path / "bundled.txt"
    _made(d, "2026-11-21T10:00:00")
    flag.write_text("")
    plan_path = _command_plan(tmp_path, [
        {"name": "reading", "blocking": False, "reads": [d], **_py(f"import os; assert os.path.exists(r'{flag}')")},
        {"name": "release", "blocking": False, "reads": [d], "waits_for_all": True,
         **_py(f"open(r'{trace}', 'a').write('x')")}])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert capsys.readouterr().out.endswith("plan complete\n") and trace.read_text() == "x"
    Path(d).rename(tmp_path / "d.before")                                     # the dir both read is made again
    _made(d, "2026-11-21T11:00:00")
    flag.unlink()                                                             # and the reading fails on it
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[reread] reading" in printed and "[fail] reading" in printed and "[reread] release" not in printed
    assert ("[wait] release: 1 step before it is not done or did not pass (reading); it bundles what they make, and "
            "runs once they are done and pass, or by itself with --only release; its marker does not answer for the "
            f"dirs it reads as they stand now ({d}) either, so it reads them again when it runs\n") in printed
    assert trace.read_text() == "x"


# --- a stage of phase run in which no job succeeded: the two ways on (fix round z1) --------------------------------

def test_a_run_stage_in_which_no_job_succeeded_says_that_only_runs_the_steps_after_it_and_a_rename_makes_it_again(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    trace = tmp_path / "later.txt"
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [raw["steps"][0], {"name": "later", **_py(f"open(r'{trace}', 'a').write('x')")}]   # phase run
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True)
    jobs = K.inventory(K.load_config(Path(raw["steps"][0]["campaign"])), out)["jobs"]
    (out / "runs.jsonl").write_text("".join(json.dumps(                       # every job of the stage failed
        {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")}, "status": "error"}) + "\n"
        for j in jobs))
    for _ in range(2):                                                        # at every execution, and nothing moves
        assert runall.main(["--plan", str(plan_path), "--execute"]) == 1
        assert ("[STOP] tiny runs: done (no job of the stage succeeded (error 4)). A campaign never runs a job again, "
                "so the stage stays as it is: the steps after it run when they are named with --only "
                f"(comma-separated), and the stage is made again from the start only after {out} is renamed by "
                "hand\n") in capsys.readouterr().out
    assert not trace.exists() and len((out / "runs.jsonl").read_text().splitlines()) == 4
    # the first way on: the step after it, named by --only, runs although the stage stays done and broken
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "later"]) == 0
    assert "[ok  ] later" in capsys.readouterr().out and trace.read_text() == "x"
    plan = runall.load_plan(plan_path)
    state = runall.step_state(plan, plan["steps"][0])
    assert state["done"] and not runall.verdict(state["counts"], plan["steps"][0])[0]
    # the second: the dir renamed by hand, the stage is not done and is made again from the start
    out.rename(tmp_path / "out.failed")
    assert not runall.step_state(plan, plan["steps"][0])["done"]
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[run ] tiny runs" in printed and "[ok  ] tiny runs: ok 4" in printed and printed.endswith("plan complete\n")
    assert len((tmp_path / "out.failed" / "runs.jsonl").read_text().splitlines()) == 4
