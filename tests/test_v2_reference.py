"""The static reference of a generated stream: selected on a realisation of its own (spec 3.4)."""
import json

import pytest

from conf_pipeline import _common as C
from conf_pipeline import manifest as M
from conf_pipeline import run, sweep


def _sweep_jobs(data_seed, folds=("scale_drift", "covtype")):
    return sweep.build_sweep_jobs(["DBSTREAM"], list(folds), n_points=2, seed=1, n_samples=3000, h=1000,
                                  seed_policy="split", model_seed=201, data_seed=data_seed, runtime_factor=None)


def test_a_per_run_sweep_reads_the_selection_realisation():
    jobs = _sweep_jobs("per_run")
    assert {j["data_seed"] for j in jobs if j["fold"] == "scale_drift"} == {C.SELECTION_DATA_SEED}
    assert {j["data_seed"] for j in jobs if j["fold"] == "covtype"} == {None}
    assert {j["data_seed_mode"] for j in jobs} == {"per_run"}
    m = M.build(jobs, provenance={}, sweep={"sobol_seed": 1})
    assert "scale_drift/data_seed=1000" in m["streams"] and m["protocol"]["data_seed"] == "per_run"


def test_an_integer_sweep_is_planned_as_before():
    jobs = _sweep_jobs(42)
    assert {j["data_seed"] for j in jobs} == {42}
    assert M.build(jobs, provenance={}, sweep={"sobol_seed": 1})["protocol"]["data_seed"] == 42


def test_the_selected_reference_names_the_realisation_it_was_selected_on(tmp_path):
    rows = [{"algo": "DBSTREAM", "fold": "scale_drift", "arm": "sweep", "seed": None, "model_seed": None,
             "config_id": i, "unit_override": {"x": i}, "status": "ok", "data_seed": 1000,
             "lag_ari_win_tail_mean": v, "lag_ari_win_mean": v} for i, v in ((0, 0.2), (1, 0.6))]
    (tmp_path / "sweep.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    entry = sweep.select_oracle(tmp_path)["DBSTREAM"]["scale_drift"]
    assert entry["config_id"] == 1 and entry["select_data_seed"] == 1000


def _oracle_plan(tmp_path, entry, *extra):
    f = tmp_path / "oracle_static.json"
    f.write_text(json.dumps({"DBSTREAM": {"scale_drift": entry}}))
    argv = ["--algos", "DBSTREAM", "--folds", "scale_drift", "--arms", "oracle_static", "--tuner-seeds", "101,102",
            "--out-dir", str(tmp_path / "o"), "--oracle-file", str(f), "--dry-run", "--data-seed", "per_run", *extra]
    return run.plan_jobs(run.build_parser().parse_args(argv))[0]


ENTRY = {"config_id": 1, "unit": {"x": 1}, "params_override": None, "select_seeds": [None]}


def test_the_reference_is_rerun_on_every_evaluation_realisation(tmp_path):
    jobs = _oracle_plan(tmp_path, {**ENTRY, "select_data_seed": 1000})
    assert [(j["seed"], j["data_seed"], j["config_id"]) for j in jobs] == [(101, 1001, 1), (102, 1002, 1)]


def test_a_reference_selected_on_an_evaluation_realisation_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="selected on"):
        _oracle_plan(tmp_path, {**ENTRY, "select_data_seed": 1001})


def test_a_reference_that_does_not_say_where_it_was_selected_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="selected on"):
        _oracle_plan(tmp_path, dict(ENTRY))
