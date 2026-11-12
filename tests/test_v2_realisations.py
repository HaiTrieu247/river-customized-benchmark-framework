"""Per-run realisations of the generated streams (spec section 3.2)."""
import argparse
import hashlib
import json

import pytest

from conf_pipeline import _common as C
from conf_pipeline import run


def _sha(fold, data_seed, n=600):
    h = hashlib.sha256()
    for i, (x, y) in enumerate(C.load_fold(fold, n_samples=n, data_seed=data_seed)):
        if i >= n:
            break
        h.update(json.dumps([sorted(x.items()), y], default=float).encode())
    return h.hexdigest()


def test_the_data_seed_of_a_generated_fold_is_its_tuner_seed_plus_900():
    assert C.data_seed_of("scale_drift", 101, "per_run") == 1001
    assert C.data_seed_of("scale_drift_std", 110, "per_run") == 1010
    assert C.data_seed_of("covtype", 101, "per_run") is None
    assert C.data_seed_of("scale_drift", 101, 42) == 42          # the old meaning
    assert C.data_seed_of("covtype", 101, 42) == 42


def test_parse_data_seed():
    assert C.parse_data_seed("per_run") == "per_run"
    assert C.parse_data_seed("42") == 42 and C.parse_data_seed(7) == 7
    with pytest.raises(ValueError):
        C.parse_data_seed("perrun")


def test_two_realisations_differ_and_a_scaled_copy_reads_its_base():
    assert _sha("scale_drift", 1001) != _sha("scale_drift", 1002)
    assert _sha("scale_drift_std", 1001) == _sha("scale_drift", 1001)   # same points; the driver scales


def test_fixed_arms_run_once_per_realisation_under_per_run():
    tuner = list(range(101, 111))
    kw = dict(policy="split", tuner_seeds=tuner, model_seed=201, fixed_model_seeds=[201])
    det = run.job_seeds("DBSTREAM", "default", per_run=True, **kw)
    assert [j["seed"] for j in det] == tuner and all(j["tuner_seed"] is None for j in det)
    assert all(j["model_seed"] is None for j in det)
    seeded = run.job_seeds("CluStream", "default", per_run=True, **kw)
    assert [j["seed"] for j in seeded] == tuner and {j["model_seed"] for j in seeded} == {201}
    online = run.job_seeds("DBSTREAM", "confstream", per_run=True, **kw)
    assert [(j["seed"], j["tuner_seed"]) for j in online] == [(t, t) for t in tuner]
    # without per_run nothing changes
    assert run.job_seeds("DBSTREAM", "default", **kw) == [{"seed": None, "tuner_seed": None, "model_seed": None}]


def _plan(tmp_path, *extra):
    argv = ["--algos", "DBSTREAM", "--folds", "scale_drift,covtype", "--arms", "default,confstream",
            "--out-dir", str(tmp_path / "o"), "--dry-run", *extra]
    return run.plan_jobs(run.build_parser().parse_args(argv))[0]


def test_plan_jobs_gives_every_arm_of_a_realisation_the_same_data_seed(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "per_run", "--tuner-seeds", "101,102")
    synth = [j for j in jobs if j["fold"] == "scale_drift"]
    assert {(j["arm"], j["seed"], j["data_seed"]) for j in synth} == {
        ("default", 101, 1001), ("default", 102, 1002), ("confstream", 101, 1001), ("confstream", 102, 1002)}
    real = [j for j in jobs if j["fold"] == "covtype"]
    assert {j["data_seed"] for j in real} == {None}
    assert [j["seed"] for j in real if j["arm"] == "default"] == [None]      # deterministic, one run
    assert {j["data_seed_mode"] for j in jobs} == {"per_run"}


def test_per_run_needs_the_split_policy_and_consecutive_tuner_seeds(tmp_path):
    with pytest.raises(SystemExit, match="split"):
        _plan(tmp_path, "--data-seed", "per_run", "--seed-policy", "shared", "--seeds", "1,2")
    with pytest.raises(SystemExit, match="consecutive from 101"):
        _plan(tmp_path, "--data-seed", "per_run", "--tuner-seeds", "101,103")


def test_an_integer_data_seed_plans_as_before(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "42", "--tuner-seeds", "101,102")
    assert {j["data_seed"] for j in jobs} == {42} and {j["data_seed_mode"] for j in jobs} == {42}
    assert [j["seed"] for j in jobs if j["fold"] == "scale_drift" and j["arm"] == "default"] == [None]


from conf_pipeline import manifest as M


def test_the_manifest_keeps_one_stream_entry_per_realisation(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "per_run", "--tuner-seeds", "101,102")
    m = M.build(jobs, provenance={})
    assert {"scale_drift/data_seed=1001", "scale_drift/data_seed=1002", "covtype"} <= set(m["streams"])
    assert m["protocol"]["data_seed"] == "per_run"
    assert M.record_stream(m, "scale_drift", "abc", 1001) and not M.record_stream(m, "scale_drift", "abc", 1001)
    assert M.record_stream(m, "scale_drift", "def", 1002)          # another realisation, another hash
    assert M.job_fingerprint(m, jobs[0])


def test_an_integer_data_seed_manifest_is_unchanged(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "42", "--tuner-seeds", "101")
    m = M.build(jobs, provenance={})
    assert "scale_drift/data_seed=42" in m["streams"] and m["protocol"]["data_seed"] == 42
