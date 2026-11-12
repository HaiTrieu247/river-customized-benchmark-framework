"""Fixes from the review of the v2 protocol core (2026-11-12)."""
import pandas as pd
import pytest

from conf_pipeline import analysis_support as A
from conf_pipeline import report, run, variants


def _tw(per_run: bool) -> pd.DataFrame:
    """Two tuner seeds; the fixed arm ran once per realisation (per_run) or once at all (seed None)."""
    rows = []
    for seed, value in ((101, 0.2), (102, 0.8)):
        rows.append({"algo": "DBSTREAM", "fold": "scale_drift", "arm": "confstream", "seed": seed, "model_seed": None,
                     "window": 22, "lag_ari_win": value + 0.1})
        if per_run:
            rows.append({"algo": "DBSTREAM", "fold": "scale_drift", "arm": "default", "seed": seed,
                         "model_seed": None, "window": 22, "lag_ari_win": value})
    if not per_run:
        rows.append({"algo": "DBSTREAM", "fold": "scale_drift", "arm": "default", "seed": None, "model_seed": None,
                     "window": 22, "lag_ari_win": 0.5})
    # a real stream in the same table: its fixed arm ran once, as the split policy has it
    for seed in (101, 102):
        rows.append({"algo": "DBSTREAM", "fold": "covtype", "arm": "confstream", "seed": seed, "model_seed": None,
                     "window": 22, "lag_ari_win": 0.3})
    rows.append({"algo": "DBSTREAM", "fold": "covtype", "arm": "default", "seed": None, "model_seed": None,
                 "window": 22, "lag_ari_win": 0.1})
    return pd.DataFrame(rows)


def _of(out, fold):
    return out[out["fold"] == fold]


def test_a_fixed_arm_is_read_per_realisation_under_per_run():
    out = A.arm_windows(_tw(True), "default", "lag_ari_win")
    assert sorted(zip(_of(out, "scale_drift")["replicate"], _of(out, "scale_drift")["value"])) == [(101, 0.2), (102, 0.8)]
    assert list(_of(out, "covtype")["replicate"]) == ["fixed"]          # the real stream beside it is unchanged


def test_a_fixed_arm_run_once_is_still_one_replicate():
    out = A.arm_windows(_tw(False), "default", "lag_ari_win")
    assert list(_of(out, "scale_drift")["replicate"]) == ["fixed"]
    assert _of(out, "scale_drift")["value"].iloc[0] == pytest.approx(0.5)


def test_a_contrast_pairs_a_per_realisation_fixed_run_with_the_online_run_of_its_realisation():
    c = A.paired_contrast(_tw(True), "confstream", "default", "lag_ari_win")
    s = _of(c, "scale_drift")
    assert sorted(s["replicate"]) == [101, 102] and not s["broadcast"].any()
    assert s["delta"].tolist() == pytest.approx([0.1, 0.1]) and (s["b_n_runs"] == 1).all()
    r = _of(c, "covtype")
    assert r["broadcast"].all() and r["delta"].tolist() == pytest.approx([0.2, 0.2])


def test_replicate_view_keeps_a_per_realisation_fixed_run_on_its_own_seed():
    v = _tw(True).rename(columns={"lag_ari_win": "value"})[["algo", "fold", "arm", "seed", "value"]]   # as callers project
    out = report.replicate_view(v, split=True)
    d = out[(out["arm"] == "default") & (out["fold"] == "scale_drift")]
    assert sorted(zip(d["seed"], d["value"])) == [(101, 0.2), (102, 0.8)] and not d["broadcast"].any()
    r = out[(out["arm"] == "default") & (out["fold"] == "covtype")]
    assert r["broadcast"].all() and sorted(r["seed"]) == [101, 102]


def _jobs(tmp_path, *extra):
    argv = ["--algos", "DBSTREAM", "--folds", "scale_drift", "--arms", "confstream", "--tuner-seeds", "101",
            "--out-dir", str(tmp_path / "o"), "--dry-run", *extra]
    return run.plan_jobs(run.build_parser().parse_args(argv))[0]


def test_a_runtime_factor_without_the_gate_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="--runtime-gate"):
        _jobs(tmp_path, "--runtime-factor", "10")


def test_a_per_run_job_names_its_realisation(tmp_path):
    job = _jobs(tmp_path, "--data-seed", "per_run")[0]
    assert run.seed_fields(job)["realisation"] == 1001
    assert "realisation" not in run.seed_fields(_jobs(tmp_path, "--data-seed", "42")[0])


def test_the_x6_variants_keep_the_gate_of_the_run_they_are_compared_with():
    cmds = variants.commands(next(iter(variants.VARIANTS)), "x", ["DBSTREAM"], ["covtype"], [1], ["confstream"], 1,
                             "micro_clusters", own_reference=True)
    assert all("--runtime-gate" in c for c in cmds)
