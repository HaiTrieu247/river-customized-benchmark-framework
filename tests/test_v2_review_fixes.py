"""Fixes from the review of the v2 protocol core (2026-11-12)."""
import pandas as pd
import pytest

from conf_pipeline import analysis_support as A
from conf_pipeline import report, run, variants


def _tw(per_run: bool) -> pd.DataFrame:
    rows = []
    for seed, value in ((101, 0.2), (102, 0.8)):
        rows.append({"algo": "DBSTREAM", "fold": "scale_drift", "arm": "default", "seed": seed, "model_seed": None,
                     "window": 22, "lag_ari_win": value, **({"realisation": seed + 900} if per_run else {})})
        rows.append({"algo": "DBSTREAM", "fold": "scale_drift", "arm": "confstream", "seed": seed, "model_seed": None,
                     "window": 22, "lag_ari_win": value + 0.1, **({"realisation": seed + 900} if per_run else {})})
    return pd.DataFrame(rows)


def test_a_fixed_arm_is_read_per_realisation_under_per_run():
    out = A.arm_windows(_tw(True), "default", "lag_ari_win")
    assert sorted(zip(out["replicate"], out["value"])) == [(101, 0.2), (102, 0.8)]


def test_a_fixed_arm_without_realisations_is_still_one_replicate():
    out = A.arm_windows(_tw(False), "default", "lag_ari_win")
    assert list(out["replicate"]) == ["fixed"] and out["value"].iloc[0] == pytest.approx(0.5)


def test_replicate_view_keeps_a_per_realisation_fixed_run_on_its_own_seed():
    v = _tw(True).rename(columns={"lag_ari_win": "x"})
    out = report.replicate_view(v, ("x",), split=True)
    d = out[out["arm"] == "default"]
    assert sorted(zip(d["seed"], d["x"])) == [(101, 0.2), (102, 0.8)] and not d["broadcast"].any()


def _jobs(tmp_path, *extra):
    argv = ["--algos", "DBSTREAM", "--folds", "scale_drift", "--arms", "confstream", "--tuner-seeds", "101",
            "--out-dir", str(tmp_path / "o"), "--dry-run", *extra]
    return run.plan_jobs(run.build_parser().parse_args(argv))[0]


def test_a_runtime_factor_without_the_gate_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="--runtime-gate"):
        _jobs(tmp_path, "--runtime-factor", "10")


def test_a_per_run_job_names_its_realisation_and_refuses_the_static_reference_for_now(tmp_path):
    job = _jobs(tmp_path, "--data-seed", "per_run")[0]
    assert run.seed_fields(job)["realisation"] == 1001
    assert "realisation" not in run.seed_fields(_jobs(tmp_path, "--data-seed", "42")[0])
    argv = ["--algos", "DBSTREAM", "--folds", "scale_drift", "--arms", "oracle_static", "--tuner-seeds", "101",
            "--out-dir", str(tmp_path / "o"), "--dry-run", "--data-seed", "per_run"]
    with pytest.raises(SystemExit, match="selection realisation"):
        run.plan_jobs(run.build_parser().parse_args(argv))


def test_the_x6_variants_keep_the_gate_of_the_run_they_are_compared_with():
    cmds = variants.commands(next(iter(variants.VARIANTS)), "x", ["DBSTREAM"], ["covtype"], [1], ["confstream"], 1,
                             "micro_clusters", own_reference=True)
    assert all("--runtime-gate" in c for c in cmds)
