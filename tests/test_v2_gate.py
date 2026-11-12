"""No runtime gate unless asked for (spec section 4.1)."""
from conf_pipeline import _common as C
from conf_pipeline import run


def _jobs(tmp_path, *extra):
    argv = ["--algos", "DBSTREAM", "--folds", "covtype", "--arms", "confstream", "--tuner-seeds", "101",
            "--out-dir", str(tmp_path / "o"), "--dry-run", *extra]
    return run.plan_jobs(run.build_parser().parse_args(argv))[0]


def test_the_cli_plans_without_a_runtime_gate(tmp_path):
    assert {j["runtime_factor"] for j in _jobs(tmp_path)} == {None}


def test_runtime_gate_turns_it_back_on(tmp_path):
    assert {j["runtime_factor"] for j in _jobs(tmp_path, "--runtime-gate")} == {C.RUNTIME_FACTOR}
    assert {j["runtime_factor"] for j in _jobs(tmp_path, "--runtime-gate", "--runtime-factor", "10")} == {10.0}


def test_the_old_flag_is_still_accepted(tmp_path):
    assert {j["runtime_factor"] for j in _jobs(tmp_path, "--no-runtime-gate")} == {None}
