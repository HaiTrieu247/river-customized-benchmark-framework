"""The v2 campaign files: what build_v2 writes, loadable, with the seeds and streams the spec states."""
import contextlib
import io
import json
from pathlib import Path

import pytest

from conf_pipeline import _common as C
from conf_pipeline import campaign as K
from conf_pipeline import readings_v2 as RV
from conf_pipeline import runall
from conf_pipeline import variants as V
from conf_pipeline.campaigns import build_v2 as B

DIR = Path(K.__file__).parent / "campaigns"


def test_the_files_on_disk_are_what_the_builder_writes():
    for name, text in B.files().items():
        assert (DIR / name).read_text(encoding="utf-8") == text, f"{name}: run python -m conf_pipeline.campaigns.build_v2"


@pytest.mark.parametrize("name", sorted(B.campaigns()))
def test_every_campaign_loads_and_plans(name):
    cfg = K.load_config(DIR / f"{name}.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert inv["n_runnable"] > 0
    assert cfg["protocol"]["runtime_gate"] is False and cfg["protocol"]["data_seed"] == "per_run"


def test_full_v2_runs_five_seeds_on_real_streams_and_ten_realisations_on_generated_ones():
    cfg = K.load_config(DIR / "full_v2.json")
    with contextlib.redirect_stdout(io.StringIO()):
        jobs = K.inventory(cfg, Path("x"))["jobs"]
    seeds = lambda fold, arm, algo="DBSTREAM": sorted(  # noqa: E731
        j["seed"] for j in jobs if (j["fold"], j["arm"], j["algo"]) == (fold, arm, algo))
    assert seeds("rialto", "confstream") == [101, 102, 103, 104, 105]
    assert seeds("sensor_raw", "confstream") == [101, 102, 103, 104, 105]
    assert seeds("scale_drift", "confstream") == list(range(101, 111)) == seeds("scale_drift", "default")
    assert seeds("k_drift_std", "frozen_prefix") == list(range(101, 111))
    assert {j["fold"] for j in jobs} == {*C.REAL_FOLDS_V2, *C.UNSCALED_TWIN_FOLDS_V2, *C.SYNTH_FOLDS,
                                         *C.SCALED_TWIN_FOLDS}
    assert "HPStream" not in {j["algo"] for j in jobs} and "HPStreamStableLabels" in {j["algo"] for j in jobs}
    assert cfg["protocol"]["shadow_size"] == 10 and cfg["reference"]["model_seeds"] == [301]


def test_the_plan_loads_names_existing_configs_and_orders_the_stages():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    for s in plan["steps"]:
        if "campaign" in s:
            assert Path(C.REPO_ROOT / s["campaign"]).exists(), s["campaign"]
    assert names.index("repeat check") < names.index("full_v2 runs") < names.index("full_v2 sweep") \
        < names.index("full_v2 oracle") < names.index("e8_factorial runs")
    assert [n for n in names if n.startswith("budgets_v2 ")] == [f"budgets_v2 {t}" for t in B.RUN_BUDGETS]
    assert "budgets_v2 ec20_10" not in names and set(B.RUN_BUDGETS) == set(V.EC_GRID) - {B.BASE_BUDGET}


def _inventory(cfg: dict) -> set:
    with contextlib.redirect_stdout(io.StringIO()):
        return {K.job_key(j) for j in K.inventory(cfg, Path(cfg["out_dir"]))["jobs"]}


def test_the_base_budget_is_read_from_e3_because_its_jobs_are_exactly_e3s():
    """The (20, 10) budget is not run: its jobs are e3_mechanism_v2's on the three budget arms, under the same
    protocol. Should either campaign change, this fails before the reading pairs runs that differ."""
    e3 = K.load_config(DIR / "e3_mechanism_v2.json")
    base = runall.merge(K.load_config(DIR / "budgets_v2.json"),
                        {"protocol": dict(V.EC_GRID[B.BASE_BUDGET])})
    assert {k: v for k, v in base["protocol"].items()} == e3["protocol"]
    assert set(base["arms"]) == set(RV.BUDGET_ARMS) <= set(e3["arms"])
    sub = {**e3, "arms": [a for a in e3["arms"] if a in RV.BUDGET_ARMS]}
    assert _inventory(base) == _inventory(sub)


def test_the_quality_cost_reading_takes_the_base_budget_from_e3():
    plan = runall.load_plan(DIR / "v2_all.json")
    args = {s["name"]: s for s in plan["steps"]}["quality against cost"]["args"]
    dirs = args[args.index("--dirs") + 1:args.index("--out")]
    assert dirs == [f"{t}=conf_pipeline/out/{'e3_mechanism_v2' if t == B.BASE_BUDGET else 'budgets_v2_' + t}"
                    for t in V.EC_GRID]
    assert args[args.index("--out") + 1] == "conf_pipeline/out/e3_mechanism_v2"


def test_the_plan_opens_with_a_preflight_of_every_campaign_that_requires_every_job_ok():
    plan = runall.load_plan(DIR / "v2_all.json")
    pre = [s for s in plan["steps"] if s["name"].startswith("preflight ")]
    assert plan["steps"][:len(pre)] == pre and all(s["require_ok"] for s in pre)
    assert {s["name"].split()[1] for s in pre} == set(B.campaigns()) - {"full_v2_repeat"}
    assert [s["stage"] for s in pre if " full_v2 " in s["name"]] == ["runs", "sweep", "oracle"]
    for s in pre:
        cfg = K.load_config(runall.step_config(plan, s))
        assert cfg["out_dir"].startswith("conf_pipeline/out/_preflight/") and cfg["protocol"]["n_samples"] == 3000


def test_the_birch_global_phase_is_compared_on_the_default_arm_only():
    for n in ("fidelity_v2_birch_global5", "fidelity_v2_birch_global20"):
        assert K.load_config(DIR / f"{n}.json")["arms"] == ["default"]


def test_the_plan_ends_with_the_reports_and_the_release():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    assert names[-1] == "release" and plan["steps"][-1]["module"] == "conf_pipeline.release"
    for n in ("full_v2 report", "full_v2 robustness", "full_v2 held-out choice", "quality against cost"):
        assert names.index("e8_factorial runs") < names.index(n) < names.index("release")
    budgets = next(s for s in plan["steps"] if s["name"] == "quality against cost")["args"]
    assert sum(a.startswith("ec") and "=" in a for a in budgets) == 6


def test_the_plan_reads_recovery_and_prefix_identity():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    assert steps["full_v2 recovery"]["args"][:1] == ["recovery"]
    assert steps["e3 prefix identity"]["args"] == ["prefix-identity", "--out-dir", "conf_pipeline/out/e3_mechanism_v2"]
