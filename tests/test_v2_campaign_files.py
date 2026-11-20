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


def test_the_window_counts_follow_the_streams_lengths():
    from benchmark.datasets.real import drift_streams, river_streams

    assert set(B.STREAM_WINDOWS) == {*C.REAL_FOLDS_V2, *C.SYNTH_FOLDS}
    last = lambda n: min(n, C.N_SAMPLES_CAP) // C.H - 1  # noqa: E731   windows are numbered 1 .. n/h - 1
    assert B.STREAM_WINDOWS["rialto"] == last(drift_streams.RIALTO_N_SAMPLES)
    for name, spec in river_streams.INSECTS_VARIANTS.items():
        assert B.STREAM_WINDOWS[f"insects_{name}"] == last(spec["n_samples"]), name
    assert all(B.STREAM_WINDOWS[f] == last(C.N_SAMPLES_CAP) for f in C.SYNTH_FOLDS)


def test_a_freeze_point_runs_the_frozen_arm_on_the_streams_with_a_tail_after_it():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    names = [s["name"] for s in plan["steps"]]
    assert [n for n in names if n.startswith("freeze_v2 ")] == [f"freeze_v2 k{k}" for k in B.FREEZE_POINTS]
    assert C.FREEZE_AFTER_WINDOW not in B.FREEZE_POINTS
    for k in B.FREEZE_POINTS:
        cfg = K.load_config(runall.step_config(plan, steps[f"freeze_v2 k{k}"]))
        assert cfg["arms"] == ["frozen_prefix"] and cfg["protocol"]["freeze_after_window"] == k
        assert cfg["out_dir"] == f"conf_pipeline/out/freeze_v2_k{k}"
        long_enough = [f for f in (*C.REAL_FOLDS_V2, *C.SYNTH_FOLDS)
                       if B.STREAM_WINDOWS[f] >= k + C.POST_FREEZE_LAG + B.MIN_FREEZE_TAIL - 1]
        assert cfg["folds"] == long_enough
        assert sorted(f for g in cfg["groups"] for f in g["folds"]) == sorted(long_enough)
    assert "electricity" not in K.load_config(runall.step_config(plan, steps["freeze_v2 k40"]))["folds"]


def test_a_freeze_point_reruns_e3s_frozen_jobs_with_only_the_freeze_moved():
    """Each freeze point pairs with e3_mechanism_v2's online arm and its frozen arm at window 20: the same
    protocol bar the freeze, the same seeds, the same jobs on the streams it runs."""
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    e3 = K.load_config(DIR / "e3_mechanism_v2.json")
    for k in B.FREEZE_POINTS:
        cfg = K.load_config(runall.step_config(plan, steps[f"freeze_v2 k{k}"]))
        assert {**cfg["protocol"], "freeze_after_window": e3["protocol"]["freeze_after_window"]} == e3["protocol"]
        sub = {**e3, "arms": ["frozen_prefix"], "folds": cfg["folds"],
               "groups": [{**g, "folds": [f for f in g["folds"] if f in cfg["folds"]]} for g in e3["groups"]]}
        assert _inventory(cfg) == _inventory(sub)


def test_the_freeze_reading_takes_the_online_arm_and_window_20_from_e3():
    plan = runall.load_plan(DIR / "v2_all.json")
    args = {s["name"]: s for s in plan["steps"]}["freeze points"]["args"]
    e3 = "conf_pipeline/out/e3_mechanism_v2"
    assert args[:3] == ["freeze", "--online", e3]
    dirs = args[args.index("--dirs") + 1:args.index("--out")]
    assert dirs == [f"{k}={e3 if k == C.FREEZE_AFTER_WINDOW else f'conf_pipeline/out/freeze_v2_k{k}'}"
                    for k in sorted([*B.FREEZE_POINTS, C.FREEZE_AFTER_WINDOW])]
    assert args[args.index("--out") + 1] == e3


def test_the_plan_opens_with_a_preflight_of_every_campaign_that_requires_every_job_ok():
    plan = runall.load_plan(DIR / "v2_all.json")
    pre = [s for s in plan["steps"] if s["name"].startswith("preflight ")]
    assert plan["steps"][:len(pre)] == pre
    # the preflight also runs the declared readings once on a miniature (module steps, blocking by default)
    assert [s["name"] for s in pre if "campaign" not in s] == [
        "preflight equivalence", "preflight held-out choice", "preflight static reference on blocks",
        "preflight static reference (declared path)", "preflight primary contrasts", "preflight e3 contrasts",
        "preflight fidelity_v2_birch_global5 beside full_v2", "preflight fidelity_v2_birch_global20 beside full_v2",
        "preflight fidelity_v2_hpstream_init2000 beside full_v2"]
    assert all(s.get("blocking", True) is True for s in pre if "campaign" not in s)
    pre = [s for s in pre if "campaign" in s]
    assert all(s["require_ok"] for s in pre)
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


def test_every_campaign_names_the_declared_analysis_by_its_hash():
    import hashlib

    text = (DIR / B.DECLARED_FILE).read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert json.loads(text) == B.DECLARED and B.DECLARED_REF["sha256"] == sha
    for name in B.campaigns():
        cfg = K.load_config(DIR / f"{name}.json")
        assert cfg["declared_analysis"] == {"file": f"conf_pipeline/campaigns/{B.DECLARED_FILE}", "sha256": sha}, name


def test_a_family_declares_at_most_three_primary_contrasts_among_the_arms_its_campaign_runs():
    camps = B.campaigns()
    assert B.DECLARED["families"], "the declared analysis names no family"
    for fam in B.DECLARED["families"]:
        assert 1 <= len(fam["contrasts"]) <= 3, fam["name"]
        assert {arm for pair in fam["contrasts"] for arm in pair} <= set(camps[fam["campaign"]]["arms"]), fam["name"]
        assert fam["unit"] == "block" and fam["group"] in C.STREAM_GROUPS


def test_every_placeholder_names_a_key_of_the_declared_analysis():
    for key in B.DECLARED["placeholders"]:
        cur = B.DECLARED
        for part in key.split("."):
            assert part in cur, key
            cur = cur[part]


def test_the_plan_reads_the_primary_contrasts_on_the_dir_of_every_declared_family():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_declared"
             and s["args"][0] == "primary"]
    out_dir = lambda s: s["args"][s["args"].index("--out-dir") + 1]  # noqa: E731
    # once on the preflight's miniature, blocking, before the long runs: a crash of the reading stops the plan
    pre = [s for s in steps if out_dir(s).startswith(f"{B.OUT}/_preflight/")]
    assert [s["name"] for s in pre] == ["preflight primary contrasts"]
    assert out_dir(pre[0]) == f"{B.OUT}/_preflight/e3_mechanism_v2" and pre[0].get("blocking", True) is True
    assert names.index("preflight primary contrasts") == names.index("preflight e3_mechanism_v2 runs") + 1
    assert names.index("preflight primary contrasts") < names.index("full_v2 runs")
    # then on the dir of every declared family's campaign, not blocking, after that campaign ran
    real = [s for s in steps if s not in pre]
    assert {out_dir(s) for s in real} == {f"{B.OUT}/{fam['campaign']}" for fam in B.DECLARED["families"]}
    for s in real:
        assert s["blocking"] is False and names.index(s["name"]) > names.index("e3_mechanism_v2 runs")


def test_the_rule_that_picks_the_papers_axis_is_declared_and_still_a_placeholder():
    from conf_pipeline import declared as D

    on_disk = D.load(DIR / B.DECLARED_FILE)
    rule = on_disk["axis_rule"]
    assert rule == B.DECLARED["axis_rule"] and rule["min_blocks_same_sign"] == 6
    assert "held-out choice contrast" in rule["statement"] and "min_blocks_same_sign" in rule["statement"]
    assert "axis_rule" in on_disk["placeholders"]


def test_the_plan_reads_the_label_reach_of_every_real_stream_into_full_v2_under_the_protocol():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    (step,) = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.label_reach"]
    arg = lambda flag: step["args"][step["args"].index(flag) + 1]  # noqa: E731
    assert step["name"] == "label reach of the real streams" and step.get("blocking", True) is True
    assert arg("--folds").split(",") == list(C.REAL_FOLDS_V2)
    assert arg("--out-dir") == f"{B.OUT}/full_v2"          # where robustness and the declared reading look
    assert (int(arg("--h")), int(arg("--n-samples")), arg("--stream-scaling")) == (
        B.PROTOCOL["h"], B.PROTOCOL["n_samples"], B.PROTOCOL["stream_scaling"])
    assert names.index(step["name"]) < names.index("full_v2 runs")
    assert not any("full_v2_prelock" in a for s in plan["steps"] for a in s.get("args", []))
    assert B.PROTOCOL["scaling_window"] is None and "--scaling-window" not in step["args"]


def test_the_label_reach_step_passes_the_scaling_window_the_protocol_sets(monkeypatch):
    monkeypatch.setitem(B.PROTOCOL, "scaling_window", 500)
    (step,) = [s for s in B.plan()["steps"] if s.get("module") == "conf_pipeline.label_reach"]
    assert step["args"][step["args"].index("--scaling-window") + 1] == "500"


def test_the_plan_reads_the_sources_before_the_lock_and_again_under_the_declared_file():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_declared"
             and s["args"][0] == "sources"}
    assert set(steps) == {"label reach by source block (pre-lock)", "informative sources"}
    pre, post = steps["label reach by source block (pre-lock)"], steps["informative sources"]
    assert pre["args"] == ["sources", "--out-dir", f"{B.OUT}/full_v2", "--exploratory"]
    assert pre.get("blocking", True) is True
    assert names.index("label reach of the real streams") + 1 == names.index(pre["name"]) < names.index("full_v2 runs")
    assert post["args"] == ["sources", "--out-dir", f"{B.OUT}/full_v2"] and post["blocking"] is False
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 73


def test_the_declared_rule_for_an_informative_source_is_well_formed_and_states_the_protocol():
    from conf_pipeline import readings_declared as RD

    rule = B.DECLARED["informative_source"]
    assert rule["folds"] == list(C.REAL_FOLDS_V2)
    assert rule["from_window"] == C.tail_start(B.PROTOCOL["freeze_after_window"]) == 22
    assert rule["protocol"] == {k: B.PROTOCOL[k] for k in ("h", "n_samples", "stream_scaling", "scaling_window")}
    t = RD.source_table([], rule)                                   # nothing read yet: every block undecided
    assert len(t["blocks"]) == 7 and t["blocks"]["informative"].isna().all()
    assert "informative_source" in B.DECLARED["placeholders"]


def test_the_equivalence_step_is_handed_exactly_the_declared_margins_and_scale():
    from conf_pipeline import robustness as R

    plan = runall.load_plan(DIR / "v2_all.json")
    args = next(s for s in plan["steps"] if s["name"] == "full_v2 equivalence")["args"]
    arg = lambda flag: args[args.index(flag) + 1]  # noqa: E731
    eq = B.DECLARED["equivalence"]
    assert (float(arg("--margin")), float(arg("--relative-margin")), arg("--scale-arm"),
            float(arg("--min-denominator"))) == (eq["absolute"], eq["relative"], eq["scale_arm"], eq["min_denominator"])
    # the scale arm must be one the reading keeps (run_seeds: robustness.ARMS), or no block would have a scale
    assert eq["absolute"] == B.PROTOCOL["equivalence_margin"] and eq["scale_arm"] in R.ARMS
    assert {"equivalence.relative", "equivalence.scale_arm", "equivalence.min_denominator"} <= set(
        B.DECLARED["placeholders"])


def test_the_held_out_choice_step_is_handed_exactly_the_declared_settings():
    from conf_pipeline import selection as S

    plan = runall.load_plan(DIR / "v2_all.json")
    args = next(s for s in plan["steps"] if s["name"] == "full_v2 held-out choice")["args"]
    arg = lambda flag: args[args.index(flag) + 1]  # noqa: E731
    hc = B.DECLARED["heldout_choice"]
    assert (arg("--lobo-comparator"), arg("--lobo-score"), arg("--lobo-train-scale"),
            float(arg("--lobo-min-denominator")), float(arg("--band"))) == (
        hc["comparator"], hc["train_score"], hc["train_scale"], hc["min_denominator"], hc["band"])
    assert "--lobo" in args and "--lobo-frozen-selector" in args and "heldout_choice" in B.DECLARED["placeholders"]
    # every declared value is one the reader accepts
    assert hc["comparator"] in S.LOBO_COMPARATORS and hc["train_score"] in S.TRAIN_SCORES
    assert hc["train_scale"] in S.TRAIN_SCALES


def test_the_declared_readings_run_once_on_full_v2s_miniature_before_the_lock_with_the_real_steps_arguments():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    at = names.index("preflight full_v2 oracle")
    assert names[at + 1:at + 3] == ["preflight equivalence", "preflight held-out choice"]
    assert names.index("preflight held-out choice") < names.index("full_v2 runs")
    full, mini = f"{B.OUT}/full_v2", f"{B.OUT}/_preflight/full_v2"
    for pre, real in (("preflight equivalence", "full_v2 equivalence"),
                      ("preflight held-out choice", "full_v2 held-out choice")):
        p, r = steps[pre], steps[real]
        assert p.get("blocking", True) is True and r["blocking"] is False
        assert p["module"] == r["module"]
        assert p["args"] == [mini if a == full else a for a in r["args"]] and mini in p["args"]


def test_every_reading_of_the_replicate_interval_is_handed_the_declared_level():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    level = B.DECLARED["replicates"]["level"]
    assert "replicates.level" in B.DECLARED["placeholders"]
    for name in ("full_v2 contrasts", "e3 contrasts", "full_v2 analysis", "full_v2 equivalence",
                 "preflight equivalence"):
        args = steps[name]["args"]
        assert float(args[args.index("--level") + 1]) == level, name


def test_the_contrast_steps_are_handed_the_declared_headroom_rule_and_run_once_on_the_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"] if s.get("module") == "conf_pipeline.report"
             and "--contrasts" in s["args"]}
    assert set(steps) == {"preflight e3 contrasts", "full_v2 contrasts", "e3 contrasts"}
    h = B.DECLARED["headroom"]
    for s in steps.values():
        arg = lambda flag: s["args"][s["args"].index(flag) + 1]  # noqa: E731
        assert (float(arg("--headroom-gap")), float(arg("--headroom-ceiling")), arg("--headroom-split")) == (
            h["gap"], h["ceiling"], h["split"])
        assert float(arg("--level")) == B.DECLARED["replicates"]["level"]
    from conf_pipeline import analysis_support as AS

    assert h["split"] in AS.HEADROOM_SPLITS and "headroom.split" in B.DECLARED["placeholders"]
    pre = steps["preflight e3 contrasts"]
    assert pre.get("blocking", True) is True and pre["args"][:2] == ["--out-dir", f"{B.OUT}/_preflight/e3_mechanism_v2"]
    assert names.index("preflight e3_mechanism_v2 runs") < names.index(pre["name"]) < names.index("full_v2 runs")


def test_the_declared_file_states_what_the_headroom_rule_compares_and_on_which_measure():
    from conf_pipeline import report

    h = json.loads((DIR / B.DECLARED_FILE).read_text(encoding="utf-8"))["headroom"]
    assert (h["anchor"], h["metric"]) == (list(report.HEADROOM_ANCHOR), report.HEADROOM_METRIC) == (
        ["confstream", "frozen_prefix"], "ari")
    assert not {"headroom.anchor", "headroom.metric"} & set(B.DECLARED["placeholders"])   # decisions, not placeholders


def test_only_the_miniature_of_the_mechanism_campaign_runs_two_tuner_seeds_so_that_the_headroom_split_has_a_half_to_read():
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 73
    seeds = {}
    for s in plan["steps"]:
        if s["name"].startswith("preflight ") and "campaign" in s:
            cfg = K.load_config(runall.step_config(plan, s))
            seeds[s["name"]] = {tuple(g["tuner_seeds"]) for g in cfg["groups"]}
    assert seeds["preflight e3_mechanism_v2 runs"] == {(101, 102)}
    assert all(v == {(101,)} for k, v in seeds.items() if k != "preflight e3_mechanism_v2 runs"), seeds


def test_the_declared_headroom_split_reads_the_two_directions_apart():
    from conf_pipeline import analysis_support as AS

    assert B.DECLARED["headroom"]["split"] == "crossfit" and "crossfit" in AS.HEADROOM_SPLITS
    assert AS.TWO_WAY_SPLITS == ("cross", "crossfit")
    assert B.CONTRAST_ARGS[B.CONTRAST_ARGS.index("--headroom-split") + 1] == "crossfit"


def test_the_plan_reads_the_static_reference_on_blocks_of_windows():
    plan = B.plan()
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    rule = B.DECLARED["static_reference"]
    assert rule["from_window"] == 22 and rule["folds"] == B.REAL
    assert "static_reference.block_windows" in B.DECLARED["placeholders"]
    assert (rule["block_windows"], rule["min_blocks_per_half"]) == (5, 2)
    assert rule["arms"] == ["default", "scaled_default", "confstream", "frozen_prefix"]
    real, pre = steps["static reference on blocks"], steps["preflight static reference on blocks"]
    assert real["args"] == ["reference", "--out-dir", f"{B.OUT}/full_v2"] and real["blocking"] is False
    assert pre.get("blocking", True) is True and "--exploratory" in pre["args"]
    assert pre["args"][pre["args"].index("--from-window") + 1] == "5"           # the miniature's region: 3 + 2
    assert names.index("preflight full_v2 oracle") < names.index(pre["name"]) < names.index("full_v2 runs")
    assert names.index("full_v2 oracle") < names.index(real["name"])
    on_disk = json.loads((DIR / B.DECLARED_FILE).read_text(encoding="utf-8"))
    assert on_disk["static_reference"] == rule


def test_the_plan_reads_each_variant_dir_beside_full_v2():
    plan = B.plan()
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    for name in B.VARIANT_CAMPAIGNS:
        s = steps[f"{name} beside full_v2"]
        assert s["args"] == ["variant", "--base", f"{B.OUT}/full_v2", "--variant", f"{B.OUT}/{name}",
                             "--differs-in", "pins", "--strict"] and s["blocking"] is False
        assert names.index(f"{name} runs") < names.index(s["name"])
    for name in B.VARIANT_CAMPAIGNS:                    # the reader runs on the miniature of each, blocking
        pv = steps[f"preflight {name} beside full_v2"]
        assert pv.get("blocking", True) is True and pv["phase"] == "prelock"
        assert pv["args"][:5] == ["variant", "--base", f"{B.OUT}/_preflight/full_v2", "--variant",
                                  f"{B.OUT}/_preflight/{name}"]
        assert names.index(f"preflight {name} runs") < names.index(pv["name"]) < names.index("full_v2 runs")
        assert names.index("preflight full_v2 oracle") < names.index(pv["name"])
    assert set(B.VARIANT_CAMPAIGNS) <= set(B.campaigns())


def test_the_plans_declared_readings_refuse_a_dir_made_before_the_declaration():
    steps = {s["name"]: s for s in B.plan()["steps"]}
    for args in (B.CONTRAST_ARGS, B.EQUIVALENCE_ARGS, B.HELDOUT_CHOICE_ARGS):
        assert args[-1] == "--require-declared"
    for name in ("preflight equivalence", "preflight held-out choice", "preflight e3 contrasts", "full_v2 equivalence",
                 "full_v2 held-out choice", "full_v2 contrasts", "e3 contrasts"):
        assert "--require-declared" in steps[name]["args"], name


def test_every_step_has_a_phase_and_the_plan_names_its_declared_analysis():
    plan = B.plan()
    assert plan["declared"] == f"conf_pipeline/campaigns/{B.DECLARED_FILE}"
    assert {s["phase"] for s in plan["steps"]} == {"prelock", "run"}
    prelock = [s["name"] for s in plan["steps"] if s["phase"] == "prelock"]
    assert all(n.startswith(("preflight ", "label reach", "repeat ")) for n in prelock)
    assert not [s["name"] for s in plan["steps"] if s["phase"] == "run" and s["name"].startswith(B.PRELOCK_STEPS)]
    names = [s["name"] for s in plan["steps"]]
    assert max(names.index(n) for n in prelock) < names.index("full_v2 runs")          # the prelock phase comes first
    reach = next(s for s in plan["steps"] if s["name"] == "label reach of the real streams")
    assert reach["args"][-1] == "--fresh-on-code-change"
    assert runall.undecided(runall.load_plan(DIR / "v2_all.json")) == B.DECLARED["placeholders"]


def test_the_declared_reading_is_preflighted_on_every_campaign_a_family_names(monkeypatch):
    assert B.FAMILY_CAMPAIGNS == ("e3_mechanism_v2",) and B.primary_preflight_name("e3_mechanism_v2") == "preflight primary contrasts"
    monkeypatch.setattr(B, "FAMILY_CAMPAIGNS", ("e3_mechanism_v2", "full_v2"))
    assert B.primary_preflight_name("full_v2") == "preflight primary contrasts (full_v2)"
    steps = {s["name"]: s for s in B.plan()["steps"]}
    for campaign in ("e3_mechanism_v2", "full_v2"):
        pre = steps[f"preflight primary contrasts ({campaign})"]
        assert pre["args"] == ["primary", "--out-dir", f"{B.OUT}/_preflight/{campaign}"] and pre["phase"] == "prelock"
        assert steps[f"primary contrasts ({campaign})"]["phase"] == "run"


def test_the_preflight_reaches_the_block_interval_every_variant_miniature_and_the_declared_reference_path():
    plan = B.plan()
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    e3 = steps["preflight e3_mechanism_v2 runs"]["override"]
    assert e3["folds"] == ["covtype", "scale_drift", "k_drift"]                  # three source blocks
    assert len({C.source_block(f) for f in e3["folds"]}) == 3
    assert steps["preflight full_v2 runs"]["override"]["folds"] == ["covtype", "covtype_raw", "scale_drift", "scale_drift_std"]
    declared = steps["preflight static reference (declared path)"]
    assert declared["args"] == ["reference", "--out-dir", f"{B.OUT}/_preflight/full_v2"]     # as the real step runs it
    assert declared.get("blocking", True) is True and declared["phase"] == "prelock"
    assert names.index("preflight static reference on blocks") + 1 == names.index(declared["name"])
    assert steps["static reference on blocks"]["args"][0] == declared["args"][0]
    assert not hasattr(B, "VARIANT_PREFLIGHT")


def test_the_placeholders_name_the_values_still_to_decide_not_the_keys_that_hold_them():
    names = B.DECLARED["placeholders"]
    assert {"headroom.gap", "headroom.ceiling", "headroom.split", "static_reference.block_windows",
            "static_reference.min_blocks_per_half"} <= set(names)
    assert not {"headroom", "static_reference", "headroom.anchor", "headroom.metric", "static_reference.from_window",
                "static_reference.folds", "static_reference.arms"} & set(names)
    assert json.loads((DIR / B.DECLARED_FILE).read_text(encoding="utf-8"))["placeholders"] == names


def test_the_prelock_steps_come_first_and_no_run_stage_writes_under_a_prelock_dir():
    plan = json.loads((DIR / "v2_all.json").read_text(encoding="utf-8"))
    assert [s["phase"] for s in plan["steps"]] == ["prelock"] * 26 + ["run"] * 47      # counted here, not derived

    def out_dir(step):
        cfg = runall.merge(json.loads((C.REPO_ROOT / step["campaign"]).read_text(encoding="utf-8")),
                           step.get("override") or {})
        return (C.REPO_ROOT / cfg["out_dir"]).resolve()

    pre = {out_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] == "prelock"}
    run = {out_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] == "run"}
    assert (len(pre), len(run)) == (12, 16)
    # a stale prelock dir is renamed: nothing of the run phase may sit in it or under it
    assert not [(str(p), str(r)) for p in pre for r in run if r == p or p in r.parents]
