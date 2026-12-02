"""The v2 campaign files: what build_v2 writes, loadable, with the seeds and streams the spec states."""
import contextlib
import io
import json
from pathlib import Path

import pytest

from benchmark.tuning import inherit as IH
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
    # the headroom probe reads one realisation of every generated stream, the one set aside for choosing
    assert cfg["protocol"]["runtime_gate"] is False and cfg["protocol"]["data_seed"] == (
        C.SELECTION_DATA_SEED if name == "headroom_probe_v2" else "per_run")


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
    """The (20, 10) budget is not run: its jobs are e3_mechanism_v2's on every arm a budget runs (the file's three
    everywhere, the two kept sets at the budgets that run them), under the same protocol. Should either campaign
    change, this fails before the reading pairs runs that differ."""
    e3 = K.load_config(DIR / "e3_mechanism_v2.json")
    steps = {s["name"]: s for s in runall.load_plan(DIR / "v2_all.json")["steps"]}
    for tag in (B.RUN_BUDGETS[0], *B.KEPT_SET_BUDGETS):
        stage = runall.merge(K.load_config(DIR / "budgets_v2.json"), steps[f"budgets_v2 {tag}"]["override"])
        base = runall.merge(stage, {"protocol": dict(V.EC_GRID[B.BASE_BUDGET])})
        assert base["protocol"] == e3["protocol"], tag
        assert set(base["arms"]) <= set(RV.BUDGET_ARMS) <= set(e3["arms"]), tag
        sub = {**e3, "arms": [a for a in e3["arms"] if a in base["arms"]]}
        assert _inventory(base) == _inventory(sub), tag
    assert len(base["arms"]) == len(RV.BUDGET_ARMS) == 5                    # the last one: a budget of five arms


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
    assert plan["steps"][2:2 + len(pre)] == pre                 # after the two prechecks
    # the preflight also runs the declared readings once on a miniature (module steps, blocking by default)
    assert [s["name"] for s in pre if "campaign" not in s] == [
        "preflight equivalence", "preflight held-out choice", "preflight static reference on blocks",
        "preflight static reference (declared path)", "preflight challenger timing audit",
        "preflight partition identity", "preflight primary contrasts", "preflight e3 contrasts",
        "preflight e3 prefix identity", "preflight e3 diversity", "preflight fixed-scaler contrasts",
        "preflight fixed-scaler prefix identity", "preflight fixed-scaler diversity", "preflight e8 contrasts",
        "preflight same-identity variants beside e3_mechanism_v2", "preflight factor effects",
        "preflight e8 prefix identity", "preflight e8 diversity", "preflight quality against cost",
        "preflight kept sets at their own budget", "preflight fidelity_v2_birch_global5 beside full_v2",
        "preflight fidelity_v2_birch_global20 beside full_v2",
        "preflight fidelity_v2_hpstream_init2000 beside full_v2", "preflight lam_v2 beside e8_factorial",
        "preflight lam_v2 factor effects", "preflight lam_real_v2 beside e3_mechanism_v2",
        "preflight inherit_v2 beside e3_mechanism_v2", "preflight inherit_v2 inheritance"]
    assert all(s.get("blocking", True) is True for s in pre if "campaign" not in s)
    pre = [s for s in pre if "campaign" in s]
    assert all(s["require_ok"] for s in pre)
    assert {s["name"].split()[1] for s in pre} == set(B.campaigns()) - {"full_v2_repeat", "timeout_probe_v2",
                                                                       "headroom_probe_v2"}
    assert [s["stage"] for s in pre if " full_v2 " in s["name"]] == ["runs", "sweep", "oracle"]
    for s in pre:
        cfg = K.load_config(runall.step_config(plan, s))
        assert cfg["out_dir"].startswith("conf_pipeline/out/_preflight/") and cfg["protocol"]["n_samples"] == 3000


def test_the_birch_global_phase_is_compared_on_the_default_arm_only():
    for n in ("fidelity_v2_birch_global5", "fidelity_v2_birch_global20"):
        assert K.load_config(DIR / f"{n}.json")["arms"] == ["default"]


def test_the_plan_ends_with_the_release_and_each_report_follows_the_campaign_it_reads():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    assert names[-1] == "release" and plan["steps"][-1]["module"] == "conf_pipeline.release"
    for n, stage in (("full_v2 report", "full_v2 oracle"), ("full_v2 robustness", "full_v2 oracle"),
                     ("full_v2 held-out choice", "full_v2 oracle"), ("quality against cost", "budgets_v2 ec20_2")):
        assert names.index(stage) < names.index(n) < names.index("release")
    budgets = next(s for s in plan["steps"] if s["name"] == "quality against cost")["args"]
    assert sum(a.startswith("ec") and "=" in a for a in budgets) == 6


def test_the_plan_reads_recovery_and_prefix_identity():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    assert steps["full_v2 recovery"]["args"][:1] == ["recovery"]
    assert steps["e3 prefix identity"]["args"] == ["prefix-identity", "--out-dir", "conf_pipeline/out/e3_mechanism_v2",
                                                   "--strict"]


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
    assert len(plan["steps"]) == 119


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
    assert set(steps) == {"preflight e3 contrasts", "preflight e8 contrasts", "preflight fixed-scaler contrasts",
                          "full_v2 contrasts", "e3 contrasts", "e8 contrasts", "fixed-scaler contrasts"}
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


def test_only_the_miniatures_the_contrast_report_reads_and_the_two_lam_variants_beside_them_run_two_tuner_seeds():
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 119
    seeds = {}
    for s in plan["steps"]:
        if s["name"].startswith("preflight ") and "campaign" in s:
            cfg = K.load_config(runall.step_config(plan, s))
            seeds[s["name"]] = {tuple(g["tuner_seeds"]) for g in cfg["groups"]}
    # the three campaigns of CONTRAST_CAMPAIGNS (full_v2_prefix among them), and lam_v2's miniature, which runs the
    # seeds of e8_factorial's, and lam_real_v2's and inherit_v2's, which run those of e3_mechanism_v2's, beside which
    # each is read
    two = {"preflight e3_mechanism_v2 runs", "preflight e8_factorial runs", "preflight full_v2_prefix runs",
           "preflight lam_v2 runs", "preflight lam_real_v2 runs", "preflight inherit_v2 runs"}
    assert all(seeds[k] == {(101, 102)} for k in two), seeds
    assert all(v == {(101,)} for k, v in seeds.items() if k not in two), seeds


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


def test_the_plan_reads_each_variant_dir_beside_its_base():
    plan = B.plan()
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    assert B.VARIANT_CAMPAIGNS == {**dict.fromkeys(("fidelity_v2_birch_global5", "fidelity_v2_birch_global20",
                                                    "fidelity_v2_hpstream_init2000"), ("full_v2", "pins")),
                                   "lam_v2": ("e8_factorial", "lam"), "lam_real_v2": ("e3_mechanism_v2", "lam"),
                                   "inherit_v2": ("e3_mechanism_v2", "child_init")}
    assert B.VARIANT_GAINS == ("inherit_v2",)
    for name, (base, setting) in B.VARIANT_CAMPAIGNS.items():
        s = steps[f"{name} beside {base}"]
        gains = ["--gains"] if name in B.VARIANT_GAINS else []
        assert s["args"] == ["variant", "--base", f"{B.OUT}/{base}", "--variant", f"{B.OUT}/{name}",
                             "--differs-in", setting, *gains, "--strict"] and s["blocking"] is False
        assert names.index(f"{name} runs") < names.index(s["name"])
    for name, (base, _) in B.VARIANT_CAMPAIGNS.items():  # the reader runs on the miniature of each, blocking
        pv = steps[f"preflight {name} beside {base}"]
        assert pv.get("blocking", True) is True and pv["phase"] == "prelock"
        assert pv["args"][:5] == ["variant", "--base", f"{B.OUT}/_preflight/{base}", "--variant",
                                  f"{B.OUT}/_preflight/{name}"]
        assert names.index(f"preflight {name} runs") < names.index(pv["name"]) < names.index("full_v2 runs")
        # after the last stage of its base's miniature (full_v2's oracle, e8_factorial's runs, e3_mechanism_v2's runs)
        last = max(i for i, t in enumerate(plan["steps"]) if t.get("config_name") == f"preflight_{base}")
        assert last < names.index(pv["name"])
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
    assert {s["phase"] for s in plan["steps"]} == {"prelock", "probe", "run"}
    prelock = [s["name"] for s in plan["steps"] if s["phase"] == "prelock"]
    assert all(n.startswith(("precheck ", "preflight ", "label reach", "repeat ")) for n in prelock)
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
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 50 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 65)

    def out_dir(step):
        cfg = runall.merge(json.loads((C.REPO_ROOT / step["campaign"]).read_text(encoding="utf-8")),
                           step.get("override") or {})
        return (C.REPO_ROOT / cfg["out_dir"]).resolve()

    pre = {out_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] == "prelock"}
    run = {out_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] == "run"}
    assert (len(pre), len(run)) == (15, 19)
    # a stale prelock dir is renamed: nothing of the run phase may sit in it or under it
    assert not [(str(p), str(r)) for p in pre for r in run if r == p or p in r.parents]


def test_every_v2_campaign_closes_two_conditions_and_the_timeout_exactly_when_it_was_measured():
    measured = B.TIMEOUT_MEASUREMENT is not None
    assert ("timeout_measured" in B.closed_conditions()) == measured
    for name in B.campaigns():
        ms = K.measurement_status(K.load_config(DIR / f"{name}.json"))
        # the timeout probe runs under a limit of its own, not under the measured timeout: it closes the condition
        # by decision, measured or not (a probe's status is not read for the paper)
        probe = name == "timeout_probe_v2"
        closed = measured or probe
        assert {c: (v["status"], v.get("by")) for c, v in ms["conditions"].items()} == {
            "two_machines": ("closed", "decision"), "real_stream_smoke": ("closed", "evidence"),
            "timeout_measured": ("closed", "decision") if probe else ("closed", "evidence") if measured
            else ("open", None)}, name
        # no algorithm of a v2 campaign has an open issue: while the timeout is a projection, it alone keeps
        # the campaign not eligible
        assert ms["reasons"] == ([] if closed else [K.OPEN_CONDITIONS["timeout_measured"]]), name
        assert ms["paper_confirmation"] == (
            "eligible on the known measurement issues" if closed else "not eligible"), name


def test_a_filled_timeout_measurement_closes_the_third_condition_only_if_it_gives_the_timeout(monkeypatch):
    probe = "conf_pipeline/out/timeout_probe_v2"
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    # 3 x 57 000 s = 47.5 h, rounded up to 48 h
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": probe, "longest_s": 57000, "factor": 3})
    closed = B.closed_conditions()
    assert list(closed) == list(K.OPEN_CONDITIONS) and closed["timeout_measured"]["by"] == "evidence"
    assert probe in closed["timeout_measured"]["note"] and "57000 s" in closed["timeout_measured"]["note"]
    cfg = B.campaigns()["e3_mechanism_v2"]
    K.check_config(cfg)
    assert K.measurement_status(cfg)["paper_confirmation"] == "eligible on the known measurement issues"
    # a measurement that does not give OPERATIONAL's timeout would make the note false; the refusal names the
    # value the rule gives (3 x 50 000 s = 41.7 h, rounded up to 42 h)
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": probe, "longest_s": 50000, "factor": 3})
    with pytest.raises(SystemExit, match=r"set OPERATIONAL\['timeout_s'\] to 151200"):
        B.closed_conditions()


def test_the_smoke_that_closes_real_stream_smoke_is_in_the_plan_as_its_note_says():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    note = B.closed_conditions()["real_stream_smoke"]["note"]
    rep = K.load_config(DIR / "full_v2_repeat.json")
    smoke = rep["protocol"]
    # the protocol's h, E and C (the condition's words) and the cap, as the note states them
    assert (smoke["h"], smoke["e_size"], smoke["e_test"]) == (C.H, C.E_SIZE, C.E_TEST)
    cap = f"{smoke['n_samples']:,}".replace(",", " ")
    assert f"h {smoke['h']}, E {smoke['e_size']}, C {smoke['e_test']}, {cap} observations" in note
    assert "(windows, member logs, shadow logs, lifecycle)" in note and smoke["shadow_size"] > 0
    for name in ("repeat sample a", "repeat sample b", "repeat check"):
        assert f"'{name}'" in note and steps[name]["phase"] == "prelock", name
    check = steps["repeat check"]
    assert check.get("blocking", True) is True and {"--strict", "--require-members"} <= set(check["args"])
    # the job count, algorithms, streams and arms the note names are those of the sample's inventory
    names = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
    algos = [a for g in rep["groups"] for a in g["algos"]]
    (real,) = [f for f in rep["folds"] if f in C.REAL_FOLDS_V2]
    for side in ("a", "b"):
        cfg = K.load_config(runall.step_config(plan, steps[f"repeat sample {side}"]))
        with contextlib.redirect_stdout(io.StringIO()):
            inv = K.inventory(cfg, Path(cfg["out_dir"]))
        assert inv["n_skipped"] == 0 and cfg["protocol"] == smoke
        seen = {k: {j[k] for j in inv["jobs"]} for k in ("algo", "fold", "arm")}
        assert seen == {"algo": set(algos), "fold": set(rep["folds"]), "arm": set(rep["arms"])}
        assert (f"each run {inv['n_runnable']} jobs: the algorithms {names(algos)} on the streams "
                f"{names(rep['folds'])} ({real} is real) under the arms {names(rep['arms'])}, with full_v2's "
                "protocol in every key but the cap") in note
        assert check["args"][check["args"].index(f"--{side}") + 1] == cfg["out_dir"]


def test_no_v2_campaign_and_no_run_phase_step_sets_another_h_or_a_larger_e_or_c_than_the_protocol():
    """No v2 campaign file and no campaign step of the run phase (the budgets and the freeze points included)
    sets another h than the protocol's, or an e_size or an e_test above the protocol's."""
    plan = runall.load_plan(DIR / "v2_all.json")
    cfgs = {name: K.load_config(DIR / f"{name}.json") for name in B.campaigns()}
    cfgs.update({s["name"]: K.load_config(runall.step_config(plan, s)) for s in plan["steps"]
                 if "campaign" in s and s["phase"] == "run"})
    assert {"budgets_v2 ec5_2", "budgets_v2 ec20_2", "freeze_v2 k60", "full_v2 oracle"} <= set(cfgs)
    for name, cfg in cfgs.items():
        p = cfg["protocol"]
        assert p["h"] == C.H and p["e_size"] <= C.E_SIZE and p["e_test"] <= C.E_TEST, name


def test_the_repeat_sample_runs_full_v2s_protocol_in_every_key_but_the_cap():
    full = K.load_config(DIR / "full_v2.json")["protocol"]
    rep = K.load_config(DIR / "full_v2_repeat.json")
    assert sorted(full) == sorted(rep["protocol"])
    assert [k for k in full if full[k] != rep["protocol"][k]] == ["n_samples"]
    assert (full["n_samples"], rep["protocol"]["n_samples"]) == (C.N_SAMPLES_CAP, 30000)
    argv = K.run_argv(rep, rep["groups"][0], Path("x"), 1)
    assert argv[argv.index("--shadow-size") + 1] == "10" and "--snapshot-eval" in argv


def test_e8_runs_the_mechanism_branches_on_ten_streams_that_see_each_kind_of_change_once_early_and_once_late():
    from collections import Counter

    cfg = K.load_config(DIR / "e8_factorial.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    mech = B.e8_mechanism_folds()
    assert mech == ["fd_abrupt_location_overlap_early", "fd_abrupt_location_imbalance_late",
                    "fd_abrupt_scale_overlap_late", "fd_abrupt_scale_imbalance_early",
                    "fd_abrupt_density_overlap_early", "fd_abrupt_density_imbalance_late",
                    "fd_abrupt_count_overlap_late", "fd_abrupt_count_imbalance_early",
                    "fd_stationary_overlap", "fd_stationary_imbalance"]
    drift = [RV.design_of(f) for f in mech[:8]]
    assert {d["type"] for d in drift} == {"abrupt"} and {d["difficulty"] for d in drift} == {"overlap", "imbalance"}
    timings = {}
    for d in drift:
        timings.setdefault(d["mechanism"], Counter())[d["timing"]] += 1
    assert timings == {m: Counter(early=1, late=1) for m in ("location", "scale", "density", "count")}
    assert [RV.design_of(f) for f in mech[8:]] == [None, None]
    # why this pair (the builder's comment): under overlap and noise each mechanism would be seen at one timing only
    half = [d for d in map(RV.design_of, B.e8_folds()) if d is not None and d["type"] == "abrupt"]
    timing = lambda diff: {d["mechanism"]: d["timing"] for d in half if d["difficulty"] == diff}  # noqa: E731
    assert timing("overlap") == timing("noise") != timing("imbalance")
    assert cfg["arms"] == [*B.E8_BASE_ARMS, *B.E8_BRANCH_ARMS] == [
        "default", "confstream", "frozen_prefix", "frozen_ensemble", "portfolio_renewal", "clone_after_prefix",
        "random_after_prefix"]
    assert B.E8_BRANCH_ARMS == list(C.BRANCH_ARMS) and set(B.E8_BRANCH_ARMS) <= set(B.E3_ARMS)
    groups = {g["name"]: g for g in cfg["groups"]}
    assert groups["other_streams_three_arms"]["arms"] == B.E8_BASE_ARMS
    assert "arms" not in groups["mechanism_streams_seven_arms"] and groups["mechanism_streams_seven_arms"]["folds"] == mech
    arms = {}
    for j in inv["jobs"]:
        arms.setdefault(j["fold"], set()).add(j["arm"])
    assert len(arms) == len(B.e8_folds()) == 56
    assert {f for f, a in arms.items() if a == set(cfg["arms"])} == set(mech)
    assert {f for f, a in arms.items() if a == set(B.E8_BASE_ARMS)} == set(B.e8_folds()) - set(mech)
    assert (inv["n_runnable"], inv["n_skipped"]) == (18720, 0)
    assert inv["by_group"] == {"other_streams_three_arms": 46 * 3 * 90, "mechanism_streams_seven_arms": 10 * 7 * 90}
    # nine algorithms x ten realisations on every stream and arm a group runs
    cells = Counter((j["fold"], j["arm"]) for j in inv["jobs"])
    assert set(cells.values()) == {90}


def test_e3_runs_frozen_reinit_beside_frozen_prefix_on_every_algorithm_stream_and_seed():
    from conf_pipeline import report

    cfg = K.load_config(DIR / "e3_mechanism_v2.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert cfg["arms"][cfg["arms"].index("frozen_prefix") + 1] == "frozen_reinit" and cfg["arms"] == B.E3_ARMS
    assert (inv["n_runnable"], inv["by_arm"]["frozen_reinit"]) == (9720, 1215)
    cells = lambda arm: {(j["algo"], j["fold"], j["seed"]) for j in inv["jobs"] if j["arm"] == arm}  # noqa: E731
    assert inv["by_arm"]["clone_after_prefix"] == 1215 and cells("clone_after_prefix") == cells("confstream")
    assert cells("frozen_reinit") == cells("frozen_prefix") == cells("confstream")
    assert len(cells("frozen_reinit")) == 9 * (13 * 5 + 7 * 10)
    # the contrast report reads it against the frozen single model and against the online arm
    pairs = {(a, b) for a, b, _ in report.CONTRASTS}
    assert {("frozen_reinit", "frozen_prefix"), ("confstream", "frozen_reinit")} <= pairs


def test_the_e8_contrasts_read_the_mechanism_streams_and_their_trial_a_miniature_in_the_campaigns_layout():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    at = names.index("e8_factorial runs")
    assert names[at + 1:at + 5] == ["e8 prefix identity", "factor effects",   # the readings of the factorial
                                    "same-identity variants beside e3_mechanism_v2", "e8 contrasts"]
    mech = B.e8_mechanism_folds()
    # the ten streams on which every arm ran: the anchor and the branch contrasts stand on the same cells
    assert steps["e8 contrasts"] == {"name": "e8 contrasts", "module": "conf_pipeline.report", "blocking": False,
                                     "args": ["--out-dir", f"{B.OUT}/e8_factorial", "--folds", ",".join(mech),
                                              *B.CONTRAST_ARGS],
                                     "reads": [f"{B.OUT}/e8_factorial"], "phase": "run"}
    assert names.index("preflight e8 contrasts") == names.index("preflight e8_factorial runs") + 1
    cfg = K.load_config(runall.step_config(plan, steps["preflight e8_factorial runs"]))
    held = [f for f in mech if f in cfg["folds"]]
    # blocking: no "blocking" key, as every preflight command; the mechanism streams the miniature holds
    assert steps["preflight e8 contrasts"] == {
        "name": "preflight e8 contrasts", "module": "conf_pipeline.report",
        "args": ["--out-dir", f"{B.OUT}/_preflight/e8_factorial", "--folds", ",".join(held), *B.CONTRAST_ARGS],
        "reads": [f"{B.OUT}/_preflight/e8_factorial"], "phase": "prelock"}
    # two drift streams and the control of the first one's difficulty, with every arm: three source blocks, so that
    # the interval over blocks is computed; and two streams of the group that runs the base arms alone (its first,
    # and a same-identity variant)
    assert held == cfg["folds"][:3] == [*mech[:2], f"fd_stationary_{RV.design_of(mech[0])['difficulty']}"]
    assert len({C.source_block(f) for f in held}) == 3
    own = next(g for g in K.load_config(DIR / "e8_factorial.json")["groups"] if "arms" in g)
    assert cfg["folds"][3:4] == own["folds"][:1] and cfg["folds"][3] not in mech
    groups = {g["name"]: g for g in cfg["groups"]}
    assert set(groups) == {"preflight_every_arm", "preflight_own_arms"}
    # in the campaign's order: the group with arms of its own first, so that the other one adds arms to a run
    # manifest that already exists, as the campaign's second group does
    e8_order = ["arms" in g for g in K.load_config(DIR / "e8_factorial.json")["groups"]]
    assert ["arms" in g for g in cfg["groups"]] == e8_order == [True, False]
    assert groups["preflight_every_arm"]["folds"] == held and "arms" not in groups["preflight_every_arm"]
    assert groups["preflight_own_arms"]["folds"] == cfg["folds"][3:]
    assert groups["preflight_own_arms"]["arms"] == own["arms"] == B.E8_BASE_ARMS
    # two halves for the declared split, in both groups
    assert all(g["tuner_seeds"] == B.PREFLIGHT_SEEDS_SPLIT == [101, 102] for g in cfg["groups"])
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert {(j["fold"], j["arm"]) for j in inv["jobs"]} == (
        {(f, a) for f in held for a in cfg["arms"]} | {(f, a) for f in cfg["folds"][3:] for a in B.E8_BASE_ARMS})
    assert len(cfg["arms"]) == 7 and inv["n_runnable"] == 9 * 2 * (3 * 7 + 2 * 3) == 486


def _copy_of_the_campaign_files(tmp_path, monkeypatch):
    """A copy of the generated files in ``tmp_path``, which the builder then reads as its own dir."""
    for name in B.files():
        (tmp_path / name).write_bytes((DIR / name).read_bytes())
    monkeypatch.setattr(B, "HERE", tmp_path)
    if B.TIMEOUT_MEASUREMENT is not None:
        # the dir a filled measurement names, as --check reads it, under a root of the test's own
        monkeypatch.setattr(B, "ROOT", tmp_path / "root")
        _measured_dir(B.TIMEOUT_MEASUREMENT)


def test_the_check_of_the_campaign_files_passes_on_what_the_generator_writes_and_writes_nothing(
        tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert B.main(["--check"]) == 0
    assert capsys.readouterr().out == f"the {len(B.files())} files in {tmp_path} are what the generator writes\n"
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


def test_the_check_names_a_campaign_file_that_differs_or_is_missing_and_exits_1(tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    changed = tmp_path / "e8_factorial.json"
    changed.write_text(changed.read_text(encoding="utf-8").replace('"default"', '"scaled_default"', 1),
                       encoding="utf-8")
    assert B.main(["--check"]) == 1
    n, fix = len(B.files()), "run python -m conf_pipeline.campaigns.build_v2"
    assert capsys.readouterr().out.splitlines() == [
        f"differs: {changed}", f"1 of the {n} files in {tmp_path} is not what the generator writes: {fix}"]
    assert changed.read_text(encoding="utf-8") != B.files()["e8_factorial.json"]           # it wrote nothing
    (tmp_path / B.DECLARED_FILE).unlink()
    assert B.main(["--check"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert f"missing: {tmp_path / B.DECLARED_FILE}" in out
    assert out[-1] == f"2 of the {n} files in {tmp_path} are not what the generator writes: {fix}"
    assert not (tmp_path / B.DECLARED_FILE).exists()


def test_the_check_finds_a_decision_edited_in_the_builder_and_not_regenerated(tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    # a value no guard of the builder reads: the timeout would be refused by closed_conditions once
    # TIMEOUT_MEASUREMENT is filled in, and the test must hold before and after
    monkeypatch.setitem(B.OPERATIONAL, "workers", B.OPERATIONAL["workers"] + 1)
    assert B.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert f"differs: {tmp_path / 'full_v2.json'}" in out and B.DECLARED_FILE not in out


def test_the_check_of_the_campaign_files_runs_through_its_command_line():
    import os
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, "-m", "conf_pipeline.campaigns.build_v2", "--check"], capture_output=True,
                          text=True, cwd=str(C.REPO_ROOT), env={**os.environ, "PYTHONHASHSEED": "0"})
    m = B.TIMEOUT_MEASUREMENT
    if m is not None and not (B.ROOT / m["from"] / "campaign" / "manifest.json").is_file():
        # a tree that does not hold the measured dir (a clone, a copy): the check names it; where the dir is, it
        # must match, below
        assert proc.returncode == 1 and f"TIMEOUT_MEASUREMENT names {m['from']}, which has no campaign" in proc.stdout
        return
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout == f"the {len(B.files())} files in {B.HERE} are what the generator writes\n"


def test_the_plan_opens_with_the_check_of_the_campaign_files_and_of_the_real_streams():
    from conf_pipeline import data_check as DC

    plan = runall.load_plan(DIR / "v2_all.json")
    first, second = plan["steps"][:2]
    # blocking (no "blocking" key, as every prelock command), of the prelock phase, and run at every execution
    assert first == {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2",
                     "args": ["--check"], "reads": [], "always": True, "phase": "prelock"}
    assert second["name"] == "precheck data of the real streams" and second["module"] == "conf_pipeline.data_check"
    assert "blocking" not in second and second["phase"] == "prelock" and "precheck " in B.PRELOCK_STEPS
    args = DC.build_parser().parse_args(second["args"])
    assert args.folds == list(C.REAL_FOLDS_V2) == B.REAL
    assert (args.n_samples, args.h) == (B.PROTOCOL["n_samples"], B.PROTOCOL["h"]) == (C.N_SAMPLES_CAP, C.H)
    assert args.expect == {f: B.STREAM_WINDOWS[f] for f in B.REAL}
    assert args.out == Path(plan["state_dir"]) / "data_check.json"


def test_the_two_readings_of_the_main_run_are_tried_on_full_v2s_miniature_with_the_real_steps_arguments():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    full, mini = f"{B.OUT}/full_v2", f"{B.OUT}/_preflight/full_v2"
    for pre, real in (("preflight challenger timing audit", "challenger timing audit"),
                      ("preflight partition identity", "partition identity on the run")):
        p, r = steps[pre], steps[real]
        assert "blocking" not in p and p["phase"] == "prelock" and p["module"] == r["module"]
        assert p["args"] == [mini if a == full else a for a in r["args"]] and mini in p["args"]
        assert names.index("preflight full_v2 oracle") < names.index(pre) < names.index("full_v2 runs")
    # the real timing audit stops the plan; the identity reading has no pass criterion and does not
    assert "blocking" not in steps["challenger timing audit"] and "--strict" in steps["challenger timing audit"]["args"]
    assert steps["partition identity on the run"]["blocking"] is False
    # what both read is what the miniature writes: snapshot readings, member logs, and the arms the audit checks
    cfg = K.load_config(runall.step_config(plan, steps["preflight full_v2 runs"]))
    assert cfg["out_dir"] == mini and {"confstream", "frozen_prefix"} <= set(cfg["arms"])
    argv = K.run_argv(cfg, cfg["groups"][0], Path(mini), 1)
    assert {"--snapshot-eval", "--log-members"} <= set(argv)


def test_every_miniature_job_has_an_hour():
    plan = runall.load_plan(DIR / "v2_all.json")
    minis = [s for s in plan["steps"] if s["name"].startswith("preflight ") and "campaign" in s]
    assert {"preflight fidelity_v2_birch_global5 runs", "preflight fidelity_v2_birch_global20 runs"} <= {
        s["name"] for s in minis}
    for s in minis:
        cfg = K.load_config(runall.step_config(plan, s))
        argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
        assert cfg["operational"]["timeout_s"] == 3600 and argv[argv.index("--timeout") + 1] == "3600", s["name"]


# --- the two probes: measurements for decisions of the author's, run once before the lock (plan 4b) ------------

def test_the_timeout_probe_runs_every_algorithm_on_kdd99_under_full_v2s_protocol_on_the_two_longest_arms():
    cfg = K.load_config(DIR / "timeout_probe_v2.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert (inv["n_runnable"], inv["n_skipped"]) == (18, 0)
    assert {(j["fold"], j["seed"]) for j in inv["jobs"]} == {("kdd99", 101)}
    assert {j["algo"] for j in inv["jobs"]} == set(B.ALGOS) and len(B.ALGOS) == 9
    assert inv["by_arm"] == {"confstream": 9, "frozen_prefix_matched": 9}
    assert cfg["protocol"] == K.load_config(DIR / "full_v2.json")["protocol"]           # shadows, snapshots, the cap
    argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
    assert argv[argv.index("--shadow-size") + 1] == "10" and "--snapshot-eval" in argv
    # the matched arm's ensemble before the freeze on kdd99's 99 scored windows: the largest any arm builds
    p = B.PROTOCOL
    sizes = C.matched_sizes(B.STREAM_WINDOWS["kdd99"], p["freeze_after_window"], p["e_size"], p["e_test"])
    assert sizes[:2] == (98, 49)
    assert "98 members and 49 challengers" in cfg["description"] and "once before the lock" in cfg["description"]
    assert cfg["out_dir"] == f"{B.OUT}/timeout_probe_v2"


def test_the_timeout_probe_runs_under_a_week_of_its_own_and_every_other_campaign_under_the_operational_timeout(
        monkeypatch):
    cfg = K.load_config(DIR / "timeout_probe_v2.json")
    assert cfg["operational"]["timeout_s"] == B.TIMEOUT_PROBE_LIMIT_S == 604800 != B.OPERATIONAL["timeout_s"]
    source = cfg["operational"]["timeout_source"]
    assert "one week" in source and "lower bound" in source and "would not finish in a week" in source
    assert {k: v for k, v in cfg["operational"].items() if k not in ("timeout_s", "timeout_source")} == {
        k: v for k, v in B.OPERATIONAL.items() if k not in ("timeout_s", "timeout_source")}
    argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
    assert argv[argv.index("--timeout") + 1] == "604800"                 # the limit its jobs are run under
    for name in B.campaigns():
        if name != "timeout_probe_v2":
            assert K.load_config(DIR / f"{name}.json")["operational"] == B.OPERATIONAL, name
    # once the timeout is measured, every campaign closes timeout_measured by evidence but the probe, whose timeout_s
    # is not the measured one and which closes it by decision; the guard compares the measurement with OPERATIONAL
    # and is not tripped by the probe's limit. A factor of the test's own (3 x 57 000 s = 48 h), whatever
    # TIMEOUT_FACTOR the author sets
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000,
                                                   "factor": 3})
    camps = B.campaigns()
    for name, c in camps.items():
        K.check_config(c)
        closed = K.measurement_status(c)["conditions"]["timeout_measured"]
        assert (closed["status"], closed["by"]) == ("closed", "decision" if name == "timeout_probe_v2" else "evidence")
    assert camps["timeout_probe_v2"]["operational"]["timeout_s"] == 604800
    assert camps["e3_mechanism_v2"]["operational"]["timeout_s"] == 172800


def test_the_headroom_probe_reads_the_realisation_set_aside_for_choosing_of_what_the_contrasts_read():
    from conf_pipeline import run as R

    cfg = K.load_config(DIR / "headroom_probe_v2.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert (inv["n_runnable"], inv["n_skipped"]) == (544, 0)            # 17 streams x 2 arms x 8 x 2 tuner seeds
    assert cfg["folds"] == [*C.SYNTH_FOLDS, *B.e8_mechanism_folds()] and len(cfg["folds"]) == 17
    assert cfg["arms"] == B.DECLARED["headroom"]["anchor"] == ["confstream", "frozen_prefix"]
    assert {j["seed"] for j in inv["jobs"]} == {101, 102}
    # the algorithms the contrast readings read: the implementation variants are left out of them (run_table)
    algos = {j["algo"] for j in inv["jobs"]}
    assert algos == set(B.ALGOS) - set(C.IMPL_VARIANTS) and len(algos) == 8 and "DenStreamPatchedFast" not in algos
    assert "implementation variants" in cfg["description"]
    assert "the readings of the evaluation realisations (data seeds 1001 to 1010) do not read it" in cfg["description"]
    # the generated streams of e3 and the streams on which e8 runs the mechanism branches
    e3, e8 = (K.load_config(DIR / f"{n}.json") for n in ("e3_mechanism_v2", "e8_factorial"))
    assert [f for f in e3["folds"] if C.is_synthetic(f)] == list(C.SYNTH_FOLDS)
    assert next(g for g in e8["groups"] if "arms" not in g)["folds"] == B.e8_mechanism_folds()
    assert cfg["protocol"] == {**B.PROTOCOL, "data_seed": C.SELECTION_DATA_SEED} and C.SELECTION_DATA_SEED == 1000
    planned = []
    for g in cfg["groups"]:
        with contextlib.redirect_stdout(io.StringIO()):
            planned += R.plan_jobs(R.build_parser().parse_args(K.run_argv(cfg, g, Path(cfg["out_dir"]), 1,
                                                                          dry_run=True)))[0]
    assert len(planned) == 544 and {j["data_seed"] for j in planned} == {1000}
    # and the campaigns the contrasts are read on never draw it: their realisations are 1001-1010
    for other in (e3, e8):
        jobs = []
        for g in other["groups"]:
            with contextlib.redirect_stdout(io.StringIO()):
                jobs += R.plan_jobs(R.build_parser().parse_args(K.run_argv(other, g, Path(other["out_dir"]), 1,
                                                                           dry_run=True)))[0]
        assert {j["data_seed"] for j in jobs} - {None} == set(range(1001, 1011)), other["name"]


def test_the_four_probe_steps_stand_between_the_repeat_check_and_the_run_and_no_probe_has_a_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    probe = [s["name"] for s in plan["steps"] if s["phase"] == "probe"]
    assert probe == ["timeout probe runs", "timeout probe reading", "headroom probe runs", "headroom probe reading"]
    assert all(n.startswith(B.PROBE_STEPS) for n in probe) and B.PROBE_STEPS == ("timeout probe ", "headroom probe ")
    assert names.index("repeat check") + 1 == names.index(probe[0])
    assert names.index(probe[-1]) + 1 == names.index("full_v2 runs")
    timeout, headroom = f"{B.OUT}/timeout_probe_v2", f"{B.OUT}/headroom_probe_v2"
    for name in ("timeout probe runs", "headroom probe runs"):
        campaign = f"conf_pipeline/campaigns/{name.split()[0]}_probe_v2.json"
        assert steps[name] == {"name": name, "campaign": campaign, "stage": "runs", "phase": "probe"}
    reading = steps["timeout probe reading"]
    assert reading["module"] == "conf_pipeline.cost" and reading["blocking"] is False
    # --timeout: the campaigns' timeout, not the probe's own week (test_the_timeout_probe_reading_lists_...)
    assert reading["args"] == ["--from", timeout, "--campaign", "conf_pipeline/campaigns/timeout_probe_v2.json",
                               "--stat", "max", "--timeout", str(B.OPERATIONAL["timeout_s"]),
                               "--propose-timeout", str(B.TIMEOUT_FACTOR), "--out", f"{timeout}/report/cost.csv"]
    assert reading["reads"] == [timeout]
    assert float(reading["args"][reading["args"].index("--propose-timeout") + 1]) == B.TIMEOUT_FACTOR
    assert steps["headroom probe reading"] == {"name": "headroom probe reading",
                                               "module": "conf_pipeline.readings_declared", "blocking": False,
                                               "args": ["headroom-probe", "--out-dir", headroom, "--exploratory"],
                                               "reads": [headroom], "phase": "probe"}
    for name, d in (("timeout probe runs", timeout), ("headroom probe runs", headroom)):
        assert K.load_config(runall.step_config(plan, steps[name]))["out_dir"] == d
    # no miniature: no step of the plan runs either campaign but its own
    assert [s["name"] for s in plan["steps"] if "campaign" in s and "probe_v2" in s["campaign"]] == [
        "timeout probe runs", "headroom probe runs"]


def test_no_prelock_dir_holds_a_probe_dir_and_no_run_stage_writes_under_one():
    plan = runall.load_plan(DIR / "v2_all.json")
    dirs = {}
    for s in plan["steps"]:
        if "campaign" in s:
            dirs.setdefault(s["phase"], set()).add(
                (C.REPO_ROOT / K.load_config(runall.step_config(plan, s))["out_dir"]).resolve())
    assert len(dirs["probe"]) == 2
    for p in dirs["probe"]:
        assert not [str(q) for q in dirs["prelock"] | dirs["run"] if q == p or p in q.parents or q in p.parents]


# --- each reading stands right after the last campaign stage it reads (plan 4b) --------------------------------

def _stage_dir(step: dict) -> str:
    """The out dir of a campaign stage: its config's with the step's override merged in, as runall._out_dir reads
    it, without writing the derived config."""
    cfg = json.loads((C.REPO_ROOT / step["campaign"]).read_text(encoding="utf-8"))
    return runall.merge(cfg, step.get("override") or {})["out_dir"]


def test_the_run_phase_runs_first_the_campaigns_the_paper_rests_on_most():
    from collections import Counter

    plan = runall.load_plan(DIR / "v2_all.json")
    assert [s["name"] for s in plan["steps"] if "campaign" in s and s["phase"] == "run"] == [
        "full_v2 runs", "full_v2 sweep", "full_v2 oracle", "e3_mechanism_v2 runs", "e8_factorial runs",
        "freeze_v2 k10", "freeze_v2 k40", "freeze_v2 k60", "full_v2_prefix runs", "signals_v2 runs",
        "fidelity_v2_birch_global5 runs", "fidelity_v2_birch_global20 runs", "fidelity_v2_hpstream_init2000 runs",
        "lam_v2 runs", "lam_real_v2 runs", "inherit_v2 runs", "budgets_v2 ec15_7", "budgets_v2 ec10_5",
        "budgets_v2 ec5_2", "budgets_v2 ec20_5", "budgets_v2 ec20_2"]
    assert len(plan["steps"]) == 119 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 50, "probe": 4, "run": 65}


def test_every_reading_of_the_run_phase_stands_right_after_the_last_campaign_stage_it_reads():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = plan["steps"]
    prelock = {_stage_dir(s) for s in steps if "campaign" in s and s["phase"] == "prelock"}
    audits = ("challenger timing audit", "partition identity on the run")
    made = {}                                   # out dir -> position of the last stage so far that writes it
    for i, s in enumerate(steps):
        if "campaign" in s:
            if s["phase"] in ("run", "probe"):
                made[_stage_dir(s)] = i
            continue
        if s["phase"] != "run":
            continue
        assert s["reads"] and all(d in made or d in prelock for d in s["reads"]), s["name"]
        last = max(made[d] for d in s["reads"] if d in made)
        assert not [t["name"] for t in steps[last + 1:i] if "campaign" in t], s["name"]
        # and no later stage writes a dir it read; only the two audits read full_v2's runs before its sweep
        later = [t["name"] for t in steps[i + 1:] if "campaign" in t and _stage_dir(t) in s["reads"]]
        assert later == (["full_v2 sweep", "full_v2 oracle"] if s["name"] in audits else []), s["name"]
    names = [s["name"] for s in steps]
    at = names.index("full_v2 runs")
    assert names[at + 1:at + 4] == [*audits, "full_v2 sweep"]
    assert steps[at + 1].get("blocking", True) is True and steps[at + 2]["blocking"] is False


def test_the_prelock_and_probe_commands_read_the_stages_of_their_phase_before_them():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = plan["steps"]
    for i, s in enumerate(steps):
        if "module" not in s or s["phase"] == "run":
            continue
        if s["name"] == "label reach by source block (pre-lock)":
            # the file the step before it writes into full_v2's dir, before any campaign has made the dir
            assert s["reads"] == [f"{B.OUT}/full_v2"] and steps[i - 1]["name"] == "label reach of the real streams"
            continue
        before = {_stage_dir(t) for t in steps[:i] if "campaign" in t and t["phase"] == s["phase"]}
        assert set(s["reads"]) <= before, s["name"]


def test_every_command_step_reads_the_campaign_dirs_its_arguments_name():
    """``reads`` is written out where a step is built; checked here against the campaign-stage out dirs a step's
    arguments name (``--out-dir D``, ``K=D`` ...), but for the label reach, which writes into full_v2's dir and
    reads no campaign's results, and the release, which reads every campaign-stage dir of the plan."""
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    dirs = {_stage_dir(s) for s in plan["steps"] if "campaign" in s}
    for s in plan["steps"]:
        if "module" not in s:
            assert "reads" not in s, s["name"]
            continue
        assert isinstance(s["reads"], list) and all(isinstance(d, str) for d in s["reads"]), s["name"]
        assert len(set(s["reads"])) == len(s["reads"]), s["name"]
        if s["name"] not in ("label reach of the real streams", "release"):
            assert set(s["reads"]) == {d for a in s["args"] for d in (a, a.split("=", 1)[-1]) if d in dirs}, s["name"]
    assert [s["name"] for s in plan["steps"] if "module" in s and not s["reads"]] == [
        "precheck campaign files", "precheck data of the real streams", "label reach of the real streams"]
    assert {n: len(steps[n]["reads"]) for n in (
        "criterion choice", "freeze points", "quality against cost", "three scalings",
        "fidelity_v2_birch_global5 beside full_v2", "repeat check", "full_v2 report")} == {
        "criterion choice": 2, "freeze points": 4, "quality against cost": 6, "three scalings": 2,
        "fidelity_v2_birch_global5 beside full_v2": 2, "repeat check": 2, "full_v2 report": 1}
    # the release copies the dirs of the three phases (release.plan_out_dirs): a miniature made again makes it
    # run again; 36 dirs: 15 prelock (13 miniatures, the repeat sample's two), 2 probe, 19 run
    release = steps["release"]["reads"]
    assert release == list(dict.fromkeys(_stage_dir(s) for s in plan["steps"] if "campaign" in s))
    assert {p: len({_stage_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] == p})
            for p in ("prelock", "probe", "run")} == {"prelock": 15, "probe": 2, "run": 19} and len(release) == 36


def test_the_timeout_probe_reading_lists_the_jobs_past_the_campaigns_timeout_and_proposes_as_before(
        tmp_path, capsys, monkeypatch):
    """The probe runs under a week of its own, which its config hands the reading by default: a job past it is
    stopped and is no measurement, so the jobs listed past that limit are none by construction. The step hands
    the campaigns' timeout instead; the proposed timeout does not depend on it."""
    from conf_pipeline import cost

    monkeypatch.chdir(C.REPO_ROOT)
    plan = runall.load_plan(DIR / "v2_all.json")
    args = {s["name"]: s for s in plan["steps"]}["timeout probe reading"]["args"]
    probe = f"{B.OUT}/timeout_probe_v2"
    assert args[args.index("--campaign") + 1] == "conf_pipeline/campaigns/timeout_probe_v2.json"
    assert float(args[args.index("--timeout") + 1]) == B.OPERATIONAL["timeout_s"] != B.TIMEOUT_PROBE_LIMIT_S
    cap = K.load_config(DIR / "timeout_probe_v2.json")["protocol"]["n_samples"]
    # measured at the probe's own cap: a day past the campaigns' timeout on one job (inside the week), an hour on
    # another; the numbers follow OPERATIONAL and TIMEOUT_FACTOR, which the author sets
    past = float(B.OPERATIONAL["timeout_s"] + 24 * 3600)
    assert past < B.TIMEOUT_PROBE_LIMIT_S
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(
        {"kind": "run", "status": "ok", "algo": algo, "fold": "kdd99", "arm": arm, "seed": 101, "wall_s": wall,
         "n_samples_cap": cap}) + "\n" for algo, arm, wall in (("CluStream", "frozen_prefix_matched", past),
                                                               ("DBSTREAM", "confstream", 3600.0))))
    given = [str(tmp_path) if a == probe else str(tmp_path / "cost.csv") if a == f"{probe}/report/cost.csv" else a
             for a in args]
    assert cost.main(given) == 0
    out = capsys.readouterr().out
    assert f"jobs projected past the timeout {B.OPERATIONAL['timeout_s']} s: 1\n" in out
    assert f"  CluStream kdd99 frozen_prefix_matched seed=101: {past / 3600:.2f} h\n" in out
    at = given.index("--timeout")
    assert cost.main([*given[:at], *given[at + 2:]]) == 0             # the arguments of the step before plan 4b
    before = capsys.readouterr().out
    assert f"jobs projected past the timeout {B.TIMEOUT_PROBE_LIMIT_S} s: 0\n" in before
    def proposal(text):
        return [x for x in text.splitlines() if "proposed timeout_s" in x or "measured job:" in x]

    assert proposal(out) == proposal(before) == [
        f"proposed timeout_s: {cost.proposed_timeout(past, B.TIMEOUT_FACTOR)} (= {B.TIMEOUT_FACTOR:g} x the longest "
        f"measured job, {past} s, rounded up to a whole hour)",
        "  the longest measured job: CluStream kdd99 frozen_prefix_matched seed=101"]


def test_the_smoke_note_names_what_it_leaves_out_and_the_timeout_probe_runs_every_matched_arm_a_campaign_lists():
    note = B.closed_conditions()["real_stream_smoke"]["note"]
    assert "does not cover the campaigns' other algorithms, arms and streams" in note
    left_out = note.split("does not cover", 1)[1]
    listed = set()
    for name in B.campaigns():
        cfg = K.load_config(DIR / f"{name}.json")
        listed |= {*cfg["arms"], *(a for g in cfg["groups"] for a in g.get("arms", []))}
    matched = [a for a in C.MATCHED_ARMS if a in listed]
    assert matched, "no v2 campaign lists a matched arm: the note's pointer to the timeout probe is moot"
    smoke = K.load_config(DIR / "full_v2_repeat.json")
    probe = K.load_config(DIR / "timeout_probe_v2.json")
    for arm in matched:
        # not smoked, named as not covered, and run at full length by the timeout probe
        assert arm not in smoke["arms"] and arm in left_out and arm in probe["arms"], arm
    assert probe["protocol"]["n_samples"] == C.N_SAMPLES_CAP
    assert "_common.matched_sizes" in left_out and "timeout_probe_v2" in left_out and "phase probe" in left_out
    plan = runall.load_plan(DIR / "v2_all.json")
    (step,) = [s for s in plan["steps"] if s.get("campaign") == "conf_pipeline/campaigns/timeout_probe_v2.json"]
    assert (step["stage"], step["phase"]) == ("runs", "probe")


def test_a_filled_timeout_measurement_needs_a_timeout_source_that_is_no_longer_the_placeholder(monkeypatch):
    if B.TIMEOUT_MEASUREMENT is None:
        # the words mark today's placeholder, so the refusal below is the one the author meets; it names the
        # timeout probe, a campaign of the plan's phase probe, as what measures the timeout
        assert B.TIMEOUT_PLACEHOLDER_WORDS in B.OPERATIONAL["timeout_source"]
        assert "the measurement of the timeout probe (campaign timeout_probe_v2, phase probe)" in B.OPERATIONAL[
            "timeout_source"] and "smoke" not in B.OPERATIONAL["timeout_source"]
        assert [s["phase"] for s in B.plan()["steps"] if s.get("campaign", "").endswith("/timeout_probe_v2.json")] == [
            "probe"]
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000,
                                                   "factor": 3})
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source",
                        f"48 h, a projection; {B.TIMEOUT_PLACEHOLDER_WORDS} by the measurement")
    with pytest.raises(SystemExit, match=r"write in OPERATIONAL\['timeout_source'\] where the timeout comes from"):
        B.closed_conditions()
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    assert B.closed_conditions()["timeout_measured"]["by"] == "evidence"


def test_the_two_machines_note_states_the_decision_and_nothing_of_the_papers_content_beyond_it():
    note = B.closed_conditions()["two_machines"]["note"]
    assert "repeatability is claimed on one machine only" in note and "repeat check" in note
    assert "not checked and not claimed" in note and "as a limitation" in note
    assert not {"hardware", "cost", "floating-point"} & set(note.replace(".", " ").replace(",", " ").split())


def test_the_contrast_arguments_of_a_campaign_come_from_one_function_for_its_run_and_its_trial():
    camps = B.campaigns()
    steps = {s["name"]: s for s in B.plan()["steps"]}
    for name, tag in B.CONTRAST_CAMPAIGNS.items():
        assert steps[f"{tag} contrasts"]["args"][2:] == B.contrast_args(name, camps[name]["folds"])
        assert steps[f"preflight {tag} contrasts"]["args"][2:] == B.contrast_args(
            name, B.preflight_override(name, camps[name])["folds"])
    # e3 and full_v2 read every stream of their dir: their arguments are the declared rule alone
    assert steps["e3 contrasts"]["args"][2:] == steps["preflight e3 contrasts"]["args"][2:] == B.CONTRAST_ARGS
    assert steps["full_v2 contrasts"]["args"][2:] == B.CONTRAST_ARGS
    # the trial's streams are the run's, restricted to those its miniature holds, so the two lists cannot drift
    arg = lambda args: args[args.index("--folds") + 1].split(",")  # noqa: E731
    mini = B.preflight_override("e8_factorial", camps["e8_factorial"])["folds"]
    assert arg(steps["e8 contrasts"]["args"]) == B.e8_mechanism_folds()
    assert arg(steps["preflight e8 contrasts"]["args"]) == [f for f in B.e8_mechanism_folds() if f in mini]


def test_the_ceiling_arms_of_every_dir_the_plan_reads_with_the_headroom_rule_change_on_e8_alone():
    from conf_pipeline import report

    camps = B.campaigns()

    def present(name, folds=None):
        with contextlib.redirect_stdout(io.StringIO()):
            jobs = K.inventory(camps[name], Path(camps[name]["out_dir"]))["jobs"]
        return {j["arm"] for j in jobs if folds is None or j["fold"] in folds}

    dirs = {"full_v2": present("full_v2") | {"oracle_static"},          # its oracle stage reruns the reference
            "e3_mechanism_v2": present("e3_mechanism_v2"),
            "e8_factorial": present("e8_factorial", B.e8_mechanism_folds()),
            "full_v2_prefix": present("full_v2_prefix"),
            "headroom_probe_v2": present("headroom_probe_v2")}
    before = {d: sorted({x for a, b, _ in report.CONTRASTS for x in (a, b)} & arms) for d, arms in dirs.items()}
    after = {d: report.ceiling_arms(arms) for d, arms in dirs.items()}
    assert {d for d in dirs if before[d] != after[d]} == {"e8_factorial"}
    assert set(before["e8_factorial"]) - set(after["e8_factorial"]) == {"default"}     # scaled_default-default
    assert after["e8_factorial"] == ["clone_after_prefix", "confstream", "frozen_ensemble", "frozen_prefix",
                                     "portfolio_renewal", "random_after_prefix"]
    assert after["full_v2_prefix"] == ["confstream", "default", "frozen_ensemble", "frozen_prefix", "frozen_reinit",
                                       "portfolio_renewal", "scaled_default"]
    assert after["full_v2"] == ["confstream", "default", "frozen_prefix", "scaled_default"]
    assert after["headroom_probe_v2"] == ["confstream", "frozen_prefix"]


# --- a probe's provenance against what it decides for; the probes' own configs (fix round of plan 4b) -------------

def _measured_dir(m, protocol=None, longest_s=None):
    """The dir ``m`` (a ``TIMEOUT_MEASUREMENT``) names, under ``B.ROOT``, as ``build_v2 --check`` reads it: a campaign
    manifest recording ``protocol`` (full_v2's as generated now by default) and one ok job of ``longest_s`` seconds
    (the measurement's by default) beside a shorter one and a job that crashed later still."""
    d = B.ROOT / m["from"]
    (d / "campaign").mkdir(parents=True, exist_ok=True)
    (d / "campaign" / "manifest.json").write_text(json.dumps(
        {"protocol": B.campaigns()["full_v2"]["protocol"] if protocol is None else protocol}))
    wall = float(m["longest_s"] if longest_s is None else longest_s)
    (d / "runs.jsonl").write_text("".join(json.dumps(
        {"kind": "run", "status": status, "algo": "CluStream", "fold": "kdd99", "arm": arm, "seed": 101,
         "wall_s": w}) + "\n" for status, arm, w in (("ok", "frozen_prefix_matched", wall),
                                                    ("ok", "confstream", wall / 2), ("error", "confstream", wall * 2))))
    return d


def test_the_check_reads_the_dir_a_filled_measurement_names_and_names_each_problem(tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    monkeypatch.setattr(B, "ROOT", tmp_path / "mine")          # a root of this test's own, empty so far
    m = {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000.5, "factor": 3}
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", m)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)                  # 3 x 57 000.5 s, rounded up: 48 h
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    # the generator's normal run and closed_conditions do not read the dir: nothing has been made there yet
    assert B.main([]) == 0 and B.closed_conditions()["timeout_measured"]["by"] == "evidence"
    capsys.readouterr()
    # printed once after the problems: the way out, which every --execute needs (--phase probe included); first
    # the one that edits no file, then the edits of build_v2.py, for before the lock only
    way_out = ("to go on:\n"
               f"  - if the dir the measurement names ({m['from']}) was moved, renamed or changed, put it back as it "
               "was: nothing else is needed, and no file is edited;\n"
               "  - before the code lock only (an edit of build_v2.py changes the code fingerprint, and once the run "
               "phase has begun the campaigns that are not complete refuse to resume and the prelock steps are "
               "stale): either correct TIMEOUT_MEASUREMENT in build_v2.py to what the dir holds, with "
               "OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], then regenerate the files with python -m "
               "conf_pipeline.campaigns.build_v2; or make the measurement again, in this order: (1) if "
               "DECLARED['placeholders'] is empty, list one entry in it again, one that names a key of DECLARED, such "
               "as 'headroom.gap' (tests/test_v2_campaign_files.py fails on any other name; this check refuses a "
               "TIMEOUT_MEASUREMENT left None once the list is empty, and the run phase is refused while the list "
               "holds one); (2) set TIMEOUT_MEASUREMENT back to None, with OPERATIONAL['timeout_s'] back to the value "
               "it had before the measurement and OPERATIONAL['timeout_source'] back to the placeholder's text "
               "(which holds 'to be replaced'); (3) regenerate the files; (4) rename the timeout probe's dir "
               f"({B.OUT}/timeout_probe_v2) by hand if it is there; (5) run the plan with --execute --phase probe; (6) "
               "fill in TIMEOUT_MEASUREMENT from its step 'timeout probe reading', with OPERATIONAL['timeout_s'] and "
               "OPERATIONAL['timeout_source'], and only then empty DECLARED['placeholders'] again if (1) listed an "
               "entry; (7) regenerate the files")
    assert B.main(["--check"]) == 1
    assert capsys.readouterr().out == (f"TIMEOUT_MEASUREMENT names {m['from']}, which has no campaign manifest "
                                       f"({B.ROOT / m['from'] / 'campaign' / 'manifest.json'}): the measurement cannot "
                                       f"be checked against the protocol and the jobs it was made of\n{way_out}\n")
    d = _measured_dir(m)
    assert B.main(["--check"]) == 0
    assert capsys.readouterr().out == f"the {len(B.files())} files in {tmp_path} are what the generator writes\n"
    # the dir renamed by hand: the first way out, putting it back, edits no file and needs nothing else
    d.rename(d.with_name("timeout_probe_v2.moved"))
    assert B.main(["--check"]) == 1
    printed = capsys.readouterr().out
    assert "which has no campaign manifest" in printed and printed.endswith(f"{way_out}\n")
    assert "an edit of build_v2.py changes the code fingerprint" in printed and "refuse to resume" in printed
    d.with_name("timeout_probe_v2.moved").rename(d)
    assert B.main(["--check"]) == 0
    assert capsys.readouterr().out == f"the {len(B.files())} files in {tmp_path} are what the generator writes\n"
    # made under another protocol: h moved, the shadow members absent; the measured job not the one stated
    other = {k: v for k, v in B.campaigns()["full_v2"]["protocol"].items() if k != "shadow_size"}
    _measured_dir(m, protocol={**other, "h": 500}, longest_s=56000.0)
    assert B.main(["--check"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out == [
        f"TIMEOUT_MEASUREMENT names {m['from']}, made under another protocol than full_v2's as generated now: "
        f"h (500 there, {B.PROTOCOL['h']} now); shadow_size (\"<absent>\" there, 10 now)",
        f"TIMEOUT_MEASUREMENT gives longest_s = 57000.5, but {m['from']} has 56000.0 s as its longest ok job "
        "(CluStream kdd99 frozen_prefix_matched)", *way_out.splitlines()]
    (d / "runs.jsonl").write_text(json.dumps({"kind": "run", "status": "timeout", "algo": "CluStream", "wall_s": 9.0}))
    assert B.main(["--check"]) == 1
    assert "has no ok job with a wall_s" in capsys.readouterr().out
    # a file that differs is named as before, beside the problems of the measurement
    (tmp_path / "e8_factorial.json").write_text("{}", encoding="utf-8")
    assert B.main(["--check"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"differs: {tmp_path / 'e8_factorial.json'}" and "is not what the generator writes" in out[-1]
    assert out.count("to go on:") == 1 and out[-4:-1] == way_out.splitlines()
    # both edits are accepted by the generator, and --check then passes: the measurement corrected to the dir
    # (3 x 56 000 s, rounded up to 47 h), or set back to None with the timeout and the text it had before
    _measured_dir(m, longest_s=56000.0)
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {**m, "longest_s": 56000.0})
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 169200)
    assert B.main([]) == 0 and B.main(["--check"]) == 0
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", None)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", f"48 h, a projection; {B.TIMEOUT_PLACEHOLDER_WORDS} later")
    # None passes while a placeholder is listed (one, on the lock day's tree), and is refused once the list is empty
    monkeypatch.setitem(B.DECLARED, "placeholders", B.DECLARED["placeholders"] or ["headroom.gap"])
    capsys.readouterr()
    assert B.main([]) == 0 and B.main(["--check"]) == 0
    assert way_out not in capsys.readouterr().out
    monkeypatch.setitem(B.DECLARED, "placeholders", [])
    assert B.main(["--check"]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith("the declared analysis lists no placeholder any more") and way_out not in printed


def test_the_timeout_probe_closes_timeout_measured_by_decision_with_a_note_that_is_true_for_it():
    cfg = K.load_config(DIR / "timeout_probe_v2.json")
    closed = cfg["closed_conditions"]["timeout_measured"]
    assert closed["by"] == "decision" and "this campaign is the measurement" in closed["note"]
    assert f"limit of its own of one week ({B.TIMEOUT_PROBE_LIMIT_S} s" in closed["note"]
    assert cfg["operational"]["timeout_s"] == B.TIMEOUT_PROBE_LIMIT_S
    status = K.measurement_status(cfg)
    assert status["reasons"] == [] and status["paper_confirmation"] == "eligible on the known measurement issues"
    # the reason the condition would be open (a projection) is false for it, and no reason is recorded
    assert status["conditions"]["timeout_measured"]["status"] == "closed" and "projection" not in closed["note"]
    # what its description states: the campaigns that run the matched arm run it without shadows or snapshots
    for name in ("e3_mechanism_v2", "budgets_v2"):
        p = K.load_config(DIR / f"{name}.json")
        assert "frozen_prefix_matched" in p["arms"] and not p["protocol"].get("shadow_size"), name
        assert not p["protocol"].get("snapshot_eval"), name
    assert cfg["protocol"]["shadow_size"] and cfg["protocol"]["snapshot_eval"]
    assert "without shadow members or snapshot readings" in cfg["description"]
    assert "conservative side for a timeout" in cfg["description"] and "rounded up to an hour" in cfg["description"]


def test_the_headroom_probe_runs_two_tuner_seeds_on_the_realisation_set_aside_for_choosing():
    cfg = K.load_config(DIR / "headroom_probe_v2.json")
    (group,) = cfg["groups"]
    assert group["tuner_seeds"] == [101, 102] and cfg["protocol"]["data_seed"] == C.SELECTION_DATA_SEED
    assert "two tuner seeds" in cfg["description"] and "how far a cell's gap moves between runs" in cfg["description"]
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    cells = {}
    for j in inv["jobs"]:
        cells.setdefault((j["algo"], j["fold"], j["arm"]), set()).add(j["seed"])
    assert set(map(frozenset, cells.values())) == {frozenset({101, 102})} and len(cells) == 17 * 2 * 8


def test_the_factors_reading_reads_every_stream_of_e8_in_exactly_one_of_its_three_tables(tmp_path):
    import pandas as pd

    # the stream set of each table, by the function the table selects with: each stream of the campaign is in
    # exactly one, so that none is left unread or read twice
    cfg = K.load_config(DIR / "e8_factorial.json")
    streams = list(dict.fromkeys([*cfg["folds"], *(f for g in cfg["groups"] for f in g.get("folds", []))]))
    tables = {"effects": lambda f: RV.design_of(f) is not None, "stationary": RV.is_stationary_control,
              "same_identity": lambda f: RV.same_identity_design(f) is not None}
    read_by = {f: [t for t, reads in tables.items() if reads(f)] for f in streams}
    assert {f: t for f, t in read_by.items() if len(t) != 1} == {}
    of = {t: sorted(f for f, by in read_by.items() if by == [t]) for t in tables}
    assert len(streams) == 56 and {t: len(v) for t, v in of.items()} == {"effects": 48, "stationary": 6,
                                                                          "same_identity": 2}
    # the counts the description states
    assert ("by level of each factor over the 48 factorial streams, and stream by stream on the six stationary "
            "controls and the two same-identity variants") in cfg["description"]
    # and the reading itself, through its command line, on a dir with both arms on every stream
    rows = [{"kind": "run", "algo": "DenStream", "fold": f, "seed": seed, "arm": arm, "status": "ok",
             "model_seed": None, "config_id": None, RV.METRIC: 0.6 if arm == "confstream" else 0.5}
            for f in streams for seed in (101, 102) for arm in ("confstream", "frozen_prefix")]
    out = tmp_path / "e8_factorial"
    out.mkdir()
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    RV.main(["factors", "--out-dir", str(out)])
    rep = out / "report" / "readings_v2" / "factors"
    # a factorial stream has one level of each factor: over the levels of one, every stream is counted once
    assert pd.read_csv(rep / "effects.csv").groupby("factor")["n_streams"].sum().to_dict() == dict.fromkeys(
        RV.FACTORS, 48)
    assert sorted(pd.read_csv(rep / "stationary.csv")["fold"]) == of["stationary"]
    assert sorted(pd.read_csv(rep / "same_identity.csv")["fold"]) == of["same_identity"]


# --- the check of the decisions against the measurement; what the note of a measurement says (fix round z1) -----

def test_the_check_passes_as_before_while_the_declared_analysis_lists_placeholders_and_no_timeout_is_measured(
        tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    # the tree before the decisions: placeholders listed (one, on the lock day's tree), no measurement recorded
    monkeypatch.setitem(B.DECLARED, "placeholders", B.DECLARED["placeholders"] or ["headroom.gap"])
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", None)
    assert B.main([]) == 0
    capsys.readouterr()
    assert B.main(["--check"]) == 0
    assert capsys.readouterr().out == f"the {len(B.files())} files in {tmp_path} are what the generator writes\n"


def test_the_check_stops_when_no_placeholder_is_left_but_the_timeout_measurement_is_not_recorded(
        tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    # the decisions made and the list emptied, the measurement forgotten: the generator itself accepts it
    monkeypatch.setitem(B.DECLARED, "placeholders", [])
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", None)
    assert B.main([]) == 0
    capsys.readouterr()
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert B.main(["--check"]) == 1
    printed = capsys.readouterr().out
    assert printed == (
        "the declared analysis lists no placeholder any more, but the timeout measurement is not recorded "
        "(TIMEOUT_MEASUREMENT is None): every campaign generated now but timeout_probe_v2 records the campaign "
        "condition timeout_measured as open, so that its measurement status is paper confirmation NOT ELIGIBLE. "
        "Fill in TIMEOUT_MEASUREMENT in build_v2.py (from, longest_s, factor) from the reading of the timeout probe "
        "(the plan's step 'timeout probe reading'), with OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], "
        "then regenerate the files with python -m conf_pipeline.campaigns.build_v2. If the measurement has to be made "
        "first, list one entry in DECLARED['placeholders'] again, one that names a key of DECLARED, such as "
        "'headroom.gap' (tests/test_v2_campaign_files.py fails on any other name; this check passes while the list "
        "holds one, and the run phase is refused while it does), regenerate the files, run the plan with --execute "
        "--phase probe, fill in TIMEOUT_MEASUREMENT as above, then empty the list again and regenerate the files\n")
    assert "to go on:" not in printed                          # not a problem of a filled measurement and its dir
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before          # it wrote nothing
    # what the line says of the campaigns is what their configs record, in the words the campaign prints
    for name, cfg in B.campaigns().items():
        ms = K.measurement_status(cfg)
        cond = ms["conditions"]["timeout_measured"]
        if name == "timeout_probe_v2":
            assert (cond["status"], cond["by"]) == ("closed", "decision")
        else:
            assert cond["status"] == "open" and f"paper confirmation {ms['paper_confirmation'].upper()}" in printed
    (step,) = [s for s in B.plan()["steps"] if s["name"] == "timeout probe reading"]
    assert step["module"] == "conf_pipeline.cost" and "--propose-timeout" in step["args"]


def test_the_check_passes_once_no_placeholder_is_left_and_a_consistent_measurement_is_filled_in(
        tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    monkeypatch.setattr(B, "ROOT", tmp_path / "mine")
    m = {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 123456.7, "factor": 3}
    monkeypatch.setitem(B.DECLARED, "placeholders", [])
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", m)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 370800)                  # 3 x 123 456.7 s, rounded up: 103 h
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    _measured_dir(m)
    assert B.main([]) == 0
    capsys.readouterr()
    assert B.main(["--check"]) == 0
    assert capsys.readouterr().out == f"the {len(B.files())} files in {tmp_path} are what the generator writes\n"


def test_the_note_of_a_measurement_says_what_the_factor_covers_and_what_the_timeout_probe_ran(monkeypatch):
    names = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
    probe_dir, other_dir = f"{B.OUT}/timeout_probe_v2", f"{B.OUT}/somewhere_else"
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)                  # 3 x 57 000 s, rounded up: 48 h
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    covers = ("the factor covers what the measurement does not hold: the streams, arms, tuner seeds, pinned settings, "
              "fixed sampling schedules and child initialisations it did not run, and the load of a full machine")
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": probe_dir, "longest_s": 57000, "factor": 3})
    camps = B.campaigns()
    probe = camps["timeout_probe_v2"]
    assert probe["out_dir"] == probe_dir
    # the items the note names are those of the probe's config and inventory as generated
    algos = [a for g in probe["groups"] for a in g["algos"]]
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(probe, Path(probe["out_dir"]))
    seen = {k: {j[k] for j in inv["jobs"]} for k in ("algo", "fold", "arm", "seed")}
    seeds = [s for g in probe["groups"] for s in g["tuner_seeds"]]
    assert seen == {"algo": set(algos), "fold": set(probe["folds"]), "arm": set(probe["arms"]), "seed": set(seeds)}
    assert len(algos) == len(set(algos)) == 9 and probe["protocol"] == camps["full_v2"]["protocol"]
    # the settings the campaigns pin, none of them by the probe, and the jobs of its inventory
    pinned = [f"{p} of {n}" for n, c in camps.items() for p in c["protocol"].get("pins") or []]
    assert pinned == ["BIRCH.n_macro_clusters=5 of fidelity_v2_birch_global5",
                      "BIRCH.n_macro_clusters=20 of fidelity_v2_birch_global20",
                      "HPStreamStableLabels.n_samples_init=2000 of fidelity_v2_hpstream_init2000"]
    assert not probe["protocol"].get("pins") and len(inv["jobs"]) == 18
    # the campaigns that fix the sampling schedule, the probe running the protocol's rule
    fixed = [f"{c['protocol']['lam']} of {n}" for n, c in camps.items() if c["protocol"].get("lam") is not None]
    assert fixed == ["0.05 of lam_v2", "0.05 of lam_real_v2"] and probe["protocol"]["lam"] is None
    # the campaigns whose children inherit their parent's model, the probe's built anew
    inits = [f"{c['protocol']['child_init']} of {n}" for n, c in camps.items()
             if c["protocol"].get("child_init", "fresh") != "fresh"]
    assert inits == ["inherit of inherit_v2"] and "child_init" not in probe["protocol"]
    long_covers = covers.replace("did not run,", f"did not run (the pins {names(pinned)}; the fixed lams "
                                                 f"{names(fixed)}; the child initialisation {names(inits)}),")
    expected = (f"timeout_s is 3 x the longest job of {probe_dir} (57000 s), rounded up to an hour; {long_covers}, "
                f"since the probe runs {len(inv['jobs'])} jobs: once fewer of them are left than there are workers, "
                "those still running have idle workers beside them, where a campaign of many more jobs than workers "
                "keeps every worker busy for nearly all of its run. "
                f"{probe_dir} is the out dir of the campaign timeout_probe_v2, which runs {len(algos)} algorithms on "
                f"the stream {names(probe['folds'])} under the arms {names(probe['arms'])}, with tuner seed "
                f"{names([str(s) for s in seeds])} and full_v2's protocol")
    assert (len(probe["folds"]), len(probe["arms"]), len(seeds)) == (1, 2, 1)          # the plurals written above
    for name, cfg in camps.items():
        closed = cfg["closed_conditions"]["timeout_measured"]
        if name == "timeout_probe_v2":
            assert closed["by"] == "decision" and "this campaign is the measurement" in closed["note"]
        else:
            assert closed == {"by": "evidence", "note": expected}, name
    assert json.loads(B.files()["e3_mechanism_v2.json"])["closed_conditions"]["timeout_measured"]["note"] == expected
    # every item is read off the probe's config: a probe of other streams, arms, seeds, algorithms and protocol is
    # named so
    group = {**probe["groups"][0], "algos": ["DBSTREAM"], "tuner_seeds": [101, 102]}
    other = {**camps, "timeout_probe_v2": {**probe, "folds": ["covtype", "kdd99"], "arms": ["confstream"],
                                           "groups": [group], "protocol": {**probe["protocol"], "h": 500}}}
    assert B.closed_conditions(other)["timeout_measured"]["note"] == expected.split(", which runs ")[0].replace(
        "the probe runs 18 jobs", "the probe runs 4 jobs") + (
        ", which runs 1 algorithm on the streams covtype and kdd99 under the arm confstream, with tuner seeds 101 and "
        "102 and a protocol other than full_v2's")
    # without the generated configs, or for a measurement of another dir, the note says only what is known
    busy = "as far as its jobs did not keep every worker busy"
    assert B.closed_conditions()["timeout_measured"]["note"] == (
        f"timeout_s is 3 x the longest job of {probe_dir} (57000 s), rounded up to an hour; {covers} {busy}")
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": other_dir, "longest_s": 57000, "factor": 3})
    note = B.campaigns()["e3_mechanism_v2"]["closed_conditions"]["timeout_measured"]["note"]
    assert note == f"timeout_s is 3 x the longest job of {other_dir} (57000 s), rounded up to an hour; {covers} {busy}"
    assert "out dir of the campaign" not in note


def test_the_note_of_a_measurement_names_only_the_pins_the_probe_did_not_run(monkeypatch):
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)                  # 3 x 57 000 s, rounded up: 48 h
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000,
                                                   "factor": 3})
    camps = B.campaigns()
    probe = camps["timeout_probe_v2"]
    note = lambda built: B.closed_conditions(built)["timeout_measured"]["note"]  # noqa: E731
    # the campaigns that pin a setting are the fidelity variants; without them the note names no pinned setting,
    # and without lam_v2 and lam_real_v2 too no fixed sampling schedule, and without inherit_v2 no child
    # initialisation
    unpinned = {n: c for n, c in camps.items() if not c["protocol"].get("pins")}
    assert set(camps) - set(unpinned) == {v for v, (_, setting) in B.VARIANT_CAMPAIGNS.items() if setting == "pins"}
    assert ("the streams, arms, tuner seeds, fixed sampling schedules and child initialisations it did not run (the "
            "fixed lams 0.05 of lam_v2 and 0.05 of lam_real_v2; the child initialisation inherit of inherit_v2), and "
            "the load of a full machine, since") in note(unpinned)
    assert "pin" not in note(unpinned)
    bare = {n: c for n, c in unpinned.items()
            if c["protocol"].get("lam") is None and c["protocol"].get("child_init", "fresh") == "fresh"}
    assert set(unpinned) - set(bare) == {"lam_v2", "lam_real_v2", "inherit_v2"}
    assert "the streams, arms and tuner seeds it did not run, and the load of a full machine, since" in note(bare)
    assert "fixed lam" not in note(bare) and "pin" not in note(bare) and "child initialisation" not in note(bare)
    # a pin the probe's own protocol carries is one it ran, and so is a lam it runs under
    pinning = {**camps, "timeout_probe_v2": {**probe, "protocol": {**probe["protocol"],
                                                                   "pins": ["BIRCH.n_macro_clusters=20"]}}}
    assert ("the streams, arms, tuner seeds, pinned settings, fixed sampling schedules and child initialisations it "
            "did not run (the pins BIRCH.n_macro_clusters=5 of fidelity_v2_birch_global5 and "
            "HPStreamStableLabels.n_samples_init=2000 of fidelity_v2_hpstream_init2000; the fixed lams 0.05 of lam_v2 "
            "and 0.05 of lam_real_v2; the child initialisation inherit of inherit_v2), and the load of a full machine, "
            "since") in note(pinning)
    lam_run = {**camps, "timeout_probe_v2": {**probe, "protocol": {**probe["protocol"], "lam": B.LAM_FIXED}}}
    assert "fixed" not in note(lam_run)
    assert "tuner seeds, pinned settings and child initialisations it did not run (the pins" in note(lam_run)
    # and so is a child initialisation it runs under (on an algorithm with a rule: run refuses the others)
    init_run = {**camps, "timeout_probe_v2": {**probe, "protocol": {**probe["protocol"], "child_init": "inherit"},
                                              "groups": [{**probe["groups"][0], "algos": ["DBSTREAM"]}]}}
    assert "child initialisation" not in note(init_run)
    assert "tuner seeds, pinned settings and fixed sampling schedules it did not run (the pins" in note(init_run)
    one = {**camps, "timeout_probe_v2": {**probe, "arms": ["confstream"],
                                         "groups": [{**probe["groups"][0], "algos": ["DBSTREAM"]}]}}
    assert "since the probe runs 1 job: once fewer of them are left than there are workers" in note(one)


def test_the_note_of_a_measurement_reads_the_probe_group_by_group_and_the_dir_it_names_as_a_path(monkeypatch):
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)                  # 3 x 57 000 s, rounded up: 48 h
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    probe_dir = f"{B.OUT}/timeout_probe_v2"
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": probe_dir, "longest_s": 57000, "factor": 3})
    camps = B.campaigns()
    # a probe of two groups: the first with a stream, an arm and a tuner seed of its own, the second on every stream
    # and arm of the campaign with two tuner seeds
    probe = {**camps["timeout_probe_v2"], "folds": ["covtype", "kdd99"],
             "arms": ["confstream", "frozen_prefix_matched", "default"],
             "groups": [{"name": "own", "algos": ["DBSTREAM"], "folds": ["kdd99"], "arms": ["default"],
                         "tuner_seeds": [101]},
                        {"name": "every", "algos": ["CluStream", "BIRCH"], "tuner_seeds": [101, 102]}]}
    K.check_config(probe)
    built = {**camps, "timeout_probe_v2": probe}
    with contextlib.redirect_stdout(io.StringIO()):
        jobs = K.inventory(probe, Path(probe["out_dir"]))["jobs"]
    # the jobs as the campaign plans them: the fixed arm on a real stream runs once per fixed model seed, or once for
    # a deterministic algorithm, not once per tuner seed
    assert len(jobs) < sum(len(g["algos"]) * len(g.get("folds", probe["folds"])) * len(g.get("arms", probe["arms"]))
                           * len(g["tuner_seeds"]) for g in probe["groups"])
    # the streams and arms in the order the probe's jobs first run them, and every tuner seed of either group
    first = lambda k: [str(x) for x in dict.fromkeys(j[k] for j in jobs if j[k] is not None)]  # noqa: E731
    assert (first("fold"), first("arm"), first("tuner_seed")) == (
        ["kdd99", "covtype"], ["default", "confstream", "frozen_prefix_matched"], ["101", "102"])
    pins = ("the pins BIRCH.n_macro_clusters=5 of fidelity_v2_birch_global5, BIRCH.n_macro_clusters=20 of "
            "fidelity_v2_birch_global20 and HPStreamStableLabels.n_samples_init=2000 of fidelity_v2_hpstream_init2000")
    expected = lambda d: (  # noqa: E731
        f"timeout_s is 3 x the longest job of {d} (57000 s), rounded up to an hour; the factor covers what the "
        f"measurement does not hold: the streams, arms, tuner seeds, pinned settings, fixed sampling schedules and "
        f"child initialisations it did not run ({pins}; the fixed lams 0.05 of lam_v2 and 0.05 of lam_real_v2; the "
        f"child initialisation inherit of inherit_v2), and "
        f"the load of a full machine, since the probe runs {len(jobs)} jobs: once fewer of them are left than there "
        "are workers, those still running have idle workers beside them, where a campaign of many more jobs than "
        f"workers keeps every worker busy for nearly all of its run. {d} is the out dir of the campaign "
        "timeout_probe_v2, which runs 3 algorithms on the streams kdd99 and covtype under the arms default, "
        "confstream and frozen_prefix_matched, with tuner seeds 101 and 102 and full_v2's protocol")
    assert B.closed_conditions(built)["timeout_measured"]["note"] == expected(probe_dir)
    # a stream of the campaign that no group runs is not named: the second group given streams of its own
    idle = {**probe, "folds": ["covtype", "kdd99", "electricity"],
            "groups": [probe["groups"][0], {**probe["groups"][1], "folds": ["covtype", "kdd99"]}]}
    K.check_config(idle)
    assert B.closed_conditions({**camps, "timeout_probe_v2": idle})["timeout_measured"]["note"] == expected(probe_dir)
    # the probe's dir spelled absolutely, or with a leading ./ and a trailing /, is the probe's dir
    for spelled in (str(B.ROOT / probe_dir), f"./{probe_dir}/"):
        monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": spelled, "longest_s": 57000, "factor": 3})
        assert B.closed_conditions(built)["timeout_measured"]["note"] == expected(spelled), spelled


def test_the_way_out_that_makes_the_measurement_again_passes_the_check_at_each_of_its_steps(
        tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    monkeypatch.setattr(B, "ROOT", tmp_path / "mine")

    def check(placeholders, m, timeout_s, timeout_source):
        """The files regenerated under these values of build_v2.py, then --check: its exit code and what it printed."""
        monkeypatch.setitem(B.DECLARED, "placeholders", placeholders)
        monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", m)
        monkeypatch.setitem(B.OPERATIONAL, "timeout_s", timeout_s)
        monkeypatch.setitem(B.OPERATIONAL, "timeout_source", timeout_source)
        assert B.main([]) == 0
        capsys.readouterr()
        return B.main(["--check"]), capsys.readouterr().out

    m = {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000.5, "factor": 3}
    measured = "3 x the longest job of the timeout probe, rounded up"
    before = (172800, f"48 h, a projection; {B.TIMEOUT_PLACEHOLDER_WORDS} by the measurement")
    # the lock day's tree (the list empty, 3 x 57 000.5 s rounded up: 48 h), its measured dir then changed by hand
    d = _measured_dir(m, longest_s=56000.0)
    code, out = check([], m, 172800, measured)
    assert code == 1 and "to go on:" in out and "list one entry in it again, one that names a key of DECLARED" in out
    # the entry the way out names is one test_every_placeholder_names_a_key_of_the_declared_analysis accepts
    assert "such as 'headroom.gap'" in out and "gap" in B.DECLARED["headroom"]
    # the dir to rename is the one --phase probe makes, also for a measurement of another dir
    code, out = check([], {**m, "from": f"{B.OUT}/elsewhere"}, 172800, measured)
    assert code == 1 and f"rename the timeout probe's dir ({B.OUT}/timeout_probe_v2) by hand" in out
    # set back to None with the list still empty: the check refuses it, so the first step lists an entry again
    code, out = check([], None, *before)
    assert code == 1 and out.startswith("the declared analysis lists no placeholder any more")
    assert check(["headroom.gap"], None, *before) == (
        0, f"the {len(B.files())} files in {tmp_path} are what the generator writes\n")
    # the probe's dir renamed by hand: --phase probe would pass its first step and make the dir again
    d.rename(d.with_name("timeout_probe_v2.first"))
    assert check(["headroom.gap"], None, *before)[0] == 0
    _measured_dir(m, longest_s=56000.0)
    # the new measurement filled in (3 x 56 000 s, rounded up: 47 h), and only then the list emptied
    assert check(["headroom.gap"], {**m, "longest_s": 56000.0}, 169200, measured)[0] == 0
    assert check([], {**m, "longest_s": 56000.0}, 169200, measured)[0] == 0


def test_every_dir_the_plan_reads_beside_a_base_ran_its_protocol_but_for_the_key_it_differs_in_and_logging():
    """The variant reading compares what run rows carry (``readings_v2.VARIANT_PROTOCOL``); what no row carries is
    compared here, where it is stated. For each variant step of the plan, the protocol of the campaign config (the
    step's override merged in) whose out dir is its ``--variant`` equals the protocol of the one whose out dir is its
    ``--base`` in every key but the one the step names in ``--differs-in``, which differs, and the logging switches
    of ``readings_v2.VARIANT_NOT_COMPARED``."""
    plan = runall.load_plan(DIR / "v2_all.json")
    protocols: dict[str, set] = {}
    for s in plan["steps"]:
        if "campaign" in s:
            cfg = runall.merge(json.loads((C.REPO_ROOT / s["campaign"]).read_text(encoding="utf-8")),
                               s.get("override") or {})
            protocols.setdefault(cfg["out_dir"], set()).add(json.dumps(cfg["protocol"], sort_keys=True))
    kinds = {k: kind for k, (kind, _) in RV.VARIANT_NOT_COMPARED.items()}
    logging = {k for k, kind in kinds.items() if kind == "logging"}
    # the campaign keys the comparison leaves out: shadow members, snapshot readings and member logs, nothing else
    keys = {k for texts in protocols.values() for text in texts for k in json.loads(text)}
    expected = {"shadow_size", "snapshot_eval", "log_members"}
    assert logging & keys == expected, (
        f"logging keys no campaign of the plan holds any more: {sorted(expected - keys) or 'none'}; logging keys of "
        f"readings_v2.VARIANT_NOT_COMPARED a campaign holds that this test does not name: "
        f"{sorted((logging & keys) - expected) or 'none'}")

    def differ(a: dict, b: dict) -> set:
        return {k for k in {*a, *b} - logging if a.get(k, "<absent>") != b.get(k, "<absent>")}

    def arg(step: dict, flag: str) -> str:
        return step["args"][step["args"].index(flag) + 1]

    steps = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_v2" and s["args"][0] == "variant"]
    assert steps
    for s in steps:
        for flag in ("--base", "--variant"):
            assert len(protocols[arg(s, flag)]) == 1, (s["name"], flag)     # the stages of one dir share a protocol
        base, variant = (json.loads(next(iter(protocols[arg(s, flag)]))) for flag in ("--base", "--variant"))
        assert differ(base, variant) == {arg(s, "--differs-in")}, s["name"]
        # a setting no run row carries is compared by the assertion above alone: each is a key of the campaigns'
        # protocol, and the variant reading neither compares nor keys on it
        off_rows = {k for k, kind in kinds.items() if kind == "not on rows"}
        assert off_rows and off_rows <= set(base) & set(variant), s["name"]
        assert not off_rows & {*RV.VARIANT_PROTOCOL, *RV.VARIANT_KEY}, s["name"]


# --- lam_v2: two arms of e8_factorial on its late streams under a fixed lam (plan 5, task 3) -------------------

def test_lam_v2_runs_two_arms_of_e8_on_its_late_streams_under_confstreams_fixed_lam():
    from collections import Counter

    from benchmark.tuning.confstream import EnsembleConfig

    cfg, e8 = (K.load_config(DIR / f"{n}.json") for n in ("lam_v2", "e8_factorial"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert (inv["n_runnable"], inv["n_skipped"]) == (3840, 0) == (24 * 8 * 10 * 2, 0)
    assert cfg["arms"] == ["confstream", "frozen_prefix"]
    assert inv["by_arm"] == {"confstream": 1920, "frozen_prefix": 1920}
    # the streams of e8's half fraction whose change comes late, and only those: eight of each drift type, six of
    # each mechanism and of each difficulty
    designs = {f: RV.design_of(f) for f in e8["folds"]}
    late = [f for f, d in designs.items() if d is not None and d["timing"] == "late"]
    assert cfg["folds"] == B.lam_folds() == late and {j["fold"] for j in inv["jobs"]} == set(late)
    assert len([d for d in designs.values() if d is not None]) == 48 and len(late) == 24
    count = lambda factor: Counter(designs[f][factor] for f in late)  # noqa: E731
    assert count("type") == {"abrupt": 8, "gradual": 8, "recurring": 8}
    assert set(count("mechanism").values()) == {6} and len(count("mechanism")) == 4
    assert set(count("difficulty").values()) == {6} and len(count("difficulty")) == 4
    # every algorithm but the implementation variants; e8's ten realisations as tuner seeds
    assert {j["algo"] for j in inv["jobs"]} == set(B.ALGOS) - set(C.IMPL_VARIANTS) and len(inv["by_algo"]) == 8
    assert {j["seed"] for j in inv["jobs"]} == set(B.SYNTH_SEEDS) and len(B.SYNTH_SEEDS) == 10
    assert [g["tuner_seeds"] for g in cfg["groups"]] == [B.SYNTH_SEEDS]
    # e8's protocol in every key but lam, which is fixed at confStream's published value (EnsembleConfig's default)
    assert cfg["protocol"]["lam"] == B.LAM_FIXED == EnsembleConfig().lam == 0.05 and e8["protocol"]["lam"] is None
    assert {k: v for k, v in cfg["protocol"].items() if k != "lam"} == {k: v for k, v in e8["protocol"].items()
                                                                       if k != "lam"}
    assert "reference" not in cfg
    argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
    assert argv[argv.index("--lam") + 1] == "0.05" and "--lam" not in K.run_argv(e8, e8["groups"][0], Path("x"), 1)
    # what the rule gives on these streams, as run computes it: a generated stream is made at the cap
    n = len(C.load_fold(late[0], n_samples=cfg["protocol"]["n_samples"]))
    assert B.LAM_RULE == C.lambda_for(n // cfg["protocol"]["h"], cfg["protocol"]["half_life_frac"]) == 0.1
    windows = n // cfg["protocol"]["h"]
    assert f"a fixed lam of {B.LAM_FIXED} (confStream's published value" in cfg["description"]
    assert f"which gives {B.LAM_RULE} on these streams of {windows} windows" in cfg["description"]
    assert "the 24 streams of e8_factorial's half fraction whose change comes late" in cfg["description"]
    # what it measures on streams of one length: the rule's value varies with the length on the real streams alone
    real = [C.lambda_for(B.STREAM_WINDOWS[f] + 1, cfg["protocol"]["half_life_frac"]) for f in C.REAL_FOLDS_V2]
    assert (min(real), max(real)) == (0.1, 0.5)
    assert ("the campaign measures how much a result depends on the value of lam (0.05 against 0.1) on streams of one "
            "length, and does not by itself show whether a schedule needs the stream's length, which varies only "
            "among the real streams (the rule gives from 0.1 to 0.5 there), none of which it runs: lam_real_v2 runs "
            "the same two arms under the same fixed lam on every real stream whose length moved the rule off 0.1, its "
            "value at the cap (build_v2.lam_real_folds); read there, a difference does not by itself show that the "
            "schedule needs the length. lam_v2 runs the 24 streams of e8_factorial's half fraction whose change comes "
            "late") in cfg["description"]
    # the one row of e8's factor table on the same streams; the crossing the other rows do not share
    pairs = lambda ds: Counter((d["mechanism"], d["difficulty"]) for d in ds)  # noqa: E731
    assert sorted(set(pairs(designs[f] for f in late).values())) == [1, 2]
    assert set(pairs(d for d in designs.values() if d is not None).values()) == {3}
    assert ("to be set beside the row timing = late of e8_factorial's (its step 'factor effects'), the only row there "
            "that stands on the same streams") in cfg["description"]
    assert ("(1 or 2 streams per pair of a mechanism of change and a difficulty, where e8_factorial's 48 factorial "
            "streams hold 3 of each pair)") in cfg["description"]
    assert "No step gives a paired interval for the change in gain between the two schedules." in cfg["description"]
    assert "No prefix-identity check is made on lam_v2" in cfg["description"]


def test_every_job_of_lam_v2_has_its_twin_in_e8_factorial_and_differs_from_it_in_lam_alone():
    from conf_pipeline import run as R

    cfg, e8 = (K.load_config(DIR / f"{n}.json") for n in ("lam_v2", "e8_factorial"))
    # the same algorithm, stream, arm, seed and model seed
    assert _inventory(cfg) <= _inventory(e8) and len(_inventory(cfg)) == 3840

    def planned(c):
        out = {}
        for g in c["groups"]:
            args = R.build_parser().parse_args(K.run_argv(c, g, Path(c["out_dir"]), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                jobs = R.plan_jobs(args)[0]
            out.update({K.job_key(j): j for j in jobs})
        return out

    mine, theirs = planned(cfg), planned(e8)
    # a job is what the child reads (run_one): its twin differs in lam and in the paths of its logs alone
    paths = {"member_log", "lifecycle_log", "shadow_log", "prediction_log"}
    differ = {k for key, job in mine.items() for k in {*job, *theirs[key]} - paths
              if job.get(k) != theirs[key].get(k)}
    assert differ == {"lam"}
    assert {j["lam"] for j in mine.values()} == {B.LAM_FIXED} and {theirs[k]["lam"] for k in mine} == {None}


def test_lam_v2_is_read_beside_e8_factorial_and_by_factors_after_the_fidelity_variants_and_before_the_budgets():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    e8, lam = f"{B.OUT}/e8_factorial", f"{B.OUT}/lam_v2"
    real = ["lam_v2 runs", "lam_v2 beside e8_factorial", "lam_v2 factor effects"]
    at = names.index(real[0])
    assert names[at - 1] == "fidelity_v2_hpstream_init2000 beside full_v2" and names[at:at + 3] == real
    # then its twin on the real streams, then inherit_v2 (its runs and two readings), then the budgets
    assert names[at + 3] == "lam_real_v2 runs" and names[at + 5] == "inherit_v2 runs"
    assert names[at + 8] == f"budgets_v2 {B.RUN_BUDGETS[0]}"
    assert steps["lam_v2 runs"] == {"name": "lam_v2 runs", "campaign": "conf_pipeline/campaigns/lam_v2.json",
                                    "stage": "runs", "phase": "run"}
    assert steps["lam_v2 beside e8_factorial"] == {
        "name": "lam_v2 beside e8_factorial", "module": "conf_pipeline.readings_v2", "blocking": False,
        "args": ["variant", "--base", e8, "--variant", lam, "--differs-in", "lam", "--strict"], "reads": [e8, lam],
        "phase": "run"}
    assert steps["lam_v2 factor effects"] == {
        "name": "lam_v2 factor effects", "module": "conf_pipeline.readings_v2", "blocking": False,
        "args": ["factors", "--out-dir", lam], "reads": [lam], "phase": "run"}
    # e8's own reading of the factors, which this one is set beside, reads e8's dir under another name
    assert steps["factor effects"]["args"] == ["factors", "--out-dir", e8]
    # the trials, blocking, after e8's miniature: the real steps' arguments with the miniatures' dirs
    trials = ["preflight lam_v2 runs", "preflight lam_v2 beside e8_factorial", "preflight lam_v2 factor effects"]
    pre = names.index(trials[0])
    assert names[pre:pre + 3] == trials and names.index("preflight e8_factorial runs") < pre
    assert names[pre - 1] == "preflight fidelity_v2_hpstream_init2000 beside full_v2"
    assert steps[trials[0]]["require_ok"] is True and steps[trials[0]]["config_name"] == "preflight_lam_v2"
    mini = {e8: f"{B.OUT}/_preflight/e8_factorial", lam: f"{B.OUT}/_preflight/lam_v2"}
    for trial, name in zip(trials[1:], real[1:]):
        t, r = steps[trial], steps[name]
        assert "blocking" not in t and t["phase"] == "prelock" and t["module"] == r["module"]
        assert t["args"] == [mini.get(a, a) for a in r["args"]] and t["reads"] == [mini[d] for d in r["reads"]]
    assert B.VARIANT_CAMPAIGNS["lam_v2"] == ("e8_factorial", "lam")
    assert "lam_v2" not in (*B.NO_MINIATURE, *B.CONTRAST_CAMPAIGNS, *B.FAMILY_CAMPAIGNS)


def test_the_lam_v2_miniature_runs_the_late_streams_of_e8s_miniature_under_both_arms_on_its_tuner_seeds():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    cfg, e8 = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("lam_v2", "e8_factorial"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e8_inv = (K.inventory(c, Path(c["out_dir"])) for c in (cfg, e8))
    # its streams are late ones that e8's miniature runs under both of its arms
    assert cfg["folds"] == ["fd_abrupt_location_imbalance_late"] and set(cfg["folds"]) <= set(B.lam_folds())
    for f in cfg["folds"]:
        assert {j["arm"] for j in e8_inv["jobs"] if j["fold"] == f} >= set(cfg["arms"]), f
    # on the tuner seeds of e8's miniature, so that every run of the trial pairs
    assert {j["tuner_seed"] for j in inv["jobs"]} == {j["tuner_seed"] for j in e8_inv["jobs"]} - {None} == {101, 102}
    assert _inventory(cfg) <= _inventory(e8)
    assert (inv["n_runnable"], inv["n_skipped"]) == (8 * 1 * 2 * 2, 0) == (32, 0)
    # the miniature keeps the fixed lam (its protocol merges into the campaign's), e8's runs under the rule
    assert cfg["protocol"]["lam"] == B.LAM_FIXED and e8["protocol"]["lam"] is None
    assert {k: v for k, v in cfg["protocol"].items() if k != "lam"} == {k: v for k, v in e8["protocol"].items()
                                                                       if k != "lam"}
    assert C.lambda_for(cfg["protocol"]["n_samples"] // cfg["protocol"]["h"]) == 1.0 != B.LAM_FIXED


def test_the_factors_reading_reads_every_stream_of_lam_v2_by_its_factors_and_writes_the_other_tables_empty(tmp_path):
    import pandas as pd

    cfg = K.load_config(DIR / "lam_v2.json")
    assert all(RV.design_of(f) is not None and not RV.is_stationary_control(f)
               and RV.same_identity_design(f) is None for f in cfg["folds"])
    # the reading through its command line, on a dir of late streams alone, two arms and no control
    rows = [{"kind": "run", "algo": a, "fold": f, "seed": seed, "arm": arm, "status": "ok", "model_seed": 201,
             "config_id": None, RV.METRIC: 0.6 if arm == "confstream" else 0.5, "n_switches": 2}
            for a in cfg["groups"][0]["algos"][:2] for f in cfg["folds"] for seed in (101, 102) for arm in cfg["arms"]]
    out = tmp_path / "lam_v2"
    out.mkdir()
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    RV.main(["factors", "--out-dir", str(out)])
    rep = out / "report" / "readings_v2" / "factors"
    effects = pd.read_csv(rep / "effects.csv")
    assert effects.groupby("factor")["n_streams"].sum().to_dict() == dict.fromkeys(RV.FACTORS, 24)
    assert effects[effects["factor"] == "timing"]["level"].tolist() == ["late"]
    assert effects["gain"].tolist() == pytest.approx([0.1] * len(effects))
    md = (rep / "factors.md").read_text(encoding="utf-8")
    assert md.count("(no rows)") == 2 and "## stationary\n\n(no rows)" in md and "## same_identity\n\n(no rows)" in md
    assert "IMPL_VARIANTS" not in md


# --- lam_real_v2: lam_v2's two arms and fixed lam on the real streams where the rule differs most from it -----------

def _real_rule() -> dict:
    """The rule's value on each real stream, as run computes it: n / h windows, the last one numbered n / h - 1."""
    return {f: C.lambda_for(B.STREAM_WINDOWS[f] + 1, B.PROTOCOL["half_life_frac"]) for f in C.REAL_FOLDS_V2}


def test_lam_real_v2_runs_every_real_stream_whose_length_moved_the_rule_off_its_value_at_the_cap():
    rule = _real_rule()
    cap = B.PROTOCOL["n_samples"] // B.PROTOCOL["h"]
    assert (cap, B.LAM_RULE, B.LAM_FIXED) == (100, 0.1, 0.05) and not hasattr(B, "LAM_REAL_MIN_RATIO")
    # the eight streams, in the protocol's order, and their values
    folds = B.lam_real_folds()
    assert folds == ["insects_abrupt_balanced", "insects_gradual_balanced", "insects_incremental_balanced",
                     "insects_incremental_abrupt_balanced", "insects_incremental_reoccurring_balanced", "electricity",
                     "shuttle", "rialto"]
    assert folds == [f for f in C.REAL_FOLDS_V2 if f in folds] == [f for f in B.REAL if f in folds]
    assert {f: rule[f] for f in folds} == {
        "insects_abrupt_balanced": 0.2, "insects_gradual_balanced": 0.5, "insects_incremental_balanced": 1 / 6,
        "insects_incremental_abrupt_balanced": 0.125, "insects_incremental_reoccurring_balanced": 0.125,
        "electricity": 0.25, "shuttle": 0.2, "rialto": 0.125}
    assert [B.STREAM_WINDOWS[f] + 1 for f in folds] == [52, 24, 57, 79, 79, 45, 49, 82]
    # each of them ends before the cap and the rule gives more than at the cap there; the five others reach the cap,
    # where the rule gives LAM_RULE whatever the stream's own length: the two ways of putting the cut agree
    left = [f for f in B.REAL if f not in folds]
    assert left == ["covtype", "kdd99", "insects_abrupt_imbalanced", "insects_gradual_imbalanced", "sensor"]
    assert all(B.STREAM_WINDOWS[f] + 1 < cap and rule[f] > B.LAM_RULE for f in folds)
    assert all(B.STREAM_WINDOWS[f] + 1 == cap and rule[f] == B.LAM_RULE for f in left)
    # the ratios to the fixed value, the largest on insects_gradual_balanced; lam_v2's streams at 2
    ratios = {f: rule[f] / B.LAM_FIXED for f in folds}
    assert (min(ratios.values()), max(ratios.values()), max(ratios, key=ratios.get)) == (
        2.5, 10.0, "insects_gradual_balanced")
    assert B.LAM_RULE / B.LAM_FIXED == 2.0
    # four source blocks: every INSECTS variant is one
    assert list(dict.fromkeys(C.source_block(f) for f in folds)) == ["insects", "electricity", "shuttle", "rialto"]
    assert [C.source_block(f) for f in folds].count("insects") == 5


def test_lam_real_v2_runs_two_arms_of_e3_on_those_streams_under_the_fixed_lam_with_e3s_seeds_and_protocol():
    cfg, e3 = (K.load_config(DIR / f"{n}.json") for n in ("lam_real_v2", "e3_mechanism_v2"))
    # K.load_config runs check_config, which accepts it (and test_every_campaign_loads_and_plans loads every file)
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert (inv["n_runnable"], inv["n_skipped"]) == (640, 0) == (8 * 8 * 5 * 2, 0)
    assert cfg["arms"] == ["confstream", "frozen_prefix"]
    assert inv["by_arm"] == {"confstream": 320, "frozen_prefix": 320}
    assert cfg["folds"] == B.lam_real_folds() and {j["fold"] for j in inv["jobs"]} == set(B.lam_real_folds())
    assert len(cfg["folds"]) == 8 and set(cfg["folds"]) <= set(e3["folds"])
    # every algorithm but the implementation variants; e3's five tuner seeds of the real streams
    assert {j["algo"] for j in inv["jobs"]} == set(B.ALGOS) - set(C.IMPL_VARIANTS) and len(inv["by_algo"]) == 8
    assert {j["seed"] for j in inv["jobs"]} == set(B.REAL_SEEDS) and len(B.REAL_SEEDS) == 5
    assert [(g["name"], g["tuner_seeds"]) for g in cfg["groups"]] == [("real_five_tuner_seeds", B.REAL_SEEDS)]
    assert next(g for g in e3["groups"] if g["name"] == "real_five_tuner_seeds")["tuner_seeds"] == B.REAL_SEEDS
    # e3's protocol in every key but lam, which is lam_v2's fixed value; no reference block
    assert cfg["protocol"]["lam"] == B.LAM_FIXED == K.load_config(DIR / "lam_v2.json")["protocol"]["lam"]
    assert e3["protocol"]["lam"] is None
    assert {k: v for k, v in cfg["protocol"].items() if k != "lam"} == {k: v for k, v in e3["protocol"].items()
                                                                       if k != "lam"}
    assert "reference" not in cfg
    argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
    assert argv[argv.index("--lam") + 1] == "0.05" and "--lam" not in K.run_argv(e3, e3["groups"][0], Path("x"), 1)


def test_every_job_of_lam_real_v2_has_its_twin_in_e3_mechanism_v2_and_differs_from_it_in_lam_alone():
    from conf_pipeline import run as R

    cfg, e3 = (K.load_config(DIR / f"{n}.json") for n in ("lam_real_v2", "e3_mechanism_v2"))
    # the same algorithm, stream, arm, seed and model seed
    assert _inventory(cfg) <= _inventory(e3) and len(_inventory(cfg)) == 640

    def planned(c):
        out = {}
        for g in c["groups"]:
            args = R.build_parser().parse_args(K.run_argv(c, g, Path(c["out_dir"]), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                jobs = R.plan_jobs(args)[0]
            out.update({K.job_key(j): j for j in jobs})
        return out

    mine, theirs = planned(cfg), planned(e3)
    # a job is what the child reads (run_one): its twin differs in lam and in the paths of its logs alone
    paths = {"member_log", "lifecycle_log", "shadow_log", "prediction_log"}
    differ = {k for key, job in mine.items() for k in {*job, *theirs[key]} - paths
              if job.get(k) != theirs[key].get(k)}
    assert differ == {"lam"}
    assert {j["lam"] for j in mine.values()} == {B.LAM_FIXED} and {theirs[k]["lam"] for k in mine} == {None}


def test_lam_real_v2_is_read_beside_e3_mechanism_v2_right_after_lam_v2_and_tried_on_the_two_miniatures():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    e3, lam = f"{B.OUT}/e3_mechanism_v2", f"{B.OUT}/lam_real_v2"
    real = ["lam_real_v2 runs", "lam_real_v2 beside e3_mechanism_v2"]
    at = names.index(real[0])
    # right after lam_v2 and its readings, before inherit_v2 and the budgets; no factors reading (no design factors on
    # real streams)
    assert names[at - 3:at] == ["lam_v2 runs", "lam_v2 beside e8_factorial", "lam_v2 factor effects"]
    assert names[at:at + 2] == real and names[at + 2] == "inherit_v2 runs"
    assert names.index(f"budgets_v2 {B.RUN_BUDGETS[0]}") == at + 5
    assert [n for n in names if "lam_real_v2" in n] == ["preflight lam_real_v2 runs",
                                                         "preflight lam_real_v2 beside e3_mechanism_v2", *real]
    assert steps[real[0]] == {"name": real[0], "campaign": "conf_pipeline/campaigns/lam_real_v2.json",
                              "stage": "runs", "phase": "run"}
    assert steps[real[1]] == {
        "name": real[1], "module": "conf_pipeline.readings_v2", "blocking": False,
        "args": ["variant", "--base", e3, "--variant", lam, "--differs-in", "lam", "--strict"], "reads": [e3, lam],
        "phase": "run"}
    assert steps[real[1]]["args"] == B.variant_args("lam_real_v2")
    assert names.index("e3_mechanism_v2 runs") < at
    # the trials, blocking, right after lam_v2's and after e3's miniature: the real step's arguments with the
    # miniatures' dirs
    trials = ["preflight lam_real_v2 runs", "preflight lam_real_v2 beside e3_mechanism_v2"]
    pre = names.index(trials[0])
    assert names[pre - 1] == "preflight lam_v2 factor effects" and names[pre:pre + 2] == trials
    assert names.index("preflight e3_mechanism_v2 runs") < pre < names.index("full_v2 runs")
    assert steps[trials[0]]["require_ok"] is True and steps[trials[0]]["config_name"] == "preflight_lam_real_v2"
    mini = {e3: f"{B.OUT}/_preflight/e3_mechanism_v2", lam: f"{B.OUT}/_preflight/lam_real_v2"}
    t, r = steps[trials[1]], steps[real[1]]
    assert "blocking" not in t and t["phase"] == "prelock" and t["module"] == r["module"]
    assert t["args"] == [mini.get(a, a) for a in r["args"]] == B.variant_args("lam_real_v2", f"{B.OUT}/_preflight")
    assert t["reads"] == [mini[d] for d in r["reads"]]
    # the variant campaigns in the order the plan runs them: the twin right after lam_v2, then inherit_v2
    assert B.VARIANT_CAMPAIGNS["lam_real_v2"] == ("e3_mechanism_v2", "lam")
    assert list(B.VARIANT_CAMPAIGNS)[-3:] == ["lam_v2", "lam_real_v2", "inherit_v2"]
    assert list(B.campaigns()).index("lam_real_v2") == list(B.campaigns()).index("lam_v2") + 1
    assert "lam_real_v2" not in (*B.NO_MINIATURE, *B.CONTRAST_CAMPAIGNS, *B.FAMILY_CAMPAIGNS)


def test_the_lam_real_v2_miniature_runs_the_real_streams_of_e3s_miniature_under_both_arms_on_its_tuner_seeds():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    cfg, e3 = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("lam_real_v2", "e3_mechanism_v2"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e3_inv = (K.inventory(c, Path(c["out_dir"])) for c in (cfg, e3))
    # the real streams of e3's miniature, which runs none of the campaign's own streams, under every arm of e3
    assert cfg["folds"] == [f for f in e3["folds"] if f in C.REAL_FOLDS_V2] == ["covtype"]
    assert not set(e3["folds"]) & set(B.lam_real_folds())
    assert cfg["arms"] == ["confstream", "frozen_prefix"]
    for f in cfg["folds"]:
        assert {j["arm"] for j in e3_inv["jobs"] if j["fold"] == f} >= set(cfg["arms"]), f
    # on the tuner seeds of e3's miniature, so that every run of the trial pairs
    assert [g["tuner_seeds"] for g in cfg["groups"]] == [B.PREFLIGHT_SEEDS_SPLIT]
    assert {j["tuner_seed"] for j in inv["jobs"]} == {j["tuner_seed"] for j in e3_inv["jobs"]} - {None} == {101, 102}
    assert _inventory(cfg) <= _inventory(e3)
    assert (inv["n_runnable"], inv["n_skipped"]) == (1 * 8 * 2 * 2, 0) == (32, 0)
    # the miniature keeps the fixed lam (its protocol merges into the campaign's), e3's runs under the rule, which
    # gives one value on every stream of a miniature (each is cut to the same length): 1.0
    assert cfg["protocol"]["lam"] == B.LAM_FIXED and e3["protocol"]["lam"] is None
    assert {k: v for k, v in cfg["protocol"].items() if k != "lam"} == {k: v for k, v in e3["protocol"].items()
                                                                       if k != "lam"}
    assert C.lambda_for(cfg["protocol"]["n_samples"] // cfg["protocol"]["h"]) == 1.0 != B.LAM_FIXED


def test_the_plans_counts_with_the_twin_as_the_runbook_states_them():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = plan["steps"]
    of = lambda phase: [s for s in steps if s["phase"] == phase]  # noqa: E731
    pre, run = of("prelock"), of("run")
    # prelock: the two prechecks, the miniatures' stages, the trials on them, the two label reach steps, the repeat
    # sample (two runs and their check)
    minis = [s for s in pre if s["name"].startswith("preflight ") and "campaign" in s]
    trials = [s for s in pre if s["name"].startswith("preflight ") and "campaign" not in s]
    assert (len(minis), len(trials)) == (15, 28)
    assert len(pre) == 2 + len(minis) + len(trials) + 2 + 3 == 50
    # run: the campaign stages, the two checks on full_v2's own run, the readings and reports, the release
    stages = [s for s in run if "campaign" in s]
    checks = {"challenger timing audit", "partition identity on the run"}
    readings = [s for s in run if "module" in s and s["name"] not in checks | {"release"}]
    assert (len(stages), len(readings)) == (21, 41)
    assert len(run) == len(stages) + len(checks) + len(readings) + 1 == 65
    assert len(steps) == len(pre) + len(of("probe")) + len(run) == 50 + 4 + 65 == 119


def test_the_texts_on_lam_point_from_lam_v2_to_its_twin_on_the_real_streams():
    lam_v2, twin = (K.load_config(DIR / f"{n}.json")["description"] for n in ("lam_v2", "lam_real_v2"))
    # the tails the list states: the windows from tail_start on, as run reads the tail (lag_ari_win_tail_mean)
    tail_from = C.tail_start(B.PROTOCOL["freeze_after_window"])
    assert tail_from == 22 and [B.STREAM_WINDOWS[f] - tail_from + 1 for f in B.lam_real_folds()] == [
        30, 2, 35, 57, 57, 23, 27, 60]
    # the twin's description: what it runs, on which streams and why, what a reading of it can show, beside what it is
    # read, and its limits
    assert twin.startswith(
        "One fixed sampling schedule, not told the stream's length, beside the protocol's rule, which is told it, on "
        "every real stream whose length moved the rule off its value at the cap, outside the declared families: the "
        "online and frozen-prefix arms under lam_v2's fixed lam of 0.05 in place of the rule, on the 8 real streams "
        "that end before the protocol's cap (100 windows of 1000 observations), so that the rule's value comes from "
        "the stream's own length and differs from the 0.1 it gives at the cap (build_v2.lam_real_folds; "
        "_common.lambda_for of the stream's windows; the windows read after the freeze are those from window 22 on, "
        "the tail whose mean the reading compares): "
        "insects_abrupt_balanced 0.2 (52 windows, 30 of them read after the freeze), "
        "insects_gradual_balanced 0.5 (24 windows, 2 of them read after the freeze), "
        "insects_incremental_balanced 0.167 (57 windows, 35 of them read after the freeze), "
        "insects_incremental_abrupt_balanced 0.125 (79 windows, 57 of them read after the freeze), "
        "insects_incremental_reoccurring_balanced 0.125 (79 windows, 57 of them read after the freeze), "
        "electricity 0.25 (45 windows, 23 of them read after the freeze), "
        "shuttle 0.2 (49 windows, 27 of them read after the freeze) and "
        "rialto 0.125 (82 windows, 60 of them read after the freeze). ")
    assert ("The other 5 real streams reach the cap, so on them the rule gives 0.1, a value set by the cap alone, as "
            "on every generated stream: lam_v2 is its counterpart on generated streams, where every stream has that "
            "one length. A difference here can come from the value of lam alone (the rule gives 2.5 to 10 times the "
            "fixed value on these streams, the most on insects_gradual_balanced, and 2 times on lam_v2's) and does not "
            "by itself show that a schedule needs the length; no difference would show that, on these streams, one not "
            "told the length does as well. lam_real_v2 runs every algorithm but the implementation variants "
            "(_common.IMPL_VARIANTS), which its reading leaves out of its means by stream group, on e3_mechanism_v2's "
            "tuner seeds") in twin
    assert "cannot show" not in twin and "Whether" not in twin and "where the two differ most" not in twin
    assert ("readings_v2 variant --differs-in lam --strict reads it beside e3_mechanism_v2, pairing each run with "
            "its twin there") in twin
    assert ("Its limits: the 8 streams hold 4 source blocks (every INSECTS variant is one block, "
            "_common.source_block), 5 tuner seeds each, and these two arms alone (no default arm and no mechanism "
            "branch); the table by stream group (groups.csv) averages a block's streams for each algorithm first, so "
            "the 5 INSECTS streams weigh together as one of the 4 blocks, and insects_gradual_balanced, where the two "
            "schedules differ most, is read on its own only in the tables that keep the streams apart: cells.csv (per "
            "algorithm, stream and arm) and pairs.csv (per run); no step reads the online-minus-frozen gain under the "
            "fixed lam on these streams, nor gives a paired interval for its change between the two schedules (the "
            "reading compares each arm with its twin).") in twin
    assert "No prefix-identity check is made on lam_real_v2" in twin and "under the protocol's rule" in twin
    # lam_v2's description and the comment on LAM_FIXED point at the twin, and say what a reading of it cannot show
    assert ("none of which it runs: lam_real_v2 runs the same two arms under the same fixed lam on every real stream "
            "whose length moved the rule off 0.1, its value at the cap (build_v2.lam_real_folds); read there, a "
            "difference does not by itself show that the schedule needs the length. lam_v2 runs the 24 streams"
            ) in lam_v2
    source = Path(B.__file__).read_text(encoding="utf-8").splitlines()
    at = next(i for i, line in enumerate(source) if line.startswith("LAM_FIXED = "))
    start = max(i for i in range(at) if not source[i].startswith("#:")) + 1
    comment = " ".join(line[3:] for line in source[start:at])
    assert comment.startswith("The lam lam_v2 and lam_real_v2 run under: confStream's published value")
    assert "an online method" not in comment
    assert comment.endswith("none of which lam_v2 runs; lam_real_v2 runs every real stream whose length moved the "
                            "rule off ``LAM_RULE`` (``lam_real_folds``). lam_real_v2 runs this one value, so a "
                            "difference there can come from the value of lam alone and does not by itself show that a "
                            "schedule needs the length; no difference would show that, on those streams, one not told "
                            "the length does as well.")


# --- small kept sets: two more arms at two small budgets, read against the protocol (plan 5, task 4) -------------

def test_the_two_small_budgets_run_the_kept_sets_beside_the_files_arms_and_the_other_budgets_those_alone():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    own = K.load_config(DIR / "budgets_v2.json")["arms"]
    assert own == ["confstream", "frozen_prefix", "frozen_prefix_matched"]
    assert B.KEPT_SET_ARMS == ["frozen_ensemble", "portfolio_renewal"] and B.KEPT_SET_BUDGETS == ["ec10_5", "ec5_2"]
    assert set(B.KEPT_SET_ARMS) <= set(C.BRANCH_ARMS) & set(B.E3_ARMS) and set(B.KEPT_SET_BUDGETS) < set(B.RUN_BUDGETS)
    # the reading reads every arm a budget runs
    assert set(RV.BUDGET_ARMS) == {*own, *B.KEPT_SET_ARMS} and set(RV.KEPT_SET_ARMS) == set(B.KEPT_SET_ARMS)
    for tag in B.RUN_BUDGETS:
        cfg = K.load_config(runall.step_config(plan, steps[f"budgets_v2 {tag}"]))
        with contextlib.redirect_stdout(io.StringIO()):
            inv = K.inventory(cfg, Path(cfg["out_dir"]))
        kept = tag in B.KEPT_SET_BUDGETS
        assert cfg["arms"] == ([*own, *B.KEPT_SET_ARMS] if kept else own), tag
        assert {k: cfg["protocol"][k] for k in ("e_size", "e_test")} == V.EC_GRID[tag], tag
        assert (inv["n_runnable"], inv["n_skipped"]) == ((6075, 0) if kept else (3645, 0)), tag
        assert inv["by_arm"] == dict.fromkeys(cfg["arms"], 1215), tag
    # what the campaign's description states
    desc = K.load_config(DIR / "budgets_v2.json")["description"]
    assert ("Every budget runs these 3 arms; at ec10_5 and ec5_2 (build_v2.KEPT_SET_BUDGETS) runall also overrides "
            "the arms, to run frozen_ensemble and portfolio_renewal beside them") in desc
    assert ("The protocol's own budget (ec20_10) is not run here: its jobs are e3_mechanism_v2's on all 5 arms, and "
            "the reading takes them from there on every arm a budget runs.") in desc
    assert "three" not in desc


def test_the_quality_cost_step_is_handed_the_reference_budget_and_the_declared_absolute_margin(monkeypatch, tmp_path):
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    real = steps["quality against cost"]
    arg = lambda flag: real["args"][real["args"].index(flag) + 1]  # noqa: E731
    assert arg("--reference") == B.BASE_BUDGET and f"{B.BASE_BUDGET}={B.OUT}/e3_mechanism_v2" in real["args"]
    # the declared absolute equivalence margin, the one the equivalence reading is handed
    eq = steps["full_v2 equivalence"]["args"]
    assert float(arg("--margin")) == B.DECLARED["equivalence"]["absolute"] == float(eq[eq.index("--margin") + 1])
    # one function builds the step and its trial
    assert real == {**B.quality_cost_step(), "phase": "run"} and real["blocking"] is False
    assert steps["preflight quality against cost"] == {**B.quality_cost_step(f"{B.OUT}/_preflight"), "phase": "prelock"}
    # read off the declared file, not typed
    monkeypatch.setitem(B.DECLARED["equivalence"], "absolute", 0.07)
    for root in (B.OUT, f"{B.OUT}/_preflight"):
        assert B.quality_cost_step(root)["args"][-3:] == ["--margin", "0.07", "--strict"]
    # the trial reads the dirs under the root it is given, as its docstring says
    other = B.quality_cost_step("elsewhere")
    assert other["reads"] == ["elsewhere/e3_mechanism_v2", "elsewhere/budgets_v2"]
    assert other["args"][other["args"].index("--out") + 1] == "elsewhere/e3_mechanism_v2"
    # the trial's very arguments on dirs with no run: the reading writes its tables, then --strict fails
    monkeypatch.undo()
    trial = B.quality_cost_step(str(tmp_path))
    for d in trial["reads"]:
        Path(d).mkdir()
    with pytest.raises(SystemExit, match=r"quality_cost has no rows and against_protocol has no rows \(--strict\)"):
        RV.main(trial["args"])
    assert (tmp_path / "e3_mechanism_v2" / "report" / "readings_v2" / "budgets" / "budgets.md").is_file()


def test_the_quality_cost_reading_is_tried_on_the_budgets_miniature_beside_e3s_as_its_reference():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    trial, real = steps["preflight quality against cost"], steps["quality against cost"]
    # blocking (no "blocking" key, as every preflight command), right after the budgets' miniature and after e3's
    assert "blocking" not in trial and trial["phase"] == "prelock" and trial["module"] == real["module"]
    assert names.index("preflight budgets_v2 runs") + 1 == names.index(trial["name"]) == 28
    assert names.index("preflight e3_mechanism_v2 runs") < names.index(trial["name"]) < names.index("full_v2 runs")
    e3, bud = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("e3_mechanism_v2", "budgets_v2"))
    ref, other = (B.budget_name(c["protocol"]) for c in (e3, bud))
    assert (ref, other) == ("ec4_2", "ec2_1")
    assert trial["args"] == ["budgets", "--dirs", f"{ref}={e3['out_dir']}", f"{other}={bud['out_dir']}",
                             "--out", e3["out_dir"], "--reference", ref, *real["args"][-3:]]
    assert trial["reads"] == [e3["out_dir"], bud["out_dir"]]
    # the real step's arguments are laid out alike: the same flags in the same order, the same margin; under
    # --strict both fail when a table they must fill is empty (the trial blocks, the real step holds the release)
    flags = lambda s: [a for a in s["args"] if a.startswith("--")]  # noqa: E731
    assert flags(trial) == flags(real) == ["--dirs", "--out", "--reference", "--margin", "--strict"]
    assert real["args"][-3:] == ["--margin", str(B.DECLARED["equivalence"]["absolute"]), "--strict"]


def test_the_kept_sets_are_also_read_against_continued_tuning_at_their_own_budget(tmp_path):
    """Whether a small kept set is set against continued tuning at the protocol's budget or at its own is not
    chosen in the plan: quality against cost reads the first, these steps the second, each on the dir of one small
    budget alone with that budget as the reference."""
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    tail = ["--margin", str(B.DECLARED["equivalence"]["absolute"]), "--strict"]
    for tag in B.KEPT_SET_BUDGETS:
        real, d = steps[f"kept sets at their own budget {tag}"], f"{B.OUT}/budgets_v2_{tag}"
        assert real == {**B.own_budget_step(tag), "phase": "run"} and real["blocking"] is False
        assert real["args"] == ["budgets", "--dirs", f"{tag}={d}", "--out", d, "--reference", tag, *tail]
        assert real["reads"] == [d]
        # right after the budget's own runs, which hold the kept sets and continued tuning at that budget
        assert names.index(f"budgets_v2 {tag}") + 1 == names.index(real["name"])
        cfg = K.load_config(runall.step_config(plan, steps[f"budgets_v2 {tag}"]))
        assert {"confstream", *B.KEPT_SET_ARMS} <= set(cfg["arms"])
        assert B.budget_name(cfg["protocol"]) == tag
    # only the budgets that run the kept sets have the step
    assert [n for n in names if n.startswith("kept sets at their own budget")] == [
        f"kept sets at their own budget {t}" for t in B.RUN_BUDGETS if t in B.KEPT_SET_BUDGETS]
    with pytest.raises(ValueError, match="not a budget that runs the kept sets"):
        B.own_budget_step("ec20_5")
    # the other reading of the same question stays: the kept sets against continued tuning at the protocol's budget
    other = steps["quality against cost"]["args"]
    assert other[other.index("--reference") + 1] == B.BASE_BUDGET
    assert all(f"{t}={B.OUT}/budgets_v2_{t}" in other for t in B.KEPT_SET_BUDGETS)
    # the trial: the budgets' miniature alone, its own budget the reference, blocking, right after the other trial
    trial = steps["preflight kept sets at their own budget"]
    bud = K.load_config(runall.step_config(plan, steps["preflight budgets_v2 runs"]))
    tag = B.budget_name(bud["protocol"])
    assert trial == {**B.own_budget_step(root=f"{B.OUT}/_preflight"), "phase": "prelock"} and "blocking" not in trial
    assert trial["args"] == ["budgets", "--dirs", f"{tag}={bud['out_dir']}", "--out", bud["out_dir"],
                             "--reference", tag, *tail]
    assert trial["reads"] == [bud["out_dir"]] and tag == "ec2_1"
    assert names.index("preflight quality against cost") + 1 == names.index(trial["name"])
    assert {"confstream", *B.KEPT_SET_ARMS} <= set(bud["arms"])
    # the two readings of a budget write apart: this one into the budget's dir, the other into the reference's
    out = lambda s: s["args"][s["args"].index("--out") + 1]  # noqa: E731
    assert out(trial) != out(steps["preflight quality against cost"])
    assert all(out(steps[f"kept sets at their own budget {t}"]) != out(steps["quality against cost"])
               for t in B.KEPT_SET_BUDGETS)
    # the trial's very arguments on a dir with no run: the reading writes its tables, then --strict fails
    empty = B.own_budget_step(root=str(tmp_path))
    Path(empty["reads"][0]).mkdir()
    with pytest.raises(SystemExit, match=r"quality_cost has no rows and against_protocol has no rows \(--strict\)"):
        RV.main(empty["args"])
    assert (tmp_path / "budgets_v2" / "report" / "readings_v2" / "budgets" / "budgets.md").is_file()


def test_the_budgets_miniature_runs_every_arm_a_budget_runs_at_a_budget_below_e3s_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    e3, bud = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("e3_mechanism_v2", "budgets_v2"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e3_inv = (K.inventory(c, Path(c["out_dir"])) for c in (bud, e3))
    assert bud["arms"] == [*K.load_config(DIR / "budgets_v2.json")["arms"], *B.KEPT_SET_ARMS]
    assert set(bud["arms"]) == set(RV.BUDGET_ARMS) <= set(e3["arms"])
    p, q = bud["protocol"], e3["protocol"]
    assert (p["e_size"], p["e_test"]) == (2, 1) and p["e_size"] < q["e_size"] and p["e_test"] < q["e_test"]
    assert (q["e_size"], q["e_test"]) == (B.PREFLIGHT_PROTOCOL["e_size"], B.PREFLIGHT_PROTOCOL["e_test"])
    assert {k: v for k, v in p.items() if k not in ("e_size", "e_test")} == {
        k: v for k, v in q.items() if k not in ("e_size", "e_test")}
    # every run of the miniature has its online twin in e3's miniature, so that the trial pairs every (budget, arm)
    cells = lambda i, arm=None: {(j["algo"], j["fold"], j["seed"]) for j in i["jobs"]  # noqa: E731
                                 if arm is None or j["arm"] == arm}
    assert cells(inv) <= cells(e3_inv, "confstream")
    # two source blocks of one stream group, so that the trial computes an interval over blocks
    assert bud["folds"] == e3["folds"] == ["covtype", "scale_drift", "k_drift"]
    assert {C.source_block(f) for f in bud["folds"] if C.stream_group(f) == "param_drift"} == {"scale_drift", "k_drift"}
    assert (inv["n_runnable"], inv["n_skipped"]) == (9 * 3 * 1 * 5, 0) == (135, 0)


# --- the same-identity variants of e8_factorial beside their designs in e3_mechanism_v2 (plan 5, task 5) ------------

def test_every_same_identity_run_of_e8_under_an_arm_e3_runs_has_its_design_twin_in_e3_under_the_same_protocol():
    from conf_pipeline import run as R

    e8, e3 = (K.load_config(DIR / f"{n}.json") for n in ("e8_factorial", "e3_mechanism_v2"))
    assert e8["protocol"] == e3["protocol"]

    def planned(c):
        out = {}
        for g in c["groups"]:
            args = R.build_parser().parse_args(K.run_argv(c, g, Path(c["out_dir"]), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                out.update({K.job_key(j): j for j in R.plan_jobs(args)[0]})
        return out

    mine, theirs = planned(e8), planned(e3)
    variants = {k: j for k, j in mine.items() if RV.same_identity_design(j["fold"]) is not None}
    read = {k: j for k, j in variants.items() if j["arm"] in e3["arms"]}
    # both variants under the arms both campaigns run, every algorithm and realisation; e3 runs no default arm
    assert {j["fold"] for j in read.values()} == {"k_drift_same_ids", "mixed_drift_same_ids"}
    assert sorted({j["arm"] for j in read.values()}) == ["confstream", "frozen_prefix"]
    assert {j["arm"] for j in variants.values()} - {j["arm"] for j in read.values()} == {"default"}
    assert len(read) == 2 * 2 * len(B.ALGOS) * len(B.SYNTH_SEEDS) == 360
    # a job is what the child reads (run_one): its design's twin differs in the stream and the paths of its logs alone
    paths = {"member_log", "lifecycle_log", "shadow_log", "prediction_log"}
    for key, job in read.items():
        twin = theirs[K.job_key({**job, "fold": RV.same_identity_design(job["fold"])})]
        assert {k for k in {*job, *twin} - paths if job.get(k) != twin.get(k)} == {"fold"}, key
    # what the description says of it
    assert ("readings_v2 same-identity reads each variant beside its design (k_drift and mixed_drift), which "
            "e3_mechanism_v2 runs on the same realisations under the same protocol: run by run, on the arms a variant "
            "and its design both run (confstream and frozen_prefix).") in e8["description"]
    assert ("so two runs with the same predictions can differ only on the windows that contain a change: the reading "
            "cannot show that the labelling does not matter.") in e8["description"]


def test_the_same_identity_reading_follows_e8s_runs_and_is_tried_on_the_two_miniatures_with_the_real_steps_arguments():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    e3, e8 = f"{B.OUT}/e3_mechanism_v2", f"{B.OUT}/e8_factorial"
    real = steps["same-identity variants beside e3_mechanism_v2"]
    assert real == {"name": "same-identity variants beside e3_mechanism_v2", "module": "conf_pipeline.readings_v2",
                    "blocking": False, "args": ["same-identity", "--variants", e8, "--designs", e3, "--strict"],
                    "reads": [e3, e8], "phase": "run"}
    # after the last campaign it reads, among the readings of the factorial, before the declared one
    at = names.index("e8_factorial runs")
    assert names[at + 1:at + 5] == ["e8 prefix identity", "factor effects", real["name"], "e8 contrasts"]
    assert names.index("e3_mechanism_v2 runs") < at
    # its trial, blocking, after e8's miniature (and e3's): the real step's arguments with the miniatures' dirs
    trial = steps["preflight same-identity variants beside e3_mechanism_v2"]
    mini = {e3: f"{B.OUT}/_preflight/e3_mechanism_v2", e8: f"{B.OUT}/_preflight/e8_factorial"}
    assert "blocking" not in trial and trial["phase"] == "prelock" and trial["module"] == real["module"]
    assert trial["args"] == [mini.get(a, a) for a in real["args"]]
    assert trial["reads"] == [mini[d] for d in real["reads"]]
    assert names.index("preflight e8 contrasts") + 1 == names.index(trial["name"])
    assert names.index("preflight e3_mechanism_v2 runs") < names.index("preflight e8_factorial runs") \
        < names.index(trial["name"]) < names.index("full_v2 runs")
    # one function builds both
    assert real == {**B.same_identity_step(), "phase": "run"}
    assert trial == {**B.same_identity_step(f"{B.OUT}/_preflight"), "phase": "prelock"}


def test_the_e8_miniature_runs_a_same_identity_variant_whose_design_e3s_miniature_runs_under_the_three_arms():
    from benchmark.datasets.synthetic.param_drift import E8_SAME_ID_SCENARIOS

    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    e8, e3 = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
              for n in ("e8_factorial", "e3_mechanism_v2"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e3_inv = (K.inventory(c, Path(c["out_dir"])) for c in (e8, e3))
    assert (inv["n_runnable"], inv["n_skipped"]) == (9 * 2 * (3 * 7 + 2 * 3), 0) == (486, 0)
    held = [f for f in e8["folds"] if RV.same_identity_design(f) is not None]
    assert held == ["k_drift_same_ids"] and RV.same_identity_design(held[0]) in e3["folds"]
    # the first variant of the campaign's group with arms of its own whose design e3's miniature runs
    own = next(g for g in K.load_config(DIR / "e8_factorial.json")["groups"] if "arms" in g)
    assert held[0] == next(f for f in own["folds"]
                           if f in E8_SAME_ID_SCENARIOS and RV.same_identity_design(f) in e3["folds"])
    (group,) = [g for g in e8["groups"] if held[0] in g["folds"]]
    assert group["name"] == "preflight_own_arms" and group["arms"] == B.E8_BASE_ARMS
    # every run of it under an arm e3's miniature runs has its design's twin there, under one protocol
    assert e8["protocol"] == e3["protocol"]
    runs = [j for j in inv["jobs"] if j["fold"] == held[0] and j["arm"] in e3["arms"]]
    assert len(runs) == 9 * 2 * 2
    assert {K.job_key({**j, "fold": RV.same_identity_design(j["fold"])}) for j in runs} <= {
        K.job_key(j) for j in e3_inv["jobs"]}


def test_prefix_identity_is_read_strictly_after_each_contrast_campaigns_runs_and_tried_on_its_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    for camp, short in (("e3_mechanism_v2", "e3"), ("e8_factorial", "e8"), ("full_v2_prefix", "fixed-scaler")):
        d, mini = f"{B.OUT}/{camp}", f"{B.OUT}/_preflight/{camp}"
        real, trial = steps[f"{short} prefix identity"], steps[f"preflight {short} prefix identity"]
        # not blocking: a failure is recorded and holds the release back; right after the campaign's runs
        assert real == {"name": f"{short} prefix identity", "module": "conf_pipeline.followup", "blocking": False,
                        "args": ["prefix-identity", "--out-dir", d, "--strict"], "reads": [d], "phase": "run"}
        assert names.index(f"{camp} runs") + 1 == names.index(real["name"])
        # the trial, blocking (no "blocking" key, as every preflight command), after the miniature it reads: the real
        # step's arguments with the miniature's dir
        assert "blocking" not in trial and trial["phase"] == "prelock" and trial["module"] == real["module"]
        assert trial["args"] == [mini if a == d else a for a in real["args"]] and trial["reads"] == [mini]
        assert names.index(f"preflight {camp} runs") < names.index(trial["name"]) < names.index("full_v2 runs")
        # one function builds both
        assert real == {**B.prefix_identity_step(camp), "phase": "run"}
        assert trial == {**B.prefix_identity_step(camp, f"{B.OUT}/_preflight"), "phase": "prelock"}


def test_e8s_factor_effects_are_tried_on_e8s_miniature_with_the_real_steps_arguments():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    e8, mini = f"{B.OUT}/e8_factorial", f"{B.OUT}/_preflight/e8_factorial"
    assert steps["factor effects"] == {"name": "factor effects", "module": "conf_pipeline.readings_v2",
                                       "blocking": False, "args": ["factors", "--out-dir", e8], "reads": [e8],
                                       "phase": "run"}
    assert steps["preflight factor effects"] == {
        "name": "preflight factor effects", "module": "conf_pipeline.readings_v2",
        "args": ["factors", "--out-dir", mini], "reads": [mini], "phase": "prelock"}
    assert steps["factor effects"] == {**B.factor_effects_step(), "phase": "run"}
    assert steps["preflight factor effects"] == {**B.factor_effects_step(f"{B.OUT}/_preflight"), "phase": "prelock"}


def test_the_trials_of_e3_and_e8_follow_their_miniatures_readings_and_the_factorials_readings_follow_its_runs():
    names = [s["name"] for s in runall.load_plan(DIR / "v2_all.json")["steps"]]
    at = names.index("preflight e3_mechanism_v2 runs")
    assert names[at:at + 9] == ["preflight e3_mechanism_v2 runs", "preflight primary contrasts",
                                "preflight e3 contrasts", "preflight e3 prefix identity", "preflight e3 diversity",
                                "preflight full_v2_prefix runs", "preflight fixed-scaler contrasts",
                                "preflight fixed-scaler prefix identity", "preflight fixed-scaler diversity"]
    at = names.index("preflight e8_factorial runs")
    assert names[at:at + 7] == ["preflight e8_factorial runs", "preflight e8 contrasts",
                                "preflight same-identity variants beside e3_mechanism_v2",
                                "preflight factor effects", "preflight e8 prefix identity", "preflight e8 diversity",
                                "preflight budgets_v2 runs"]
    at = names.index("e8_factorial runs")
    assert names[at:at + 7] == ["e8_factorial runs", "e8 prefix identity", "factor effects",
                                "same-identity variants beside e3_mechanism_v2", "e8 contrasts", "e8 diversity",
                                "freeze_v2 k10"]


def test_every_reading_of_the_run_phase_is_tried_before_the_lock_or_listed_with_the_reason_it_is_not():
    """A reading that crashes on the real dirs after the lock cannot be fixed without changing the code fingerprint.
    Each command of the run phase whose module only reads results (release.READER_MODULES) has a trial, a prelock
    command of the same module and the same sub-command (for a module without sub-commands, the same first flag but
    --out-dir) that reads the dirs of the same campaigns (a miniature's dir counted as its campaign's), or is listed
    here with the reason it has none: a reading added later gets a trial or its name here."""
    from conf_pipeline import release

    untried = {
        "full_v2 survivors": "not tried: would read full_v2's miniature (member logs)",
        "full_v2 lagged-validity": "not tried: would read full_v2's miniature (member logs)",
        "full_v2 recovery": "not tried: would read full_v2's miniature (drift points, sweep)",
        "full_v2 figure data": "not tried: full_v2's miniature has no k_drift, one of its two streams",
        "replay on common windows": "not tried: would read full_v2's miniature (window rows)",
        "full_v2 report": "not tried: would read full_v2's miniature",
        "full_v2 scaling sensitivity": "not tried: would read full_v2's miniature (its twins)",
        "full_v2 analysis": "not tried: would read full_v2's miniature",
        "full_v2 robustness": "not tried: would read full_v2's miniature",
        "full_v2 selection": "not tried: would read full_v2's miniature",
        "three scalings": "not tried: would read the miniatures of full_v2 and full_v2_prefix",
        "criterion choice": "not tried: would read the miniatures of full_v2 and signals_v2",
        "freeze points": "needs the three freeze-point dirs: the preflight runs freeze_v2 at one point",
        "full_v2 contrasts": "not tried: full_v2's miniature runs one tuner seed, and the split of the contrasts reads "
                             "nothing with one",
    }
    plan = runall.load_plan(DIR / "v2_all.json")
    # the campaign whose stage writes each dir: a budget's or a freeze point's dir is its campaign's, a miniature's too
    campaign_of = {(s.get("override") or {}).get("out_dir") or K.load_config(C.REPO_ROOT / s["campaign"])["out_dir"]:
                   Path(s["campaign"]).stem for s in plan["steps"] if "campaign" in s}

    def reading(s):
        args, read = s["args"], frozenset(campaign_of.get(d, d) for d in s["reads"])
        if args and not args[0].startswith("--"):
            return s["module"], args[0], read
        return s["module"], next((a for a in args if a.startswith("--") and a != "--out-dir"), None), read

    steps = [s for s in plan["steps"] if s.get("module") in release.READER_MODULES]
    tried = {reading(s) for s in steps if s["phase"] == "prelock"}
    assert {s["name"] for s in steps if s["phase"] == "run" and reading(s) not in tried} == set(untried)
    # a reading that reuses a tried sub-command on another campaign's dir is not tried by that trial
    factors = next(s for s in steps if s["name"] == "factor effects")
    assert reading(factors) in tried and reading({**factors, "reads": [f"{B.OUT}/full_v2"]}) not in tried
    assert campaign_of[f"{B.OUT}/_preflight/e8_factorial"] == campaign_of[f"{B.OUT}/e8_factorial"] == "e8_factorial"


# --- inherit_v2: the online and frozen-prefix arms with children that inherit, beside e3_mechanism_v2 (plan 6) ------

def test_inherit_v2_runs_two_arms_of_e3_on_one_stream_per_real_block_and_the_parameter_drift_streams():
    cfg, e3 = (K.load_config(DIR / f"{n}.json") for n in ("inherit_v2", "e3_mechanism_v2"))
    assert cfg["arms"] == ["confstream", "frozen_prefix"] and set(cfg["arms"]) <= set(e3["arms"])
    assert cfg["protocol"] == {**e3["protocol"], "child_init": "inherit"}
    real = [f for f in cfg["folds"] if C.stream_group(f) == "real"]
    assert real == list(C._first_of_each_block(C.REAL_FOLDS_V2))
    assert [f for f in cfg["folds"] if f not in real] == list(C.PARAM_DRIFT_FOLDS)
    assert {a for g in cfg["groups"] for a in g["algos"]} == set(B.INHERIT_ALGOS)
    seeds = {g["name"]: g["tuner_seeds"] for g in cfg["groups"]}
    assert seeds == {g["name"]: g["tuner_seeds"] for g in e3["groups"]}
    assert all(IH.supports(a) for a in B.INHERIT_ALGOS)
    assert B.VARIANT_CAMPAIGNS["inherit_v2"] == ("e3_mechanism_v2", "child_init")
    assert "--gains" in B.variant_args("inherit_v2") and "--gains" not in B.variant_args("lam_v2")


def test_every_inherit_v2_job_has_its_twin_in_e3_mechanism_v2():
    from conf_pipeline import run as R

    def jobs(name):
        cfg = K.load_config(DIR / f"{name}.json")
        out = set()
        for g in cfg["groups"]:
            args = R.build_parser().parse_args(K.run_argv(cfg, g, Path("x"), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                planned = R.plan_jobs(args)[0]
            out |= {(j["algo"], j["fold"], j["arm"], j["seed"], j.get("online_model_seed")) for j in planned}
        return out

    mine, e3 = jobs("inherit_v2"), jobs("e3_mechanism_v2")
    assert mine and mine <= e3


def test_the_inherit_v2_miniature_runs_the_folds_of_e3s_miniature_that_inherit_folds_holds_with_twins_in_e3s():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    cfg, e3 = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("inherit_v2", "e3_mechanism_v2"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e3_inv = (K.inventory(c, Path(c["out_dir"])) for c in (cfg, e3))
    # the streams of e3's miniature that the campaign runs, under both arms, on the tuner seeds of e3's miniature
    assert cfg["folds"] == [f for f in e3["folds"] if f in B.inherit_folds()]
    assert cfg["arms"] == ["confstream", "frozen_prefix"] and set(cfg["arms"]) <= set(e3["arms"])
    assert {j["tuner_seed"] for j in inv["jobs"]} <= {j["tuner_seed"] for j in e3_inv["jobs"]} - {None}
    # every job of the trial has its twin in e3's miniature, so that every run of the trial pairs
    assert _inventory(cfg) <= _inventory(e3)
    assert (inv["n_runnable"], inv["n_skipped"]) == (len(B.INHERIT_ALGOS) * 3 * 2 * 2, 0) == (36, 0)
    # the same protocol as e3's miniature but child_init
    assert cfg["protocol"]["child_init"] == B.INHERIT_CHILD_INIT and "child_init" not in e3["protocol"]
    assert {k: v for k, v in cfg["protocol"].items() if k != "child_init"} == e3["protocol"]


def test_the_plan_runs_and_reads_inherit_v2_after_lam_real_v2_with_a_trial_of_each_reading():
    names = [s["name"] for s in B.plan()["steps"]]
    for name in ("preflight inherit_v2 runs", "preflight inherit_v2 beside e3_mechanism_v2",
                 "preflight inherit_v2 inheritance", "inherit_v2 runs", "inherit_v2 beside e3_mechanism_v2",
                 "inherit_v2 inheritance"):
        assert name in names, name
    assert names.index("lam_real_v2 runs") < names.index("inherit_v2 runs") < names.index("budgets_v2 ec15_7")
    step = next(s for s in B.plan()["steps"] if s["name"] == "inherit_v2 inheritance")
    assert step["args"][:3] == ["inheritance", "--dir", f"{B.OUT}/inherit_v2"] and "--strict" in step["args"]


def test_the_fixed_scaler_campaign_runs_the_three_branches_beside_the_main_arms_on_every_real_stream():
    cfg = K.load_config(DIR / "full_v2_prefix.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert cfg["arms"] == [*B.MAIN_ARMS, *B.FIXED_SCALER_BRANCH_ARMS]
    assert B.FIXED_SCALER_BRANCH_ARMS == ["frozen_reinit", "frozen_ensemble", "portfolio_renewal"]
    assert "clone_after_prefix" not in cfg["arms"]                          # GPT-feedback-2, 2.2: not here
    assert inv["n_runnable"] == 1378 + 3 * 585 == 3133
    assert {a: inv["by_arm"][a] for a in B.FIXED_SCALER_BRANCH_ARMS} == dict.fromkeys(B.FIXED_SCALER_BRANCH_ARMS, 585)
    assert cfg["protocol"]["prefix_scaling"] == "standard" and cfg["protocol"]["stream_scaling"] == "none"
    cells = lambda arm: {(j["algo"], j["fold"], j["seed"]) for j in inv["jobs"] if j["arm"] == arm}  # noqa: E731
    assert all(cells(a) == cells("confstream") for a in B.FIXED_SCALER_BRANCH_ARMS)


def test_zpr_runs_wherever_portfolio_renewal_runs_except_under_the_fixed_scaler_and_is_a_declared_primary():
    assert B.E3_ARMS == ["frozen_prefix", "frozen_reinit", "frozen_ensemble", "portfolio_renewal",
                         "clone_after_prefix", "random_after_prefix", "confstream", "frozen_prefix_matched"]
    assert B.E8_BRANCH_ARMS == list(C.BRANCH_ARMS)
    real = next(f for f in B.DECLARED["families"] if f["name"] == "real")
    assert real["contrasts"] == [["confstream", "frozen_prefix"], ["confstream", "clone_after_prefix"],
                                 ["frozen_ensemble", "frozen_prefix"]]
    assert "families" in B.DECLARED["placeholders"]                          # the author takes it off at the lock


def test_the_fixed_scaler_miniature_reads_three_source_blocks_on_two_seeds():
    cfg = B.campaigns()["full_v2_prefix"]
    mini = B.preflight_override("full_v2_prefix", cfg)
    assert mini["folds"] == list(B.PREFLIGHT_FOLDS_FIXED_SCALER) == ["covtype", "electricity", "rialto"]
    assert len({C.source_block(f) for f in mini["folds"]}) == 3
    assert mini["groups"][0]["tuner_seeds"] == B.PREFLIGHT_SEEDS_SPLIT


def test_diversity_is_read_after_each_campaign_that_runs_the_branches_and_tried_on_its_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    for camp, short in B.CONTRAST_CAMPAIGNS.items():
        d, mini = f"{B.OUT}/{camp}", f"{B.OUT}/_preflight/{camp}"
        assert steps[f"{short} diversity"] == {**B.diversity_step(camp), "phase": "run"}
        assert steps[f"{short} diversity"]["args"] == ["diversity", "--out-dir", d, "--strict"]
        assert steps[f"{short} diversity"]["blocking"] is False
        assert steps[f"preflight {short} diversity"] == {**B.diversity_step(camp, f"{B.OUT}/_preflight"),
                                                         "phase": "prelock"}
        assert steps[f"preflight {short} diversity"]["args"] == ["diversity", "--out-dir", mini, "--strict"]
