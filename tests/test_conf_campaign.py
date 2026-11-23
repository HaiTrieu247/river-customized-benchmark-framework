"""conf_pipeline.campaign: the config, the exact inventory, the manifest and its strict resume."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conf_pipeline import _common as C
from conf_pipeline import campaign as K
from conf_pipeline import run as R

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "conf_pipeline" / "campaigns" / "mechanism_pilot.json"
PILOT_FOLDS = ["covtype", "kdd99", "electricity", "shuttle", "insects_abrupt_imbalanced", "scale_drift", "density_drift",
               "k_drift", "mixed_drift", "static_overlap", "incremental_drift", "evolving"]


@pytest.fixture(scope="module")
def cfg():
    return K.load_config(CONFIG)


@pytest.fixture(scope="module")
def inv(cfg, tmp_path_factory):
    return K.inventory(cfg, tmp_path_factory.mktemp("camp") / "out")


def test_the_pilot_config_runs_hpstream_as_its_label_variant_by_the_users_decision(cfg):
    algos = [a for g in cfg["groups"] for a in g["algos"]]
    assert "HPStreamStableLabels" in algos and "HPStream" not in algos      # one model, never both
    assert "HPStreamStableLabels" in cfg["decisions"]["HPStream"]


def test_the_pilot_config_holds_the_locked_protocol_streams_arms_and_seeds(cfg):
    p = cfg["protocol"]
    assert cfg["folds"] == PILOT_FOLDS
    assert cfg["arms"] == ["default", "scaled_default", "confstream", "frozen_prefix", "frozen_reinit", "random_online",
                           "frozen_ensemble", "portfolio_renewal", "random_after_prefix"]
    assert p["score_partition"] == "snapshot"
    assert (p["h"], p["e_size"], p["e_test"], p["freeze_after_window"], p["n_samples"]) == (1000, 20, 10, 20, 100000)
    assert (p["seed_policy"], p["model_seed"], p["fixed_model_seeds"], p["data_seed"]) == ("split", 201, [201], 42)
    assert p["runtime_gate"] is False and p["tie_break"] == "micro_clusters" and p["signals"] == ["stability"]
    assert p["log_members"] and p["p_reset"] == C.P_RESET and p["half_life_frac"] == C.HALF_LIFE_FRAC
    assert cfg["operational"]["timeout_s"] == 43200
    groups = {g["name"]: g for g in cfg["groups"]}
    assert groups["six_algorithms_three_tuner_seeds"]["tuner_seeds"] == [101, 102, 103]
    assert groups["clustream_repstream_one_tuner_seed"]["algos"] == ["CluStream", "RepStream"]
    assert groups["clustream_repstream_one_tuner_seed"]["tuner_seeds"] == [101]
    assert not set(cfg["arms"]) & set(C.DIAGNOSTIC_ARMS) and set(cfg["excluded_arms"]) == set(C.DIAGNOSTIC_ARMS)


def test_the_inventory_is_1644_plus_204_runnable_jobs_and_24_identical_skips(inv):
    # the six arms of 2026-11-04 (1 128 jobs) and the three E3 branches, 240 jobs each
    assert inv["n_runnable"] == 1848 and inv["n_skipped"] == 24
    assert inv["by_group"] == {"clustream_repstream_one_tuner_seed": 204, "six_algorithms_three_tuner_seeds": 1644}
    assert inv["by_arm"] == {"confstream": 240, "default": 96, "frozen_prefix": 240, "frozen_reinit": 240,
                             "random_online": 240, "scaled_default": 72, "frozen_ensemble": 240,
                             "portfolio_renewal": 240, "random_after_prefix": 240}
    assert {(s["algo"], s["arm"]) for s in inv["skipped"]} == {("HPStreamStableLabels", "scaled_default"),
                                                               ("RepStream", "scaled_default")}


def test_fixed_runs_are_deduplicated_by_the_seed_policy_and_online_runs_follow_the_tuner_seeds(inv):
    jobs = inv["jobs"]
    fixed = [j for j in jobs if j["arm"] in ("default", "scaled_default")]
    assert all(j["tuner_seed"] is None for j in fixed)
    for j in fixed:
        if j["algo"] in ("CluStream", "HPStreamStableLabels", "STREAMKMeans"):
            assert j["seed"] == j["model_seed"] == 201
        else:
            assert j["seed"] is None and j["model_seed"] is None and "__seedx__" in j["member_log"]
    online = [j for j in jobs if j["arm"] not in ("default", "scaled_default")]
    seeds = {(j["algo"], j["fold"], j["arm"]): set() for j in online}
    for j in online:
        seeds[(j["algo"], j["fold"], j["arm"])].add(j["tuner_seed"])
        assert j["model_seed"] == (201 if j["algo"] in ("CluStream", "HPStreamStableLabels", "STREAMKMeans") else None)
    for (algo, _, _), s in seeds.items():
        assert s == ({101} if algo in ("CluStream", "RepStream") else {101, 102, 103})
    assert all("/lifecycle/" in j["lifecycle_log"] and "/members/" in j["member_log"] for j in jobs)


def test_the_commands_pass_the_protocol_and_never_a_bypass_flag(cfg, tmp_path):
    for g in cfg["groups"]:
        argv = K.run_argv(cfg, g, tmp_path, 8)
        assert not set(argv) & {"--force", "--allow-code-change", "--adopt-legacy", "--retry-failed"}
        a = R.build_parser().parse_args(argv)
        assert not a.runtime_gate and a.log_members and a.signals == "stability" and a.tie_break == "micro_clusters"
        assert (a.h, a.e_size, a.e_test, a.freeze_after_window, a.n_samples, a.timeout) == (1000, 20, 10, 20, 100000, 43200)
        assert a.seed_policy == "split" and a.model_seed == 201 and a.fixed_model_seeds == "201" and a.data_seed == 42
        assert a.workers == 8


def test_a_config_that_retunes_a_locked_value_or_runs_an_unknown_arm_is_refused(cfg):
    bad = copy.deepcopy(cfg)
    bad["protocol"]["e_size"] = 10
    with pytest.raises(SystemExit, match="locked value"):
        K.check_config(bad)
    bad = copy.deepcopy(cfg)
    bad["arms"].append("nope")
    with pytest.raises(SystemExit, match="unknown arms"):
        K.check_config(bad)
    bad = copy.deepcopy(cfg)
    bad["groups"][1]["algos"].append("DenStream")
    with pytest.raises(SystemExit, match="one group per algorithm"):
        K.check_config(bad)


def test_a_config_with_a_reference_block_and_a_fixed_lam_is_refused_because_its_sweep_runs_under_the_rule(cfg):
    from conf_pipeline import sweep as S

    ref = {"reference": {"n_points": 2, "sobol_seed": 1, "model_seeds": [301], "incumbents": True}}
    K.check_config({**cfg, **ref})                                       # the rule (lam None) beside a reference
    K.check_config({**cfg, "protocol": {**cfg["protocol"], "lam": 0.05}})          # a fixed lam, no reference
    with pytest.raises(SystemExit, match=r"protocol\.lam is 0\.05, but the campaign has a reference block: the sweep "
                                         r"runs its points under the rule"):
        K.check_config({**cfg, **ref, "protocol": {**cfg["protocol"], "lam": 0.05}})
    # what the refusal rests on: the sweep is handed no lam, and a sweep job carries none whatever the protocol
    assert "--lam" not in K.sweep_argv({**cfg, **ref, "protocol": {**cfg["protocol"], "lam": 0.05}}, Path("x"), 1)
    job = S._sweep_job("DBSTREAM", "covtype", 101, 3000, 300, {**cfg["protocol"], "lam": 0.05, "runtime_factor": None},
                       "c0")
    assert job["lam"] is None


def test_e1_configs_mark_what_scaling_changes(cfg):
    by = {r["algo"]: r for r in K.e1_configs(cfg)}
    assert by["HPStreamStableLabels"]["scaled_default"].startswith("not run")
    assert by["RepStream"]["scaled_default"].startswith("not run")
    assert "equals default" in by["BIRCH"]["scaled_default"] and by["BIRCH"]["start_values"] == {"threshold": 0.0}
    assert by["DenStream"]["scaled_default"] == "runs; scaled: epsilon"


def _manifest(cfg, inv, out, **change):
    m = {"name": cfg["name"], "config_sha256": K.config_sha256(cfg), "protocol": cfg["protocol"],
         "operational": K.operational(cfg), "code": {"code_sha256": "c1", "packages_sha256": "p1"},
         "inventory": {"jobs": inv["jobs"], "sha256": inv["sha256"]}}
    m.update(change)
    return json.loads(json.dumps(m, default=str))


def test_resume_is_refused_on_another_protocol_timeout_code_package_lock_or_a_dropped_job(cfg, inv, tmp_path):
    old, _, _ = K.check_resume(None, _manifest(cfg, inv, tmp_path), workers=8, argv=[])
    same, kind, added = K.check_resume(old, _manifest(cfg, inv, tmp_path), workers=4, argv=[])
    assert kind == "resumed" and not added and [h["event"] for h in same["history"]] == ["created", "resumed"]
    for change in ({"protocol": {**cfg["protocol"], "tie_break": "runtime"}},
                   {"operational": {**K.operational(cfg), "timeout_s": 21600}},
                   {"code": {"code_sha256": "c2", "packages_sha256": "p1"}},
                   {"code": {"code_sha256": "c1", "packages_sha256": "p2"}},
                   {"inventory": {"jobs": inv["jobs"][1:], "sha256": "x"}}):
        with pytest.raises(SystemExit, match="no flag bypasses"):
            K.check_resume(old, _manifest(cfg, inv, tmp_path, **change), workers=8, argv=[])


def test_more_tuner_seeds_extend_the_campaign_and_are_recorded(cfg, inv, tmp_path):
    old, _, _ = K.check_resume(None, _manifest(cfg, inv, tmp_path), workers=8, argv=[])
    more = copy.deepcopy(cfg)
    more["groups"][1]["tuner_seeds"] = [101, 102, 103]
    inv2 = K.inventory(more, tmp_path / "out")
    # two more tuner seeds for two algorithms on 12 streams and the seven online arms
    assert inv2["n_runnable"] == 1848 + 2 * 12 * 7 * 2
    new = _manifest(more, inv2, tmp_path)
    merged, kind, added = K.check_resume(old, new, workers=8, argv=[])
    assert kind == "extended" and len(added) == 2 * 12 * 7 * 2 and merged["history"][-1]["n_jobs_added"] == len(added)


def test_the_full_run_and_a_dir_no_campaign_made_are_never_written(tmp_path):
    with pytest.raises(SystemExit, match="published full run"):
        K.guard_out_dir(C.OUT / "full")
    with pytest.raises(SystemExit, match="published full run"):
        K.guard_out_dir(C.OUT / "full" / "sub")
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "runs.jsonl").write_text('{"kind": "run"}\n')
    with pytest.raises(SystemExit, match="no campaign made"):
        K.guard_out_dir(legacy)
    K.guard_out_dir(tmp_path / "fresh")


def test_run_refuses_a_command_whose_timeout_differs_from_the_campaign_in_its_dir(cfg, tmp_path):
    K.write_manifest(tmp_path, {"operational": K.operational(cfg)})
    ok = R.build_parser().parse_args(K.run_argv(cfg, cfg["groups"][0], tmp_path, 8))
    R.check_campaign_limits(tmp_path, ok)
    # a later --timeout overrides the campaign's: the run CLI default (6 h) or any other value is refused here
    short = R.build_parser().parse_args(K.run_argv(cfg, cfg["groups"][0], tmp_path, 8) + ["--timeout", "21600"])
    with pytest.raises(SystemExit, match="timeout_s"):
        R.check_campaign_limits(tmp_path, short)


def test_the_dry_run_and_help_work_and_write_nothing_into_the_out_dir(tmp_path):
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    out = tmp_path / "camp"
    inv_path = tmp_path / "inventory.json"
    proc = subprocess.run([sys.executable, "-m", "conf_pipeline.campaign", "--config", str(CONFIG), "--out-dir", str(out),
                           "--write-inventory", str(inv_path)], cwd=REPO, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert "1848 runnable jobs, 24 written down as skipped" in proc.stdout and "dry run" in proc.stdout
    # under the snapshot rule DenStream's within-window labelling no longer limits the readings; the campaign's
    # own open conditions still keep it from confirming the paper
    assert "paper confirmation NOT ELIGIBLE" in proc.stdout and "DenStream: resolved, resolved by the protocol" in proc.stdout
    assert "HPStreamStableLabels: resolved" in proc.stdout
    assert not out.exists()
    assert json.loads(inv_path.read_text())["inventory"]["n_runnable"] == 1848
    help_ = subprocess.run([sys.executable, "-m", "conf_pipeline.campaign", "--help"], cwd=REPO, capture_output=True,
                           text=True, env=env)
    assert help_.returncode == 0 and "--execute" in help_.stdout
    refused = subprocess.run([sys.executable, "-m", "conf_pipeline.campaign", "--config", str(CONFIG), "--out-dir",
                              str(C.OUT / "full")], cwd=REPO, capture_output=True, text=True, env=env)
    assert refused.returncode != 0 and "published full run" in refused.stderr


def test_execute_refuses_a_parent_without_the_pinned_hash_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "random")
    with pytest.raises(SystemExit, match="PYTHONHASHSEED=0"):
        K.main(["--config", str(CONFIG), "--out-dir", str(tmp_path / "c"), "--execute"])
    assert not (tmp_path / "c").exists()


def test_the_measurement_status_keeps_every_algorithm_and_never_calls_the_campaign_ready_for_the_paper(cfg, inv, tmp_path):
    snap = K.measurement_status(cfg)
    algos = [a for g in cfg["groups"] for a in g["algos"]]
    assert set(snap["algorithms"]) == set(algos) == set(inv["by_algo"])       # nobody left out of the design
    # the snapshot rule: no algorithm open, only the campaign's own conditions keep it not eligible
    assert not [a for a, v in snap["algorithms"].items() if v["status"] == "open"]
    assert {a for a, v in snap["algorithms"].items() if v["status"] == "resolved"} == {
        "BIRCH", "CluStream", "DBSTREAM", "DenStream", "HPStreamStableLabels"}
    assert snap["paper_confirmation"] == "not eligible" and snap["reasons"] == list(K.OPEN_CONDITIONS.values())
    m = K.build_manifest(cfg, CONFIG, tmp_path / "out", inv)
    assert m["measurement_status"] == snap
    # the sequential rule, the one before 2026-11-08: the four labelling issues are open again
    cfg = {**cfg, "protocol": {**cfg["protocol"], "score_partition": "sequential"}}
    ms = K.measurement_status(cfg)
    open_ = sorted(a for a, v in ms["algorithms"].items() if v["status"] == "open")
    assert open_ == ["BIRCH", "CluStream", "DBSTREAM", "DenStream"]
    assert ms["algorithms"]["HPStreamStableLabels"]["status"] == "resolved"
    assert {a for a, v in ms["algorithms"].items() if v["status"] == "no known issue"} == {"RepStream", "SOStream",
                                                                                          "STREAMKMeans"}
    for a in open_:
        v = ms["algorithms"][a]
        assert v["mechanism"] and v["evidence"] and v["scope"] and v["fix"] and v["unblock"]
    assert ms["paper_confirmation"] == "not eligible" and len(ms["reasons"]) == 4 + len(K.OPEN_CONDITIONS)
    assert "HPStreamStableLabels" in K._algo_status("HPStream")["fix"]       # River's HPStream, were it run
    # an inventory of algorithms without an issue is still not eligible while a campaign condition is open
    only = {**cfg, "groups": [{"name": "g", "algos": ["SOStream"], "tuner_seeds": [101]}]}
    assert K.measurement_status(only)["paper_confirmation"] == "not eligible"


def test_a_subclass_inherits_its_river_class_issue_and_an_algorithm_never_audited_blocks(cfg):
    groups = [{"name": "g", "algos": ["DenStreamPatched", "DenStreamPatchedFast", "HPStreamStableLabels",
                                      "CluStreamPyramidal", "KMeans", "SOStream"], "tuner_seeds": [101]}]
    snap = K.measurement_status({**cfg, "groups": groups})["algorithms"]
    assert snap["DenStreamPatchedFast"]["status"] == "resolved" and snap["DenStreamPatchedFast"]["inherited_from"] == "DenStream"
    assert snap["KMeans"]["status"] == "not audited"                         # the protocol resolves only GAP-6
    cfg = {**cfg, "protocol": {**cfg["protocol"], "score_partition": "sequential"}}
    ms = K.measurement_status({**cfg, "groups": groups})["algorithms"]
    for a, base in (("DenStreamPatched", "DenStream"), ("DenStreamPatchedFast", "DenStream"),
                    ("CluStreamPyramidal", "CluStream")):
        assert ms[a]["status"] == "open" and ms[a]["inherited_from"] == base
    assert ms["HPStreamStableLabels"]["status"] == "resolved"
    assert ms["KMeans"]["status"] == "not audited" and ms["SOStream"]["status"] == "no known issue"
    # with the campaign conditions cleared, a not-audited algorithm still keeps the campaign not eligible
    saved = K.OPEN_CONDITIONS
    try:
        K.OPEN_CONDITIONS = {}
        only = {**cfg, "groups": [{"name": "g", "algos": ["SOStream", "KMeans"], "tuner_seeds": [101]}]}
        assert K.measurement_status(only)["paper_confirmation"] == "not eligible"
        clean = {**cfg, "groups": [{"name": "g", "algos": ["SOStream", "HPStreamStableLabels"], "tuner_seeds": [101]}]}
        assert K.measurement_status(clean)["paper_confirmation"] == "eligible on the known measurement issues"
    finally:
        K.OPEN_CONDITIONS = saved


E3_CONFIG = REPO / "conf_pipeline" / "campaigns" / "e3_mechanism.json"
E3_ARMS = ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix", "confstream"]
MATCHED = "frozen_prefix_matched"


def test_the_e3_config_is_the_pilot_restricted_to_the_five_e3_procedures(cfg):
    e3 = K.load_config(E3_CONFIG)
    assert e3["arms"] == [*E3_ARMS, MATCHED] and e3["folds"] == cfg["folds"] and e3["groups"] == cfg["groups"]
    # the same protocol but the stability diagnostic, which never enters selection and no E3 contrast reads
    assert {k: v for k, v in e3["protocol"].items() if k != "signals"} == \
        {k: v for k, v in cfg["protocol"].items() if k != "signals"}
    assert e3["protocol"]["signals"] == [] and e3["out_dir"] != cfg["out_dir"]
    assert e3["operational"]["timeout_s"] == 86400


def test_the_e3_inventory_is_the_pilots_jobs_of_its_five_arms(cfg, inv, tmp_path):
    e3 = K.inventory(K.load_config(E3_CONFIG), tmp_path / "out")
    assert e3["n_runnable"] == 1440 and e3["n_skipped"] == 0
    assert e3["by_arm"] == {a: 240 for a in [*E3_ARMS, MATCHED]}
    key = lambda j: (j["algo"], j["fold"], j["arm"], j["seed"], j["tuner_seed"], j["model_seed"])
    assert {key(j) for j in e3["jobs"] if j["arm"] != MATCHED} == {key(j) for j in inv["jobs"] if j["arm"] in E3_ARMS}


def test_the_contrast_report_holds_every_e3_contrast_the_e3_config_can_read():
    from conf_pipeline import report as RP

    pairs = {(a, b) for a, b, _ in RP.CONTRASTS}
    want = {("portfolio_renewal", "frozen_ensemble"), ("confstream", "random_after_prefix"),
            ("confstream", "portfolio_renewal")} | {(a, "frozen_prefix") for a in E3_ARMS if a != "frozen_prefix"}
    want |= {(a, MATCHED) for a in E3_ARMS if a != "frozen_prefix"} | {(MATCHED, "frozen_prefix")}
    assert want <= pairs
    assert all(a in [*E3_ARMS, MATCHED] and b in [*E3_ARMS, MATCHED] for a, b in want)


def test_resume_is_refused_when_the_declared_analysis_changed(cfg, inv, tmp_path):
    ref = {"file": "conf_pipeline/campaigns/declared_v2.json", "sha256": "a" * 64}
    made = lambda r: _manifest(cfg, inv, tmp_path, config={"declared_analysis": r})  # noqa: E731
    old, _, _ = K.check_resume(None, made(ref), workers=8, argv=[])
    _, kind, _ = K.check_resume(old, made(ref), workers=8, argv=[])
    assert kind == "resumed"
    with pytest.raises(SystemExit, match="declared_analysis"):
        K.check_resume(old, made({**ref, "sha256": "b" * 64}), workers=8, argv=[])


V2_E3_CONFIG = REPO / "conf_pipeline" / "campaigns" / "e3_mechanism_v2.json"


def test_a_campaign_states_the_placeholders_of_the_declared_file_it_names():
    v2 = K.load_config(V2_E3_CONFIG)
    on_disk = json.loads((REPO / v2["declared_analysis"]["file"]).read_text(encoding="utf-8"))
    assert K.check_declared(v2) == on_disk["placeholders"] and on_disk["placeholders"]


def test_a_campaign_naming_another_declared_file_or_a_missing_one_is_refused():
    v2 = K.load_config(V2_E3_CONFIG)
    ref = v2["declared_analysis"]
    with pytest.raises(SystemExit, match="conf_pipeline.campaigns.build_v2"):
        K.check_declared({**v2, "declared_analysis": {**ref, "sha256": "0" * 64}})
    with pytest.raises(SystemExit, match="conf_pipeline.campaigns.build_v2"):
        K.check_declared({**v2, "declared_analysis": {**ref, "file": "conf_pipeline/campaigns/nowhere.json"}})


def test_a_campaign_without_a_declared_analysis_is_not_checked(cfg):
    assert "declared_analysis" not in cfg and K.check_declared(cfg) == []


def test_the_dry_run_prints_the_open_placeholders_and_refuses_a_stale_hash(tmp_path, capsys, monkeypatch):
    K.main(["--config", str(V2_E3_CONFIG), "--out-dir", str(tmp_path / "out")])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "placeholders" in ln]
    assert len(lines) == 1 and "headroom" in lines[0]
    stale = json.loads(V2_E3_CONFIG.read_text(encoding="utf-8"))
    stale["declared_analysis"]["sha256"] = "0" * 64
    path = tmp_path / "stale.json"
    path.write_text(json.dumps(stale), encoding="utf-8")

    def reached(*a, **k):
        raise AssertionError("the campaign went past the declared-analysis check")

    # the check comes before the inventory: a campaign that skipped it fails here instead of running
    monkeypatch.setattr(K, "inventory", reached)
    monkeypatch.setattr(K, "_later_stage", reached)
    for extra in ([], ["--execute"], ["--stage", "sweep", "--execute"]):
        with pytest.raises(SystemExit, match="build_v2"):
            K.main(["--config", str(path), "--out-dir", str(tmp_path / "out2"), *extra])
    assert not (tmp_path / "out2").exists()


def test_a_config_closes_a_campaign_condition_and_only_the_open_ones_remain_reasons(cfg):
    note = "the author's decision, stated in the paper"
    one = {**cfg, "closed_conditions": {"two_machines": {"by": "decision", "note": note}}}
    K.check_config(one)
    ms = K.measurement_status(one)
    assert ms["reasons"] == [K.OPEN_CONDITIONS["real_stream_smoke"], K.OPEN_CONDITIONS["timeout_measured"]]
    assert list(ms["conditions"]) == ["two_machines", "real_stream_smoke", "timeout_measured"]
    assert ms["conditions"]["two_machines"] == {"text": K.OPEN_CONDITIONS["two_machines"], "status": "closed",
                                                "by": "decision", "note": note}
    assert ms["conditions"]["timeout_measured"] == {"text": K.OPEN_CONDITIONS["timeout_measured"], "status": "open"}
    assert ms["paper_confirmation"] == "not eligible"
    # all three closed: an inventory without an open issue is eligible, one with an algorithm never audited is not
    every = {c: {"by": "evidence", "note": f"what closes {c}"} for c in K.OPEN_CONDITIONS}
    groups = lambda *algos: [{"name": "g", "algos": list(algos), "tuner_seeds": [101]}]  # noqa: E731
    clean = {**cfg, "groups": groups("SOStream", "HPStreamStableLabels"), "closed_conditions": every}
    K.check_config(clean)
    assert K.measurement_status(clean)["reasons"] == []
    assert K.measurement_status(clean)["paper_confirmation"] == "eligible on the known measurement issues"
    unaudited = {**clean, "groups": groups("SOStream", "KMeans")}
    assert K.measurement_status(unaudited)["paper_confirmation"] == "not eligible"


def test_a_config_may_not_close_an_unknown_condition_in_an_unknown_way_or_without_a_note(cfg):
    for closed, match in (({"two_machine": {"by": "decision", "note": "x"}}, "'two_machine' is not a campaign"),
                          ({"two_machines": {"by": "vote", "note": "x"}}, "closed_conditions.two_machines: by must"),
                          ({"two_machines": {"by": "decision", "note": " "}}, "closed_conditions.two_machines: .*note"),
                          ({"timeout_measured": {"by": "evidence"}}, "closed_conditions.timeout_measured: .*note")):
        with pytest.raises(SystemExit, match=match):
            K.check_config({**cfg, "closed_conditions": closed})
    assert "closed_conditions" not in cfg          # a config without the key is valid and closes nothing
    K.check_config(cfg)
    assert {v["status"] for v in K.measurement_status(cfg)["conditions"].values()} == {"open"}


def test_the_dry_run_prints_each_campaign_condition_open_or_closed_with_its_note(tmp_path, capsys):
    # the v2 config with two conditions closed here, whatever the generated file closes
    cfg = json.loads(V2_E3_CONFIG.read_text(encoding="utf-8"))
    cfg["closed_conditions"] = {"two_machines": {"by": "decision", "note": "one machine, stated"},
                                "real_stream_smoke": {"by": "evidence", "note": "the repeat sample"}}
    path = tmp_path / "closed.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    K.main(["--config", str(path), "--out-dir", str(tmp_path / "out")])
    lines = [ln.strip() for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("campaign: ")]
    assert lines == [f"campaign: closed by decision, {K.OPEN_CONDITIONS['two_machines']} (one machine, stated)",
                     f"campaign: closed by evidence, {K.OPEN_CONDITIONS['real_stream_smoke']} (the repeat sample)",
                     f"campaign: open, {K.OPEN_CONDITIONS['timeout_measured']}"]


def test_a_fixed_lam_reaches_the_command_the_jobs_and_the_rows_and_without_it_the_rows_carry_the_rule(
        cfg, tmp_path, monkeypatch):
    # a tiny campaign of the pilot's config: one algorithm, stream, arm and tuner seed, ten windows of 300. The fixed
    # value is neither EnsembleConfig's default (0.05) nor the rule's on ten windows (1), so each reading is told apart
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    tiny = {**cfg, "folds": ["scale_drift"], "arms": ["confstream"], "locked_to_repo_constants": [],
            "groups": [{"name": "one", "algos": ["STREAMKMeans"], "tuner_seeds": [101]}],
            "protocol": {**cfg["protocol"], "n_samples": 3000, "h": 300, "e_size": 2, "e_test": 1,
                         "freeze_after_window": 3, "log_members": False, "signals": [], "cmm": False},
            "operational": {**cfg["operational"], "timeout_s": 600, "workers": 1}}
    rows, paths = {}, {}
    for name, lam in (("fixed", 0.3), ("rule", None)):
        c = {**tiny, "name": name, "out_dir": str(tmp_path / name), "protocol": {**tiny["protocol"], "lam": lam}}
        K.check_config(c)
        argv = K.run_argv(c, c["groups"][0], Path(c["out_dir"]), 1)
        assert (argv[argv.index("--lam") + 1] == "0.3") if lam is not None else ("--lam" not in argv)
        args = R.build_parser().parse_args(K.run_argv(c, c["groups"][0], Path(c["out_dir"]), 1, dry_run=True))
        assert [j["lam"] for j in R.plan_jobs(args)[0]] == [lam]
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(c), encoding="utf-8")
        K.main(["--config", str(paths[name]), "--stage", "runs", "--execute", "--workers", "1"])
        (rows[name],) = [r for r in C.read_jsonl(tmp_path / name / "runs.jsonl") if r["kind"] == "run"]
        # the dir's manifest records the schedule its jobs ran under
        assert json.loads((tmp_path / name / "manifest.json").read_text())["protocol"]["lam"] == lam
    assert rows["fixed"]["status"] == rows["rule"]["status"] == "ok"
    # the fixed value as given; without it, the rule's from the stream's windows (1 / round(0.1 x 10))
    assert rows["fixed"]["lam"] == 0.3 and rows["rule"]["lam"] == C.lambda_for(10) == 1.0
    assert rows["fixed"]["n_windows"] == rows["rule"]["n_windows"] == 9
    # one dir, one schedule: the rule's campaign is refused in the dir of the fixed one
    with pytest.raises(SystemExit, match=r"protocol\.lam: 0\.3 -> null"):
        K.main(["--config", str(paths["rule"]), "--out-dir", str(tmp_path / "fixed"), "--stage", "runs", "--execute",
                "--workers", "1"])
    assert len([r for r in C.read_jsonl(tmp_path / "fixed" / "runs.jsonl") if r["kind"] == "run"]) == 1


def test_a_campaigns_child_init_is_optional_checked_and_passed_to_the_driver(tmp_path):
    from conf_pipeline import campaign as K
    from conf_pipeline.campaigns import build_v2 as B

    cfg = B.campaigns()["e3_mechanism_v2"]
    group = cfg["groups"][0]
    assert "--child-init" not in K.run_argv(cfg, group, tmp_path, 1)
    inherit = {**cfg, "protocol": {**cfg["protocol"], "child_init": "inherit"}}
    argv = K.run_argv(inherit, group, tmp_path, 1)
    assert argv[argv.index("--child-init") + 1] == "inherit"
    with pytest.raises(SystemExit, match="child_init"):
        K.check_config({**cfg, "protocol": {**cfg["protocol"], "child_init": "copy"}})
