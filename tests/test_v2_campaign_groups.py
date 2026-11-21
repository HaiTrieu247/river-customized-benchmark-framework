"""Campaign groups with folds of their own, and the optional protocol keys of the v2 campaigns."""
import json
from pathlib import Path

import pytest

from conf_pipeline import campaign as K

BASE = json.loads((Path(K.__file__).parent / "campaigns" / "e3_mechanism.json").read_text())


def _cfg(**over):
    return {**BASE, "name": "t", "out_dir": "conf_pipeline/out/_t", "folds": ["covtype", "scale_drift"],
            "arms": ["default", "confstream"], "locked_to_repo_constants": [],
            "groups": [{"name": "real", "algos": ["DBSTREAM"], "folds": ["covtype"], "tuner_seeds": [101, 102]},
                       {"name": "synth", "algos": ["DBSTREAM"], "folds": ["scale_drift"],
                        "tuner_seeds": [101, 102, 103]}],
            "protocol": {**BASE["protocol"], "data_seed": "per_run"}, **over}


def test_a_group_runs_its_own_folds_and_seeds():
    cfg = _cfg()
    K.check_config(cfg)
    inv = K.inventory(cfg, Path("x"))
    by = {}
    for j in inv["jobs"]:
        by.setdefault((j["fold"], j["arm"]), []).append(j["seed"])
    assert by[("covtype", "confstream")] == [101, 102] and by[("covtype", "default")] == [None]
    assert by[("scale_drift", "confstream")] == [101, 102, 103] == by[("scale_drift", "default")]
    argv = K.run_argv(cfg, cfg["groups"][1], Path("x"), 1)
    assert argv[argv.index("--folds") + 1] == "scale_drift"


def test_an_algorithm_in_two_groups_on_the_same_stream_is_refused():
    cfg = _cfg()
    cfg["groups"][1]["folds"] = ["covtype"]
    with pytest.raises(SystemExit, match="covtype"):
        K.check_config(cfg)


def test_a_group_fold_outside_the_campaign_folds_is_refused():
    cfg = _cfg()
    cfg["groups"][1]["folds"] = ["k_drift"]
    with pytest.raises(SystemExit, match="k_drift"):
        K.check_config(cfg)


def test_the_optional_protocol_keys_reach_the_command():
    cfg = _cfg(protocol={**BASE["protocol"], "shadow_size": 10, "snapshot_eval": True,
                         "pins": ["HPStream.n_samples_init=2000"]})
    argv = K.run_argv(cfg, cfg["groups"][0], Path("x"), 1)
    assert argv[argv.index("--shadow-size") + 1] == "10" and "--snapshot-eval" in argv
    assert argv[argv.index("--pin") + 1] == "HPStream.n_samples_init=2000"
    plain = K.run_argv(_cfg(), cfg["groups"][0], Path("x"), 1)
    assert not {"--shadow-size", "--snapshot-eval", "--pin", "--prefix-scaling"} & set(plain)
    pre = _cfg(protocol={**BASE["protocol"], "stream_scaling": "none", "prefix_scaling": "standard"})
    argv = K.run_argv(pre, pre["groups"][0], Path("x"), 1)
    assert argv[argv.index("--prefix-scaling") + 1] == "standard"


def test_the_sweep_covers_every_group_fold_once():
    cfg = _cfg(reference={"n_points": 2, "sobol_seed": 1, "model_seeds": [301], "incumbents": False})
    s = K.sweep_argv(cfg, Path("x"), 1)
    assert s[s.index("--folds") + 1] == "covtype,scale_drift" and s[s.index("--algos") + 1] == "DBSTREAM"


def test_a_group_may_run_a_part_of_the_arms_and_the_inventory_holds_exactly_the_pairs_each_group_runs():
    cfg = _cfg(arms=["default", "confstream", "frozen_prefix"])
    cfg["groups"][0]["arms"] = ["default", "confstream"]
    K.check_config(cfg)
    inv = K.inventory(cfg, Path("x"))
    assert {(j["group"], j["arm"]) for j in inv["jobs"]} == {
        ("real", "default"), ("real", "confstream"),
        ("synth", "default"), ("synth", "confstream"), ("synth", "frozen_prefix")}
    assert inv["by_arm"]["frozen_prefix"] == 3                      # the synthetic group's three tuner seeds alone
    commands = [K.run_argv(cfg, g, Path("x"), 1) for g in cfg["groups"]]
    assert [a[a.index("--arms") + 1] for a in commands] == ["default,confstream", "default,confstream,frozen_prefix"]


def test_a_group_arm_the_campaign_does_not_list_or_a_campaign_arm_no_group_runs_is_refused():
    cfg = _cfg()
    cfg["groups"][0]["arms"] = ["confstream", "frozen_prefix"]
    with pytest.raises(SystemExit, match="group real runs the arm frozen_prefix"):
        K.check_config(cfg)
    cfg = _cfg()
    for g in cfg["groups"]:
        g["arms"] = ["default"]
    with pytest.raises(SystemExit, match="no group runs the campaign's arms \\['confstream'\\]") as refused:
        K.check_config(cfg)
    assert "group real runs default" in str(refused.value) and "group synth runs default" in str(refused.value)
    cfg = _cfg()
    cfg["groups"][1]["arms"] = []
    with pytest.raises(SystemExit, match="group synth: arms must be a non-empty list"):
        K.check_config(cfg)


def test_a_group_that_lists_an_arm_twice_is_refused_for_that_reason():
    cfg = _cfg()
    cfg["groups"][0]["arms"] = ["default", "confstream", "default"]
    with pytest.raises(SystemExit, match=r"group real lists the arms \['default'\] more than once"):
        K.check_config(cfg)


def test_a_campaign_with_a_reference_may_not_give_a_group_arms_of_its_own():
    reference = {"n_points": 2, "sobol_seed": 1, "model_seeds": [301], "incumbents": True}
    K.check_config(_cfg(reference=reference))                       # every group runs every arm: accepted
    cfg = _cfg(reference=reference)
    cfg["groups"][1]["arms"] = ["confstream"]
    with pytest.raises(SystemExit, match=r"groups \['synth'\] run arms of their own, but the campaign has a "
                                         "reference block") as refused:
        K.check_config(cfg)
    assert "incumbents" in str(refused.value) and "chosen from different candidate sets" in str(refused.value)
