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
