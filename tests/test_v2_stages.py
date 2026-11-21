"""A campaign in three stages: the arms, the sweep, the static reference (spec 2026-11-12, section 5.1)."""
import json
from pathlib import Path

import pytest

from conf_pipeline import _common as C
from conf_pipeline import campaign as K

BASE = json.loads((Path(K.__file__).parent / "campaigns" / "e3_mechanism.json").read_text())


def _cfg(tmp_path, **over):
    cfg = {**BASE, "name": "tiny_v2", "out_dir": str(tmp_path / "out"), "folds": ["scale_drift"],
           "arms": ["default", "confstream"], "locked_to_repo_constants": [],
           "groups": [{"name": "g", "algos": ["DBSTREAM"], "tuner_seeds": [101, 102]}],
           "protocol": {**BASE["protocol"], "data_seed": "per_run", "h": 300, "n_samples": 2400, "e_size": 2,
                        "e_test": 1, "freeze_after_window": 2, "log_members": False, "cmm": False},
           "operational": {"timeout_s": 600, "workers": 1},
           "reference": {"n_points": 2, "sobol_seed": 1, "model_seeds": [301], "incumbents": True}, **over}
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    return path, cfg


def test_the_sweep_and_oracle_commands_carry_the_campaign_protocol(tmp_path):
    _, cfg = _cfg(tmp_path)
    s = K.sweep_argv(cfg, tmp_path / "out", 1)
    assert s[s.index("--data-seed") + 1] == "per_run" and s[s.index("--model-seeds") + 1] == "301"
    assert s[s.index("--n-points") + 1] == "2" and "--incumbents" in s and "--runtime-gate" not in s
    o = K.oracle_argv(cfg, cfg["groups"][0], tmp_path / "out", 1)
    assert o[o.index("--arms") + 1] == "oracle_static" and o[o.index("--tuner-seeds") + 1] == "101,102"


def test_a_later_stage_needs_the_reference_block_and_the_stage_before(tmp_path):
    path, _ = _cfg(tmp_path)
    with pytest.raises(SystemExit, match="runs stage"):
        K.main(["--config", str(path), "--stage", "sweep", "--execute"])
    with pytest.raises(SystemExit, match="runs stage"):                 # the earliest incomplete stage is named
        K.main(["--config", str(path), "--stage", "oracle", "--execute"])
    bare, cfg = _cfg(tmp_path)
    cfg.pop("reference")
    bare.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="reference"):
        K.main(["--config", str(bare), "--stage", "sweep", "--execute"])


def test_the_three_stages_run_in_order_and_the_reference_is_read_out_of_sample(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    path, cfg = _cfg(tmp_path)
    out = Path(cfg["out_dir"])
    for stage in ("runs", "sweep", "oracle"):
        K.main(["--config", str(path), "--stage", stage, "--execute"])
    sweep_rows = list(C.read_jsonl(out / "sweep.jsonl"))
    assert sweep_rows and {r["data_seed"] for r in sweep_rows} == {C.SELECTION_DATA_SEED}
    entry = json.loads((out / "oracle_static.json").read_text())["DBSTREAM"]["scale_drift"]
    assert entry["select_data_seed"] == C.SELECTION_DATA_SEED
    ref = [r for r in C.read_jsonl(out / "runs.jsonl") if r["arm"] == "oracle_static"]
    assert sorted((r["seed"], r["data_seed"]) for r in ref) == [(101, 1001), (102, 1002)]
    assert {r["status"] for r in ref} == {"ok"}
    assert K.stage_missing(cfg, out, "oracle") == []


def test_the_oracle_stage_waits_for_a_complete_and_current_sweep(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    path, cfg = _cfg(tmp_path)
    out = Path(cfg["out_dir"])
    K.main(["--config", str(path), "--stage", "runs", "--execute"])
    assert K.stage_missing(cfg, out, "sweep")                       # nothing swept yet: every point is missing
    K.main(["--config", str(path), "--stage", "sweep", "--execute"])
    assert K.stage_missing(cfg, out, "sweep") == []
    bigger = {**cfg, "reference": {**cfg["reference"], "n_points": 3}}
    assert K.stage_missing(bigger, out, "sweep")                    # a larger design: the file on disk is stale
    path.write_text(json.dumps(bigger))
    with pytest.raises(SystemExit, match="config"):                 # and the config is not the campaign's on file
        K.main(["--config", str(path), "--stage", "oracle", "--execute"])


def test_a_reference_seed_that_a_rerun_would_reuse_is_refused_at_once(tmp_path):
    path, cfg = _cfg(tmp_path)
    cfg["reference"]["model_seeds"] = [201]
    path.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="model_seeds"):
        K.load_config(path)


def test_the_oracle_stage_is_not_done_before_the_sweep(tmp_path):
    _, cfg = _cfg(tmp_path)
    missing = K.stage_missing(cfg, Path(cfg["out_dir"]), "oracle")
    assert missing and "sweep" in missing[0]


def test_a_reference_campaign_with_arms_per_group_is_refused_and_the_oracle_reruns_the_reference_alone(
        tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    path, cfg = _cfg(tmp_path, folds=["scale_drift", "k_drift"],
                     groups=[{"name": "g", "algos": ["DBSTREAM"], "folds": ["scale_drift"], "tuner_seeds": [101, 102],
                              "arms": ["confstream"]},
                             {"name": "h", "algos": ["DBSTREAM"], "folds": ["k_drift"], "tuner_seeds": [101]}])
    # the sweep's incumbents and the oracle rerun assume that every group ran every arm: such a campaign never starts
    with pytest.raises(SystemExit, match="reference block"):
        K.main(["--config", str(path), "--stage", "runs", "--execute"])
    assert not Path(cfg["out_dir"]).exists()
    # and the oracle stage's commands rerun the reference alone, whatever arms a group names
    for g in cfg["groups"]:
        o = K.oracle_argv(cfg, g, tmp_path / "out", 1)
        assert o[o.index("--arms") + 1] == "oracle_static", g["name"]
    assert [g["arms"] for g in K.oracle_config(cfg)["groups"]] == [["oracle_static"], ["oracle_static"]]
