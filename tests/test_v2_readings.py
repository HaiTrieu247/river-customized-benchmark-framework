"""The v2 readings (conf_pipeline.readings_v2): each rule on a table small enough to check by hand."""
import numpy as np
import pandas as pd
import pytest

from conf_pipeline import readings_v2 as RV


def _members(rows):
    return pd.DataFrame(rows, columns=["algo", "fold", "seed", "member_id", "window", "ari_win"])


def test_the_replay_reads_on_t_the_member_that_was_best_on_t_minus_1():
    m = _members([("A", "f", 1, 0, 1, 0.9), ("A", "f", 1, 1, 1, 0.2),      # member 0 best on window 1 ...
                  ("A", "f", 1, 0, 2, 0.1), ("A", "f", 1, 1, 2, 0.8),      # ... and read on window 2: 0.1
                  ("A", "f", 1, 1, 3, 0.7), ("A", "f", 1, 2, 3, 0.99)])    # member 2 has no window 2: not in the pool
    r = RV.replay_readings(m).set_index("window")["replay"]
    assert r.to_dict() == {2: 0.1, 3: 0.7}


def _windows():
    rows = []
    for w, on, ref in ((2, 0.2, 0.6), (3, 0.4, 0.8), (4, 0.5, None)):
        rows.append(("A", "f", 1, "confstream", w, True, on))
        rows.append(("A", "f", None, "oracle_static", w, True, ref))
    rows.append(("A", "f", 1, "confstream", 1, False, 0.0))
    return pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", "window", "tail", "lag_ari_win"])


def test_the_three_readings_share_one_window_set_and_the_identity_adds_up():
    m = _members([("A", "f", 1, 0, w, v) for w, v in ((1, 0.9), (2, 0.5), (3, 0.6), (4, 0.6))])
    t = RV.replay_table(_windows(), m).iloc[0]
    assert (t["n_tail"], t["n_common"], t["n_without_reference"]) == (3, 2, 1)      # window 4 has no reference
    assert t["online"] == pytest.approx(0.3) and t["replay"] == pytest.approx(0.55)
    assert t["reference"] == pytest.approx(0.7)
    assert t["selection_gap"] + t["reference_residual"] == pytest.approx(t["reference"] - t["online"])


def test_the_shadow_pool_adds_the_members_the_tuner_removed():
    m = _members([("A", "f", 1, 0, w, 0.5) for w in (1, 2, 3)])
    sh = _members([("A", "f", 1, 9, w, 0.9) for w in (1, 2, 3)])
    t = RV.replay_table(_windows(), m, sh).iloc[0]
    assert t["shadow_gain"] == pytest.approx(0.4)


def test_the_three_scalings_are_set_side_by_side_per_source():
    def runs(rows):
        return pd.DataFrame(rows, columns=["algo", "fold", "arm", RV.METRIC])
    rolling = runs([("A", "covtype", "confstream", 0.5), ("A", "covtype", "default", 0.2),
                    ("A", "covtype_raw", "confstream", 0.3), ("A", "covtype_raw", "default", 0.25),
                    ("A", "kdd99", "confstream", 0.9)])                  # no twin row: not a row of the table
    prefix = runs([("A", "covtype", "confstream", 0.45), ("A", "covtype", "default", 0.15)])
    t = RV.scaling_table(rolling, prefix)
    row = t[(t["fold"] == "covtype") & (t["arm"] == "confstream")].iloc[0]
    assert (row["none"], row["prefix"], row["rolling"]) == (0.3, 0.45, 0.5) and set(t["fold"]) == {"covtype"}
    c = RV.scaling_contrasts(t).set_index("contrast").loc["confstream - default"]
    assert (c["none"], c["prefix"], c["rolling"]) == pytest.approx((0.05, 0.30, 0.30))


def test_the_criterion_is_chosen_on_the_other_blocks_only():
    rows = []
    # dbcv is best everywhere but on shuttle, where the silhouette is; leaving shuttle out still picks dbcv
    for fold, sil, dbcv in (("covtype", 0.2, 0.4), ("kdd99", 0.2, 0.4), ("shuttle", 0.9, 0.1)):
        rows += [("A", fold, "confstream", sil), ("A", fold, "confstream_dbcv", dbcv)]
    ch = RV.criterion_choice(pd.DataFrame(rows, columns=["algo", "fold", "arm", "value"])).set_index("held_out")
    assert ch.loc["shuttle", "chosen"] == "confstream_dbcv" and ch.loc["shuttle", "delta"] == pytest.approx(-0.8)
    assert ch.loc["covtype", "chosen"] == "confstream"          # training: kdd99 and shuttle, silhouette 0.55 > 0.25
    assert ch.loc["covtype", "delta"] == 0.0


def test_the_factor_effects_average_within_a_realisation_first():
    assert RV.design_of("fd_abrupt_scale_noise_late") == {"type": "abrupt", "mechanism": "scale",
                                                           "difficulty": "noise", "timing": "late"}
    assert RV.design_of("stationary_k4") is None and RV.design_of("fd_stationary_noise") is None
    rows = []
    for seed, early, late in ((101, 0.1, 0.3), (102, 0.3, 0.5)):
        for fold, gain in (("fd_abrupt_scale_noise_early", early), ("fd_abrupt_scale_noise_late", late)):
            rows += [("A", fold, seed, "confstream", 0.5 + gain), ("A", fold, seed, "frozen_prefix", 0.5)]
    runs = pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", RV.METRIC])
    eff = RV.factor_effects(RV.paired_gain(runs), n_boot=200).set_index(["factor", "level"])
    assert eff.loc[("timing", "early"), "gain"] == pytest.approx(0.2)
    assert eff.loc[("timing", "late"), "gain"] == pytest.approx(0.4)
    assert eff.loc[("type", "abrupt"), "gain"] == pytest.approx(0.3) and eff.loc[("type", "abrupt"), "n_streams"] == 2
    lo, hi = eff.loc[("timing", "early"), ["low", "high"]]
    assert 0.1 - 1e-9 <= lo <= 0.2 <= hi <= 0.3 + 1e-9


def test_the_stationary_controls_report_the_cost_of_tuning_on():
    rows = [("A", "stationary_k4", s, "confstream", 0.4, 7) for s in (101, 102)] + \
           [("A", "stationary_k4", s, "frozen_prefix", 0.5, 0) for s in (101, 102)]
    runs = pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", RV.METRIC, "n_switches"])
    st = RV.stationary_controls(runs, n_boot=100).iloc[0]
    assert st["gain"] == pytest.approx(-0.1) and st["online_switches_mean"] == 7.0 and st["n_realisations"] == 2


def test_one_block_alone_chooses_nothing_and_the_tables_are_written_without_extra_packages(tmp_path):
    cells = pd.DataFrame([("A", "covtype", "confstream", 0.2), ("A", "covtype", "confstream_dbcv", 0.4)],
                         columns=["algo", "fold", "arm", "value"])
    assert RV.criterion_choice(cells).empty                      # nothing to choose on: no other block
    rep = RV._save(tmp_path, "t", {"x": pd.DataFrame({"a": [1.23456, None], "b": ["u", "v"]}),
                                   "empty": pd.DataFrame()}, ["note"])
    md = (rep / "t.md").read_text()
    assert "| a | b |" in md and "| 1.2346 | u |" in md and "(no rows)" in md
