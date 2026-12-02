"""The v2 readings (conf_pipeline.readings_v2): each rule on a table small enough to check by hand."""
import json
import sys
from pathlib import Path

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


def _budget_runs(rows):
    return pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", "e_size", "e_test", RV.METRIC, "wall_s"])


def _failed(algo, fold, seed, arm, status="timeout", error="exceeded 172800s"):
    """A failed run's row as ``run._failed_row`` writes it: no ``wall_s``, ``e_size``, ``e_test`` or reading."""
    from conf_pipeline import run as R

    return R._failed_row({"algo": algo, "fold": fold, "seed": seed, "arm": arm, "n_samples": 100000,
                          "seed_policy": "split", "tuner_seed": seed, "model_seed": None}, status, error)


def _with_failed(failed, ok, first=True):
    """The rows ``failed`` (``_failed``) beside the ok runs ``ok`` (``_budget_runs``, given their status), before
    them or after them."""
    parts = [pd.DataFrame(failed), ok.assign(status="ok")]
    return pd.concat(parts if first else parts[::-1], ignore_index=True)


def test_a_budget_reads_quality_and_hours_per_arm_and_stream_group():
    rows = [("A", "covtype", s, "confstream", 20, 10, 0.4 + 0.1 * (s - 101), 3600.0) for s in (101, 102)]
    rows += [("A", "covtype", s, "frozen_prefix", 20, 10, 0.3, 1800.0) for s in (101, 102)]
    rows += [("A", "covtype_raw", 101, "confstream", 20, 10, 0.9, 3600.0)]            # a twin: no pooled figure
    rows += [("A", "scale_drift", 101, "confstream", 20, 10, 0.8, 7200.0)]
    t = RV.budget_table({"ec20_10": _budget_runs(rows)}).set_index(["arm", "group"])
    on = t.loc[("confstream", "real")]
    assert (on["e_size"], on["e_test"], on["n_runs"]) == (20, 10, 2)
    assert on["ari"] == pytest.approx(0.45) and on["hours_total"] == pytest.approx(2.0)
    assert on["hours_per_run"] == pytest.approx(1.0)
    assert t.loc[("frozen_prefix", "real"), "hours_total"] == pytest.approx(1.0)
    assert t.loc[("confstream", "param_drift"), "ari"] == pytest.approx(0.8)
    assert ("frozen_prefix", "param_drift") not in t.index                           # no run: no row, no zero


def _win(cell, values, sha=None):
    """Window rows 1..len(values) of one (algo, fold, seed) cell; ``sha`` defaults to one per window."""
    a, f, s = cell
    return pd.DataFrame([(a, f, s, t, v, (sha or {}).get(t, f"p{t}")) for t, v in enumerate(values, start=1)],
                        columns=["algo", "fold", "seed", "window", "lag_ari_win", "lag_pred_sha"])


def _frozen(online, k, after, sha=None):
    """``online`` up to window k+1 (the shared prefix), ``after`` from k+2 on."""
    v = [x if t <= k + 1 else after for t, x in enumerate(online, start=1)]
    s = {t: f"f{t}" for t in range(k + 2, len(online) + 1)}
    s.update(sha or {})
    return v, s


def test_a_freeze_point_is_read_from_two_windows_after_it_against_the_online_arm():
    cell = ("A", "covtype", 101)
    on = [0.5] * 30
    fv, fs = _frozen(on, 10, 0.3)
    t = RV.freeze_tables(_win(cell, on), {10: _win(cell, fv, fs)}, min_tail=10)
    own = t["cells"].set_index("k").loc[10]
    assert own["gap"] == pytest.approx(0.2) and own["n_tail"] == 19          # windows 12..30
    assert (own["online"], own["frozen"]) == (pytest.approx(0.5), pytest.approx(0.3))
    p = t["prefix"].set_index("k").loc[10]
    assert (p["n_windows"], p["n_differ"]) == (11, 0)                            # windows 1..11 shared


def test_a_frozen_run_that_parts_from_online_before_its_freeze_is_counted():
    cell = ("A", "covtype", 101)
    on = [0.5] * 30
    fv, fs = _frozen(on, 10, 0.3, sha={5: "other"})
    p = RV.freeze_tables(_win(cell, on), {10: _win(cell, fv, fs)}, min_tail=10)["prefix"].set_index("k").loc[10]
    assert p["n_differ"] == 1


def test_a_cell_with_too_short_a_tail_is_left_out_and_counted():
    long_, short = ("A", "covtype", 101), ("A", "electricity", 101)
    on_l, on_s = [0.5] * 30, [0.5] * 18
    fl, sl = _frozen(on_l, 10, 0.3)
    fs_, ss = _frozen(on_s, 10, 0.1)                                              # tail 12..18: 7 windows
    t = RV.freeze_tables(pd.concat([_win(long_, on_l), _win(short, on_s)]),
                         {10: pd.concat([_win(long_, fl, sl), _win(short, fs_, ss)])}, min_tail=10)
    assert t["cells"]["fold"].tolist() == ["covtype"]
    own = t["own"].set_index(["k", "group"]).loc[(10, "real")]
    assert own["gap"] == pytest.approx(0.2) and own["n_cells"] == 1 and own["n_short"] == 1


def test_every_freeze_point_is_also_read_on_one_region_after_the_latest_freeze():
    cell = ("A", "covtype", 101)
    on = [0.5] * 40
    f10, s10 = _frozen(on, 10, 0.3)
    f20, s20 = _frozen(on, 20, 0.4)
    t = RV.freeze_tables(_win(cell, on), {10: _win(cell, f10, s10), 20: _win(cell, f20, s20)}, min_tail=10)
    c = t["common"].set_index(["k", "group"])
    assert c.loc[(10, "real"), "gap"] == pytest.approx(0.2) and c.loc[(20, "real"), "gap"] == pytest.approx(0.1)
    assert c.loc[(10, "real"), "from_window"] == 22 == c.loc[(20, "real"), "from_window"]
    assert c.loc[(10, "real"), "n_windows"] == 19                                 # windows 22..40


def test_the_gap_is_also_read_by_windows_since_the_freeze():
    cell = ("A", "covtype", 101)
    on = [0.5] * 30
    fv = [0.5] * 11 + [0.4] * 9 + [0.2] * 10                                      # 12..20 then 21..30
    fs = {t: f"f{t}" for t in range(12, 31)}
    s = RV.freeze_tables(_win(cell, on), {10: _win(cell, fv, fs)}, min_tail=10)["since_freeze"]
    s = s.set_index(["k", "group", "after_freeze"])["gap"]
    assert s.loc[(10, "real", "2-10")] == pytest.approx(0.1) and s.loc[(10, "real", "11-20")] == pytest.approx(0.3)


def test_the_groups_average_streams_within_a_seed_then_redraw_the_seeds():
    rows_on, rows_fr = [], []
    for seed, after in ((101, 0.3), (102, 0.1)):
        cell = ("A", "covtype", seed)
        on = [0.5] * 30
        fv, fs = _frozen(on, 10, after)
        rows_on.append(_win(cell, on))
        rows_fr.append(_win(cell, fv, fs))
    own = RV.freeze_tables(pd.concat(rows_on), {10: pd.concat(rows_fr)}, min_tail=10)["own"]
    r = own.set_index(["k", "group"]).loc[(10, "real")]
    assert r["gap"] == pytest.approx(0.3) and r["n_seeds"] == 2 and r["low"] <= r["gap"] <= r["high"]


def test_a_budget_read_from_e3s_dir_ignores_its_other_arms():
    rows = [("A", "covtype", 101, arm, 20, 10, ari, 3600.0)
            for arm, ari in (("confstream", 0.5), ("frozen_prefix", 0.3), ("frozen_prefix_matched", 0.4),
                             ("frozen_ensemble", 0.45), ("portfolio_renewal", 0.35), ("frozen_reinit", 0.9),
                             ("random_after_prefix", 0.9))]
    t = RV.budget_table({"ec20_10": _budget_runs(rows)})
    # the two kept sets are read; the renewal of the one frozen model and the random draws after the prefix are not
    assert sorted(t["arm"]) == sorted(RV.BUDGET_ARMS) and t["hours_total"].tolist() == [1.0] * 5
    assert not {"frozen_reinit", "random_after_prefix"} & set(t["arm"]) and len(RV.BUDGET_ARMS) == 5
    assert t.set_index("arm").loc["portfolio_renewal", "ari"] == pytest.approx(0.35)
    assert t.set_index("arm").loc["confstream", "ari"] == pytest.approx(0.5)


def test_the_budget_figure_is_written(tmp_path):
    rows = [("A", "covtype", 101, arm, e, c, 0.3 + 0.01 * e, 600.0 * e) for arm in ("confstream", "frozen_prefix")
            for e, c in ((5, 2), (20, 10))]
    table = RV.budget_table({f"ec{e}_{c}": _budget_runs([r for r in rows if r[4] == e]) for e, c in ((5, 2), (20, 10))})
    paths = RV.budget_figure(table, tmp_path)
    assert [p.name for p in paths] == ["quality_cost_real.png"] and paths[0].stat().st_size > 0


def test_a_budget_reads_only_the_cells_every_budget_has_and_counts_the_hours_of_its_ok_runs():
    def runs(rows):
        return pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", "e_size", "e_test", RV.METRIC, "wall_s",
                                           "status"])
    small = runs([("A", "covtype", 101, "confstream", 5, 2, 0.4, 600.0, "ok"),
                  ("B", "covtype", 101, "confstream", 5, 2, 0.9, 600.0, "ok"),
                  ("DenStreamPatchedFast", "covtype", 101, "confstream", 5, 2, 0.9, 600.0, "ok")])
    big = pd.concat([runs([("A", "covtype", 101, "confstream", 20, 10, 0.5, 3600.0, "ok")]),
                     pd.DataFrame([_failed("B", "covtype", 101, "confstream")])], ignore_index=True)
    t = RV.budget_table({"ec5_2": small, "ec20_10": big}).set_index("budget")
    assert t.loc["ec5_2", "ari"] == pytest.approx(0.4) and t.loc["ec20_10", "ari"] == pytest.approx(0.5)
    # the timed-out run has no recorded duration: counted, not in the hours
    assert t.loc["ec20_10", "hours_total"] == pytest.approx(1.0) and t.loc["ec20_10", "n_failed"] == 1
    assert t.loc["ec20_10", "hours_per_run"] == pytest.approx(1.0) and t.loc["ec20_10", "n_runs"] == 2
    assert t.loc["ec5_2", "n_cells"] == 1 == t.loc["ec20_10", "n_cells"]
    assert RV.budget_table({"empty": pd.DataFrame(), "ec5_2": small}).set_index("budget").index.tolist() == ["ec5_2"]


def test_the_readings_over_realisations_carry_the_standard_error_of_their_mean():
    gain = pd.DataFrame([{"algo": "A", "fold": "fd_location_abrupt_easy_early", "seed": s, "gain": g}
                         for s, g in zip((101, 102, 103), (0.1, 0.2, 0.3))])
    e = RV.factor_effects(gain, n_boot=50).query("factor == 'type'").iloc[0]
    assert e["se"] == pytest.approx(0.1 / 3 ** 0.5) and e["n_realisations"] == 3
    cells = pd.DataFrame([{"algo": "A", "fold": "scale_drift", "seed": s, "gap": g, "k": 20}
                          for s, g in zip((101, 102, 103), (0.1, 0.2, 0.3))])
    own = RV._groups_of(cells, "gap", ["k"], n_boot=50).iloc[0]
    assert own["se"] == pytest.approx(0.1 / 3 ** 0.5) and own["n_seeds"] == 3
    one = RV._groups_of(cells[cells["seed"] == 101], "gap", ["k"], n_boot=50).iloc[0]
    assert np.isnan(one["se"])                                                # one realisation: no error


# --- a variant dir beside its base dir (plan 3b of 2026-11-20) ---------------------------------------------

PIN = {"n_macro_clusters": 5}


def _vrun(arm, seed, value, fold="covtype", algo="BIRCH", **over):
    return {"kind": "run", "algo": algo, "fold": fold, "arm": arm, "seed": seed, "model_seed": None,
            "config_id": None, "status": "ok", "h": 1000, "n_samples": 100000, "e_size": 20, "lam": 0.1,
            "stream_sha256": f"sha-{fold}", "lag_ari_win_tail_mean": value, "lag_ari_all_win_tail_mean": value / 2,
            **over}


def test_a_variant_run_pairs_with_the_base_run_of_the_same_algorithm_stream_arm_and_seeds():
    base = pd.DataFrame([_vrun("confstream", 101, 0.50), _vrun("confstream", 102, 0.60),
                         _vrun("default", None, 0.30),                         # an arm the variant dir did not run
                         _vrun("confstream", 101, 0.90, algo="DenStream"),     # another algorithm
                         _vrun("confstream", 101, 0.70, fold="scale_drift")])  # a stream the variant dir did not run
    variant = pd.DataFrame([_vrun("confstream", 101, 0.40, pins=PIN), _vrun("confstream", 102, 0.70, pins=PIN),
                            _vrun("confstream", 103, 0.10, pins=PIN)])         # no base run on seed 103
    t = RV.variant_tables(base, variant, "pins")
    pairs = t["pairs"]
    assert list(pairs.columns) == RV.VARIANT_PAIR_COLS and list(pairs["status"]) == ["ok", "ok"]
    assert pairs["delta"].tolist() == pytest.approx([-0.10, 0.10])            # the base's seeds are floats here
    assert set(pairs["base_setting"]) == {"None"} and set(pairs["variant_setting"]) == {'{"n_macro_clusters": 5}'}
    (cell,) = t["cells"].to_dict("records")
    assert (cell["algo"], cell["fold"], cell["arm"], cell["n_pairs"]) == ("BIRCH", "covtype", "confstream", 2)
    assert (cell["base"], cell["variant"], cell["delta"]) == (pytest.approx(0.55), pytest.approx(0.55), pytest.approx(0.0))
    assert cell["se"] == pytest.approx(0.10)                                   # sd of (-0.1, 0.1) over sqrt(2)
    (s,) = t["summary"].to_dict("records")
    assert (s["n_pairs"], s["n_ok"], s["n_base_only"], s["n_variant_only"]) == (2, 2, 0, 1)
    half = RV.variant_tables(base, variant, "pins", metric="lag_ari_all_win_tail_mean")["cells"].iloc[0]
    assert half["base"] == pytest.approx(0.275)


def test_a_pair_that_differs_elsewhere_or_not_at_all_is_listed_and_left_out_of_every_mean():
    base = pd.DataFrame([_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99"),
                         _vrun("default", None, 0.30, fold="shuttle")])
    variant = pd.DataFrame([_vrun("default", None, 0.50, pins=PIN),
                            _vrun("default", None, 0.90, fold="kdd99", pins=PIN, h=500),       # another window length
                            _vrun("default", None, 0.90, fold="shuttle")])                     # nothing pinned
    t = RV.variant_tables(base, variant, "pins")
    status = t["pairs"].set_index("fold")["status"].to_dict()
    assert status == {"covtype": "ok", "kdd99": "protocol differs: h", "shuttle": "same setting"}
    assert list(t["cells"]["fold"]) == ["covtype"] and t["cells"].iloc[0]["delta"] == pytest.approx(0.20)
    (s,) = t["summary"].to_dict("records")
    assert (s["n_ok"], s["n_same_setting"], s["n_protocol_differs"]) == (1, 1, 1)
    by_lam = RV.variant_tables(base, pd.DataFrame([_vrun("default", None, 0.5, lam=0.05)]), "lam")["pairs"]
    assert by_lam["status"].tolist() == ["ok"] and by_lam["variant_setting"].tolist() == ["0.05"]
    pinned = RV.variant_tables(base, variant, "lam")["pairs"].set_index("fold")["status"]
    assert pinned["covtype"] == "protocol differs: pins"                       # pins is a protocol field when it is not the one read
    empty = RV.variant_tables(base, variant.iloc[0:0], "pins")
    assert empty["pairs"].empty and empty["groups"].empty and empty["summary"].iloc[0]["n_pairs"] == 0


def test_the_variant_groups_average_an_algorithms_streams_of_a_block_then_the_algorithms_then_the_blocks():
    from conf_pipeline import _common as C

    # BIRCH ran one stream of the INSECTS block, DBSTREAM two: pooled, the block would read (0.3 + 0.1 + 0.1) / 3
    deltas = {("BIRCH", "covtype"): 0.10, ("BIRCH", "insects_abrupt_balanced"): 0.30,
              ("DBSTREAM", "covtype"): 0.10, ("DBSTREAM", "insects_abrupt_balanced"): 0.10,
              ("DBSTREAM", "insects_gradual_balanced"): 0.10}
    base = pd.DataFrame([_vrun("default", None, 0.40, fold=f, algo=a) for a, f in deltas])
    variant = pd.DataFrame([_vrun("default", None, 0.40 + d, fold=f, algo=a, pins=PIN) for (a, f), d in deltas.items()])
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    g = RV.variant_tables(base, variant, "pins")["groups"].set_index("group")
    row = g.loc["real"]
    assert (row["n_blocks"], row["n_cells"], row["n_blocks_above_0"]) == (2, 5, 2)
    assert row["delta"] == pytest.approx(0.15)                                 # blocks 0.10 and (0.30 + 0.10) / 2
    assert (row["base"], row["variant"]) == (pytest.approx(0.40), pytest.approx(0.55))
    assert row["t_low"] < 0.15 < row["t_high"]
    assert list(RV.variant_tables(base, variant, "pins")["groups"].columns) == RV.VARIANT_GROUP_COLS


def test_the_variant_command_writes_beside_the_variant_dir_and_strict_refuses_an_unreadable_pairing(tmp_path):
    import json

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return d

    base = write("full_v2", [_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99")])
    variant = write("fidelity", [_vrun("default", None, 0.50, pins=PIN), _vrun("default", None, 0.20, fold="kdd99", pins=PIN)])
    RV.main(["variant", "--base", str(base), "--variant", str(variant), "--differs-in", "pins", "--strict"])
    rep = variant / "report" / "readings_v2" / "variant"
    assert {p.name for p in rep.iterdir()} == {"groups.csv", "cells.csv", "pairs.csv", "summary.csv", "variant.md"}
    assert pd.read_csv(rep / "summary.csv").loc[0, "n_ok"] == 2 and not (base / "report").exists()
    md = (rep / "variant.md").read_text()
    assert "differ in `pins` alone" in md and "no test is declared" in md
    other = write("other", [_vrun("default", None, 0.50, pins=PIN, h=500)])
    with pytest.raises(SystemExit, match="0 ok pairs, 1 pairs that differ in another protocol field"):
        RV.main(["variant", "--base", str(base), "--variant", str(other), "--differs-in", "pins", "--strict"])
    assert (other / "report" / "readings_v2" / "variant" / "pairs.csv").exists()    # written before it refuses
    RV.main(["variant", "--base", str(base), "--variant", str(other), "--differs-in", "pins"])   # not strict: it reads


def test_the_variant_command_runs_as_a_module(tmp_path):
    import json
    import subprocess
    import sys

    for name, rows in (("full_v2", [_vrun("default", None, 0.30)]), ("fidelity", [_vrun("default", None, 0.50, pins=PIN)])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "variant", "--base", str(tmp_path / "full_v2"),
                           "--variant", str(tmp_path / "fidelity"), "--differs-in", "pins", "--strict"],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "fidelity" / "report" / "readings_v2" / "variant" / "variant.md").exists()


def test_a_pair_without_a_reading_is_not_ok_and_a_lost_stream_shows_among_the_base_runs_left_alone():
    nan = float("nan")
    base = pd.DataFrame([_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99"),
                         _vrun("default", None, nan, fold="shuttle")])
    variant = pd.DataFrame([_vrun("default", None, 0.50, pins=PIN), _vrun("default", None, 0.40, fold="shuttle", pins=PIN)])
    lost = {**_vrun("default", None, nan, fold="kdd99", pins=PIN), "status": "timeout"}     # kdd99 never finished
    t = RV.variant_tables(base, variant, "pins", attempted=pd.concat([variant, pd.DataFrame([lost])], ignore_index=True))
    assert t["pairs"].set_index("fold")["status"].to_dict() == {"covtype": "ok", "shuttle": "no reading"}
    assert list(t["cells"]["fold"]) == ["covtype"]
    (s,) = t["summary"].to_dict("records")
    assert (s["n_pairs"], s["n_ok"], s["n_no_reading"], s["n_base_only"], s["n_variant_only"]) == (2, 1, 1, 1, 0)
    assert RV.variant_tables(base, variant, "pins")["summary"].iloc[0]["n_base_only"] == 0   # unseen without the attempted rows
    assert list(t["summary"].columns) == RV.VARIANT_SUMMARY_COLS


def test_the_variant_command_refuses_a_missing_dir_an_unknown_reading_and_under_strict_a_pairing_without_one(tmp_path):
    import json

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return d

    nan = float("nan")
    base = write("full_v2", [_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99")])
    variant = write("fidelity", [_vrun("default", None, nan, pins=PIN),
                                 {**_vrun("default", None, nan, fold="kdd99", pins=PIN), "status": "error"}])
    args = ["variant", "--base", str(base), "--variant", str(variant), "--differs-in", "pins"]
    with pytest.raises(SystemExit, match="has no runs.jsonl"):
        RV.main(["variant", "--base", str(tmp_path / "typo"), "--variant", str(variant), "--differs-in", "pins"])
    with pytest.raises(SystemExit, match="has no runs.jsonl"):
        RV.main(["variant", "--base", str(base), "--variant", str(tmp_path / "typo"), "--differs-in", "pins"])
    assert not (tmp_path / "typo").exists() and not (variant / "report").exists()      # nothing written, no ghost dir
    with pytest.raises(SystemExit, match="--metric nope: no ok run of"):
        RV.main([*args, "--metric", "nope"])
    with pytest.raises(SystemExit, match="0 ok pairs, 0 pairs that differ in another protocol field, 1 without a reading"):
        RV.main([*args, "--strict"])
    s = pd.read_csv(variant / "report" / "readings_v2" / "variant" / "summary.csv").iloc[0]
    assert (s["n_ok"], s["n_no_reading"], s["n_base_only"]) == (0, 1, 1)                # kdd99: attempted, never ok
    assert "`n_base_only`" in (variant / "report" / "readings_v2" / "variant" / "variant.md").read_text()


def test_another_reading_of_the_variant_goes_to_a_folder_of_its_own(tmp_path):
    import json

    for name, rows in (("full_v2", [_vrun("default", None, 0.30)]), ("fidelity", [_vrun("default", None, 0.50, pins=PIN)])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    args = ["variant", "--base", str(tmp_path / "full_v2"), "--variant", str(tmp_path / "fidelity"), "--differs-in", "pins"]
    RV.main(args)
    rep = tmp_path / "fidelity" / "report" / "readings_v2"
    before = (rep / "variant" / "cells.csv").read_text()
    RV.main([*args, "--metric", "lag_ari_all_win_tail_mean"])
    assert (rep / "variant" / "cells.csv").read_text() == before                # the plan's tables are not overwritten
    other = pd.read_csv(rep / "variant_lag_ari_all_win_tail_mean" / "cells.csv")
    assert other["delta"].tolist() == pytest.approx([0.10])                     # half of each reading in the fixture
    assert (rep / "variant_lag_ari_all_win_tail_mean" / "variant_lag_ari_all_win_tail_mean.md").exists()


# --- on which machine each budget ran (plan 4b) ---------------------------------------------------------------

def test_the_machine_of_a_dir_is_read_from_its_environment_records_before_its_manifest(tmp_path):
    from conf_pipeline import _common as C
    from conf_pipeline import campaign as K

    def record(cpu, workers, command="conf_pipeline.run"):
        """A record with the keys of ``_common.record_environment``'s (read from a real one; values made up)."""
        argv = ["--algos", "DenStream", "--out-dir", "conf_pipeline/out/x",
                *(["--workers", str(workers)] if workers else []), "--timeout", "86400"]
        return {"time": "2026-11-09T11:23:07", "command": command, "argv": argv, "os": "Linux 7.0.0-38-generic",
                "platform": "Linux-7.0.0-38-generic-x86_64-with-glibc2.43", "machine": "x86_64", "processor": None,
                "cpu_model": cpu, "python": "3.13.15", "python_hash_seed": "0", "cpu_count_physical": 8,
                "cpu_count_logical": 16, "ram_total_gb": 30.69}

    def dir_with(name, *records):
        for r in records:
            C.append_jsonl(tmp_path / name / C.ENVIRONMENT_JSONL.name, r)
        return tmp_path / name

    amd, m3 = "AMD Ryzen 7 5800H with Radeon Graphics", "Apple M3 Pro"
    assert RV.machine_of(dir_with("one", record(amd, 16))) == {"workers": "16", "cpu_model": amd}
    same = dir_with("same", record(amd, 16), record(amd, 16), record(amd, 16, "conf_pipeline.sweep"))
    assert RV.machine_of(same) == {"workers": "16", "cpu_model": amd}
    assert RV.machine_of(dir_with("cpus", record(m3, 16), record(amd, 16))) == {"workers": "16",
                                                                               "cpu_model": f"{amd}; {m3}"}
    assert RV.machine_of(dir_with("counts", record(amd, 16), record(amd, 8)))["workers"] == "8,16"
    eq = {**record(amd, None), "argv": ["--workers=8"]}
    assert RV.machine_of(dir_with("eq", eq))["workers"] == "8"
    assert RV.machine_of(dir_with("no_flag", record(amd, 16), record(amd, None)))["workers"] == "1,16"  # run's default
    sweep = dir_with("sweep_no_flag", record(amd, 16), record(amd, None, "conf_pipeline.sweep"))
    assert RV.machine_of(sweep)["workers"] is None                      # the invoking command's argv: not known
    assert RV.machine_of(dir_with("abbrev", {**record(amd, None), "argv": ["--work", "4"]}))["workers"] == "4"
    both = dir_with("both", record(m3, 8))
    K.write_manifest(both, {"hardware": {"cpu_model": amd}, "history": [
        {"event": "created", "workers": 16, "status": {"confstream": {"ok": 1}}}]})
    assert RV.machine_of(both) == {"workers": "8", "cpu_model": m3}                 # the records win


def test_without_environment_records_the_machine_is_read_from_the_campaign_manifest(tmp_path):
    from conf_pipeline import campaign as K

    def launch(workers, done=None):
        """A history entry; ``done``: the inventory's jobs with a row when it finished (None: it never did)."""
        e = {"event": "resumed", "workers": workers}
        return e if done is None else {**e, "status": {"confstream": {"ok": done, "not run": 10 - done}}}

    def dir_with(name, *history):
        K.write_manifest(tmp_path / name, {"hardware": {"cpu_model": "CPU A"}, "history": list(history)})
        return tmp_path / name

    assert RV.machine_of(dir_with("one", launch(16, 10))) == {"workers": "16", "cpu_model": "CPU A"}
    assert RV.machine_of(dir_with("two", launch(16, 4), launch(8, 10)))["workers"] == "8,16"   # by count, not launch
    assert RV.machine_of(dir_with("idle", launch(16, 10), launch(32, 10)))["workers"] == "16"  # found nothing to run
    assert RV.machine_of(dir_with("cut", launch(16, 4), launch(8), launch(16, 10)))["workers"] == "8,16"  # stopped
    (tmp_path / "bare").mkdir()
    assert RV.machine_of(tmp_path / "bare") == {"workers": None, "cpu_model": None}


def test_a_budget_is_comparable_only_on_the_cpu_model_and_worker_count_of_the_protocols_own():
    def runs(e, c):
        return _budget_runs([("A", fold, 101, arm, e, c, 0.5, 3600.0) for fold in ("covtype", "scale_drift")
                             for arm in ("confstream", "frozen_prefix")])

    budgets = {"ec20_10": runs(20, 10), "ec15_7": runs(15, 7), "ec5_2": runs(5, 2)}
    a16 = {"workers": "16", "cpu_model": "CPU A"}

    def comparable(budgets=budgets, **machines):
        t = RV.budget_table(budgets, machines={"ec20_10": a16, "ec15_7": a16, "ec5_2": a16, **machines})
        assert list(t.columns[-4:]) == ["n_cells", "workers", "cpu_model", "comparable"] and len(t) == 4 * len(budgets)
        per = {b: g.tolist() for b, g in t.groupby("budget")["comparable"]}
        assert all(len(set(v)) == 1 for v in per.values())                         # every row of a budget alike
        return {b: v[0] for b, v in per.items()}

    assert comparable() == {"ec20_10": True, "ec15_7": True, "ec5_2": True}
    b = {"workers": "16", "cpu_model": "CPU B"}
    assert comparable(ec5_2=b) == {"ec20_10": True, "ec15_7": True, "ec5_2": False}
    assert comparable(ec15_7={"workers": "8", "cpu_model": "CPU A"})["ec15_7"] is False
    assert comparable(ec20_10=b) == {"ec20_10": True, "ec15_7": False, "ec5_2": False}     # the reference moved
    assert comparable(ec5_2={"workers": None, "cpu_model": None}) == {"ec20_10": True, "ec15_7": True, "ec5_2": None}
    assert comparable(ec5_2={"workers": None, "cpu_model": "CPU B"})["ec5_2"] is False     # a known difference
    assert comparable(ec5_2={"workers": None, "cpu_model": "CPU A"})["ec5_2"] is None      # one equal, one unknown
    assert set(comparable(ec20_10={"workers": None, "cpu_model": None}).values()) == {None}
    t = RV.budget_table(budgets, machines={"ec20_10": a16, "ec15_7": a16})                 # ec5_2 not given
    assert t.set_index("budget").loc["ec5_2", "comparable"].tolist() == [None] * 4
    assert t.set_index("budget").loc["ec15_7", "cpu_model"].tolist() == ["CPU A"] * 4
    no_ref = {k: v for k, v in budgets.items() if k != "ec20_10"}
    assert set(comparable(no_ref).values()) == {None}                                  # no protocol budget
    assert set(comparable({**budgets, "again": runs(20, 10)}, again=a16).values()) == {None}   # two of them
    # a dir whose runs were made on two machines or with two worker counts is comparable with nothing
    counts, cpus = {"workers": "8,16", "cpu_model": "CPU A"}, {"workers": "16", "cpu_model": "CPU A; CPU B"}
    assert comparable(ec15_7=counts)["ec15_7"] is False and comparable(ec5_2=cpus)["ec5_2"] is False
    assert comparable(ec20_10=counts, ec15_7=counts) == {"ec20_10": False, "ec15_7": False, "ec5_2": False}
    assert comparable(ec20_10=cpus, ec5_2={"workers": None, "cpu_model": None}) == {"ec20_10": False,
                                                                                   "ec15_7": False, "ec5_2": None}
    assert comparable(ec20_10=counts, ec5_2={"workers": None, "cpu_model": "CPU A"})["ec5_2"] is False  # partly known
    assert comparable(no_ref, ec5_2=counts) == {"ec15_7": None, "ec5_2": False}


def test_without_machines_the_budget_table_keeps_its_numbers_and_leaves_the_machine_empty():
    def runs(rows):
        return pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", "e_size", "e_test", RV.METRIC, "wall_s",
                                           "status"])

    budgets = {"ec5_2": runs([("A", "covtype", 101, "confstream", 5, 2, 0.4, 600.0, "ok"),
                              ("B", "covtype", 101, "confstream", 5, 2, 0.9, 600.0, "ok")]),
               "ec20_10": pd.concat([runs([("A", "covtype", 101, "confstream", 20, 10, 0.5, 3600.0, "ok")]),
                                     pd.DataFrame([_failed("B", "covtype", 101, "confstream")])], ignore_index=True)}
    new = ["workers", "cpu_model", "comparable"]
    plain = RV.budget_table(budgets)
    told = RV.budget_table(budgets, machines={b: {"workers": "16", "cpu_model": "CPU A"} for b in budgets})
    assert list(plain.columns) == ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total",
                                   "hours_per_run", "n_runs", "n_failed", "n_cells", *new]
    assert all(v is None for c in new for v in plain[c]) and told["comparable"].tolist() == [True, True]
    pd.testing.assert_frame_equal(plain.drop(columns=new), told.drop(columns=new))
    assert plain.set_index("budget").loc["ec20_10", "hours_total"] == pytest.approx(1.0)


def test_the_budgets_command_says_which_budgets_ran_on_another_machine(tmp_path):
    import json

    from conf_pipeline import _common as C
    from conf_pipeline import campaign as K

    def budget_dir(name, e, c, manifest=None, records=()):
        d = tmp_path / name
        d.mkdir()
        rows = [{"kind": "run", "algo": "A", "fold": "covtype", "arm": arm, "seed": 101, "model_seed": None,
                 "config_id": None, "status": "ok", "e_size": e, "e_test": c, RV.METRIC: base + 0.01 * e,
                 "wall_s": 600.0 * e} for arm, base in (("confstream", 0.3), ("frozen_prefix", 0.22))]
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        if manifest:
            K.write_manifest(d, {"hardware": {"cpu_model": manifest[0]}, "history": [
                {"event": "created", "workers": manifest[1], "status": {"confstream": {"ok": 1}}}]})
        for cpu, workers in records:
            C.append_jsonl(d / C.ENVIRONMENT_JSONL.name, {"time": "2026-11-09T11:23:07", "command": "conf_pipeline.run",
                                                          "argv": ["--out-dir", str(d), "--workers", str(workers)],
                                                          "machine": "x86_64", "cpu_model": cpu})
        return d

    dirs = {"ec20_10": budget_dir("e3", 20, 10, records=[("CPU A", 16), ("CPU A", 16)]),
            "ec15_7": budget_dir("b15", 15, 7, manifest=("CPU A", 16)),
            "ec10_5": budget_dir("b10", 10, 5, records=[("CPU A", 16), ("CPU A", 8)]),   # resumed with 8 workers
            "ec5_2": budget_dir("b5", 5, 2, manifest=("CPU B", 16)),
            "ec3_1": budget_dir("b3", 3, 1)}                                         # no record, no manifest
    RV.main(["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"])])
    rep = dirs["ec20_10"] / "report" / "readings_v2" / "budgets"
    t = pd.read_csv(rep / "quality_cost.csv").drop_duplicates("budget").set_index("budget")
    assert t["cpu_model"].fillna("").to_dict() == {"ec10_5": "CPU A", "ec15_7": "CPU A", "ec20_10": "CPU A",
                                                   "ec3_1": "", "ec5_2": "CPU B"}
    assert t.loc["ec10_5", "workers"] == "8,16" and t.loc["ec20_10", "comparable"] == True  # noqa: E712
    md = (rep / "budgets.md").read_text()
    assert "elapsed wall time inside the job processes" in md and "has no recorded duration" in md
    assert "more than one machine or worker count is listed as not comparable" in md
    assert "The same worker count is not the same load" in md and "with a hollow marker and on no line" in md
    assert "Not comparable with the protocol's own budget (20 members, 10 challengers): ec10_5, ec5_2." in md
    assert "Not known (no machine recorded for the budget or for the protocol's own): ec3_1." in md
    assert (rep / "quality_cost_real.png").exists()                                # the figure is still drawn
    same = [f"{k}={dirs[k]}" for k in ("ec20_10", "ec15_7")]
    RV.main(["budgets", "--dirs", *same, "--out", str(dirs["ec20_10"])])
    assert "Every budget ran on the machine of the protocol's own budget" in (rep / "budgets.md").read_text()


def test_the_figure_joins_only_the_comparable_budgets_of_an_arm_and_draws_the_others_hollow():
    assert RV.budget_marks([True, True, True]) == ([0, 1, 2], [])
    assert RV.budget_marks([True, False, True]) == ([0, 2], [1])             # the line goes from 0 to 2 past 1
    assert RV.budget_marks([None, True, np.False_]) == ([1], [0, 2])          # not known is hollow, never solid
    assert RV.budget_marks([np.True_, float("nan")]) == ([0], [1])            # a value read back from a CSV
    assert RV.budget_marks([None, None]) == ([], [0, 1])                      # a table made without machines


def test_the_quality_cost_figure_shows_a_hollow_point_for_a_budget_off_the_protocols_axis():
    import matplotlib.pyplot as plt

    def runs(e, c):
        return _budget_runs([("A", "covtype", 101, arm, e, c, base + 0.01 * e, 600.0 * e)
                             for arm, base in (("confstream", 0.3), ("frozen_prefix", 0.2))])

    budgets = {"ec20_10": runs(20, 10), "ec15_7": runs(15, 7), "ec5_2": runs(5, 2)}
    a16 = {"workers": "16", "cpu_model": "CPU A"}

    def drawn(machines):
        """Per arm, the hours of its filled points and of its hollow ones; the figure's notes and legend."""
        fig = RV.quality_cost_figure(RV.budget_table(budgets, machines=machines), "real")
        ax, out = fig.axes[0], {}
        for line in ax.lines:
            if len(line.get_xdata()):
                kind = "hollow" if line.get_markerfacecolor() == "none" else "solid"
                out.setdefault((kind, line.get_color()), []).extend(line.get_xdata())
                assert kind == "hollow" or line.get_linestyle() == "-"
        notes = [t.get_text() for t in fig.texts]
        legend = [t.get_text() for t in ax.get_legend().get_texts()]
        plt.close(fig)
        return {k: sorted(v) for k, v in out.items()}, notes, legend

    same, notes, legend = drawn({b: a16 for b in budgets})
    assert {kind for kind, _ in same} == {"solid"} and notes == [] and legend == ["confstream", "frozen_prefix"]
    assert all(v == pytest.approx([600.0 * 5 / 3600, 600.0 * 15 / 3600, 600.0 * 20 / 3600]) for v in same.values())
    other, notes, _ = drawn({**{b: a16 for b in budgets}, "ec15_7": {"workers": "8", "cpu_model": "CPU A"}})
    solid = [v for (kind, _), v in other.items() if kind == "solid"]
    hollow = [v for (kind, _), v in other.items() if kind == "hollow"]
    assert solid and all(v == pytest.approx([600.0 * 5 / 3600, 600.0 * 20 / 3600]) for v in solid)   # past ec15_7
    assert len(hollow) == 2 and all(v == pytest.approx([600.0 * 15 / 3600]) for v in hollow)          # one per arm
    assert notes == [RV.HOLLOW_NOTE]
    nothing, notes, legend = drawn(None)                                       # no machine known: every point hollow
    assert {kind for kind, _ in nothing} == {"hollow"} and sum(map(len, nothing.values())) == 6
    assert notes == [RV.HOLLOW_NOTE] and legend == ["confstream", "frozen_prefix"]


def test_the_factor_effects_and_the_stationary_controls_leave_the_implementation_variant_out(tmp_path):
    import json

    # DenStream gains 0.1 everywhere; its implementation variant 0.9: read beside it, it would move every mean
    rows = []
    for algo, gain in (("DenStream", 0.1), ("DenStreamPatchedFast", 0.9)):
        for seed in (101, 102):
            for fold in ("fd_abrupt_scale_noise_early", "fd_abrupt_scale_noise_late", "fd_stationary_noise"):
                for arm, v in (("confstream", 0.5 + gain), ("frozen_prefix", 0.5)):
                    rows.append({"kind": "run", "algo": algo, "fold": fold, "seed": seed, "arm": arm, "status": "ok",
                                 "model_seed": None, "config_id": None, RV.METRIC: v, "n_switches": 3})
    out = tmp_path / "e8_factorial"
    out.mkdir()
    (out / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    RV.main(["factors", "--out-dir", str(out)])
    rep = out / "report" / "readings_v2" / "factors"
    effects = pd.read_csv(rep / "effects.csv")
    assert np.allclose(effects["gain"], 0.1) and set(effects["n_streams"]) <= {1, 2}
    stationary = pd.read_csv(rep / "stationary.csv").set_index("fold")
    assert stationary.loc["fd_stationary_noise", "gain"] == pytest.approx(0.1)
    md = (rep / "factors.md").read_text(encoding="utf-8")
    assert md.count("DenStreamPatchedFast") == 1
    assert ("The three tables leave out the implementation variants `DenStreamPatchedFast` (`_common.IMPL_VARIANTS`)"
            in md)


def test_the_factors_reading_reads_each_same_identity_variant_on_its_own_without_the_implementation_variant(tmp_path):
    import json

    # online minus frozen-prefix per realisation; the implementation variant gains 0.9 everywhere: read beside
    # DenStream, it would move every mean
    gains = {"k_drift_same_ids": {101: 0.1, 102: 0.3}, "mixed_drift_same_ids": {101: -0.05, 102: -0.05},
             "fd_abrupt_scale_noise_early": {101: 0.2, 102: 0.2}, "stationary_k4": {101: -0.1, 102: -0.1}}
    rows = []
    for algo in ("DenStream", "DenStreamPatchedFast"):
        for fold, by_seed in gains.items():
            for seed, gain in by_seed.items():
                gain = 0.9 if algo == "DenStreamPatchedFast" else gain
                for arm, v in (("confstream", 0.5 + gain), ("frozen_prefix", 0.5)):
                    rows.append({"kind": "run", "algo": algo, "fold": fold, "seed": seed, "arm": arm, "status": "ok",
                                 "model_seed": None, "config_id": None, RV.METRIC: v, "n_switches": 2})
    out = tmp_path / "e8_factorial"
    out.mkdir()
    (out / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    RV.main(["factors", "--out-dir", str(out)])
    rep = out / "report" / "readings_v2" / "factors"
    same = pd.read_csv(rep / "same_identity.csv")
    stationary = pd.read_csv(rep / "stationary.csv")
    # the columns of the stationary controls, with the design each variant is a variant of beside its stream
    assert same.columns.tolist() == ["fold", "variant_of", *stationary.columns[1:]]
    same = same.set_index("fold")
    assert same["variant_of"].to_dict() == {"k_drift_same_ids": "k_drift", "mixed_drift_same_ids": "mixed_drift"}
    assert same.loc["k_drift_same_ids", "gain"] == pytest.approx(0.2)
    lo, hi = same.loc["k_drift_same_ids", ["low", "high"]]
    assert 0.1 - 1e-9 <= lo <= 0.2 <= hi <= 0.3 + 1e-9
    assert same.loc["mixed_drift_same_ids", "gain"] == pytest.approx(-0.05)
    assert same["n_realisations"].tolist() == [2, 2] and same["online_switches_mean"].tolist() == [2.0, 2.0]
    # the other two tables read neither variant
    assert stationary["fold"].tolist() == ["stationary_k4"] and stationary["gain"].iloc[0] == pytest.approx(-0.1)
    effects = pd.read_csv(rep / "effects.csv")
    assert set(effects["n_streams"]) == {1} and np.allclose(effects["gain"], 0.2)
    md = (rep / "factors.md").read_text(encoding="utf-8")
    assert "## same_identity" in md and "`readings_v2 same-identity` reads it beside its design's runs" in md
    assert "The three tables leave out the implementation variants `DenStreamPatchedFast`" in md


def test_every_setting_a_run_is_run_under_is_keyed_on_compared_or_left_out_with_its_reason():
    """What a run is run under, from the code: the manifest's protocol keys, every ``EnsembleConfig`` field, and
    every key of every job ``run.plan_jobs`` makes for the plan's campaigns (the child reads nothing else). Each one
    keys the pairing, is compared, or is left out with its kind and reason (``VARIANT_NOT_COMPARED``)."""
    import contextlib
    import dataclasses
    import io
    from pathlib import Path

    from benchmark.tuning.confstream import EnsembleConfig
    from conf_pipeline import campaign as K
    from conf_pipeline import manifest as M
    from conf_pipeline import run as R
    from conf_pipeline.campaigns import build_v2 as B

    settings = {*M.PROTOCOL_KEYS, *M.OPTIONAL_PROTOCOL_KEYS, *(f.name for f in dataclasses.fields(EnsembleConfig))}
    for cfg in B.campaigns().values():
        for group in cfg["groups"]:
            args = R.build_parser().parse_args(K.run_argv(cfg, group, Path("x"), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                jobs, skipped, _, _ = R.plan_jobs(args)
            settings |= {k for job in [*jobs, *(job for job, _ in skipped)] for k in job}
    compared, left_out = {*RV.VARIANT_KEY, *RV.VARIANT_PROTOCOL}, set(RV.VARIANT_NOT_COMPARED)
    assert not compared & left_out
    assert sorted(settings - compared - left_out) == []
    assert {kind for kind, _ in RV.VARIANT_NOT_COMPARED.values()} == {"logging", "derived", "not on rows"}


#: The fields of ``VARIANT_PROTOCOL``, written out: removing one from the reader fails the test below.
PROTOCOL_FIELDS = ("h", "n_samples", "n_samples_cap", "e_size", "e_test", "freeze_after_window", "stream_scaling",
                   "scaling_window", "seed_policy", "score_partition", "tie_break", "selection_signal", "p_reset",
                   "half_life_frac", "lam", "runtime_factor", "max_memory_mb", "max_micro_clusters", "data_seed",
                   "stream_sha256", "pins", "calibration_seed", "scaling_rule", "prefix_scaling", "sampler",
                   "reinit_after_freeze", "freeze_mode", "log_signals", "unit_override", "params_override",
                   "tail_freeze_window", "tail_from", "child_init")


def test_two_runs_that_differ_in_one_protocol_field_alone_do_not_pair_whatever_the_field():
    for field in PROTOCOL_FIELDS:
        differs_in = "lam" if field == "pins" else "pins"            # the field the reading is told about is not it
        base = pd.DataFrame([_vrun("default", None, 0.3)])
        variant = pd.DataFrame([_vrun("default", None, 0.5, **{field: "changed"})])
        status = RV.variant_tables(base, variant, differs_in)["pairs"]["status"].tolist()
        assert status == [f"protocol differs: {field}"], field
    assert sorted(PROTOCOL_FIELDS) == sorted(RV.VARIANT_PROTOCOL)       # a field the reader adds is added here


def test_a_field_a_row_lacks_reads_as_none_and_any_other_value_on_one_side_alone_is_a_difference():
    # the rows of _vrun carry none of the settings below, as rows written before those fields existed: such a row
    # pairs with a row whose value is None (absent), and with no row whose value is anything else (a default included)
    assert not {"calibration_seed", "scaling_rule", "prefix_scaling", "sampler", "unit_override"} & set(
        _vrun("default", None, 0.0))
    base = pd.DataFrame([_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99"),
                         {**_vrun("default", None, 0.30, fold="shuttle"), "calibration_seed": None, "sampler": None}])
    variant = pd.DataFrame([_vrun("default", None, 0.50, pins=PIN),          # absent on both sides (NaN, no column)
                            _vrun("default", None, 0.50, fold="kdd99", pins=PIN, prefix_scaling="standard"),
                            _vrun("default", None, 0.50, fold="shuttle", pins=PIN)])   # None beside absent
    t = RV.variant_tables(base, variant, "pins")
    assert t["pairs"].set_index("fold")["status"].to_dict() == {
        "covtype": "ok", "kdd99": "protocol differs: prefix_scaling", "shuttle": "ok"}
    assert sorted(t["cells"]["fold"]) == ["covtype", "shuttle"]
    oracle = {"unit_override": {"threshold": 0.5}, "params_override": None, "calibration_seed": 7}
    other = RV.variant_tables(pd.DataFrame([_vrun("oracle_static", None, 0.3, **oracle)]),
                              pd.DataFrame([_vrun("oracle_static", None, 0.5, pins=PIN, **{
                                  **oracle, "unit_override": {"threshold": 0.4}, "calibration_seed": 8})]), "pins")
    assert other["pairs"]["status"].tolist() == ["protocol differs: calibration_seed, unit_override"]
    # a fixed arm's own freeze_after_window is None: the region every arm is read on is in the tail fields
    tail = lambda k: {"freeze_after_window": None, "tail_freeze_window": k, "tail_from": k + 2}  # noqa: E731
    moved = RV.variant_tables(pd.DataFrame([_vrun("default", None, 0.3, **tail(20))]),
                              pd.DataFrame([_vrun("default", None, 0.5, pins=PIN, **tail(10))]), "pins")
    assert moved["pairs"]["status"].tolist() == ["protocol differs: tail_freeze_window, tail_from"]


def test_the_variant_groups_leave_the_implementation_variant_out_and_the_note_names_it(tmp_path):
    import json

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return d

    # DenStream moves by 0.1, its implementation variant by 0.9: read beside it, it would move every group
    moves = {"DenStream": 0.1, "DenStreamPatchedFast": 0.9}
    base = write("e8_factorial", [_vrun("default", None, 0.40, algo=a) for a in moves])
    variant = write("e8_lam", [_vrun("default", None, 0.40 + d, algo=a, lam=0.05) for a, d in moves.items()])
    RV.main(["variant", "--base", str(base), "--variant", str(variant), "--differs-in", "lam", "--strict"])
    rep = variant / "report" / "readings_v2" / "variant"
    for table in ("pairs", "cells"):                                    # paired and listed as any algorithm
        assert sorted(pd.read_csv(rep / f"{table}.csv")["algo"]) == sorted(moves), table
    groups = pd.read_csv(rep / "groups.csv").set_index("group")
    assert groups.loc["all", "delta"] == pytest.approx(0.1) and groups.loc["all", "n_cells"] == 1
    assert pd.read_csv(rep / "summary.csv").loc[0, "n_ok"] == 2
    md = (rep / "variant.md").read_text(encoding="utf-8")
    assert ("`groups` leaves out the implementation variants `DenStreamPatchedFast` (`_common.IMPL_VARIANTS`): each "
            "is read here against its own run in the base dir, never beside the protocol algorithms" in md)
    assert "River class" not in md
    # a dir whose only algorithm is not an implementation variant has no such sentence
    alone = write("fidelity", [_vrun("default", None, 0.50, algo="DenStream", pins=PIN)])
    RV.main(["variant", "--base", str(base), "--variant", str(alone), "--differs-in", "pins", "--strict"])
    assert "IMPL_VARIANTS" not in (alone / "report" / "readings_v2" / "variant" / "variant.md").read_text("utf-8")


# --- the small kept sets against the protocol's continued tuning (plan 5, task 4) ---------------------------------

def _kept_runs(e, c, values, arms=None, fold="covtype", seeds=(101,), wall=600.0):
    """Runs of one budget: ``values`` maps (algo, arm) to the tail ARI of every seed (a dict seed -> value for
    values that differ by seed); ``arms`` restricts the arms the budget ran."""
    rows = []
    for (algo, arm), v in values.items():
        if arms is not None and arm not in arms:
            continue
        for s in seeds:
            x = v.get(s) if isinstance(v, dict) else v
            if x is not None:
                rows.append((algo, fold, s, arm, e, c, x, wall * e))
    return _budget_runs(rows)


def test_the_kept_set_arms_are_read_at_the_budgets_that_ran_them_and_set_against_the_reference_online_arm():
    every = {("A", arm): v for arm, v in (("confstream", 0.5), ("frozen_prefix", 0.3), ("frozen_prefix_matched", 0.4),
                                          ("frozen_ensemble", 0.45), ("portfolio_renewal", 0.40))}
    every[("B", "confstream")], every[("B", "frozen_ensemble")] = 0.6, 0.7
    small = {k: v - 0.1 for k, v in every.items()}
    small[("B", "frozen_ensemble")] = None                           # B has no kept-set run at the small budgets
    three = ("confstream", "frozen_prefix", "frozen_prefix_matched")
    budgets = {"ec20_10": _kept_runs(20, 10, every), "ec10_5": _kept_runs(10, 5, small),
               "ec5_2": _kept_runs(5, 2, small), "ec15_7": _kept_runs(15, 7, every, arms=three),
               "ec20_2": _kept_runs(20, 2, every, arms=three)}
    q = RV.budget_table(budgets)
    held = q.groupby("arm")["budget"].apply(sorted).to_dict()
    assert held["frozen_ensemble"] == held["portfolio_renewal"] == ["ec10_5", "ec20_10", "ec5_2"]
    assert held["confstream"] == sorted(budgets) and len(RV.BUDGET_ARMS) == 5
    q = q.set_index(["budget", "arm"])
    # an arm's common cells are those every budget that HAS the arm reads: A alone for frozen_ensemble, though the
    # two budgets without it hold B; A and B for confstream
    assert q.loc[("ec20_10", "frozen_ensemble"), "ari"] == pytest.approx(0.45)
    assert q.loc[("ec20_10", "frozen_ensemble"), "n_cells"] == 1 and q.loc[("ec15_7", "confstream"), "n_cells"] == 2
    t = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10")
    assert list(t.columns) == RV.AGAINST_COLS
    pairs = set(zip(t["budget"], t["arm"]))
    # every (budget, arm) but the reference's online arm, the reference's other arms included
    assert pairs == {(b, a) for b, runs in budgets.items() for a in set(runs["arm"])} - {("ec20_10", "confstream")}
    d = t.set_index(["budget", "arm"])
    # paired on the runs both hold: B is not read at ec10_5, A and B are at the reference
    assert d.loc[("ec10_5", "frozen_ensemble"), "delta"] == pytest.approx(0.35 - 0.5)
    assert d.loc[("ec10_5", "frozen_ensemble"), "n_cells"] == 1
    assert d.loc[("ec20_10", "frozen_ensemble"), "delta"] == pytest.approx(((0.45 - 0.5) + (0.7 - 0.6)) / 2)
    assert d.loc[("ec20_10", "frozen_ensemble"), "n_cells"] == 2
    assert (d.loc[("ec5_2", "confstream"), "e_size"], d.loc[("ec5_2", "confstream"), "e_test"]) == (5, 2)
    assert set(t["group"]) == {"real"} and t["t_low"].isna().all()            # one source block: no interval
    assert RV.against_protocol(budgets, q.reset_index(), None).empty           # no reference, no row


def test_against_protocol_reads_one_small_budget_alone_against_its_own_online_arm():
    """The run plan's second reading of the kept sets: the dir of one small budget, that budget the reference, so
    that each kept set is set against continued tuning at the same budget."""
    values = {("A", "confstream"): 0.40, ("A", "frozen_prefix"): 0.20, ("A", "frozen_prefix_matched"): 0.30,
              ("A", "frozen_ensemble"): 0.35, ("A", "portfolio_renewal"): 0.45}
    budgets = {"ec10_5": _kept_runs(10, 5, values)}
    q = RV.budget_table(budgets, reference="ec10_5")
    assert set(q["budget"]) == {"ec10_5"} and set(q["arm"]) == set(RV.BUDGET_ARMS)
    assert RV.reference_budget(q, "ec10_5") == "ec10_5"
    t = RV.against_protocol(budgets, q, "ec10_5", margin=0.05).set_index("arm")
    # every arm of the budget but its own online arm, each against that online arm
    assert set(t.index) == set(RV.BUDGET_ARMS) - {RV.ONLINE} and set(t["budget"]) == {"ec10_5"}
    assert t["reference"].tolist() == pytest.approx([0.40] * 4) and set(zip(t["e_size"], t["e_test"])) == {(10, 5)}
    assert t.loc["frozen_ensemble", "delta"] == pytest.approx(0.35 - 0.40)
    assert t.loc["portfolio_renewal", "delta"] == pytest.approx(0.45 - 0.40)
    assert t.loc["frozen_prefix", "delta"] == pytest.approx(0.20 - 0.40)


def test_against_protocol_pairs_the_runs_of_two_dirs_on_algorithm_stream_and_seed():
    ref = _budget_runs([("A", "covtype", s, "confstream", 20, 10, v, 3600.0) for s, v in ((101, 0.5), (102, 0.7))]
                       + [("A", "covtype", 103, "confstream", 20, 10, 0.9, 3600.0)])
    # read back from another dir, its seeds are floats; seed 104 the reference never ran, seed 103 failed here
    other = _with_failed([_failed("A", "covtype", 103.0, "frozen_ensemble")],
                         _budget_runs([("A", "covtype", s, "frozen_ensemble", 5, 2, v, 600.0)
                                       for s, v in ((101.0, 0.4), (102.0, 0.4), (104.0, 0.1))]), first=False)
    budgets = {"ec20_10": ref, "ec5_2": other}
    (row,) = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10").to_dict("records")
    assert (row["budget"], row["arm"], row["n_cells"]) == ("ec5_2", "frozen_ensemble", 1)
    assert row["delta"] == pytest.approx(((0.4 - 0.5) + (0.4 - 0.7)) / 2)      # seeds 101 and 102, within the cell
    # the two sides averaged the same way, and the blocks on each side of 0
    assert (row["reference"], row["value"]) == (pytest.approx(0.6), pytest.approx(0.4))
    assert (row["n_blocks_above_0"], row["n_blocks_below_0"]) == (0, 1)


def test_against_protocol_averages_seeds_then_each_algorithm_in_a_block_then_algorithms_then_blocks():
    from conf_pipeline import _common as C
    from conf_pipeline import inference as I

    # BIRCH ran one stream of the INSECTS block, DBSTREAM two: pooled, the block would read (0.3 + 0.1 + 0.1) / 3;
    # BIRCH's covtype cell differs by seed (0.0 and 0.2)
    deltas = {("BIRCH", "covtype"): {101: 0.0, 102: 0.2}, ("BIRCH", "insects_abrupt_balanced"): 0.30,
              ("DBSTREAM", "covtype"): 0.10, ("DBSTREAM", "insects_abrupt_balanced"): 0.10,
              ("DBSTREAM", "insects_gradual_balanced"): 0.10, ("DBSTREAM", "scale_drift"): 0.05}
    rows_ref, rows_arm = [], []
    for (algo, fold), d in deltas.items():
        for s in (101, 102):
            rows_ref.append((algo, fold, s, "confstream", 20, 10, 0.4, 3600.0))
            rows_arm.append((algo, fold, s, "frozen_prefix", 5, 2, 0.4 + (d[s] if isinstance(d, dict) else d), 600.0))
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    budgets = {"ec20_10": _budget_runs(rows_ref), "ec5_2": _budget_runs(rows_arm)}
    t = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10")
    real = t[(t["budget"] == "ec5_2") & (t["group"] == "real")].iloc[0]
    assert (real["n_blocks"], real["n_cells"]) == (2, 5)
    assert real["delta"] == pytest.approx(0.15)                                # blocks 0.10 and (0.30 + 0.10) / 2
    _, low, high = I.t_interval([0.10, 0.20], RV.BLOCK_LEVEL)
    assert (real["t_low"], real["t_high"]) == (pytest.approx(low), pytest.approx(high)) and low < 0.15 < high
    drift = t[(t["budget"] == "ec5_2") & (t["group"] == "param_drift")].iloc[0]
    assert drift["delta"] == pytest.approx(0.05) and np.isnan(drift["t_low"]) and drift["n_blocks"] == 1
    # the variant reading averages the same way: one helper
    v = RV.variant_tables(pd.DataFrame([_vrun("default", None, 0.40, fold=f, algo=a) for a, f in deltas]),
                          pd.DataFrame([_vrun("default", None, 0.40 + (0.1 if isinstance(d, dict) else d), fold=f,
                                              algo=a, pins=PIN) for (a, f), d in deltas.items()]), "pins")["groups"]
    assert v.set_index("group").loc["real", "delta"] == pytest.approx(0.15)


def test_the_margin_columns_say_whether_the_interval_lies_within_the_margin_and_are_empty_without_one():
    rows_ref, rows_arm = [], []
    for fold, d in (("covtype", 0.10), ("kdd99", 0.20), ("scale_drift", 0.0)):
        rows_ref.append(("A", fold, 101, "confstream", 20, 10, 0.4, 3600.0))
        rows_arm.append(("A", fold, 101, "frozen_prefix", 5, 2, 0.4 + d, 600.0))
    budgets = {"ec20_10": _budget_runs(rows_ref), "ec5_2": _budget_runs(rows_arm)}
    q = RV.budget_table(budgets)

    def read(margin):
        t = RV.against_protocol(budgets, q, "ec20_10", margin).set_index("group")
        return t.loc["real"], t.loc["param_drift"]

    real, drift = read(None)
    assert np.isnan(real["margin"]) and real["inside_margin"] is None and drift["inside_margin"] is None
    # the interval of 0.10 and 0.20 over two blocks is about (-0.49, 0.79)
    assert -0.5 < real["t_low"] < -0.48 and 0.78 < real["t_high"] < 0.79
    real, drift = read(0.5)
    assert real["margin"] == 0.5 and real["inside_margin"] is False and drift["inside_margin"] is None   # one block
    assert read(0.8)[0]["inside_margin"] is True
    assert read(real["t_high"])[0]["inside_margin"] is False                   # strictly: reaching it is not inside


def test_the_hours_ratio_is_given_only_for_a_budget_comparable_with_the_reference():
    def runs(e, c, arm_walls):
        return _budget_runs([("A", "covtype", 101, arm, e, c, 0.5, w) for arm, w in arm_walls])

    budgets = {"ec20_10": runs(20, 10, [("confstream", 3600.0), ("frozen_ensemble", 1800.0)]),
               "ec5_2": runs(5, 2, [("confstream", 900.0), ("frozen_ensemble", 360.0)]),
               "ec15_7": runs(15, 7, [("confstream", 2700.0)]), "ec10_5": runs(10, 5, [("confstream", 1800.0)])}
    a16, b16 = {"workers": "16", "cpu_model": "CPU A"}, {"workers": "16", "cpu_model": "CPU B"}
    second = _budget_runs([("A", "covtype", 102, "confstream", 5, 2, 0.5, 1800.0)])   # a seed the reference lacks
    budgets["ec5_2"] = pd.concat([budgets["ec5_2"], second], ignore_index=True)
    q = RV.budget_table(budgets, machines={"ec20_10": a16, "ec5_2": a16, "ec15_7": b16})   # ec10_5: not known
    ratio = RV.against_protocol(budgets, q, "ec20_10").set_index(["budget", "arm"])["hours_ratio"]
    assert ratio[("ec5_2", "confstream")] == pytest.approx(0.25)                 # seed 101 alone: 102 is not paired
    assert ratio[("ec5_2", "frozen_ensemble")] == pytest.approx(0.1)
    assert ratio[("ec20_10", "frozen_ensemble")] == pytest.approx(0.5)
    assert np.isnan(ratio[("ec15_7", "confstream")]) and np.isnan(ratio[("ec10_5", "confstream")])
    plain = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10")
    assert plain["hours_ratio"].isna().all()                                  # without machines nothing is comparable


def test_a_failed_run_first_in_a_slice_decides_no_size_and_stops_no_reading():
    assert not {"wall_s", "e_size", "e_test", RV.METRIC} & set(_failed("A", "covtype", 101, "confstream"))
    ref = _with_failed([_failed("A", "covtype", 101, "confstream")],
                       _budget_runs([("A", "covtype", s, arm, 20, 10, 0.5, 3600.0) for s in (102, 103)
                                     for arm in ("confstream", "frozen_ensemble")]))
    # every frozen-prefix run of the small budget failed: the slice takes the budget's sizes
    small = _with_failed([_failed("A", "covtype", s, "frozen_prefix", "error", "boom") for s in (102, 103)],
                         _budget_runs([("A", "covtype", s, "confstream", 5, 2, 0.4, 600.0) for s in (102, 103)]))
    lost = pd.DataFrame([_failed("A", "covtype", 102, "confstream", "oom", "MemoryError")])   # no ok run at all
    budgets = {"ec20_10": ref, "ec5_2": small, "ec4_2": lost}
    q = RV.budget_table(budgets)
    by = q.set_index(["budget", "arm"])
    on = by.loc[("ec20_10", "confstream")]
    assert (on["e_size"], on["e_test"], on["n_runs"], on["n_failed"]) == (20, 10, 3, 1)
    fp = by.loc[("ec5_2", "frozen_prefix")]
    assert (fp["e_size"], fp["e_test"], fp["n_runs"], fp["n_failed"]) == (5, 2, 2, 2) and np.isnan(fp["ari"])
    assert np.isnan(fp["hours_total"]) and np.isnan(fp["hours_per_run"])     # no run with a recorded duration
    none = by.loc[("ec4_2", "confstream")]
    assert none["e_size"] is None and none["e_test"] is None and none["n_failed"] == 1
    assert RV.reference_budget(q) == "ec20_10"
    t = RV.against_protocol(budgets, q, "ec20_10").set_index(["budget", "arm"])
    assert t.loc[("ec5_2", "confstream"), "delta"] == pytest.approx(-0.1)
    assert (t.loc[("ec5_2", "confstream"), "e_size"], t.loc[("ec5_2", "confstream"), "e_test"]) == (5, 2)
    assert "ec4_2" not in set(t.index.get_level_values("budget"))
    # the notes read a table whose sizes are not all known
    assert "frozen_ensemble at ec20_10" in RV.against_note(q, "ec20_10", 0.05) and RV.machine_note(q, "ec20_10")


def test_the_hours_are_over_the_ok_runs_and_the_hours_ratio_is_given_beside_a_failed_run():
    # three reference runs on covtype, one a 48 h timeout with no recorded duration, two of 10 h each; on
    # scale_drift three of 1 h
    ref = _with_failed([_failed("A", "covtype", 103, "confstream", "timeout", "exceeded 172800s")],
                       _budget_runs([("A", "covtype", s, "confstream", 20, 10, 0.5, 36000.0) for s in (101, 102)]
                                    + [("A", "scale_drift", s, "confstream", 20, 10, 0.5, 3600.0)
                                       for s in (101, 102, 103)]
                                    # an ok run without a reading counts as failed: in no hours either
                                    + [("A", "scale_drift", 101, "frozen_prefix", 20, 10, 0.5, 3600.0),
                                       ("A", "scale_drift", 102, "frozen_prefix", 20, 10, None, 7200.0)]), first=False)
    small = _with_failed([_failed("A", "scale_drift", 103, "frozen_ensemble", "error", "boom")],
                         _budget_runs([("A", f, s, "confstream", 5, 2, 0.4, 900.0)
                                       for f in ("covtype", "scale_drift") for s in (101, 102, 103)]
                                      + [("A", "scale_drift", s, "frozen_ensemble", 5, 2, 0.4, 360.0)
                                         for s in (101, 102)]), first=False)
    budgets = {"ec20_10": ref, "ec5_2": small}
    a16 = {"workers": "16", "cpu_model": "CPU A"}
    q = RV.budget_table(budgets, machines={"ec20_10": a16, "ec5_2": a16})
    by = q.set_index(["budget", "arm", "group"])
    on = by.loc[("ec20_10", "confstream", "real")]
    assert (on["n_runs"], on["n_failed"]) == (3, 1)
    assert on["hours_total"] == pytest.approx(20.0) and on["hours_per_run"] == pytest.approx(10.0)
    fe = by.loc[("ec5_2", "frozen_ensemble", "param_drift")]
    assert fe["hours_per_run"] == pytest.approx(0.1) and (fe["n_runs"], fe["n_failed"]) == (3, 1)
    fp = by.loc[("ec20_10", "frozen_prefix", "param_drift")]
    assert (fp["hours_total"], fp["hours_per_run"], fp["n_runs"], fp["n_failed"]) == pytest.approx((1.0, 1.0, 2, 1))
    ratio = RV.against_protocol(budgets, q, "ec20_10").set_index(["budget", "arm", "group"])["hours_ratio"]
    # over the runs both sides hold with a reading: seeds 101 and 102, where the reference failed seed 103
    assert ratio[("ec5_2", "confstream", "real")] == pytest.approx(1800 / 72000)
    assert ratio[("ec5_2", "frozen_ensemble", "param_drift")] == pytest.approx(720 / 7200)   # this arm failed 103
    assert ratio[("ec5_2", "confstream", "param_drift")] == pytest.approx(0.25)
    note = RV.against_note(q, "ec20_10")
    assert "is not in the hours" in RV.machine_note(q) and "neither of the two has a failed run" not in note
    assert "summed over the runs `delta` pairs" in note and "`n_failed` of both sides is in `quality_cost`" in note


def test_the_hours_ratio_is_summed_over_the_runs_delta_pairs_whatever_failed_on_either_side():
    # the reference's online arm: on covtype 10 h and 20 h, seed 103 timed out; on scale_drift 1 h, 2 h and 3 h
    ref = _with_failed([_failed("A", "covtype", 103, "confstream", "timeout", "exceeded 172800s")],
                       _budget_runs([("A", "covtype", 101, "confstream", 20, 10, 0.5, 36000.0),
                                     ("A", "covtype", 102, "confstream", 20, 10, 0.7, 72000.0)]
                                    + [("A", "scale_drift", s, "confstream", 20, 10, 0.5, 3600.0 * (s - 100))
                                       for s in (101, 102, 103)]))
    small = _with_failed([_failed("A", "scale_drift", 103, "frozen_ensemble", "error", "boom")],
                         _budget_runs([("A", "covtype", 101, "confstream", 5, 2, 0.4, 900.0),
                                       ("A", "covtype", 102, "confstream", 5, 2, 0.6, 2700.0),
                                       ("A", "covtype", 103, "confstream", 5, 2, 0.4, 9000.0),   # the reference failed
                                       ("A", "scale_drift", 101, "confstream", 5, 2, 0.4, 900.0),
                                       ("A", "scale_drift", 102, "confstream", 5, 2, 0.4, 1800.0),
                                       ("A", "scale_drift", 103, "confstream", 5, 2, None, 50000.0),  # no reading
                                       ("A", "scale_drift", 101, "frozen_ensemble", 5, 2, 0.4, 360.0),
                                       ("A", "scale_drift", 102, "frozen_ensemble", 5, 2, 0.4, 1440.0),
                                       ("A", "covtype", 101, "frozen_ensemble", 5, 2, 0.4, 1800.0),
                                       ("A", "covtype", 104, "frozen_ensemble", 5, 2, 0.4, 99000.0)]))  # no reference
    other = _with_failed([_failed("A", "covtype", 102, "confstream")],
                         _budget_runs([("A", "covtype", 101, "confstream", 15, 7, 0.5, 1800.0)]))
    budgets = {"ec20_10": ref, "ec5_2": small, "ec15_7": other}
    a16, b16 = {"workers": "16", "cpu_model": "CPU A"}, {"workers": "16", "cpu_model": "CPU B"}
    q = RV.budget_table(budgets, machines={"ec20_10": a16, "ec5_2": a16, "ec15_7": b16})
    assert q.set_index(["budget", "arm", "group"]).loc[("ec20_10", "confstream", "real"), "n_failed"] == 1
    t = RV.against_protocol(budgets, q, "ec20_10").set_index(["budget", "arm", "group"])
    # a failed run on the reference side: seeds 101 and 102 alone, on both sides, as in `delta`
    on = t.loc[("ec5_2", "confstream", "real")]
    assert on["delta"] == pytest.approx(((0.4 - 0.5) + (0.6 - 0.7)) / 2)
    assert on["hours_ratio"] == pytest.approx((900 + 2700) / (36000 + 72000))
    # a failed run on this side, and a run of this side without a reading: in neither side
    assert t.loc[("ec5_2", "frozen_ensemble", "param_drift"), "hours_ratio"] == pytest.approx(
        (360 + 1440) / (3600 + 7200))
    assert t.loc[("ec5_2", "confstream", "param_drift"), "hours_ratio"] == pytest.approx(
        (900 + 1800) / (3600 + 7200))
    # a run ok on one side only (seed 104 here, seed 102 of the reference) is not in the ratio, as it is not in `delta`
    fe = t.loc[("ec5_2", "frozen_ensemble", "real")]
    assert fe["delta"] == pytest.approx(0.4 - 0.5) and fe["hours_ratio"] == pytest.approx(1800 / 36000)
    # paired, but not comparable with the reference: no ratio
    assert t.loc[("ec15_7", "confstream", "real"), "delta"] == pytest.approx(0.0)
    assert np.isnan(t.loc[("ec15_7", "confstream", "real"), "hours_ratio"])
    note = RV.against_note(q, "ec20_10")
    assert ("A job that failed (timeout, error, out of memory) has no recorded duration and no reading, so its run is "
            "in neither side") in note
    assert "a budget whose jobs failed can look cheaper or dearer than it was" in note


def test_the_reference_budget_is_the_protocols_own_by_default_or_the_one_named():
    def runs(e, c):
        return _budget_runs([("A", "covtype", 101, arm, e, c, 0.3 + 0.01 * e, 600.0 * e)
                             for arm in ("confstream", "frozen_ensemble")])

    budgets = {"ec20_10": runs(20, 10), "ec10_5": runs(10, 5), "ec4_2": runs(4, 2)}
    a16, b16 = {"workers": "16", "cpu_model": "CPU A"}, {"workers": "16", "cpu_model": "CPU B"}
    machines = {"ec20_10": b16, "ec10_5": a16, "ec4_2": a16}
    default = RV.budget_table(budgets, machines=machines)
    assert RV.reference_budget(default) == "ec20_10"
    assert default.drop_duplicates("budget").set_index("budget")["comparable"].to_dict() == {
        "ec10_5": False, "ec20_10": True, "ec4_2": False}
    named = RV.budget_table(budgets, machines=machines, reference="ec4_2")
    assert RV.reference_budget(named, "ec4_2") == "ec4_2"
    assert named.drop_duplicates("budget").set_index("budget")["comparable"].to_dict() == {
        "ec10_5": True, "ec20_10": False, "ec4_2": True}
    t = RV.against_protocol(budgets, named, "ec4_2")
    assert ("ec4_2", "confstream") not in set(zip(t["budget"], t["arm"])) and ("ec20_10", "confstream") in set(
        zip(t["budget"], t["arm"]))
    assert t.set_index(["budget", "arm"]).loc[("ec10_5", "confstream"), "delta"] == pytest.approx(0.06)
    note = RV.machine_note(named, "ec4_2")
    assert "Not comparable with the reference budget ec4_2 (4 members, 2 challengers): ec20_10." in note
    assert "protocol's own budget (" not in note
    assert "Not comparable with the protocol's own budget (20 members, 10 challengers): ec10_5, ec4_2." in (
        RV.machine_note(default))
    note = RV.against_note(named, "ec4_2")
    assert "continued tuning at the reference budget ec4_2 (4 members, 2 challengers)" in note
    with pytest.raises(ValueError, match="'ec3_1' is not one of the budgets"):
        RV.budget_table(budgets, reference="ec3_1")


def _budget_dirs(tmp_path, kept=("ec20_10", "ec10_5", "ec5_2")):
    """Budget dirs on disk: every arm of ``RV.BUDGET_ARMS`` at ``kept``, the three others elsewhere, two streams of
    two groups, one machine recorded for all."""
    import json

    from conf_pipeline import _common as C

    dirs = {}
    for name, e, c in (("ec20_10", 20, 10), ("ec15_7", 15, 7), ("ec10_5", 10, 5), ("ec5_2", 5, 2)):
        d = tmp_path / name
        d.mkdir()
        arms = RV.BUDGET_ARMS if name in kept else RV.BUDGET_ARMS[:3]
        rows = [{"kind": "run", "algo": "A", "fold": fold, "arm": arm, "seed": 101, "model_seed": 201,
                 "config_id": None, "status": "ok", "e_size": e, "e_test": c,
                 RV.METRIC: 0.2 + 0.01 * e + 0.02 * i, "wall_s": 60.0 * e * (i + 1)}
                for i, arm in enumerate(arms) for fold in ("covtype", "scale_drift")]
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        C.append_jsonl(d / C.ENVIRONMENT_JSONL.name, {"command": "conf_pipeline.run", "cpu_model": "CPU A",
                                                      "argv": ["--workers", "16"]})
        dirs[name] = d
    return dirs


def test_the_budgets_command_writes_the_table_against_the_protocol_beside_the_quality_cost_table(tmp_path):
    import matplotlib.pyplot as plt

    dirs = _budget_dirs(tmp_path)
    args = ["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"])]
    RV.main([*args, "--reference", "ec20_10", "--margin", "0.05"])
    rep = dirs["ec20_10"] / "report" / "readings_v2" / "budgets"
    assert {p.name for p in rep.iterdir()} == {"quality_cost.csv", "against_protocol.csv", "budgets.md",
                                               "quality_cost_real.png", "quality_cost_param_drift.png"}
    t = pd.read_csv(rep / "against_protocol.csv")
    assert list(t.columns) == RV.AGAINST_COLS and len(t) == (5 + 3 + 5 + 5 - 1) * 2        # every (budget, arm) x group
    assert set(t["margin"]) == {0.05} and t["inside_margin"].isna().all()              # one block per group
    assert t["hours_ratio"].notna().all()                                              # one machine for all
    kept = t[t["arm"] == "frozen_ensemble"]
    assert sorted(set(kept["budget"])) == ["ec10_5", "ec20_10", "ec5_2"]
    md = (rep / "budgets.md").read_text()
    assert "## against_protocol" in md
    assert "every (budget, arm, stream group) with an ok paired run is listed and none is chosen" in md
    assert ("continued tuning at the reference budget ec20_10 (20 members, 10 challengers), its online arm "
            "(confstream)") in md
    assert ("are read at the budgets that ran them: frozen_ensemble at ec20_10, ec10_5, ec5_2; portfolio_renewal at "
            "ec20_10, ec10_5, ec5_2.") in md
    assert "strictly within (-`margin`, +`margin`)" in md
    assert "The margin, 0.05 in tail ARI, is the value of `--margin`" in md
    assert "the declared absolute equivalence margin" in md
    assert "given only where `comparable` is True: between budgets run on one kind of machine with one number" in md
    assert "Every budget ran on the machine of the reference budget ec20_10 (20 members, 10 challengers)" in md
    # the figure draws the five arms, each in a colour of its own, every point on its arm's line
    table = pd.read_csv(rep / "quality_cost.csv")
    fig = RV.quality_cost_figure(table[table["group"] == "real"], "real")
    legend = [x.get_text() for x in fig.axes[0].get_legend().get_texts()]
    colours = {line.get_color() for line in fig.axes[0].lines if len(line.get_xdata())}
    plt.close(fig)
    assert legend == sorted(RV.BUDGET_ARMS) and len(colours) == 5
    # without a margin the two columns are empty, and the note says so
    RV.main(args)
    t = pd.read_csv(rep / "against_protocol.csv")
    assert t["margin"].isna().all() and t["inside_margin"].isna().all()
    md = (rep / "budgets.md").read_text()
    assert "No margin was given (`--margin`): `margin` and `inside_margin` are empty." in md


def test_the_budgets_command_follows_the_reference_it_names_and_refuses_an_unknown_one_before_writing(tmp_path):
    dirs = _budget_dirs(tmp_path)
    args = ["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec10_5"])]
    with pytest.raises(SystemExit, match=r"--reference ec4_2: not a budget of --dirs \(ec20_10, ec15_7, ec10_5, "
                                         r"ec5_2\)"):
        RV.main([*args, "--reference", "ec4_2"])
    for bad in ("0", "-0.05", "nan"):
        with pytest.raises(SystemExit, match=r"--margin .*: a margin must be greater than 0"):
            RV.main([*args, "--reference", "ec10_5", "--margin", bad])
    assert not any((d / "report").exists() for d in dirs.values())             # nothing written
    RV.main([*args, "--reference", "ec10_5"])
    rep = dirs["ec10_5"] / "report" / "readings_v2" / "budgets"
    t = pd.read_csv(rep / "against_protocol.csv")
    assert ("ec10_5", "confstream") not in set(zip(t["budget"], t["arm"]))
    assert ("ec20_10", "confstream") in set(zip(t["budget"], t["arm"]))
    md = (rep / "budgets.md").read_text()
    assert "continued tuning at the reference budget ec10_5 (10 members, 5 challengers)" in md
    assert "a budget not comparable with the reference budget ec10_5, or not known to be" in md


def test_the_hollow_note_of_the_figure_names_the_reference_budget(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    def runs(e, c):
        return _budget_runs([("A", "covtype", 101, "confstream", e, c, 0.3, 600.0 * e)])

    assert "worker count of E20C10" in RV.HOLLOW_NOTE == RV.hollow_note() != RV.hollow_note("E4C2")
    drawn, figure = [], RV.quality_cost_figure

    def keep(g, group, note=RV.HOLLOW_NOTE):
        drawn.append(note)
        return figure(g, group, note)

    monkeypatch.setattr(RV, "quality_cost_figure", keep)
    a16 = {"workers": "16", "cpu_model": "CPU A"}
    mini = {"ec4_2": runs(4, 2), "ec2_1": runs(2, 1)}
    table = RV.budget_table(mini, machines={"ec4_2": a16}, reference="ec4_2")        # ec2_1: not known, hollow
    RV.budget_figure(table, tmp_path, "ec4_2")
    RV.budget_figure(RV.budget_table({"ec20_10": runs(20, 10), "ec5_2": runs(5, 2)}), tmp_path)
    assert drawn == [RV.hollow_note("E4C2"), RV.HOLLOW_NOTE]
    fig = figure(table, "real", RV.hollow_note("E4C2"))
    assert [x.get_text() for x in fig.texts] == ["hollow: not run on the machine and worker count of E4C2, or not "
                                                 "known; joined by no line"]
    plt.close(fig)


def test_the_budgets_command_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    dirs = _budget_dirs(tmp_path)
    base = [sys.executable, "-m", "conf_pipeline.readings_v2", "budgets", "--dirs",
            *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"])]
    refused = subprocess.run([*base, "--reference", "nope"], capture_output=True, text=True)
    assert refused.returncode != 0 and "--reference nope: not a budget of --dirs" in refused.stderr
    assert not (dirs["ec20_10"] / "report").exists()
    done = subprocess.run([*base, "--reference", "ec20_10", "--margin", "0.05", "--strict"], capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr
    t = pd.read_csv(dirs["ec20_10"] / "report" / "readings_v2" / "budgets" / "against_protocol.csv")
    assert set(t["margin"]) == {0.05} and "ec20_10" in set(t["budget"])
    # one budget holding the online arm alone: nothing to set against it, and --strict says so after writing
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "runs.jsonl").write_text((dirs["ec20_10"] / "runs.jsonl").read_text().splitlines()[0] + "\n")
    failed = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "budgets", "--dirs",
                             f"ec20_10={lone}", "--out", str(lone), "--reference", "ec20_10", "--strict"],
                            capture_output=True, text=True)
    assert failed.returncode == 1 and failed.stderr.strip().endswith("against_protocol has no rows (--strict)")
    assert (lone / "report" / "readings_v2" / "budgets" / "against_protocol.csv").exists()


def test_the_budgets_command_reads_dirs_whose_first_row_of_a_slice_is_a_failed_run(tmp_path):
    import json

    dirs = _budget_dirs(tmp_path)
    for name, row in (("ec20_10", _failed("A", "covtype", 102, "confstream")),
                      ("ec5_2", _failed("A", "scale_drift", 102, "frozen_ensemble", "oom", "MemoryError"))):
        path = dirs[name] / "runs.jsonl"
        path.write_text(json.dumps(row) + "\n" + path.read_text())
    RV.main(["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"]),
             "--reference", "ec20_10", "--margin", "0.05", "--strict"])
    rep = dirs["ec20_10"] / "report" / "readings_v2" / "budgets"
    q = pd.read_csv(rep / "quality_cost.csv").set_index(["budget", "arm", "group"])
    on = q.loc[("ec20_10", "confstream", "real")]
    assert (on["e_size"], on["e_test"], on["n_runs"], on["n_failed"]) == (20, 10, 2, 1)
    assert on["hours_total"] == pytest.approx(on["hours_per_run"]) and on["hours_per_run"] == pytest.approx(1200 / 3600)
    t = pd.read_csv(rep / "against_protocol.csv").set_index(["budget", "arm", "group"])
    assert t.xs("real", level="group")["hours_ratio"].notna().all()        # the reference failed a run there
    assert t.loc[("ec5_2", "confstream", "real"), "hours_ratio"] == pytest.approx(300 / 1200)
    assert t.loc[("ec5_2", "frozen_ensemble", "param_drift"), "hours_ratio"] == pytest.approx(1200 / 1200)
    assert t.loc[("ec5_2", "confstream", "param_drift"), "hours_ratio"] == pytest.approx(300 / 1200)
    md = (rep / "budgets.md").read_text()
    assert "A failed job (timeout, error, out of memory) has no recorded duration" in md


def test_the_budgets_command_under_strict_fails_after_writing_when_a_table_it_must_fill_is_empty(tmp_path):
    import json

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return d

    def run(arm, e, c, seed):
        return {"kind": "run", "algo": "A", "fold": "covtype", "arm": arm, "seed": seed, "model_seed": 201,
                "config_id": None, "status": "ok", "e_size": e, "e_test": c, RV.METRIC: 0.3, "wall_s": 60.0}

    # the two budgets ran other seeds: no run pairs with the reference's
    ref, small = write("ec20_10", [run("confstream", 20, 10, 101)]), write("ec5_2", [run("confstream", 5, 2, 102)])
    args = ["budgets", "--dirs", f"ec20_10={ref}", f"ec5_2={small}", "--out", str(ref)]
    rep = ref / "report" / "readings_v2" / "budgets"
    for named in (["--reference", "ec20_10"], []):              # a reference named, and the protocol's own found
        with pytest.raises(SystemExit, match=r"budgets: against_protocol has no rows \(--strict\)$"):
            RV.main([*args, *named, "--strict"])
        assert len(pd.read_csv(rep / "quality_cost.csv")) == 2 and pd.read_csv(rep / "against_protocol.csv").empty
        assert (rep / "budgets.md").exists()
    RV.main(args)                                               # without --strict nothing changes
    # no reference named or found (no budget with the protocol's sizes): an empty against_protocol is no failure
    RV.main(["budgets", "--dirs", f"ec5_2={small}", "--out", str(small), "--strict"])
    # no budget arm at all: quality_cost is empty too
    other = write("ec10_5", [run("random_after_prefix", 10, 5, 101)])
    with pytest.raises(SystemExit, match=r"budgets: quality_cost has no rows \(--strict\)$"):
        RV.main(["budgets", "--dirs", f"ec10_5={other}", "--out", str(other), "--strict"])
    with pytest.raises(SystemExit, match="quality_cost has no rows and against_protocol has no rows"):
        RV.main(["budgets", "--dirs", f"ec10_5={other}", "--out", str(other), "--reference", "ec10_5", "--strict"])
    assert (other / "report" / "readings_v2" / "budgets" / "quality_cost.csv").exists()
    # the passing case
    (tmp_path / "every").mkdir()
    dirs = _budget_dirs(tmp_path / "every")
    RV.main(["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"]),
             "--reference", "ec20_10", "--strict"])


# --- the same-identity variants beside their designs (plan 5, task 5) ----------------------------------------------

def _pwin(fold, arm, seed, hashes, algo="BIRCH", model_seed=None):
    """The window rows of one run: ``hashes`` holds (pred_sha, lag_pred_sha) of windows 1, 2, ..."""
    return [{"kind": "window", "algo": algo, "fold": fold, "arm": arm, "seed": seed, "model_seed": model_seed,
             "window": w, "pred_sha": p, "lag_pred_sha": q} for w, (p, q) in enumerate(hashes, start=1)]


def _same_id_dirs(tmp_path, variant_rows, design_rows, variant_windows=(), design_windows=(), name="e8_factorial"):
    """A dir of same-identity variants (``name``) and a dir of their designs, with these run and window rows."""
    import json

    dirs = []
    for d, rows, windows in ((tmp_path / name, variant_rows, variant_windows),
                             (tmp_path / "e3_mechanism_v2", design_rows, design_windows)):
        d.mkdir(exist_ok=True)
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (d / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in windows), encoding="utf-8")
        dirs.append(d)
    return dirs


def test_a_same_identity_variant_run_pairs_with_its_designs_run_and_is_meant_to_differ_in_the_streams_digest():
    v, d, nan = "k_drift_same_ids", "k_drift", float("nan")
    designs = pd.DataFrame([*(_vrun(arm, s, x, fold=d) for arm, x in (("confstream", 0.50), ("frozen_prefix", 0.40))
                              for s in (101, 102, 104)),
                            _vrun("confstream", 101, 0.90, fold="scale_drift"),     # another stream
                            _vrun("frozen_reinit", 101, 0.30, fold=d)])            # an arm no variant run has
    variants = pd.DataFrame([_vrun("confstream", 101, 0.70, fold=v), _vrun("confstream", 102, 0.65, fold=v),
                             _vrun("frozen_prefix", 101, 0.45, fold=v, h=500),       # another window length
                             _vrun("frozen_prefix", 102, 0.40, fold=v, stream_sha256=f"sha-{d}"),  # the design's
                             _vrun("confstream", 104, nan, fold=v),                   # no reading
                             _vrun("confstream", 103, 0.10, fold=v),                  # no design run on seed 103
                             _vrun("default", None, 0.20, fold=v),                    # no design run of the arm
                             _vrun("confstream", 101, 0.80, fold="stationary_k4")])   # not a same-identity variant
    p = RV.same_identity_pairs(designs, variants)
    assert list(p.columns) == RV.SAME_ID_PAIR_COLS
    assert p[["fold", "variant_of"]].drop_duplicates().values.tolist() == [[v, d]]
    # the digests differ on an ok pair: the field the variant reader is told the two runs differ in
    assert p.set_index(["arm", "seed"])["status"].to_dict() == {
        ("confstream", 101): "ok", ("confstream", 102): "ok", ("frozen_prefix", 101): "protocol differs: h",
        ("frozen_prefix", 102): "same setting", ("confstream", 104): "no reading", ("confstream", 103): RV.NO_DESIGN}
    ok = p[p["status"] == "ok"]
    assert ok["delta"].tolist() == pytest.approx([0.20, 0.15]) and ok["design"].tolist() == pytest.approx([0.50, 0.50])
    alone = p[p["status"] == RV.NO_DESIGN].iloc[0]
    assert alone["variant"] == pytest.approx(0.10) and pd.isna(alone["design"]) and pd.isna(alone["delta"])
    # the arms read are named: the default arm's run then has no design run beside it
    named = RV.same_identity_pairs(designs, variants, arms=["confstream", "default"])
    assert set(named["arm"]) == {"confstream", "default"}
    assert named.loc[named["arm"] == "default", "status"].tolist() == [RV.NO_DESIGN]
    # no design run at all, no variant at all: every column, no row of the second
    assert set(RV.same_identity_pairs(designs.iloc[0:0], variants, arms=["confstream"])["status"]) == {RV.NO_DESIGN}
    assert RV.same_identity_pairs(designs.iloc[0:0], variants).empty         # by default the arms the designs hold
    none = RV.same_identity_pairs(designs, variants[variants["fold"] != v])
    assert none.empty and list(none.columns) == RV.SAME_ID_PAIR_COLS


def test_two_runs_made_the_same_predictions_when_they_have_the_same_windows_and_the_same_hashes_on_each():
    v, d = "k_drift_same_ids", "k_drift"
    designs = pd.DataFrame([_vrun("confstream", s, 0.5, fold=d) for s in (101, 102, 103, 104)])
    variants = pd.DataFrame([_vrun("confstream", s, 0.6, fold=v) for s in (101, 102, 103, 104, 105)])
    pairs = RV.same_identity_pairs(designs, variants)
    same = [("a1", None), ("a2", "a1"), ("a3", "a2")]
    vw = pd.DataFrame([*(w for s in (101, 102, 103) for w in _pwin(v, "confstream", s, same)),
                       *_pwin(v, "confstream", 104, same[:2])])
    dw = pd.DataFrame([*_pwin(d, "confstream", 101, same),
                       *_pwin(d, "confstream", 102, [*same[:2], ("a3", "b2")]),   # the lagged member parts on window 3
                       *_pwin(d, "confstream", 103, [(None, None)] * 3),         # a log without the hash
                       *_pwin(d, "confstream", 104, same)])                       # a window the variant run lacks
    t = RV.same_predictions(pairs, vw, dw)
    assert list(t.columns) == [*RV.SAME_ID_PAIR_COLS, *RV.PREDICTION_COLS]
    t = t.set_index("seed")
    assert t["same_predictions"].to_dict() == {101: True, 102: False, 103: None, 104: False, 105: None}
    first = {k: None if pd.isna(x) else int(x) for k, x in t["first_differing_window"].items()}
    assert first == {101: None, 102: 3, 103: None, 104: 3, 105: None}
    assert t["n_windows"].to_dict() == {101: 3, 102: 3, 103: 3, 104: 2, 105: 0}
    # the latest row of a window counts, and a run's rows are told apart by its model seed
    again = pd.concat([vw, pd.DataFrame(_pwin(v, "confstream", 102, [*same[:2], ("a3", "b2")]))], ignore_index=True)
    assert RV.same_predictions(pairs, again, dw).set_index("seed").loc[102, "same_predictions"] is True
    other = pd.DataFrame(_pwin(v, "confstream", 101, same, model_seed=201))
    assert RV.same_predictions(pairs, other, dw).set_index("seed").loc[101, "same_predictions"] is None


def test_the_same_identity_tables_average_each_algorithm_then_the_algorithms_within_a_realisation():
    v, d = "k_drift_same_ids", "k_drift"
    design, variant = [], []
    # (algo, arm, seed, model seed): variant reading; every design reading is 0.50 online and 0.40 frozen
    values = {("BIRCH", "confstream", 101, None): 0.60, ("BIRCH", "confstream", 102, None): 0.70,
              ("DBSTREAM", "confstream", 101, None): 0.50, ("DBSTREAM", "confstream", 102, None): 0.60,
              ("BIRCH", "frozen_prefix", 101, 201): 0.40, ("BIRCH", "frozen_prefix", 101, 202): 0.20,
              ("BIRCH", "frozen_prefix", 102, None): 0.30, ("DBSTREAM", "frozen_prefix", 101, None): 0.40,
              ("DBSTREAM", "frozen_prefix", 102, None): 0.40,
              **{("DenStreamPatchedFast", arm, s, None): 0.95 for arm in ("confstream", "frozen_prefix")
                 for s in (101, 102)}}
    for (algo, arm, seed, ms), x in values.items():
        design.append(_vrun(arm, seed, 0.50 if arm == "confstream" else 0.40, fold=d, algo=algo, model_seed=ms))
        variant.append(_vrun(arm, seed, x, fold=v, algo=algo, model_seed=ms))
    # a third realisation whose pair differs in another field: in no mean
    design.append(_vrun("confstream", 103, 0.50, fold=d, algo="DBSTREAM"))
    variant.append(_vrun("confstream", 103, 0.90, fold=v, algo="DBSTREAM", h=500))
    pairs = RV.same_identity_pairs(pd.DataFrame(design), pd.DataFrame(variant))
    same = [("a1", None), ("a2", "a1")]
    vw = pd.DataFrame([*_pwin(v, "confstream", 101, same), *_pwin(v, "confstream", 102, same)])
    dw = pd.DataFrame([*_pwin(d, "confstream", 101, same), *_pwin(d, "confstream", 102, [same[0], ("b2", "a1")])])
    t = RV.same_identity_tables(RV.same_predictions(pairs, vw, dw), n_boot=500)
    assert list(t) == ["pairs", "by_arm", "gains"]
    assert list(t["by_arm"].columns) == RV.SAME_ID_ARM_COLS and list(t["gains"].columns) == RV.SAME_ID_GAIN_COLS
    assert set(t["pairs"]["algo"]) == {"BIRCH", "DBSTREAM", "DenStreamPatchedFast"}     # listed, in no mean
    arm = t["by_arm"].set_index("arm")
    assert set(arm["fold"]) == {v} and set(arm["variant_of"]) == {d}
    on = arm.loc["confstream"]
    # per realisation over the two algorithms: 101 (0.10 + 0.00) / 2, 102 (0.20 + 0.10) / 2
    assert (on["delta"], on["variant"], on["design"], on["se"]) == pytest.approx((0.10, 0.60, 0.50, 0.05))
    assert 0.05 - 1e-9 <= on["low"] < on["high"] <= 0.15 + 1e-9
    assert (on["n_realisations"], on["n_pairs"]) == (2, 4)
    assert (on["n_same_predictions"], on["n_other_predictions"], on["n_not_logged"]) == (1, 1, 2)
    # BIRCH's two model seeds on 101 are one cell (-0.10), not two beside DBSTREAM's: pooled, 101 would read -0.0667
    fr = arm.loc["frozen_prefix"]
    assert (fr["delta"], fr["se"]) == pytest.approx((-0.05, 0.0)) and (fr["n_realisations"], fr["n_pairs"]) == (2, 5)
    (g,) = t["gains"].to_dict("records")
    # online minus frozen per (algorithm, realisation): variant 0.30 0.40 0.10 0.20, design 0.10 everywhere
    assert (g["fold"], g["variant_of"], g["n_realisations"], g["n_cells"]) == (v, d, 2, 4)
    assert (g["gain_variant"], g["gain_design"], g["delta"], g["se"]) == pytest.approx((0.25, 0.10, 0.15, 0.05))
    assert 0.10 - 1e-9 <= g["low"] < g["high"] <= 0.20 + 1e-9
    # a cell with an ok pair under one arm alone is in no gain: realisation 102 has no frozen-prefix pair
    one = RV.same_identity_pairs(
        pd.DataFrame([_vrun(arm, s, 0.5, fold=d) for arm in ("confstream", "frozen_prefix") for s in (101, 102)]),
        pd.DataFrame([_vrun("confstream", 101, 0.7, fold=v), _vrun("frozen_prefix", 101, 0.5, fold=v),
                      _vrun("confstream", 102, 0.9, fold=v)]))
    (g,) = RV.same_identity_tables(RV.same_predictions(one, vw.iloc[0:0], dw.iloc[0:0]), n_boot=100)["gains"].to_dict(
        "records")
    assert (g["n_cells"], g["n_realisations"]) == (1, 1) and g["gain_variant"] == pytest.approx(0.2)
    # with no ok pair: the columns, no row
    empty = RV.same_identity_tables(RV.same_predictions(pairs.iloc[0:0], vw, dw))
    assert empty["by_arm"].empty and list(empty["by_arm"].columns) == RV.SAME_ID_ARM_COLS
    assert empty["gains"].empty and list(empty["gains"].columns) == RV.SAME_ID_GAIN_COLS


def test_the_same_identity_command_writes_three_tables_beside_the_variants_and_strict_refuses_an_unreadable_pairing(
        tmp_path):
    v, d = "k_drift_same_ids", "k_drift"
    same = [("a1", None), ("a2", "a1")]
    rows_v, rows_d, win_v, win_d = [], [], [], []
    for algo in ("BIRCH", "DenStreamPatchedFast"):
        for arm in ("confstream", "frozen_prefix"):
            rows_v.append(_vrun(arm, 101, 0.6, fold=v, algo=algo))
            rows_d.append(_vrun(arm, 101, 0.5, fold=d, algo=algo))
            win_v += _pwin(v, arm, 101, same, algo=algo)
            win_d += _pwin(d, arm, 101, same if arm == "confstream" else [same[0], ("b2", "a1")], algo=algo)
    rows_v.append(_vrun("default", 101, 0.3, fold=v))                       # e3 runs no default arm
    rows_d.append(_vrun("frozen_reinit", 101, 0.3, fold=d))
    variants, designs = _same_id_dirs(tmp_path, rows_v, rows_d, win_v, win_d)
    # the frozen-prefix runs part on window 2: written first, then refused
    with pytest.raises(SystemExit, match="2 pairs whose predictions differ, 0 not logged"):
        RV.main(["same-identity", "--variants", str(variants), "--designs", str(designs), "--strict"])
    rep = variants / "report" / "readings_v2" / "same_identity"
    assert {p.name for p in rep.iterdir()} == {"pairs.csv", "by_arm.csv", "gains.csv", "same_identity.md"}
    assert not (designs / "report").exists()
    pairs = pd.read_csv(rep / "pairs.csv")
    assert list(pairs.columns) == [*RV.SAME_ID_PAIR_COLS, *RV.PREDICTION_COLS] and len(pairs) == 4
    assert pairs["same_predictions"].tolist() == [True, False, True, False]
    assert pd.read_csv(rep / "by_arm.csv")["delta"].tolist() == pytest.approx([0.1, 0.1])
    md = (rep / "same_identity.md").read_text(encoding="utf-8")
    for words in ("a sensitivity reading, outside the declared families",
                  "what differs is whether a cluster keeps its label across a change",
                  "the design run of the same algorithm, arm, seed and model seed",
                  "every field of `VARIANT_PROTOCOL` but the stream's digest (`stream_sha256`",
                  "The variant runs under default, which", "`same_predictions`: whether the two runs made the same "
                  "predictions window by window",
                  "Of the 4 pairs with both runs, 2 made the same predictions, 2 did not",
                  "`delta` is the labelling's alone only for the pairs whose predictions agree",
                  "the check is of the predictions the runs made in sequence",
                  "cannot show that the labelling does not matter",
                  "The two tables leave out the implementation variants `DenStreamPatchedFast`"):
        assert words in md, words
    assert "hangs on that labelling" not in md and "the predictions the lagged reading scores" not in md
    # a pair that differs in another protocol field beside an ok one: written first, then refused
    other = tmp_path / "other"
    _same_id_dirs(tmp_path, [_vrun("confstream", 101, 0.6, fold=v), _vrun("frozen_prefix", 101, 0.6, fold=v, h=500)],
                  rows_d, name="other")
    with pytest.raises(SystemExit, match="1 ok pairs of protocol algorithms, 1 pairs that differ in another protocol "
                                         "field"):
        RV.main(["same-identity", "--variants", str(other), "--designs", str(designs), "--strict"])
    assert (other / "report" / "readings_v2" / "same_identity" / "pairs.csv").exists()
    RV.main(["same-identity", "--variants", str(other), "--designs", str(designs)])      # not strict: it reads
    # a dir without a same-identity variant: under --strict no pair is ok; without, tables that read back empty
    bare = tmp_path / "bare"
    _same_id_dirs(tmp_path, [_vrun("confstream", 101, 0.6, fold="stationary_k4")], rows_d, name="bare")
    with pytest.raises(SystemExit, match="0 ok pairs"):
        RV.main(["same-identity", "--variants", str(bare), "--designs", str(designs), "--strict"])
    for table, cols in (("pairs", [*RV.SAME_ID_PAIR_COLS, *RV.PREDICTION_COLS]), ("by_arm", RV.SAME_ID_ARM_COLS),
                        ("gains", RV.SAME_ID_GAIN_COLS)):
        back = pd.read_csv(bare / "report" / "readings_v2" / "same_identity" / f"{table}.csv")
        assert back.empty and list(back.columns) == cols, table
    with pytest.raises(SystemExit, match="has no runs.jsonl"):
        RV.main(["same-identity", "--variants", str(tmp_path / "typo"), "--designs", str(designs)])
    assert not (tmp_path / "typo").exists()


def test_same_identity_under_strict_fails_on_a_pair_whose_predictions_differ_and_not_on_one_not_logged(tmp_path):
    v, d = "k_drift_same_ids", "k_drift"
    same, arms = [("a1", None), ("a2", "a1")], ("confstream", "frozen_prefix")
    rows_v = [_vrun(arm, 101, 0.6, fold=v) for arm in arms]
    rows_d = [_vrun(arm, 101, 0.5, fold=d) for arm in arms]
    win_v = [w for arm in arms for w in _pwin(v, arm, 101, same)]
    agree = [w for arm in arms for w in _pwin(d, arm, 101, same)]
    variants, designs = _same_id_dirs(tmp_path, rows_v, rows_d, win_v, agree)
    args = ["same-identity", "--variants", str(variants), "--designs", str(designs), "--strict"]
    rep = variants / "report" / "readings_v2" / "same_identity"
    RV.main(args)                                                # every pair made the same predictions
    assert pd.read_csv(rep / "pairs.csv")["same_predictions"].tolist() == [True, True]
    # the design's frozen-prefix run parts on window 2: written first, then refused
    _same_id_dirs(tmp_path, rows_v, rows_d, win_v,
                  [*_pwin(d, "confstream", 101, same), *_pwin(d, "frozen_prefix", 101, [same[0], ("b2", "a1")])])
    with pytest.raises(SystemExit, match="2 ok pairs of protocol algorithms, 0 pairs that differ in another "
                                         "protocol field, 1 pairs whose predictions differ, 0 not logged"):
        RV.main(args)
    assert pd.read_csv(rep / "pairs.csv")["same_predictions"].tolist() == [True, False]
    # no hash on either side: not logged, counted in the note, and no failure
    _same_id_dirs(tmp_path, rows_v, rows_d)
    RV.main(args)
    assert "Of the 2 pairs with both runs, 0 made the same predictions, 0 did not" in (
        rep / "same_identity.md").read_text(encoding="utf-8")
    assert "2 are not logged" in (rep / "same_identity.md").read_text(encoding="utf-8")
    # the only ok pairs are an implementation variant's: no ok pair of a protocol algorithm
    impl = [_vrun(arm, 101, 0.6, fold=v, algo="DenStreamPatchedFast") for arm in arms]
    only, _ = _same_id_dirs(tmp_path, impl, [_vrun(arm, 101, 0.5, fold=d, algo="DenStreamPatchedFast") for arm in arms],
                            name="impl")
    with pytest.raises(SystemExit, match="0 ok pairs of protocol algorithms"):
        RV.main(["same-identity", "--variants", str(only), "--designs", str(designs), "--strict"])


def test_the_same_identity_command_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    variants, designs = _same_id_dirs(tmp_path, [_vrun("confstream", 101, 0.6, fold="k_drift_same_ids")],
                                      [_vrun("confstream", 101, 0.5, fold="k_drift")])
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "same-identity", "--variants",
                           str(variants), "--designs", str(designs), "--strict"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert pd.read_csv(variants / "report" / "readings_v2" / "same_identity" / "pairs.csv")["status"].tolist() == ["ok"]


def test_every_table_of_the_factors_reading_reads_back_with_its_columns_on_a_dir_without_one_kind_of_stream(tmp_path):
    import json

    def factors(name, folds):
        rows = [{"kind": "run", "algo": "DenStream", "fold": f, "seed": seed, "arm": arm, "status": "ok",
                 "model_seed": None, "config_id": None, RV.METRIC: 0.6 if arm == "confstream" else 0.5,
                 "n_switches": 1} for f in folds for seed in (101, 102) for arm in ("confstream", "frozen_prefix")]
        out = tmp_path / name
        out.mkdir()
        (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        RV.main(["factors", "--out-dir", str(out)])
        return {t: pd.read_csv(out / "report" / "readings_v2" / "factors" / f"{t}.csv")
                for t in ("effects", "stationary", "same_identity")}

    every = factors("every", ["fd_abrupt_scale_noise_late", "stationary_k4", "k_drift_same_ids"])
    assert all(len(t) for t in every.values())
    # a dir of factorial streams alone (as lam_v2's), and one of a control alone: each table its columns, no row
    for name, folds, empty in (("late", ["fd_abrupt_scale_noise_late"], {"stationary", "same_identity"}),
                               ("control", ["stationary_k4"], {"effects", "same_identity"})):
        read = factors(name, folds)
        for t, df in read.items():
            assert list(df.columns) == list(every[t].columns), (name, t)
            assert df.empty == (t in empty), (name, t)


def test_the_factors_reading_writes_every_table_when_a_control_has_no_frozen_prefix_run(tmp_path):
    import json

    arms = {"fd_abrupt_scale_noise_late": ("confstream", "frozen_prefix"), "stationary_k4": ("confstream",)}
    rows = [{"kind": "run", "algo": "DenStream", "fold": f, "seed": seed, "arm": arm, "status": "ok",
             "model_seed": None, "config_id": None, RV.METRIC: 0.6 if arm == "confstream" else 0.5, "n_switches": 1}
            for f, held in arms.items() for seed in (101, 102) for arm in held]
    assert RV.paired_gain(pd.DataFrame(rows[-2:])).empty                     # one arm: no gain, no error
    out = tmp_path / "e8_factorial"
    out.mkdir()
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    RV.main(["factors", "--out-dir", str(out)])
    rep = out / "report" / "readings_v2" / "factors"
    stationary = pd.read_csv(rep / "stationary.csv")
    assert stationary.empty and list(stationary.columns) == RV.STREAM_GAIN_COLS
    assert np.allclose(pd.read_csv(rep / "effects.csv")["gain"], 0.1) and (rep / "same_identity.csv").exists()


# --- inheritance: how the children of a run under child_init inherit came about (plan 6, task 4) --------------------

def _inherit_row(algo, fold, seed, in_place, fresh, wall, errors=0, reasons=None, inert=None, child_init="inherit"):
    row = {"kind": "run", "status": "ok", "algo": algo, "fold": fold, "arm": "confstream", "seed": seed,
           "model_seed": 201, "config_id": None, "child_init": child_init, "wall_s": wall,
           "births_by_origin": {"start": 1, "initial_offspring": 3, "evolutionary": in_place + fresh},
           "member_status_counts": {"valid": 100 - errors, "member_error": errors}}
    if child_init == "inherit":
        row.update(births_by_init={"in_place": in_place, "fresh": fresh}, inherit_reasons=reasons or {},
                   inert_params=inert or {})
    return row


def test_inheritance_table_counts_paths_reasons_errors_and_time_against_fresh_children():
    runs = pd.DataFrame([
        _inherit_row("CluStream", "covtype", 101, 6, 4, 30.0, errors=2,
                     reasons={"max_micro_clusters is fixed at construction": 4}),
        _inherit_row("CluStream", "scale_drift", 101, 9, 1, 50.0,
                     reasons={"max_micro_clusters is fixed at construction": 1}),
        _inherit_row("DBSTREAM", "covtype", 101, 10, 0, 10.0)])
    base = pd.DataFrame([
        _inherit_row("CluStream", "covtype", 101, 0, 10, 20.0, child_init="fresh"),
        _inherit_row("CluStream", "scale_drift", 101, 0, 10, 30.0, child_init="fresh"),
        _inherit_row("DBSTREAM", "covtype", 101, 0, 10, 20.0, child_init="fresh")])
    t = RV.inheritance_table(runs, base)
    assert list(t.columns) == RV.INHERIT_COLS
    clu = t[(t["algo"] == "CluStream") & (t["group"] == "all")].iloc[0]
    assert (clu["n_runs"], clu["n_children"], clu["n_in_place"], clu["n_fresh"]) == (2, 20, 15, 5)
    assert clu["share_in_place"] == pytest.approx(0.75)
    assert "max_micro_clusters is fixed at construction (5)" in clu["reasons"]
    assert clu["error_share"] == pytest.approx(2 / 200) and clu["base_error_share"] == 0.0
    assert clu["n_matched"] == 2 and clu["error_share_matched"] == pytest.approx(2 / 200)
    assert clu["wall_s"] == 80.0 and clu["wall_s_matched"] == 80.0 and clu["base_wall_s"] == 50.0
    assert clu["wall_ratio"] == pytest.approx(80.0 / 50.0)
    db = t[(t["algo"] == "DBSTREAM") & (t["group"] == "all")].iloc[0]
    assert db["share_in_place"] == 1.0 and db["reasons"] == ""


def test_inheritance_table_reads_only_runs_made_under_inheritance():
    t = RV.inheritance_table(pd.DataFrame([_inherit_row("DBSTREAM", "covtype", 101, 0, 10, 1.0, child_init="fresh")]))
    assert t.empty and list(t.columns) == RV.INHERIT_COLS


def test_inheritance_command_writes_its_table_and_is_strict_on_a_dir_without_inheritance(tmp_path):
    import json
    import subprocess
    import sys

    d = tmp_path / "inherit"
    d.mkdir()
    (d / "runs.jsonl").write_text(json.dumps(_inherit_row("DBSTREAM", "covtype", 101, 8, 2, 5.0)) + "\n")
    RV.main(["inheritance", "--dir", str(d), "--strict"])
    assert any(p.name == "inheritance.csv" for p in d.rglob("*.csv"))
    empty = tmp_path / "fresh"
    empty.mkdir()
    (empty / "runs.jsonl").write_text(
        json.dumps(_inherit_row("DBSTREAM", "covtype", 101, 0, 10, 5.0, child_init="fresh")) + "\n")
    out = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "inheritance", "--dir", str(empty),
                          "--strict"], capture_output=True, text=True)
    assert out.returncode == 1 and "no run under child_init inherit" in (out.stderr + out.stdout)


def test_inheritance_table_matched_columns_cover_only_runs_with_a_base_run():
    runs = pd.DataFrame([
        _inherit_row("CluStream", "covtype", 101, 6, 4, 30.0, errors=6),
        _inherit_row("CluStream", "scale_drift", 101, 9, 1, 50.0, errors=2)])
    base = pd.DataFrame([_inherit_row("CluStream", "scale_drift", 101, 0, 10, 25.0, errors=1, child_init="fresh"),
                         _inherit_row("CluStream", "covtype", 101, 5, 5, 1.0)])      # an inherit row: not a base
    clu = RV.inheritance_table(runs, base).query("algo == 'CluStream' and group == 'all'").iloc[0]
    assert clu["n_runs"] == 2 and clu["n_matched"] == 1
    assert clu["error_share"] == pytest.approx(8 / 200) and clu["error_share_matched"] == pytest.approx(2 / 100)
    assert clu["base_error_share"] == pytest.approx(1 / 100)
    assert clu["wall_s"] == 80.0 and clu["wall_s_matched"] == 50.0 and clu["base_wall_s"] == 25.0
    assert clu["wall_ratio"] == pytest.approx(2.0)
    alone = RV.inheritance_table(runs).iloc[0]
    assert alone["n_matched"] == 0 and np.isnan(alone["error_share_matched"]) and np.isnan(alone["wall_ratio"])


def test_inheritance_command_with_a_base_checks_dirs_and_is_strict_on_no_match(tmp_path):
    import json

    def mk(name, *rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return d

    inh = mk("inh", _inherit_row("DBSTREAM", "covtype", 101, 8, 2, 6.0))
    fresh = mk("fresh", _inherit_row("DBSTREAM", "covtype", 101, 0, 10, 3.0, child_init="fresh"))
    other = mk("other", _inherit_row("DBSTREAM", "scale_drift", 101, 0, 10, 3.0, child_init="fresh"))
    RV.main(["inheritance", "--dir", str(inh), "--base", str(fresh), "--strict"])
    t = pd.read_csv(next(inh.rglob("inheritance.csv")))
    assert t[t["group"] == "all"].iloc[0]["wall_ratio"] == pytest.approx(2.0)
    with pytest.raises(SystemExit, match="no run matched"):
        RV.main(["inheritance", "--dir", str(inh), "--base", str(other), "--strict"])
    with pytest.raises(SystemExit, match="no runs.jsonl"):
        RV.main(["inheritance", "--dir", str(inh), "--base", str(tmp_path / "nope")])
    assert not (tmp_path / "nope").exists()


# --- variant --gains: the online minus frozen-prefix gain on each side of a variant reading (plan 6, task 7) --------

def _gain_pairs():
    rows = []
    for fold in ("covtype", "scale_drift"):
        for seed in (101, 102):
            for arm, base, var in (("confstream", 0.5, 0.6), ("frozen_prefix", 0.4, 0.45)):
                rows.append({"algo": "DBSTREAM", "fold": fold, "arm": arm, "seed": seed, "model_seed": 201,
                             "base": base, "variant": var, "delta": var - base, "base_setting": "fresh",
                             "variant_setting": "inherit", "status": "ok"})
    rows.append({**rows[0], "status": "no reading"})
    return pd.DataFrame(rows, columns=RV.VARIANT_PAIR_COLS)


def test_variant_gains_pairs_the_two_gains_by_algorithm_stream_and_seed():
    t = RV.variant_gains(_gain_pairs())
    cells = t["gain_cells"]
    assert list(cells.columns) == RV.VARIANT_GAIN_CELL_COLS and len(cells) == 2
    assert cells["gain_base"].tolist() == pytest.approx([0.1, 0.1])
    assert cells["gain_variant"].tolist() == pytest.approx([0.15, 0.15])
    assert cells["delta"].tolist() == pytest.approx([0.05, 0.05]) and cells["n_pairs"].tolist() == [2, 2]
    groups = t["gains"]
    assert list(groups.columns) == RV.VARIANT_GAIN_GROUP_COLS
    assert groups.set_index("group").loc["all", "delta"] == pytest.approx(0.05)


def test_variant_gains_is_empty_without_both_arms():
    pairs = _gain_pairs()
    t = RV.variant_gains(pairs[pairs["arm"] == "confstream"])
    assert t["gain_cells"].empty and t["gains"].empty


def test_variant_gains_flag_writes_the_tables_and_strict_exits_1_without_both_arms(tmp_path):
    import json
    import subprocess
    import sys

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return d

    both = lambda extra, f: [_vrun("confstream", 101, 0.5 + f, model_seed=201, **extra),  # noqa: E731
                             _vrun("frozen_prefix", 101, 0.4, model_seed=201, **extra)]
    b = write("fresh", both({"child_init": "fresh"}, 0.0))
    v = write("inherit", both({"child_init": "inherit"}, 0.1))
    RV.main(["variant", "--base", str(b), "--variant", str(v), "--differs-in", "child_init", "--gains", "--strict"])
    rep = v / "report" / "readings_v2" / "variant"
    gains = pd.read_csv(rep / "gains.csv").set_index("group")
    assert gains.loc["all", "delta"] == pytest.approx(0.1) and (rep / "gain_cells.csv").exists()
    one = write("one_b", [_vrun("confstream", 101, 0.5, model_seed=201, child_init="fresh")])
    two = write("one_v", [_vrun("confstream", 101, 0.6, model_seed=201, child_init="inherit")])
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "variant", "--base", str(one),
                           "--variant", str(two), "--differs-in", "child_init", "--gains", "--strict"],
                          capture_output=True, text=True)
    assert done.returncode == 1 and "no cell with both arms on both sides" in done.stderr


def _member_rows(arm, seed, plan, fold="covtype"):
    """Member-log rows of one run: ``plan[window]`` = (active [(id, params)], test [(id, params)])."""
    rows = []
    for w, (active, test) in plan.items():
        for is_test, members in ((False, active), (True, test)):
            for mid, params in members:
                rows.append({"algo": "SOStream", "fold": fold, "seed": seed, "arm": arm, "config_id": None,
                             "tuner_seed": seed, "model_seed": 201, "member_id": mid, "window": w,
                             "is_test": is_test, "params": params})
    return rows


A, B, NEW = {"alpha": 0.1, "min_pts": 2}, {"alpha": 0.2, "min_pts": 3}, {"alpha": 0.3000000000001, "min_pts": 2.0}


def test_canonical_params_reads_the_constructor_arguments_not_their_serialisation():
    assert RV.canonical_params({"min_pts": 2.0, "alpha": 0.1}) == RV.canonical_params({"alpha": 0.1, "min_pts": 2})
    assert RV.canonical_params({"alpha": 0.30000000000001}) == RV.canonical_params({"alpha": 0.3})
    assert RV.canonical_params({"alpha": 0.3}) != RV.canonical_params({"alpha": 0.31})
    assert RV.canonical_params(None) == ()


def test_run_diversity_counts_duplicates_novelty_and_the_challengers_of_the_last_window():
    plan = {
        22: ([(1, A), (2, B)], [(3, A), (4, NEW)]),       # 3 copies A (admitted), 4 is new (admitted)
        23: ([(3, A), (4, NEW)], [(5, B)]),               # parents 1 and 2 were replaced on 22; 5 copies B: new now
        24: ([(3, A), (5, B)], [(6, A)]),                 # 6 is on the last window: its fate is unknown
    }
    d = RV.run_diversity(_member_rows("clone_after_prefix", 101, plan), from_window=22)
    assert d["n_windows"] == 3 and d["unique_active_last"] == 2
    assert d["unique_active_mean"] == pytest.approx(2.0)
    assert (d["n_challengers"], d["n_admitted"], d["n_unresolved"]) == (3, 3, 1)
    # 3 duplicates A held on 22; 4 is new; 5 duplicates nothing held on 23 (B was gone), so it is new
    assert (d["n_admitted_duplicate"], d["n_admitted_novel"]) == (1, 2)
    assert d["admitted_duplicate_rate"] == pytest.approx(1 / 3) and d["admitted_novel_rate"] == pytest.approx(2 / 3)


def test_a_parent_replaced_on_the_window_its_clone_is_scored_still_makes_the_clone_a_duplicate():
    # the clone 3 of parent 1 is scored on 22; 1 is replaced on 22 by another challenger: the clone's configuration
    # was held when it was challenged, so its admission brings nothing new
    plan = {22: ([(1, A), (2, B)], [(3, A), (4, NEW)]), 23: ([(3, A), (4, NEW)], [])}
    d = RV.run_diversity(_member_rows("clone_after_prefix", 101, plan), from_window=22)
    assert (d["n_admitted"], d["n_admitted_duplicate"]) == (2, 1)


def test_a_run_without_challengers_has_no_rate():
    plan = {22: ([(1, A)], []), 23: ([(1, A)], [])}
    d = RV.run_diversity(_member_rows("frozen_prefix", 101, plan), from_window=22)
    assert d["n_challengers"] == 0 and d["admitted_duplicate_rate"] is None and d["unique_active_mean"] == 1.0


def _diversity_dir(root: Path) -> Path:
    plans = {"confstream": {22: ([(1, A), (2, B)], [(3, NEW)]), 23: ([(1, A), (3, NEW)], [])},
             "clone_after_prefix": {22: ([(1, A), (2, B)], [(3, A)]), 23: ([(1, A), (3, A)], [])}}
    (root / "members").mkdir(parents=True)
    runs = []
    for arm, plan in plans.items():
        for seed in (101, 102):
            rows = _member_rows(arm, seed, plan)
            (root / "members" / f"SOStream__covtype__seed{seed}__{arm}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows))
            runs.append({"kind": "run", "algo": "SOStream", "fold": "covtype", "arm": arm, "seed": seed,
                         "tuner_seed": seed, "model_seed": 201, "config_id": None, "status": "ok", "tail_from": 22})
    (root / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    return root


def test_the_diversity_command_writes_runs_cells_and_groups(tmp_path):
    out = _diversity_dir(tmp_path / "e3")
    RV.main(["diversity", "--out-dir", str(out), "--workers", "1", "--strict"])
    rep = out / "report" / "readings_v2" / "diversity"
    groups = pd.read_csv(rep / "groups.csv").set_index(["arm", "group"])
    assert groups.loc[("clone_after_prefix", "real"), "admitted_novel_rate"] == 0.0
    assert groups.loc[("confstream", "real"), "admitted_novel_rate"] == 1.0
    assert len(pd.read_csv(rep / "runs.csv")) == 4


def test_the_diversity_command_runs_from_the_command_line_and_strict_fails_on_an_empty_dir(tmp_path):
    import subprocess

    out = _diversity_dir(tmp_path / "e3")
    ok = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "diversity", "--out-dir", str(out),
                         "--workers", "1"], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "runs.jsonl").write_text("")
    bad = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "diversity", "--out-dir", str(empty),
                          "--strict"], capture_output=True, text=True)
    assert bad.returncode != 0 and "no ok run with a member log" in bad.stderr
