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


def _budget_runs(rows):
    return pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", "e_size", "e_test", RV.METRIC, "wall_s"])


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
                             ("frozen_ensemble", 0.9), ("portfolio_renewal", 0.9), ("random_after_prefix", 0.9))]
    t = RV.budget_table({"ec20_10": _budget_runs(rows)})
    assert sorted(t["arm"]) == sorted(RV.BUDGET_ARMS) and t["hours_total"].tolist() == [1.0, 1.0, 1.0]
    assert t.set_index("arm").loc["confstream", "ari"] == pytest.approx(0.5)


def test_the_budget_figure_is_written(tmp_path):
    rows = [("A", "covtype", 101, arm, e, c, 0.3 + 0.01 * e, 600.0 * e) for arm in ("confstream", "frozen_prefix")
            for e, c in ((5, 2), (20, 10))]
    table = RV.budget_table({f"ec{e}_{c}": _budget_runs([r for r in rows if r[4] == e]) for e, c in ((5, 2), (20, 10))})
    paths = RV.budget_figure(table, tmp_path)
    assert [p.name for p in paths] == ["quality_cost_real.png"] and paths[0].stat().st_size > 0


def test_a_budget_reads_only_the_cells_every_budget_has_and_counts_the_hours_of_every_run():
    def runs(rows):
        return pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", "e_size", "e_test", RV.METRIC, "wall_s",
                                           "status"])
    small = runs([("A", "covtype", 101, "confstream", 5, 2, 0.4, 600.0, "ok"),
                  ("B", "covtype", 101, "confstream", 5, 2, 0.9, 600.0, "ok"),
                  ("DenStreamPatchedFast", "covtype", 101, "confstream", 5, 2, 0.9, 600.0, "ok")])
    big = runs([("A", "covtype", 101, "confstream", 20, 10, 0.5, 3600.0, "ok"),
                ("B", "covtype", 101, "confstream", 20, 10, None, 7200.0, "timeout")])
    t = RV.budget_table({"ec5_2": small, "ec20_10": big}).set_index("budget")
    assert t.loc["ec5_2", "ari"] == pytest.approx(0.4) and t.loc["ec20_10", "ari"] == pytest.approx(0.5)
    assert t.loc["ec20_10", "hours_total"] == pytest.approx(3.0) and t.loc["ec20_10", "n_failed"] == 1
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
