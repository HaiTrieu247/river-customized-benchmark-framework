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


def test_the_variant_groups_average_a_source_blocks_streams_before_the_blocks():
    from conf_pipeline import _common as C

    folds = {"covtype": 0.10, "insects_abrupt_balanced": 0.30, "insects_gradual_balanced": 0.10}
    base = pd.DataFrame([_vrun("default", None, 0.40, fold=f) for f in folds])
    variant = pd.DataFrame([_vrun("default", None, 0.40 + d, fold=f, pins=PIN) for f, d in folds.items()])
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    g = RV.variant_tables(base, variant, "pins")["groups"].set_index("group")
    row = g.loc["real"]
    assert (row["n_blocks"], row["n_cells"], row["n_blocks_above_0"]) == (2, 3, 2)
    assert row["delta"] == pytest.approx(0.15)                                 # blocks 0.10 and 0.20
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
               "ec20_10": runs([("A", "covtype", 101, "confstream", 20, 10, 0.5, 3600.0, "ok"),
                                ("B", "covtype", 101, "confstream", 20, 10, None, 7200.0, "timeout")])}
    new = ["workers", "cpu_model", "comparable"]
    plain = RV.budget_table(budgets)
    told = RV.budget_table(budgets, machines={b: {"workers": "16", "cpu_model": "CPU A"} for b in budgets})
    assert list(plain.columns) == ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total",
                                   "hours_per_run", "n_runs", "n_failed", "n_cells", *new]
    assert all(v is None for c in new for v in plain[c]) and told["comparable"].tolist() == [True, True]
    pd.testing.assert_frame_equal(plain.drop(columns=new), told.drop(columns=new))
    assert plain.set_index("budget").loc["ec20_10", "hours_total"] == pytest.approx(3.0)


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
    assert "elapsed wall time inside the job processes" in md and "failed runs included" in md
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
    assert "## same_identity" in md and "never beside its design" in md
    assert "The three tables leave out the implementation variants `DenStreamPatchedFast`" in md
