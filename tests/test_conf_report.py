"""conf_pipeline.report: tables from runs.jsonl, windows.jsonl, members/ and the sweep."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from conf_pipeline import report


def _run(algo, arm, seed, **over):
    row = {
        "kind": "run", "algo": algo, "fold": "covtype", "seed": seed, "arm": arm, "status": "ok",
        "config_id": None,
        "n_samples": 20000, "h": 1000, "n_windows": 19, "d": 10, "s_online": 2200.0, "lam": 0.5,
        "e_size": 4 if arm == "confstream" else 1, "e_test": 2 if arm == "confstream" else 0,
        "wall_s": 100.0, "ensemble_runtime_s": 80.0, "incumbent_runtime_s": 20.0,
        "incumbent_throughput_sps": 950.0,
        "lag_score_mean": 0.4, "lag_ari_win_mean": 0.3, "lag_ari_win_median": 0.31,
        "lag_ari_cumulative": 0.28, "lag_undefined_share": 0.1, "lag_infeasible_share": 0.0,
        "lag_n_pred_labels_mean": 5.0, "lag_n_macro_clusters_mean": 4.0,
        "lag_memory_mb_peak": 0.5, "lag_n_sentinel_total": 0, "n_switches": 3,
        "n_accepted_total": 6, "n_reset_total": 0, "single_class_window_share": 0.2,
        "final_params": {"epsilon": 100.0}, "start_params": {"epsilon": 0.02},
    }
    row.update(over)
    return row


def _window(algo, arm, seed, w, **over):
    row = {
        "kind": "window", "algo": algo, "fold": "covtype", "seed": seed, "arm": arm, "window": w,
        "config_id": None,
        "start": w * 1000, "end": w * 1000 + 999, "incumbent_id": 0, "params": {"epsilon": 100.0},
        "score": 0.5, "ari_win": 0.35,
        "lag_score": 0.4 if w > 1 else None, "lag_ari_win": 0.3 if w > 1 else None,
        "lag_ari_cum": 0.28 if w > 1 else None, "lag_defined": w > 1, "lag_feasible": True,
        "lag_n_pred_labels": 5, "runtime_s": 1.0, "ensemble_runtime_s": 4.0, "wall_s": 5.0,
        "n_true_classes": 2, "n_active": 4, "n_accepted": 1, "n_reset": 0,
    }
    row.update(over)
    return row


def _member(algo, arm, seed, w, member_id, ari, is_test=False, fold="covtype", config_id=None):
    return {
        "algo": algo, "fold": fold, "seed": seed, "arm": arm, "config_id": config_id,
        "member_id": member_id, "window": w, "is_test": is_test, "parent_id": None,
        "born_window": 0, "params": {"epsilon": 1.0}, "score": 0.1, "silhouette_defined": True,
        "feasible": True, "feasible_reason": None, "error": None, "runtime_s": 0.1,
        "memory_mb": 0.1, "n_micro_clusters": 5, "n_macro_clusters": 3, "n_pred_labels": 3,
        "ari_win": ari, "nmi_win": 0.5, "purity_win": 0.5,
    }


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _regret_row(out_dir, algo, fold, arm, region="all"):
    r = report.regret_table(out_dir)
    return r[(r.algo == algo) & (r.fold == fold) & (r.arm == arm) & (r.region == region)].iloc[0]


#: scale_drift: h = 1000, drift at sample 3000 -> window 3.
DRIFT_LAG = {1: 0.4, 2: 0.4, 3: 0.1, 4: 0.2, 5: 0.38, 6: 0.39, 7: 0.4, 8: 0.4}


def _drift_windows(arm, seed=1):
    return [
        _window("DenStream", arm, seed, w, fold="scale_drift", lag_ari_win=lag, ari_win=lag,
                params={"epsilon": 1.0 if w <= 4 else 4.0, "mu": 2.0})
        for w, lag in DRIFT_LAG.items()
    ]


@pytest.fixture
def out_dir(tmp_path):
    tail = "lag_ari_win_tail_mean"
    runs = [
        _run("DenStream", "confstream", 1, **{tail: 0.4}),
        _run("DenStream", "confstream", 2, lag_ari_win_mean=0.5, **{tail: 0.4}),
        _run("DenStream", "default", 1, lag_ari_win_mean=0.1, incumbent_throughput_sps=1200.0, **{tail: 0.1}),
        _run("DenStream", "default", 2, lag_ari_win_mean=0.1, incumbent_throughput_sps=1200.0, **{tail: 0.1}),
        _run("DenStream", "random_online", 1, **{tail: 0.3}),
        _run("DenStream", "frozen_prefix", 1, frozen_at_window=20, **{tail: 0.2}),
        _run("DenStream", "oracle_static", 1, config_id=7, lag_ari_win_mean=0.6, **{tail: 0.6}),
        _run("DenStream", "oracle_static", 2, config_id=7, lag_ari_win_mean=0.6, **{tail: 0.6}),
        # a row from an earlier oracle (config 3): the current oracle_static.json names config 7
        _run("DenStream", "oracle_static", 3, config_id=3, lag_ari_win_mean=0.9, **{tail: 0.9}),
        _run("HPStream", "confstream", 1, lag_ari_win_mean=0.2, **{tail: 0.2}),
        _run("HPStream", "default", 1, status="timeout", error="exceeded 10s"),
        _run("HPStream", "default", 2, lag_ari_win_mean=0.1, **{tail: 0.1}),
        # HPStream has no oracle_static run: its ceiling falls back to the sweep
        _run("HPStream", "oracle_static", 1, status="skipped", error="no oracle for HPStream/covtype"),
        _run("DenStream", "confstream", 1, fold="scale_drift", n_samples=8000, n_windows=8,
             drift_points=[3000], **{tail: None}),
    ]
    windows = [_window("DenStream", "confstream", s, w) for s in (1, 2) for w in range(1, 4)]
    windows += [_window("DenStream", "default", 1, w) for w in range(1, 4)]
    windows += [_window("HPStream", "confstream", 1, w) for w in range(1, 4)]
    windows += _drift_windows("confstream")
    _write_jsonl(tmp_path / "runs.jsonl", runs)
    _write_jsonl(tmp_path / "windows.jsonl", windows)

    # member logs, one file per job: two active members (incumbent 0.35, best 0.42) and a
    # challenger with 0.9 that the best-active reading must ignore
    for s in (1, 2):
        members = [
            m for w in range(1, 4) for m in (
                _member("DenStream", "confstream", s, w, 0, 0.35),
                _member("DenStream", "confstream", s, w, 1, 0.42),
                _member("DenStream", "confstream", s, w, 2, 0.9, is_test=True),
            )
        ]
        _write_jsonl(tmp_path / "members" / f"DenStream__covtype__seed{s}__confstream.jsonl", members)
    drift_members = [
        m for w in DRIFT_LAG for m in (
            _member("DenStream", "confstream", 1, w, 0, 0.45 if w <= 2 else 0.43, fold="scale_drift"),
            _member("DenStream", "confstream", 1, w, 1, 0.05, fold="scale_drift"),
            _member("DenStream", "confstream", 1, w, 2, 0.99, is_test=True, fold="scale_drift"),
        )
    ]
    _write_jsonl(tmp_path / "members" / "DenStream__scale_drift__seed1__confstream.jsonl", drift_members)

    sweep = [
        {"kind": "run", "algo": "HPStream", "fold": "covtype", "seed": 1, "arm": "sweep",
         "config_id": 0, "unit_override": None, "status": "ok", "lag_ari_win_mean": 0.13,
         "final_params": {"max_clusters": 5}},
        {"kind": "run", "algo": "HPStream", "fold": "covtype", "seed": 1, "arm": "sweep",
         "config_id": 1, "unit_override": {"max_clusters": 0.5}, "status": "ok",
         "lag_ari_win_mean": 0.12, "final_params": {"max_clusters": 10}},
        {"kind": "run", "algo": "HPStream", "fold": "covtype", "seed": 1, "arm": "sweep",
         "config_id": 2, "unit_override": {"max_clusters": 0.9}, "status": "error",
         "lag_ari_win_mean": None, "final_params": None},
    ]
    _write_jsonl(tmp_path / "sweep.jsonl", sweep)
    oracle = {
        "DenStream": {"covtype": {"config_id": 7, "unit": {"epsilon": 0.3}, "params": {"epsilon": 1.2},
                                  "lag_ari_win_mean": 0.61, "n_ok": 33, "n_error": 0}},
        "HPStream": {"covtype": {"config_id": 0, "unit": None, "params": {"max_clusters": 5},
                                 "lag_ari_win_mean": 0.13, "n_ok": 2, "n_error": 1}},
    }
    (tmp_path / "oracle_static.json").write_text(json.dumps(oracle))
    return tmp_path


# --- summary ---------------------------------------------------------------------------

def test_summary_table_aggregates_over_seeds_per_algo_fold_arm(out_dir):
    table = report.summary_table(out_dir)
    assert "lag_ari_cumulative" not in table.columns   # no whole-stream ARI: it names no common clusters
    assert set(table.columns) >= {
        "algo", "fold", "arm", "n_seeds", "lag_ari_win_mean", "lag_ari_win_sd",
        "lag_score_mean", "incumbent_throughput_sps",
        "ensemble_runtime_s", "lag_memory_mb_peak", "lag_n_pred_labels_mean",
        "n_switches", "lag_undefined_share", "single_class_window_share", "n_failed",
        "lag_ari_win_tail_mean", "lag_ari_win_tail_sd", "lag_score_tail_mean",
        "lag_nmi_win_mean", "lag_purity_win_mean", "lag_ari_A_kmeans_mean",
        "lag_ari_A_dbscan_mean", "lag_ssq_micro_mean", "lag_n_micro_centers_mean",
        "frozen_at_window",
    }
    den = table[(table.algo == "DenStream") & (table.fold == "covtype") & (table.arm == "confstream")].iloc[0]
    assert den.n_seeds == 2
    assert den.lag_ari_win_mean == pytest.approx(0.4)
    assert den.lag_ari_win_sd == pytest.approx(0.1414, abs=1e-3)
    assert den.lag_ari_win_tail_mean == pytest.approx(0.4)
    hp_default = table[(table.algo == "HPStream") & (table.arm == "default")].iloc[0]
    assert hp_default.n_seeds == 1 and hp_default.n_failed == 1
    frozen = table[(table.algo == "DenStream") & (table.arm == "frozen_prefix")].iloc[0]
    assert frozen.frozen_at_window == 20


def test_summary_table_averages_the_cost_ratios_and_the_table_a_errors(out_dir):
    rows = _read_jsonl(out_dir / "runs.jsonl")
    for r in rows:
        if (r["algo"], r["fold"], r["arm"]) == ("DenStream", "covtype", "confstream"):
            r.update(tuning_overhead=3.0 + r["seed"], switch_cost=-0.1 * r["seed"],
                     lag_table_a_error_share=0.5 * (r["seed"] - 1),
                     lag_table_a_first_error=None if r["seed"] == 1 else "ValueError: bad centres")
    _write_jsonl(out_dir / "runs.jsonl", rows)
    table = report.summary_table(out_dir)
    assert {"tuning_overhead", "switch_cost", "lag_table_a_error_share",
            "lag_table_a_first_error"} <= set(report.SUMMARY_FIELDS)
    den = table.set_index(["algo", "fold", "arm"]).loc[("DenStream", "covtype", "confstream")]
    assert den["tuning_overhead"] == pytest.approx(4.5)
    assert den["tuning_overhead_sd"] == pytest.approx(0.7071, abs=1e-3)
    assert den["switch_cost"] == pytest.approx(-0.15)
    assert den["lag_table_a_error_share"] == pytest.approx(0.25)
    assert den["lag_table_a_first_error"] == "ValueError: bad centres"   # a message, not a mean
    assert "lag_table_a_first_error_sd" not in table


def test_summary_table_carries_how_many_windows_the_means_rest_on(out_dir):
    # kdd99-like: most windows hold one true class and have no external reading
    rows = _read_jsonl(out_dir / "runs.jsonl")
    for r in rows:
        if (r["algo"], r["fold"], r["arm"]) == ("DenStream", "covtype", "confstream"):
            r.update(n_single_class_windows=10 + r["seed"], lag_ari_n_windows=8, lag_ari_n_windows_tail=3)
    _write_jsonl(out_dir / "runs.jsonl", rows)
    den = report.summary_table(out_dir).set_index(["algo", "fold", "arm"]).loc[("DenStream", "covtype", "confstream")]
    assert den["n_single_class_windows"] == pytest.approx(11.5)
    assert den["lag_ari_n_windows"] == 8 and den["lag_ari_n_windows_tail"] == 3
    report.write_report(out_dir)
    section = (out_dir / "report" / "report.md").read_text().split("## Summary (mean over seeds)")[1].split("\n## ")[0]
    assert "lag_ari_n_windows_tail" in section and "n_single_class_windows" in section


def test_summary_table_flags_a_cell_missing_a_seed_of_its_arm(out_dir):
    t = report.summary_table(out_dir).set_index(["algo", "fold", "arm"])
    den = t.loc[("DenStream", "covtype", "confstream")]
    assert den["n_expected"] == 2 and den["all_seeds_ok"]           # seeds 1 and 2 both ok
    hp = t.loc[("HPStream", "covtype", "confstream")]
    assert hp["n_expected"] == 2 and not hp["all_seeds_ok"]         # seed 2 never ran
    hp_default = t.loc[("HPStream", "covtype", "default")]
    assert hp_default["n_seeds"] == 1 and not hp_default["all_seeds_ok"]   # seed 1 timed out


def test_seed_gate_counts_each_arms_own_seeds(tmp_path):
    # The full preset reruns the oracle on seeds 2-6 while the protocol arms use 1-5:
    # a count over every row would expect six seeds of every cell and pass none.
    runs = [_run("DenStream", arm, seed) for arm in ("default", "confstream") for seed in (1, 2)]
    runs += [_run("DenStream", "oracle_static", seed, config_id=0) for seed in (2, 3)]
    runs += [_run("DenStream", "confstream", 1, fold="kdd99")]
    _write_jsonl(tmp_path / "runs.jsonl", runs)
    t = report.summary_table(tmp_path).set_index(["algo", "fold", "arm"])
    assert t.loc[("DenStream", "covtype", "oracle_static"), "all_seeds_ok"]
    assert t.loc[("DenStream", "covtype", "default"), "all_seeds_ok"]
    kdd = t.loc[("DenStream", "kdd99", "confstream")]
    assert kdd["n_expected"] == 2 and not kdd["all_seeds_ok"]


def test_summary_table_drops_rows_of_a_stale_oracle(out_dir):
    table = report.summary_table(out_dir)
    oracle = table[(table.algo == "DenStream") & (table.arm == "oracle_static")].iloc[0]
    assert oracle.n_seeds == 2 and oracle.lag_ari_win_tail_mean == pytest.approx(0.6)


# --- arms vs default ---------------------------------------------------------------------

def test_gain_table_has_one_row_per_non_default_arm(out_dir):
    g = report.gain_table(out_dir)
    assert set(g["arm"]) == {"confstream", "random_online", "frozen_prefix", "oracle_static"}
    assert {"gain_tail", "gain_all", "throughput_ratio"} <= set(g.columns)
    r = g[(g.algo == "DenStream") & (g.fold == "covtype") & (g.arm == "confstream")].iloc[0]
    assert r["gain_tail"] == pytest.approx(0.4 - 0.1)
    assert r["gain_all"] == pytest.approx(0.4 - 0.1)
    assert r["throughput_ratio"] == pytest.approx(950.0 / 1200.0)
    o = g[(g.algo == "DenStream") & (g.fold == "covtype") & (g.arm == "oracle_static")].iloc[0]
    assert o["gain_tail"] == pytest.approx(0.6 - 0.1)


def test_gain_table_is_nan_without_a_default_run(out_dir):
    g = report.gain_table(out_dir)
    r = g[(g.fold == "scale_drift") & (g.arm == "confstream")].iloc[0]
    assert r["gain_all"] != r["gain_all"]  # NaN: scale_drift has no default arm


# --- ceiling and headroom -------------------------------------------------------------------

def test_oracle_table_prefers_the_oracle_rerun_and_falls_back_to_the_sweep(out_dir):
    o = report.oracle_table(out_dir).set_index(["algo", "fold"])
    den = o.loc[("DenStream", "covtype")]
    assert den["ceiling"] == pytest.approx(0.6)  # the stale config-3 row (0.9) is ignored
    assert den["ceiling_source"] == "oracle_static"
    hp = o.loc[("HPStream", "covtype")]
    assert hp["ceiling"] == pytest.approx(0.13) and hp["ceiling_source"] == "sweep"


def test_oracle_table_sweep_fallback_reads_the_best_tail_point(out_dir):
    # HPStream has no oracle rerun. Point 0 wins the whole stream, point 1 the tail: the
    # ceiling is point 1's tail, and its whole-stream reading goes with it
    sweep = _read_jsonl(out_dir / "sweep.jsonl")
    for r in sweep:
        r["lag_ari_win_tail_mean"] = {0: 0.10, 1: 0.20, 2: None}[r["config_id"]]
    _write_jsonl(out_dir / "sweep.jsonl", sweep)
    hp = report.oracle_table(out_dir).set_index(["algo", "fold"]).loc[("HPStream", "covtype")]
    assert hp["ceiling"] == pytest.approx(0.20) and hp["ceiling_metric"] == "lag_ari_win_tail_mean"
    assert hp["ceiling_all"] == pytest.approx(0.12) and hp["config_id"] == 1
    assert hp["ceiling_source"] == "sweep"


def test_headroom_gates_on_gain_and_noise(out_dir):
    h = report.headroom_table(out_dir).set_index(["algo", "fold"])
    d = h.loc[("DenStream", "covtype")]
    assert d["ceiling"] == pytest.approx(0.6) and d["tunable"] and d["headroom_confstream"] == pytest.approx(0.3 / 0.5)
    assert d["default_se"] == pytest.approx(0.0)
    assert d["evolution_value"] == pytest.approx(d["headroom_confstream"] - d["headroom_random_online"])
    assert d["headroom_frozen_prefix"] == pytest.approx(0.1 / 0.5)
    hp = h.loc[("HPStream", "covtype")]
    assert not hp["tunable"]   # gain below 0.05
    assert hp["headroom_confstream"] is None and hp["evolution_value"] is None


def test_headroom_reads_random_online_only_when_it_ran(out_dir):
    # random_online is no longer a protocol arm: without its runs the table has neither its
    # headroom column nor evolution_value; the fixture's run brings both back
    h = report.headroom_table(out_dir)
    assert {"headroom_random_online", "evolution_value"} <= set(h.columns)
    rows = [r for r in _read_jsonl(out_dir / "runs.jsonl") if r["arm"] != "random_online"]
    _write_jsonl(out_dir / "runs.jsonl", rows)
    h = report.headroom_table(out_dir)
    assert "headroom_random_online" not in h and "evolution_value" not in h
    assert {"headroom_confstream", "headroom_frozen_prefix", "headroom_oracle_static"} <= set(h.columns)
    assert "evolution_value" not in report.headroom_table(out_dir.parent / "nothing_here")


def test_headroom_gate_uses_the_default_standard_error(out_dir):
    # a noisy default: seeds 0.1 and 0.9 -> mean 0.5, se 0.4; gain 0.1 >= 0.05 but < 1.645 * 0.4
    rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines()]
    for r in rows:
        if r["algo"] == "DenStream" and r["arm"] == "default" and r["seed"] == 2:
            r["lag_ari_win_tail_mean"] = 0.9
    _write_jsonl(out_dir / "runs.jsonl", rows)
    d = report.headroom_table(out_dir).set_index(["algo", "fold"]).loc[("DenStream", "covtype")]
    assert d["gain"] == pytest.approx(0.1) and d["default_se"] == pytest.approx(0.4)
    assert not d["tunable"] and d["headroom_confstream"] is None and "noise" in d["note"]


def test_headroom_gate_admits_a_gain_equal_to_the_minimum_despite_float_error(out_dir):
    # 0.15 - 0.1 is 0.04999999999999999 in floating point: the gate is gain >= 0.05
    rows = _read_jsonl(out_dir / "runs.jsonl")
    for r in rows:
        if r["algo"] == "DenStream" and r["arm"] == "oracle_static" and r["config_id"] == 7:
            r["lag_ari_win_tail_mean"] = 0.15
    _write_jsonl(out_dir / "runs.jsonl", rows)
    d = report.headroom_table(out_dir).set_index(["algo", "fold"]).loc[("DenStream", "covtype")]
    assert d["gain"] == pytest.approx(0.05) and d["tunable"] and d["note"] == ""


def test_headroom_note_tells_a_sweep_without_an_ok_point_from_no_sweep(out_dir):
    rows = _read_jsonl(out_dir / "runs.jsonl")
    rows += [_run("CluStream", "default", s, lag_ari_win_tail_mean=0.2) for s in (1, 2)]
    _write_jsonl(out_dir / "runs.jsonl", rows)
    sweep = _read_jsonl(out_dir / "sweep.jsonl")
    sweep.append({"kind": "run", "algo": "CluStream", "fold": "covtype", "seed": 1, "arm": "sweep",
                  "config_id": 0, "unit_override": None, "status": "error", "lag_ari_win_mean": None})
    _write_jsonl(out_dir / "sweep.jsonl", sweep)
    oracle = json.loads((out_dir / "oracle_static.json").read_text())
    oracle["CluStream"] = {"covtype": {"config_id": None, "unit": None, "params": None,
                                       "n_ok": 0, "n_error": 1}}
    (out_dir / "oracle_static.json").write_text(json.dumps(oracle))
    h = report.headroom_table(out_dir).set_index(["algo", "fold"])
    clu = h.loc[("CluStream", "covtype")]
    assert clu["ceiling"] is None and not clu["tunable"]
    assert clu["note"] == "no ceiling: sweep produced no ok point for CluStream/covtype"
    assert h.loc[("DenStream", "scale_drift"), "note"] == "no ceiling: no oracle_static rerun and no sweep"


# --- regret ------------------------------------------------------------------------------------

def test_regret_decomposition_sums_to_the_gap_to_the_static_oracle(out_dir):
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    assert r["R_lag"] + r["R_proxy"] + r["R_search"] == pytest.approx(r["A_static"] - r["a_lag"])
    assert r["R_proxy"] >= 0 and r["note"] == "" and r["ceiling_source"] == "oracle_static"
    assert r["a_lag"] == pytest.approx(0.3) and r["a_inc"] == pytest.approx(0.35)
    assert r["a_star"] == pytest.approx(0.42)  # the 0.9 challenger is not an active member
    assert r["A_static"] == pytest.approx(0.6)


def test_regret_without_member_log_reports_only_the_lag_term(out_dir):
    shutil.rmtree(out_dir / "members")
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    assert r["R_lag"] is not None and r["R_proxy"] is None and "members" in r["note"]
    assert r["R_search"] is None
    assert r["a_star_lag"] is None and r["R_proxy_lag"] is None and r["R_search_lag"] is None


def _rewrite_members(out_dir, seed, rows):
    _write_jsonl(out_dir / "members" / f"DenStream__covtype__seed{seed}__confstream.jsonl", rows)


def test_regret_delayed_label_pick_is_not_the_same_window_maximum(out_dir):
    # two members swap places every window: whichever led on t-1 trails on t. The best
    # member of each window reads 0.5, but a pick made by labels one window earlier,
    # the delay the silhouette pick has, reads 0.2
    swap = {1: (0.2, 0.5), 2: (0.5, 0.2), 3: (0.2, 0.5)}
    for s in (1, 2):
        _rewrite_members(out_dir, s, [_member("DenStream", "confstream", s, w, m, swap[w][m])
                                      for w in swap for m in (0, 1)])
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    assert r["a_star"] == pytest.approx(0.5) and r["a_star_lag"] == pytest.approx(0.2)
    assert r["R_proxy_lag"] == pytest.approx(0.2 - 0.3)      # a_star_lag - a_lag
    assert r["R_search_lag"] == pytest.approx(0.6 - 0.2)     # A_static - a_star_lag
    assert r["R_proxy_lag"] + r["R_search_lag"] == pytest.approx(r["A_static"] - r["a_lag"])


def test_regret_delayed_label_pick_skips_infeasible_members_and_ties_to_the_incumbent(out_dir):
    # windows 1 and 3: members 0 and 1 tie at 0.4, member 3 reads 0.9 but is infeasible;
    # window 2: 0.3, 0.6 and 0.95. The incumbent is member 1 on every window.
    ari = {1: (0.4, 0.4, 0.9), 2: (0.3, 0.6, 0.95), 3: (0.4, 0.4, 0.9)}
    rows = _read_jsonl(out_dir / "windows.jsonl")
    for r in rows:
        if (r["algo"], r["fold"], r["arm"]) == ("DenStream", "covtype", "confstream"):
            r["incumbent_id"] = 1
    _write_jsonl(out_dir / "windows.jsonl", rows)
    for s in (1, 2):
        members = []
        for w, (a0, a1, a3) in ari.items():
            infeasible = _member("DenStream", "confstream", s, w, 3, a3)
            infeasible.update(feasible=False, score=-1.0)
            members += [_member("DenStream", "confstream", s, w, 0, a0),
                        _member("DenStream", "confstream", s, w, 1, a1), infeasible]
        _rewrite_members(out_dir, s, members)
    # window 2: the tie on window 1 goes to the incumbent, member 1 (0.6 on window 2);
    # window 3: member 1 led window 2 among the feasible ones (0.4 on window 3)
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    assert r["a_star_lag"] == pytest.approx((0.6 + 0.4) / 2)


def test_regret_delayed_label_pick_counts_a_challenger_accepted_on_the_previous_window(out_dir):
    # challenger 2 leads window 1 on test (0.9) and is accepted: it is an active member from
    # window 2 on, where it reads 0.1. The label pick for window 2 is it; for window 3, member 1.
    for s in (1, 2):
        members = []
        for w in (1, 2, 3):
            members += [_member("DenStream", "confstream", s, w, 0, 0.35),
                        _member("DenStream", "confstream", s, w, 1, 0.42),
                        _member("DenStream", "confstream", s, w, 2, 0.9 if w == 1 else 0.1, is_test=w == 1)]
        _rewrite_members(out_dir, s, members)
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    assert r["a_star_lag"] == pytest.approx((0.1 + 0.42) / 2)


def test_regret_delayed_label_pick_ignores_a_challenger_that_was_not_accepted(out_dir):
    # the fixture's challenger 2 reads 0.9 on test every window and never joins the active set
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    assert r["a_star_lag"] == pytest.approx(0.42)


def test_regret_without_a_static_oracle_leaves_the_search_term_out(out_dir):
    r = _regret_row(out_dir, "DenStream", "scale_drift", "confstream")
    assert r["R_search"] is None and r["R_proxy"] is not None and r["note"] == "no static oracle"


def test_regret_counts_an_incumbent_accepted_on_the_same_window_as_active(out_dir):
    # window 3 of seed 1: the incumbent is challenger 2, accepted on this window and so
    # logged with is_test=True; its ari_win (0.9) is what a_star must be on that window
    rows = [json.loads(line) for line in (out_dir / "windows.jsonl").read_text().splitlines()]
    for r in rows:
        if (r["algo"], r["fold"], r["arm"], r["seed"], r["window"]) == ("DenStream", "covtype", "confstream", 1, 3):
            r.update(incumbent_id=2, ari_win=0.9)
    _write_jsonl(out_dir / "windows.jsonl", rows)
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    # seed 1: a_star (0.42 + 0.9) / 2, a_inc (0.35 + 0.9) / 2; seed 2: 0.42, 0.35
    assert r["a_star"] == pytest.approx(((0.42 + 0.9) / 2 + 0.42) / 2)
    assert r["a_inc"] == pytest.approx(((0.35 + 0.9) / 2 + 0.35) / 2)
    assert r["R_proxy"] >= 0
    assert r["R_lag"] + r["R_proxy"] + r["R_search"] == pytest.approx(r["A_static"] - r["a_lag"])


def test_regret_table_has_a_whole_stream_and_a_tail_row_per_online_arm(out_dir):
    r = report.regret_table(out_dir)
    assert {"region", "ceiling_source"} <= set(report.REGRET_COLS) <= set(r.columns)
    regions = [sorted(g["region"]) for _, g in r.groupby(["algo", "fold", "arm"])]
    assert len(regions) == 3 and all(x == ["all", "tail"] for x in regions)


def test_regret_tail_row_reads_only_the_windows_from_tail_from(out_dir):
    rows = _read_jsonl(out_dir / "runs.jsonl")
    for r in rows:
        if (r["algo"], r["fold"]) == ("DenStream", "covtype"):
            r["tail_from"] = 3
            if r["arm"] == "oracle_static":
                r["lag_ari_win_tail_mean"] = 0.7     # the tail ceiling, unlike the whole stream's 0.6
    _write_jsonl(out_dir / "runs.jsonl", rows)
    wins = _read_jsonl(out_dir / "windows.jsonl")
    for w in wins:
        if (w["algo"], w["fold"], w["arm"], w["window"]) == ("DenStream", "covtype", "confstream", 2):
            w.update(lag_ari_win=0.1, ari_win=0.2)   # an early window unlike the tail
    _write_jsonl(out_dir / "windows.jsonl", wins)

    t = _regret_row(out_dir, "DenStream", "covtype", "confstream", "tail")
    assert t["n_seeds"] == 2 and t["n_windows"] == 2            # window 3 of each seed
    assert t["a_lag"] == pytest.approx(0.3) and t["a_inc"] == pytest.approx(0.35)
    assert t["a_star"] == pytest.approx(0.42)
    assert t["A_static"] == pytest.approx(0.7) and t["ceiling_source"] == "oracle_static"
    assert t["R_lag"] + t["R_proxy"] + t["R_search"] == pytest.approx(t["A_static"] - t["a_lag"])

    a = _regret_row(out_dir, "DenStream", "covtype", "confstream", "all")
    assert a["n_windows"] == 4 and a["a_lag"] == pytest.approx(0.2) and a["A_static"] == pytest.approx(0.6)
    assert a["R_lag"] + a["R_proxy"] + a["R_search"] == pytest.approx(a["A_static"] - a["a_lag"])


def test_regret_tail_row_is_empty_when_no_window_reaches_tail_from(out_dir):
    # no tail_from on the rows: the protocol's freeze window (20) is past these 3 windows
    t = _regret_row(out_dir, "DenStream", "covtype", "confstream", "tail")
    assert t["n_windows"] == 0 and t["n_seeds"] == 0
    assert all(t[c] is None for c in ("a_lag", "a_inc", "a_star", "R_lag", "R_proxy", "R_search"))
    assert "tail_from" in t["note"]


# --- silhouette against ARI --------------------------------------------------------------------

def _scored(seed, w, member_id, score, ari, **over):
    m = _member("DenStream", "confstream", seed, w, member_id, ari)
    m.update(score=score, **over)
    return m


def _proxy_row(out_dir, algo="DenStream", arm="confstream", region="all"):
    p = report.proxy_table(out_dir)
    return p[(p.algo == algo) & (p.fold == "covtype") & (p.arm == arm) & (p.region == region)].iloc[0]


def test_proxy_table_is_the_mean_spearman_over_windows_then_seeds(out_dir):
    # seed 1: silhouette and ARI agree on every window (rho 1); an infeasible member that
    # would break the agreement is left out. Seed 2: one swap among four members, the
    # fourth a challenger on test, which counts: rho = 1 - 6 * 2 / (4 * 15) = 0.8
    seed1 = [m for w in (1, 2, 3) for m in (
        _scored(1, w, 0, 0.1, 0.1), _scored(1, w, 1, 0.2, 0.2), _scored(1, w, 2, 0.3, 0.3),
        _scored(1, w, 3, -1.0, 0.99, feasible=False))]
    seed2 = [m for w in (1, 2, 3) for m in (
        _scored(2, w, 0, 0.1, 0.2), _scored(2, w, 1, 0.2, 0.1), _scored(2, w, 2, 0.3, 0.3),
        _scored(2, w, 3, 0.4, 0.4, is_test=True))]
    _rewrite_members(out_dir, 1, seed1)
    _rewrite_members(out_dir, 2, seed2)
    r = _proxy_row(out_dir)
    assert r["n_seeds"] == 2 and r["n_windows"] == 6
    assert r["spearman"] == pytest.approx((1.0 + 0.8) / 2)
    assert r["ari_spread"] == pytest.approx((0.2 + 0.3) / 2)   # max - min ARI of the members kept
    assert r["note"] == ""


def test_proxy_table_skips_windows_with_too_few_members_or_a_constant_reading(out_dir):
    # the fixture's members all score 0.1: the silhouette is constant, no window has a rho
    r = _proxy_row(out_dir)
    assert r["n_windows"] == 0 and r["spearman"] is None and "no window" in r["note"]


def test_proxy_table_gives_no_number_where_ari_barely_differs_between_members(out_dir):
    # ARIs 0.01-0.03 on every window: a spread under 0.05, so a rank correlation with ARI
    # would read noise as a result
    for s in (1, 2):
        _rewrite_members(out_dir, s, [_scored(s, w, m, 0.1 * (m + 1), 0.01 * (m + 1))
                                      for w in (1, 2, 3) for m in (0, 1, 2)])
    r = _proxy_row(out_dir)
    assert r["spearman"] is None and r["n_windows"] == 6
    assert r["ari_spread"] == pytest.approx(0.02) and r["note"].startswith("ARI spread")


def test_proxy_table_reads_a_fold_whose_static_ceiling_is_flat(out_dir):
    # HPStream's static ceiling clears the default by 0.03 only, yet its members differ on
    # every window: the static gate says nothing about how members compare within a window
    _write_jsonl(out_dir / "members" / "HPStream__covtype__seed1__confstream.jsonl", [
        {**_member("HPStream", "confstream", 1, w, m, a), "score": s}
        for w in (1, 2, 3) for m, s, a in ((0, 0.1, 0.1), (1, 0.2, 0.2), (2, 0.3, 0.3))
    ])
    r = _proxy_row(out_dir, algo="HPStream")
    assert r["spearman"] == pytest.approx(1.0) and r["n_windows"] == 3


# --- drift -------------------------------------------------------------------------------------

def test_drift_table_measures_drop_and_recovery(out_dir):
    d = report.drift_table(out_dir)
    row = d[(d.algo == "DenStream") & (d.fold == "scale_drift") & (d.arm == "confstream")].iloc[0]
    assert row["window"] == 3 and row["drop_depth"] == pytest.approx(0.4 - 0.1) and row["recovery_windows"] == 2
    assert row["param_ratio"] == pytest.approx(4.0)
    assert row["drift_point"] == 3000 and row["pre"] == pytest.approx(0.4)


def test_drift_reference_is_pre_for_a_single_member_ensemble(out_dir):
    # default runs one member: its best active member is the lagged incumbent itself, so
    # "recovered to a_star" would read 0 at every drift; it is measured against pre instead
    rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines()]
    rows.append(_run("DenStream", "default", 1, fold="scale_drift", drift_points=[3000]))
    _write_jsonl(out_dir / "runs.jsonl", rows)
    with open(out_dir / "windows.jsonl", "a") as handle:
        for w in _drift_windows("default"):
            w["n_active"] = 1
            handle.write(json.dumps(w) + "\n")
    _write_jsonl(out_dir / "members" / "DenStream__scale_drift__seed1__default.jsonl",
                 [_member("DenStream", "default", 1, w, 0, lag, fold="scale_drift") for w, lag in DRIFT_LAG.items()])
    d = report.drift_table(out_dir)
    row = d[(d.fold == "scale_drift") & (d.arm == "default")].iloc[0]
    # pre = 0.4: lag >= 0.35 from window 5 (0.38, 0.39, 0.4) -> 2 windows
    assert row["ref"] == "pre" and row["recovery_windows"] == 2


def test_drift_points_fall_back_to_the_fold_at_the_run_cap(out_dir):
    # no drift_points on the row: scale_drift generated at 9000 samples cuts at 3000 and 6000
    rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines()]
    rows.append(_run("DenStream", "random_online", 1, fold="scale_drift", n_samples_cap=9000))
    _write_jsonl(out_dir / "runs.jsonl", rows)
    with open(out_dir / "windows.jsonl", "a") as handle:
        for w in _drift_windows("random_online"):
            handle.write(json.dumps(w) + "\n")
    d = report.drift_table(out_dir)
    ro = d[(d.fold == "scale_drift") & (d.arm == "random_online")].sort_values("drift_point")
    assert list(ro["drift_point"]) == [3000, 6000] and list(ro["window"]) == [3, 6]
    assert ro.iloc[0]["pre"] == pytest.approx(0.4)


def test_new_tables_are_empty_frames_on_an_empty_out_dir(tmp_path):
    for fn, cols in (
        (report.gain_table, {"algo", "fold", "arm", "gain_tail", "gain_all", "throughput_ratio"}),
        (report.oracle_table, {"algo", "fold", "ceiling", "ceiling_source"}),
        (report.headroom_table, {"algo", "fold", "default", "ceiling", "gain", "default_se", "tunable"}),
        (report.regret_table, {"algo", "fold", "arm", "R_lag", "R_proxy", "R_search", "a_lag", "a_inc",
                               "a_star", "A_static", "note"}),
        (report.drift_table, {"algo", "fold", "arm", "drift_point", "window", "pre", "drop_depth",
                              "recovery_windows", "param_ratio"}),
    ):
        df = fn(tmp_path)
        assert df.empty and cols <= set(df.columns), fn.__name__
    assert report.load_members(tmp_path).empty
    assert report.load_sweep(tmp_path).empty


# --- the report --------------------------------------------------------------------------------

def test_write_report_shows_table_a_when_runs_carry_it(out_dir):
    rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines()]
    for r in rows:
        if r["algo"] == "DenStream" and r["fold"] == "covtype" and r["arm"] == "default":
            r.update(lag_ari_A_kmeans_tail_mean=0.25, lag_ari_A_dbscan_tail_mean=0.15,
                     lag_ari_A_kmeans_mean=0.24, lag_ari_A_dbscan_mean=0.14,
                     lag_ssq_micro_mean=12.5, lag_n_micro_centers_mean=40.0)
    _write_jsonl(out_dir / "runs.jsonl", rows)
    report.write_report(out_dir)
    md = (out_dir / "report" / "report.md").read_text()
    section = md.split("## Table A (common reclustering)")[1].split("## ")[0]
    assert "lag_ari_A_kmeans_tail_mean" in section and "0.250" in section and "12.500" in section
    assert "HPStream" not in section  # only rows that carry Table A



def test_write_report_summary_shows_the_cost_ratios(out_dir):
    report.write_report(out_dir)
    md = (out_dir / "report" / "report.md").read_text()
    section = md.split("## Summary (mean over seeds)")[1].split("\n## ")[0]
    assert "tuning_overhead" in section and "switch_cost" in section


def test_write_report_lists_table_a_errors_under_table_a(out_dir):
    rows = _read_jsonl(out_dir / "runs.jsonl")
    for r in rows:
        if (r["algo"], r["fold"], r["arm"]) == ("DenStream", "covtype", "default"):
            r.update(lag_table_a_error_share=1.0, lag_table_a_first_error="RuntimeError: boom")
    _write_jsonl(out_dir / "runs.jsonl", rows)
    report.write_report(out_dir)
    md = (out_dir / "report" / "report.md").read_text()
    section = md.split("## Table A (common reclustering)")[1].split("\n## ")[0]
    assert "RuntimeError: boom" in section and "1.000" in section
    assert "predate" not in section     # errors, not old runs, left Table A empty
    assert "HPStream" not in section    # only the cells with an error are listed


def test_write_report_produces_csv_markdown_and_curves(out_dir):
    paths = report.write_report(out_dir)
    rep = out_dir / "report"
    for name in ("summary.csv", "gain.csv", "oracle.csv", "headroom.csv", "regret.csv", "proxy.csv",
                 "drift.csv"):
        assert (rep / name).exists(), name
    md = (rep / "report.md").read_text()
    assert "DenStream" in md and "confstream" in md and "default" in md
    assert "timeout" in md  # failed runs are listed, not hidden
    assert "lag" in md.lower()
    for section in ("Arms vs default", "Ceiling and headroom", "Regret decomposition",
                    "Silhouette against ARI", "Drift adaptation", "Table A (common reclustering)"):
        assert f"## {section}" in md, section
    curves = rep / "curves_covtype.csv"
    assert curves.exists()
    assert all(p.exists() for p in paths)


def test_oracle_table_names_where_the_ceiling_configuration_came_from(out_dir):
    import pandas as pd

    from conf_pipeline import _common as C

    o = report.oracle_table(out_dir)
    expected = [None if pd.isna(c) else "default" if c == 0
                else "incumbent" if c >= C.INCUMBENT_ID_BASE else "sobol" for c in o["config_id"]]
    assert o["config_source"].tolist() == expected
    assert report.config_source(C.INCUMBENT_ID_BASE + 7) == "incumbent"


def test_regret_windows_are_the_readings_regret_table_averages(out_dir):
    # per window and job, the readings regret_table means over: averaging the used windows
    # of each seed, then the seeds, gives back the table's terms
    win = report.regret_windows(out_dir, arms=("confstream",))
    assert {"algo", "fold", "seed", "arm", "window", "tail_from", "lag_ari_win", "ari_win",
            "a_star", "a_star_lag", "used"} <= set(win.columns)
    g = win[(win.algo == "DenStream") & (win.fold == "covtype") & win.used]
    per_seed = g.groupby("seed")[["lag_ari_win", "a_star", "a_star_lag"]].mean().mean()
    r = _regret_row(out_dir, "DenStream", "covtype", "confstream")
    assert per_seed["lag_ari_win"] == pytest.approx(r["a_lag"])
    assert per_seed["a_star"] == pytest.approx(r["a_star"])
    assert per_seed["a_star_lag"] == pytest.approx(r["a_star_lag"])
    assert set(g["tail_from"]) == {20}  # the runs carry no tail_from: the protocol's default


# --- where the jobs ran ---------------------------------------------------------------------

def test_every_command_records_its_machine_and_the_report_lists_each_one_once(tmp_path, out_dir):
    from conf_pipeline import _common as C

    first = C.record_environment(out_dir, "conf_pipeline.run", argv=["--seeds", "1"])
    C.record_environment(out_dir, "conf_pipeline.sweep", argv=[])
    assert first["cpu_model"] and first["command"] == "conf_pipeline.run" and first["argv"] == ["--seeds", "1"]
    other = {**first, "cpu_model": "Some Server CPU", "time": "2026-01-01T00:00:00"}
    C.append_jsonl(out_dir / "environment.jsonl", other)
    env = report.environment_table(out_dir)
    assert len(env) == 2 and env.iloc[0]["cpu_model"] == "Some Server CPU"
    assert env.set_index("cpu_model").loc[first["cpu_model"], "n_commands"] == 2
    report.write_report(out_dir)
    md = (out_dir / "report" / "report.md").read_text()
    assert "## Where the jobs ran" in md and "Some Server CPU" in md
    assert (out_dir / "report" / "environment.csv").exists()


def test_a_report_without_an_environment_record_says_so(out_dir):
    report.write_report(out_dir)
    assert "no environment.jsonl" in (out_dir / "report" / "report.md").read_text()


# --- the diagnostic oracle arms stay out of the default reports ----------------------------------

def _mixed_dir(tmp_path):
    import json as _json

    rows, windows = [], []
    for arm, tail in (("default", 0.1), ("confstream", 0.3), ("confstream_ari_oracle", 0.9)):
        rows.append({"kind": "run", "algo": "A", "fold": "f", "seed": 1, "arm": arm, "status": "ok",
                     "config_id": None, "n_samples_cap": 900, "lag_ari_win_tail_mean": tail,
                     "lag_ari_win_mean": tail, "incumbent_throughput_sps": 100.0, "tail_from": 2})
        windows.append({"kind": "window", "algo": "A", "fold": "f", "seed": 1, "arm": arm, "window": 3,
                        "lag_ari_win": tail})
    (tmp_path / "runs.jsonl").write_text("\n".join(map(_json.dumps, rows)) + "\n")
    (tmp_path / "windows.jsonl").write_text("\n".join(map(_json.dumps, windows)) + "\n")
    return tmp_path


def test_the_default_readers_leave_the_diagnostic_arms_out_unless_asked(tmp_path):
    from conf_pipeline import _common as C
    from conf_pipeline import report as R

    d = _mixed_dir(tmp_path)
    assert set(R.current_runs(d)["arm"]) == {"default", "confstream"}
    assert set(R.load_windows(d)["arm"]) == {"default", "confstream"}
    assert set(R.current_runs(d, diagnostic=True)["arm"]) == {"default", "confstream", *C.DIAGNOSTIC_ARMS[:1]}
    assert set(R.load_windows(d, diagnostic=True)["arm"]) >= {"confstream_ari_oracle"}
    assert set(R.gain_table(d)["arm"]) == {"confstream"}
    assert not any(c.endswith("ari_oracle") for c in R.headroom_table(d).columns)


# --- the mechanism campaign's shared readers and paired contrasts (analysis_support) ------------------

import math as _math

import numpy as np
import pandas as pd

from conf_pipeline import analysis_support as AS


def test_a_seed_is_none_whether_it_was_none_nan_or_missing_and_an_int_otherwise():
    assert AS.seed_key(None) is None and AS.seed_key(float("nan")) is None and AS.seed_key(pd.NA) is None
    assert AS.seed_key(101.0) == 101 and AS.seed_key(np.int64(201)) == 201


def test_the_latest_attempt_stands_for_a_job_and_a_skip_only_for_a_job_never_attempted():
    rows = [{"kind": "run", "algo": "DenStream", "fold": "f", "arm": "confstream", "seed": 101, "model_seed": None,
             "status": "error"},
            {"kind": "run", "algo": "DenStream", "fold": "f", "arm": "confstream", "seed": 101, "model_seed": None,
             "status": "ok"},
            {"kind": "run", "algo": "HPStream", "fold": "f", "arm": "default", "seed": 201, "model_seed": 201,
             "status": "timeout"},
            {"kind": "run", "algo": "HPStream", "fold": "f", "arm": "default", "seed": 201, "model_seed": 201,
             "status": "skipped"},
            {"kind": "run", "algo": "HPStream", "fold": "f", "arm": "default", "seed": 201, "model_seed": 202,
             "status": "ok"}]
    latest = AS.latest_attempts(rows)
    assert len(latest) == 3
    assert latest[("DenStream", "f", "confstream", 101, None, None)]["status"] == "ok"
    assert latest[("HPStream", "f", "default", 201, 201, None)]["status"] == "timeout"   # a failure is never replaced by a skip


def _tw(rows):
    df = pd.DataFrame(rows, columns=["algo", "fold", "arm", "seed", "model_seed", "config_id", "window", "lag_ari_win"])
    return df.astype({"seed": object, "model_seed": object, "config_id": object})


def test_a_fixed_arm_is_one_replicate_set_beside_every_tuner_seed_on_the_common_windows_only():
    rows = [("HPStream", "covtype", "default", 201, 201, None, w, 0.2) for w in (20, 21, 22)]
    rows += [("HPStream", "covtype", "confstream", s, 201, None, w, 0.5 + 0.1 * (s - 101)) for s in (101, 102)
             for w in (21, 22, 23)]
    p = AS.paired_contrast(_tw(rows), "confstream", "default", "lag_ari_win")
    assert list(p["replicate"]) == [101, 102] and p["broadcast"].all()
    assert list(p["n_common"]) == [2, 2] and list(p["n_windows_a"]) == [3, 3] and list(p["n_windows_b"]) == [3, 3]
    assert p["delta"].tolist() == pytest.approx([0.3, 0.4])


def test_two_online_arms_pair_by_tuner_seed_and_a_missing_seed_or_disjoint_windows_say_why():
    rows = [("DenStream", "covtype", "confstream", 101, None, None, 20, 0.5),
            ("DenStream", "covtype", "confstream", 102, None, None, 20, 0.6),
            ("DenStream", "covtype", "random_online", 101, None, None, 20, 0.4),
            ("DenStream", "kdd99", "confstream", 101, None, None, 20, 0.5),
            ("DenStream", "kdd99", "random_online", 101, None, None, 21, 0.4)]
    p = AS.paired_contrast(_tw(rows), "confstream", "random_online", "lag_ari_win").set_index(["fold", "replicate"])
    assert p.loc[("covtype", 101), "delta"] == pytest.approx(0.1)
    assert "missing under random_online" in p.loc[("covtype", 102), "note"]
    assert p.loc[("kdd99", 101), "note"] == "no common window" and _math.isnan(p.loc[("kdd99", 101), "delta"])


def test_two_online_arms_pair_by_model_seed_too_and_another_model_seed_is_a_missing_counterpart():
    rows = [("HPStream", "covtype", "confstream", 101, 201, None, 20, 0.7),
            ("HPStream", "covtype", "random_online", 101, 202, None, 20, 0.1)]
    p = AS.paired_contrast(_tw(rows), "confstream", "random_online", "lag_ari_win")
    assert len(p) == 2 and p["delta"].isna().all()                       # never paired as one replicate
    notes = dict(zip(p["model_seed"], p["note"]))
    assert "model seed 201) missing under random_online" in notes[201]
    assert "model seed 202) missing under confstream" in notes[202]


def test_two_model_seeds_under_one_tuner_seed_are_two_replicates_and_a_fixed_arm_stands_beside_each():
    rows = [("HPStream", "covtype", "confstream", 101, m, None, w, v) for m, v in ((201, 0.5), (202, 0.7))
            for w in (20, 21)]
    rows += [("HPStream", "covtype", "random_online", 101, m, None, w, v) for m, v in ((201, 0.4), (202, 0.4))
             for w in (20, 21)]
    rows += [("HPStream", "covtype", "default", m, m, None, w, v) for m, v in ((201, 0.1), (202, 0.3)) for w in (20, 21)]
    tw = _tw(rows)
    aw = AS.arm_windows(tw, "confstream", "lag_ari_win")
    assert len(aw) == 4 and set(zip(aw["replicate"], aw["model_seed"])) == {(101, 201), (101, 202)}
    on = AS.paired_contrast(tw, "confstream", "random_online", "lag_ari_win").set_index("model_seed")
    assert on.loc[201, "delta"] == pytest.approx(0.1) and on.loc[202, "delta"] == pytest.approx(0.3)
    assert (on["n_common"] == 2).all()
    fx = AS.paired_contrast(tw, "confstream", "default", "lag_ari_win").set_index("model_seed")
    assert fx["broadcast"].all() and fx.loc[201, "b_n_runs"] == 2                  # the fixed mean, 0.2, beside both
    assert fx.loc[201, "delta"] == pytest.approx(0.3) and fx.loc[202, "delta"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="same tuner seed and model seed"):
        AS.arm_windows(_tw(rows + [("HPStream", "covtype", "confstream", 101, 201, None, 20, 0.9)]),
                       "confstream", "lag_ari_win")


def test_runs_without_the_partition_counts_leave_validity_undefined_rather_than_read_off_the_score_status():
    runs = pd.DataFrame([{"arm": "confstream", "status": "ok", "algo": "A", "fold": "covtype",
                          "member_status_counts": {"valid": 8, "infeasible_memory": 2}}])
    (c,) = AS.coverage(runs).to_dict("records")
    assert c["n_member_windows"] == 10 and c["share_floor_score"] == pytest.approx(0.2)
    assert _math.isnan(c["share_partition_undefined"]) and _math.isnan(c["share_infeasible"])
    assert _math.isnan(c["n_valid_partition_infeasible"])


def test_two_fixed_arms_are_one_replicate_averaged_over_their_runs():
    rows = [("HPStream", "covtype", "default", m, m, None, 20, v) for m, v in ((201, 0.2), (202, 0.4))]
    rows += [("HPStream", "covtype", "scaled_default", m, m, None, 20, v) for m, v in ((201, 0.5), (202, 0.5))]
    (row,) = AS.paired_contrast(_tw(rows), "scaled_default", "default", "lag_ari_win").to_dict("records")
    assert row["replicate"] == "fixed" and row["a_n_runs"] == row["b_n_runs"] == 2
    assert row["delta"] == pytest.approx(0.2)


def test_variants_of_a_source_are_averaged_before_the_sources_and_seeds_add_no_block():
    pairs = pd.DataFrame([
        {"algo": "A", "fold": "insects_abrupt_balanced", "group": "real", "block": "insects", "replicate": s,
         "delta": 0.3, "n_common": 5} for s in (101, 102, 103)] + [
        {"algo": "A", "fold": "insects_gradual_balanced", "group": "real", "block": "insects", "replicate": 101,
         "delta": 0.3, "n_common": 5},
        {"algo": "A", "fold": "covtype", "group": "real", "block": "covtype", "replicate": 101, "delta": -0.1,
         "n_common": 5},
        {"algo": "B", "fold": "covtype", "group": "real", "block": "covtype", "replicate": 101, "delta": 0.1,
         "n_common": 5}])
    agg = AS.aggregate_contrast(pairs, n_boot=200)
    blocks = agg["blocks"].set_index("block")
    assert blocks.loc["insects", "delta"] == pytest.approx(0.3) and blocks.loc["covtype", "delta"] == pytest.approx(0.0)
    assert blocks.loc["covtype", "n_algorithms"] == 2
    real = agg["groups"].query("level == 'group' and unit == 'real'").iloc[0]
    assert real["delta_block_mean"] == pytest.approx(0.15) and real["n_blocks"] == 2      # not (0.3*4 - 0.1 + 0.1)/6
    assert _math.isnan(real["ci_low"])                                                     # two blocks: no interval
    assert real["share_cells_above_threshold"] == pytest.approx(3 / 4)
    assert real["share_cells_below_threshold"] == pytest.approx(1 / 4)


def _pairs(rows):
    return pd.DataFrame([{"algo": a, "fold": f, "group": g, "block": b, "replicate": r, "delta": d, "n_common": 5}
                         for a, f, g, b, r, d in rows])


def test_a_cell_carries_the_standard_error_of_its_replicates_and_a_verdict_from_their_interval():
    pairs = _pairs([("A", "covtype", "real", "covtype", s, d) for s, d in zip((101, 102, 103), (0.10, 0.12, 0.14))]
                   + [("B", "covtype", "real", "covtype", s, d) for s, d in zip((101, 102, 103), (-0.2, 0.3, 0.1))]
                   + [("C", "covtype", "real", "covtype", "fixed", 0.4)]
                   + [("D", "covtype", "real", "covtype", s, 0.05) for s in (101, 102)])
    agg = AS.aggregate_contrast(pairs, n_boot=50)
    cells = agg["cells"].set_index("algo")
    assert cells.loc["A", "se"] == pytest.approx(0.02 / 3 ** 0.5) and cells.loc["A", "verdict"] == "above"
    assert cells.loc["A", "t_low"] > 0 and cells.loc["A", "n_replicates"] == 3
    assert cells.loc["B", "verdict"] == "undecided" and cells.loc["B", "t_low"] < 0 < cells.loc["B", "t_high"]
    assert cells.loc["C", "replicate_status"] == "no replicate" and cells.loc["C", "verdict"] == "no replicate"
    assert _math.isnan(cells.loc["C", "se"])                                 # one replicate: no error, not zero
    assert cells.loc["D", "replicate_status"] == "replicates identical" and cells.loc["D", "verdict"] == "no replicate"
    assert _math.isnan(cells.loc["D", "se"])
    real = agg["groups"].query("level == 'group' and unit == 'real'").iloc[0]
    assert (real["n_cells_above"], real["n_cells_below"], real["n_cells_undecided"],
            real["n_cells_no_replicate"]) == (1, 0, 1, 2)
    wide = AS.aggregate_contrast(pairs, n_boot=50, level=0.5)["cells"].set_index("algo")
    assert wide.loc["A", "t_low"] > cells.loc["A", "t_low"]                  # a lower level: a narrower interval


def test_per_algorithm_effects_and_the_mean_without_each_algorithm_stand_beside_the_pooled_one():
    pairs = _pairs([("A", "covtype", "real", "covtype", 101, 0.9), ("B", "covtype", "real", "covtype", 101, 0.0),
                    ("A", "kdd99", "real", "kdd99", 101, 0.5), ("B", "kdd99", "real", "kdd99", 101, -0.1)])
    g = AS.aggregate_contrast(pairs, n_boot=50)["groups"].set_index(["level", "unit"])
    assert g.loc[("group", "real"), "delta_block_mean"] == pytest.approx((0.45 + 0.2) / 2)
    assert g.loc[("per_algorithm", "real/A"), "delta_block_mean"] == pytest.approx(0.7)
    assert g.loc[("per_algorithm", "real/B"), ["n_blocks_above_0", "n_blocks_below_0"]].tolist() == [0, 1]
    assert g.loc[("without_algorithm", "real/without A"), "delta_block_mean"] == pytest.approx(-0.05)
    assert g.loc[("without_algorithm", "real/without B"), "delta_block_mean"] == pytest.approx(0.7)
    assert g.loc[("without_algorithm", "real/without A"), "n_algorithms"] == 1
    assert g.loc[("without_algorithm", "real/without A"), ["n_blocks", "n_blocks_below_0"]].tolist() == [2, 1]


def test_the_contrast_report_prints_replicate_verdicts_per_algorithm_effects_and_leave_one_algorithm_out(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    report.write_contrasts(out, level=0.9)
    rep = out / "report" / "contrasts"
    cells = pd.read_csv(rep / "cells.csv")
    assert {"se", "t_low", "t_high", "replicate_status", "verdict"} <= set(cells.columns)
    fixed = cells.query("contrast == 'scaled_default-default' and subset == 'all'")
    assert len(fixed) and (fixed["replicate_status"] == "no replicate").all()   # two fixed arms: one replicate
    groups = pd.read_csv(rep / "groups.csv")
    assert {"group", "per_algorithm", "without_algorithm"} <= set(groups["level"])
    md = (rep / "contrasts.md").read_text()
    assert "**Replicates.**" in md and "level 0.9" in md and "/without " in md
    assert "descriptive and unadjusted for the number of cells" in md


def test_the_contrast_report_says_where_the_level_of_the_interval_comes_from(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    report.write_contrasts(out)
    md = (out / "report" / "contrasts" / "contrasts.md").read_text()
    assert "the declared `replicates.level`" in md and "a conventional default" not in md


# --- the mechanism contrasts on the cells that have headroom (plan 3 of 2026-11-20) ---------------------

def _mech(values, seeds=(101, 102, 103, 104), fold="covtype"):
    """Tail windows 20 and 21 of DBSTREAM on one stream: ``values``: arm -> the reading of every seed in order."""
    rows = [("DBSTREAM", fold, arm, s, None, None, w, v) for arm, vs in values.items()
            for s, v in zip(seeds, vs) for w in (20, 21)]
    return rows


def test_a_cell_has_headroom_when_continued_tuning_beats_prefix_tuning_and_no_procedure_is_at_the_ceiling():
    tw = _tw(_mech({"confstream": [0.60] * 4, "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.50] * 4})
             + _mech({"confstream": [0.42] * 4, "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.41] * 4}, fold="kdd99")
             + _mech({"confstream": [0.99] * 4, "frozen_prefix": [0.70] * 4, "frozen_ensemble": [0.95] * 4}, fold="shuttle")
             + _mech({"confstream": [0.50] * 4}, fold="electricity"))
    h = AS.headroom_cells(tw, "lag_ari_win", gap=0.05, ceiling=0.90,
                          arms=["confstream", "frozen_prefix", "frozen_ensemble"]).set_index("fold")
    assert bool(h.loc["covtype", "eligible"]) and h.loc["covtype", "gap"] == pytest.approx(0.20)
    assert h.loc["covtype", "top_arm"] == "confstream" and h.loc["covtype", "top_value"] == pytest.approx(0.60)
    assert not bool(h.loc["kdd99", "eligible"]) and h.loc["kdd99", "reason"].startswith("gap 0.020 not above 0.05")
    assert not bool(h.loc["shuttle", "eligible"]) and h.loc["shuttle", "reason"].startswith("confstream at 0.990 above 0.9")
    assert not bool(h.loc["electricity", "eligible"]) and h.loc["electricity", "reason"] == "no reading of frozen_prefix"


def test_the_replicates_split_into_a_half_that_filters_and_a_half_that_is_read():
    tw = _tw(_mech({"confstream": [0.6] * 4, "frozen_prefix": [0.4] * 4})
             + [("DBSTREAM", "covtype", "default", None, None, None, w, 0.1) for w in (20, 21)])
    filt, read, every = AS.replicate_halves(tw)
    assert (filt, read, every) == ({101, 103}, {102, 104}, {101, 102, 103, 104})
    half = AS.half_windows(tw, read, every)
    assert set(half.loc[half["arm"] == "confstream", "seed"]) == {102, 104}
    assert len(half[half["arm"] == "default"]) == 2                    # a fixed run made once stays in both halves


def _headroom_dir(tmp_path, split_seeds=(101, 102, 103, 104), extra=None):
    """covtype: a clear gain on every seed. kdd99: the gain is there on seeds 101 and 103 only, so a filter on
    those two lets the cell in while the other two, read alone, show nothing. ``extra``: more cells of
    DBSTREAM, fold -> {arm: {seed: reading}} (seed None for a fixed run made once)."""
    out = tmp_path / "e3_mechanism_v2"
    cov = {"confstream": [0.60] * 4, "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.50] * 4}
    kdd = {"confstream": [0.60, 0.40, 0.60, 0.40], "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.40] * 4}
    cells = {fold: {arm: dict(zip(split_seeds, vs)) for arm, vs in values.items()}
             for fold, values in (("covtype", cov), ("kdd99", kdd))}
    runs, windows = [], []
    for fold, values in {**cells, **(extra or {})}.items():
        for arm, by_seed in values.items():
            for s, v in by_seed.items():
                runs.append(_run("DBSTREAM", arm, s, fold=fold, model_seed=None, tail_from=20))
                windows += [_window("DBSTREAM", arm, s, w, fold=fold, model_seed=None, lag_ari_win=v) for w in (20, 21)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    return out


def test_the_headroom_subset_reads_only_the_eligible_cells_and_counts_the_others(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "none"})
    cells = t["cells"].query("contrast == 'frozen_ensemble-frozen_prefix' and metric == 'ari'")
    assert set(cells.query("subset == 'all'")["fold"]) == {"covtype", "kdd99"}
    assert set(cells.query("subset == 'headroom'")["fold"]) == {"covtype", "kdd99"}   # kdd99's mean gap is 0.10
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["n_cells"], s["n_eligible"], s["n_excluded_gap"], s["n_excluded_ceiling"]) == (2, 2, 0, 0)
    assert s["split"] == "none"
    assert "headroom" not in set(report.contrast_tables(out, n_boot=50)["cells"]["subset"])     # not asked for


def test_with_a_split_the_cell_is_filtered_on_one_half_of_the_replicates_and_read_on_the_other(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "alternate"})
    h = t["headroom_cells"].set_index("fold")
    assert bool(h.loc["kdd99", "eligible"]) and h.loc["kdd99", "gap"] == pytest.approx(0.20)   # seeds 101 and 103
    cells = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and subset == 'headroom'")
    kdd = cells.set_index("fold").loc["kdd99"]
    assert kdd["delta"] == pytest.approx(0.0) and kdd["n_replicates"] == 2                    # seeds 102 and 104
    cov = cells.set_index("fold").loc["covtype"]
    assert cov["delta"] == pytest.approx(0.20) and cov["n_replicates"] == 2
    every = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and subset == 'all'")
    assert every.set_index("fold").loc["kdd99", "n_replicates"] == 4                         # the full reading stays
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["split"], s["n_replicates_a"], s["n_replicates_b"]) == ("alternate", 2, 2)


def test_with_a_cross_split_each_half_filters_for_the_other_and_every_seed_is_read_out_of_sample(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "cross"})
    h = t["headroom_cells"].set_index(["fold", "filter_half"])
    assert bool(h.loc[("covtype", "a"), "eligible"]) and bool(h.loc[("covtype", "b"), "eligible"])
    assert bool(h.loc[("kdd99", "a"), "eligible"]) and not bool(h.loc[("kdd99", "b"), "eligible"])
    cells = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and subset == 'headroom'")
    cells = cells.set_index("fold")
    assert cells.loc["covtype", "n_replicates"] == 4 and cells.loc["covtype", "delta"] == pytest.approx(0.20)
    # kdd99 passes on seeds 101 and 103 only, so only seeds 102 and 104 are read there, and they show no gain
    assert cells.loc["kdd99", "n_replicates"] == 2 and cells.loc["kdd99", "delta"] == pytest.approx(0.0)
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["split"], s["n_cells"], s["n_eligible"], s["n_eligible_every_half"]) == ("cross", 2, 2, 1)


def test_a_cell_with_one_replicate_cannot_be_split_and_is_left_out_with_the_reason(tmp_path):
    out = _headroom_dir(tmp_path, split_seeds=(101,))
    for split in ("alternate", "cross"):
        t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": split})
        assert not t["headroom_cells"]["eligible"].any(), split
        assert set(t["headroom_cells"]["reason"]) == {"no replicate left to read after the split"}, split
        assert "headroom" not in set(t["cells"]["subset"]), split
        (s,) = t["headroom"].query("group == 'real'").to_dict("records")
        assert (s["n_cells"], s["n_eligible"], s["n_excluded_other"]) == (2, 0, 2), split


#: shuttle ran on seeds 101 and 103 only: both sit at the even positions of the dir's seeds 101..104, so the
#: half that filters first holds every replicate of it and the other half none.
ONE_HALF = {"shuttle": {"confstream": {101: 0.60, 103: 0.60}, "frozen_prefix": {101: 0.40, 103: 0.40},
                        "frozen_ensemble": {101: 0.50, 103: 0.50}}}


def test_under_cross_a_cell_whose_replicates_all_fall_in_one_half_is_let_in_by_it_and_never_read(tmp_path):
    out = _headroom_dir(tmp_path, extra=ONE_HALF)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "cross"})
    h = t["headroom_cells"].query("fold == 'shuttle'")
    assert list(h["filter_half"]) == ["a"] and bool(h["eligible"].iloc[0])     # half b has no row of it at all
    sub = t["pairs"].query("subset == 'headroom'")
    assert "shuttle" not in set(sub["fold"]) and set(sub["fold"]) == {"covtype", "kdd99"}
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    # covtype passes both halves; kdd99 passes half a and is read on half b; shuttle passes half a, read on nothing
    assert (s["n_cells"], s["n_eligible"], s["n_eligible_every_half"], s["n_read"]) == (3, 3, 1, 2)


def test_under_cross_a_fixed_arm_run_once_sits_in_both_halves(tmp_path):
    """The full_v2 layout: ``scaled_default`` runs once, with no tuner seed, beside online arms on four seeds."""
    seeds = (101, 102, 103, 104)
    extra = {"electricity": {"confstream": dict(zip(seeds, (0.60, 0.62, 0.64, 0.66))),
                             "frozen_prefix": dict.fromkeys(seeds, 0.40), "scaled_default": {None: 0.50}},
             "shuttle": {"confstream": dict.fromkeys(seeds, 0.60), "frozen_prefix": dict.fromkeys(seeds, 0.40),
                         "scaled_default": {None: 0.95}}}
    out = _headroom_dir(tmp_path, extra=extra)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "cross"})
    h = t["headroom_cells"].set_index(["fold", "filter_half"])
    # the run made once is in the ceiling check of both halves
    assert h.loc[("shuttle", "a"), "reason"] == h.loc[("shuttle", "b"), "reason"] == "scaled_default at 0.950 above 0.9"
    assert bool(h.loc[("electricity", "a"), "eligible"]) and bool(h.loc[("electricity", "b"), "eligible"])
    rows = t["pairs"].query("subset == 'headroom' and contrast == 'confstream-scaled_default' and metric == 'ari' "
                            "and fold == 'electricity'")
    # half a (101, 103) lets the cell in for half b and half b (102, 104) for half a; the fixed run (0.50) stands
    # beside every replicate of both: 0.60 - 0.50, 0.62 - 0.50, 0.64 - 0.50, 0.66 - 0.50
    assert dict(zip(rows["replicate"].map(int), rows["delta"])) == pytest.approx(
        {101: 0.10, 102: 0.12, 103: 0.14, 104: 0.16})
    assert rows["broadcast"].all()
    cell = t["cells"].query("subset == 'headroom' and contrast == 'confstream-scaled_default' and metric == 'ari' "
                            "and fold == 'electricity'").iloc[0]
    assert cell["n_replicates"] == 4 and cell["delta"] == pytest.approx(0.13)
    assert "shuttle" not in set(t["pairs"].query("subset == 'headroom'")["fold"])


def test_the_headroom_summary_counts_the_cells_let_in_by_both_halves_and_those_read(tmp_path):
    # electricity: no gain on any seed
    extra = {**ONE_HALF, "electricity": {"confstream": dict.fromkeys((101, 102, 103, 104), 0.41),
                                         "frozen_prefix": dict.fromkeys((101, 102, 103, 104), 0.40)}}
    out = _headroom_dir(tmp_path, extra=extra)
    rep = out / "report" / "contrasts"
    report.write_contrasts(out, headroom={"gap": 0.05, "ceiling": 0.90, "split": "cross"})
    hs = pd.read_csv(rep / "headroom.csv")
    assert list(hs.columns) == report.HEADROOM_SUMMARY_COLS
    cols = report.HEADROOM_SUMMARY_COLS
    assert cols.index("n_read") == cols.index("n_eligible_every_half") + 1
    md = (rep / "contrasts.md").read_text(encoding="utf-8")
    # covtype in both halves, kdd99 in half a and read on half b, shuttle in half a and read on nothing
    assert "Of 4 cells, 3 are let in by at least one half (1 by both) and 2 are read by at least one contrast; " \
           "1 are out for the gap and 0 for the ceiling." in md
    assert "or on nothing, when that half holds no replicate of it" in md and "move either way" in md
    assert "conservative, not unbiased" in md
    assert "(confstream, frozen_ensemble, frozen_prefix)" in md and "`oracle_static`" in md
    assert "`scaled_default-default` is not read on the subset" in md
    report.write_contrasts(out, headroom={"gap": 0.05, "ceiling": 0.90, "split": "none"})
    md = (rep / "contrasts.md").read_text(encoding="utf-8")
    assert "Of 4 cells, 3 have headroom and 3 are read by at least one contrast; 1 are out for the gap and " \
           "0 for the ceiling." in md


def test_the_contrast_command_takes_the_declared_headroom_rule_and_refuses_another(tmp_path):
    import json
    import subprocess
    import sys

    from conf_pipeline import _common as C
    from conf_pipeline import declared as D

    out = _headroom_dir(tmp_path)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["headroom"], "families": [],
                                "replicates": {"level": 0.95},
                                "headroom": {"gap": 0.05, "ceiling": 0.90, "split": "cross",
                                             "anchor": ["confstream", "frozen_prefix"], "metric": "ari"}}),
                    encoding="utf-8")
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="headroom.gap = 0.2"):
        report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path), "--headroom-gap", "0.2"])
    assert not (out / "report").exists()
    # run as the plan runs it; the declared values are taken when no flag names them
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.report", "--out-dir", str(out), "--contrasts",
                           "--declared", str(path)], cwd=C.REPO_ROOT, capture_output=True, text=True,
                          env={**__import__("os").environ, "PYTHONHASHSEED": "0"})
    assert done.returncode == 0, done.stderr
    rep = out / "report" / "contrasts"
    assert set(pd.read_csv(rep / "headroom.csv")["split"]) == {"cross"}
    lines = (rep / "contrasts.md").read_text(encoding="utf-8").splitlines()
    assert lines[2].startswith("PLACEHOLDERS NOT DECIDED: headroom") and lines[3].startswith("DECLARED:")
    assert "**Headroom.**" in "\n".join(lines)
    with pytest.raises(SystemExit, match="together"):                 # an undeclared rule is given whole or not at all
        report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path), "--headroom-gap", "0.2",
                     "--exploratory"])
    report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path), "--headroom-gap", "0.2",
                 "--headroom-ceiling", "0.9", "--headroom-split", "none", "--exploratory"])
    assert (out / "report" / "exploratory" / "contrasts" / "contrasts.md").read_text(encoding="utf-8").splitlines()[2] \
        .startswith("EXPLORATORY")


@pytest.mark.parametrize("key, other, shown", [("anchor", ["confstream", "frozen_ensemble"], "frozen_ensemble"),
                                               ("metric", "nmi", "nmi")])
def test_the_contrast_command_refuses_a_declared_headroom_rule_on_another_anchor_or_measure(tmp_path, key, other,
                                                                                            shown):
    from conf_pipeline import declared as D

    out = _headroom_dir(tmp_path)
    path = tmp_path / "declared.json"
    rule = {"gap": 0.05, "ceiling": 0.90, "split": "cross", "anchor": ["confstream", "frozen_prefix"], "metric": "ari"}
    path.write_text(json.dumps({"schema": 1, "placeholders": ["headroom"], "families": [],
                                "replicates": {"level": 0.95}, "headroom": {**rule, key: other}}), encoding="utf-8")
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    assert (list(report.HEADROOM_ANCHOR), report.HEADROOM_METRIC) == (rule["anchor"], rule["metric"])
    with pytest.raises(SystemExit, match=f"headroom.{key} = .* the declared analysis says .*{shown}"):
        report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path)])
    assert not (out / "report").exists()
    report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path), "--headroom-gap", "0.05",
                 "--headroom-ceiling", "0.9", "--headroom-split", "cross", "--exploratory"])
    md = (out / "report" / "exploratory" / "contrasts" / "contrasts.md").read_text(encoding="utf-8")
    assert md.splitlines()[2].startswith("EXPLORATORY") and "**Headroom.**" in md


def test_contrasts_end_to_end_on_a_split_dir_with_failures_and_coverage(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix",
                                             "frozen_reinit", "random_online"),
                       drop={("DenStream", "kdd99", "random_online")})
    t = report.contrast_tables(out)
    g = t["groups"].query("level == 'group' and metric == 'ari' and subset == 'all' and unit == 'real'")
    assert set(g["contrast"]) == {"scaled_default-default", "confstream-scaled_default", "frozen_reinit-frozen_prefix",
                                  "confstream-frozen_reinit", "confstream-random_online", "confstream-frozen_prefix"}
    e1 = g.set_index("contrast").loc["scaled_default-default"]
    assert e1["n_algorithms"] == 2                         # HPStream/RepStream never read 0 by construction
    full = g.set_index("contrast").loc["confstream-scaled_default"]
    assert full["n_algorithms"] == 4                       # ... but stay candidates against confstream
    assert set(t["filled"]["algo"]) == {"HPStream", "RepStream"}
    cov = t["coverage"].set_index("arm")
    assert cov.loc["random_online", "n_error"] == 2 and cov.loc["random_online", "n_ok"] == 54
    assert cov.loc["scaled_default", "n_skipped"] == 14 and cov.loc["scaled_default", "n_missing"] == 0
    c = cov.loc["confstream"]
    # validity of the partition, apart from the caps: 3 one-label partitions of the 31 that were read,
    # the one shed by the memory cap included (its score status alone would say 2 of 32)
    assert c["n_member_windows"] == 32 * c["n_ok"] and c["n_member_windows_partition_read"] == 31 * c["n_ok"]
    assert c["share_partition_undefined"] == pytest.approx(3 / 31) == c["share_partition_single_label"]
    assert c["share_partition_insufficient_points"] == 0
    # feasibility rejection, apart from the partition: 2 of 32, one valid and one undefined partition
    assert c["share_infeasible"] == pytest.approx(2 / 32) == c["share_infeasible_memory"]
    assert c["n_valid_partition_infeasible"] == c["n_undefined_partition_infeasible"] == c["n_ok"]
    assert c["share_member_error"] == pytest.approx(1 / 32) and c["share_floor_score"] == pytest.approx(5 / 32)
    nmi = t["groups"].query("metric == 'nmi'")
    assert len(nmi)
    paths = report.write_contrasts(out)
    assert (out / "report" / "contrasts" / "contrasts.md").exists() and len(paths) == 11  # chain.csv too
    assert (out / "report" / "contrasts" / "costs.csv").exists()


# --- the headroom subset read both ways round and averaged (plan 3b of 2026-11-20) -------------------------

RULE = {"gap": 0.05, "ceiling": 0.90}


def test_crossfit_reads_each_direction_apart_and_averages_the_two(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={**RULE, "split": "crossfit"})
    cells = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari'")
    a = cells.query("subset == 'headroom_a'").set_index("fold")["delta"]      # let in by 101, 103; read on 102, 104
    b = cells.query("subset == 'headroom_b'").set_index("fold")["delta"]      # let in by 102, 104; read on 101, 103
    assert a.to_dict() == pytest.approx({"covtype": 0.20, "kdd99": 0.0}) and b.to_dict() == pytest.approx({"covtype": 0.20})
    assert "headroom" not in set(t["cells"]["subset"])                        # no cell pools the two directions
    g = t["groups"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and level == 'group' and unit == 'real'")
    by = g.set_index("subset")
    assert by.loc["headroom_a", "delta_block_mean"] == pytest.approx(0.10)    # blocks covtype 0.20, kdd99 0.00
    assert by.loc["headroom_b", "delta_block_mean"] == pytest.approx(0.20)    # block covtype alone
    row = by.loc["headroom"]
    assert row["delta_block_mean"] == pytest.approx(0.15) and row["n_directions"] == 2
    assert (row["delta_a"], row["delta_b"], row["n_blocks"]) == (pytest.approx(0.10), pytest.approx(0.20), 2)
    pooled = report.contrast_tables(out, n_boot=50, headroom={**RULE, "split": "cross"})["groups"].query(
        "contrast == 'confstream-frozen_prefix' and metric == 'ari' and level == 'group' and unit == 'real' and subset == 'headroom'")
    assert pooled["delta_block_mean"].iloc[0] == pytest.approx(0.10)          # covtype 0.20 and kdd99 0.00 weigh the same
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["split"], s["n_eligible"], s["n_eligible_every_half"], s["n_read"]) == ("crossfit", 2, 1, 2)


def _agg(blocks):
    """blocks: {(group, block): delta} -> the two tables ``crossfit_groups`` reads."""
    b = pd.DataFrame([{"group": g, "block": k, "delta": v, "n_algorithms": 1} for (g, k), v in blocks.items()])
    rows = [{"level": "group", "unit": u, "delta_block_mean": float(s["delta"].mean()), "n_blocks": len(s)}
            for u, s in [*b.groupby("group"), ("all", b)]]
    return {"blocks": b, "groups": pd.DataFrame(rows)}


def test_crossfit_groups_average_the_directions_and_redraw_the_blocks_together():
    a = _agg({("real", "b1"): 0.10, ("real", "b2"): 0.20, ("real", "b3"): 0.30})
    b = _agg({("real", "b1"): 0.30, ("real", "b2"): 0.40, ("real", "b4"): 0.50})
    out = AS.crossfit_groups({"a": a, "b": b}, n_boot=400, boot_seed=0).set_index(["level", "unit"])
    row = out.loc[("group", "real")]
    assert row["delta_block_mean"] == pytest.approx(0.30) and (row["delta_a"], row["delta_b"]) == (pytest.approx(0.20), pytest.approx(0.40))
    assert (row["n_blocks"], row["n_blocks_a"], row["n_blocks_b"], row["n_directions"]) == (4, 3, 3, 2)   # b1..b4
    assert 0.10 <= row["ci_low"] < 0.30 < row["ci_high"] <= 0.50
    one = AS.crossfit_groups({"a": a, "b": {"blocks": pd.DataFrame(), "groups": pd.DataFrame()}}, n_boot=50)
    row = one.set_index(["level", "unit"]).loc[("group", "real")]
    assert row["delta_block_mean"] == pytest.approx(0.20) and row["n_directions"] == 1 and np.isnan(row["delta_b"])
    two = AS.crossfit_groups({"a": _agg({("real", "b1"): 0.1}), "b": _agg({("real", "b2"): 0.3})}, n_boot=50)
    row = two.set_index(["level", "unit"]).loc[("group", "real")]
    assert row["delta_block_mean"] == pytest.approx(0.2) and np.isnan(row["ci_low"]) and row["n_blocks"] == 2
    assert AS.crossfit_groups({"a": {"groups": pd.DataFrame(), "blocks": pd.DataFrame()},
                               "b": {"groups": pd.DataFrame(), "blocks": pd.DataFrame()}}).empty


def test_the_contrast_report_describes_the_crossfit_reading(tmp_path):
    out = _headroom_dir(tmp_path)
    paths = report.write_contrasts(out, headroom={**RULE, "split": "crossfit"})
    md = next(p for p in paths if p.name == "contrasts.md").read_text()
    assert "aggregated apart" in md and "`headroom_a`" in md and "let in by at least one half (1 by both)" in md
    assert "independent draws" in md and "`n_directions` is 1 where the other half let no cell in" in md
    assert "weighs them equally" in md and "still read on the other half alone" in md
    head = next(line for line in md.splitlines() if line.startswith("| metric | subset | unit |"))
    assert "| n_directions | delta_a | delta_b | n_blocks |" in head      # the table says what the row is a mean of
    section = md.split("## `confstream-frozen_prefix`")[1].split("\n## ")[0]
    row = next(line for line in section.splitlines() if line.startswith("| ari | headroom | real |"))
    assert "| 2 | 0.1000 | 0.2000 | 2 |" in row                           # both directions, their two readings, two blocks
    groups = pd.read_csv(next(p for p in paths if p.name == "groups.csv"))
    assert {"delta_a", "delta_b", "n_directions"} <= set(groups.columns)
    plain = report.write_contrasts(out, rep_dir=tmp_path / "plain")
    assert "n_directions" not in pd.read_csv(next(p for p in plain if p.name == "groups.csv")).columns
    assert "n_directions" not in next(p for p in plain if p.name == "contrasts.md").read_text()


def test_the_contrast_command_takes_crossfit_from_the_command_line(tmp_path):
    out = _headroom_dir(tmp_path)
    report.main(["--out-dir", str(out), "--contrasts", "--headroom-gap", "0.05", "--headroom-ceiling", "0.90",
                 "--headroom-split", "crossfit"])
    groups = pd.read_csv(out / "report" / "contrasts" / "groups.csv")
    assert {"headroom", "headroom_a", "headroom_b"} <= set(groups["subset"])
    assert pd.read_csv(out / "report" / "contrasts" / "headroom.csv")["split"].unique().tolist() == ["crossfit"]


# --- the lagged ARI over every labelled window (plan 3b of 2026-11-20) -----------------------------------

def test_the_reading_over_every_labelled_window_stands_beside_the_headline_one():
    row = lambda algo, fold, arm, tail, every, share, status="ok": {  # noqa: E731
        "algo": algo, "fold": fold, "arm": arm, "status": status, report.TAIL: tail, report.TAIL_ALL: every,
        "single_class_window_share": share}
    runs = pd.DataFrame([row("A", "kdd99", "confstream", 0.40, 0.70, 0.5), row("A", "kdd99", "confstream", 0.60, 0.90, 0.5),
                         row("A", "kdd99", "default", 0.90, 0.90, 0.5, status="error"),
                         row("A", "covtype", "confstream", 0.30, 0.30, 0.0),
                         row("B", "covtype", "confstream", 0.30, None, 0.0)])     # written before the field existed
    t = report.all_window_table(runs)
    assert list(t.columns) == report.ALL_WINDOW_COLS
    by = t.set_index(["algo", "fold", "arm"])
    kdd = by.loc[("A", "kdd99", "confstream")]
    assert (kdd["n_runs"], kdd[report.TAIL], kdd[report.TAIL_ALL]) == (2, pytest.approx(0.50), pytest.approx(0.80))
    assert kdd["difference"] == pytest.approx(0.30) and kdd["single_class_window_share"] == pytest.approx(0.5)
    assert by.loc[("A", "covtype", "confstream"), "difference"] == pytest.approx(0.0)
    assert ("A", "kdd99", "default") not in by.index and ("B", "covtype", "confstream") not in by.index
    assert report.all_window_table(runs.drop(columns=[report.TAIL_ALL])).empty


def test_the_report_writes_the_table_of_every_labelled_window_only_for_runs_that_carry_it(out_dir):
    import json

    old = report.write_report(out_dir)
    assert "all_windows.csv" not in {p.name for p in old}                       # runs made before the field: as before
    assert "## Every labelled window" not in (out_dir / "report" / "report.md").read_text()
    rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines()]
    for r in rows:
        if r.get("status") == "ok" and r.get("lag_ari_win_tail_mean") is not None:
            r["lag_ari_all_win_tail_mean"] = r["lag_ari_win_tail_mean"] + 0.1
    _write_jsonl(out_dir / "runs.jsonl", rows)
    new = report.write_report(out_dir)
    assert "all_windows.csv" in {p.name for p in new}
    t = pd.read_csv(out_dir / "report" / "all_windows.csv")
    assert len(t) and t["difference"].tolist() == pytest.approx([0.1] * len(t))
    md = (out_dir / "report" / "report.md").read_text()
    assert "## Every labelled window" in md and md.index("## Every labelled window") < md.index("## Arms vs default")


def test_the_interval_of_the_crossfit_mean_stays_at_the_level_of_the_other_group_intervals(tmp_path):
    gain = {"confstream": {s: 0.60 for s in (101, 102, 103, 104)}, "frozen_prefix": {s: 0.40 for s in (101, 102, 103, 104)},
            "frozen_ensemble": {s: 0.50 for s in (101, 102, 103, 104)}}
    more = {"confstream": {101: 0.70, 102: 0.50, 103: 0.70, 104: 0.50}, "frozen_prefix": gain["frozen_prefix"],
            "frozen_ensemble": gain["frozen_ensemble"]}
    out = _headroom_dir(tmp_path, extra={"shuttle": gain, "electricity": more})      # four source blocks
    row = lambda level: report.contrast_tables(  # noqa: E731
        out, n_boot=200, level=level, headroom={**RULE, "split": "crossfit"})["groups"].query(
        "contrast == 'confstream-frozen_prefix' and metric == 'ari' and level == 'group' and unit == 'real' "
        "and subset == 'headroom'").iloc[0]
    a, b = row(0.95), row(0.90)
    assert not np.isnan(a["ci_low"]) and a["ci_low"] < a["delta_block_mean"] < a["ci_high"]
    assert (a["ci_low"], a["ci_high"]) == (b["ci_low"], b["ci_high"])                # --level is a cell's level


def test_the_crossfit_table_prints_counts_as_counts_and_leaves_the_supplementary_table_alone(tmp_path):
    out = _headroom_dir(tmp_path)
    paths = report.write_contrasts(out, headroom={**RULE, "split": "crossfit"})
    md = next(p for p in paths if p.name == "contrasts.md").read_text()
    section = md.split("## `confstream-frozen_prefix`")[1].split("\n## ")[0]
    heads = [line for line in section.splitlines() if line.startswith("| metric | subset | unit |")]
    assert "n_directions" in heads[0] and not any("n_directions" in h for h in heads[1:])
    names = [c.strip() for c in heads[0].strip("|").split("|")]
    one = next(line for line in section.splitlines() if line.startswith("| ari | headroom_a | real |"))
    cells = dict(zip(names, [c.strip() for c in one.strip("|").split("|")]))
    assert (cells["n_blocks"], cells["n_algorithms"], cells["n_cells"], cells["n_directions"]) == ("2", "1", "2", "—")


def test_a_headroom_summary_that_lost_the_arms_of_its_ceiling_check_is_an_error_not_the_word_none(tmp_path, monkeypatch):
    out = _headroom_dir(tmp_path)
    tables = report.contrast_tables(out, n_boot=20, headroom={**RULE, "split": "none"})
    assert tables["headroom"].attrs["ceiling_arms"] == ["confstream", "frozen_ensemble", "frozen_prefix"]
    rebuilt = pd.DataFrame(tables["headroom"].to_dict("records"), columns=tables["headroom"].columns)   # no attrs
    monkeypatch.setattr(report, "contrast_tables", lambda *a, **k: {**tables, "headroom": rebuilt})
    with pytest.raises(RuntimeError, match="lost the arms of its ceiling check"):
        report.write_contrasts(out, rep_dir=tmp_path / "rep", headroom={**RULE, "split": "none"})


def test_a_dir_whose_branch_arm_ran_on_a_part_of_its_streams_reads_each_contrast_where_both_arms_ran(tmp_path):
    """e8_factorial's layout: a branch arm (here frozen_ensemble, on covtype and kdd99) runs on a part of the
    streams, the online and the frozen-prefix arms on every one (electricity too)."""
    seeds = (101, 102, 103, 104)
    out = _headroom_dir(tmp_path, extra={"electricity": {"confstream": dict.fromkeys(seeds, 0.70),
                                                         "frozen_prefix": dict.fromkeys(seeds, 0.50)}})
    t = report.contrast_tables(out, n_boot=50, headroom={**RULE, "split": "crossfit"})
    cells = t["cells"][t["cells"]["metric"] == "ari"]
    folds = lambda contrast, subsets: set(cells[(cells["contrast"] == contrast)  # noqa: E731
                                                & cells["subset"].isin(subsets)]["fold"])
    assert folds("frozen_ensemble-frozen_prefix", ["all"]) == {"covtype", "kdd99"}
    assert folds("confstream-frozen_prefix", ["all"]) == {"covtype", "kdd99", "electricity"}
    # a cell's ceiling check is over the arms it ran, and the headroom subset of a branch contrast holds only the
    # cells the branch ran on
    h = t["headroom_cells"][t["headroom_cells"]["fold"] == "electricity"]
    assert h["eligible"].all() and set(h["top_arm"]) == {"confstream"}
    assert "electricity" in folds("confstream-frozen_prefix", ["headroom_a", "headroom_b"])
    assert folds("frozen_ensemble-frozen_prefix", ["headroom_a", "headroom_b"]) <= {"covtype", "kdd99"}
    paths = report.write_contrasts(out, headroom={**RULE, "split": "crossfit"})
    md = next(p for p in paths if p.name == "contrasts.md").read_text(encoding="utf-8")
    assert "## `frozen_ensemble-frozen_prefix`" in md


def test_the_coverage_expects_only_what_the_contrasts_read_and_names_once_what_they_leave_out_by_design(tmp_path):
    import os
    import subprocess
    import sys

    from conf_pipeline import _common as C
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "confstream", "frozen_prefix"),
                       algos=("DenStream", "SOStream", "DenStreamPatchedFast"))
    # the campaign planned every run on file and one more, which the dir lacks: SOStream online on covtype, seed 103
    jobs = [{k: r[k] for k in ("algo", "fold", "arm", "seed")} for r in C.read_jsonl(out / "runs.jsonl")]
    jobs.append({"algo": "SOStream", "fold": "covtype", "arm": "confstream", "seed": 103})
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps({"config": {}, "inventory": {"jobs": jobs}}))
    # the windows carry the ensemble's seconds, so that the cost table is read too
    windows = [{**w, "ensemble_runtime_s": 1.0} for w in C.read_jsonl(out / "windows.jsonl")]
    (out / "windows.jsonl").write_text("\n".join(json.dumps(w) for w in windows) + "\n")
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.report", "--out-dir", str(out), "--contrasts"],
                          cwd=C.REPO_ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"})
    assert done.returncode == 0, done.stderr
    rep = out / "report" / "contrasts"
    cov = pd.read_csv(rep / "coverage.csv").set_index("arm")
    # 7 streams: 14 fixed runs and 28 online runs per arm of DenStream and SOStream; the variant's 35 are in no count
    assert cov.loc["default", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [14, 14, 0]
    assert cov.loc["frozen_prefix", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [28, 28, 0]
    assert cov.loc["confstream", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [29, 28, 1]
    costs = pd.read_csv(rep / "costs.csv")
    assert costs.query("contrast == 'confstream-frozen_prefix' and group == 'all'")["n_cells"].tolist() == [14]
    md = (rep / "contrasts.md").read_text(encoding="utf-8")
    assert md.count("DenStreamPatchedFast") == 1
    assert ("**Left out by design.** The contrasts read none of these jobs, and the table below neither expects nor "
            "counts them (nor does `costs.csv`): the implementation variants (`DenStreamPatchedFast` of `DenStream`; "
            "`_common.IMPL_VARIANTS`), each read against the River class it re-implements, never beside the protocol "
            "algorithms: 35 jobs in the campaign's inventory, 35 of them on file.") in md
    assert md.index("**Left out by design.**") > md.index("## Coverage per arm")


def _campaign_dir(root, arms=("default", "confstream", "frozen_prefix"),
                  algos=("DenStream", "SOStream", "DenStreamPatchedFast"), twins=False, extra_jobs=()):
    """A split-fixture dir under a campaign manifest whose inventory plans every run on file (and ``extra_jobs``),
    with the ensemble's seconds on every window so that the cost table is read. ``twins``: covtype's rows copied to
    its unscaled twin ``covtype_raw``, all ok and on file, as full_v2 holds its twins."""
    from conf_pipeline import _common as C
    from tests._split_fixture import make_out_dir

    out = make_out_dir(root, arms=arms, algos=algos)
    runs, windows = list(C.read_jsonl(out / "runs.jsonl")), list(C.read_jsonl(out / "windows.jsonl"))
    if twins:
        runs += [{**r, "fold": "covtype_raw", "stream_scaling": "none"} for r in runs if r["fold"] == "covtype"]
        windows += [{**w, "fold": "covtype_raw"} for w in windows if w["fold"] == "covtype"]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", [{**w, "ensemble_runtime_s": 1.0} for w in windows])
    jobs = [{k: r.get(k) for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")} for r in runs
            if r["status"] != "skipped"] + list(extra_jobs)
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps({"config": {}, "inventory": {"jobs": jobs}}))
    return out


def _contrasts_command(out, *flags):
    import os
    import subprocess
    import sys

    from conf_pipeline import _common as C

    return subprocess.run([sys.executable, "-m", "conf_pipeline.report", "--out-dir", str(out), "--contrasts", *flags],
                          cwd=C.REPO_ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"})


def test_the_ceiling_is_checked_over_the_arms_of_the_contrasts_that_can_be_read(tmp_path):
    # default is compared by scaled_default-default only: without scaled_default no readable contrast compares it
    assert report.ceiling_arms(["default", "confstream", "frozen_prefix", "oracle_static"]) == [
        "confstream", "frozen_prefix"]
    assert report.ceiling_arms(["default", "scaled_default", "confstream", "frozen_prefix"]) == [
        "confstream", "default", "frozen_prefix", "scaled_default"]
    assert report.ceiling_arms(["frozen_ensemble", "default"]) == []
    # a cell whose default is above the ceiling is let in: no contrast this dir can read compares default
    seeds = (101, 102, 103, 104)
    out = _headroom_dir(tmp_path, extra={"electricity": {"confstream": dict.fromkeys(seeds, 0.60),
                                                         "frozen_prefix": dict.fromkeys(seeds, 0.40),
                                                         "default": {None: 0.99}}})
    t = report.contrast_tables(out, n_boot=20, headroom={**RULE, "split": "none"})
    assert t["headroom"].attrs["ceiling_arms"] == ["confstream", "frozen_ensemble", "frozen_prefix"]
    cell = t["headroom_cells"].set_index("fold").loc["electricity"]
    assert bool(cell["eligible"]) and cell["top_arm"] == "confstream"
    md = next(p for p in report.write_contrasts(out, headroom={**RULE, "split": "none"})
              if p.name == "contrasts.md").read_text(encoding="utf-8")
    assert md.startswith("# Paired contrasts\n")
    assert "that can be read here, both of whose arms the reading holds (confstream, frozen_ensemble, " \
           "frozen_prefix)" in md


def test_a_reading_restricted_to_named_streams_builds_every_table_on_them_and_says_so(tmp_path):
    out = _campaign_dir(tmp_path / "o")
    done = _contrasts_command(out, "--folds", "covtype,kdd99", "--headroom-gap", "0.05", "--headroom-ceiling", "0.9",
                              "--headroom-split", "none")
    assert done.returncode == 0, done.stderr
    rep = out / "report" / "contrasts"
    for name in ("cells", "pairs", "headroom_cells"):
        assert set(pd.read_csv(rep / f"{name}.csv")["fold"]) == {"covtype", "kdd99"}, name
    cov = pd.read_csv(rep / "coverage.csv").set_index("arm")
    # 2 streams x 2 algorithms: 4 fixed runs and 8 online ones per arm, all on file
    assert cov.loc["default", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [4, 4, 0]
    assert cov.loc["confstream", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [8, 8, 0]
    costs = pd.read_csv(rep / "costs.csv")
    assert costs.query("contrast == 'confstream-frozen_prefix' and group == 'all'")["n_cells"].tolist() == [4]
    md = (rep / "contrasts.md").read_text(encoding="utf-8")
    assert ("**Streams read.** This reading is restricted (`--folds`) to 2 of the 7 streams the dir holds: "
            "`covtype`, `kdd99`.") in md and "the restriction leaves the other 5 out." in md
    assert "(`DenStreamPatchedFast` of `DenStream`; `_common.IMPL_VARIANTS`)" in md
    assert "10 jobs in the campaign's inventory, 10 of them on file" in md        # the variant on the two streams
    # without the option the reading is the dir's whole: no paragraph on a restriction
    assert _contrasts_command(out).returncode == 0
    assert "**Streams read.**" not in (rep / "contrasts.md").read_text(encoding="utf-8")
    assert len(set(pd.read_csv(rep / "cells.csv")["fold"])) == 7


def test_a_restriction_to_a_stream_the_dir_does_not_hold_is_refused_before_anything_is_written(tmp_path):
    out = _campaign_dir(tmp_path / "o")
    done = _contrasts_command(out, "--folds", "covtype,nowhere")
    assert done.returncode != 0 and "not held: ['nowhere']" in done.stderr
    assert not (out / "report").exists()
    with pytest.raises(SystemExit, match=r"twins: \['covtype_raw'\]"):
        report.main(["--out-dir", str(out), "--contrasts", "--folds", "covtype,covtype_raw"])
    with pytest.raises(SystemExit, match=r"named twice: \['covtype'\]"):
        report.write_contrasts(out, folds=["covtype", "covtype"])
    with pytest.raises(SystemExit, match="--folds belongs to --contrasts"):
        report.main(["--out-dir", str(out), "--folds", "covtype"])
    assert not (out / "report").exists()


def test_the_coverage_expects_no_twin_job_and_the_note_counts_each_kind_left_out_as_the_inventory_counts_it(tmp_path):
    # the review's reproduction: covtype's rows copied to covtype_raw, all ok and on file; and the variant's
    # reference rerun on covtype, which the runs stage's inventory does not plan
    out = _campaign_dir(tmp_path / "o", twins=True)
    rerun = _run("DenStreamPatchedFast", "oracle_static", None, fold="covtype", model_seed=None, config_id=7)
    _write_jsonl(out / "runs.jsonl", [*_rows_of(out / "runs.jsonl"), rerun])
    done = _contrasts_command(out)
    assert done.returncode == 0, done.stderr
    rep = out / "report" / "contrasts"
    cov = pd.read_csv(rep / "coverage.csv").set_index("arm")
    # 7 streams read: 14 fixed runs and 28 online runs per arm of DenStream and SOStream; none missing
    assert cov.loc["default", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [14, 14, 0]
    assert cov.loc["confstream", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [28, 28, 0]
    md = (rep / "contrasts.md").read_text(encoding="utf-8")
    # the variant on 8 streams (5 jobs each, covtype_raw's under the first kind) and the protocol algorithms' twins
    assert ("the implementation variants (`DenStreamPatchedFast` of `DenStream`; `_common.IMPL_VARIANTS`), each read "
            "against the River class it re-implements, never beside the protocol algorithms: 40 jobs in the "
            "campaign's inventory, 40 of them on file; the scaling-sensitivity twins (`covtype_raw`; "
            "`_common.TWIN_FOLDS`), read apart by `report --scaling-sensitivity`: 10 jobs in the campaign's "
            "inventory, 10 of them on file. A job of two kinds is counted under the first named.") in md
    assert ("So a job the table counts as missing is a job of the campaign's inventory, on a stream read here, that "
            "the reading does not leave out, with no row on file.") in md and "should have read" not in md
    assert md.count("DenStreamPatchedFast") == 1


def _rows_of(path):
    from conf_pipeline import _common as C

    return list(C.read_jsonl(path))


def test_a_restricted_reading_states_the_stream_scalings_of_the_streams_it_reads_only(tmp_path):
    from conf_pipeline import _common as C

    # kdd99 and shuttle read under the rolling scaler, every other stream without scaling: the whole dir's line
    # names both scalings under `real`, a reading restricted to streams of one scaling names that one alone
    out = _campaign_dir(tmp_path / "o")
    _write_jsonl(out / "runs.jsonl", [
        {**r, "stream_scaling": "rolling_standard" if r["fold"] in ("kdd99", "shuttle") else "none"}
        for r in C.read_jsonl(out / "runs.jsonl")])

    def line(folds):
        md = next(p for p in report.write_contrasts(out, folds=folds) if p.name == "contrasts.md")
        return next(x for x in md.read_text(encoding="utf-8").splitlines() if x.startswith("**Stream scaling.**"))

    assert "`real`: none and rolling_standard." in line(None)
    assert line(["covtype", "electricity"]) == "**Stream scaling.** Stream scaling per group: `real`: none."
    assert line(["kdd99", "shuttle"]) == "**Stream scaling.** Stream scaling per group: `real`: rolling_standard."
