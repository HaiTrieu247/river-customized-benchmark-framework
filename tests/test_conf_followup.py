"""conf_pipeline.followup: the log-only follow-up readings (E2, E3, E6-E10) on small synthetic out dirs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conf_pipeline import _common as C
from conf_pipeline import analysis_support as AS
from conf_pipeline import followup as F
from conf_pipeline import robustness as R

TAIL = "lag_ari_win_tail_mean"
FOLDS = ("covtype", "k_drift", "evolving")  # one fold per stream group


def _write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run(algo, fold, arm, seed, **over):
    tuned = arm not in C.FIXED_ARMS
    row = {"kind": "run", "algo": algo, "fold": fold, "seed": seed, "arm": arm, "config_id": None, "status": "ok",
           "h": 1000, "tail_from": 20, "e_size": 4 if tuned else 1, "e_test": 2 if tuned else 0,
           "freeze_after_window": 20 if arm == "frozen_prefix" else None,
           "frozen_at_window": 20 if arm == "frozen_prefix" else None, "drift_points": [], "runtime_factor": 30.0,
           "max_memory_mb": 2048.0, "max_micro_clusters": 10000}
    row.update(over)
    return row


def _win(algo, fold, arm, seed, w, lag, **over):
    row = {"kind": "window", "algo": algo, "fold": fold, "seed": seed, "arm": arm, "config_id": None, "window": w,
           "incumbent_id": 0, "lag_member_id": 0 if w > 1 else None, "lag_ari_win": lag if w > 1 else None,
           "ari_win": lag}
    row.update(over)
    return row


def _mem(algo, fold, arm, seed, w, mid, ari=0.5, score=0.5, **over):
    row = {"algo": algo, "fold": fold, "seed": seed, "arm": arm, "config_id": None, "member_id": mid, "window": w,
           "is_test": False, "born_window": 0, "params": {"x": 1.0}, "score": score, "silhouette_defined": True,
           "feasible": True, "feasible_reason": None, "error": None, "runtime_s": 0.01, "memory_mb": 0.1,
           "n_micro_clusters": 5, "n_sentinel": 0, "n_pred_labels": 3, "n_true_classes": 3, "ari_win": ari}
    row.update(over)
    return row


def _lag(arm, w):
    """confstream reads 0.5 on every window; frozen_prefix 0.5 up to t0 + 1 = 21 and 0.2 after; default 0.1."""
    if arm == "default":
        return 0.1
    if arm == "frozen_prefix":
        return 0.5 if w <= 21 else 0.2
    return 0.5


def _post_freeze_dir(tmp_path: Path, members: bool = False) -> Path:
    runs, wins, mems = [], [], {}
    for algo in ("DenStream", "BIRCH"):
        for fold in FOLDS:
            for seed in (1, 2):
                for arm in ("default", "confstream", "frozen_prefix"):
                    lags = {w: _lag(arm, w) for w in range(1, 30)}
                    runs.append(_run(algo, fold, arm, seed, **{TAIL: float(np.mean([lags[w] for w in range(20, 30)]))}))
                    wins += [_win(algo, fold, arm, seed, w, lags[w]) for w in range(1, 30)]
                    if members and arm != "default":
                        mems[f"{algo}__{fold}__seed{seed}__{arm}"] = [
                            _mem(algo, fold, arm, seed, w, mid) for w in range(1, 30)
                            for mid in ((0, 1) if arm == "confstream" or w <= 20 else (0,))]
    _write(tmp_path / "runs.jsonl", runs)
    _write(tmp_path / "windows.jsonl", wins)
    for name, rows in mems.items():
        _write(tmp_path / "members" / f"{name}.jsonl", rows)
    return tmp_path


# --- E2: post-freeze ---------------------------------------------------------------------------------

def test_default_starts_are_the_freeze_window_and_the_two_after_it():
    runs = pd.DataFrame([_run("DenStream", "covtype", "confstream", 1)])
    specs = F.start_specs(runs)
    assert [label for label, _ in specs] == ["t>=20", "t>=21", "t>=22"]
    assert [list(spec.values())[0] for _, spec in specs] == [20, 21, 22]
    assert F.start_specs(runs, starts=[25]) == [("t>=25", 25)]


def test_post_freeze_contrasts_read_every_start_and_the_paired_difference(tmp_path):
    out = _post_freeze_dir(tmp_path)
    runs = F._ok_runs(out)
    windows = R.current_windows(out, runs)
    con, per_run = F.post_freeze_contrasts(windows, runs, F.start_specs(runs), n_boot=50)
    pooled = con[(con["algo"] == "pooled") & (con["group"] == "all") & (con["unit"] == "fold")].set_index(
        ["contrast", "start"])["point"]
    # frozen reads 0.5 on windows 20 and 21, then 0.2: its mean is 0.26, 0.2333 and 0.2 from t0, t0+1, t0+2
    assert pooled[("confstream - frozen_prefix", "t>=20")] == pytest.approx(0.5 - 0.26)
    assert pooled[("confstream - frozen_prefix", "t>=21")] == pytest.approx(0.5 - (0.5 + 8 * 0.2) / 9)
    assert pooled[("confstream - frozen_prefix", "t>=22")] == pytest.approx(0.3)
    assert pooled[("confstream - frozen_prefix", "t>=22 minus t>=20")] == pytest.approx(0.3 - 0.24)
    assert pooled[("confstream - default", "t>=22")] == pytest.approx(0.4)
    assert not con["contrast"].str.contains("oracle_static").any()  # no reference run in the dir: no row
    assert set(per_run["start"]) == {"t>=20", "t>=21", "t>=22"}


def test_contrast_reproduces_robustness_unit_statistics_on_the_published_cube():
    rng = np.random.default_rng(3)
    rows = []
    for algo in ("A", "B"):
        for fold in ("covtype", "kdd99", "k_drift", "evolving"):
            base = rng.random()
            for arm in R.ARMS:
                seeds = (2, 3, 4) if arm == "oracle_static" else (1, 2, 3)
                rows += [{"algo": algo, "fold": fold, "arm": arm, "seed": s, "value": base + rng.random() * 0.1}
                         for s in seeds]
    seeds = pd.DataFrame(rows)
    st = R.unit_statistics(R.Construction("x", "ari", "x", seeds, F._NO_LOSS, {}), "block", 100, 0)
    mine = F.contrast(seeds, "frozen_prefix", "block", 100, 0)
    ref = st[st["statistic"] == "confstream - frozen_prefix"].reset_index(drop=True)
    assert np.allclose(mine[["point", "low", "high"]].to_numpy(float), ref[["point", "low", "high"]].to_numpy(float))
    # an arm outside the published comparisons is read in default's place
    other = F.contrast(seeds.assign(arm=seeds["arm"].replace({"default": "frozen_reinit"})), "frozen_reinit", "fold", 50, 0)
    base = F.contrast(seeds, "default", "fold", 50, 0)
    assert np.allclose(other["point"].to_numpy(float), base["point"].to_numpy(float))


def test_post_freeze_writes_only_its_directory_and_says_the_lifecycle_is_missing(tmp_path):
    out = _post_freeze_dir(tmp_path, members=True)
    before = {p for p in out.rglob("*") if p.is_file()}
    F.main(["post-freeze", "--out-dir", str(out), "--n-boot", "20", "--workers", "1"])
    new = {p for p in out.rglob("*") if p.is_file()} - before
    assert new and all(p.parent == out / "report" / "followup" / "post-freeze" for p in new)
    md = (out / "report" / "followup" / "post-freeze" / "post-freeze.md").read_text()
    assert "`lifecycle/` not found" in md
    assert "t >= t0 + 2 is the strictly post-freeze region" in md
    assert "`lag_pred_sha`" in md and "not checked on predictions here" in md
    audit = pd.read_csv(out / "report" / "followup" / "post-freeze" / "timing_audit.csv")
    assert (audit["n_violations"] == 0).all()


def test_member_timing_checks_catch_early_scoring_and_a_broken_lag_link(tmp_path):
    rows = [_mem("DenStream", "covtype", "confstream", 1, w, 0) for w in (1, 2, 3)]
    rows += [_mem("DenStream", "covtype", "confstream", 1, 2, 5, is_test=True, born_window=2),  # scored on birth
             _mem("DenStream", "covtype", "confstream", 1, 3, 6, is_test=True, born_window=1)]  # not birth + 1
    _write(tmp_path / "members" / "DenStream__covtype__seed1__confstream.jsonl", rows)
    m = F.load_members(tmp_path, workers=1)
    wrows = pd.DataFrame({"job": m["job"].iat[0], "window": [1, 2, 3], "incumbent_id": [0, 0, 0],
                          "lag_member_id": [None, 0, 9]})
    got = {r["check"]: r["n_violations"] for r in F.member_timing_checks(m, wrows)}
    assert got["no member scored on or before its birth window"] == 1
    assert got["a member on test is scored on its birth window + 1"] == 2
    assert got["the lagged member read on t + 1 is the incumbent named on t"] == 1
    assert got["no member has two rows on one window"] == 0


def test_lifecycle_checks_flag_an_early_challenge_an_early_incumbent_and_life_after_a_freeze():
    job = "DenStream|covtype|1|frozen_prefix|None"
    ev = pd.DataFrame([
        {"job": job, "event": "birth", "window": 0, "member_id": 0, "origin": "start"},
        {"job": job, "event": "birth", "window": 1, "member_id": 3, "origin": "evolutionary"},
        {"job": job, "event": "challenge", "window": 1, "challenger_id": 3, "outcome": "accepted"},  # at its birth
        {"job": job, "event": "decision", "window": 0, "incumbent_id": 3},  # before its admission on window 1
        {"job": job, "event": "decision", "window": 1, "incumbent_id": 0},
        {"job": job, "event": "freeze", "window": 2, "member_id": 0, "reinit_after_freeze": False},
        {"job": job, "event": "birth", "window": 3, "member_id": 7, "origin": "evolutionary"},
        {"job": job, "event": "decision", "window": 3, "incumbent_id": 7},
    ])
    got = {r["check"]: r["n_violations"] for r in F.lifecycle_checks(ev, pd.DataFrame(), pd.DataFrame())}
    assert got["a challenger is challenged on its birth window + 1, never earlier"] == 1
    assert got["no incumbent before the window of its admission (read on the window after it)"] == 2
    assert got["a one-member freeze has no birth after it"] == 1
    assert got["a one-member freeze names its member at every later decision"] == 1
    assert got["every member is born once"] == 0


# --- E3: prefix identity -------------------------------------------------------------------------------

def _branch_dir(tmp_path: Path, sha: bool = True) -> Path:
    runs, wins = [], []
    for seed in (1, 2):
        for arm in ("confstream", "frozen_prefix"):
            runs.append(_run("DenStream", "covtype", arm, seed, freeze_after_window=3 if arm != "confstream" else None,
                             frozen_at_window=3 if arm != "confstream" else None, tail_from=3))
            rows = []
            for w in range(1, 6):
                for mid in (0, 1):
                    diverge = (seed == 2 and arm == "frozen_prefix" and w == 2 and mid == 1)
                    after = arm == "frozen_prefix" and w > 3
                    rows.append(_mem("DenStream", "covtype", arm, seed, w, mid,
                                     pred_sha=(f"s{w}{mid}{'x' if diverge or after else ''}" if sha else None),
                                     feasible=not diverge, feasible_reason="runtime" if diverge else None,
                                     score=-1.0 if diverge else 0.5))
                wins.append(_win("DenStream", "covtype", arm, seed, w, 0.5,
                                 lag_pred_sha=(None if w == 1 else f"L{w}{'x' if arm == 'frozen_prefix' and w >= 5 else ''}")))
            _write(tmp_path / "members" / f"DenStream__covtype__seed{seed}__{arm}.jsonl", rows)
    _write(tmp_path / "runs.jsonl", runs)
    _write(tmp_path / "windows.jsonl", wins)
    return tmp_path


def test_prefix_identity_certifies_a_shared_prefix_and_finds_the_first_divergent_window(tmp_path):
    out = _branch_dir(tmp_path)
    runs = F._ok_runs(out, protocol=False)
    t = F.prefix_table(F.load_members(out, workers=1), F._window_rows(out), runs).set_index("seed_key")
    assert t.loc[1, "sha_status"] == "logged" and bool(t.loc[1, "identical_through_freeze"])
    assert pd.isna(t.loc[1, "sha_first_divergent"]) and t.loc[1, "n_windows"] == 3  # windows after F not compared
    assert t.loc[2, "sha_first_divergent"] == 2 and not bool(t.loc[2, "identical_through_freeze"])
    assert t.loc[2, "readings_first_divergent"] == 2 and t.loc[2, "readings_cause"] == "runtime gate"
    # lagged predictions: identical through t0 + 1 = 4, first differ on t0 + 2 = 5
    sha = F.lag_sha_divergence(F._window_rows(out), runs)
    assert set(sha["first_divergent_window"]) == {5} and sha["identical_through_freeze_plus_1"].all()
    assert set(F.identical_prefix_pairs(F.prefix_table(F.load_members(out, workers=1), F._window_rows(out),
                                                       runs))["frozen_prefix"]) == {("DenStream", "covtype", 1)}


def test_a_tie_broken_differently_parts_branches_whose_readings_agree(tmp_path):
    out = _branch_dir(tmp_path)
    runs = F._ok_runs(out, protocol=False)
    wrows = F._window_rows(out)
    wrows.loc[(wrows["arm"] == "frozen_prefix") & (wrows["seed"] == 1) & (wrows["window"] == 3), "incumbent_id"] = 1
    t = F.prefix_table(F.load_members(out, workers=1), wrows, runs).set_index("seed_key")
    assert pd.isna(t.loc[1, "readings_first_divergent"]) and t.loc[1, "first_divergent"] == 3
    assert t.loc[1, "cause"] == F.TIE_CAUSE and not bool(t.loc[1, "identical_through_freeze"])
    assert t.loc[2, "first_divergent"] == 2 and t.loc[2, "cause"] == "runtime gate"
    assert "frozen_prefix" not in F.identical_prefix_pairs(t.reset_index())


def test_prefix_identity_without_pred_sha_reports_not_logged(tmp_path):
    out = _branch_dir(tmp_path, sha=False)
    F.cmd_prefix_identity(out, workers=1)
    md = (out / "report" / "followup" / "prefix-identity" / "prefix-identity.md").read_text()
    assert "**not logged**: no pair has a `pred_sha` on every member row through F that holds a prediction" in md
    assert "no member log" not in md and "Nothing was compared" not in md
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert set(t["sha_status"]) == {"not logged"}
    assert F.lag_sha_divergence(pd.DataFrame({"job": [], "window": []}), F._ok_runs(out)).empty


# --- E7: survivors ---------------------------------------------------------------------------------------

def test_survivors_sort_every_eligible_member_and_find_a_lost_best(tmp_path):
    a = ("DenStream", "covtype", "confstream", 1)
    rows = [
        # window 1: active 0, 1, 2 and challenger 3; 2 has the best ARI and is replaced by 3 after window 1
        _mem(*a, 1, 0, ari=0.5), _mem(*a, 1, 1, ari=0.8), _mem(*a, 1, 2, ari=0.9),
        _mem(*a, 1, 3, ari=0.4, is_test=True, born_window=0),
        # window 2: 1 raised (no ARI), challenger 4 is rejected after it
        _mem(*a, 2, 0, ari=0.6), _mem(*a, 2, 1, ari=None, error="boom", feasible=False, feasible_reason="error"),
        _mem(*a, 2, 3, ari=0.7), _mem(*a, 2, 4, ari=0.3, is_test=True, born_window=1),
        # window 3: one true class, no ARI for anyone
        *[_mem(*a, 3, mid, ari=None, n_true_classes=1) for mid in (0, 1, 3)],
    ]
    _write(tmp_path / "members" / "DenStream__covtype__seed1__confstream.jsonl", rows)
    runs = pd.DataFrame([_run(*a, tail_from=2)])
    wrows = pd.DataFrame({"job": "DenStream|covtype|1|confstream|None", "window": [1, 2, 3], "incumbent_id": [0, 0, 0]})
    e, wins = F.survivor_rows(F.load_members(tmp_path, workers=1), runs, wrows)
    cat = e.set_index(["window", "member_id"])["category"].to_dict()
    assert cat == {(1, 0): "reading", (1, 1): "error_next", (1, 2): "replaced", (1, 3): "reading",
                   (2, 0): "single_class_next", (2, 3): "single_class_next", (2, 4): "challenger_not_admitted"}
    assert F.CATEGORIES["replaced"] == "decision after t" and F.CATEGORIES["error_next"] == "on t+1"
    w = wins.set_index("window")
    assert bool(w.loc[1, "best_lost"]) and w.loc[1, "best_gap"] == pytest.approx(0.1)
    assert bool(w.loc[1, "dropped"])  # the pool's best (member 1) has no ARI on window 2
    assert bool(w.loc[2, "dropped"])  # single-class window 3
    s = F.survivor_summary(e, wins)
    row = s[(s["region"] == "all") & (s["level"] == "group") & (s["unit"] == "real")].iloc[0]
    assert row["share_replaced"] == pytest.approx(1 / 7) and row["share_decided_after_t"] == pytest.approx(2 / 7)


def test_survivors_without_member_logs_say_so(tmp_path):
    _write(tmp_path / "runs.jsonl", [_run("DenStream", "covtype", "confstream", 1)])
    F.cmd_survivors(tmp_path, workers=1)
    assert "No member log" in (tmp_path / "report" / "followup" / "survivors" / "survivors.md").read_text()


# --- E7: lagged validity -----------------------------------------------------------------------------------

def test_group_spearman_matches_scipy_and_applies_its_gates():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": np.repeat([1, 2, 3, 4], 6), "x": rng.integers(0, 4, 24).astype(float),
                       "y": rng.random(24)})
    df.loc[df["g"] == 3, "y"] = 0.5  # constant: undefined
    df.loc[df["g"] == 4, "y"] = np.linspace(0.5, 0.52, 6)  # spread 0.02 < 0.05: undefined
    out = F.group_spearman(df, ["g"], "x", "y", min_spread=0.05).set_index("g")
    for g in (1, 2):
        sub = df[df["g"] == g]
        assert out.loc[g, "rho"] == pytest.approx(spearmanr(sub["x"], sub["y"]).statistic)
    assert pd.isna(out.loc[3, "rho"]) and pd.isna(out.loc[4, "rho"])
    two = F.group_spearman(df[df["g"] == 1].head(2), ["g"], "x", "y")
    assert not two["defined"].any()


def test_window_rhos_read_lagged_and_same_window_correlations_on_the_same_members():
    rows = []
    for mid, (score, ari, nxt) in enumerate([(0.1, 0.9, 0.1), (0.2, 0.5, 0.4), (0.3, 0.2, 0.8)]):
        rows.append({"job": "j", "algo": "DenStream", "fold": "covtype", "seed": 1, "arm": "confstream",
                     "window": 21, "member_id": mid, "score": score, "ari_win": ari, "next_ari": nxt, "tail": True})
    r = F.window_rhos(pd.DataFrame(rows)).iloc[0]
    assert r["rho_lag"] == pytest.approx(1.0) and r["rho_same"] == pytest.approx(-1.0)
    assert r["rho_diff_paired"] == pytest.approx(2.0)


def test_period_labels_mark_the_pairs_across_a_boundary():
    bounds = [(33333, 33, True), (66666, 66, True)]
    assert F.period_label(10, bounds) == "segment 0"
    assert F.period_label(32, bounds) == "across drift 1"
    assert F.period_label(33, bounds) == "across drift 1"  # its window holds the change inside it
    assert F.period_label(34, bounds) == "segment 1"
    assert F.period_label(70, bounds) == "segment 2"
    exact = [(50000, 50, False)]
    assert F.period_label(49, exact) == "across drift 1" and F.period_label(50, exact) == "segment 1"


def test_unit_bootstrap_averages_cells_within_units_then_units():
    cells = pd.DataFrame({"algo": "A", "fold": ["covtype", "insects_abrupt_balanced", "insects_gradual_balanced"],
                          "value": [0.2, 0.4, 0.6]})
    fold = F.unit_bootstrap(cells, unit="fold", n_boot=50).set_index(["group", "algo"])
    block = F.unit_bootstrap(cells, unit="block", n_boot=50).set_index(["group", "algo"])
    assert fold.loc[("real", "pooled"), "point"] == pytest.approx(0.4)
    assert block.loc[("real", "pooled"), "point"] == pytest.approx((0.2 + 0.5) / 2)
    assert block.loc[("real", "pooled"), "n_units"] == 2
    assert pd.isna(block.loc[("param_drift", "pooled"), "point"])


# --- E8: recovery ------------------------------------------------------------------------------------------

def test_recovery_delay_and_censoring():
    lag = {10: 0.2, 11: 0.5, 12: 0.8, 13: 0.8, 14: 0.8, 15: 0.3}
    assert F._recovery(lag, 10, 20, 0.8) == 2
    assert F._recovery(lag, 10, 14, 0.8) is None  # needs windows 12-14 < next boundary 14: censored
    assert F._recovery(lag, 10, 20, None) is None
    ev = F.recovery_events(pd.DataFrame([
        {"algo": "A", "fold": "k_drift", "arm": "confstream", "boundary": 1, "tw": 1, "straddles": True, "level": 0.5,
         "pre": 0.4, "shortfall": 0.0, "rec_static": d, "rec_pre": 0} for d in (1, None, None)]))
    assert bool(ev["censored_static"].iat[0]) and ev["n_recovered_static"].iat[0] == 1
    assert ev["delays_static"].iat[0] == "1,censored,censored" and not bool(ev["censored_pre"].iat[0])


def test_recovery_rows_drop_the_straddling_window_from_every_reading():
    win = pd.DataFrame([{"algo": "DenStream", "fold": "k_drift", "arm": "confstream", "seed": 1, "window": w,
                         "lag_ari_win": v} for w, v in zip(range(1, 9), [0.9, 0.9, 0.95, 0.9, 0.9, 0.9, 0.9, 0.9])])
    sweep = pd.DataFrame([{"algo": "DenStream", "fold": "k_drift", "seed": 1, "config_id": c, "window": w,
                           "lag_ari_win": v} for c, vals in ((0, [0.5] * 8), (1, [0.9, 0.9, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9]))
                          for w, v in zip(range(1, 9), vals)])
    bounds = {"k_drift": [(3500, 3, True)]}
    kept = F.recovery_rows(win, sweep, bounds).iloc[0]
    dropped = F.recovery_rows(win, sweep, bounds, drop_straddling=True).iloc[0]
    assert kept["level"] == pytest.approx(np.mean([0.0, 0.9, 0.9, 0.9, 0.9, 0.9]))
    assert dropped["level"] == pytest.approx(0.9)
    assert kept["rec_static"] == 0 and dropped["rec_static"] == 1
    assert dropped["n_segment_windows"] == kept["n_segment_windows"] - 1


def test_recovery_check_parses_the_printed_sections():
    text = "\n".join([
        "======== hồi phục: trong 0,05 của mức best static từng đoạn, 3 cửa sổ liền (seed trung vị) ========",
        "          arm  sự_kiện  không_hồi_phục  trung_vị  lớn_nhất",
        "   confstream       56               0       1.0       9.0",
        "======== hồi phục: trong 0,05 của ARI trước drift của chính chế độ đó ========",
        "          arm  sự_kiện  không_hồi_phục  trung_vị  lớn_nhất",
        "   confstream       56               2       1.0      12.0",
        "======== ARI trung bình của đoạn trừ mức best static của đoạn ========",
        "fold           density_drift  k_drift",
        "arm",
        "confstream             0.035    0.125",
    ])
    summ = {"static": pd.DataFrame([{"arm": "confstream", "events": 56, "censored": 0, "median_delay": 1.0,
                                     "max_delay": 9.0}]),
            "pre": pd.DataFrame([{"arm": "confstream", "events": 56, "censored": 3, "median_delay": 1.0,
                                  "max_delay": 12.0}])}
    short = pd.DataFrame({"density_drift": [0.0351], "k_drift": [0.2]}, index=["confstream"])
    chk = F.recovery_check(text, summ, short)
    assert len(chk) == 10
    bad = set(chk.loc[~chk["match"], "item"])
    assert bad == {"confstream censored", "confstream k_drift"}


# --- E6: equivalence ------------------------------------------------------------------------------------------

def test_tost_verdicts():
    assert F.tost_verdict(-0.01, 0.03, 0.05) == "equivalent"
    assert F.tost_verdict(0.06, 0.2, 0.05) == "different beyond the margin"
    assert F.tost_verdict(0.01, 0.07, 0.05) == "not shown equivalent"
    assert F.tost_verdict(np.nan, 0.1, 0.05) == "undefined"


def test_equivalence_uses_a_90_interval_inside_the_95_one_and_restores_robustness():
    rng = np.random.default_rng(1)
    rows = []
    for algo in ("A", "B"):
        for fold in ("covtype", "kdd99", "shuttle", "k_drift"):
            for s in (1, 2, 3):
                base = rng.random()
                rows += [{"algo": algo, "fold": fold, "arm": "frozen_prefix", "seed": s, "value": base},
                         {"algo": algo, "fold": fold, "arm": "confstream", "seed": s, "value": base + 0.01 * rng.random()},
                         {"algo": algo, "fold": fold, "arm": "default", "seed": s, "value": base - 0.5}]
    eq = F.equivalence_table(pd.DataFrame(rows), margin=0.05, n_boot=200)
    assert R.CI == (2.5, 97.5)
    p = eq[(eq["algo"] == "pooled") & (eq["group"] == "real")].set_index(["contrast", "unit"])
    assert p.loc[("confstream - frozen_prefix", "fold"), "verdict"] == "equivalent"
    assert p.loc[("confstream - default", "fold"), "verdict"] == "different beyond the margin"
    assert (p["low90"] >= p["low95"] - 1e-12).all() and (p["high90"] <= p["high95"] + 1e-12).all()


def test_the_noise_band_and_equivalence_are_different_readings():
    seeds = pd.DataFrame([
        *[{"algo": "A", "fold": "covtype", "arm": "confstream", "seed": s, "value": v} for s, v in zip((1, 2, 3), (0.3, 0.5, 0.7))],
        *[{"algo": "A", "fold": "covtype", "arm": "frozen_prefix", "seed": s, "value": 0.4} for s in (1, 2, 3)],
        *[{"algo": "A", "fold": "kdd99", "arm": "confstream", "seed": s, "value": v} for s, v in zip((1, 2, 3), (0.51, 0.52, 0.53))],
        *[{"algo": "A", "fold": "kdd99", "arm": "frozen_prefix", "seed": s, "value": 0.5} for s in (1, 2, 3)],
    ])
    summary = seeds.groupby(["algo", "fold", "arm"])["value"].agg(["mean", "std"]).reset_index().rename(
        columns={"mean": TAIL, "std": "lag_ari_win_tail_sd"})
    summary.loc[summary["arm"] == "frozen_prefix", "lag_ari_win_tail_sd"] = 0.0
    p = F.pair_equivalence(summary, seeds, margin=0.05).set_index("fold")
    assert bool(p.loc["covtype", "within_band"]) and p.loc["covtype", "equivalent"] == False  # noqa: E712
    assert not bool(p.loc["kdd99", "within_band"]) and p.loc["kdd99", "equivalent"] == True  # noqa: E712
    assert p.loc["kdd99", "low90"] > 0  # the gap is real and small


def test_a_pair_reads_the_standard_error_of_its_paired_differences_and_keeps_the_band_beside_it():
    seeds = pd.DataFrame([
        *[{"algo": "A", "fold": "covtype", "arm": "confstream", "seed": s, "value": v} for s, v in zip((1, 2, 3), (0.3, 0.5, 0.7))],
        *[{"algo": "A", "fold": "covtype", "arm": "frozen_prefix", "seed": s, "value": 0.4} for s in (1, 2, 3)],
        *[{"algo": "A", "fold": "kdd99", "arm": "confstream", "seed": s, "value": v} for s, v in zip((1, 2, 3), (0.51, 0.52, 0.53))],
        *[{"algo": "A", "fold": "kdd99", "arm": "frozen_prefix", "seed": s, "value": 0.5} for s in (1, 2, 3)],
        {"algo": "A", "fold": "shuttle", "arm": "confstream", "seed": 1, "value": 0.9},
        {"algo": "A", "fold": "shuttle", "arm": "frozen_prefix", "seed": 1, "value": 0.1},
    ])
    summary = seeds.groupby(["algo", "fold", "arm"])["value"].agg(["mean", "std"]).reset_index().rename(
        columns={"mean": TAIL, "std": "lag_ari_win_tail_sd"})
    summary["lag_ari_win_tail_sd"] = summary["lag_ari_win_tail_sd"].fillna(0.0)
    p = F.pair_equivalence(summary, seeds, margin=0.05, level=0.90).set_index("fold")
    assert p.loc["covtype", "se"] == pytest.approx(0.2 / 3 ** 0.5) and p.loc["covtype", "verdict"] == "undecided"
    assert p.loc["kdd99", "se"] == pytest.approx(0.01 / 3 ** 0.5) and p.loc["kdd99", "verdict"] == "above"
    assert p.loc["kdd99", "n_replicates"] == 3 and p.loc["kdd99", "replicate_status"] == "ok"
    assert p.loc["shuttle", "verdict"] == "no replicate" and np.isnan(p.loc["shuttle", "se"])
    assert {"band", "within_band"} <= set(p.columns)


# --- E10: figure ----------------------------------------------------------------------------------------------

def test_at_the_floor_the_absolute_margin_calls_equivalent_what_the_block_scale_does_not():
    """Two algorithms on three low-scoring sources: every gap is 0.02, inside 0.05, and yet it is the whole
    distance between a uniform pick and the best algorithm of the block."""
    rows = []
    for fold in ("covtype", "electricity", "kdd99"):
        for algo, online, frozen in (("A", 0.060, 0.040), ("B", 0.020, 0.000)):
            for s, jitter in zip((1, 2, 3), (-0.001, 0.0, 0.001)):
                rows += [{"algo": algo, "fold": fold, "arm": "confstream", "seed": s, "value": online + jitter},
                         {"algo": algo, "fold": fold, "arm": "frozen_prefix", "seed": s, "value": frozen},
                         {"algo": algo, "fold": fold, "arm": "default", "seed": s, "value": frozen}]
    seeds = pd.DataFrame(rows)
    scales = AS.block_scales(F.cell_values(seeds, "confstream"))
    assert scales.set_index("block").loc["covtype", ["q_best", "q_random", "denominator"]].tolist() == pytest.approx(
        [0.06, 0.04, 0.02])

    def pooled(table):
        return table[(table["algo"] == "pooled") & (table["group"] == "real") & (table["unit"] == "block")
                     & (table["contrast"] == "confstream - frozen_prefix")].iloc[0]

    absolute = pooled(F.equivalence_table(seeds, margin=0.05, n_boot=200))
    relative = pooled(F.equivalence_table(AS.normalised(seeds, scales), margin=0.25, n_boot=200))
    assert absolute["point"] == pytest.approx(0.02) and absolute["verdict"] == "equivalent"
    assert relative["point"] == pytest.approx(1.0) and relative["verdict"] == "different beyond the margin"


def _declared_dir(tmp_path, body):
    """An out dir whose campaign names a declared file holding ``body`` beside an empty family list."""
    from conf_pipeline import declared as D

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [], **body}), encoding="utf-8")
    out = tmp_path / "full_v2"
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    return out, path


def test_equivalence_refuses_a_margin_the_dirs_declared_analysis_does_not_state(tmp_path):
    out, path = _declared_dir(tmp_path, {"equivalence": {"absolute": 0.05, "relative": 0.25,
                                                        "scale_arm": "confstream", "min_denominator": 0.02}})
    with pytest.raises(SystemExit, match="equivalence.relative = 0.5"):
        F.main(["equivalence", "--out-dir", str(out), "--declared", str(path), "--relative-margin", "0.5"])
    assert not (out / "report").exists()


def test_the_equivalence_command_writes_the_block_scale_reading_and_an_exploratory_one_apart(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    F.main(["equivalence", "--out-dir", str(out), "--n-boot", "50", "--min-denominator", "0"])
    rep = out / "report" / "followup" / "equivalence"
    scales = pd.read_csv(rep / "scales.csv")
    assert "real" in set(scales["group"]) and (scales["status"] == "ok").all()
    assert set(pd.read_csv(rep / "equivalence_normalised.csv")["margin"]) == {F.RELATIVE_MARGIN}
    assert set(pd.read_csv(rep / "equivalence.csv")["margin"]) == {F.MARGIN}
    pairs = pd.read_csv(rep / "pairs.csv")
    assert {"gap_normalised", "low90_normalised", "high90_normalised", "equivalent_normalised"} <= set(pairs.columns)
    assert "on the scale of each source block" in (rep / "equivalence.md").read_text(encoding="utf-8")
    F.main(["equivalence", "--out-dir", str(out), "--n-boot", "50", "--relative-margin", "0.5", "--exploratory"])
    assert (rep / "equivalence_normalised_exploratory.csv").exists() and (rep / "equivalence_exploratory.md").exists()
    assert set(pd.read_csv(rep / "equivalence_normalised_exploratory.csv")["margin"]) == {0.5}
    assert set(pd.read_csv(rep / "equivalence_normalised.csv")["margin"]) == {F.RELATIVE_MARGIN}   # not written over


def test_the_scale_says_how_much_its_denominator_moves_with_the_seeds_of_the_scale_arm():
    rows = []
    for s, values in zip((1, 2, 3), ((0.6, 0.4, 0.2), (0.7, 0.4, 0.1), (0.5, 0.4, 0.3))):
        rows += [{"algo": a, "fold": "covtype", "arm": "confstream", "seed": s, "value": v} for a, v in zip("ABC", values)]
        rows += [{"algo": a, "fold": "covtype", "arm": "frozen_prefix", "seed": s, "value": 0.9 * (s == 1)} for a in "ABC"]
    rows += [{"algo": "A", "fold": "kdd99", "arm": "confstream", "seed": 1, "value": 0.5},
             {"algo": "B", "fold": "kdd99", "arm": "confstream", "seed": 1, "value": 0.3}]
    seeds = pd.DataFrame(rows)
    scales = AS.block_scales(F.cell_values(seeds, "confstream"))
    with_errors = F.denominator_errors(seeds, "confstream", scales)
    assert list(with_errors.columns) == [*AS.SCALE_COLS, *F.SCALE_ERROR_COLS]
    s = with_errors.set_index("block")
    assert s.loc["covtype", "denominator"] == pytest.approx(0.2) and s.loc["covtype", "n_scale_replicates"] == 3
    assert s.loc["covtype", "denominator_se"] == pytest.approx(0.1 / 3 ** 0.5)       # dens 0.2, 0.3, 0.1
    assert s.loc["covtype", "denominator_over_se"] == pytest.approx(2 * 3 ** 0.5)
    assert s.loc["kdd99", "n_scale_replicates"] == 1
    assert np.isnan(s.loc["kdd99", "denominator_se"]) and np.isnan(s.loc["kdd99", "denominator_over_se"])


def test_the_scale_arm_is_one_the_reading_keeps_and_has_runs_in_the_dir(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "confstream"))
    with pytest.raises(SystemExit):                                   # run_seeds keeps robustness.ARMS only
        F.main(["equivalence", "--out-dir", str(out), "--scale-arm", "scaled_default"])
    with pytest.raises(SystemExit, match="'frozen_prefix' has no ok run"):
        F.main(["equivalence", "--out-dir", str(out), "--scale-arm", "frozen_prefix", "--n-boot", "10"])
    assert not (out / "report" / "followup" / "equivalence" / "scales.csv").exists()


def _declared_equivalence(tmp_path, level=0.95):
    from conf_pipeline import declared as D
    from tests._split_fixture import make_out_dir

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["equivalence.relative"], "families": [],
                                "equivalence": {"absolute": 0.05, "relative": 0.25, "scale_arm": "confstream",
                                                "min_denominator": 0.02},
                                "replicates": {"level": level}}), encoding="utf-8")
    out = make_out_dir(tmp_path / "full_v2", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    return out, path


def test_the_equivalence_reading_opens_by_saying_whether_it_was_declared_or_exploratory(tmp_path):
    from conf_pipeline import declared as D

    out, path = _declared_equivalence(tmp_path)
    F.main(["equivalence", "--out-dir", str(out), "--declared", str(path), "--n-boot", "20"])
    rep = out / "report" / "followup" / "equivalence"
    md = (rep / "equivalence.md").read_text(encoding="utf-8")
    lines = md.splitlines()
    assert lines[2].startswith("PLACEHOLDERS NOT DECIDED: equivalence.relative") and lines[3] == D.checked_line(path)
    assert "a placeholder" not in md and "level 0.95" in md
    assert "estimated from the same runs" in md and "biased upward" in md and "`denominator_se`" in md
    F.main(["equivalence", "--out-dir", str(out), "--declared", str(path), "--n-boot", "20", "--exploratory",
            "--relative-margin", "0.5"])
    ex = (rep / "equivalence_exploratory.md").read_text(encoding="utf-8").splitlines()
    assert ex[2].startswith("EXPLORATORY") and ex[3].startswith("PLACEHOLDERS NOT DECIDED")
    assert not any(line.startswith("DECLARED") for line in ex)


def test_the_equivalence_reading_takes_its_level_and_checks_it_against_the_declared_one(tmp_path, monkeypatch):
    from conf_pipeline import declared as D
    from tests._split_fixture import make_out_dir

    out, path = _declared_equivalence(tmp_path)
    with pytest.raises(SystemExit, match="replicates.level = 0.9 was asked for"):
        F.main(["equivalence", "--out-dir", str(out), "--declared", str(path), "--level", "0.9"])
    old = make_out_dir(tmp_path / "old", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    with pytest.raises(SystemExit, match="names no declared analysis"):
        F.main(["equivalence", "--out-dir", str(old), "--declared", str(path)])
    assert not (old / "report").exists()
    seen = []
    real = F.pair_equivalence
    monkeypatch.setattr(F, "pair_equivalence", lambda *a, **k: seen.append(k.get("level")) or real(*a, **k))
    F.main(["equivalence", "--out-dir", str(old), "--n-boot", "10", "--level", "0.8"])     # read as it always was
    md = (old / "report" / "followup" / "equivalence" / "equivalence.md").read_text(encoding="utf-8")
    assert set(seen) == {0.8} and "level 0.8" in md and md.splitlines()[2] == D.UNDECLARED


def test_the_block_scale_and_the_held_out_choice_read_the_campaigns_algorithms(tmp_path):
    """A v2 dir runs HPStreamStableLabels and no HPStream: the scale of a block is over the same algorithms as
    the LOBO candidates (every algorithm but the implementation variants)."""
    from conf_pipeline import selection as S
    from tests._split_fixture import make_out_dir

    algos = ("DenStream", "HPStreamStableLabels", "RepStream", "SOStream", "DenStreamPatchedFast")
    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"), algos=algos)
    F.main(["equivalence", "--out-dir", str(out), "--n-boot", "20", "--min-denominator", "0"])
    scales = pd.read_csv(out / "report" / "followup" / "equivalence" / "scales.csv")
    S.write_lobo(out, plan_from_runs=True)
    norm = pd.read_csv(out / "report" / "lobo" / "lobo_normalised.csv")
    real = scales[scales["group"] == "real"]
    assert len(real) and set(real["n_algorithms"]) == {4} == set(norm["n_candidates"])
    assert set(real["algorithms"]) == {"DenStream;HPStream;RepStream;SOStream"}  # a report file prints HPStream for the label variant that stands for it (_common.shown_names)
    md = (out / "report" / "followup" / "equivalence" / "equivalence.md").read_text(encoding="utf-8")
    assert "the campaign's algorithms" in md and "`algorithms`" in md
    assert "the campaign's algorithms" in (out / "report" / "lobo" / "lobo.md").read_text()


def test_figure_regenerates_the_dat_files_and_compares_them(tmp_path):
    wins = []
    for fold in F.FIGURE_FOLDS:
        for algo, bias in (("DenStream", 0.0), ("BIRCH", 0.2), ("DenStreamPatchedFast", 0.9)):
            for arm, a in zip(F.FIGURE_ARMS, (0.1, 0.5, 0.4, 0.6)):
                for seed in (1, 2):
                    wins += [_win(algo, fold, arm, seed, w, a + bias + 0.01 * w + 0.001 * seed) for w in range(1, 6)]
    _write(tmp_path / "windows.jsonl", wins)
    pub = tmp_path / "paper"
    pub.mkdir()
    from conf_pipeline import report

    curves = report.curves(tmp_path)
    for fold in F.FIGURE_FOLDS:
        F.write_dat(F.figure_data(curves, fold), pub / f"f3_{fold}.dat")
    expected = 0.5 + 0.1 + 0.01 * 2 + 0.0015  # confstream on window 2: mean of the two protocol algos and seeds
    assert F.figure_data(curves, "k_drift").loc[2, "confstream"] == pytest.approx(expected)
    text = (pub / "f3_k_drift.dat").read_text().replace("0.6215", "0.7215")
    (pub / "f3_k_drift.dat").write_text(text)
    F.cmd_figure(tmp_path, pub)
    cmp = pd.read_csv(tmp_path / "report" / "followup" / "figure" / "comparison.csv")
    k = cmp[(cmp["file"] == "f3_k_drift.dat") & (cmp["column"] == "confstream")].iloc[0]
    s = cmp[(cmp["file"] == "f3_scale_drift.dat") & cmp["column"].isin(F.FIGURE_ARMS)]
    assert k["max_abs_diff"] == pytest.approx(0.1, abs=1e-4)
    assert (s["max_abs_diff"] <= 5e-5).all()
    assert (tmp_path / "report" / "followup" / "figure" / "f3_k_drift.dat").exists()
    assert (pub / "f3_k_drift.dat").read_text() == text  # the published file is never overwritten


def _figure_dir(root, bias):
    """Run and window rows of every algorithm of ``bias`` (algo -> shift of its ARI) on the figure's folds."""
    runs, wins = [], []
    for fold in F.FIGURE_FOLDS:
        for algo, b in bias.items():
            for arm, a in zip(F.FIGURE_ARMS, (0.1, 0.5, 0.4, 0.6)):
                for seed in (1, 2):
                    runs.append(_run(algo, fold, arm, seed))
                    wins += [_win(algo, fold, arm, seed, w, a + b + 0.01 * w) for w in range(1, 6)]
    _write(root / "runs.jsonl", runs)
    _write(root / "windows.jsonl", wins)
    (root / "paper").mkdir()
    return root


def _figure_curve(out):
    F.main(["figure", "--out-dir", str(out), "--published-dir", str(out / "paper")])
    rep = out / "report" / "followup" / "figure"
    dat = pd.read_csv(rep / "f3_k_drift.dat", sep=r"\s+").set_index("window")
    return dat.loc[2, "confstream"], (rep / "figure.md").read_text(encoding="utf-8")


def test_the_figure_averages_the_label_variant_where_its_reference_never_ran(tmp_path):
    """A v2 dir runs HPStreamStableLabels and no HPStream: Figure 1 is the mean over the four ranked algorithms,
    the variant among them, and the implementation variant stays out."""
    bias = {"DenStream": 0.0, "RepStream": 0.1, "SOStream": 0.2, "HPStreamStableLabels": 0.4,
            "DenStreamPatchedFast": 0.9}
    value, md = _figure_curve(_figure_dir(tmp_path / "v2", bias))
    assert value == pytest.approx(0.5 + 0.02 + (0.0 + 0.1 + 0.2 + 0.4) / 4, abs=1e-4)
    assert value != pytest.approx(0.5 + 0.02 + (0.0 + 0.1 + 0.2) / 3, abs=1e-3)          # not without the variant
    assert value != pytest.approx(0.5 + 0.02 + sum(bias.values()) / 5, abs=1e-3)        # nor with the fast DenStream
    assert "the mean over the 4 of the eight protocol algorithms that this dir holds " \
           "(DenStream, HPStream, RepStream, SOStream) of each arm" in md          # in the protocol's order
    assert "DenStreamPatchedFast" not in md


def test_the_figure_averages_the_protocol_algorithms_where_the_reference_ran(tmp_path):
    """A dir holding HPStream beside its label variant reads as before: the mean over ``C.ALGOS``, and the
    sentence that names them is today's."""
    bias = {**{a: 0.01 * i for i, a in enumerate(C.ALGOS)}, "HPStreamStableLabels": 0.9}
    value, md = _figure_curve(_figure_dir(tmp_path / "both", bias))
    assert value == pytest.approx(0.5 + 0.02 + sum(0.01 * i for i in range(len(C.ALGOS))) / len(C.ALGOS), abs=1e-4)
    assert f"then per window the mean over the eight protocol algorithms ({', '.join(C.ALGOS)}) of each arm" in md


# --- E10: feasibility -------------------------------------------------------------------------------------------

def test_feasibility_replays_the_runtime_gate_and_its_counterfactual(tmp_path):
    a = ("DenStream", "covtype", "confstream", 1)
    rows = [
        _mem(*a, 1, 0, runtime_s=0.010, score=0.1, ari=0.1),  # fastest, and the poorest silhouette
        _mem(*a, 1, 1, runtime_s=0.020, score=0.6, ari=0.6),
        _mem(*a, 1, 2, runtime_s=0.500, score=-1.0, feasible=False, feasible_reason="runtime"),
        _mem(*a, 1, 3, runtime_s=0.400, score=-1.0, feasible=False, feasible_reason="runtime"),
        _mem(*a, 1, 4, runtime_s=0.001, score=-1.0, silhouette_defined=False),  # no partition: not the reference
        _mem(*a, 1, 5, runtime_s=0.0, score=-1.0, feasible=False, feasible_reason="error", error="boom"),
        _mem(*a, 1, 6, runtime_s=0.030, score=0.5, ari=0.5),
    ]
    _write(tmp_path / "members" / "DenStream__covtype__seed1__confstream.jsonl", rows)
    runs = pd.DataFrame([_run(*a)])
    m = F.replay_feasibility(F.load_members(tmp_path, workers=1), runs)
    assert (m["replayed"] == m["logged"]).all()
    assert set(m.loc[m["flips"], "member_id"]) == {2, 3}  # without member 0 the cap is 30 x 0.02 = 0.6
    w = F.window_feasibility(m).iloc[0]
    assert w["n_flips"] == 2 and bool(w["fastest_below_median_sil"])
    s = F.feasibility_summary(m, F.window_feasibility(m)).iloc[0]
    assert s["replay_agreement"] == 1.0 and s["flipped_over_shed"] == 1.0


def test_feasibility_without_member_logs_says_so(tmp_path):
    _write(tmp_path / "runs.jsonl", [_run("DenStream", "covtype", "confstream", 1)])
    F.cmd_feasibility(tmp_path, workers=1)
    assert "No member log" in (tmp_path / "report" / "followup" / "feasibility" / "feasibility.md").read_text()


# --- E9: substitute -----------------------------------------------------------------------------------------------

def test_substitute_reads_the_patched_variant_in_its_reference_place(tmp_path):
    table = {  # fold -> arm -> algo -> tail ARI
        "covtype": {"default": {"DenStream": 0.5, "BIRCH": 0.4, "SOStream": 0.1, "DenStreamPatchedFast": 0.3},
                    "confstream": {"DenStream": 0.6, "BIRCH": 0.8, "SOStream": 0.2, "DenStreamPatchedFast": 0.6}},
        "k_drift": {"default": {"DenStream": 0.9, "BIRCH": 0.4, "SOStream": 0.1, "DenStreamPatchedFast": 0.9},
                    "confstream": {"DenStream": 0.9, "BIRCH": 0.5, "SOStream": 0.2, "DenStreamPatchedFast": 0.9}},
    }
    runs = []
    for fold, arms in table.items():
        for arm, algos in arms.items():
            for algo, v in algos.items():
                runs += [_run(algo, fold, arm, s, **{TAIL: v}) for s in (1, 2)]
                runs += [_run(algo, fold, "frozen_prefix", s, **{TAIL: v}) for s in (1, 2)] if arm == "confstream" else []
    _write(tmp_path / "runs.jsonl", runs)
    F.cmd_substitute(tmp_path)
    r = pd.read_csv(tmp_path / "report" / "followup" / "substitute" / "readings.csv").set_index("reading")
    pub, sub = r.index
    assert r.loc[pub, "regret_real_fw"] == pytest.approx(0.2)  # defaults pick DenStream, online's best is BIRCH
    assert r.loc[sub, "regret_real_fw"] == pytest.approx(0.0)  # the patched DenStream's default reads 0.3: BIRCH
    assert r.loc[sub, "regret_param_drift_fw"] == pytest.approx(0.0)
    md = (tmp_path / "report" / "followup" / "substitute" / "substitute.md").read_text()
    assert "1 of 2" in md


def test_substitute_without_the_variant_writes_the_reason(tmp_path):
    _write(tmp_path / "runs.jsonl", [_run("DenStream", "covtype", "default", 1, **{TAIL: 0.1})])
    F.cmd_substitute(tmp_path)
    assert "nothing to substitute" in (tmp_path / "report" / "followup" / "substitute" / "substitute.md").read_text()


# --- loading ------------------------------------------------------------------------------------------------------

def test_member_logs_read_the_same_in_parallel_and_in_one_process(tmp_path):
    for k in range(6):
        _write(tmp_path / "members" / f"DenStream__covtype__seed{k}__confstream.jsonl",
               [_mem("DenStream", "covtype", "confstream", k, w, 0) for w in (1, 2)])
    one = F.load_members(tmp_path, workers=1)
    two = F.load_members(tmp_path, workers=2)
    pd.testing.assert_frame_equal(one, two)
    assert len(one) == 12 and one["usable"].all() and one["has_partition"].all()
    assert F.load_members(tmp_path / "nowhere", workers=1).empty


def test_recovery_without_drift_points_says_so(tmp_path):
    _write(tmp_path / "runs.jsonl", [_run("DenStream", "covtype", "confstream", 1)])
    F.cmd_recovery(tmp_path, published=None)
    assert "no designed drift" in (tmp_path / "report" / "followup" / "recovery" / "recovery.md").read_text()


def test_the_older_followup_readings_keep_the_label_variant_on_a_dir_without_its_reference(tmp_path):
    from tests._split_fixture import make_out_dir

    algos = ("DenStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")
    v2 = make_out_dir(tmp_path / "v2", arms=("default", "scaled_default", "confstream", "frozen_prefix"), algos=algos)
    assert set(F._ok_runs(v2)["algo"]) == {"DenStream", "RepStream", "SOStream", "HPStreamStableLabels"}
    assert set(F._ok_runs(v2, protocol=False)["algo"]) == set(algos)
    both = make_out_dir(tmp_path / "both", arms=("default", "scaled_default", "confstream", "frozen_prefix"),
                        algos=("DenStream", "HPStream", "RepStream", "SOStream", "HPStreamStableLabels"))
    assert set(F._ok_runs(both)["algo"]) == {"DenStream", "HPStream", "RepStream", "SOStream"}
    F.cmd_equivalence(v2, n_boot=50, min_denominator=0.0)          # the function: its tables carry the class names
    rep = v2 / "report" / "followup" / "equivalence"
    per_algo = set(pd.read_csv(rep / "equivalence.csv")["algo"]) - {"pooled"}
    assert "HPStreamStableLabels" in per_algo and "DenStreamPatchedFast" not in per_algo
    scales = pd.read_csv(rep / "scales.csv")
    assert set(scales["n_algorithms"]) == {4}                    # the contrasts and the scale read the same four


def test_the_figure_names_the_eight_in_the_protocols_order_when_one_runs_under_its_label_variant(tmp_path):
    """The v2 layout: the eight algorithms of the protocol, HPStream under the class HPStreamStableLabels."""
    eight = [("HPStreamStableLabels" if a == "HPStream" else a) for a in C.ALGOS]
    out = _figure_dir(tmp_path / "v2", {a: 0.0 for a in eight})
    F.cmd_figure(out, out / "paper")                               # the function: the names are the classes'
    md = (out / "report" / "followup" / "figure" / "figure.md").read_text(encoding="utf-8")
    assert f"then per window the mean over the eight protocol algorithms ({', '.join(eight)}) of each arm" in md
    assert "of the eight protocol algorithms that this dir holds" not in md


def _arms_dir(root: Path, layout=None, part=None, unlogged=None, missing=None, errored=(), reread=None) -> Path:
    """DenStream on each stream of ``layout`` (default: k_drift under three arms, scale_drift under six, as
    e8_factorial's two groups run them) with two tuner seeds; every arm but default and confstream frozen after window
    3, every member log the same two members with the same predictions through window 3 (other ones after it in a
    frozen arm). ``part``, ``unlogged``, ``missing``: the (fold, seed, arm) of a run whose member 1 predicts otherwise
    on window 2, whose member log carries no ``pred_sha``, or which has no member log; ``errored``: (fold, seed, arm,
    window) on which member 1 of that run raised (no prediction, so no ``pred_sha``), as run.py logs it; ``reread``:
    the (fold, seed, arm) of a run whose member 1 holds other parameters on window 2 with the same ``pred_sha``."""
    three = ("default", "confstream", "frozen_prefix")
    layout = layout or {"k_drift": three, "scale_drift": (*three, "frozen_ensemble", "portfolio_renewal",
                                                          "random_after_prefix")}
    runs, wins = [], []
    for fold, arms in layout.items():
        for seed in (1, 2):
            for arm in arms:
                frozen, run = arm not in ("default", "confstream"), (fold, seed, arm)
                runs.append(_run("DenStream", fold, arm, seed, freeze_after_window=3 if frozen else None,
                                 frozen_at_window=3 if frozen else None, tail_from=5))
                wins += [_win("DenStream", fold, arm, seed, w, 0.5) for w in range(1, 7)]
                if arm == "default" or run == missing:
                    continue
                other = lambda w, mid: (run == part and (w, mid) == (2, 1)) or (frozen and w > 3)  # noqa: E731
                raised = lambda w, mid: mid == 1 and (*run, w) in errored  # noqa: E731
                sha = lambda w, mid: (None if run == unlogged or raised(w, mid)  # noqa: E731
                                      else f"s{w}{mid}{'x' if other(w, mid) else ''}")
                error = {"error": "ValueError: boom", "feasible": False, "feasible_reason": "error", "score": -1.0}
                _write(root / "members" / f"DenStream__{fold}__seed{seed}__{arm}.jsonl",
                       [_mem("DenStream", fold, arm, seed, w, mid, pred_sha=sha(w, mid),
                             **{**(error if raised(w, mid) else {}),
                                **({"params": {"x": 2.0}} if run == reread and (w, mid) == (2, 1) else {})})
                        for w in range(1, 7) for mid in (0, 1)])
    _write(root / "runs.jsonl", runs)
    _write(root / "windows.jsonl", wins)
    return root


def _strict(out: Path, capsys, strict: bool = True):
    """``prefix-identity`` through its command line: the exit code (0 when it returns) and the last line printed."""
    capsys.readouterr()
    try:
        F.main(["prefix-identity", "--out-dir", str(out), "--workers", "1", *(["--strict"] if strict else [])])
        code = 0
    except SystemExit as e:
        code = e.code
    lines = capsys.readouterr().out.splitlines()
    return code, lines[-1] if lines else ""


def test_prefix_identity_pairs_each_branch_from_the_arms_it_ran_and_strict_passes_when_every_pair_is_certified(
        tmp_path, capsys):
    from itertools import combinations

    out = _arms_dir(tmp_path)
    assert _strict(out, capsys) == (0, "prefix identity: 22 of 22 pairs identical through the freeze by pred_sha")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    pairs = lambda fold: sorted(zip(t.loc[t["fold"] == fold, "arm_a"], t.loc[t["fold"] == fold, "arm_b"]))  # noqa: E731
    # per branch, the online arm against every arm of that branch that froze, and those with each other; the
    # default arm in neither: one pair on the stream of three arms, 4 + 6 on the stream of six, per tuner seed
    assert pairs("k_drift") == [("confstream", "frozen_prefix")] * 2
    frozen = ["frozen_ensemble", "frozen_prefix", "portfolio_renewal", "random_after_prefix"]
    assert pairs("scale_drift") == sorted([*[("confstream", a) for a in frozen], *combinations(frozen, 2)] * 2)
    assert set(t["sha_status"]) == {"logged"} and t["identical_through_freeze"].all() and set(t["freeze"]) == {3}


def test_prefix_identity_strict_fails_after_writing_its_tables_when_a_pair_parts_before_the_freeze(tmp_path, capsys):
    out = _arms_dir(tmp_path, part=("scale_drift", 2, "portfolio_renewal"))
    rep = out / "report" / "followup" / "prefix-identity"
    assert _strict(out, capsys) == (1, "prefix identity: 18 of 22 pairs identical through the freeze by pred_sha; "
                                       "4 logged and not identical")
    t = pd.read_csv(rep / "prefix.csv")
    bad = t[t["identical_through_freeze"] != True]  # noqa: E712
    assert sorted(zip(bad["arm_a"], bad["arm_b"])) == [
        ("confstream", "portfolio_renewal"), ("frozen_ensemble", "portfolio_renewal"),
        ("frozen_prefix", "portfolio_renewal"), ("portfolio_renewal", "random_after_prefix")]
    assert set(bad["seed_key"]) == {2} and set(bad["sha_first_divergent"]) == {2}
    assert {p.name for p in rep.iterdir()} == {"prefix.csv", "summary.csv", "lag_pred_sha.csv", "prefix-identity.md"}
    # without --strict the same dir is read as it always was: exit 0
    assert _strict(out, capsys, strict=False)[0] == 0


def test_prefix_identity_strict_fails_when_two_branches_read_another_s_or_another_scaling(tmp_path, capsys):
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream", "frozen_prefix")})
    rows = list(C.read_jsonl(out / "runs.jsonl"))
    for r in rows:
        r.update(s_online=0.5, stream_scaling="none", prefix_scaling="standard",
                 prefix_scaling_stats={"fitted_on_samples": 1000, "fit_sha": "aaaaaaaaaaaaaaaa"})
    _write(out / "runs.jsonl", rows)
    assert _strict(out, capsys) == (0, "prefix identity: 2 of 2 pairs identical through the freeze by pred_sha")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert t["s_identical"].all() and t["scaling_identical"].all()
    frozen = next(i for i, r in enumerate(rows) if r["arm"] == "frozen_prefix" and r["seed"] == 1)
    rows[frozen]["s_online"] = 0.6
    _write(out / "runs.jsonl", rows)
    code, line = _strict(out, capsys)
    assert code == 1 and line.endswith("; 1 with another s")
    rows[frozen].update(s_online=0.5, prefix_scaling_stats={"fitted_on_samples": 1000, "fit_sha": "bbbbbbbbbbbbbbbb"})
    _write(out / "runs.jsonl", rows)
    code, line = _strict(out, capsys)
    assert code == 1 and line.endswith("; 1 with another scaling")


def test_a_pair_whose_runs_predate_the_scaling_hash_is_reported_unchecked_not_failed(tmp_path, capsys):
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream", "frozen_prefix")})
    rows = list(C.read_jsonl(out / "runs.jsonl"))
    for r in rows:
        r.update(s_online=0.5, prefix_scaling="standard", prefix_scaling_stats={"fitted_on_samples": 1000})
    _write(out / "runs.jsonl", rows)
    assert _strict(out, capsys)[0] == 0
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert t["s_identical"].all() and t["scaling_identical"].isna().all()
    md = (out / "report" / "followup" / "prefix-identity" / "prefix-identity.md").read_text(encoding="utf-8")
    assert "2 pairs could not be checked for one scaling" in md


def test_prefix_identity_strict_fails_on_a_pair_compared_by_its_readings_only_or_not_compared(tmp_path, capsys):
    out = _arms_dir(tmp_path / "a", unlogged=("k_drift", 1, "frozen_prefix"))
    assert _strict(out, capsys) == (1, "prefix identity: 21 of 22 pairs identical through the freeze by pred_sha; "
                                       "1 not logged (compared by the logged readings only)")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert t["readings_first_divergent"].isna().all()       # the readings agree: the weaker test alone would pass
    out = _arms_dir(tmp_path / "b", missing=("scale_drift", 1, "confstream"))
    assert _strict(out, capsys) == (1, "prefix identity: 18 of 22 pairs identical through the freeze by pred_sha; "
                                       "4 no member log (not compared)")
    assert _strict(out, capsys, strict=False)[0] == 0


def test_prefix_identity_strict_fails_when_nothing_was_compared(tmp_path, capsys):
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream")})        # no arm that froze
    assert _strict(out, capsys) == (1, "prefix identity: nothing was compared: no pair of branches")
    rep = out / "report" / "followup" / "prefix-identity"
    assert pd.read_csv(rep / "prefix.csv").empty
    md = (rep / "prefix-identity.md").read_text()
    assert "**Nothing was compared**: no branch holds a pair of arms to read" in md
    assert "**not logged**" not in md and "**no member log**" not in md
    assert _strict(out, capsys, strict=False)[0] == 0


def test_prefix_identity_reads_arms_that_froze_without_any_member_log_as_pairs_that_were_not_compared(tmp_path, capsys):
    out = _arms_dir(tmp_path)
    (out / "members").rename(out / "members.aside")
    assert _strict(out, capsys) == (1, "prefix identity: 0 of 22 pairs identical through the freeze by pred_sha; "
                                       "22 no member log (not compared)")
    rep = out / "report" / "followup" / "prefix-identity"
    t = pd.read_csv(rep / "prefix.csv")
    assert len(t) == 22 and set(t["sha_status"]) == {"no member log"}
    md = (rep / "prefix-identity.md").read_text()
    assert "**no member log**: no pair has the member logs of both its arms" in md
    assert "Nothing was compared" not in md and "**not logged**" not in md
    assert _strict(out, capsys, strict=False)[0] == 0


def test_prefix_identity_says_in_its_report_how_many_pairs_have_no_member_log_when_the_others_are_not_logged(
        tmp_path, capsys):
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream", "frozen_prefix")},
                    unlogged=("k_drift", 1, "frozen_prefix"), missing=("k_drift", 2, "frozen_prefix"))
    assert _strict(out, capsys) == (1, "prefix identity: 0 of 2 pairs identical through the freeze by pred_sha; "
                                       "1 no member log (not compared); "
                                       "1 not logged (compared by the logged readings only)")
    md = (out / "report" / "followup" / "prefix-identity" / "prefix-identity.md").read_text()
    assert "**not logged**: no pair has a `pred_sha` on every member row through F that holds a prediction" in md
    assert "1 of the 2 pairs lack the member log of an arm and were not compared." in md
    assert "Nothing was compared" not in md and "**no member log**" not in md


def test_prefix_identity_strict_exits_1_through_its_command_line(tmp_path):
    import os
    import subprocess
    import sys

    out = _arms_dir(tmp_path, part=("k_drift", 1, "frozen_prefix"))
    proc = subprocess.run([sys.executable, "-m", "conf_pipeline.followup", "prefix-identity", "--out-dir", str(out),
                           "--workers", "1", "--strict"], cwd=Path(F.__file__).resolve().parent.parent,
                          capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"})
    assert proc.returncode == 1, proc.stderr
    lines = proc.stdout.splitlines()
    assert lines[-1] == ("prefix identity: 21 of 22 pairs identical through the freeze by pred_sha; "
                         "1 logged and not identical")
    assert str(out / "report" / "followup" / "prefix-identity" / "prefix.csv") in lines[:-1]   # written before


def test_a_member_that_raised_matches_the_same_member_raising_in_the_other_branch_and_no_row_after_the_freeze_counts(
        tmp_path, capsys):
    # member 1 raised on window 2 in every tuned arm of one branch (before the freeze, on both sides of each pair),
    # and after the freeze in one frozen arm only
    every = ("confstream", "frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix")
    out = _arms_dir(tmp_path, errored=[*(("scale_drift", 1, arm, 2) for arm in every),
                                       ("k_drift", 2, "frozen_prefix", 5)])
    # and a member that predicted after the freeze without its hash
    path = out / "members" / "DenStream__scale_drift__seed2__frozen_ensemble.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    _write(path, [{**r, "pred_sha": None} if r["window"] == 6 else r for r in rows])
    assert _strict(out, capsys) == (0, "prefix identity: 22 of 22 pairs identical through the freeze by pred_sha")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert set(t["sha_status"]) == {"logged"} and t["identical_through_freeze"].all()
    assert t["readings_first_divergent"].isna().all() and set(t["sha_identical_windows"]) == {3}
    # the same table from the dir's whole member frame, the rows after the freeze in it, as post-freeze reads it
    whole = F.prefix_table(F.load_members(out, workers=1), F._window_rows(out), F._ok_runs(out, protocol=False))
    assert whole.to_csv(index=False) == (out / "report" / "followup" / "prefix-identity" / "prefix.csv").read_text()


def test_a_member_that_raised_before_the_freeze_in_one_branch_only_parts_the_pair(tmp_path, capsys):
    out = _arms_dir(tmp_path, errored=[("k_drift", 2, "frozen_prefix", 2)])
    assert _strict(out, capsys) == (1, "prefix identity: 21 of 22 pairs identical through the freeze by pred_sha; "
                                       "1 logged and not identical")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    bad = t[t["identical_through_freeze"] != True]  # noqa: E712
    assert list(zip(bad["fold"], bad["seed_key"], bad["arm_a"], bad["arm_b"])) == [
        ("k_drift", 2, "confstream", "frozen_prefix")]
    assert bad["sha_status"].tolist() == ["logged"] and bad["sha_first_divergent"].tolist() == [2]
    assert bad["readings_first_divergent"].tolist() == [2]


def test_prefix_identity_strict_fails_on_a_pair_whose_hashes_agree_but_whose_logged_readings_part(tmp_path, capsys):
    out = _arms_dir(tmp_path, reread=("k_drift", 1, "frozen_prefix"))      # member 1 holds other parameters on window 2
    assert _strict(out, capsys) == (1, "prefix identity: 22 of 22 pairs identical through the freeze by pred_sha; "
                                       "1 of them with logged readings that part before the freeze (not certified)")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    row = t[(t["fold"] == "k_drift") & (t["seed_key"] == 1)].iloc[0]
    assert bool(row["identical_through_freeze"]) and pd.isna(row["sha_first_divergent"])
    assert row["readings_first_divergent"] == 2 and row["readings_cause"] == "configuration"
    assert t["readings_first_divergent"].isna().sum() == 21
    md = (out / "report" / "followup" / "prefix-identity" / "prefix-identity.md").read_text()
    assert "21 of 22 pairs that logged `pred_sha` are certified to share their prefix" in md
    assert "1 more have identical `pred_sha` and incumbents but logged readings that part, and are not certified." in md
    assert _strict(out, capsys, strict=False)[0] == 0
    # the subset post-freeze reports apart is the certified pairs: that pair is not in it
    prefix = F.prefix_table(F.load_members(out, workers=1), F._window_rows(out), F._ok_runs(out, protocol=False))
    assert F.identical_prefix_pairs(prefix)["frozen_prefix"] == {("DenStream", "k_drift", 2),
                                                                 ("DenStream", "scale_drift", 1),
                                                                 ("DenStream", "scale_drift", 2)}


def test_a_branch_whose_members_all_raised_through_the_freeze_is_counted_apart_and_still_passes_strict(
        tmp_path, capsys):
    out = _arms_dir(tmp_path)
    for arm in ("confstream", "frozen_prefix"):
        path = out / "members" / f"DenStream__k_drift__seed1__{arm}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        error = {"pred_sha": None, "error": "ValueError: boom", "feasible": False, "feasible_reason": "error",
                 "score": -1.0}
        _write(path, [{**r, **error} if r["window"] <= 3 else r for r in rows])
    assert _strict(out, capsys) == (0, "prefix identity: 22 of 22 pairs identical through the freeze by pred_sha; "
                                       "1 of them with no prediction through the freeze (no hash compared)")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    none = (t["fold"] == "k_drift") & (t["seed_key"] == 1)
    assert t.loc[none, "sha_hashed_windows"].tolist() == [0] and set(t.loc[~none, "sha_hashed_windows"]) == {3}
    assert t["identical_through_freeze"].all() and t["readings_first_divergent"].isna().all()


def test_prefix_identity_reads_the_member_rows_through_the_freeze_of_the_arms_it_pairs_and_no_other(
        tmp_path, capsys, monkeypatch):
    six = ("default", "confstream", "frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix")
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream", "frozen_prefix", "frozen_prefix_matched"),
                                      "scale_drift": six}, part=("scale_drift", 2, "frozen_prefix"),
                    unlogged=("k_drift", 1, "frozen_prefix"), errored=[("scale_drift", 1, "frozen_ensemble", 2)])
    _write(out / "members" / "DenStream__k_drift__seed1__default.jsonl",
           [_mem("DenStream", "k_drift", "default", 1, w, 0, pred_sha=f"d{w}") for w in range(1, 7)])
    # one arm frozen a window later than the others of its branch: its pair with the online arm reads window 4
    later = lambda r: (r["fold"], r["seed"], r["arm"]) == ("scale_drift", 1, "random_after_prefix")  # noqa: E731
    runs = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    _write(out / "runs.jsonl",
           [{**r, "freeze_after_window": 4, "frozen_at_window": 4} if later(r) else r for r in runs])
    read, past, reader = [], [], F._read_member_file

    def spy(path, upto=None):
        frame = reader(path, upto)
        read.append((Path(path).stem, upto))
        past.append(int((frame["window"] > upto).sum()))        # the member rows it returned after the freeze
        return frame

    monkeypatch.setattr(F, "_read_member_file", spy)
    F.main(["prefix-identity", "--out-dir", str(out), "--workers", "1"])
    # the logs of the arms it pairs alone (neither default nor the budget-matched arm), once each, through the last
    # freeze window of their branch
    assert sorted({stem.split("__")[3] for stem, _ in read}) == sorted(six[1:]) and len(read) == len(set(read)) == 14
    assert {upto for stem, upto in read if "__scale_drift__seed1__" in stem} == {4}
    assert {upto for stem, upto in read if "__scale_drift__seed1__" not in stem} == {3}
    assert len(past) == 14 and not any(past)
    monkeypatch.setattr(F, "_read_member_file", reader)
    # and the table is the one the dir's whole member frame gives
    whole = F.prefix_table(F.load_members(out, workers=1), F._window_rows(out), F._ok_runs(out, protocol=False))
    assert (out / "report" / "followup" / "prefix-identity" / "prefix.csv").read_text() == whole.to_csv(index=False)
    assert set(whole["sha_status"]) == {"logged", "not logged"} and (whole["n_windows"] == 4).sum() == 1


def test_the_window_rows_read_with_their_keys_alone_are_those_of_the_whole_rows(tmp_path):
    from conf_pipeline import report

    rows = [_win("DenStream", "covtype", "confstream", 1, w, 0.5, pred_sha=f"p{w}",
                 lag_pred_sha=f"l{w}" if w > 1 else None) for w in (1, 2)]
    rows += [_win("DenStream", "covtype_raw", "frozen_prefix", 1, 1, 0.5),                   # a twin, no hash logged
             {**_win("DenStream", "covtype", "confstream_ari_oracle", 1, 1, 0.5), "pred_sha": "o"},  # diagnostic
             {k: v for k, v in _win("BIRCH", "covtype", "sweep", 1, 1, 0.5, config_id=7).items()
              if k != "incumbent_id"}]                                                  # a configuration, no incumbent
    _write(tmp_path / "windows.jsonl", rows)
    whole = report.load_windows(tmp_path, twins=True)
    keys = ("algo", "fold", "seed", "arm", "config_id", "window", "incumbent_id", "pred_sha", "never_logged")
    got = report.load_windows(tmp_path, twins=True, keys=keys)
    # the diagnostic arm left out, the twin kept; a key no row has is no column, as in the whole rows
    assert list(got.columns) == list(keys[:-1]) and len(got) == 4 and "never_logged" not in whole
    pd.testing.assert_frame_equal(got, whole[list(keys[:-1])])
    # what the follow-up readings join on: the frame of the whole rows, reduced
    cols = ["incumbent_id", "lag_member_id", "pred_sha", "lag_pred_sha"]
    old = whole[["algo", "fold", "seed", "arm", "window", *cols]].copy()
    old.insert(0, "job", F._jobkeys(whole))
    old["window"] = old["window"].astype(int)
    pd.testing.assert_frame_equal(F._window_rows(tmp_path), old)
