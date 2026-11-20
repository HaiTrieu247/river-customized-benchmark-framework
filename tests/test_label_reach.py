"""A5: how far the class labels of a window can be reached by batch clustering."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from conf_pipeline import label_reach as driver  # first: conf_pipeline puts river on sys.path
from conf_pipeline import _common as C
from conf_pipeline import robustness as R

LR = driver.LR


def _blobs(rng, centers, n_per, sd):
    xs, ys = [], []
    for label, c in enumerate(centers):
        pts = rng.normal(c, sd, size=(n_per, len(c)))
        xs += [{f"f{i}": float(v) for i, v in enumerate(p)} for p in pts]
        ys += [label] * n_per
    return xs, ys


def _by(rows):
    return {(r["method"], r["representation"]): r for r in rows}


def test_every_method_reaches_well_separated_blobs():
    xs, ys = _blobs(np.random.default_rng(0), [(0, 0), (10, 0), (0, 10)], 100, 0.5)
    rows = _by(LR.window_readings(xs, ys))
    assert set(rows) == {(m, r) for m in LR.METHODS for r in LR.REPRESENTATIONS}
    for key in [("kmeans", "raw"), ("ward", "raw"), ("dbscan", "raw")]:
        assert rows[key]["ari"] == pytest.approx(1.0, abs=0.01), key
    assert rows[("kmeans", "raw")]["n_true_classes"] == 3
    assert any(rows[("dbscan", "raw")]["eps"] == pytest.approx(v) for v in LR.EPS_GRID)
    assert rows[("kmeans", "raw")]["eps"] is None


def test_standardising_the_window_recovers_a_partition_hidden_by_one_wide_feature():
    rng = np.random.default_rng(1)
    xs, ys = _blobs(rng, [(0, 0), (10, 0), (0, 10)], 100, 0.5)
    for x in xs:
        x["wide"] = float(rng.normal(0, 1e4))
    rows = _by(LR.window_readings(xs, ys))
    assert rows[("kmeans", "raw")]["ari"] < 0.2
    assert rows[("kmeans", "standardised")]["ari"] > 0.9


def test_a_window_with_one_true_class_has_no_reading():
    xs, ys = _blobs(np.random.default_rng(2), [(0, 0), (5, 5)], 20, 0.5)
    assert LR.window_readings(xs, [0] * len(xs)) == []
    assert LR.window_readings(xs, [None] * (len(xs) - 1) + [1]) == []


def test_points_without_a_label_are_left_out():
    xs, ys = _blobs(np.random.default_rng(3), [(0, 0), (10, 10)], 50, 0.5)
    ys = [None if i % 10 == 0 else y for i, y in enumerate(ys)]
    rows = _by(LR.window_readings(xs, ys))
    assert rows[("kmeans", "raw")]["n_points"] == 90 and rows[("kmeans", "raw")]["ari"] == pytest.approx(1.0)


# --- driver ------------------------------------------------------------------------------------

def test_driver_writes_one_row_per_window_method_and_representation_then_resumes(tmp_path, monkeypatch):
    argv = ["label_reach", "--folds", "k_drift", "--n-samples", "3000", "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    driver.main()
    lines = [json.loads(line) for line in (tmp_path / "label_reach.jsonl").read_text().splitlines()]
    rows = [r for r in lines if r["kind"] == "reading"]
    assert {r["window"] for r in rows} == {0, 1, 2}
    assert len(rows) == 3 * len(LR.METHODS) * len(LR.REPRESENTATIONS)
    assert all(r["fold"] == "k_drift" and r["h"] == 1000 for r in rows)
    done = [r for r in lines if r["kind"] == "fold"]
    assert len(done) == 1 and done[0]["n_windows"] == 3 and done[0]["n_single_class"] == 0
    driver.main()  # the fold is on file: nothing is appended
    assert len((tmp_path / "label_reach.jsonl").read_text().splitlines()) == len(lines)
    assert not (tmp_path / "label_reach.jsonl.lock").exists()


def test_the_fold_row_records_the_code_that_wrote_it(tmp_path, monkeypatch):
    from conf_pipeline import manifest as M

    monkeypatch.setattr(M, "code_fingerprint", lambda: "c0de")
    driver.main(["--folds", "k_drift", "--n-samples", "3000", "--out-dir", str(tmp_path)])
    lines = [json.loads(line) for line in (tmp_path / "label_reach.jsonl").read_text().splitlines()]
    (fold,) = [r for r in lines if r["kind"] == "fold"]
    assert fold["code_sha256"] == "c0de"
    assert driver.fold_rows("k_drift", n_samples=1000)[-1]["code_sha256"] is None     # callable as before


def test_the_protocol_fields_of_a_fold_are_resolved_as_the_runs_resolve_them():
    got = driver.protocol_fields("covtype", h=500, n_samples=2000, min_samples=4, stream_scaling="protocol",
                                 scaling_window=None)
    assert got == {"fold": "covtype", "h": 500, "n_samples_cap": 2000, "min_samples": 4,
                   "stream_scaling": "rolling_standard", "scaling_window": 500}
    assert driver.protocol_fields("k_drift", stream_scaling="protocol", scaling_window=300)["scaling_window"] is None
    rows = driver.fold_rows("k_drift", n_samples=1000)
    assert {k: rows[-1][k] for k in got} == driver.protocol_fields("k_drift", n_samples=1000)


def test_the_driver_refuses_a_file_read_under_another_protocol_before_reading_anything(tmp_path):
    path = tmp_path / "label_reach.jsonl"
    text = json.dumps({"kind": "fold", **driver.protocol_fields("covtype"), "n_windows": 99, "n_single_class": 0}) + "\n"
    path.write_text(text)
    with pytest.raises(SystemExit, match="covtype: h is 1000 on file, 500 was asked for"):
        driver.main(["--folds", "covtype,k_drift", "--h", "500", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="covtype: stream_scaling is 'rolling_standard' on file, 'none' was asked for"):
        driver.main(["--folds", "covtype", "--stream-scaling", "none", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="n_samples_cap is 100000 on file, 3000 was asked for"):
        driver.main(["--folds", "covtype", "--n-samples", "3000", "--out-dir", str(tmp_path)])
    assert path.read_text() == text and not (tmp_path / "label_reach.jsonl.lock").exists()
    driver.main(["--folds", "covtype", "--out-dir", str(tmp_path)])        # the same protocol: nothing to read
    assert path.read_text() == text


def test_of_repeated_readings_the_last_stands_and_the_order_is_kept(tmp_path):
    rows = [{"kind": "reading", "fold": "covtype", "window": 22, "method": "kmeans", "representation": "raw", "ari": 0.2},
            {"kind": "reading", "fold": "covtype", "window": 23, "method": "kmeans", "representation": "raw", "ari": 0.4},
            {"kind": "fold", "fold": "covtype"},
            {"kind": "reading", "fold": "covtype", "window": 22, "method": "kmeans", "representation": "raw", "ari": 0.4},
            {"kind": "fold", "fold": "covtype"}]
    got = driver.dedup_readings(rows)
    assert got == [rows[1], rows[2], rows[3], rows[4]]
    (tmp_path / "label_reach.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert driver.read_rows(tmp_path / "label_reach.jsonl") == got


def test_reach_table_takes_the_best_method_per_representation_on_the_tail():
    rows = []
    for w in (5, 20, 21):
        for method, raw, std in (("kmeans", 0.2, 0.6), ("ward", 0.4, 0.5)):
            early = w < 20
            rows += [{"fold": "covtype", "window": w, "method": method, "representation": "raw",
                      "ari": 1.0 if early else raw},
                     {"fold": "covtype", "window": w, "method": method, "representation": "standardised",
                      "ari": 1.0 if early else std}]
    per_method, reach = R.reach_table(pd.DataFrame(rows), tail_from=20)
    r = reach.set_index("fold").loc["covtype"]
    assert r["reach_raw"] == pytest.approx(0.4) and r["reach_std"] == pytest.approx(0.6)
    assert len(per_method) == 4


def test_reach_table_says_from_which_window_it_reads():
    rows = [{"fold": "covtype", "window": w, "method": "kmeans", "representation": "raw", "ari": 0.01 * w}
            for w in (20, 21, 22, 23)]
    per_method, reach = R.reach_table(pd.DataFrame(rows), tail_from=22)
    assert reach.set_index("fold").loc["covtype", "reach_raw"] == pytest.approx(0.225)
    assert set(reach["from_window"]) == {22} and set(per_method["from_window"]) == {22}


def test_the_region_of_a_dir_is_its_runs_tail_from_and_the_protocols_when_no_run_says():
    assert R.region_start(pd.DataFrame({"tail_from": [22, 22, None]})) == 22
    assert R.region_start(pd.DataFrame({"tail_from": [20, 22]})) == 20         # runs that disagree: the widest region
    assert R.region_start(pd.DataFrame()) == C.tail_start(C.FREEZE_AFTER_WINDOW) == 22


def test_the_reach_of_a_dir_is_read_on_its_own_region_and_is_absent_without_the_file(tmp_path):
    assert R.reach_of_dir(tmp_path, pd.DataFrame()) == (None, None)
    rows = [{"kind": "reading", "fold": "covtype", "window": w, "method": "kmeans", "representation": "raw",
             "ari": 0.9 if w < 22 else 0.3} for w in (20, 21, 22, 23)]
    (tmp_path / "label_reach.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    _, reach = R.reach_of_dir(tmp_path, pd.DataFrame({"tail_from": [22]}))
    assert reach.set_index("fold").loc["covtype", "reach_raw"] == pytest.approx(0.3)


# --- a file written by other code, a fold that was interrupted (plan 4 of 2026-11-20) --------------------

def test_the_readings_of_an_interrupted_fold_are_cut_at_its_restart_row():
    def reading(fold, window, value):
        return {"kind": "reading", "fold": fold, "window": window, "method": "kmeans", "representation": "raw", "ari": value}

    rows = [reading("a", 1, 0.1), reading("a", 2, 0.2), reading("a", 3, 0.3),          # interrupted: three windows
            reading("b", 1, 0.9),
            {"kind": driver.RESTART, "fold": "a"},
            reading("a", 1, 0.5), reading("a", 2, 0.6), {"kind": "fold", "fold": "a"}]  # read again: two windows
    kept = driver.dedup_readings(rows)
    assert [(r["fold"], r["window"], r["ari"]) for r in kept if r["kind"] == "reading"] == [
        ("b", 1, 0.9), ("a", 1, 0.5), ("a", 2, 0.6)]                                    # window 3 of the first read is gone
    assert [r["kind"] for r in kept if r["kind"] != "reading"] == [driver.RESTART, "fold"]


def test_the_driver_marks_a_fold_it_reads_again_after_an_interruption(tmp_path):
    path = tmp_path / "label_reach.jsonl"
    stale = {"kind": "reading", "fold": "k_drift", "window": 7, "method": "kmeans", "representation": "raw", "ari": 0.0}
    path.write_text(json.dumps(stale) + "\n")                                           # readings, no fold row
    driver.main(["--folds", "k_drift", "--n-samples", "3000", "--out-dir", str(tmp_path)])
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[1] == {"kind": driver.RESTART, "fold": "k_drift"}
    assert {r["window"] for r in driver.read_rows(path) if r["kind"] == "reading"} == {0, 1, 2}   # window 7 is cut


def test_a_file_written_by_other_code_is_set_aside_and_read_again_when_asked(tmp_path, monkeypatch):
    from conf_pipeline import manifest as M

    args = ["--folds", "k_drift", "--n-samples", "3000", "--out-dir", str(tmp_path)]
    path = tmp_path / "label_reach.jsonl"
    monkeypatch.setattr(M, "code_fingerprint", lambda: "aaaaaaaa11112222")
    driver.main(args)
    first = path.read_text()
    assert driver.written_by(path) == {"aaaaaaaa11112222"} and driver.set_aside(path, "aaaaaaaa11112222") is None
    monkeypatch.setattr(M, "code_fingerprint", lambda: "bbbbbbbb33334444")              # the code changed
    driver.main(args)                                                                   # not asked: nothing is read again
    assert path.read_text() == first
    driver.main([*args, "--fresh-on-code-change"])
    assert driver.written_by(path) == {"bbbbbbbb33334444"}
    aside = tmp_path / "label_reach.aaaaaaaa.jsonl"
    assert aside.read_text() == first                                                   # set aside, not deleted
    driver.main([*args, "--fresh-on-code-change"])                                      # same code: nothing happens
    assert sorted(p.name for p in tmp_path.iterdir()) == ["label_reach.aaaaaaaa.jsonl", "label_reach.jsonl"]
    assert driver.written_by(tmp_path / "none.jsonl") == set()
