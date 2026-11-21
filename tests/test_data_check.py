"""The data check before a plan runs (conf_pipeline.data_check): each fold read as a run reads it, on generated
streams, so that no test needs the real data files."""
import json
import os
import subprocess
import sys
from itertools import islice

from conf_pipeline import _common as C
from conf_pipeline import data_check as DC
from conf_pipeline import manifest as M
from conf_pipeline.campaigns import build_v2 as B


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_each_fold_is_counted_and_digested_over_the_capped_stream_a_run_reads(tmp_path, capsys):
    out = tmp_path / "check" / "data_check.json"
    assert DC.main(["--folds", "static_easy,scale_drift", "--n-samples", "1000", "--h", "300",
                    "--out", str(out)]) == 0
    got = _read(out)
    assert got["request"] == {"folds": ["static_easy", "scale_drift"], "n_samples": 1000, "h": 300, "expect": None}
    assert got["code_sha256"] == M.code_fingerprint() and got["problems"] == []
    for fold in ("static_easy", "scale_drift"):
        points = list(islice(C.load_fold(fold, n_samples=1000), 1000))
        digest = M.StreamDigest()
        for x, y in points:
            digest.update(x, y)
        entry = got["streams"][fold]
        assert entry["stream_sha256"] == digest.hexdigest() and entry["error"] is None
        # 1000 observations under h 300: three whole windows, numbered 0, 1 and 2
        assert (entry["n_samples"], entry["last_window"]) == (1000, 2)
        assert entry["n_features"] == len(points[0][0]) and entry["n_labels"] == len({y for _, y in points})
        assert entry["source"] == C.fold_source(fold) and entry["data_seed"] == C.DATA_SEED
    assert "static_easy: 1000 observations" in capsys.readouterr().out
    assert not list(out.parent.glob("*.tmp"))


def test_the_last_window_is_counted_as_the_plan_counts_it():
    # build_v2.STREAM_WINDOWS: a generated stream at the cap, 100 000 observations under h 1000, ends at window 99
    assert all(DC.last_window(C.N_SAMPLES_CAP, C.H) == B.STREAM_WINDOWS[f] == 99 for f in C.SYNTH_FOLDS)
    assert (DC.last_window(52_999, 1000), DC.last_window(999, 1000)) == (51, None)


def test_a_stream_shorter_than_the_cap_is_read_whole(tmp_path, monkeypatch):
    points = [({"a": float(i), "b": 1.0}, i % 3) for i in range(1300)]
    monkeypatch.setattr(C, "load_fold", lambda name, n_samples=None, data_seed=C.DATA_SEED: iter(points))
    out = tmp_path / "c.json"
    assert DC.main(["--folds", "short", "--n-samples", "5000", "--h", "500", "--out", str(out)]) == 0
    entry = _read(out)["streams"]["short"]
    assert (entry["n_samples"], entry["last_window"], entry["n_features"], entry["n_labels"]) == (1300, 1, 2, 3)


def test_a_last_window_other_than_the_expected_one_is_a_problem_written_to_the_file(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert DC.main(["--folds", "static_easy,scale_drift", "--n-samples", "1000", "--h", "300",
                    "--expect", "static_easy=5,scale_drift=2", "--out", str(out)]) == 1
    got = _read(out)
    assert got["request"]["expect"] == {"static_easy": 5, "scale_drift": 2}
    (problem,) = got["problems"]
    assert problem.startswith("static_easy:") and "last window 2" in problem and "expected 5" in problem
    assert problem in capsys.readouterr().out


def test_a_fold_that_cannot_be_loaded_is_a_recorded_problem_and_the_others_are_still_read(tmp_path):
    out = tmp_path / "c.json"
    assert DC.main(["--folds", "no_such_stream,static_easy", "--n-samples", "1000", "--h", "300",
                    "--out", str(out)]) == 1
    got = _read(out)
    bad = got["streams"]["no_such_stream"]
    assert "unknown fold" in bad["error"] and bad["stream_sha256"] is None and bad["source"] is None
    assert got["streams"]["static_easy"]["error"] is None and got["streams"]["static_easy"]["n_samples"] == 1000
    (problem,) = got["problems"]
    assert problem.startswith("no_such_stream:") and "unknown fold" in problem


def test_the_digest_and_the_last_window_are_those_a_run_of_the_fold_records(tmp_path):
    """Both commands through their command line: a run of the fold at the cap, under the protocol's scaling,
    records on its run row the digest the check took and numbers its last window as the check counts it."""
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    run = subprocess.run(
        [sys.executable, "-m", "conf_pipeline.run", "--algos", "DenStream", "--folds", "static_easy", "--seeds", "1",
         "--seed-policy", "shared", "--arms", "default", "--n-samples", "1000", "--h", "300", "--stream-scaling",
         "protocol", "--workers", "1", "--out-dir", str(tmp_path / "run")],
        capture_output=True, text=True, cwd=str(C.REPO_ROOT), env=env)
    assert run.returncode == 0, run.stderr
    check = subprocess.run(
        [sys.executable, "-m", "conf_pipeline.data_check", "--folds", "static_easy", "--n-samples", "1000",
         "--h", "300", "--expect", "static_easy=2", "--out", str(tmp_path / "c.json")],
        capture_output=True, text=True, cwd=str(C.REPO_ROOT), env=env)
    assert check.returncode == 0, check.stderr
    entry = _read(tmp_path / "c.json")["streams"]["static_easy"]
    (row,) = [json.loads(line) for line in (tmp_path / "run" / "runs.jsonl").read_text().splitlines()]
    assert row["status"] == "ok" and row["stream_sha256"] == entry["stream_sha256"]
    assert row["stream_n_samples"] == entry["n_samples"] == 1000
    windows = [json.loads(line)["window"] for line in (tmp_path / "run" / "windows.jsonl").read_text().splitlines()]
    assert max(windows) == entry["last_window"] == 2


def test_an_expectation_for_a_fold_the_check_does_not_read_is_a_problem(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert DC.main(["--folds", "static_easy", "--n-samples", "1000", "--h", "300",
                    "--expect", "static_easy=2,static_eassy=2", "--out", str(out)]) == 1
    (problem,) = _read(out)["problems"]
    assert problem == "static_eassy: --expect names it, but --folds does not read it"
    assert problem in capsys.readouterr().out


def test_a_fold_that_loads_with_no_observation_is_a_problem_whether_it_is_expected_or_not(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "load_fold", lambda name, n_samples=None, data_seed=C.DATA_SEED: iter([]))
    for expect in ([], ["--expect", "empty=5"]):
        out = tmp_path / "c.json"
        assert DC.main(["--folds", "empty", "--n-samples", "1000", "--h", "300", *expect, "--out", str(out)]) == 1
        got = _read(out)
        assert (got["streams"]["empty"]["n_samples"], got["streams"]["empty"]["last_window"]) == (0, None)
        assert got["problems"] == ["empty: loads with no observation"], expect


def test_a_cap_of_0_reads_the_whole_stream_as_a_run_does(tmp_path):
    """``--n-samples 0`` is no cap, as in ``run`` (``args.n_samples or None``): a generated fold is then drawn at
    its generator's length."""
    out = tmp_path / "c.json"
    proc = subprocess.run(
        [sys.executable, "-m", "conf_pipeline.data_check", "--folds", "static_easy", "--n-samples", "0",
         "--h", "1000", "--expect", "static_easy=119", "--out", str(out)],
        capture_output=True, text=True, cwd=str(C.REPO_ROOT), env={**os.environ, "PYTHONHASHSEED": "0"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    got = _read(out)
    assert got["request"]["n_samples"] is None
    assert got["streams"]["static_easy"]["n_samples"] == C.SYNTH_N_SAMPLES == 120_000
