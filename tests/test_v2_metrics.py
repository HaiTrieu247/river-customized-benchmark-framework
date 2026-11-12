"""ARI on every labelled window, single-class ones included (spec 2026-11-12, section 4.3)."""
import pytest
from sklearn.metrics import adjusted_rand_score

from benchmark.tuning import confstream as CS
from benchmark.tuning.confstream import EnsembleConfig
from conf_pipeline import run
from conf_pipeline.spaces import SPACES, start_params


@pytest.mark.parametrize("y, p", [
    ([0, 0, 1, 1, 2, 2], [5, 5, 7, 7, 7, 9]),          # several classes
    ([3, 3, 3, 3], [1, 1, 1, 1]),                      # one class, one cluster -> 1
    ([3, 3, 3, 3], [1, 1, 2, 2]),                      # one class, split output -> 0
])
def test_ari_all_agrees_with_sklearn(y, p):
    assert CS.ari_all(y, p) == pytest.approx(adjusted_rand_score(y, p))


def test_ari_all_is_undefined_without_labels():
    assert CS.ari_all([], []) is None
    assert CS.ari_all([None, None], [1, 2]) is None


def _rows(labels):
    data = [({"a": float(i % 7) + (5.0 if i % 2 else 0.0), "b": float(i % 3)}, labels(i)) for i in range(2400)]
    return run.run_ensemble(algo="DBSTREAM", space=SPACES["DBSTREAM"], start=[start_params("DBSTREAM", 300, d=2)],
                            dataset=data, fold="static_easy", seed=1, arm="default",
                            cfg=EnsembleConfig(e_size=1, e_test=0, runtime_factor=None), h=300, n_samples=2400,
                            lam=0.05, freeze_after_window=2)


def test_a_run_reads_single_class_windows_only_in_the_all_windows_reading():
    rows = _rows(lambda i: 0)                               # one true class everywhere
    windows, summary = [r for r in rows[:-1] if r.get("lag_score") is not None], rows[-1]
    assert windows and all(w["lag_ari_win"] is None for w in windows)
    assert all(w["lag_ari_all_win"] in (0.0, 1.0) for w in windows)
    assert summary["lag_ari_win_tail_mean"] is None and summary["lag_ari_all_win_tail_mean"] is not None


def test_on_multi_class_windows_both_readings_agree_and_the_tail_means_exist():
    rows = _rows(lambda i: i % 2)
    windows, summary = [r for r in rows[:-1] if r.get("lag_ari_win") is not None], rows[-1]
    assert windows and all(w["lag_ari_all_win"] == pytest.approx(w["lag_ari_win"]) for w in windows)
    tail = [w for w in windows if w["window"] >= summary["tail_from"]]
    for key in ("lag_ari_all_win", "lag_nmi_win", "lag_purity_win"):
        vals = [w[key] for w in tail if w.get(key) is not None]
        assert summary[f"{key}_tail_mean"] == pytest.approx(sum(vals) / len(vals))
