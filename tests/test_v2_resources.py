"""Learn and predict time apart, and the memory of the whole ensemble (spec 2026-11-12, section 12.8)."""
import pytest

from benchmark.tuning.confstream import EnsembleConfig
from conf_pipeline import run
from conf_pipeline.spaces import SPACES, start_params


def _rows(e_size):
    data = [({"a": float(i % 7) + (5.0 if i % 2 else 0.0), "b": float(i % 3)}, i % 2) for i in range(2400)]
    return run.run_ensemble(algo="DBSTREAM", space=SPACES["DBSTREAM"], start=[start_params("DBSTREAM", 300, d=2)],
                            dataset=data, fold="static_easy", seed=1, arm="default" if e_size == 1 else "confstream",
                            cfg=EnsembleConfig(e_size=e_size, e_test=1 if e_size > 1 else 0, runtime_factor=None),
                            h=300, n_samples=2400, lam=0.05, freeze_after_window=2)


def test_a_window_splits_the_models_time_into_predicting_and_learning():
    rows = _rows(3)
    windows, summary = [r for r in rows[:-1] if r.get("kind", "window") == "window"], rows[-1]
    for w in windows:
        assert w["ensemble_predict_s"] > 0 and w["ensemble_learn_s"] > 0
        # the two are measured inside the step the model time measures, so they never exceed it
        assert w["ensemble_predict_s"] + w["ensemble_learn_s"] <= w["ensemble_runtime_s"] + 1e-6
    assert summary["ensemble_predict_s"] == pytest.approx(sum(w["ensemble_predict_s"] for w in windows))
    assert summary["ensemble_learn_s"] == pytest.approx(sum(w["ensemble_learn_s"] for w in windows))


def test_the_ensemble_memory_is_the_sum_over_members_and_its_peak_is_kept():
    one, three = _rows(1), _rows(3)
    w1 = [r for r in one[:-1] if r.get("kind", "window") == "window"]
    w3 = [r for r in three[:-1] if r.get("kind", "window") == "window"]
    assert all(w["ensemble_memory_mb"] == pytest.approx(w["memory_mb"]) for w in w1 if w.get("memory_mb"))
    assert max(w["ensemble_memory_mb"] for w in w3) > max(w["ensemble_memory_mb"] for w in w1)
    assert three[-1]["ensemble_memory_mb_peak"] == pytest.approx(max(w["ensemble_memory_mb"] for w in w3))
