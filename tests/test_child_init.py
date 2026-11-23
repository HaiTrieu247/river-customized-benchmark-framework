"""The tuner under its two ways of making a child (``EnsembleConfig.child_init``)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from benchmark.algorithms.registry import get_algorithm
from benchmark.tuning.confstream import ConfStreamEnsemble, EnsembleConfig
from benchmark.tuning.space import Param, ParamSpace, SpaceContext
from benchmark.tuning.window import WindowBuffer

SPACE = ParamSpace("DBSTREAM", (Param("clustering_threshold", "lin", 0.3, 2.0),
                                Param("fading_factor", "log", 0.001, 0.1)))
KMEANS = ParamSpace("KMeans", (Param("n_clusters", "log_int", 2, 8), Param("halflife", "log", 0.01, 0.9)))
CTX = SpaceContext(s=1.0, d=2)


def _window(h: int, seed: int) -> WindowBuffer:
    rng = random.Random(seed)
    buf = WindowBuffer(h)
    for i in range(h):
        c = i % 2
        buf.push({"a": 5.0 * c + rng.gauss(0, 0.2), "b": rng.gauss(0, 0.2)}, c)
    return buf


def _ensemble(child_init="fresh", space=SPACE, start=None, seed=0, make=None):
    algo = space.algo
    cfg = EnsembleConfig(e_size=4, e_test=2, lam=0.05, p_reset=0.0, runtime_factor=None, child_init=child_init)
    return ConfStreamEnsemble(
        space=space, ctx=CTX, make_adapter=make or (lambda p, s: get_algorithm(algo, scaler="none", **p)),
        start_params=[start or {"clustering_threshold": 1.0, "fading_factor": 0.01}], config=cfg,
        rng=np.random.default_rng(seed), seed=seed)


def _run(ens, n=5, h=80):
    ens.initialise(_window(h, 100), window_index=0)
    births = [e for e in ens.drain_events() if e["event"] == "birth"]
    for t in range(1, n + 1):
        ens.process_window(_window(h, 100 + t), t)
        births += [e for e in ens.drain_events() if e["event"] == "birth"]
    return births


def test_child_init_is_validated_and_fresh_by_default():
    assert EnsembleConfig().child_init == "fresh"
    with pytest.raises(ValueError, match="child_init"):
        EnsembleConfig(child_init="copy")


def test_fresh_births_carry_no_new_field():
    births = _run(_ensemble("fresh"))
    assert births and not any({"init", "init_reason", "inert"} & set(e) for e in births)


def test_evolutionary_children_inherit_in_place_and_the_first_generation_is_built_anew():
    births = _run(_ensemble("inherit"))
    first = [e for e in births if e["origin"] in ("start", "initial_offspring")]
    later = [e for e in births if e["origin"] == "evolutionary"]
    assert first and not any("init" in e for e in first)
    assert later and all(e["init"] == "in_place" and e["init_reason"] is None for e in later)
    assert all(e["warm_start_samples"] == 0 for e in later)


def test_an_inherited_child_starts_from_its_parents_model_not_from_an_empty_one():
    ens = _ensemble("inherit")
    ens.initialise(_window(80, 100), window_index=0)
    ens.process_window(_window(80, 101), 1)
    assert ens.test
    for child in ens.test:
        parent = next(m for m in ens.active if m.id == child.parent_id)
        assert child.adapter.model is not parent.adapter.model
        assert len(child.adapter.model._micro_clusters) == len(parent.adapter.model._micro_clusters)


def test_an_algorithm_without_a_rule_builds_its_children_anew_with_the_reason():
    ens = _ensemble("inherit", space=KMEANS, start={"n_clusters": 2, "halflife": 0.5},
                    make=lambda p, s: get_algorithm("KMeans", scaler="none", seed=s, **p))
    later = [e for e in _run(ens) if e["origin"] == "evolutionary"]
    assert later and all(e["init"] == "fresh" and "no inheritance rule for KMeans" in e["init_reason"] for e in later)
    assert all(e["warm_start_samples"] > 0 for e in later)


def test_a_parent_without_a_model_gives_a_fresh_child():
    ens = _ensemble("inherit")
    ens.initialise(_window(80, 100), window_index=0)
    for m in ens.active:
        m.error, m.adapter = "ValueError: broken on purpose", None
    ens.process_window(_window(80, 101), 1)
    later = [e for e in ens.drain_events() if e["event"] == "birth" and e["origin"] == "evolutionary"]
    assert later and all(e["init"] == "fresh" and e["init_reason"] == "the parent has no model" for e in later)


# --- the driver: the flag, the job, the run's row and the manifest (task 3) ---------------------------------------

import contextlib
import io

from benchmark.datasets.base import IterableDataset
from conf_pipeline import manifest as M
from conf_pipeline import run as R
from conf_pipeline.spaces import SPACES, start_params


def _plan(tmp_path, *extra):
    args = R.build_parser().parse_args(["--algos", "DBSTREAM", "--folds", "covtype", "--arms", "confstream",
                                        "--tuner-seeds", "101", "--out-dir", str(tmp_path), "--dry-run", *extra])
    with contextlib.redirect_stdout(io.StringIO()):
        return R.plan_jobs(args)[0]


def test_child_init_reaches_the_job_and_the_arm_spec_only_when_it_is_not_fresh(tmp_path):
    fresh = _plan(tmp_path / "a")
    assert fresh and "child_init" not in fresh[0] and "child_init" not in M.arm_spec(fresh[0])
    inherit = _plan(tmp_path / "b", "--child-init", "inherit")
    assert inherit and all(j["child_init"] == "inherit" for j in inherit)
    assert M.arm_spec(inherit[0])["child_init"] == "inherit"
    assert R.job_config(inherit[0]).child_init == "inherit"


def test_the_driver_refuses_inheritance_for_an_algorithm_without_a_rule(tmp_path):
    with pytest.raises(SystemExit, match="STREAMKMeans"):
        _plan(tmp_path, "--child-init", "inherit", "--algos", "DBSTREAM,STREAMKMeans")


def _stream(n: int, seed: int) -> IterableDataset:
    rng = random.Random(seed)
    pts = [({"a": 5.0 * (i % 2) + rng.gauss(0, 0.2), "b": rng.gauss(0, 0.2)}, i % 2) for i in range(n)]
    return IterableDataset(lambda: ((dict(x), y) for x, y in pts), name="blobs", n_features=2, has_labels=True,
                           length=n)


@pytest.mark.parametrize("child_init", ["fresh", "inherit"])
def test_the_runs_row_names_its_child_init_and_counts_the_paths_under_inheritance(child_init):
    cfg = EnsembleConfig(e_size=4, e_test=2, p_reset=0.0, runtime_factor=None, child_init=child_init)
    rows = R.run_ensemble(algo="DBSTREAM", space=SPACES["DBSTREAM"], start=[start_params("DBSTREAM", 100, d=2)],
                          dataset=_stream(800, 3), fold="covtype", seed=101, arm="confstream", cfg=cfg, h=100,
                          n_samples=800, lam=0.1)
    summary = rows[-1]
    assert summary["kind"] == "run" and summary["child_init"] == child_init
    if child_init == "fresh":
        assert "births_by_init" not in summary
    else:
        assert set(summary["births_by_init"]) <= {"in_place", "fresh"}
        assert sum(summary["births_by_init"].values()) == summary["births_by_origin"]["evolutionary"]
        assert summary["births_by_init"].get("in_place", 0) > 0


def test_a_rule_that_raises_gives_a_fresh_child_with_the_failure_as_reason(monkeypatch):
    def boom(*args, **kwargs):
        raise AttributeError("broken rule")

    monkeypatch.setattr("benchmark.tuning.confstream.inherit_model", boom)
    later = [e for e in _run(_ensemble("inherit")) if e["origin"] == "evolutionary"]
    assert later
    for e in later:
        assert e["init"] == "fresh" and e["init_reason"].startswith("inheritance failed: AttributeError")
        assert e["warm_start_samples"] > 0 and e["error"] is None
