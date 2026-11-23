"""State inheritance (benchmark.tuning.inherit): a child set in place on a copy of its parent's model."""

from __future__ import annotations

import copy
import pickle
import random

import pytest

from benchmark.algorithms.registry import get_algorithm
from benchmark.tuning import inherit as IH
from benchmark.tuning.cluster_identity import snapshot_labels

#: Two parameter sets per algorithm, both inside the protocol's space (conf_pipeline/spaces.py), the fixed values
#: included. B differs from A in every tuned parameter but CluStream's max_micro_clusters (task 1, rule of CluStream).
PARAMS = {
    "SOStream": (
        {"alpha": 0.1, "min_pts": 2, "merge_threshold": 1.0, "fading_factor": 0.1, "fade_threshold": 0.1,
         "fading_interval": 100, "stream_speed": 1},
        {"alpha": 0.3, "min_pts": 4, "merge_threshold": 0.5, "fading_factor": 0.01}),
    "DBSTREAM": (
        {"clustering_threshold": 1.0, "fading_factor": 0.01, "cleanup_interval": 2, "intersection_factor": 0.3,
         "minimum_weight": 1.0},
        {"clustering_threshold": 0.5, "fading_factor": 0.05, "cleanup_interval": 10, "intersection_factor": 0.2,
         "minimum_weight": 2.0}),
    "DenStream": (
        {"epsilon": 0.5, "mu": 2.5, "decaying_factor": 0.25, "n_samples_init": 200, "beta": 0.75, "stream_speed": 100},
        {"epsilon": 1.0, "mu": 4.0, "decaying_factor": 0.1, "n_samples_init": 500}),
    "DenStreamPatchedFast": (
        {"epsilon": 0.5, "mu": 2.5, "decaying_factor": 0.25, "n_samples_init": 200, "beta": 0.75, "stream_speed": 100},
        {"epsilon": 1.0, "mu": 4.0, "decaying_factor": 0.1, "n_samples_init": 500}),
    "CluStream": (
        {"n_macro_clusters": 3, "max_micro_clusters": 50, "micro_cluster_r_factor": 2, "sigma": 1.0, "time_gap": 100,
         "time_window": 1000},
        {"n_macro_clusters": 5, "max_micro_clusters": 50, "micro_cluster_r_factor": 4, "sigma": 0.5,
         "time_window": 300}),
}
ALGOS = tuple(PARAMS)


def _points(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        c = i % 3
        out.append({"a": 4.0 * c + rng.gauss(0, 0.3), "b": (2.0 if c == 1 else 0.0) + rng.gauss(0, 0.3)})
    return out


def _adapter(algo: str, params: dict):
    return get_algorithm(algo, scaler="none", **params)


def _learn(adapter, xs) -> None:
    for x in xs:
        adapter.learn_only(dict(x))


def _ab(algo: str) -> tuple[dict, dict]:
    a, b = PARAMS[algo]
    return dict(a), {**a, **b}


def _config(model) -> dict:
    """What a model's parameters reach: constructor attributes, ``kwargs``, and the fields derived from them."""
    out = {n: getattr(model, n) for n in sorted(IH._constructor_names(model)) if hasattr(model, n)}
    out["kwargs"] = dict(getattr(model, "kwargs", None) or {})
    name = type(model).__name__
    if name.startswith("DenStream"):
        out["_time_period"] = model._time_period
        out["mc_decaying_factors"] = sorted(
            mc.decaying_factor for mc in (*model.p_micro_clusters.values(), *model.o_micro_clusters.values()))
    if name == "DBSTREAM":
        out["clustering_is_up_to_date"] = model.clustering_is_up_to_date
    return out


def _structure(model) -> dict:
    """The learned structure itself, compared exactly."""
    name = type(model).__name__
    if name == "DBSTREAM":
        return {"mcs": {i: (dict(mc.center), mc.weight, mc.last_update) for i, mc in model._micro_clusters.items()},
                "s": model.s, "s_t": model.s_t}
    if name.startswith("DenStream"):
        return {k: {i: (mc.N, dict(mc.linear_sum)) for i, mc in getattr(model, k).items()}
                for k in ("p_micro_clusters", "o_micro_clusters")}
    if name == "CluStream":
        km = model._kmeans_mc
        return {"mcs": {i: dict(mc.center) for i, mc in model.micro_clusters.items()},
                "macro": None if km is None else {i: dict(c) for i, c in km.centers.items()}}
    return {}


@pytest.mark.parametrize("algo", ALGOS)
def test_every_algorithm_of_the_pilot_has_a_rule_and_its_registry_name_is_supported(algo):
    assert IH.rule_for(_adapter(algo, _ab(algo)[0]).model) is not None
    assert IH.supports(algo)


@pytest.mark.parametrize("algo", ["STREAMKMeans", "RepStream", "BIRCH", "HPStream", "HPStreamStableLabels", "KMeans"])
def test_an_algorithm_without_a_rule_falls_back_to_a_fresh_child_with_the_reason(algo):
    parent = get_algorithm(algo, scaler="none")
    child, how = IH.inherit_model(parent, dict(parent.params), dict(parent.params))
    assert child is None and how.path == "fresh" and type(parent.model).__name__ in how.reason
    assert not IH.supports(algo)


@pytest.mark.parametrize("algo", ALGOS)
def test_a_child_set_on_an_unlearned_copy_runs_as_a_model_built_with_its_parameters(algo):
    """Every tuned parameter is handled: on a model that has learned nothing, setting B in place equals building B."""
    a, b = _ab(algo)
    child, how = IH.inherit_model(_adapter(algo, a), a, b)
    assert how.path == "in_place", how.reason
    fresh = _adapter(algo, b)
    assert _config(child.model) == _config(fresh.model)
    xs = _points(900, 1)
    _learn(child, xs)
    _learn(fresh, xs)
    assert _config(child.model) == _config(fresh.model)
    assert _structure(child.model) == _structure(fresh.model)
    probe = _points(120, 2)
    assert snapshot_labels(child, probe) == snapshot_labels(fresh, probe)


@pytest.mark.parametrize("algo", ALGOS)
def test_a_child_with_its_parents_parameters_is_an_exact_copy_of_the_parent(algo):
    a, _ = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(600, 3))
    child, how = IH.inherit_model(parent, a, dict(a))
    assert how.path == "in_place" and how.changed == ()
    probe = _points(120, 4)
    assert snapshot_labels(child, probe) == snapshot_labels(parent, probe)


@pytest.mark.parametrize("algo", ALGOS)
def test_setting_b_then_a_again_gives_back_the_parent(algo):
    """The rule touches only what the parameters reach: there and back leaves the parent's model (600 points end on
    CluStream's k-means rebuild, time_gap 100, so its macro step is the one the parent built last)."""
    a, b = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(600, 5))
    there, _ = IH.inherit_model(parent, a, b)
    back, how = IH.inherit_model(there, b, a)
    assert how.path == "in_place"
    assert _config(back.model) == _config(parent.model)
    assert _structure(back.model) == _structure(parent.model)
    probe = _points(120, 6)
    assert snapshot_labels(back, probe) == snapshot_labels(parent, probe)


@pytest.mark.parametrize("algo", ALGOS)
def test_the_child_shares_no_state_with_its_parent(algo):
    a, b = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(600, 7))
    probe = _points(120, 8)
    before = snapshot_labels(parent, probe)
    state = pickle.dumps(parent.model)
    child, _ = IH.inherit_model(parent, a, b)
    _learn(child, _points(600, 9))
    assert pickle.dumps(parent.model) == state
    assert snapshot_labels(parent, probe) == before
    assert child.model is not parent.model and child.params == {**parent.params, **b}


def test_dbstream_keeps_its_micro_clusters_as_they_are_and_reclusters():
    a, b = _ab("DBSTREAM")
    parent = _adapter("DBSTREAM", a)
    _learn(parent, _points(600, 10))
    parent.model.predict_one({"a": 0.0, "b": 0.0})            # the parent's clustering is up to date
    child, _ = IH.inherit_model(parent, a, b)
    m, p = child.model, parent.model
    assert {i: (mc.weight, mc.last_update) for i, mc in m._micro_clusters.items()} == \
           {i: (mc.weight, mc.last_update) for i, mc in p._micro_clusters.items()}
    assert m.s == p.s and m.s_t == p.s_t
    assert m.fading_factor == b["fading_factor"] and m.clustering_is_up_to_date is False


@pytest.mark.parametrize("algo", ["DenStream", "DenStreamPatchedFast"])
def test_denstream_recomputes_what_river_derives_at_construction(algo):
    a, b = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(900, 11))
    assert parent.model.initialized
    child, how = IH.inherit_model(parent, a, b)
    m = child.model
    assert m._time_period == _adapter(algo, b).model._time_period
    assert all(mc.decaying_factor == b["decaying_factor"]
               for mc in (*m.p_micro_clusters.values(), *m.o_micro_clusters.values()))
    assert "_offline_cache" not in m.__dict__
    assert how.inert == ("n_samples_init",)


def test_denstream_patched_fast_still_predicts_what_denstream_patched_predicts_after_inheriting():
    a, b = _ab("DenStreamPatchedFast")
    fast, slow = _adapter("DenStreamPatchedFast", a), _adapter("DenStreamPatched", a)
    xs = _points(900, 12)
    _learn(fast, xs)
    _learn(slow, xs)
    probe = _points(120, 13)
    snapshot_labels(fast, probe)                               # fill the fast variant's cache under A
    cf, _ = IH.inherit_model(fast, a, b)
    cs, _ = IH.inherit_model(slow, a, b)
    more = _points(300, 14)
    _learn(cf, more)
    _learn(cs, more)
    assert snapshot_labels(cf, probe) == snapshot_labels(cs, probe)


def test_denstream_still_buffering_inherits_only_while_the_new_buffer_size_is_ahead():
    a, _ = _ab("DenStream")
    parent = _adapter("DenStream", {**a, "n_samples_init": 500})
    _learn(parent, _points(300, 15))
    assert not parent.model.initialized
    ahead, how = IH.inherit_model(parent, {**a, "n_samples_init": 500}, {**a, "n_samples_init": 400})
    assert how.path == "in_place" and how.inert == ()
    behind, how = IH.inherit_model(parent, {**a, "n_samples_init": 500}, {**a, "n_samples_init": 200})
    assert behind is None and how.path == "fresh" and "n_samples_init" in how.reason


def test_clustream_rebuilds_its_macro_step_and_refuses_a_new_micro_cluster_count():
    a, b = _ab("CluStream")
    parent = _adapter("CluStream", a)
    _learn(parent, _points(600, 16))
    child, how = IH.inherit_model(parent, a, b)
    assert how.path == "in_place"
    assert child.model._kmeans_mc.n_clusters == b["n_macro_clusters"]
    assert child.model.kwargs["sigma"] == b["sigma"] and child.model._kmeans_mc.sigma == b["sigma"]
    gone, how = IH.inherit_model(parent, a, {**b, "max_micro_clusters": 80})
    assert gone is None and how.path == "fresh" and "max_micro_clusters" in how.reason


def test_a_parameter_the_model_does_not_know_falls_back_to_a_fresh_child():
    a, _ = _ab("DBSTREAM")
    parent = _adapter("DBSTREAM", a)
    child, how = IH.inherit_model(parent, a, {**a, "not_a_parameter": 1})
    assert child is None and how.path == "fresh" and "not_a_parameter" in how.reason


def test_clustream_with_a_keyword_its_kmeans_does_not_take_falls_back_to_a_fresh_child():
    a, _ = _ab("CluStream")
    parent = _adapter("CluStream", a)
    _learn(parent, _points(600, 17))                           # the parent has built its macro step
    child, how = IH.inherit_model(parent, a, {**a, "not_a_parameter": 1})
    assert child is None and how.path == "fresh" and "not_a_parameter" in how.reason
