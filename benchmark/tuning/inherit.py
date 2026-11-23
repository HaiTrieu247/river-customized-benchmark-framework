"""State inheritance: a child configuration set in place on a copy of its parent's model.

confStream (Carnein et al., 2020, Sec. 3; MOA's ``moa.clusterers.meta.ConfStream``) gives a new configuration the
running model of its parent with the child's parameters set on it, and builds a model anew only where a parameter
cannot be changed on a running model. The tuner's other way (``EnsembleConfig.child_init="fresh"``, the default) builds
every child anew and replays the last window into it.

A rule here is written per River class, from River's own code (river/river/cluster/, read only): it sets the child's
parameters on a deep copy of the parent's model, recomputes what River derives from them at construction, drops what a
framework subclass caches, and raises ``CannotInherit`` where a parameter is fixed at construction. The stored state is
copied as it is: where River decays a weight lazily from a micro-cluster's last update, the time since that update is
decayed under the child's factor (no pending decay is flushed under the parent's). A rule applies to the exact class
it is listed under (``type(model).__name__``), never to a subclass by inheritance: a new subclass is added explicitly.
"""

from __future__ import annotations

import copy
import inspect
import math
from dataclasses import dataclass
from typing import Callable

#: ``EnsembleConfig.child_init``: build every child anew (the tuner's rule until now), or try inheritance first.
CHILD_INITS: tuple[str, ...] = ("fresh", "inherit")
#: How one child came about (``Inheritance.path``).
INIT_PATHS: tuple[str, ...] = ("in_place", "fresh")


class CannotInherit(Exception):
    """The child's parameters cannot be set on a copy of its parent's model; the message says why."""


@dataclass(frozen=True)
class Inheritance:
    """One child's way into the ensemble: ``path`` (``INIT_PATHS``), why it fell back to a fresh model, the
    parameters it changed against its parent, and those of them that act on nothing in the copied state."""

    path: str
    reason: str | None = None
    changed: tuple[str, ...] = ()
    inert: tuple[str, ...] = ()


def _constructor_names(model) -> set[str]:
    return {n for n, p in inspect.signature(type(model).__init__).parameters.items()
            if n != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}


def _set(model, name: str, value) -> None:
    """Set one constructor parameter on ``model``: an attribute of that name, or an entry of the ``kwargs`` River
    keeps for a model that passes extra keywords on (CluStream's ``sigma`` goes to its k-means)."""
    if name in _constructor_names(model):
        setattr(model, name, value)
    elif isinstance(getattr(model, "kwargs", None), dict):
        model.kwargs[name] = value
    else:
        raise CannotInherit(f"{type(model).__name__} has no parameter {name!r}")


def _read_at_use(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """SOStream: every tuned parameter is read where it is used and nothing is derived from it."""
    for k in changed:
        _set(model, k, new[k])
    return ()


def _dbstream(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """DBSTREAM: every parameter is read where it is used; the macro clustering is rebuilt on the next prediction."""
    for k in changed:
        _set(model, k, new[k])
    model.clustering_is_up_to_date = False
    return ()


def _denstream(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """DenStream and the framework's DenStreamPatched, DenStreamPatchedFast. ``n_samples_init`` acts only while the
    model buffers its initialisation; River initialises when the buffer reaches it exactly (``==``), so a child whose
    value is not ahead of the points already buffered cannot inherit. ``_time_period`` is recomputed as River computes
    it at construction (denstream.py:171-173, ``__init__``), every micro-cluster takes the child's
    ``decaying_factor`` (River stamps each one with the model's at its creation), and DenStreamPatchedFast's offline
    cache is dropped."""
    inert = []
    if "n_samples_init" in changed:
        if model.initialized:
            inert.append("n_samples_init")
        elif len(model._init_buffer) >= new["n_samples_init"]:
            raise CannotInherit(f"n_samples_init {new['n_samples_init']} is not ahead of the "
                                f"{len(model._init_buffer)} points the parent has already buffered")
    for k in changed:
        _set(model, k, new[k])
    mb = model.mu * model.beta
    if not mb > 1:
        raise CannotInherit(f"mu * beta = {mb} must exceed 1")
    model._time_period = math.ceil((1 / model.decaying_factor) * math.log(mb / (mb - 1)))
    if "decaying_factor" in changed:
        for mc in (*model.p_micro_clusters.values(), *model.o_micro_clusters.values()):
            mc.decaying_factor = model.decaying_factor
    model.__dict__.pop("_offline_cache", None)
    return tuple(inert)


def _clustream_offline(model) -> None:
    """CluStream's macro step as River runs it after every ``time_gap`` (clustream.py:252-263, ``learn_one``): a
    k-means over the micro-cluster centres, built with the model's ``n_macro_clusters``, ``seed`` and ``kwargs``."""
    from river import cluster

    model._mc_centers = {i: mc.center for i, mc in model.micro_clusters.items()}
    model._kmeans_mc = cluster.KMeans(n_clusters=model.n_macro_clusters, seed=model.seed, **model.kwargs)
    for center in model._mc_centers.values():
        model._kmeans_mc.learn_one(center)
    model.centers = model._kmeans_mc.centers


def _clustream(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """CluStream: ``max_micro_clusters`` sets the micro-cluster count, the initialisation's time stamps and the
    relevance stamps, so it cannot change on a running model (MOA's confStream does not change it either). A new
    ``n_macro_clusters`` or k-means keyword rebuilds the macro step at once, when the parent has built one."""
    if "max_micro_clusters" in changed:
        raise CannotInherit("max_micro_clusters is fixed at construction (the micro-cluster count, the "
                            "initialisation's time stamps and the relevance stamps)")
    for k in changed:
        _set(model, k, new[k])
    macro = {"n_macro_clusters", *model.kwargs}
    if model._kmeans_mc is not None and macro & set(changed):
        try:
            _clustream_offline(model)
        except TypeError as exc:                                 # a keyword the k-means does not take
            raise CannotInherit(f"the k-means rebuild refuses the parameters: {exc}") from exc
    return ()


#: River class name -> rule ``(model, child_params, changed) -> inert parameters``.
RULES: dict[str, Callable[[object, dict, tuple[str, ...]], tuple[str, ...]]] = {
    "SOStream": _read_at_use,
    "DBSTREAM": _dbstream,
    "DenStream": _denstream,
    "DenStreamPatched": _denstream,
    "DenStreamPatchedFast": _denstream,
    "CluStream": _clustream,
}
#: Why the protocol's other algorithms have no rule
#: (docs/superpowers/plans/2026-11-23-prelock-plan-6-state-inheritance.md, decision 2). Their children are built
#: anew under either setting.
NOT_SUPPORTED: dict[str, str] = {
    "HPStream": "every cluster keeps the dimensions chosen at its birth: max_clusters, n_projected_dimensions and "
                "decaying_factor would need rules of their own for the clusters it holds",
    "HPStreamStableLabels": "as HPStream",
    "BIRCH": "a new threshold or branching factor would reinsert every leaf, and the merges cannot be undone",
    "STREAMKMeans": "n_clusters is built into the structure at construction",
    "RepStream": "k is built into the structure at construction",
}


def rule_for(model):
    """The rule of ``model``'s exact class, None without one."""
    return RULES.get(type(model).__name__)


def supports(algo: str) -> bool:
    """Whether the registry's ``algo`` builds a model a rule covers."""
    from ..algorithms.registry import get_algorithm

    return rule_for(get_algorithm(algo, scaler="none").model) is not None


def inherit_model(parent, parent_params: dict, child_params: dict):
    """A child of ``parent`` (an adapter that has learned the last window) with ``child_params``: a deep copy of the
    parent's adapter with the changed parameters set by its class's rule, and the ``Inheritance`` that says so; or
    ``(None, Inheritance("fresh", reason, ...))`` where no rule covers the class or the rule refuses."""
    changed = tuple(sorted(k for k in {*parent_params, *child_params}
                           if parent_params.get(k) != child_params.get(k)))
    name = type(parent.model).__name__
    rule = rule_for(parent.model)
    if rule is None:
        why = NOT_SUPPORTED.get(name)
        return None, Inheritance("fresh", f"no inheritance rule for {name}" + (f": {why}" if why else ""), changed)
    child = copy.deepcopy(parent)
    try:
        inert = rule(child.model, child_params, changed)
    except CannotInherit as exc:
        return None, Inheritance("fresh", str(exc), changed)
    child.params = {**parent.params, **child_params}
    return child, Inheritance("in_place", None, changed, tuple(inert))
