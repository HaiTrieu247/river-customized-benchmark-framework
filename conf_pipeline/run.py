"""Driver: one confStream ensemble over one fold; and the CLI around it.

The parent process enumerates (algo, fold, seed, arm) jobs, skips the ones
already in ``out/runs.jsonl`` (resume), and runs each in a child subprocess
with the hash seed pinned, an address-space limit and a timeout -- the same
isolation ``hpo_pipeline.build_matrix`` uses. The child streams its rows back
on stdout, one JSON object per line: ``kind == "window"`` rows for every
scored window and one ``kind == "run"`` summary row at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np

from benchmark.algorithms.registry import accepts_seed, get_algorithm
from benchmark.datasets.scaling import STREAM_SCALINGS, scale_stream
from benchmark.tuning import inherit as IH
from benchmark.tuning.cluster_identity import snapshot_labels
from benchmark.tuning.confstream import (
    LIFECYCLE_SCHEMA, SCORE_PARTITIONS, TIE_BREAKS, TIE_LEVELS, ConfStreamEnsemble, EnsembleConfig, WindowOutcome,
)
from benchmark.tuning.recluster import common_recluster, micro_centers
from benchmark.tuning.signals import NOISE_POLICIES, SIGNALS, check_signals
from benchmark.tuning.space import ParamSpace, SpaceContext
from benchmark.tuning.window import WindowBuffer, silhouette_status

from . import _common as C
from . import manifest as M
from .spaces import SPACES, clamp_init_buffers, distance_params, scaled_defaults, start_params


# --- the driver ---------------------------------------------------------------------

def batch_external(y, pred, metrics: tuple[str, ...]) -> dict:
    """External quality of one stream of (label, prediction) pairs, in one pass.

    River's streaming ARI/NMI keep a dense contingency table and their ``get``
    is quadratic in the number of distinct predicted labels; a clusterer that
    hands out fresh ids on every split (RepStream) reaches thousands within a
    few windows and turns every reading into seconds. scikit-learn's batch
    versions use a sparse table and stay linear, so the lagged stream is scored
    once, at the end.
    """
    from collections import Counter, defaultdict

    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    out: dict = {}
    n = len(y)
    if n == 0:
        return {m: None for m in metrics}
    ids = {}
    p = [ids.setdefault(v, len(ids)) for v in pred]
    yy = {}
    t = [yy.setdefault(v, len(yy)) for v in y]
    for m in metrics:
        if m == "ari":
            out[m] = float(adjusted_rand_score(t, p))
        elif m == "nmi":
            out[m] = float(normalized_mutual_info_score(t, p))
        elif m == "purity":
            per_cluster: dict = defaultdict(Counter)
            for a, b in zip(t, p):
                per_cluster[b][a] += 1
            out[m] = float(sum(max(c.values()) for c in per_cluster.values()) / n)
        else:
            out[m] = None
    return out


def _make_adapter_factory(algo: str, h: int, pinned: frozenset[str] = frozenset()):
    """Build one member's adapter; its initialisation buffer never exceeds the
    window ``h`` (``clamp_init_buffers``), whatever path its parameters took, except for a
    parameter the command pinned (``--pin``, E9): a pin is the experimenter's value and reaches
    the model as given (until 2026-11-12 it was recorded as given and clamped here).

    The driver clamps the parameters it records the same way (the starts, and
    every child through the ensemble's ``post_resolve``), so this is the
    guarantee, not the place the clamp becomes visible.
    """
    def make(params: dict, seed: int):
        kept = {k: params[k] for k in pinned if k in params}
        kw = {**clamp_init_buffers(algo, params, h), **kept}
        if accepts_seed(algo):
            kw.setdefault("seed", seed)
        return get_algorithm(algo, scaler=C.SCALER, **kw)
    return make


def external_defined(o: WindowOutcome) -> bool:
    """Whether the window ``o`` was scored on has enough true classes
    (``_common.MIN_TRUE_CLASSES``) for its external metrics to read anything;
    True when the window's classes are unknown."""
    return o.n_true_classes is None or o.n_true_classes >= C.MIN_TRUE_CLASSES


def _external(o: WindowOutcome) -> dict:
    """``o``'s per-window external metrics as ``{name_win: value}`` (the partition ``o.ari_basis``
    names) and the sequential ones as ``seq_<name>_win`` where they are kept apart, None on a window
    without enough true classes (``external_defined``)."""
    ok = external_defined(o)
    return {**{f"{k}_win": (v if ok else None) for k, v in o.window_metrics.items()},
            **{f"seq_{k}_win": (v if ok else None) for k, v in o.seq_window_metrics.items()}}


def _incumbent_fields(o: WindowOutcome, prefix: str = "") -> dict:
    return {
        f"{prefix}member_id": o.member_id,
        f"{prefix}score": o.score,
        f"{prefix}ari_all_win": o.ari_all,
        f"{prefix}defined": o.defined,
        f"{prefix}feasible": o.feasible,
        f"{prefix}feasible_reason": o.feasible_reason,
        f"{prefix}runtime_s": o.runtime_s,
        f"{prefix}runtime_ratio": o.runtime_ratio,
        f"{prefix}pred_sha": o.pred_sha,
        f"{prefix}memory_mb": o.memory_mb,
        f"{prefix}n_micro_clusters": o.n_micro_clusters,
        f"{prefix}n_macro_clusters": o.n_macro_clusters,
        f"{prefix}n_pred_labels": o.n_pred_labels,
        f"{prefix}n_sentinel": o.n_sentinel,
        f"{prefix}n_fallback": o.n_fallback,
        f"{prefix}n_none": o.n_none,
        f"{prefix}n_points_input": o.n_points_input,
        f"{prefix}n_points_scored": o.n_points_scored,
        f"{prefix}support_sha": o.support_sha,
        f"{prefix}n_points_external": o.n_points_external,
        f"{prefix}external_support_sha": o.external_support_sha,
        f"{prefix}silhouette_reason": o.silhouette_reason,
        f"{prefix}score_status": o.score_status,
        f"{prefix}error": o.error,
        f"{prefix}ari_basis": o.ari_basis,
        **{f"{prefix}{k}": v for k, v in _external(o).items()},
        f"{prefix}cmm_error": o.cmm_error,
    }


def _table_a_fields(lag_member, lag: WindowOutcome | None, buffer: WindowBuffer, eps: float) -> dict:
    """Table A: recluster the lagged member's own micro-cluster centres with a
    common k-means/DBSCAN, over this same window, so the reading is
    comparable across algorithms that use different offline reclusterers.

    ``lag_member`` is the live ``Member`` captured *before* this window's
    tournament (see the call site: the ensemble can evict it from ``active``
    this same window). A failure here -- the member missing entirely, a model
    whose introspection the framework does not yet cover, or a degenerate
    call into sklearn -- is recorded as ``lag_table_a_error`` on the row
    rather than raised, so it never kills the run: Table A is a diagnostic,
    not the protocol's own scoring.
    """
    table_a = {"ari_A_kmeans": None, "ari_A_dbscan": None, "ssq_micro": None, "n_micro_centers": None}
    error = None
    if lag is not None and lag.predictions is not None:
        if lag_member is None or lag_member.id != lag.member_id:
            error = f"lag member {lag.member_id} not found"
        else:
            try:
                mc = (
                    micro_centers(lag_member.adapter.model)
                    if (lag_member.adapter is not None and lag_member.error is None)
                    else None
                )
                table_a = common_recluster(
                    *(mc if mc is not None else (None, None, None)),
                    buffer.xs, buffer.ys, eps=eps,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
    if lag is not None and not external_defined(lag):
        # the centres and their SSQ need no labels; the ARIs of a one-class window read nothing
        table_a.update(ari_A_kmeans=None, ari_A_dbscan=None)
    return {**{f"lag_{k}": v for k, v in table_a.items()}, "lag_table_a_error": error}


#: The partitions ``--snapshot-eval`` reads for the lagged incumbent on each window: its sequential
#: labels (the ones ``lag_ari_win`` reads, scored here the same way as the snapshots), and the snapshots
#: of the model at the start of the window and once it has learned it.
SNAPSHOT_PARTS: tuple[str, ...] = ("seq", "pre", "post")


def _ari_between(a: list, b: list) -> float | None:
    from sklearn.metrics import adjusted_rand_score

    both = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(both) < 2:
        return None
    ia, ib = {}, {}
    return float(adjusted_rand_score([ia.setdefault(x, len(ia)) for x, _ in both],
                                     [ib.setdefault(y, len(ib)) for _, y in both]))


def snapshot_fields(parts: dict, buffer: WindowBuffer, metrics: tuple[str, ...]) -> dict:
    """``--snapshot-eval``'s readings of one window, keyed ``lag_snap_<part>_*``.

    ``parts`` maps ``SNAPSHOT_PARTS`` to the lagged incumbent's labels of the window's points (None where
    there was no lagged incumbent). ``seq`` is the sequential partition ``lag_ari_win`` reads; ``pre`` the
    partition of the model as it stood when the window began, every point labelled by that one state
    (out of sample, ``cluster_identity.snapshot_labels``); ``post`` the same once it has learned the window
    (in sample). All three are scored by one batch computation over the points with a true class and a
    label, None on a window with fewer than ``MIN_TRUE_CLASSES`` classes; the snapshots also get their
    classic silhouette, their number of labels and their ARI against the sequential labels."""
    ok = len({y for y in buffer.ys if y is not None}) >= C.MIN_TRUE_CLASSES
    seq = parts.get("seq")
    out: dict = {}
    for name in SNAPSHOT_PARTS:
        labels = parts.get(name)
        pre = f"lag_snap_{name}_"
        if labels is None or not ok:
            out.update({f"{pre}{m}_win": None for m in metrics})
        else:
            pairs = [(y, p) for y, p in zip(buffer.ys, labels) if y is not None and p is not None]
            ext = batch_external([y for y, _ in pairs], [p for _, p in pairs], metrics)
            out.update({f"{pre}{m}_win": v for m, v in ext.items()})
        if name == "seq":
            continue
        if labels is None:
            out.update({f"{pre}silhouette": None, f"{pre}silhouette_reason": None, f"{pre}n_labels": None,
                        f"{pre}vs_seq_ari": None})
            continue
        st = silhouette_status(buffer.xs, labels)
        out.update({f"{pre}silhouette": st.score if st.defined else None, f"{pre}silhouette_reason": st.reason,
                    f"{pre}n_labels": len({p for p in labels if p is not None}),
                    f"{pre}vs_seq_ari": _ari_between(labels, seq) if seq is not None else None})
    return out


def switch_cost(window_rows: list[dict]) -> float | None:
    """Spec 4.5: mean ``lag_ari_win`` on the windows whose ``incumbent_id``
    differs from the previous window's, minus the mean on the other windows.

    The first window has no previous one and counts as not switched; a window
    without a lagged reading (``lag_ari_win`` None, as on the first) is left
    out of both sides. None when either side has no reading -- a run that
    never switches has no switch cost, not a cost of 0.
    """
    switched, kept = [], []
    previous = None
    for i, row in enumerate(window_rows):
        current = row.get("incumbent_id")
        lag = row.get("lag_ari_win")
        if lag is not None:
            (switched if i > 0 and current != previous else kept).append(float(lag))
        previous = current
    if not switched or not kept:
        return None
    return float(np.mean(switched) - np.mean(kept))


def job_config(job: dict) -> EnsembleConfig:
    """The protocol's ensemble configuration of one job, before its arm changes it
    (``arm_config``); a field the job leaves out (the sweep's jobs) takes the child's default."""
    return EnsembleConfig(
        e_size=job["e_size"], e_test=job["e_test"], p_reset=job["p_reset"],
        runtime_factor=job["runtime_factor"], max_memory_mb=job["max_memory_mb"],
        max_micro_clusters=job["max_micro_clusters"],
        external_metrics=tuple(m for m in C.EXTERNAL_METRICS if m not in C.CMM_METRICS or job.get("cmm", True)),
        log_signals=tuple(job.get("log_signals") or ()),
        tie_break=job.get("tie_break") or "micro_clusters",
        signal_noise=job.get("signal_noise") or "label",
        shadow_size=int(job.get("shadow_size") or 0),
        # absent: a job planned before 2026-11-08, which scored the sequential labels
        score_partition=job.get("score_partition") or "sequential",
        # absent: a job planned before 2026-11-23, every child of which was built anew
        child_init=job.get("child_init") or "fresh",
    )


def arm_config(arm: str, cfg: EnsembleConfig, freeze_after_window: int | None) -> EnsembleConfig:
    """The ensemble configuration of one arm, derived from the protocol's ``cfg``.

    ``default``, ``oracle_static`` and ``sweep`` run one member that is never
    challenged (River's defaults, the oracle's point, one sweep point);
    ``confstream`` is the tuner as configured; ``random_online`` draws its
    children uniformly from the space; ``frozen_prefix`` tunes until
    ``freeze_after_window`` and keeps its incumbent from then on.
    """
    if arm in C.FIXED_ARMS:
        over = dict(e_size=1, e_test=0)
    elif arm == "confstream":
        over = {}
    elif arm == "random_online":
        over = dict(sampler="uniform")
    elif arm == "frozen_reinit":
        over = dict(freeze_after_window=freeze_after_window, reinit_after_freeze=True)
    elif arm in C.BRANCH_ARMS:
        over = dict(freeze_after_window=freeze_after_window, freeze_mode=C.BRANCH_ARMS[arm])
    elif arm in C.SIGNAL_ARMS or arm in C.DIAGNOSTIC_ARMS:
        over = dict(selection_signal=arm.removeprefix("confstream_"))
    elif arm == "frozen_prefix" or arm in C.MATCHED_ARMS:
        # the matched arm's sizes depend on the stream's length: run_ensemble scales them (C.matched_sizes)
        over = dict(freeze_after_window=freeze_after_window)
    else:
        raise ValueError(f"unknown arm {arm!r}; arms: {C.ARMS + C.OPTIONAL_ARMS + C.DIAGNOSTIC_ARMS + C.EXTRA_ARMS}")
    return EnsembleConfig(**{**cfg.__dict__, **over})


def run_ensemble(
    algo: str,
    space: ParamSpace,
    start: list[dict],
    dataset,
    fold: str,
    seed: int,
    arm: str,
    cfg: EnsembleConfig,
    h: int,
    n_samples: int | None = None,
    half_life_frac: float = C.HALF_LIFE_FRAC,
    lam: float | None = None,
    member_log: Path | None = None,
    scale_max_windows: int = C.SCALE_MAX_WINDOWS,
    progress=None,
    unit_override: dict | None = None,
    freeze_after_window: int | None = None,
    tail_from: int | None = None,
    config_id: int | None = None,
    params_override: dict | None = None,
    model_seed: int | None = None,
    calibration_seed: int | None = None,
    seed_fields: dict | None = None,
    lifecycle_log: Path | None = None,
    shadow_log: Path | None = None,
    prediction_log: Path | None = None,
    prefix_scaling: str | None = None,
    pins: dict | None = None,
    snapshot_eval: bool = False,
    stream_scaling: str | None = None,
    scaling_window: int | None = None,
) -> list[dict]:
    """Run one ensemble over ``dataset`` and return its window rows + summary row.

    ``stream_scaling`` (``benchmark.datasets.scaling``; None reads as ``none``, the rule of every run before
    2026-11-09) scales the stream itself before the distance unit, any model or any reading sees it, with a
    rolling window of ``scaling_window`` points (one window ``h`` when None); it excludes ``prefix_scaling``.

    ``snapshot_eval`` adds, for the lagged incumbent of every window, the evaluation of the coherent
    partitions one model state makes (``snapshot_fields``: ``lag_snap_*`` on the window rows, their
    means on the summary). It reads copies of the member and changes nothing the ensemble does.

    ``shadow_log`` receives the shadow members' rows (``EnsembleConfig.shadow_size``), apart from the
    member log, whose readers take every row for a member of the ensemble. ``prediction_log`` receives
    every member's per-point predictions on every window, one row per member-window (E1); it changes
    nothing the ensemble does. ``prefix_scaling="standard"`` standardises every feature with the mean
    and standard deviation of the first window, then holds them fixed (``PrefixStandardised``, E4): the
    distance unit and every model see the transformed coordinates. ``pins`` (E9, ``--pin``) sets
    constructor parameters on every member, the start and every child, after the initialisation buffers
    are capped: a value above ``h`` (HPStream's own 2 000-sample initialisation) is kept as given.

    Randomness: ``seed`` seeds the tuner's generator (every draw of the search); ``model_seed``
    is passed to every member's constructor (algorithms that take a seed), and is ``seed``
    itself when None; ``calibration_seed`` seeds the subsample the distance unit is estimated
    on, which draws from the tuner's generator when None. All three None-defaults together are
    the ``shared`` seed policy of the runs made before 2026-10-24, one job seed for everything.
    ``seed_fields`` is merged into every row (and member row), e.g. the policy and each seed.
    ``lifecycle_log`` receives the ensemble's lifecycle events (births, challenges, decisions, the
    freeze; ``confstream.LIFECYCLE_SCHEMA``), one JSON row each with the job's fields; the summary
    counts them whether or not they are written.

    ``unit_override`` replaces the start by a point of the unit cube: a
    dimension it leaves out keeps the start's *unit* value --
    ``space.unit_point(start, ctx)``, i.e. the start clamped into the space --
    not the raw River value the start resolves to. It is resolved once the
    distance unit is known. ``params_override`` replaces the start by exactly
    these constructor parameters instead (a configuration another run settled
    on, see ``sweep.incumbent_candidates``); the two are exclusive.
    ``freeze_after_window`` (default
    ``FREEZE_AFTER_WINDOW``) is where ``frozen_prefix`` stops tuning, and where
    every arm's tail metrics start ``_common.POST_FREEZE_LAG`` windows later (``_common.tail_start``),
    unless ``tail_from`` says otherwise.

    Every member -- start, ``unit_override`` point or child -- has its
    initialisation buffer (``n_samples_init``, ``chunk_size``) capped at ``h``
    by ``clamp_init_buffers`` before its parameters are recorded and its model
    is built: a member that buffers the whole window predicts one label and
    has no partition to be scored on.
    """
    t_start = time.perf_counter()
    if freeze_after_window is None:
        freeze_after_window = C.FREEZE_AFTER_WINDOW
    if tail_from is None:
        tail_from = C.tail_start(freeze_after_window)
    cfg = arm_config(arm, cfg, freeze_after_window)
    if unit_override and params_override:
        raise ValueError("give unit_override or params_override, not both")
    if unit_override:
        unknown = sorted(set(unit_override) - set(space.names))
        if unknown:
            raise ValueError(f"unit_override names {unknown}, not dimensions of {space.names}")
    rng = np.random.default_rng(seed)
    calibration_rng = rng if calibration_seed is None else np.random.default_rng(calibration_seed)
    if model_seed is None:
        model_seed = seed
    if prefix_scaling not in (None, "none", *PREFIX_SCALINGS):
        raise ValueError(f"prefix_scaling must be one of {('none',) + PREFIX_SCALINGS}, got {prefix_scaling!r}")
    scaled_stream = None
    if prefix_scaling not in (None, "none") and stream_scaling not in (None, "none"):
        raise ValueError("give prefix_scaling or stream_scaling, not both: each is a scaling of the whole stream")
    if prefix_scaling not in (None, "none"):
        dataset = scaled_stream = PrefixStandardised(dataset, h)
    rolled = None
    if stream_scaling not in (None, "none"):
        scaling_window = C.scaling_window(scaling_window, h)
        dataset = rolled = scale_stream(dataset, stream_scaling, scaling_window)

    try:
        length = len(dataset)
    except TypeError:
        length = None
    total = min(n_samples, length) if n_samples is not None and length is not None else (n_samples or length)
    n_windows_total = (total // h) if total else None
    if lam is None:
        if n_windows_total is None:
            raise ValueError("lam must be given when the stream length is unknown")
        lam = C.lambda_for(n_windows_total, half_life_frac)
    cfg = EnsembleConfig(**{**cfg.__dict__, "lam": lam})
    matched = None
    if arm in C.MATCHED_ARMS and n_windows_total is None:
        raise ValueError(f"{arm} needs the stream's length to match confstream's budget")

    base = {"algo": algo, "fold": fold, "seed": seed, "arm": arm, "config_id": config_id, **(seed_fields or {}),
            #: The partition every ``*_win`` external reading reads (``WindowOutcome.ari_basis``).
            "ari_basis": "snapshot_pre" if cfg.score_partition == "snapshot" else "sequential"}
    ensemble: ConfStreamEnsemble | None = None
    calibration: list[WindowBuffer] = []
    s_online = 0.0
    d = None
    buffer = WindowBuffer(h)
    window_index = 0
    n_seen = 0
    window_rows: list[dict] = []
    #: The lagged stream: what a user running the incumbent would have seen.
    lag_y: list = []
    lag_pred: list = []
    last_incumbent_id = None
    n_switches = 0
    n_scored_lag = 0
    frozen_at_window: int | None = None
    frozen_idx: int | None = None
    scaled_params: dict | None = None
    calibration_s = 0.0
    win_t0 = time.perf_counter()
    #: The start as River's defaults give it, before ``scaled_default`` rescales it.
    baseline_start = dict(start[0]) if start else None
    births: dict[str, int] = {}
    #: Under child_init inherit: the evolutionary children by path, why a child fell back to a fresh model, and the
    #: parameters a child changed without effect on the copied state (``inherit.Inheritance``).
    births_init: dict[str, int] = {}
    inherit_reasons: dict[str, int] = {}
    inert_params: dict[str, int] = {}
    n_births = n_births_ok = 0
    member_status: dict[str, int] = {}
    #: Every member-window's sequential partition (``silhouette_reason``; ``none`` for a member that
    #: raised, which read no partition) whatever the caps did, and the same crossed with feasibility
    #: (``"<reason>|<feasible or the cap>"``): partition validity is read from these, never from the
    #: score status, where a cap takes precedence over an undefined partition.
    member_reasons: dict[str, int] = {}
    member_reason_feasibility: dict[str, int] = {}
    decided_by: dict[str, int] = {}
    #: Member-windows with a sentinel or fallback prediction, with a snapshot reading (``stability`` on),
    #: and with a diagnostic that failed: what the coverage tables count against ``n_member_evaluations``.
    diag_counts = {"sentinel": 0, "fallback": 0, "snapshot": 0, "stability": 0, "diag_error": 0}

    def log_lifecycle() -> None:
        """Count the ensemble's new events, and write them when a lifecycle log is asked for."""
        nonlocal n_births, n_births_ok
        for event in ensemble.drain_events():
            if event["event"] == "birth":
                n_births += 1
                n_births_ok += event["error"] is None
                births[event["origin"]] = births.get(event["origin"], 0) + 1
                if "init" in event:
                    births_init[event["init"]] = births_init.get(event["init"], 0) + 1
                    if event["init_reason"] is not None:
                        inherit_reasons[event["init_reason"]] = inherit_reasons.get(event["init_reason"], 0) + 1
                    for p in event["inert"]:
                        inert_params[p] = inert_params.get(p, 0) + 1
            if lifecycle_log is not None:
                C.append_jsonl(lifecycle_log, {"kind": "lifecycle", "schema": LIFECYCLE_SCHEMA, **base, **event})

    def log_members(report) -> float:
        """Write the window's member rows (and its shadow and prediction rows, when asked for); the
        seconds it took."""
        if member_log is None and shadow_log is None and prediction_log is None:
            return 0.0
        t0 = time.perf_counter()
        if member_log is not None:
            for o in report.outcomes:
                C.append_jsonl(member_log, {**base, **o.to_dict(), **_external(o)})
        if shadow_log is not None:
            for o in report.shadow_outcomes:
                C.append_jsonl(shadow_log, {**base, **o.to_dict(), **_external(o)})
        if prediction_log is not None:
            for o in list(report.outcomes) + list(report.shadow_outcomes):
                C.append_jsonl(prediction_log, {
                    **base, "window": report.window_index, "member_id": o.member_id, "is_test": o.is_test,
                    "is_shadow": o.is_shadow, "pred_sha": o.pred_sha,
                    "predictions": list(o.predictions) if o.predictions is not None else None,
                })
        return time.perf_counter() - t0

    for x, y in dataset:
        if n_samples is not None and n_seen >= n_samples:
            break
        buffer.push(x, y)
        n_seen += 1
        if not buffer.is_full:
            continue

        if ensemble is None:
            # Calibration: the distance unit, then the ensemble, then a replay.
            t_cal = time.perf_counter()
            calibration.append(buffer)
            xs_all = [x for b in calibration for x in b.xs]
            s_online = C.estimate_scale(xs_all, calibration_rng)
            d = len(buffer.xs[0])
            if s_online > 0 or len(calibration) >= scale_max_windows:
                ctx = SpaceContext(s=s_online if s_online > 0 else None, d=d)
                if params_override:
                    start = [dict(params_override)]
                elif unit_override:
                    start = [space.resolve({**space.unit_point(start[0], ctx), **unit_override}, ctx)]
                elif arm == "scaled_default":
                    scaled, scaled_params = scaled_defaults(algo, start[0], s_online)
                    start = [scaled]
                pinned = dict(pins or {})
                start = [{**clamp_init_buffers(algo, p, h), **pinned} for p in start]
                if arm in C.MATCHED_ARMS:
                    # scored windows are numbered from len(calibration); the freeze window is the last prefix one
                    n_scored = n_windows_total - len(calibration)
                    n_prefix = freeze_after_window - len(calibration) + 1
                    e_m, c_m, k = C.matched_sizes(n_scored, n_prefix, cfg.e_size, cfg.e_test)
                    matched = {"budget_factor": k, "budget_e_size": e_m, "budget_e_test": c_m,
                               "budget_reference_e_size": cfg.e_size, "budget_reference_e_test": cfg.e_test,
                               "budget_target_evaluations": C.evaluations(n_scored, n_scored, cfg.e_size,
                                                                          cfg.e_test, frozen=False),
                               "budget_planned_evaluations": C.evaluations(n_scored, n_prefix, e_m, c_m,
                                                                           frozen=True)}
                    cfg = EnsembleConfig(**{**cfg.__dict__, "e_size": e_m, "e_test": c_m})
                ensemble = ConfStreamEnsemble(
                    space=space, ctx=ctx, make_adapter=_make_adapter_factory(algo, h, frozenset(pinned)),
                    start_params=start, config=cfg, rng=rng, seed=model_seed,
                    post_resolve=lambda params: {**clamp_init_buffers(algo, params, h), **pinned},
                    keep_predictions=prediction_log is not None,
                    # a pinned init buffer may lie outside the space's choices (E9): its start sits at the
                    # clamped value in the unit cube, and every model is still built with the pin
                    unit_view=lambda params: clamp_init_buffers(algo, params, h),
                )
                ensemble.initialise(calibration[0], window_index=0)
                for extra in calibration[1:]:
                    ensemble.replay(extra)
                window_index = len(calibration) - 1
                log_lifecycle()
            calibration_s += time.perf_counter() - t_cal
            buffer = WindowBuffer(h)
            window_index += 1
            win_t0 = time.perf_counter()
            continue

        # Captured *before* this window's tournament: `process_window` may
        # replace the previous incumbent in `ensemble.active` this same
        # window (a challenger can win against it as a victim), at which
        # point `ensemble.find(lag.member_id)` afterwards would come back
        # empty even though the member trained on this window just fine.
        # `last_incumbent_id` here still holds last window's incumbent id --
        # `ensemble`'s own bookkeeping updates it to the same value at the
        # same points in the loop, so this is the live Member as it stood
        # right after being scored and trained on this window, whether or
        # not it survives into the next one.
        lag_member = ensemble.find(last_incumbent_id) if last_incumbent_id is not None else None
        snap_parts, snap_s = None, 0.0
        if snapshot_eval:
            t_snap = time.perf_counter()
            snap_parts = {"seq": None, "pre": None, "post": None}
            if lag_member is not None and lag_member.error is None:
                snap_parts["pre"] = snapshot_labels(lag_member.adapter, buffer.xs)
            snap_s += time.perf_counter() - t_snap
        report = ensemble.process_window(buffer, window_index)
        wall = time.perf_counter() - win_t0
        log_s = log_members(report)
        log_lifecycle()
        counts = report.status_counts
        for k, v in counts.items():
            member_status[k] = member_status.get(k, 0) + v
        for o in report.outcomes:
            reason = o.silhouette_reason or "none"
            member_reasons[reason] = member_reasons.get(reason, 0) + 1
            joint = f"{reason}|{'feasible' if o.feasible else o.feasible_reason}"
            member_reason_feasibility[joint] = member_reason_feasibility.get(joint, 0) + 1
            diag_counts["sentinel"] += bool(o.n_sentinel)
            diag_counts["fallback"] += bool(o.n_fallback)
            diag_counts["snapshot"] += o.snapshot.get("snap_silhouette_reason") is not None
            diag_counts["stability"] += o.signals.get("stability") is not None
            diag_counts["diag_error"] += o.diag_error is not None
        if report.decision.get("decided_by"):
            decided_by[report.decision["decided_by"]] = decided_by.get(report.decision["decided_by"], 0) + 1
        inc = report.incumbent
        if last_incumbent_id is not None and inc.member_id != last_incumbent_id:
            n_switches += 1
        last_incumbent_id = inc.member_id

        lag = report.lag
        if lag is not None and lag.predictions is not None:
            n_scored_lag += 1
            for yy, yp in zip(buffer.ys, lag.predictions):
                if yy is not None and yp is not None:
                    lag_y.append(yy)
                    lag_pred.append(yp)

        t_a = time.perf_counter()
        table_a_fields = _table_a_fields(lag_member, lag, buffer, C.TABLE_A_EPS_FACTOR * s_online)
        table_a_s = time.perf_counter() - t_a
        snap_fields: dict = {}
        if snap_parts is not None:
            t_snap = time.perf_counter()
            same = lag is not None and lag_member is not None and lag.member_id == lag_member.id
            if not same:
                snap_parts["pre"] = None
            else:
                snap_parts["seq"] = lag.predictions
                if lag_member.error is None:
                    snap_parts["post"] = snapshot_labels(lag_member.adapter, buffer.xs)
            snap_fields = snapshot_fields(
                snap_parts, buffer, tuple(m for m in cfg.external_metrics if m not in C.CMM_METRICS))
            snap_s += time.perf_counter() - t_snap
            snap_fields["snapshot_runtime_s"] = snap_s

        row = {
            "kind": "window", **base, "window": window_index,
            "start": n_seen - h, "end": n_seen - 1, "n_samples_cap": n_samples,
            "incumbent_id": inc.member_id, "params": inc.params,
            **_incumbent_fields(inc),
            **(_incumbent_fields(lag, "lag_") if lag is not None else
               {"lag_member_id": None, "lag_score": None, "lag_defined": None, "lag_pred_sha": None}),
            **table_a_fields,
            **snap_fields,
            "n_true_classes": inc.n_true_classes,
            "majority_class_share": inc.majority_class_share,
            "external_defined": external_defined(inc),
            "n_active": report.n_active, "n_feasible": report.n_feasible,
            "n_tested": report.n_tested, "n_accepted": report.n_accepted,
            "n_discarded": report.n_discarded, "n_spawned": report.n_spawned,
            "n_reset": report.n_reset,
            "ensemble_runtime_s": report.ensemble_runtime_s, "wall_s": wall,
            #: Spec 2026-11-12, 12.8: the models' time split into predicting and learning, and the memory of
            #: all the window's models together.
            "ensemble_predict_s": report.ensemble_predict_s, "ensemble_learn_s": report.ensemble_learn_s,
            "ensemble_memory_mb": report.ensemble_memory_mb,
            "signals_runtime_s": report.signals_runtime_s,
            "cmm_runtime_s": report.cmm_runtime_s,
            #: The rest of the window's time, apart from the models' (``ensemble_runtime_s``):
            #: the silhouettes, building and warm-starting the next test set, Table A and the
            #: member log. ``wall_s`` ends before the last two.
            "scoring_runtime_s": report.scoring_runtime_s, "spawn_runtime_s": report.spawn_runtime_s,
            "table_a_runtime_s": table_a_s, "log_runtime_s": log_s,
            **{f"cmm_{k}": v for k, v in report.cmm_window.items()},
            "frozen": report.frozen,
            #: The window's members per ``confstream.SCORE_STATUSES`` (the member-window denominator of
            #: the invalid-partition rates), how the incumbent was named, and the children that failed.
            "status_counts": counts,
            "decided_by": report.decision.get("decided_by"), "n_top_ties": report.decision.get("n_top_ties"),
            "n_evaluated": report.decision.get("n_evaluated"), "n_evaluated_ok": report.decision.get("n_evaluated_ok"),
            "n_birth_errors": report.n_birth_errors,
        }
        if cfg.shadow_size > 0:
            row.update(n_shadow=len(report.shadow_outcomes), shadow_runtime_s=report.shadow_runtime_s)
        if report.frozen and frozen_at_window is None:
            frozen_at_window, frozen_idx = window_index, len(window_rows)
        window_rows.append(row)
        if progress is not None:
            progress(window_index, n_windows_total, row)
        buffer = WindowBuffer(h)
        window_index += 1
        win_t0 = time.perf_counter()

    if ensemble is None:
        return [{
            "kind": "run", **base, "status": "error", "unit_override": unit_override,
            "params_override": params_override, "n_samples_cap": n_samples, "error": f"stream shorter than one window (h={h}, seen {n_seen})",
        }]

    def _mean(key, rows=window_rows):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    def _median(key):
        vals = [r[key] for r in window_rows if r.get(key) is not None]
        return float(np.median(vals)) if vals else None

    lag_rows = [r for r in window_rows if r.get("lag_score") is not None]
    #: The evaluation region every arm shares: windows from ``tail_from`` on.
    tail = [r for r in lag_rows if r["window"] >= tail_from]
    inc_runtime = sum(r["runtime_s"] for r in window_rows)
    ens_runtime = sum(r["ensemble_runtime_s"] for r in window_rows)
    summary = {
        "kind": "run", **base, "status": "ok",
        "n_samples": n_seen, "n_samples_cap": n_samples, "h": h, "n_windows": len(window_rows),
        "n_calibration_windows": len(calibration), "d": d, "s_online": s_online,
        "drift_points": list(C.drift_points(fold, n_samples)),
        "lam": lam, "half_life_frac": half_life_frac,
        # the protocol's sizes; the matched arm's own sizes before the freeze are its budget_* fields
        "e_size": matched["budget_reference_e_size"] if matched else cfg.e_size,
        "e_test": matched["budget_reference_e_test"] if matched else cfg.e_test, "p_reset": cfg.p_reset,
        **(matched or {}),
        #: Models evaluated over the run (the budget ``frozen_prefix_matched`` is matched on).
        "n_evaluated_total": int(sum(r.get("n_evaluated") or 0 for r in window_rows)),
        "runtime_factor": cfg.runtime_factor, "max_memory_mb": cfg.max_memory_mb,
        "max_micro_clusters": cfg.max_micro_clusters,
        "start_params": start[0], "final_params": window_rows[-1]["params"] if window_rows else None,
        "wall_s": time.perf_counter() - t_start,
        "ensemble_runtime_s": ens_runtime,
        "ensemble_predict_s": sum(r.get("ensemble_predict_s") or 0.0 for r in window_rows),
        "ensemble_learn_s": sum(r.get("ensemble_learn_s") or 0.0 for r in window_rows),
        "ensemble_memory_mb_peak": max((r.get("ensemble_memory_mb") or 0.0 for r in window_rows), default=None),
        "incumbent_runtime_s": inc_runtime,
        "incumbent_throughput_sps": (len(window_rows) * h / inc_runtime) if inc_runtime > 0 else None,
        #: Spec 4.5: what tuning costs on top of running the incumbent alone (1.0 for one member).
        "tuning_overhead": (ens_runtime / inc_runtime) if inc_runtime > 0 else None,
        "score_mean": _mean("score"), "score_median": _median("score"),
        "lag_score_mean": _mean("lag_score"), "lag_score_median": _median("lag_score"),
        "lag_ari_win_mean": _mean("lag_ari_win"), "lag_ari_win_median": _median("lag_ari_win"),
        #: Under the snapshot rule ``lag_ari_win`` reads the lagged incumbent's snapshot; these keep the
        #: sequential reading of the same windows beside it (None under the sequential rule).
        "lag_seq_ari_win_mean": _mean("lag_seq_ari_win"), "lag_seq_ari_win_tail_mean": _mean("lag_seq_ari_win", tail),
        "lag_seq_nmi_win_mean": _mean("lag_seq_nmi_win"),
        "lag_nmi_win_mean": _mean("lag_nmi_win"), "lag_purity_win_mean": _mean("lag_purity_win"),
        "lag_cmm_win_mean": _mean("lag_cmm_win"), "lag_cmm_win_tail_mean": _mean("lag_cmm_win", tail),
        "lag_cmm_strict_win_mean": _mean("lag_cmm_strict_win"),
        "lag_cmm_strict_win_tail_mean": _mean("lag_cmm_strict_win", tail),
        #: MOA's class analysis: merged classes over classes, and the points no other class's sphere holds.
        "cmm_ca_separability_mean": _mean("cmm_ca_separability"), "cmm_ca_model_mean": _mean("cmm_ca_model"),
        #: CMM never stops a run either; the lagged windows it failed on, and the first message.
        "lag_cmm_error_share": (
            sum(1 for r in lag_rows if r.get("lag_cmm_error") is not None) / len(lag_rows) if lag_rows else None
        ),
        "lag_cmm_first_error": next((r["lag_cmm_error"] for r in lag_rows if r.get("lag_cmm_error")), None),
        "tail_from": tail_from,
        #: The freeze window the tail is counted from (``_common.tail_start``), whatever the arm.
        "tail_freeze_window": freeze_after_window,
        "lag_ari_win_tail_mean": _mean("lag_ari_win", tail),
        #: Spec 2026-11-12, 4.3: ARI on every labelled window (single-class ones included), and the second
        #: external metric over the same region as the primary one.
        "lag_ari_all_win_tail_mean": _mean("lag_ari_all_win", tail),
        "lag_nmi_win_tail_mean": _mean("lag_nmi_win", tail),
        "lag_purity_win_tail_mean": _mean("lag_purity_win", tail),
        "lag_score_tail_mean": _mean("lag_score", tail),
        "lag_ari_A_kmeans_mean": _mean("lag_ari_A_kmeans"),
        "lag_ari_A_dbscan_mean": _mean("lag_ari_A_dbscan"),
        "lag_ssq_micro_mean": _mean("lag_ssq_micro"),
        "lag_n_micro_centers_mean": _mean("lag_n_micro_centers"),
        "lag_ari_A_kmeans_tail_mean": _mean("lag_ari_A_kmeans", tail),
        "lag_ari_A_dbscan_tail_mean": _mean("lag_ari_A_dbscan", tail),
        #: Table A is a diagnostic that never kills the run; its failures are counted here.
        "lag_table_a_error_share": (
            sum(1 for r in lag_rows if r.get("lag_table_a_error") is not None) / len(lag_rows)
            if lag_rows else None
        ),
        "lag_table_a_first_error": next(
            (r["lag_table_a_error"] for r in lag_rows if r.get("lag_table_a_error") is not None), None
        ),
        "lag_n_scored": len(lag_y),
        #: Windows behind the lagged means: a window with one true class has no reading.
        "lag_ari_n_windows": sum(1 for r in window_rows if r.get("lag_ari_win") is not None),
        "lag_ari_n_windows_tail": sum(1 for r in tail if r.get("lag_ari_win") is not None),
        "n_single_class_windows": sum(1 for r in window_rows if not r["external_defined"]),
        "lag_undefined_share": (
            sum(1 for r in lag_rows if not r["lag_defined"]) / len(lag_rows) if lag_rows else None
        ),
        "lag_infeasible_share": (
            sum(1 for r in lag_rows if not r["lag_feasible"]) / len(lag_rows) if lag_rows else None
        ),
        "lag_n_pred_labels_mean": _mean("lag_n_pred_labels"),
        "lag_n_macro_clusters_mean": _mean("lag_n_macro_clusters"),
        "lag_memory_mb_peak": max((r["lag_memory_mb"] or 0.0) for r in lag_rows) if lag_rows else None,
        "lag_n_sentinel_total": sum(r["lag_n_sentinel"] or 0 for r in lag_rows),
        "n_switches": n_switches,
        "switch_cost": switch_cost(window_rows),
        "n_accepted_total": sum(r["n_accepted"] for r in window_rows),
        "n_reset_total": sum(r["n_reset"] for r in window_rows),
        "single_class_window_share": (
            sum(1 for r in window_rows if (r["n_true_classes"] or 0) <= 1) / len(window_rows)
            if window_rows else None
        ),
        "sampler": cfg.sampler,
        "selection_signal": cfg.selection_signal,
        "score_partition": cfg.score_partition,
        "log_signals": list(cfg.log_signals),
        #: Seconds spent on the signals beyond the silhouette, the cost of logging or selecting by them.
        "signals_runtime_s": float(sum(r["signals_runtime_s"] for r in window_rows)),
        #: Seconds spent on CMM over every member, part of ``wall_s`` and of no member's runtime.
        "cmm_runtime_s": float(sum(r["cmm_runtime_s"] for r in window_rows)),
        #: Where the rest of ``wall_s`` went: the calibration windows (distance unit, the first
        #: members, their replay), the silhouettes, the test sets' builds and warm starts,
        #: Table A and the member log (``signals_runtime_s`` and ``cmm_runtime_s`` above).
        "calibration_runtime_s": calibration_s,
        "scoring_runtime_s": float(sum(r["scoring_runtime_s"] for r in window_rows)),
        "spawn_runtime_s": float(sum(r["spawn_runtime_s"] for r in window_rows)),
        "table_a_runtime_s": float(sum(r["table_a_runtime_s"] for r in window_rows)),
        "log_runtime_s": float(sum(r["log_runtime_s"] for r in window_rows)),
        "freeze_after_window": cfg.freeze_after_window,
        "reinit_after_freeze": cfg.reinit_after_freeze,
        "tie_break": cfg.tie_break,
        "frozen_at_window": frozen_at_window,
        "frozen_params": window_rows[frozen_idx]["params"] if frozen_idx is not None else None,
        "unit_override": unit_override,
        "params_override": params_override,
        #: ``scaled_default``: each distance parameter's default, the unit and their product.
        "scaled_params": scaled_params,
        #: E1's record: River's start before scaling, and which distance parameters the scaling
        #: actually moved (a zero default, BIRCH's ``threshold``, stays put).
        "baseline_params": baseline_start,
        "scaled_changed": sorted(k for k, v in (scaled_params or {}).items() if v["value"] != v["default"])
        if scaled_params is not None else None,
        "scaled_unchanged": sorted(k for k, v in (scaled_params or {}).items() if v["value"] == v["default"])
        if scaled_params is not None else None,
        #: What the ensemble did: members built (the starts, their offspring and every child) and how
        #: many of them built and warm-started without error, per origin; member evaluations (every
        #: member scored on every window) and those that ran; every member-window per score status.
        "n_births": n_births, "n_births_ok": n_births_ok, "births_by_origin": births,
        "n_member_evaluations": int(sum(member_status.values())),
        "n_member_evaluations_ok": int(sum(member_status.values()) - member_status.get("member_error", 0)),
        "member_status_counts": member_status,
        "member_silhouette_reason_counts": member_reasons,
        "member_reason_feasibility_counts": member_reason_feasibility,
        "n_member_windows_sentinel": diag_counts["sentinel"], "n_member_windows_fallback": diag_counts["fallback"],
        "n_member_windows_snapshot": diag_counts["snapshot"], "n_member_windows_stability": diag_counts["stability"],
        "n_member_windows_diag_error": diag_counts["diag_error"],
        "lag_score_status_counts": _counts(r.get("lag_score_status") for r in lag_rows),
        "lag_silhouette_reason_counts": _counts(r.get("lag_silhouette_reason") for r in lag_rows),
        "decided_by_counts": decided_by,
        #: The incumbent's key, level by level (``confstream.TIE_LEVELS``); runtime never enters it
        #: under ``micro_clusters``. A member whose micro-cluster count is unknown counts 0.
        "tie_break_rule": list(TIE_LEVELS[cfg.tie_break]),
        "child_init": cfg.child_init,
        **({"births_by_init": births_init, "inherit_reasons": inherit_reasons, "inert_params": inert_params}
           if cfg.child_init == "inherit" else {}),
        "lifecycle_schema": LIFECYCLE_SCHEMA if lifecycle_log is not None else None,
        #: E10: the cost per observation, from each window's measured time divided by its size (window
        #: means, so not the tail of single predictions), for the incumbent alone and for the ensemble.
        **_per_observation_ms(window_rows, h),
    }
    if cfg.freeze_mode != "single":
        summary["freeze_mode"] = cfg.freeze_mode
    if cfg.shadow_size > 0:
        summary.update(shadow_size=cfg.shadow_size,
                       shadow_runtime_s=float(sum(r.get("shadow_runtime_s", 0.0) for r in window_rows)))
    if scaled_stream is not None:
        summary.update(prefix_scaling=prefix_scaling, prefix_scaling_stats=scaled_stream.summary())
    summary["stream_scaling"] = stream_scaling or "none"
    if rolled is not None:
        summary.update(scaling_window=scaling_window, stream_scaling_stats=rolled.summary())
    if prediction_log is not None:
        summary["prediction_log"] = True
    if pins:
        summary["pins"] = dict(pins)
        # what the start model was built with: the recorded start, the pin applied as given
        summary["constructor_params"] = {**summary.get("start_params", {}), **dict(pins)}
    if snapshot_eval:
        summary["snapshot_eval"] = True
        summary["snapshot_runtime_s"] = float(sum(r.get("snapshot_runtime_s", 0.0) for r in window_rows))
        for name in SNAPSHOT_PARTS:
            for m in ("ari", "nmi"):
                key = f"lag_snap_{name}_{m}_win"
                summary[f"{key}_mean"] = _mean(key)
                summary[f"{key}_tail_mean"] = _mean(key, tail)
            if name != "seq":
                summary[f"lag_snap_{name}_silhouette_mean"] = _mean(f"lag_snap_{name}_silhouette")
                summary[f"lag_snap_{name}_vs_seq_ari_mean"] = _mean(f"lag_snap_{name}_vs_seq_ari")
    return [*window_rows, summary]


def _per_observation_ms(window_rows: list[dict], h: int) -> dict:
    """Median, 95th and 99th percentile over windows of the milliseconds per observation, for the
    incumbent (``runtime_s``) and the whole ensemble (``ensemble_runtime_s``)."""
    out = {}
    for name, key in (("incumbent", "runtime_s"), ("ensemble", "ensemble_runtime_s")):
        vals = np.asarray([r[key] for r in window_rows if r.get(key) is not None], dtype=float) * 1000.0 / h
        for q in (50, 95, 99):
            out[f"{name}_ms_per_obs_p{q}"] = float(np.percentile(vals, q)) if len(vals) else None
    return out


#: Stream-level preprocessing fitted on the first window and then held fixed (E4).
PREFIX_SCALINGS: tuple[str, ...] = ("standard",)


class PrefixStandardised:
    """A stream whose numeric features are standardised with the mean and the (population) standard
    deviation of its first ``h`` samples, then held fixed for the rest of the stream (E4): the
    transformation uses no observation after the first window. A feature that is constant on that
    window is centred and keeps unit scale; a key the first window never held, and any non-numeric
    value, passes through unchanged and is counted (``summary``). Every model and the distance unit
    ``s`` see the transformed coordinates; the labels are untouched."""

    def __init__(self, dataset, h: int):
        self.dataset, self.h = dataset, int(h)
        self.mean: dict | None = None
        self.scale: dict | None = None
        self.n_constant = 0
        self.n_passthrough = 0

    def __len__(self):
        return len(self.dataset)

    def _fit(self, head) -> None:
        cols: dict[str, list[float]] = {}
        for x, _ in head:
            for k, v in x.items():
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                    cols.setdefault(k, []).append(float(v))
        self.mean, self.scale = {}, {}
        for k, vals in cols.items():
            arr = np.asarray(vals, dtype=float)
            sd = float(arr.std())
            self.mean[k] = float(arr.mean())
            self.scale[k] = sd if sd > 0 else 1.0
            self.n_constant += sd <= 0

    def transform(self, x: dict) -> dict:
        out = {}
        for k, v in x.items():
            if k in self.mean and isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                out[k] = (float(v) - self.mean[k]) / self.scale[k]
            else:
                out[k] = v
                self.n_passthrough += 1
        return out

    def __iter__(self):
        from itertools import chain, islice

        it = iter(self.dataset)
        head = list(islice(it, self.h))
        self._fit(head)
        for x, y in chain(head, it):
            yield self.transform(x), y

    def fit_sha(self) -> str | None:
        """A hash of the statistics fitted on the first window (feature -> mean, scale): two runs with the same hash
        read the same transformation. None before the stream is read."""
        if self.mean is None:
            return None
        blob = json.dumps({"mean": self.mean, "scale": self.scale}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def summary(self) -> dict:
        return {"fitted_on_samples": self.h, "n_features": len(self.mean or {}),
                "n_constant_features": int(self.n_constant), "n_passthrough_values": int(self.n_passthrough),
                "fit_sha": self.fit_sha()}


def _counts(values) -> dict:
    out: dict = {}
    for v in values:
        key = "none" if v is None else str(v)
        out[key] = out.get(key, 0) + 1
    return out


# --- CLI: parent + child -------------------------------------------------------------

def _accepts_seed(algo: str) -> bool:
    try:
        return accepts_seed(algo)
    except KeyError:
        return False


def job_seeds(algo: str, arm: str, policy: str, seeds=(), tuner_seeds=(), model_seed: int | None = None,
              fixed_model_seeds=(), per_run: bool = False) -> list[dict]:
    """The runs of (``algo``, ``arm``), one dict per run: ``seed`` (its index within the arm), ``tuner_seed``,
    ``model_seed`` (docs/superpowers/specs/2026-10-24-seed-split-design.md, section 4).

    ``shared``: one run per job seed, which seeds the tuner and, for an algorithm that takes one, the
    model. ``split``: an arm that tunes runs once per tuner seed, its models on ``model_seed``; a fixed
    configuration draws nothing from a tuner, so it runs once per fixed model seed when the algorithm
    takes a seed, and once at all when it is deterministic (another run would repeat it exactly).
    """
    seeded = _accepts_seed(algo)
    if policy == "shared":
        return [{"seed": s, "tuner_seed": s, "model_seed": s if seeded else None} for s in seeds]
    if policy != "split":
        raise ValueError(f"seed policy must be one of {C.SEED_POLICIES}, got {policy!r}")
    if arm in C.FIXED_ARMS:
        if per_run:
            # one run per realisation (--data-seed per_run): the data differ, so even a deterministic
            # algorithm repeats nothing; ``seed`` names the realisation, as it does for the arms that tune
            return [{"seed": t, "tuner_seed": None, "model_seed": m}
                    for t in tuner_seeds for m in (fixed_model_seeds if seeded else [None])]
        if not seeded:
            return [{"seed": None, "tuner_seed": None, "model_seed": None}]
        return [{"seed": m, "tuner_seed": None, "model_seed": m} for m in fixed_model_seeds]
    return [{"seed": t, "tuner_seed": t, "model_seed": model_seed if seeded else None} for t in tuner_seeds]


def seed_fields(job: dict) -> dict:
    """What a job's rows record about its randomness. A job dict that predates the split (the sweep's
    under the shared policy, a hand-made one) reads as the shared policy."""
    policy = job.get("seed_policy") or "shared"
    if policy == "shared" and "tuner_seed" not in job:
        return {"seed": job["seed"], "seed_policy": "shared", "tuner_seed": job["seed"],
                "model_seed": job["seed"] if _accepts_seed(job["algo"]) else None, "calibration_seed": None}
    out = {"seed": job["seed"], "seed_policy": policy, "tuner_seed": job.get("tuner_seed"),
           "model_seed": job.get("model_seed"), "calibration_seed": job.get("calibration_seed")}
    if job.get("data_seed_mode") == C.DATA_SEED_PER_RUN and job.get("data_seed") is not None:
        # every row of a run on its own realisation says so: the readers pair such runs by seed
        out["realisation"] = job["data_seed"]
    return out


def _model_seed_of(d: dict):
    """A job's or row's model seed; a row from before the split derives it as the shared policy did."""
    if "model_seed" in d:
        return d["model_seed"]
    return d.get("seed") if _accepts_seed(d.get("algo", "")) else None


#: Where the lifecycle events go (``run_ensemble(lifecycle_log=...)``): one file per job, beside and
#: never inside ``members/``, whose readers take every row for a member-window.
LIFECYCLE_DIR = M.LIFECYCLE_DIR


def job_name(job: dict) -> str:
    """A job's file name stem: ``<algo>__<fold>__seed<seed>__<arm>[__cfg<id>]``; a run without a seed
    of its own (a deterministic fixed configuration under the split policy) is ``seedx``."""
    seed = "x" if job["seed"] is None else job["seed"]
    name = f"{job['algo']}__{job['fold']}__seed{seed}__{job['arm']}"
    if job.get("config_id") is not None:
        name += f"__cfg{job['config_id']}"
    return name


def _member_log_path(out: Path, job: dict) -> str:
    """Where one job's member outcomes go: its own file under ``<out>/members/``."""
    return str(out / C.MEMBERS_DIR.name / f"{job_name(job)}.jsonl")


def _lifecycle_log_path(out: Path, job: dict) -> str:
    """Where one job's lifecycle events go: its own file under ``<out>/lifecycle/``."""
    return str(out / LIFECYCLE_DIR / f"{job_name(job)}.jsonl")


#: Where the shadow members' rows (``--shadow-size``) and every member's predictions
#: (``--log-predictions``) go: one file per job each, beside ``members/`` and never inside it.
SHADOW_DIR = Path("shadow")
PREDICTIONS_DIR = Path("predictions")


def _shadow_log_path(out: Path, job: dict) -> str:
    return str(out / SHADOW_DIR / f"{job_name(job)}.jsonl")


def _prediction_log_path(out: Path, job: dict) -> str:
    return str(out / PREDICTIONS_DIR / f"{job_name(job)}.jsonl")


def _job_key(job: dict) -> tuple:
    return (job["algo"], job["fold"], job["seed"], job["arm"], job["n_samples"], job.get("config_id"),
            _model_seed_of(job))


def _row_key(row: dict) -> tuple:
    """The job key of a ``runs.jsonl`` row (``config_id`` is None for protocol arms)."""
    return (row["algo"], row["fold"], row["seed"], row["arm"], row.get("n_samples_cap"), row.get("config_id"),
            _model_seed_of(row))


def _done_keys(runs_path: Path) -> set:
    """A job's key is done once ANY non-``skipped`` attempt is on file.

    ``ok``, ``error``, ``timeout`` and ``oom`` all count -- an errored or
    timed-out attempt is still an attempt, and the job stays done unless
    ``--retry-failed`` explicitly asks for it back (see ``main()``). A
    ``skipped`` row (e.g. an ``oracle_static`` job with no oracle entry yet)
    is not an attempt at all, so it never makes a job look done.
    """
    return {_row_key(row) for row in C.read_jsonl(runs_path) if row.get("status") != "skipped"}


def _run_one_child() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (C.MEMORY_LIMIT_BYTES, C.MEMORY_LIMIT_BYTES))
    except (ImportError, ValueError, OSError):
        pass
    job = json.loads(sys.stdin.read())
    # The code this child imported, against which the parent checks the manifest's.
    code_sha = M.code_fingerprint()
    algo, fold = job["algo"], job["fold"]
    data_seed = job.get("data_seed", C.DATA_SEED)
    dataset = C.load_fold(fold, n_samples=job["n_samples"], data_seed=data_seed)
    cfg = job_config(job)
    member_log = Path(job["member_log"]) if job.get("member_log") else None
    lifecycle_log = Path(job["lifecycle_log"]) if job.get("lifecycle_log") else None
    shadow_log = Path(job["shadow_log"]) if job.get("shadow_log") else None
    prediction_log = Path(job["prediction_log"]) if job.get("prediction_log") else None
    for path in (member_log, lifecycle_log, shadow_log, prediction_log):
        if path is not None:
            # A retried job (--retry-failed) reuses the same path a failed attempt
            # already wrote to; truncate before this attempt's first append so its
            # rows do not pile up behind the failed attempt's partial ones.
            path.parent.mkdir(parents=True, exist_ok=True)
            path.open("w").close()
    d = getattr(dataset, "n_features", None)
    if d is None:
        first = next(iter(dataset))
        d = len(first[0])
    # The samples the run consumes, hashed as it consumes them (the manifest's stream check).
    stream = M.CappedStream(dataset, job["n_samples"])
    fields = seed_fields(job)
    if fields["seed_policy"] == "split":
        # A fixed configuration draws nothing from the tuner, and a deterministic model reads no seed.
        tuner = fields["tuner_seed"] if fields["tuner_seed"] is not None else 0
        model = fields["model_seed"] if fields["model_seed"] is not None else 0
        calibration = fields["calibration_seed"]
    else:
        tuner, model, calibration = job["seed"], None, None
    rows = run_ensemble(
        algo=algo, space=SPACES[algo], start=[start_params(algo, job["h"], d=d)],
        dataset=stream, fold=fold, seed=tuner, arm=job["arm"], cfg=cfg,
        h=job["h"], n_samples=job["n_samples"], half_life_frac=job["half_life_frac"],
        lam=job["lam"], member_log=member_log, unit_override=job.get("unit_override"),
        freeze_after_window=job.get("freeze_after_window"), config_id=job.get("config_id"),
        params_override=job.get("params_override"), model_seed=model, calibration_seed=calibration,
        seed_fields=fields, lifecycle_log=lifecycle_log, shadow_log=shadow_log, prediction_log=prediction_log,
        prefix_scaling=job.get("prefix_scaling"), pins=job.get("pins"),
        snapshot_eval=bool(job.get("snapshot_eval", False)),
        # absent: a job planned before 2026-11-09, which read the supplied coordinates
        stream_scaling=job.get("stream_scaling") or "none", scaling_window=job.get("scaling_window"),
    )
    rows[-1].update(scaling_rule=job.get("scaling_rule") or "none")
    rows[-1].update(stream_sha256=stream.digest.hexdigest(), stream_n_samples=stream.digest.n, code_sha256=code_sha,
                    data_seed=data_seed if C.is_synthetic(fold) else None)
    try:
        import resource

        # E10: the child's peak resident memory (ru_maxrss is bytes on macOS, kilobytes on Linux).
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rows[-1]["peak_rss_mb"] = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    except (ImportError, OSError, ValueError):
        rows[-1]["peak_rss_mb"] = None
    for row in rows:
        row["n_samples_cap"] = job["n_samples"]
        sys.stdout.write(json.dumps(row, default=C._json_default) + "\n")


def _failed_row(job: dict, status: str, error: str) -> dict:
    return {
        "kind": "run", "algo": job["algo"], "fold": job["fold"], **seed_fields(job),
        "arm": job["arm"], "config_id": job.get("config_id"), "unit_override": job.get("unit_override"),
        "params_override": job.get("params_override"),
        "n_samples_cap": job["n_samples"], "status": status, "error": (error or "")[-500:],
    }


def execute(job: dict, timeout: int) -> list[dict]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "conf_pipeline.run", "--run-one"],
            input=json.dumps(job), capture_output=True, text=True,
            timeout=timeout, cwd=str(C.REPO_ROOT), env=C.child_env(),
        )
    except subprocess.TimeoutExpired:
        return [_failed_row(job, "timeout", f"exceeded {timeout}s")]
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        status = "oom" if "MemoryError" in err or proc.returncode == -9 else "error"
        return [_failed_row(job, status, err)]
    rows = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                return [_failed_row(job, "error", line[-500:])]
    if not rows or rows[-1].get("kind") != "run":
        return [_failed_row(job, "error", "child produced no summary row")]
    return rows


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--algos", default=",".join(C.ALGOS))
    parser.add_argument("--folds", default=",".join(C.FOLDS))
    parser.add_argument("--seed-policy", default="split", choices=C.SEED_POLICIES,
                        help="split (the default): tuner, model and calibration seeds apart; shared: one job "
                             "seed for all three, as in the runs made before 2026-10-24")
    parser.add_argument("--seeds", default=None,
                        help=f"shared policy only: the job seeds (default {','.join(map(str, C.SEEDS))})")
    parser.add_argument("--tuner-seeds", default=None,
                        help=f"split policy: one online run per tuner seed (default {','.join(map(str, C.TUNER_SEEDS))})")
    parser.add_argument("--model-seed", type=int, default=None,
                        help=f"split policy: the online arms' model seed, one per out dir (default {C.MODEL_SEED})")
    parser.add_argument("--fixed-model-seeds", default=None,
                        help="split policy: the runs of a fixed configuration of an algorithm that takes a seed "
                             "(default: the model seed); a deterministic one runs once")
    parser.add_argument("--arms", default=",".join(C.ARMS),
                        help=f"comma-separated, from {C.ARMS + C.OPTIONAL_ARMS + ('oracle_static',)}; "
                             f"diagnostic, selecting by labels: {C.DIAGNOSTIC_ARMS}")
    parser.add_argument("--n-samples", type=int, default=C.N_SAMPLES_CAP, help="0 = whole stream")
    parser.add_argument("--freeze-after-window", type=int, default=C.FREEZE_AFTER_WINDOW,
                        help="window where frozen_prefix stops tuning; every arm's tail starts there")
    parser.add_argument("--oracle-file", default=None,
                        help="the sweep's oracle, read by the oracle_static arm "
                             f"(default: <out-dir>/{C.ORACLE_JSON.name})")
    parser.add_argument("--h", type=int, default=C.H)
    parser.add_argument("--e-size", type=int, default=C.E_SIZE)
    parser.add_argument("--e-test", type=int, default=C.E_TEST)
    parser.add_argument("--p-reset", type=float, default=C.P_RESET)
    parser.add_argument("--half-life-frac", type=float, default=C.HALF_LIFE_FRAC)
    parser.add_argument("--lam", type=float, default=None, help="override the per-fold lambda")
    parser.add_argument("--child-init", default="fresh", choices=IH.CHILD_INITS,
                        help="how a child of the evolutionary sampler gets its model: fresh (the default, a new model "
                             "replayed on the last window) or inherit (a copy of its parent's model with its parameters "
                             "set in place, benchmark.tuning.inherit; refused for an algorithm without a rule)")
    parser.add_argument("--runtime-factor", type=float, default=None,
                        help=f"the cap of --runtime-gate (default {C.RUNTIME_FACTOR}); refused without it")
    parser.add_argument("--runtime-gate", action="store_true",
                        help="E10 variant: shed a member whose window runtime exceeds --runtime-factor times the "
                             "fastest eligible member's (off by default since 2026-11-12: it makes a run depend "
                             "on machine load)")
    parser.add_argument("--no-runtime-gate", action="store_true",
                        help="accepted for commands written before 2026-11-12; no gate is the default now")
    parser.add_argument("--max-memory-mb", type=float, default=C.MAX_MEMORY_MB)
    parser.add_argument("--max-micro-clusters", type=int, default=C.MAX_MICRO_CLUSTERS)
    parser.add_argument("--out-dir", default=str(C.OUT))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=C.TIMEOUT_S)
    parser.add_argument("--log-members", action="store_true",
                        help="also write every member's outcome per window, one file per job under "
                             f"<out-dir>/{C.MEMBERS_DIR.name}/")
    parser.add_argument("--tie-break", default="micro_clusters", choices=TIE_BREAKS,
                        help="how tied members are separated: micro_clusters (deterministic, the default) "
                             "or runtime (the rule of the runs made before 2026-10-22)")
    parser.add_argument("--signals", default="",
                        help=f"comma-separated readings to log for every member, from {SIGNALS} "
                             "(written to the member logs as sig_<name>; needs --log-members)")
    parser.add_argument("--signal-noise", default="label", choices=NOISE_POLICIES,
                        help="how the label-free signals read a model's sentinel label (DenStream's -1): as a "
                             "cluster (label, the default), left out (drop), or one cluster per point (singleton)")
    parser.add_argument("--no-cmm", action="store_true",
                        help="leave CMM (cmm, cmm_strict) out of the per-window external readings")
    parser.add_argument("--data-seed", type=C.parse_data_seed, default=C.DATA_SEED,
                        help="seed of the synthetic streams' generators, one per out dir (real streams "
                             "have none), or 'per_run': every run of a generated stream draws its own "
                             "realisation, data seed = tuner seed + 900")
    parser.add_argument("--shadow-size", type=int, default=0,
                        help="E7: keep evaluating up to this many members the tuner removed (rejected challengers, "
                             "replaced victims, members a freeze discards), never selecting by them; their rows go "
                             f"to <out-dir>/{SHADOW_DIR}/ (needs --log-members). 0, the default, keeps none")
    parser.add_argument("--log-predictions", action="store_true",
                        help=f"E1: write every member's per-point predictions on every window to <out-dir>/{PREDICTIONS_DIR}/, "
                             "one file per job (large: about members x samples integers per job)")
    parser.add_argument("--score-partition", default=C.SCORE_PARTITION, choices=SCORE_PARTITIONS,
                        help="the partition every member's selection score reads: snapshot (the default, the paper's: "
                             "the clustering the member holds once it has learned the window, every point labelled "
                             "by that one state) or sequential (its predict-before-learn labels, the rule of the runs "
                             "made before 2026-11-08, e.g. out/full)")
    parser.add_argument("--snapshot-eval", action=argparse.BooleanOptionalAction, default=True,
                        help="score, for the lagged incumbent of every window, the coherent partitions of one model "
                             "state: the model at the start of the window (out of sample) and once it has learned it "
                             "(lag_snap_pre_*, lag_snap_post_*, beside lag_snap_seq_*); log-only, the tuner's "
                             "decisions do not change (on by default; --no-snapshot-eval leaves it out)")
    parser.add_argument("--pin", action="append", default=[], metavar="ALGO.PARAM=VALUE",
                        help="E9: set a constructor parameter of one algorithm on every member (repeatable), e.g. "
                             "HPStream.n_samples_init=2000 or BIRCH.n_macro_clusters=8; VALUE is read as JSON when it "
                             "parses, else as a string. The value is the user's choice, not a recommendation; the "
                             "manifest records it per algorithm")
    parser.add_argument("--stream-scaling", default=C.STREAM_SCALING, choices=C.STREAM_SCALING_RULES,
                        help="the scaling rule of the streams, each shared by every model and reading of its run: "
                             "protocol (the default since 2026-11-09: River's StandardScaler(window_size), each point "
                             "learned then transformed, on every stream but the parameter-drift group and E8's "
                             "stationary controls, which keep their coordinates; _common.stream_scaling_of), "
                             "rolling_standard or none on every stream (none: the supplied coordinates, as out/full)")
    parser.add_argument("--scaling-window", type=int, default=C.SCALING_WINDOW,
                        help="the rolling window of --stream-scaling rolling_standard (default: one window h; a "
                             "placeholder)")
    parser.add_argument("--prefix-scaling", default="none", choices=("none",) + PREFIX_SCALINGS,
                        help="E4: standardise every feature with the first window's mean and standard deviation, "
                             "then hold them fixed (a protocol of its own: write into a new --out-dir)")
    parser.add_argument("--adopt-legacy", action="store_true",
                        help="resume into an out dir that holds results but no manifest, recording that "
                             "their protocol is unknown")
    parser.add_argument("--allow-code-change", action="store_true",
                        help="resume into an out dir made by other code (commit, diff or packages), "
                             "recording the change in its manifest")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_pins(specs: list[str], algos: list[str]) -> dict[str, dict]:
    """``--pin ALGO.PARAM=VALUE`` entries as ``{algo: {param: value}}``; VALUE is JSON when it parses."""
    out: dict[str, dict] = {}
    for spec in specs:
        key, sep, raw = spec.partition("=")
        algo, dot, param = key.partition(".")
        if not sep or not dot or not algo or not param:
            raise SystemExit(f"--pin {spec!r}: expected ALGO.PARAM=VALUE")
        if algo not in algos:
            raise SystemExit(f"--pin {spec!r}: {algo} is not among --algos {algos}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        out.setdefault(algo, {})[param] = value
    return out


def _runtime_factor(args) -> float | None:
    """The runtime cap a command asks for: none unless ``--runtime-gate`` (spec 2026-11-12, section 4.1)."""
    if getattr(args, "runtime_gate", False) and getattr(args, "no_runtime_gate", False):
        raise SystemExit("give --runtime-gate or --no-runtime-gate, not both")
    gate, factor = getattr(args, "runtime_gate", False), getattr(args, "runtime_factor", None)
    if factor is not None and not gate:
        raise SystemExit("--runtime-factor has no effect without --runtime-gate (no gate is the default since "
                         "2026-11-12); add --runtime-gate to run with the cap")
    return float(C.RUNTIME_FACTOR if factor is None else factor) if gate else None


def plan_jobs(args: argparse.Namespace) -> tuple[list[dict], list[tuple[dict, dict]], Path, dict]:
    """The jobs a ``run`` command with ``args`` runs, and the ones it writes down as skipped (each with its
    row): ``(jobs, skipped, oracle_file, oracle)``. Nothing is read from the out dir but the oracle file,
    and no data is loaded, so a campaign inventory (``conf_pipeline.campaign``) is built by this same code.
    Raises ``SystemExit`` on the inconsistencies ``main`` refuses."""
    out = Path(args.out_dir)
    algos = _csv(args.algos)
    unknown = [a for a in algos if a not in SPACES]
    if unknown:
        raise SystemExit(f"no search space for {unknown}; known: {sorted(SPACES)}")
    arms = _csv(args.arms)
    runnable = C.ARMS + C.OPTIONAL_ARMS + C.DIAGNOSTIC_ARMS + ("oracle_static",)
    bad = [a for a in arms if a not in runnable]
    if bad:
        raise SystemExit(
            f"unknown arms {bad}; this driver runs {runnable} (sweep jobs have their own driver)"
        )
    oracle_file = Path(args.oracle_file) if args.oracle_file else out / C.ORACLE_JSON.name
    oracle = (
        json.loads(oracle_file.read_text(encoding="utf-8"))
        if "oracle_static" in arms and oracle_file.exists() else {}
    )
    n_samples = args.n_samples or None
    policy = args.seed_policy
    split_flags = {"--tuner-seeds": args.tuner_seeds, "--model-seed": args.model_seed,
                   "--fixed-model-seeds": args.fixed_model_seeds}
    if policy == "split":
        if args.seeds is not None:
            raise SystemExit("--seeds is the shared policy's job seed; under the split policy give --tuner-seeds, "
                             "--model-seed and --fixed-model-seeds (or pass --seed-policy shared)")
        model_seed = C.MODEL_SEED if args.model_seed is None else args.model_seed
        seed_kw = dict(tuner_seeds=[int(s) for s in _csv(args.tuner_seeds)] if args.tuner_seeds else list(C.TUNER_SEEDS),
                       model_seed=model_seed,
                       fixed_model_seeds=[int(s) for s in _csv(args.fixed_model_seeds)] if args.fixed_model_seeds
                       else [model_seed])
    else:
        given = [flag for flag, v in split_flags.items() if v is not None]
        if given:
            raise SystemExit(f"{', '.join(given)} belong to the split policy; the shared policy takes --seeds")
        model_seed = None
        seed_kw = dict(seeds=[int(s) for s in _csv(args.seeds)] if args.seeds else list(C.SEEDS))
    data_mode = C.parse_data_seed(args.data_seed)
    per_run_mode = data_mode == C.DATA_SEED_PER_RUN
    if per_run_mode:
        if policy != "split":
            raise SystemExit("--data-seed per_run needs the split seed policy: a realisation is named by its tuner seed")
        tuner = list(seed_kw["tuner_seeds"])
        if tuner != list(range(101, 101 + len(tuner))):
            raise SystemExit(f"--data-seed per_run: tuner seeds must be consecutive from 101, got {tuner}")
        if len(seed_kw["fixed_model_seeds"]) != 1:
            raise SystemExit("--data-seed per_run takes one fixed model seed: a run is keyed by its realisation")
    signals = list(check_signals(_csv(args.signals)))
    if signals and not args.log_members:
        raise SystemExit("--signals needs --log-members: the readings are written only to the member logs")
    shadow_size = int(getattr(args, "shadow_size", 0) or 0)
    if shadow_size and not args.log_members:
        raise SystemExit("--shadow-size needs --log-members: the shadow readings are written only beside the member logs")
    log_predictions = bool(getattr(args, "log_predictions", False))
    prefix_scaling = getattr(args, "prefix_scaling", "none") or "none"
    scaling_rule = getattr(args, "stream_scaling", None) or C.STREAM_SCALING
    if prefix_scaling != "none" and scaling_rule != "none":
        raise SystemExit("--prefix-scaling scales the whole stream too: give it with --stream-scaling none")
    window = C.scaling_window(getattr(args, "scaling_window", None), args.h) if scaling_rule != "none" else None
    pins = parse_pins(getattr(args, "pin", None) or [], algos)
    jobs, skipped = [], []
    picked = []
    planned = [(algo, fold, arm, seeds_of) for algo, fold, arm in product(algos, _csv(args.folds), arms)
               for seeds_of in job_seeds(algo, arm, policy, **seed_kw,
                                         **({"per_run": True} if per_run_mode and C.is_synthetic(fold) else {}))]
    if args.child_init != "fresh":
        without = [a for a in algos if not IH.supports(a)]
        if without:
            raise SystemExit(f"--child-init {args.child_init}: no inheritance rule for {', '.join(without)} "
                             f"(benchmark.tuning.inherit.RULES covers {', '.join(sorted(IH.RULES))})")
    for algo, fold, arm, seeds_of in planned:
        job = {
            "algo": algo, "fold": fold, **seeds_of, "arm": arm, "n_samples": n_samples,
            "seed_policy": policy, "online_model_seed": model_seed,
            "calibration_seed": C.CALIBRATION_SEED if policy == "split" else None,
            "h": args.h, "e_size": args.e_size, "e_test": args.e_test, "p_reset": args.p_reset,
            "half_life_frac": args.half_life_frac, "lam": args.lam,
            "runtime_factor": _runtime_factor(args),
            "max_memory_mb": args.max_memory_mb, "max_micro_clusters": args.max_micro_clusters,
            "freeze_after_window": args.freeze_after_window, "member_log": None,
            "config_id": None, "unit_override": None, "params_override": None,
            "log_signals": signals, "tie_break": args.tie_break, "cmm": not args.no_cmm,
            "data_seed": C.data_seed_of(fold, seeds_of["seed"] if per_run_mode else None, data_mode),
            "data_seed_mode": data_mode, "signal_noise": args.signal_noise,
        }
        if shadow_size:
            job["shadow_size"] = shadow_size
        if args.child_init != "fresh":
            job["child_init"] = args.child_init
        if prefix_scaling != "none":
            job["prefix_scaling"] = prefix_scaling
        job["scaling_rule"], job["scaling_window"] = scaling_rule, window
        job["stream_scaling"] = C.stream_scaling_of(fold, scaling_rule)
        if getattr(args, "snapshot_eval", False):
            job["snapshot_eval"] = True
        job["score_partition"] = getattr(args, "score_partition", None) or C.SCORE_PARTITION
        if pins.get(algo):
            job["pins"] = dict(pins[algo])
        if arm == "scaled_default" and not distance_params(algo):
            # Nothing to scale: the run would be the default arm's again, not a new reading.
            skipped.append((job, _failed_row(
                job, "skipped", f"no absolute-distance parameter: {algo}'s scaled default is its default")))
            continue
        if arm == "oracle_static":
            # Never fall back to defaults: an (algo, fold) the sweep has not
            # settled is written down as skipped, with the reason.
            entry = (oracle.get(algo) or {}).get(fold)
            if entry is None:
                skipped.append((job, _failed_row(job, "skipped", f"no oracle for {algo}/{fold} in {oracle_file}")))
                continue
            # The sweep ran but every point failed: there is no configuration to rerun.
            if entry.get("config_id") is None:
                skipped.append((job, _failed_row(job, "skipped", f"sweep produced no ok point for {algo}/{fold}")))
                continue
            # "unit" is a hard lookup: a well-formed entry always has the key,
            # `None` meaning "River default"; an entry missing it entirely is
            # malformed and should fail loudly rather than silently falling
            # back to the same `None`.
            if "unit" not in entry:
                raise SystemExit(
                    f"oracle entry for {algo}/{fold} in {oracle_file} has no 'unit' key "
                    "(a well-formed sweep output always has one, null meaning River default)"
                )
            # An incumbent candidate carries its exact parameters (sweep.py); a
            # Sobol point or the default carries its unit point.
            job["config_id"], job["unit_override"] = entry.get("config_id"), entry["unit"]
            job["params_override"] = entry.get("params_override")
            # The reference is never read on a model seed that picked it (docs/SEED_RULES.md, rule 4).
            if per_run_mode and job["data_seed"] is not None:
                # a generated stream: the reference is read on realisations other than the one it was
                # selected on (spec 2026-11-12, section 3.4); the data differ, so the model seed may repeat
                if entry.get("select_data_seed") in (None, job["data_seed"]):
                    raise SystemExit(
                        f"the reference of {algo}/{fold} was selected on data seed {entry.get('select_data_seed')!r} "
                        f"and would be read on data seed {job['data_seed']}: under --data-seed per_run it must be "
                        f"selected on a realisation of its own (sweep --data-seed per_run reads {C.SELECTION_DATA_SEED})")
            elif policy == "split" and job["model_seed"] is not None and job["model_seed"] in (entry.get("select_seeds") or []):
                picked.append(f"{algo}/{fold} model seed {job['model_seed']}")
        if args.log_members:
            job["member_log"] = _member_log_path(out, job)
            if shadow_size:
                job["shadow_log"] = _shadow_log_path(out, job)
        if log_predictions:
            job["prediction_log"] = _prediction_log_path(out, job)
        job["lifecycle_log"] = _lifecycle_log_path(out, job)
        jobs.append(job)
    if picked:
        raise SystemExit("the reference would be rerun on a model seed that picked it:\n  " + "\n  ".join(picked)
                         + "\nGive --fixed-model-seeds other than the sweep's (oracle_static.json select_seeds).")
    return jobs, skipped, oracle_file, oracle


#: The campaign record of an out dir made by ``conf_pipeline.campaign`` (``campaign.CAMPAIGN_MANIFEST``).
CAMPAIGN_MANIFEST = Path("campaign") / "manifest.json"


def check_campaign_limits(out: Path, args: argparse.Namespace) -> None:
    """In an out dir a campaign made, refuse a ``run`` whose operational limits differ from the campaign's:
    the run manifest keeps the timeout and the address-space limit in its history only, and a job that
    timed out under one limit is not the same result as one under another."""
    path = Path(out) / CAMPAIGN_MANIFEST
    if not path.exists():
        return
    limits = json.loads(path.read_text(encoding="utf-8")).get("operational", {})
    mine = operational_limits(args)
    diff = [f"{k}: campaign {limits[k]!r}, this command {mine[k]!r}" for k in sorted(mine)
            if k in limits and limits[k] != mine[k]]
    if diff:
        raise SystemExit(f"{out} belongs to a campaign ({path}) run under other operational limits:\n  "
                         + "\n  ".join(diff) + "\nRun it through conf_pipeline.campaign, or write into a new --out-dir.")


def operational_limits(args: argparse.Namespace) -> dict:
    """The limits a job runs under that are not in the run manifest's protocol: the timeout and the child's
    address-space limit (``_common.MEMORY_LIMIT_BYTES``; ``RLIMIT_AS``, not enforced where the platform
    refuses it), beside the per-member caps that are."""
    return {"timeout_s": int(args.timeout), "memory_limit_bytes": int(C.MEMORY_LIMIT_BYTES),
            "max_memory_mb": float(args.max_memory_mb), "max_micro_clusters": int(args.max_micro_clusters),
            "runtime_factor": _runtime_factor(args)}


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.run_one:
        _run_one_child()
        return
    out = Path(args.out_dir)
    runs_path, windows_path = out / "runs.jsonl", out / "windows.jsonl"
    jobs, skipped, oracle_file, oracle = plan_jobs(args)
    arms = _csv(args.arms)
    check_campaign_limits(out, args)
    described = jobs + [j for j, _ in skipped]
    if not described:
        print("0 jobs")
        return
    # Before anything is read as done: a dir made under another protocol is never resumed.
    history = {"workers": args.workers, "timeout": args.timeout, "memory_limit_bytes": C.MEMORY_LIMIT_BYTES}
    if "oracle_static" in arms and oracle_file.exists():
        history.update(oracle_file=str(oracle_file), oracle_sha256=M.fingerprint(oracle))
    new_manifest = M.build(described)
    guard = dict(adopt_legacy=args.adopt_legacy, allow_code_change=args.allow_code_change, **history)
    session_manifest, event = M.check(out, new_manifest, "conf_pipeline.run", argv=argv, **guard)
    done = _done_keys(runs_path)
    # A rerun of the reference is keyed by its config_id, which names a point only within one
    # sweep: an oracle file from another design can name another point under the same id.
    ran = {_row_key(r): r for r in C.read_jsonl(runs_path) if r.get("arm") == "oracle_static" and r.get("status") == "ok"}
    clashes = [
        f"{j['algo']}/{j['fold']} seed {j['seed']} config_id {j['config_id']}: on file "
        f"{M.canonical([ran[_job_key(j)].get('unit_override'), ran[_job_key(j)].get('params_override')])}, "
        f"now {M.canonical([j['unit_override'], j['params_override']])}"
        for j in jobs if j["arm"] == "oracle_static" and _job_key(j) in ran
        and M.canonical([ran[_job_key(j)].get("unit_override"), ran[_job_key(j)].get("params_override")])
        != M.canonical([j["unit_override"], j["params_override"]])
    ]
    if clashes:
        raise SystemExit(f"{oracle_file} names another configuration than the one already rerun here:\n  "
                         + "\n  ".join(clashes) + "\nWrite into a new --out-dir.")
    if args.retry_failed:
        # Only a key whose *most recent* (or any) attempt is a real,
        # non-skipped failure is put back in play. A key can carry more than
        # one row across resumes (an old "error" row plus a later "ok" one
        # once the job was retried and succeeded); such a key must stay done,
        # so any row with status "ok" removes it from `failed` regardless of
        # what an earlier attempt recorded. A "skipped" row was never in
        # `done` to begin with (see `_done_keys`).
        all_rows = list(C.read_jsonl(runs_path))
        ok_keys = {_row_key(r) for r in all_rows if r.get("status") == "ok"}
        failed = {_row_key(r) for r in all_rows if r.get("status") not in ("ok", "skipped")} - ok_keys
        done -= failed
    todo = [j for j in jobs if _job_key(j) not in done]
    # A skip already on file is not written again on resume.
    on_file = {_row_key(r) for r in C.read_jsonl(runs_path) if r.get("status") == "skipped"}
    new_skips = [(j, r) for j, r in skipped if _row_key(r) not in on_file]
    print(M.describe(event, session_manifest))
    reasons: dict[str, int] = {}
    for _, r in skipped:
        why = ("no absolute-distance parameter" if r["error"].startswith("no absolute-distance") else "no oracle point")
        reasons[why] = reasons.get(why, 0) + 1
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run"
          + (f", {len(skipped)} skipped ({', '.join(f'{n} {w}' for w, n in reasons.items())})" if skipped else ""))
    if args.dry_run:
        for j in todo:
            print(f"  {j['algo']:10s} {j['fold']:28s} seed={j['seed']} arm={j['arm']}")
        for _, r in skipped:
            print(f"  {r['algo']:10s} {r['fold']:28s} seed={r['seed']} arm={r['arm']} skipped: {r['error']}")
        return
    if not todo and not new_skips:
        return

    with M.locked_session(out, new_manifest, "conf_pipeline.run", force=args.force, argv=argv, **guard) as session, \
            JsonlLockPair(runs_path, windows_path, force=args.force):
        if todo:
            C.record_environment(out, "conf_pipeline.run", argv=argv)
        for job, row in new_skips:
            C.append_jsonl(runs_path, session.stamp(job, row))
            print(f"[skipped] {row['algo']} {row['fold']} seed={row['seed']} arm={row['arm']}: {row['error']}",
                  flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(execute, j, args.timeout): j for j in todo}
            for fut in as_completed(futures):
                job = futures[fut]
                rows = fut.result()
                try:
                    session.accept(job, rows)
                except SystemExit:
                    pool.shutdown(wait=False, cancel_futures=True)
                    print("stopping: the jobs still running finish, nothing more is written", file=sys.stderr)
                    raise
                for row in rows:
                    if row["kind"] == "window":
                        C.append_jsonl(windows_path, row)
                summary = rows[-1]
                C.append_jsonl(runs_path, summary)
                status = summary.get("status")
                extra = (
                    f"windows={summary.get('n_windows')} lag_ari={summary.get('lag_ari_win_mean')} "
                    f"wall={summary.get('wall_s', 0):.0f}s"
                    if status == "ok" else summary.get("error")
                )
                print(f"[{status}] {job['algo']} {job['fold']} seed={job['seed']} arm={job['arm']}: {extra}",
                      flush=True)


class JsonlLockPair:
    """One lock covering both output files of a run."""

    def __init__(self, runs_path: Path, windows_path: Path, force: bool = False):
        self.locks = [C.JsonlLock(runs_path, force), C.JsonlLock(windows_path, force)]

    def __enter__(self):
        # A lock that is refused must not leave the ones taken before it behind:
        # the ``with`` statement never calls ``__exit__`` when ``__enter__`` fails.
        held = []
        try:
            for lock in self.locks:
                lock.__enter__()
                held.append(lock)
        except BaseException:
            for lock in reversed(held):
                lock.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for lock in reversed(self.locks):
            lock.__exit__(*exc)
        return False


if __name__ == "__main__":
    main()
