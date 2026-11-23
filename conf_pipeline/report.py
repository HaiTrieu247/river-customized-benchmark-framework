"""Tables and curves from the files the drivers write into ``out/``.

Inputs: ``runs.jsonl`` (one summary per job), ``windows.jsonl`` (one row per
evaluated window), ``members/*.jsonl`` (one file per job, written under
``--log-members``), and the sweep's ``sweep.jsonl`` + ``oracle_static.json``.

Everything reported about quality is the *lagged* reading: the configuration
that was incumbent after window ``t-1``, scored on window ``t``. The same-window
score of the incumbent is the maximum of ``e_size`` noisy values and is kept in
the rows only so the gap between the two can be seen.

Tables (each a function, each written as a CSV and a section of ``report.md``):

- ``summary_table``  mean/sd over seeds per (algo, fold, arm)
- ``gain_table``     every arm against ``default``, tail and whole stream
- ``oracle_table``   the static ceiling per (algo, fold): the oracle's rerun, else the sweep
- ``headroom_table`` share of the ceiling gain each arm realises, behind a noise gate
- ``regret_table``   ``A_static - a_lag`` split into proxy and search regret (labels given the
                     silhouette's delay), and into lag, proxy and search against the same-window best
- ``proxy_table``    rank correlation between the silhouette and ARI over the members of a window
- ``drift_table``    drop and recovery around the drift points of the synthetic folds

``--contrasts`` writes the mechanism campaign's paired contrasts instead (``CONTRASTS``: E1
``scaled_default-default`` and ``confstream-scaled_default``, E2 ``frozen_reinit-frozen_prefix`` and
``confstream-frozen_reinit``, E5 ``confstream-random_online``; the E3 branches, where a dir holds them:
``frozen_ensemble``, ``portfolio_renewal``, ``clone_after_prefix``, ``random_after_prefix`` and ``confstream``
each against ``frozen_prefix``, ``portfolio_renewal-frozen_ensemble``, ``confstream-portfolio_renewal``,
``clone_after_prefix-portfolio_renewal``, ``confstream-clone_after_prefix`` and
``confstream-random_after_prefix``, and at equal budget each continuous procedure against
``frozen_prefix_matched`` and ``frozen_prefix_matched-frozen_prefix``, each with its post-freeze cost in
``costs.csv``), on common tail windows, source block as
the unit (``analysis_support``), with coverage, failures, and per arm the undefined-partition, cap-rejection
and member-error rates kept apart.

Run from the repo root::

    python -m conf_pipeline.report [--out-dir conf_pipeline/out] [--contrasts]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import _common as C

#: Per-run fields averaged over seeds, and shown in the summary table. The
#: ``lag_ari_A_*`` / ``lag_ssq_micro_mean`` / ``lag_n_micro_centers_mean`` fields
#: (Table A, the common reclusterer) are optional: runs that predate them read None,
#: as do the cost ratios and the Table A error fields of older runs.
SUMMARY_FIELDS = (
    "lag_ari_win_mean", "lag_score_mean",
    "incumbent_throughput_sps", "ensemble_runtime_s", "wall_s",
    "lag_memory_mb_peak", "lag_n_pred_labels_mean", "lag_n_macro_clusters_mean",
    "n_switches", "n_accepted_total", "n_reset_total",
    "lag_undefined_share", "lag_infeasible_share", "single_class_window_share",
    "lag_n_sentinel_total", "s_online", "lam",
    "lag_ari_win_tail_mean", "lag_score_tail_mean", "lag_nmi_win_mean", "lag_purity_win_mean",
    "lag_ari_A_kmeans_mean", "lag_ari_A_dbscan_mean",
    "lag_ari_A_kmeans_tail_mean", "lag_ari_A_dbscan_tail_mean",
    "lag_ssq_micro_mean", "lag_n_micro_centers_mean", "frozen_at_window",
    "tuning_overhead", "switch_cost", "lag_table_a_error_share", "lag_table_a_first_error",
    "lag_ari_n_windows", "lag_ari_n_windows_tail", "n_single_class_windows",
    "lag_cmm_win_mean", "lag_cmm_win_tail_mean", "lag_cmm_strict_win_mean", "lag_cmm_strict_win_tail_mean",
    "cmm_ca_separability_mean", "cmm_ca_model_mean", "lag_cmm_error_share", "cmm_runtime_s",
)
#: Fields of ``SUMMARY_FIELDS`` that are text: the lowest seed's value, no mean and no sd.
SUMMARY_TEXT_FIELDS = ("lag_table_a_first_error",)
GROUP = ["algo", "fold", "arm"]

#: The evaluation region every arm shares (windows >= ``tail_from``) and the whole stream.
TAIL = "lag_ari_win_tail_mean"
WHOLE = "lag_ari_win_mean"
#: Arms that tune online, the optional ones included so older runs still read: the regret
#: decomposition and the silhouette table are theirs.
ONLINE_ARMS: tuple[str, ...] = tuple(a for a in C.ARMS + C.OPTIONAL_ARMS if a not in C.FIXED_ARMS)
#: Arms given a ``headroom_<arm>`` column even when absent from the runs: the protocol's.
#: Any other arm that ran gets one too.
HEADROOM_ARMS: tuple[str, ...] = tuple(a for a in C.ARMS if a != "default") + ("oracle_static",)
#: One-sided 95% z: the ceiling gain must clear this many standard errors of the default.
Z_GATE = 1.645
#: Windows in a row the lagged reading must stay within ``delta`` of its reference.
RECOVERY_RUN = 3
#: Folds whose drift multiplies the data's scale: a distance parameter should follow it.
SCALE_DRIFT_FOLDS = ("scale_drift", "mixed_drift")
#: Float slack on the recovery comparison (0.43 - 0.05 is 0.37999999999999995).
_EPS = 1e-12

NO_MEMBERS_NOTE = "members.jsonl not found: R_proxy/R_search unavailable"
NO_ORACLE_NOTE = "no static oracle"

GAIN_COLS = [
    "algo", "fold", "arm", "n_seeds", "arm_tail", "default_tail", "gain_tail",
    "arm_all", "default_all", "gain_all", "arm_sps", "default_sps", "throughput_ratio",
]
ORACLE_COLS = [
    "algo", "fold", "ceiling", "ceiling_sd", "ceiling_metric", "ceiling_all", "ceiling_source",
    "n_seeds", "config_id", "config_source",
]
REGRET_COLS = [
    "algo", "fold", "arm", "region", "n_seeds", "n_windows", "a_lag", "a_inc", "a_star", "A_static",
    "ceiling_source", "R_lag", "R_proxy", "R_search", "a_star_lag", "R_proxy_lag", "R_search_lag", "note",
]
#: The regret decomposition's two regions: the whole stream, against ``ceiling_all``, and the
#: tail (windows >= the run's ``tail_from``), against the tail ``ceiling`` -- the primary one.
REGRET_REGIONS: tuple[str, ...] = ("all", "tail")
PROXY_COLS = ["algo", "fold", "arm", "region", "n_seeds", "n_windows", "spearman", "ari_spread", "note"]
DRIFT_COLS = [
    "algo", "fold", "arm", "drift_point", "window", "n_seeds", "pre", "drop_depth",
    "recovery_windows", "n_recovered", "ref", "param", "param_ratio",
]
MEMBER_COLS = ["algo", "fold", "seed", "arm", "config_id", "member_id", "window", "is_test", "ari_win"]
SWEEP_COLS = ["algo", "fold", "seed", "arm", "config_id", "unit_override", "status", WHOLE]


def _headroom_cols(arms=HEADROOM_ARMS) -> list[str]:
    return (
        ["algo", "fold", "metric", "default", "default_se", "n_seeds_default", "ceiling",
         "ceiling_source", "gain", "tunable"]
        + [f"headroom_{a}" for a in arms]
        + (["evolution_value"] if {"confstream", "random_online"} <= set(arms) else []) + ["note"]
    )


# --- loading -------------------------------------------------------------------------------

def current_runs(out_dir: Path, diagnostic: bool = False, twins: bool = False) -> pd.DataFrame:
    """``runs.jsonl`` without the rows a later result made obsolete.

    The scaling-sensitivity twins (``_common.TWIN_FOLDS``: the scaled twins of the parameter-drift folds
    and the unscaled twins of the real ones) are left out unless ``twins``: they are a sensitivity check,
    read by ``scaling_sensitivity``, never a stream of a main table, ranking or pool.

    Rows of the diagnostic arms (``_common.DIAGNOSTIC_ARMS``, a tuner selecting by labels) are
    left out unless ``diagnostic``: every default table, ranking and normalisation reads the
    deployable regimes only, and a reader that wants the diagnostic ones names them.

    - ``oracle_static`` rows of a configuration that is no longer the one
      ``oracle_static.json`` names for their (algo, fold). Without that file
      there is nothing to judge staleness by and every row is kept; with it,
      an (algo, fold) it has no entry for keeps only its non-``ok`` rows (the
      skips that record the missing oracle).
    - ``skipped`` rows of a job that also has an ``ok`` row.
    """
    rows = [r for r in C.read_jsonl(Path(out_dir) / "runs.jsonl")
            if (diagnostic or r.get("arm") not in C.DIAGNOSTIC_ARMS)
            and (twins or r.get("fold") not in C.TWIN_FOLDS)]
    oracle = _read_oracle(out_dir)
    rows = [r for r in rows if _is_current(r, oracle)]
    ok = {_job(r) for r in rows if r.get("status") == "ok"}
    rows = [r for r in rows if not (r.get("status") == "skipped" and _job(r) in ok)]
    if not rows:
        return pd.DataFrame(columns=["algo", "fold", "seed", "arm", "status"])
    check_one_basis(rows, Path(out_dir))
    return pd.DataFrame(rows)


def scaling_by_group(runs) -> dict[str, list[str]]:
    """Per stream group, the stream scalings its ``ok`` runs were read under (``none`` for runs that predate
    the field)."""
    rows = runs.to_dict("records") if hasattr(runs, "to_dict") else list(runs)
    out: dict[str, set] = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("fold") is None:
            continue
        try:
            g = C.stream_group(r["fold"])
        except ValueError:
            g = "other"
        out.setdefault(g, set()).add(r.get("stream_scaling") or "none")
    return {g: sorted(v) for g, v in sorted(out.items())}


def scaling_text(runs) -> str:
    """What the report says about the stream scalings it reads, and about any figure pooled over groups."""
    by = scaling_by_group(runs)
    if not by:
        return ""
    parts = ", ".join(f"`{g}`: {' and '.join(v)}" for g, v in by.items())
    mixed = len({s for v in by.values() for s in v}) > 1
    return (f"Stream scaling per group: {parts}." + (
        " The groups were read under different scalings (the protocol's rule: the parameter-drift streams and "
        "E8's stationary controls keep their coordinates), so a figure pooled over groups (`all`) mixes two "
        "preprocessings and is not a result of either; read the groups apart, and the parameter-drift group "
        "beside its scaled twins "
        "(`report --scaling-sensitivity`)." if mixed else ""))


#: ``ari_basis`` of a row written before 2026-11-08, which has none: its ARIs read the sequential labels.
LEGACY_BASIS = "sequential"
BASIS_TEXT = {"snapshot_pre": "the snapshot of the lagged incumbent at the start of the window (one model "
                              "state, out of sample; `lag_seq_ari_win` keeps the sequential reading)",
              "sequential": "the sequential predict-before-learn labels (the rule before 2026-11-08)"}


def check_one_basis(rows, where) -> str:
    """The one ``ari_basis`` the ``ok`` rows of a dir share; a dir that mixes two cannot be read as one."""
    bases = {r.get("ari_basis") or LEGACY_BASIS for r in rows if r.get("status") == "ok"}
    if len(bases) > 1:
        raise ValueError(f"{where} mixes ARI bases {sorted(bases)}: its runs scored different partitions and "
                         "cannot be compared; read each set apart")
    return next(iter(bases), LEGACY_BASIS)


def _basis_text(runs) -> str:
    try:
        rows = runs.to_dict("records") if hasattr(runs, "to_dict") else list(runs)
        basis = check_one_basis(rows, "this dir")
    except ValueError as exc:
        return str(exc)
    return f"`{basis}`: {BASIS_TEXT.get(basis, basis)}"


def _seed_key(v):
    """A seed as a lookup key: None for a run without one (None or NaN alike)."""
    return None if v is None or (isinstance(v, float) and v != v) else int(v)


def is_split(runs: pd.DataFrame) -> bool:
    """Whether ``runs`` were made under the split seed policy (a row without ``seed_policy`` predates it:
    one job seed drove the tuner and the models)."""
    return "seed_policy" in runs and bool((runs["seed_policy"] == "split").any())


def replicate_view(values: pd.DataFrame, value_cols=("value",), split: bool = True,
                   keys=("algo", "fold"), extra_keys=()) -> pd.DataFrame:
    """``values`` (one row per run: ``algo, fold, arm, seed`` and ``value_cols``) as readers that pair
    arms by seed number expect it, without reading a run made once as several observations.

    Under the split seed policy a fixed configuration (``_common.FIXED_ARMS``) draws nothing from a
    tuner: a deterministic one ran once, a seeded one once per model seed, and its ``seed`` is not a
    tuner seed. Its rows are replaced by their mean over its runs, set beside every tuner seed the
    online arms of the same (algo, fold) ran on (the dir's, when that pair has none), with
    ``broadcast`` True and ``n_runs`` the runs behind the mean. Online rows keep their seed, with
    ``n_runs`` 1. Under the shared policy (``split=False``) nothing changes. ``extra_keys`` are kept
    apart (a window, a half), as ``keys`` are.
    """
    out = values.copy()
    out["broadcast"], out["n_runs"] = False, 1
    if not split or out.empty:
        return out
    fixed = out["arm"].isin(list(C.FIXED_ARMS))
    _tuple = lambda k: k if isinstance(k, tuple) else (k,)  # noqa: E731
    online_seeds = {_tuple(k): {int(s) for s in g["seed"].dropna()} for k, g in out[~fixed].groupby(list(keys))}
    # --data-seed per_run: a fixed arm that ran once per realisation carries the seeds of the online runs of
    # its (algo, fold); those runs pair with them and are not broadcast (analysis_support.arm_windows)
    for k, g in out[fixed].groupby([*keys, "arm"], sort=False, dropna=False):
        seeds = set(g["seed"].dropna())
        if seeds and g["seed"].notna().all() and seeds <= online_seeds.get(_tuple(k)[:len(keys)], set()):
            fixed.loc[g.index] = False
    online = out[~fixed]
    pair_seeds = {k: sorted({int(s) for s in g["seed"].dropna()}) for k, g in online.groupby(list(keys))}
    dir_seeds = sorted({int(s) for s in online["seed"].dropna()})
    group = [*keys, "arm", *extra_keys]
    rows = []
    for k, g in out[fixed].groupby(group, sort=True, dropna=False):
        key = dict(zip(group, k))
        means = {c: float(pd.to_numeric(g[c], errors="coerce").mean()) for c in value_cols}
        for seed in pair_seeds.get(tuple(key[c] for c in keys)) or dir_seeds or [None]:
            rows.append({**key, "seed": seed, **means, "broadcast": True, "n_runs": int(len(g))})
    broadcast = pd.DataFrame(rows, columns=list(out.columns)) if rows else out.iloc[0:0]
    return pd.concat([online, broadcast], ignore_index=True)[list(out.columns)]


def load_windows(out_dir: Path, diagnostic: bool = False, twins: bool = False,
                 keys: tuple[str, ...] | None = None) -> pd.DataFrame:
    """``windows.jsonl``; the diagnostic arms' rows only with ``diagnostic``, the scaling-sensitivity
    twins only with ``twins`` (see ``current_runs``). ``keys`` keeps only those keys of each row as it is
    read (the file is large); a row without one of them lacks that key, as it does in the whole row."""
    rows = [r if keys is None else {k: r[k] for k in keys if k in r}
            for r in C.read_jsonl(Path(out_dir) / "windows.jsonl")
            if (diagnostic or r.get("arm") not in C.DIAGNOSTIC_ARMS)
            and (twins or r.get("fold") not in C.TWIN_FOLDS)]
    if not rows:
        return pd.DataFrame(columns=["algo", "fold", "seed", "arm", "window"])
    return pd.DataFrame(rows)


def load_members(out_dir: Path, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Every member row of ``<out_dir>/members/*.jsonl`` (one file per job).

    ``columns`` keeps only those keys of each row (member logs are large).
    An empty frame when the directory is missing or empty.
    """
    rows = []
    for path in _member_files(out_dir):
        for row in C.read_jsonl(path):
            rows.append({k: row.get(k) for k in columns} if columns else row)
    if not rows:
        return pd.DataFrame(columns=list(columns or MEMBER_COLS))
    return pd.DataFrame(rows)


def load_sweep(out_dir: Path) -> pd.DataFrame:
    rows = list(C.read_jsonl(Path(out_dir) / "sweep.jsonl"))
    if not rows:
        return pd.DataFrame(columns=SWEEP_COLS)
    return pd.DataFrame(rows)


def best_active_members(
    out_dir: Path, folds=None, arms=None,
) -> tuple[dict[tuple, dict[int, float]], set[tuple]]:
    """``a_star`` per job and window, streamed from the member logs.

    Returns ``({job: {window: max ari_win over is_test == False}}, jobs_seen)``
    with ``job = (algo, fold, seed, arm, config_id)``; ``member_readings`` reads
    the rest of what the logs say.
    """
    readings, seen = member_readings(out_dir, folds, arms)
    return {job: r["star"] for job, r in readings.items() if r["star"]}, seen


def member_readings(out_dir: Path, folds=None, arms=None) -> tuple[dict[tuple, dict], set[tuple]]:
    """Per job and window, what the member log says, one job file at a time.

    Returns ``({job: {"star": ..., "lag_pick": ..., "rho": ...}}, jobs_seen)``
    with ``job = (algo, fold, seed, arm, config_id)``:

    - ``star``: ``{window: max ari_win}`` over the active members
      (``is_test == False``), the best member *on the window itself*.
    - ``lag_pick``: ``{window t: {member_id: ari_win on t}}`` for the members a
      pick by labels made after window ``t-1`` would choose -- the members
      active on ``t`` (the set the incumbent after ``t-1`` was named from,
      challengers accepted on ``t-1`` included) that were feasible on
      ``t-1``, with the best ``ari_win`` there; several when they tie.
      ``regret_table`` breaks a tie in favour of the incumbent, so a window
      whose labels give no reason to move reads the same as the silhouette's
      pick. A window the log has no ``t-1`` for, or with no such member,
      has no entry.
    - ``rho``: ``{window: Spearman}`` between the silhouette ``score`` and
      ``ari_win`` over every member scored on the window (active and on test)
      that was feasible and had a defined silhouette; a window with fewer
      than three of them, or where either reading is constant, has none.
    - ``spread``: ``{window: max - min ari_win}`` over those same members, on
      every window with at least three of them.

    Streaming, because a full benchmark logs millions of member rows and only
    these per-window readings are kept; ``folds`` / ``arms`` skip the other
    jobs' files by name, unread.
    """
    readings: dict[tuple, dict] = {}
    seen: set[tuple] = set()
    for path in _member_files(out_dir, folds, arms):
        jobs: dict[tuple, dict[int, dict]] = {}
        for row in C.read_jsonl(path):
            key = (row["algo"], row["fold"], row["seed"], row["arm"], _cid(row.get("config_id")))
            seen.add(key)
            jobs.setdefault(key, {}).setdefault(int(row["window"]), {})[row["member_id"]] = (
                bool(row.get("is_test")),
                row.get("feasible") is not False and row.get("silhouette_defined") is not False,
                _num(row.get("score")),
                _num(row.get("ari_win")),
            )
        for key, by_window in jobs.items():
            readings[key] = _job_readings(by_window)
    return readings, seen


def _job_readings(by_window: dict[int, dict]) -> dict:
    """``member_readings``' three readings of one job; members are
    ``(is_test, usable, score, ari)`` keyed by id, per window."""
    from scipy.stats import spearmanr

    star, lag_pick, rho, spread = {}, {}, {}, {}
    for w, members in by_window.items():
        active = [m[3] for m in members.values() if not m[0] and m[3] is not None]
        if active:
            star[w] = max(active)
        prev = by_window.get(w - 1)
        if prev:
            cands = {mid: prev[mid][3] for mid, m in members.items()
                     if not m[0] and mid in prev and prev[mid][1] and prev[mid][3] is not None}
            if cands:
                top = max(cands.values())
                lag_pick[w] = {mid: members[mid][3] for mid, a in cands.items() if a == top}
        scored = [(m[2], m[3]) for m in members.values() if m[1] and m[2] is not None and m[3] is not None]
        if len(scored) >= 3:
            s, a = np.array(scored).T
            spread[w] = float(np.ptp(a))
            if np.ptp(s) > 0 and np.ptp(a) > 0:
                rho[w] = float(spearmanr(s, a).statistic)
    return {"star": star, "lag_pick": lag_pick, "rho": rho, "spread": spread}


def _member_files(out_dir: Path, folds=None, arms=None) -> list[Path]:
    """``members/*.jsonl``; with ``folds``/``arms``, only the jobs named
    ``<algo>__<fold>__seed<seed>__<arm>[__cfg<id>]`` that match (a file whose
    name does not parse is always read)."""
    files = sorted((Path(out_dir) / C.MEMBERS_DIR.name).glob("*.jsonl"))
    keep = []
    for path in files:
        parts = path.stem.split("__")
        if len(parts) >= 4 and (
            (folds is not None and parts[1] not in folds) or (arms is not None and parts[3] not in arms)
        ):
            continue
        keep.append(path)
    return keep


def _read_oracle(out_dir: Path) -> dict | None:
    path = Path(out_dir) / C.ORACLE_JSON.name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _oracle_entry(oracle: dict | None, algo: str, fold: str) -> dict | None:
    return ((oracle or {}).get(algo) or {}).get(fold)


def _is_current(row: dict, oracle: dict | None) -> bool:
    if row.get("arm") != "oracle_static" or oracle is None:
        return True
    entry = _oracle_entry(oracle, row.get("algo"), row.get("fold"))
    if entry is None:
        return row.get("status") != "ok"
    return _cid(row.get("config_id")) == _cid(entry.get("config_id"))


def _job(row: dict) -> tuple:
    return (row.get("algo"), row.get("fold"), row.get("seed"), row.get("arm"))


def _none(v):
    """NaN (a key a row did not have) -> None."""
    return None if isinstance(v, float) and math.isnan(v) else v


def _num(v) -> float | None:
    v = _none(v)
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _cid(v) -> int | None:
    f = _num(v)
    return None if f is None else int(f)


def _frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    """Rows as an object frame, so a missing reading stays ``None`` (not NaN)."""
    return pd.DataFrame(rows, columns=columns, dtype=object)


def _seed_stats(runs: pd.DataFrame, metric: str) -> dict[tuple, tuple[float, float, int]]:
    """(algo, fold, arm) -> (mean, sd, n) of ``metric`` over the ``ok`` seeds that have it.

    ``sd`` is 0.0 for a single seed.
    """
    out: dict[tuple, tuple[float, float, int]] = {}
    if runs.empty or metric not in runs:
        return out
    ok = runs[runs["status"] == "ok"]
    for key, grp in ok.groupby(GROUP, sort=True):
        vals = pd.to_numeric(grp[metric], errors="coerce").dropna()
        if len(vals):
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            out[key] = (float(vals.mean()), sd, int(len(vals)))
    return out


# --- summary and gain ------------------------------------------------------------------------

def summary_table(out_dir: Path) -> pd.DataFrame:
    """One row per (algo, fold, arm): mean and sd over the seeds that finished.

    ``n_expected`` is the number of distinct seeds the arm was run with over
    all its cells (every row on file counts, failed and skipped ones too) and
    ``all_seeds_ok`` says whether this cell finished every one of them: spec
    5.1 holds a cell valid only when every seed is ``ok``, and ``analyze``
    reads an invalid cell as no reading. Counted per arm, because
    ``oracle_static`` reruns on seeds of its own (2-6 in the full preset,
    against 1-5 for the protocol arms). Text fields (``SUMMARY_TEXT_FIELDS``)
    carry the lowest seed's value instead of a mean.
    """
    runs = current_runs(out_dir)
    if runs.empty:
        return pd.DataFrame(columns=GROUP)
    split = is_split(runs)
    # Under the split policy a deterministic fixed configuration runs once (no seed of its own): its cells
    # expect one run, apart from the arm's seeded cells.
    kind = runs["seed"].isna() if split else pd.Series(False, index=runs.index)
    expected = runs[runs["arm"] != "sweep"].assign(_once=kind).groupby(["arm", "_once"])["seed"].nunique().to_dict()
    out = []
    for key, grp in runs.groupby(GROUP, sort=True):
        good = grp[grp["status"] == "ok"]
        bad = grp[grp["status"] != "ok"]
        row = dict(zip(GROUP, key))
        once = bool(split and grp["seed"].isna().all())
        row["n_seeds"] = int(len(good))
        row["n_expected"] = 1 if once else int(expected.get((key[2], False), 0))
        row["all_seeds_ok"] = row["n_seeds"] == row["n_expected"]
        #: What the runs of this cell vary in, and how many there are (a cell of a run made once is one).
        row["n_runs"] = int(len(good))
        row["replicates"] = (("none: deterministic, run once" if once else "model seeds" if key[2] in C.FIXED_ARMS
                              else "tuner seeds") if split else "job seeds (tuner and model)")
        row["n_failed"] = int(len(bad))
        row["failed_status"] = ",".join(sorted(set(bad["status"]))) if len(bad) else None
        for f in SUMMARY_FIELDS:
            if f in SUMMARY_TEXT_FIELDS:
                texts = [v for v in good.sort_values("seed")[f] if isinstance(v, str)] if f in good else []
                row[f] = texts[0] if texts else None
                continue
            vals = pd.to_numeric(good[f], errors="coerce").dropna() if f in good else pd.Series(dtype=float)
            row[f] = float(vals.mean()) if len(vals) else None
            # ``lag_ari_win_mean`` -> sd column ``lag_ari_win_sd``, for readability
            row[f"{f.removesuffix('_mean')}_sd" if f.endswith("_mean") else f"{f}_sd"] = (
                float(vals.std(ddof=1)) if len(vals) > 1 else None
            )
        out.append(row)
    return pd.DataFrame(out)


def gain_table(out_dir: Path) -> pd.DataFrame:
    """Every non-default arm against ``default``, per (algo, fold, arm).

    ``gain_tail`` compares ``lag_ari_win_tail_mean`` (the region every arm
    shares), ``gain_all`` compares ``lag_ari_win_mean``; ``throughput_ratio`` is
    the arm's incumbent throughput over the default's. NaN without a default.
    """
    runs = current_runs(out_dir)
    if runs.empty:
        return pd.DataFrame(columns=GAIN_COLS)
    tail, whole = _seed_stats(runs, TAIL), _seed_stats(runs, WHOLE)
    sps = _seed_stats(runs, "incumbent_throughput_sps")
    ok = runs[runs["status"] == "ok"]
    n_ok = ok.groupby(GROUP).size().to_dict() if not ok.empty else {}
    keys = sorted({tuple(k) for k in runs[GROUP].itertuples(index=False)})
    out = []
    for algo, fold, arm in keys:
        if arm == "default":
            continue
        key, base = (algo, fold, arm), (algo, fold, "default")
        row = {"algo": algo, "fold": fold, "arm": arm, "n_seeds": int(n_ok.get(key, 0))}
        for name, stats in (("tail", tail), ("all", whole), ("sps", sps)):
            row[f"arm_{name}"] = stats[key][0] if key in stats else np.nan
            row[f"default_{name}"] = stats[base][0] if base in stats else np.nan
        row["gain_tail"] = row["arm_tail"] - row["default_tail"]
        row["gain_all"] = row["arm_all"] - row["default_all"]
        d = row["default_sps"]
        row["throughput_ratio"] = row["arm_sps"] / d if d == d and d != 0 else np.nan
        out.append(row)
    table = pd.DataFrame(out, columns=GAIN_COLS)
    for c in GAIN_COLS[3:]:
        table[c] = pd.to_numeric(table[c], errors="coerce")
    return table


# --- ceiling and headroom --------------------------------------------------------------------

def config_source(config_id) -> str | None:
    """Where a sweep configuration came from: ``default``, ``sobol`` or ``incumbent``."""
    cid = _cid(config_id)
    if cid is None:
        return None
    return "default" if cid == 0 else "incumbent" if cid >= C.INCUMBENT_ID_BASE else "sobol"


def oracle_table(out_dir: Path) -> pd.DataFrame:
    """The static ceiling per (algo, fold).

    Preferred: the ``oracle_static`` reruns of the configuration
    ``oracle_static.json`` currently names (stale reruns are ignored), averaged
    over seeds, on ``lag_ari_win_tail_mean`` when those rows carry it and
    ``lag_ari_win_mean`` otherwise (``ceiling_metric`` says which). Fallback:
    the sweep's winning point (its mean over the seeds swept), picked and read on the tail when the
    sweep has one and on the whole stream otherwise, as ``sweep.select_oracle``
    picks it; ``ceiling_source = "sweep"``. ``ceiling_all`` is always the same
    configuration's whole-stream reading, the one the regret decomposition's
    ``all`` region compares against.
    ``config_source`` says whether the configuration is River's default, a
    Sobol point or an online arm's incumbent rerun (``sweep --incumbents``).
    """
    runs = current_runs(out_dir)
    sweep = load_sweep(out_dir)
    oracle = _read_oracle(out_dir)
    keys = set()
    if not runs.empty:
        keys |= {(a, f) for a, f in runs[["algo", "fold"]].itertuples(index=False)}
    if not sweep.empty:
        keys |= {(a, f) for a, f in sweep[["algo", "fold"]].itertuples(index=False)}
    keys |= {(a, f) for a, folds in (oracle or {}).items() for f in folds}
    if not keys:
        return _frame([], ORACLE_COLS)
    rerun = (
        runs[(runs["arm"] == "oracle_static") & (runs["status"] == "ok")]
        if not runs.empty else runs
    )
    out = []
    for algo, fold in sorted(keys):
        row = dict.fromkeys(ORACLE_COLS)
        row.update(algo=algo, fold=fold, n_seeds=0)
        grp = rerun[(rerun["algo"] == algo) & (rerun["fold"] == fold)] if not rerun.empty else rerun
        tail = pd.to_numeric(grp[TAIL], errors="coerce").dropna() if TAIL in grp else pd.Series(dtype=float)
        whole = pd.to_numeric(grp[WHOLE], errors="coerce").dropna() if WHOLE in grp else pd.Series(dtype=float)
        entry = _oracle_entry(oracle, algo, fold)
        if len(tail) or len(whole):
            vals, metric = (tail, TAIL) if len(tail) else (whole, WHOLE)
            if entry is not None:
                config_id = _cid(entry.get("config_id"))
            else:
                config_id = _cid(grp["config_id"].iloc[0]) if "config_id" in grp else None
            row.update(
                ceiling=float(vals.mean()), ceiling_metric=metric,
                ceiling_sd=float(vals.std(ddof=1)) if len(vals) > 1 else None,
                ceiling_all=float(whole.mean()) if len(whole) else None,
                ceiling_source="oracle_static", n_seeds=int(len(vals)), config_id=config_id,
            )
        else:
            best = _sweep_best(sweep, algo, fold)
            if best is None and entry is not None:
                metric = entry.get("select_metric") or WHOLE
                if _num(entry.get(metric)) is not None:
                    best = entry, metric
            if best is not None:
                point, metric = best
                row.update(ceiling=_num(point[metric]), ceiling_all=_num(point.get(WHOLE)),
                           ceiling_metric=metric, ceiling_source="sweep", n_seeds=int(point.get("n_seeds") or 1),
                           config_id=_cid(point.get("config_id")))
        row["config_source"] = config_source(row["config_id"])
        out.append(row)
    return _frame(out, ORACLE_COLS)


def _sweep_best(sweep: pd.DataFrame, algo: str, fold: str) -> tuple[dict, str] | None:
    """The sweep's winning row for (algo, fold) and the metric it won on, by the
    rule ``sweep.select_oracle`` uses (``_common.best_static``: the tail first)."""
    if sweep.empty or "algo" not in sweep:
        return None
    grp = sweep[(sweep["algo"] == algo) & (sweep["fold"] == fold)]
    return C.best_static([{k: _none(v) for k, v in r.items()} for r in grp.to_dict("records")])


def headroom_table(out_dir: Path, min_gain: float = C.MIN_CEILING_GAIN) -> pd.DataFrame:
    """How much of the ceiling's gain over ``default`` each arm realises.

    Per (algo, fold), on the ceiling's own metric: ``gain = ceiling - default``,
    ``default_se = sd(default over seeds) / sqrt(n)`` (0.0 for one seed), and
    ``tunable = gain >= min_gain and gain > 1.645 * default_se``. Only a tunable
    fold gets ``headroom_<arm> = (arm - default) / gain``; the others read None
    and say why in ``note`` ("not tunable by ARI"), rather than a ratio of noise.
    ``evolution_value = headroom_confstream - headroom_random_online``, a column only
    when ``random_online`` ran (it is optional since 2026-10-12).
    """
    runs = current_runs(out_dir)
    oracle = oracle_table(out_dir)
    no_ok_point = _swept_without_an_ok_point(out_dir)
    arms = list(HEADROOM_ARMS)
    if not runs.empty:
        arms += sorted(set(runs["arm"]) - set(arms) - {"default"})
    cols = _headroom_cols(arms)
    keys = set()
    if not runs.empty:
        keys |= {(a, f) for a, f in runs[["algo", "fold"]].itertuples(index=False)}
    ceilings = {(r["algo"], r["fold"]): r for r in oracle.to_dict("records")}
    keys |= set(ceilings)
    if not keys:
        table = _frame([], cols)
        table["tunable"] = table["tunable"].astype(bool)
        return table
    stats_by_metric: dict[str, dict] = {}
    out = []
    for algo, fold in sorted(keys):
        o = ceilings.get((algo, fold)) or {}
        metric = o.get("ceiling_metric") or TAIL
        if metric not in stats_by_metric:
            stats_by_metric[metric] = _seed_stats(runs, metric)
        stats = stats_by_metric[metric]
        ceiling = _num(o.get("ceiling"))
        d = stats.get((algo, fold, "default"))
        default = d[0] if d else None
        default_se = (d[1] / math.sqrt(d[2]) if d[2] > 1 else 0.0) if d else None
        gain = ceiling - default if ceiling is not None and default is not None else None
        tunable = bool(gain is not None and gain >= min_gain - _EPS and gain > Z_GATE * default_se)
        row = {
            "algo": algo, "fold": fold, "metric": metric, "default": default,
            "default_se": default_se, "n_seeds_default": d[2] if d else 0, "ceiling": ceiling,
            "ceiling_source": o.get("ceiling_source"), "gain": gain, "tunable": tunable,
        }
        for arm in arms:
            a = stats.get((algo, fold, arm))
            row[f"headroom_{arm}"] = (a[0] - default) / gain if tunable and a else None
        if "evolution_value" in cols:
            hc, hr = row.get("headroom_confstream"), row.get("headroom_random_online")
            row["evolution_value"] = hc - hr if hc is not None and hr is not None else None
        if ceiling is None:
            row["note"] = (
                f"no ceiling: sweep produced no ok point for {algo}/{fold}" if (algo, fold) in no_ok_point
                else "no ceiling: no oracle_static rerun and no sweep"
            )
        elif default is None:
            row["note"] = "no finished default run"
        elif gain < min_gain - _EPS:
            row["note"] = f"not tunable by ARI: ceiling gain {gain:.3f} < {min_gain}"
        elif not tunable:
            row["note"] = (f"not tunable by ARI: ceiling gain {gain:.3f} within default noise "
                           f"({Z_GATE}*se = {Z_GATE * default_se:.3f})")
        else:
            row["note"] = ""
        out.append(row)
    table = _frame(out, cols)
    table["tunable"] = table["tunable"].astype(bool)
    return table


def _swept_without_an_ok_point(out_dir: Path) -> set[tuple[str, str]]:
    """(algo, fold) pairs the sweep ran but produced no ``ok`` point with a reading for:
    in ``sweep.jsonl`` with no such row, or in ``oracle_static.json`` with ``config_id`` None."""
    out = {
        (algo, fold) for algo, folds in (_read_oracle(out_dir) or {}).items()
        for fold, entry in folds.items() if (entry or {}).get("config_id") is None
    }
    sweep = load_sweep(out_dir)
    if not sweep.empty:
        for (algo, fold), grp in sweep.groupby(["algo", "fold"], sort=False):
            if _sweep_best(sweep, algo, fold) is None:
                out.add((algo, fold))
    return out


# --- regret decomposition ----------------------------------------------------------------------

def regret_table(out_dir: Path) -> pd.DataFrame:
    """``A_static - a_lag = R_lag + R_proxy + R_search`` per (algo, fold, online arm, region).

    Two rows per (algo, fold, arm): ``region = "all"`` over every window, and
    ``region = "tail"`` over the windows from the run row's ``tail_from`` on
    (``FREEZE_AFTER_WINDOW`` when the row has none), the region every arm
    shares and the paper's primary one. Per job (algo, fold, seed, arm), over
    the region's windows where the lagged reading ``lag_ari_win`` and the
    incumbent's same-window ``ari_win`` both exist (and the member log's
    ``a_star`` too, when there is one):

    - ``a_lag``  mean ``lag_ari_win`` (the incumbent named after t-1, on window t)
    - ``a_inc``  mean ``ari_win`` of the incumbent named on window t itself
    - ``a_star`` mean over windows of the best active member's ``ari_win``
      (``is_test == False`` rows of ``members/*.jsonl``, plus the incumbent:
      a challenger accepted on window t is logged ``is_test=True`` there)

    then means over seeds. ``A_static`` is the oracle's reading of the same
    region: ``oracle_table().ceiling_all`` for ``"all"``, ``.ceiling`` for
    ``"tail"`` (``ceiling_source`` says where it comes from; the note says when
    the ceiling has no tail reading and the whole-stream one stands in), and

    ``R_lag = a_inc - a_lag``, ``R_proxy = a_star - a_inc``, ``R_search = A_static - a_star``

    so the three sum to ``A_static - a_lag`` by construction, row by row.

    ``a_star`` is picked with the labels of the window it is read on: among
    ``e_size`` members whose ARIs differ by window noise, the best of each
    window is partly that window's luck, which no pick made beforehand can
    have, labelled or not. So ``R_proxy`` overstates what the silhouette
    costs and ``R_search`` understates the search's share. The second
    decomposition removes that luck by giving the labels the silhouette's
    delay:

    - ``a_star_lag`` mean ``ari_win`` on window t of the member a pick by
      labels made after window t-1 chooses (``member_readings``' ``lag_pick``;
      a tie goes to the incumbent named after t-1, then the smallest id)

    ``R_proxy_lag = a_star_lag - a_lag`` (labels against the silhouette, both
    picking after t-1 for window t) and ``R_search_lag = A_static -
    a_star_lag`` (the best fixed configuration against the best the ensemble
    held, as a labelled pick could use it), which sum to ``A_static - a_lag``.
    ``R_search_lag < 0`` means adapting beat the best static configuration.

    Without a member log only ``R_lag`` is defined; without a static oracle
    ``R_search`` and ``R_search_lag`` are None; a region with no such window
    (a tail the run never reached) reads ``n_windows`` 0 and every term None.
    """
    win = load_windows(out_dir)
    if win.empty or "lag_ari_win" not in win or "ari_win" not in win:
        return _frame([], REGRET_COLS)
    win = win[win["arm"].isin(ONLINE_ARMS)]
    if win.empty:
        return _frame([], REGRET_COLS)
    readings, seen = member_readings(out_dir, arms=set(ONLINE_ARMS))
    ceilings = {(r["algo"], r["fold"]): r for r in oracle_table(out_dir).to_dict("records")}
    tail_from = _tail_from_by_job(current_runs(out_dir))
    out = []
    for (algo, fold, arm), grp in win.groupby(GROUP, sort=True):
        seeds = [(seed, g, (algo, fold, seed, arm, None)) for seed, g in grp.groupby("seed", sort=True)]
        logged = sum(key in seen for _, _, key in seeds)
        ceiling = ceilings.get((algo, fold)) or {}
        for region in REGRET_REGIONS:
            jobs = []
            for seed, g, key in seeds:
                if region == "tail":
                    start = tail_from.get((algo, fold, seed, arm), C.FREEZE_AFTER_WINDOW)
                    g = g[pd.to_numeric(g["window"], errors="coerce") >= start]
                job = _regret_job(g, readings.get(key))
                if job is not None:
                    jobs.append(job)
            out.append(_regret_row(algo, fold, arm, region, jobs, ceiling, logged))
    return _frame(out, REGRET_COLS)


def _tail_from_by_job(runs: pd.DataFrame) -> dict[tuple, int]:
    """(algo, fold, seed, arm) -> ``tail_from`` of the ``ok`` run rows that carry one."""
    if runs.empty or "tail_from" not in runs:
        return {}
    out = {}
    for row in runs[runs["status"] == "ok"].to_dict("records"):
        start = _num(row.get("tail_from"))
        if start is not None:
            out[(row["algo"], row["fold"], row["seed"], row["arm"])] = int(start)
    return out


def _regret_row(algo: str, fold: str, arm: str, region: str, jobs: list[dict], ceiling: dict,
                logged: int) -> dict:
    A = _num(ceiling.get("ceiling_all" if region == "all" else "ceiling"))
    row = dict.fromkeys(REGRET_COLS)
    row.update(algo=algo, fold=fold, arm=arm, region=region, n_seeds=len(jobs), n_windows=0,
               A_static=A, ceiling_source=_none(ceiling.get("ceiling_source")))
    if not jobs:
        where = " at or after tail_from" if region == "tail" else ""
        row["note"] = f"no window with both lag_ari_win and ari_win{where}"
        return row
    notes = []
    with_star = [j for j in jobs if j["a_star"] is not None]
    use = with_star or jobs
    a_lag = float(np.mean([j["a_lag"] for j in use]))
    a_inc = float(np.mean([j["a_inc"] for j in use]))
    a_star = float(np.mean([j["a_star"] for j in with_star])) if with_star else None
    # over the same seeds as a_lag, or not at all: the two terms must sum to A_static - a_lag
    lagged = [j["a_star_lag"] for j in use]
    a_star_lag = float(np.mean(lagged)) if with_star and None not in lagged else None
    row.update(
        n_seeds=len(use), n_windows=int(sum(j["n"] for j in use)),
        a_lag=a_lag, a_inc=a_inc, a_star=a_star, R_lag=a_inc - a_lag,
        R_proxy=a_star - a_inc if a_star is not None else None,
        R_search=A - a_star if A is not None and a_star is not None else None,
        a_star_lag=a_star_lag,
        R_proxy_lag=a_star_lag - a_lag if a_star_lag is not None else None,
        R_search_lag=A - a_star_lag if A is not None and a_star_lag is not None else None,
    )
    if with_star and a_star_lag is None:
        notes.append("no window with a previous one in the member log: no a_star_lag")
    if not with_star:
        notes.append(NO_MEMBERS_NOTE if not logged else "member log has no active-member ari_win")
    elif len(with_star) < len(jobs):
        notes.append(f"member log for {len(with_star)} of {len(jobs)} seeds: every term over those")
    if A is None:
        notes.append(NO_ORACLE_NOTE)
    elif region == "tail" and ceiling.get("ceiling_metric") != TAIL:
        notes.append("A_static is the whole-stream reading: the ceiling has no tail reading")
    row["note"] = "; ".join(notes)
    return row


def _a_star(g: pd.DataFrame, star: dict[int, float] | None) -> pd.Series | None:
    """Per window row of one job: the best active member's ``ari_win``.

    The member log's ``is_test == False`` rows, plus the incumbent itself: a
    challenger accepted on window t is logged with ``is_test=True`` there, yet
    it is active when the incumbent is named and may be the one named. Without
    it ``a_star < a_inc`` on such windows and ``R_proxy`` turns negative.
    NaN on windows the member log does not cover.
    """
    if not star:
        return None
    s = pd.to_numeric(g["window"].map(star), errors="coerce")
    if "ari_win" in g:
        inc = pd.to_numeric(g["ari_win"], errors="coerce")
        s = s.where(s.isna(), np.fmax(s, inc))
    return s


def _a_star_lag(g: pd.DataFrame, picks: dict[int, dict] | None) -> pd.Series | None:
    """Per window row of one job: ``ari_win`` on window t of the member labels
    picked after t-1 (``member_readings``' ``lag_pick``). A tie goes to the
    incumbent named on t-1, then to the smallest member id. NaN where the
    log has no pick for the window."""
    if not picks:
        return None
    inc = dict(zip(g["window"], g["incumbent_id"])) if "incumbent_id" in g else {}

    def one(w):
        tied = picks.get(int(w))
        if not tied:
            return np.nan
        prev = inc.get(w - 1)
        value = tied[prev] if prev in tied else tied[min(tied)]
        return np.nan if value is None else value

    return pd.Series([one(w) for w in g["window"]], index=g.index, dtype=float)


def _regret_series(g: pd.DataFrame, readings: dict | None) -> pd.DataFrame:
    """Per window of one job: the four readings of the regret decomposition, and
    ``used``, the windows ``_regret_job`` averages over. ``a_star`` / ``a_star_lag``
    are NaN throughout when the member log cannot give them on any usable window."""
    g = g.drop_duplicates("window", keep="last")
    lag = pd.to_numeric(g["lag_ari_win"], errors="coerce")
    inc = pd.to_numeric(g["ari_win"], errors="coerce")
    mask = lag.notna() & inc.notna()
    s = _a_star(g, (readings or {}).get("star"))
    sl = _a_star_lag(g, (readings or {}).get("lag_pick")) if s is not None else None
    if s is not None:
        if (mask & s.notna()).any():
            mask = mask & s.notna()
        else:
            s = sl = None
    if sl is not None:
        if (mask & sl.notna()).any():
            mask = mask & sl.notna()
        else:
            sl = None
    nan = np.full(len(g), np.nan)
    return pd.DataFrame({
        "window": g["window"].to_numpy(), "lag_ari_win": lag.to_numpy(dtype=float),
        "ari_win": inc.to_numpy(dtype=float),
        "a_star": s.to_numpy(dtype=float) if s is not None else nan,
        "a_star_lag": sl.to_numpy(dtype=float) if sl is not None else nan,
        "used": mask.to_numpy(dtype=bool),
    })


def _regret_job(g: pd.DataFrame, readings: dict | None) -> dict | None:
    used = _regret_series(g, readings)
    used = used[used["used"]]
    if used.empty:
        return None

    def mean(col):  # a reading the log gives on every used window, or on none of them
        return float(used[col].mean()) if used[col].notna().all() else None

    return {
        "n": int(len(used)), "a_lag": mean("lag_ari_win"), "a_inc": mean("ari_win"),
        "a_star": mean("a_star"), "a_star_lag": mean("a_star_lag"),
    }


def regret_windows(out_dir: Path, arms=ONLINE_ARMS, region: str = "all") -> pd.DataFrame:
    """Per window of every job of ``arms``: what ``regret_table`` averages, before averaging.

    Columns ``algo, fold, seed, arm, window, tail_from`` and ``_regret_series``' readings;
    ``used`` marks the windows a job's means rest on. ``region="tail"`` keeps the windows
    from the job's ``tail_from`` on before ``used`` is decided, exactly as ``regret_table``
    does for its tail rows, so a subset of the used windows (every other one, say) can be
    averaged the same way the table averages all of them.
    """
    if region not in REGRET_REGIONS:
        raise ValueError(f"region must be one of {REGRET_REGIONS}, got {region!r}")
    cols = ["algo", "fold", "seed", "arm", "window", "tail_from", "lag_ari_win", "ari_win",
            "a_star", "a_star_lag", "used"]
    win = load_windows(out_dir)
    if win.empty or "lag_ari_win" not in win or "ari_win" not in win:
        return pd.DataFrame(columns=cols)
    win = win[win["arm"].isin(list(arms))]
    if win.empty:
        return pd.DataFrame(columns=cols)
    readings, _ = member_readings(out_dir, arms=set(arms))
    tail_from = _tail_from_by_job(current_runs(out_dir))
    frames = []
    for (algo, fold, arm, seed), g in win.groupby(GROUP + ["seed"], sort=True):
        start = tail_from.get((algo, fold, seed, arm), C.FREEZE_AFTER_WINDOW)
        if region == "tail":
            g = g[pd.to_numeric(g["window"], errors="coerce") >= start]
        ser = _regret_series(g, readings.get((algo, fold, seed, arm, None)))
        ser.insert(0, "tail_from", start)
        for col, value in (("arm", arm), ("seed", seed), ("fold", fold), ("algo", algo)):
            ser.insert(0, col, value)
        frames.append(ser)
    return pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)


# --- silhouette against ARI --------------------------------------------------------------------

def proxy_table(out_dir: Path, min_spread: float = C.MIN_CEILING_GAIN) -> pd.DataFrame:
    """Does the silhouette order configurations the way ARI does? Per (algo, fold, online arm, region).

    On every window, the Spearman correlation between the silhouette and the
    ARI of the members scored on it (``member_readings``' ``rho``: feasible
    members with a defined silhouette, active and on test, at least three,
    neither reading constant); the mean over the region's windows per seed,
    then over seeds. ``region`` is ``all`` or ``tail`` as in ``regret_table``.

    ``ari_spread`` is the mean, over the same windows and seeds, of the range
    of those members' ARIs. Below ``min_spread`` (the ceiling gate's minimum
    gain) ARI barely tells the members apart and a rank correlation with it
    reads noise, so ``spearman`` is left out and ``note`` says why. The gate
    is on the members of a window, not on the static ceiling: a fold where no
    fixed configuration beats the default can still have members that differ
    on every window. Where ``R_proxy_lag`` says what the silhouette's pick
    costs, this says how well it ranks the configurations as a whole.
    """
    readings, _ = member_readings(out_dir, arms=set(ONLINE_ARMS))
    if not readings:
        return _frame([], PROXY_COLS)
    tail_from = _tail_from_by_job(current_runs(out_dir))
    cells: dict[tuple, dict[str, list[tuple]]] = {}
    for (algo, fold, seed, arm, _), r in readings.items():
        if arm not in ONLINE_ARMS:
            continue
        start = tail_from.get((algo, fold, seed, arm), C.FREEZE_AFTER_WINDOW)
        for region in REGRET_REGIONS:
            keep = (lambda w: True) if region == "all" else (lambda w: w >= start)
            rho = [v for w, v in r["rho"].items() if keep(w)]
            spread = [v for w, v in r["spread"].items() if keep(w)]
            cells.setdefault((algo, fold, arm), {}).setdefault(region, []).append((
                len(rho), float(np.mean(rho)) if rho else None, float(np.mean(spread)) if spread else None,
            ))
    out = []
    for (algo, fold, arm), regions in sorted(cells.items()):
        for region in REGRET_REGIONS:
            per_seed = regions.get(region, [])
            means = [m for _, m, _ in per_seed if m is not None]
            spreads = [sp for _, _, sp in per_seed if sp is not None]
            spread = float(np.mean(spreads)) if spreads else None
            row = {"algo": algo, "fold": fold, "arm": arm, "region": region,
                   "n_seeds": len(means), "n_windows": int(sum(n for n, _, _ in per_seed)),
                   "spearman": None, "ari_spread": spread, "note": ""}
            if not means:
                row["note"] = "no window with three or more scored members and both readings varying"
            elif spread is None or spread < min_spread - _EPS:
                row["note"] = (f"ARI spread among members {spread:.3f} < {min_spread}: "
                               "ARI barely tells the configurations apart")
            else:
                row["spearman"] = float(np.mean(means))
            out.append(row)
    return _frame(out, PROXY_COLS)


# --- drift adaptation --------------------------------------------------------------------------

def drift_table(out_dir: Path, delta: float = 0.05, horizon: int = 10) -> pd.DataFrame:
    """Drop and recovery of the lagged ARI around each drift point, per (algo, fold, arm).

    Drift points: the run row's ``drift_points`` (sample indices), else the
    fold's own at the cap the run used (``_common.drift_points``); the drift
    window is ``drift_point // h``. Per seed:

    - ``pre = lag(window - 1)``; ``drop_depth = pre - min lag over [window, window + horizon)``
    - ``recovery_windows``: the first ``t >= window`` from which
      ``lag(t) >= ref(t) - delta`` holds for 3 windows in a row, minus
      ``window``; ``ref`` is the best active member (``a_star``, incumbent
      included) when the job has a member log and more than one active member
      at the drift window, else ``pre`` (with one active member ``a_star`` *is*
      the lagged incumbent and recovery would read 0). The run must finish
      before the next drift window; None if it never happens.
    - ``param_ratio`` (``scale_drift``/``mixed_drift`` only): the first ``scaled``
      parameter of the incumbent at ``window + recovery_windows`` over its value
      at ``window - 1``; a tuner that tracks the scale reads the scale factor.

    Over seeds: means of ``pre`` and ``drop_depth``; ``recovery_windows`` is the
    median seed's (a seed that never recovers counts as never; rounded up;
    None when the median seed never recovered), ``n_recovered`` counts the
    seeds that did; ``param_ratio`` is the median over seeds that have one.
    """
    runs = current_runs(out_dir)
    if runs.empty:
        return _frame([], DRIFT_COLS)
    ok = runs[runs["status"] == "ok"]
    jobs = []
    for row in ok.to_dict("records"):
        points = _drift_points_of(row)
        if points:
            jobs.append((row, points))
    if not jobs:
        return _frame([], DRIFT_COLS)
    win = load_windows(out_dir)
    if win.empty or "lag_ari_win" not in win:
        return _frame([], DRIFT_COLS)
    # A run made once has no seed of its own (split seed policy): a missing seed is one key, never dropped.
    groups = {(a, f, _seed_key(s), arm): g
              for (a, f, s, arm), g in win.groupby(["algo", "fold", "seed", "arm"], sort=False, dropna=False)}
    best, _ = best_active_members(out_dir, folds={row["fold"] for row, _ in jobs})
    per: dict[tuple, list[dict]] = {}
    for row, points in jobs:
        algo, fold, seed, arm = row["algo"], row["fold"], row["seed"], row["arm"]
        g = groups.get((algo, fold, _seed_key(seed), arm))
        if g is None:
            continue
        cid = _cid(row.get("config_id"))
        if "config_id" in g:
            g = g[[_cid(v) == cid for v in g["config_id"]]]
        g = g.drop_duplicates("window", keep="last")
        lag = {int(w): _num(v) for w, v in zip(g["window"], g["lag_ari_win"])}
        params = {int(w): p for w, p in zip(g["window"], g["params"])} if "params" in g else {}
        star = best.get((algo, fold, seed, arm, cid))
        s = _a_star(g, star)
        star = {int(w): v for w, v in zip(g["window"], s) if v == v} if s is not None else None
        n_active = (
            {int(w): _num(v) for w, v in zip(g["window"], g["n_active"])} if "n_active" in g else {}
        )
        h = int(_num(row.get("h")) or C.H)
        windows = [p // h for p in points]
        for i, (point, tw) in enumerate(zip(points, windows)):
            nxt = windows[i + 1] if i + 1 < len(windows) else None
            # one active member (default, oracle_static, a frozen ensemble): its best
            # member *is* the lagged incumbent, so recovery is read against ``pre``
            single = (n_active.get(tw) or 0) == 1
            res = _drift_one(lag, params, None if single else star, algo, fold, tw, nxt, delta, horizon)
            per.setdefault((algo, fold, arm, point, tw), []).append(res)
    out = []
    for (algo, fold, arm, point, tw), seeds in sorted(per.items(), key=lambda kv: kv[0]):
        rec = [s["recovery"] for s in seeds]
        med = float(np.median([r if r is not None else math.inf for r in rec]))
        pres = [s["pre"] for s in seeds if s["pre"] is not None]
        drops = [s["drop"] for s in seeds if s["drop"] is not None]
        ratios = [s["ratio"] for s in seeds if s["ratio"] is not None]
        out.append({
            "algo": algo, "fold": fold, "arm": arm, "drift_point": int(point), "window": int(tw),
            "n_seeds": len(seeds),
            "pre": float(np.mean(pres)) if pres else None,
            "drop_depth": float(np.mean(drops)) if drops else None,
            "recovery_windows": None if math.isinf(med) else int(math.ceil(med)),
            "n_recovered": sum(r is not None for r in rec),
            "ref": ",".join(sorted({s["ref"] for s in seeds})),
            "param": next((s["param"] for s in seeds if s["param"]), None),
            "param_ratio": float(np.median(ratios)) if ratios else None,
        })
    return _frame(out, DRIFT_COLS)


def _drift_points_of(row: dict) -> tuple[int, ...]:
    pts = row.get("drift_points")
    if isinstance(pts, (list, tuple)):
        return tuple(int(p) for p in pts)
    cap = _num(row.get("n_samples_cap"))
    try:
        return tuple(int(p) for p in C.drift_points(row["fold"], int(cap) if cap else None))
    except (KeyError, ValueError):
        return ()


def _drift_one(lag: dict, params: dict, star: dict | None, algo: str, fold: str,
               tw: int, nxt: int | None, delta: float, horizon: int) -> dict:
    pre = lag.get(tw - 1)
    span = [lag[t] for t in range(tw, tw + horizon) if lag.get(t) is not None]
    drop = pre - min(span) if pre is not None and span else None

    def ref(t):
        return star.get(t) if star else pre

    def ok(t):
        v, r = lag.get(t), ref(t)
        return v is not None and r is not None and (nxt is None or t < nxt) and v >= r - delta - _EPS

    recovery = None
    last = max(lag) if lag else tw - 1
    for t in range(tw, last - RECOVERY_RUN + 2):
        if all(ok(t + k) for k in range(RECOVERY_RUN)):
            recovery = t - tw
            break
    name = _scaled_param(algo) if fold in SCALE_DRIFT_FOLDS else None
    ratio = None
    if name and recovery is not None:
        after = _num((params.get(tw + recovery) or {}).get(name))
        before = _num((params.get(tw - 1) or {}).get(name))
        ratio = after / before if after is not None and before else None
    return {"pre": pre, "drop": drop, "recovery": recovery, "ratio": ratio, "param": name,
            "ref": "a_star" if star else "pre"}


def _scaled_param(algo: str) -> str | None:
    from .spaces import SPACES

    space = SPACES.get(algo)
    if space is None:
        return None
    return next((p.name for p in space.params if p.kind == "scaled"), None)


# --- curves and the markdown report ----------------------------------------------------------

def curves(out_dir: Path) -> dict[str, pd.DataFrame]:
    """Per fold: lagged ARI and silhouette vs window, averaged over seeds."""
    win = load_windows(out_dir)
    if win.empty:
        return {}
    cols = [c for c in ("lag_ari_win", "lag_score", "score", "lag_n_pred_labels",
                        "ensemble_runtime_s", "wall_s") if c in win]
    out = {}
    for fold, grp in win.groupby("fold"):
        agg = (
            grp.groupby(["algo", "arm", "window"], sort=True)[cols]
            .agg(["mean", "count"])
        )
        agg.columns = [f"{a}_{b}" if b != "mean" else a for a, b in agg.columns]
        out[fold] = agg.reset_index()
    return out


def _md_table(df: pd.DataFrame, cols: list[str], digits: int = 3) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |\n" for r in df.to_dict("records"))
    return head + body


TABLE_A_FIELDS = (
    "lag_ari_A_kmeans_tail_mean", "lag_ari_A_dbscan_tail_mean", "lag_ari_A_kmeans_mean",
    "lag_ari_A_dbscan_mean", "lag_ssq_micro_mean", "lag_n_micro_centers_mean",
)


#: The lagged ARI over every labelled window of the tail, single-class ones included (``run._incumbent_fields``).
TAIL_ALL = "lag_ari_all_win_tail_mean"
ALL_WINDOW_COLS = ["algo", "fold", "arm", "n_runs", TAIL, TAIL_ALL, "difference", "single_class_window_share"]


def all_window_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (algo, fold, arm) of the ok runs that carry it: the tail mean of the lagged ARI as every table reads
    it (``TAIL``: a window with a single true class has no reading and is in no mean) beside the tail mean over
    EVERY labelled window (``TAIL_ALL``: on a single-class window the ARI is 1 when the prediction has one
    label too and 0 otherwise), ``difference`` = the second minus the first, and the share of single-class
    windows of the stream. Means over the runs of the cell. On a stream without single-class windows the two
    readings are the same number; where they differ, the difference says how the excluded windows would move
    the reading. Runs written before the field existed have no row."""
    if runs.empty or TAIL_ALL not in runs or TAIL not in runs:
        return pd.DataFrame(columns=ALL_WINDOW_COLS)
    ok = runs[runs["status"] == "ok"].copy()
    for c in (TAIL, TAIL_ALL, "single_class_window_share"):
        ok[c] = pd.to_numeric(ok[c], errors="coerce") if c in ok else np.nan
    ok = ok.dropna(subset=[TAIL_ALL])
    if ok.empty:
        return pd.DataFrame(columns=ALL_WINDOW_COLS)
    g = ok.groupby(GROUP, sort=True)
    out = pd.DataFrame({"n_runs": g.size(), TAIL: g[TAIL].mean(), TAIL_ALL: g[TAIL_ALL].mean(),
                        "single_class_window_share": g["single_class_window_share"].mean()}).reset_index()
    out["difference"] = out[TAIL_ALL] - out[TAIL]
    return out[ALL_WINDOW_COLS]


def write_report(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    rep = out_dir / "report"
    rep.mkdir(parents=True, exist_ok=True)
    written = []

    table = summary_table(out_dir)
    gain = gain_table(out_dir)
    oracle = oracle_table(out_dir)
    headroom = headroom_table(out_dir)
    regret = regret_table(out_dir)
    proxy = proxy_table(out_dir)
    drift = drift_table(out_dir)
    for name, df in (("summary", table), ("gain", gain), ("oracle", oracle), ("headroom", headroom),
                     ("regret", regret), ("proxy", proxy), ("drift", drift)):
        p = rep / f"{name}.csv"
        df.to_csv(p, index=False)
        written.append(p)
    for fold, df in curves(out_dir).items():
        p = rep / f"curves_{fold}.csv"
        df.to_csv(p, index=False)
        written.append(p)

    runs = current_runs(out_dir)
    every = all_window_table(runs)
    if len(every):                              # runs made before the field existed write no such table
        p = rep / "all_windows.csv"
        every.to_csv(p, index=False)
        written.append(p)
    lines = ["# conf_pipeline report", ""]
    lines.append(
        "Every quality number is the *lagged* reading: the incumbent named after "
        "window t-1, scored on window t. `score` is the batch silhouette in [-1, 1] "
        "(-1 when undefined); `ari_win` is the ARI inside the window. The partition these ARIs read is "
        f"named by `ari_basis`, here {_basis_text(runs)}. No whole-stream ARI is reported: it would join the "
        "labels of every window and of every incumbent, which name no common clusters. "
        f"{scaling_text(runs)} "
        "`*_tail_*` columns cover the windows from `tail_from` on (two windows after the freeze window in runs "
        "since 2026-11-08, the first a decision taken after the freeze can reach; the freeze window itself before), "
        "the region every arm shares; they are the headline numbers. A window with a single "
        "true class has no external reading (ARI would only say whether the prediction had one "
        "label) and is left out of every mean: `n_single_class_windows` counts them and "
        "`lag_ari_n_windows` / `lag_ari_n_windows_tail` count the windows the lagged ARI rests on."
    )
    lines += ["", "## Summary (mean over seeds)", ""]
    if not table.empty:
        cols = ["algo", "fold", "arm", "n_seeds", "lag_ari_win_tail_mean", "lag_ari_win_tail_sd",
                "lag_ari_n_windows_tail", "lag_ari_win_mean", "lag_ari_win_sd", "lag_ari_n_windows",
                "n_single_class_windows", "lag_score_mean", "lag_seq_ari_win_tail_mean",
                "incumbent_throughput_sps", "ensemble_runtime_s", "tuning_overhead", "lag_memory_mb_peak",
                "lag_n_pred_labels_mean", "n_switches", "switch_cost", "lag_undefined_share",
                "single_class_window_share", "frozen_at_window"]
        lines.append(_md_table(table, [c for c in cols if c in table]))

    moved = every[every["single_class_window_share"] > 0] if len(every) else every
    if len(every):
        lines += ["", "## Every labelled window", "",
                  f"`all_windows.csv` sets the headline reading (`{TAIL}`, single-class windows left out) beside the "
                  f"same mean over every labelled window (`{TAIL_ALL}`: on a window with one true class the ARI is 1 "
                  "when the prediction has one label too, 0 otherwise). The two are one number on a stream without "
                  "single-class windows; below, the cells of the streams that have some.", ""]
        lines.append(_md_table(moved, ALL_WINDOW_COLS) if len(moved) else "no stream of this dir has a single-class window")

    lines += ["", "## Arms vs default", ""]
    lines.append(
        "`gain_tail` / `gain_all`: the arm's lagged ARI minus the default's, on the tail "
        "and on the whole stream; `throughput_ratio`: incumbent throughput over the default's."
    )
    lines.append("")
    lines.append(_md_table(gain, GAIN_COLS) if not gain.empty else "no non-default arm")

    lines += ["", "## Ceiling and headroom", ""]
    lines.append(
        "The ceiling is the static oracle's lagged ARI (its reruns, else the sweep's best "
        "point). `headroom_<arm> = (arm - default) / (ceiling - default)`, reported only when "
        f"the fold is tunable: `ceiling - default >= {C.MIN_CEILING_GAIN}` and "
        f"`> {Z_GATE} * se(default)`. `evolution_value = headroom_confstream - headroom_random_online` "
        "appears only when the optional `random_online` arm ran."
    )
    lines.append("")
    if not oracle.empty:
        lines.append(_md_table(oracle, ORACLE_COLS))
        lines.append("")
    if not headroom.empty:
        cols = [c for c in headroom.columns if c not in ("n_seeds_default",)]
        lines.append(_md_table(headroom, cols))
    else:
        lines.append("no (algo, fold) with a ceiling")

    lines += ["", "## Regret decomposition", ""]
    lines.append(
        "Two decompositions of `A_static - a_lag`, means over windows then seeds. The primary one "
        "gives the labels the silhouette's one-window delay: `a_star_lag` is the ARI on window t "
        "of the member a pick by labels made after window t-1 chooses (a tie goes to the "
        "incumbent), so `R_proxy_lag = a_star_lag - a_lag` is what picking by silhouette instead "
        "of labels costs and `R_search_lag = A_static - a_star_lag` is what the ensemble's "
        "configurations fall short of the best static one (negative: adapting beat it). The "
        "same-window one, `R_lag + R_proxy + R_search`, measures against `a_star`, the best "
        "active member on window t picked with window t's own labels: `R_lag = a_inc - a_lag` "
        "(one window of delay), `R_proxy = a_star - a_inc`, `R_search = A_static - a_star`. "
        "`a_star` keeps each window's luck among members whose ARIs differ by noise, so "
        "`R_proxy` overstates the silhouette's cost and `R_search` understates the search's; "
        "read it as a bound. Two rows per arm: `region = tail` covers the windows from the run's "
        "`tail_from` on, the region every arm shares and the primary one, against the oracle's "
        "tail reading; `region = all` covers the whole stream, against its whole-stream reading. "
        "`ceiling_source` says where `A_static` comes from."
    )
    lines.append("")
    lines.append(_md_table(regret, REGRET_COLS) if not regret.empty else "no online arm with lagged windows")

    lines += ["", "## Silhouette against ARI", ""]
    lines.append(
        "On every window, the Spearman correlation between the silhouette and the ARI of the "
        "members scored on it (feasible, silhouette defined, active and on test, at least "
        "three, neither reading constant), averaged over windows then seeds: 1 when the "
        "silhouette orders the configurations as ARI does, 0 when the orders are unrelated. "
        f"`ari_spread` is the mean range of those members' ARIs; below {C.MIN_CEILING_GAIN} ARI "
        "barely tells the configurations apart, the correlation would read noise, and `note` "
        "says so instead of giving it."
    )
    lines.append("")
    lines.append(_md_table(proxy, PROXY_COLS) if not proxy.empty else "no member log of an online arm")

    lines += ["", "## Drift adaptation", ""]
    lines.append(
        "Per drift point: `pre` = lagged ARI on the window before; `drop_depth` = pre minus "
        "the lowest lagged ARI over the next 10 windows; `recovery_windows` = windows until the "
        "lagged ARI stays within 0.05 of `ref` for 3 windows (— = never; `ref` is the best "
        "active member, or `pre` without a member log or with a single active member); "
        "`param_ratio` = the scaled parameter after recovery over before the drift."
    )
    lines.append("")
    lines.append(_md_table(drift, DRIFT_COLS) if not drift.empty else "no drift points in these runs")

    lines += ["", "## Table A (common reclustering)", ""]
    have_a = [f for f in TABLE_A_FIELDS if f in table and table[f].notna().any()] if not table.empty else []
    if have_a:
        lines.append(
            "The same reclusterer (k-means with k = true classes; DBSCAN) on every algorithm's "
            "micro-clusters, so the gap left between algorithms is the online phase's."
        )
        lines.append("")
        cols = ["algo", "fold", "arm", "n_seeds", "lag_ari_win_tail_mean", *TABLE_A_FIELDS]
        rows = table[table[have_a].notna().any(axis=1)]
        lines.append(_md_table(rows, [c for c in cols if c in rows]))
    errors = (
        table[pd.to_numeric(table["lag_table_a_error_share"], errors="coerce") > 0]
        if "lag_table_a_error_share" in table else table.iloc[0:0]
    )
    if not have_a and errors.empty:
        lines.append("no Table A fields in runs.jsonl (runs predate the common reclusterer)")
    if not errors.empty:
        if have_a:
            lines.append("")
        lines.append(
            "Cells where the common reclusterer failed on some lagged windows: the share of lagged "
            "windows with an error, and the first message (lowest seed). Table A never stops a "
            "run, so those windows are simply missing from the means."
        )
        lines.append("")
        first = errors["lag_table_a_first_error"].map(
            lambda v: " ".join(v.split()).replace("|", "/") if isinstance(v, str) else v
        )
        lines.append(_md_table(errors.assign(lag_table_a_first_error=first),
                               ["algo", "fold", "arm", "n_seeds", "lag_table_a_error_share",
                                "lag_table_a_first_error"]))

    env = environment_table(out_dir)
    lines += ["", "## Where the jobs ran", ""]
    if env.empty:
        lines.append(f"no {C.ENVIRONMENT_JSONL.name} (results made before the environment was recorded)")
    else:
        p = rep / "environment.csv"
        env.to_csv(p, index=False)
        written.append(p)
        lines.append("One row per machine and software stack the commands that ran jobs into this "
                     "directory were started on; runtimes measured on two rows are not comparable.")
        lines.append("")
        lines.append(_md_table(env, list(env.columns)))

    failed = runs[runs["status"] != "ok"] if not runs.empty else runs
    lines += ["", "## Runs that did not finish", ""]
    if len(failed):
        lines.append(_md_table(failed, ["algo", "fold", "seed", "arm", "status", "error"]))
    else:
        lines.append("none")
    lines += ["", "## Files", ""]
    lines += [f"- `{p.name}`" for p in written]
    md = rep / "report.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(md)

    written += _plots(out_dir, rep)
    return written


#: What tells two machines or software stacks apart in ``environment.jsonl``.
ENVIRONMENT_KEYS = ("cpu_model", "cpu_count_physical", "cpu_count_logical", "ram_total_gb", "os",
                    "python", "river_version", "river_git_head", "python_hash_seed")


def environment_table(out_dir: Path) -> pd.DataFrame:
    """The distinct environments of ``<out_dir>/environment.jsonl``, with the first and last
    time a command started on each and how many did."""
    rows = list(C.read_jsonl(Path(out_dir) / C.ENVIRONMENT_JSONL.name))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for k in ENVIRONMENT_KEYS:
        if k not in df:
            df[k] = None
    df["sklearn"] = [(lib or {}).get("scikit-learn") if isinstance(lib, dict) else None
                     for lib in df.get("libraries", pd.Series([None] * len(df)))]
    keys = [*ENVIRONMENT_KEYS, "sklearn"]
    g = df.astype({k: str for k in keys}).groupby(keys, sort=False, dropna=False)["time"]
    out = g.agg(first="min", last="max", n_commands="count").reset_index()
    return out.sort_values("first").reset_index(drop=True)


def _plots(out_dir: Path, rep: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # matplotlib is optional (requirements.txt)
        return []
    written = []
    for fold, df in curves(out_dir).items():
        if "lag_ari_win" not in df:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        for (algo, arm), grp in df.groupby(["algo", "arm"]):
            style = "-" if arm == "confstream" else "--"
            axes[0].plot(grp["window"], grp["lag_ari_win"], style, label=f"{algo} ({arm})")
            if "lag_score" in grp:
                axes[1].plot(grp["window"], grp["lag_score"], style, label=f"{algo} ({arm})")
        axes[0].set_title(f"{fold}: lagged ARI per window")
        axes[1].set_title(f"{fold}: lagged silhouette per window")
        for ax in axes:
            ax.set_xlabel("window")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        p = rep / f"curves_{fold}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)
    return written


# --- the mechanism campaign's paired contrasts (E1, E2, E5) ---------------------------------------

#: ``(a, b, what a - b asks)``: every contrast is read per replicate on the tail windows both arms read.
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("scaled_default", "default", "E1: River's defaults in units of s against the raw defaults"),
    ("confstream", "scaled_default", "E1: what online tuning adds once the defaults are in units of s"),
    ("frozen_reinit", "frozen_prefix", "E2: renewing the model with the configuration frozen"),
    ("confstream", "frozen_reinit", "E2: changing the configuration beyond renewal"),
    ("confstream", "random_online", "E5: evolutionary against uniform sampling of children (same schedule; not "
                                    "a matched-compute comparison)"),
    # The mechanism branches (_common.BRANCH_ARMS), read only where a dir holds them. In the paper's
    # numbering these are E3; the labels above keep the campaign's own numbering.
    ("frozen_ensemble", "frozen_prefix", "branch: continued selection among the kept portfolio, no new model"),
    ("portfolio_renewal", "frozen_ensemble", "branch: renewing the portfolio's models, its configurations fixed"),
    ("confstream", "portfolio_renewal", "branch: changing configurations beyond renewing the portfolio (with the "
                                        "difference of replacement rule; the chain reads it as the two links "
                                        "through clone_after_prefix)"),
    ("clone_after_prefix", "portfolio_renewal", "branch: the renewal-policy transition: the tuner's renewal (a parent "
                                                "drawn by roulette, a fresh model of its configuration replacing any "
                                                "member but the best) against renewing the kept portfolio in "
                                                "rotation, each fresh model meeting its own configuration's"),
    ("confstream", "clone_after_prefix", "branch: configuration perturbation under parent-clone renewal: the "
                                         "tuner's children against exact copies of their parents' configurations, "
                                         "same parent draw, schedule and replacement rule"),
    ("confstream", "random_after_prefix", "branch: evolutionary against uniform children from the same state "
                                          "(same schedule; not a matched-compute comparison)"),
    ("portfolio_renewal", "frozen_prefix", "branch: renewing the kept portfolio against the frozen single model"),
    ("random_after_prefix", "frozen_prefix", "branch: uniform search from the same state against the frozen single "
                                             "model"),
    ("clone_after_prefix", "frozen_prefix", "branch: parent-clone renewal against the frozen single model"),
    ("confstream", "frozen_prefix", "branch: evolutionary search after the freeze against the frozen single model"),
    # Equal budget (C.MATCHED_ARMS): the frozen single model tuned before the freeze with the models confstream
    # evaluates over the whole stream, so both sides evaluate as many models in all.
    ("confstream", "frozen_prefix_matched", "equal budget: evolutionary search spread over the stream against the "
                                            "same budget spent before the freeze"),
    ("random_after_prefix", "frozen_prefix_matched", "equal budget: uniform search spread over the stream against "
                                                     "the same budget spent before the freeze"),
    ("portfolio_renewal", "frozen_prefix_matched", "equal budget: renewing the kept portfolio against the same "
                                                   "budget spent before the freeze"),
    ("clone_after_prefix", "frozen_prefix_matched", "equal budget: parent-clone renewal against the same budget "
                                                    "spent before the freeze"),
    ("frozen_ensemble", "frozen_prefix_matched", "equal budget: selection among the kept portfolio against the same "
                                                 "budget spent before the freeze"),
    ("frozen_prefix_matched", "frozen_prefix", "the frozen single model with confstream's budget spent before the "
                                               "freeze against the protocol's prefix budget"),
)


def ceiling_arms(present) -> list[str]:
    """The arms the ceiling of the headroom rule is checked over on a reading of the arms ``present``: every arm of
    a contrast of ``CONTRASTS`` whose two arms are both present, a contrast that can be read there. An arm that only
    contrasts which cannot be read compare (``default`` where no ``scaled_default`` ran) is not checked.
    ``report --contrasts`` and ``readings_declared headroom-probe`` both take their arms from here."""
    have = set(present)
    return sorted({x for a, b, _ in CONTRASTS if a in have and b in have for x in (a, b)})


#: The chains the mechanism contrasts are read along (``chain.csv`` of ``report --contrasts``): each adds one
#: ingredient per link, from prefix tuning to continued tuning. ``main``: continued selection (kept ensemble),
#: portfolio renewal, the renewal-policy transition (parent-clone renewal) and configuration perturbation under
#: parent-clone renewal; ``single_configuration``: renewal of the one selected configuration, then every other
#: configuration under the tuner's replacement rule. A dir that lacks an arm between the two ends reads the chain
#: without it (full_v2_prefix runs no parent-clone renewal).
CHAINS: dict[str, tuple[str, ...]] = {
    "main": ("frozen_prefix", "frozen_ensemble", "portfolio_renewal", "clone_after_prefix", "confstream"),
    "single_configuration": ("frozen_prefix", "frozen_reinit", "confstream"),
}
CHAIN_COLS = ["chain", "arms", "metric", "subset", "group", "term", "contrast", "delta", "ci_low", "ci_high",
              "n_blocks", "n_cells"]
#: ``model_seed`` of a run without one, while the arms' windows are matched (a null key matches nothing reliably).
_NO_MODEL_SEED = -1


def chain_arms(chain: str, present) -> list[str]:
    """The arms of ``CHAINS[chain]`` that ``present`` holds, in the chain's order, when both ends are among them and
    at least one arm between (without one the chain is the anchor contrast alone); else []."""
    have = set(present)
    arms = [a for a in CHAINS[chain] if a in have]
    first, last = CHAINS[chain][0], CHAINS[chain][-1]
    return arms if len(arms) >= 3 and arms[0] == first and arms[-1] == last else []


def chain_pairs(tw: pd.DataFrame, arms: list[str], metric: str) -> dict[str, pd.DataFrame]:
    """Per link of ``arms`` (each arm minus the one before it, keyed ``"<a>-<b>"``) and for the anchor (last minus
    first): rows shaped as ``analysis_support.paired_contrast``'s (``algo, fold, group, block, replicate,
    model_seed, delta, n_common``), every replicate read on the windows that EVERY arm of the chain scores for it,
    so that on each replicate the links sum to the anchor. A replicate one arm lacks is in no row."""
    from . import analysis_support as AS

    key = ["algo", "fold", "replicate", "model_seed"]
    per = {}
    for a in arms:
        w = AS.arm_windows(tw, a, metric)
        per[a] = w.assign(model_seed=w["model_seed"].astype(object).where(w["model_seed"].notna(), _NO_MODEL_SEED))
    common = None
    for a in arms:
        k = per[a][[*key, "window"]]
        common = k if common is None else common.merge(k, on=[*key, "window"])
    n_common = common.groupby(key).size().rename("n_common")
    means = {a: per[a].merge(common, on=[*key, "window"]).groupby(key)["value"].mean() for a in arms}
    out = {}
    for a, b in [*((hi, lo) for lo, hi in zip(arms, arms[1:])), (arms[-1], arms[0])]:
        d = (means[a] - means[b]).rename("delta").to_frame().join(n_common).reset_index()
        gb = [AS._group_block(f) for f in d["fold"]]
        d["group"], d["block"] = [g for g, _ in gb], [blk for _, blk in gb]
        d["model_seed"] = d["model_seed"].where(d["model_seed"] != _NO_MODEL_SEED, None)
        out[f"{a}-{b}"] = d
    return out


def chain_table(filled_tw: pd.DataFrame, readings, split, threshold: float, n_boot: int, boot_seed: int,
                level: float) -> pd.DataFrame:
    """Per chain of ``CHAINS`` the dir holds (``chain_arms``), metric and subset, per stream group (and ``all``):

    - ``link``: each arm minus the one before it, on the windows all arms of the chain score (``chain_pairs``);
    - ``chain_anchor``: last minus first on those windows, which the links sum to;
    - ``pairwise_anchor``: last minus first as the contrast table reads it (``paired_contrast``: the windows the
      two score);
    - ``residual``: pairwise minus chain anchor: what the windows and replicates an arm of the chain lacks move.

    Every term is aggregated by ``aggregate_contrast`` (its ``group`` rows: cells, algorithms within a source
    block, blocks), so ``delta`` is on the scale of the contrast table's ``delta_block_mean``. Subsets: ``all``,
    and ``headroom`` when the headroom rule let cells in (``readings``, as ``contrast_tables`` builds them): each
    filtering half's cells read on the other half's windows; under ``crossfit`` each direction aggregated apart
    and the two averaged (``crossfit_groups``), otherwise the readings pooled, as for the contrasts."""
    from . import analysis_support as AS

    rows = []
    present = set(filled_tw["arm"]) if len(filled_tw) else set()
    for chain in CHAINS:
        arms = chain_arms(chain, present)
        if not arms:
            continue
        anchor = f"{arms[-1]}-{arms[0]}"
        for metric, col in AS.METRICS.items():
            if col not in filled_tw or filled_tw[col].notna().sum() == 0:
                continue
            subsets = [("all", [("all", filled_tw, None)])]
            if any(ok for _, _, ok in readings):
                subsets.append((HEADROOM_SUBSET, list(readings)))
            for subset, parts in subsets:
                terms: dict[str, list[pd.DataFrame]] = {}
                for _, read_tw, ok in parts:
                    found = chain_pairs(read_tw, arms, col)
                    found["pairwise"] = AS.paired_contrast(read_tw, arms[-1], arms[0], col)
                    for term, q in found.items():
                        if ok is not None:
                            q = q[[(al, f) in ok for al, f in zip(q["algo"], q["fold"])]]
                        terms.setdefault(term, []).append(q)
                got = {}
                for term, qs in terms.items():
                    if subset == HEADROOM_SUBSET and split == "crossfit":
                        both = {name: AS.aggregate_contrast(q, threshold, n_boot, boot_seed, level)
                                for (name, _, _), q in zip(parts, qs)}
                        g = AS.crossfit_groups(both, n_boot, boot_seed)
                    else:
                        g = AS.aggregate_contrast(pd.concat(qs, ignore_index=True), threshold, n_boot, boot_seed,
                                                  level)["groups"]
                    got[term] = g[g["level"] == "group"].set_index("unit") if len(g) else pd.DataFrame()
                base = {"chain": chain, "arms": ",".join(arms), "metric": metric, "subset": subset}
                for term, g in got.items():
                    kind = ("pairwise_anchor" if term == "pairwise" else "chain_anchor" if term == anchor
                            else "link")
                    for unit, r in g.iterrows():
                        rows.append({**base, "group": unit, "term": kind,
                                     "contrast": anchor if term == "pairwise" else term,
                                     "delta": r["delta_block_mean"], "ci_low": r.get("ci_low"),
                                     "ci_high": r.get("ci_high"), "n_blocks": r.get("n_blocks"),
                                     "n_cells": r.get("n_cells")})
                pw, ca = got.get("pairwise", pd.DataFrame()), got.get(anchor, pd.DataFrame())
                for unit in [u for u in pw.index if u in ca.index]:
                    rows.append({**base, "group": unit, "term": "residual", "contrast": anchor,
                                 "delta": pw.at[unit, "delta_block_mean"] - ca.at[unit, "delta_block_mean"],
                                 "ci_low": None, "ci_high": None, "n_blocks": pw.at[unit, "n_blocks"],
                                 "n_cells": pw.at[unit, "n_cells"] if "n_cells" in pw else None})
    return pd.DataFrame(rows, columns=CHAIN_COLS)


COST_COLS = ["contrast", "group", "n_cells", "post_freeze_s_a", "post_freeze_s_b", "cost_ratio_median",
             "evaluations_per_window_a", "evaluations_per_window_b"]
#: Run identity columns of a window row, as many as the rows carry.
_RUN_ID = ("algo", "fold", "arm", "seed", "tuner_seed", "model_seed")


def contrast_costs(out_dir: Path, folds=None) -> pd.DataFrame:
    """What each side of every ``CONTRASTS`` pair spends after the freeze, beside its quality: per run, the
    ensemble's CPU seconds over the windows after its freeze window (``tail_freeze_window``, the protocol's
    ``FREEZE_AFTER_WINDOW`` for runs that predate it) and the mean number of models evaluated per window;
    then per (algorithm, stream) the mean over runs, and per stream group, over the cells both arms ran,
    the mean seconds of each side and the median ratio a / b. A contrast between arms of unequal cost is
    not a matched-budget comparison; this table says how unequal. ``folds``: the streams read (``--folds``),
    every stream of the dir when None."""
    from . import analysis_support as AS

    win, runs = load_windows(out_dir), current_runs(out_dir)
    if win.empty or runs.empty or "ensemble_runtime_s" not in win:
        return pd.DataFrame(columns=COST_COLS)
    # the cells the contrasts read: what analysis_support.run_table leaves out by design, and the streams a
    # restriction leaves out, are left out here too
    read = [AS.left_out_reason(r) is None and (folds is None or r["fold"] in folds) for r in runs.to_dict("records")]
    ok = runs[(runs["status"] == "ok") & np.array(read, dtype=bool)]
    ids = [c for c in _RUN_ID if c in win and c in ok]
    t0 = {}
    for r in ok.to_dict("records"):
        v = r.get("tail_freeze_window")
        t0[tuple(str(r.get(c)) for c in ids)] = int(v) if v is not None and v == v else C.FREEZE_AFTER_WINDOW
    w = win.copy()
    w["_key"] = [tuple(str(x) for x in row) for row in w[ids].itertuples(index=False)]
    w = w[w["_key"].isin(t0)]
    if w.empty:
        return pd.DataFrame(columns=COST_COLS)
    w = w[pd.to_numeric(w["window"], errors="coerce") > w["_key"].map(t0)]
    evals = pd.to_numeric(w["n_evaluated"], errors="coerce") if "n_evaluated" in w else pd.Series(np.nan, index=w.index)
    w = w.assign(_s=pd.to_numeric(w["ensemble_runtime_s"], errors="coerce"), _e=evals)
    per_run = w.groupby("_key").agg(algo=("algo", "first"), fold=("fold", "first"), arm=("arm", "first"),
                                    s=("_s", "sum"), e=("_e", "mean")).reset_index(drop=True)
    cell = per_run.groupby(["algo", "fold", "arm"])[["s", "e"]].mean()
    rows = []
    for a, b, _ in CONTRASTS:
        if a not in cell.index.get_level_values("arm") or b not in cell.index.get_level_values("arm"):
            continue
        ca = cell.xs(a, level="arm")
        cb = cell.xs(b, level="arm")
        both = ca.join(cb, lsuffix="_a", rsuffix="_b", how="inner").reset_index()
        if both.empty:
            continue
        both["group"] = [_group_of(f) for f in both["fold"]]
        for group in [*sorted(set(both["group"])), "all"]:
            sub = both if group == "all" else both[both["group"] == group]
            ratio = sub["s_a"] / sub["s_b"].where(sub["s_b"] > 0)
            rows.append({"contrast": f"{a}-{b}", "group": group, "n_cells": int(len(sub)),
                         "post_freeze_s_a": float(sub["s_a"].mean()), "post_freeze_s_b": float(sub["s_b"].mean()),
                         "cost_ratio_median": float(ratio.median()) if ratio.notna().any() else np.nan,
                         "evaluations_per_window_a": float(sub["e_a"].mean()),
                         "evaluations_per_window_b": float(sub["e_b"].mean())})
    return pd.DataFrame(rows, columns=COST_COLS)


def _group_of(fold: str) -> str:
    try:
        return C.stream_group(fold)
    except ValueError:
        return "other"


def _scaled_changed(runs: pd.DataFrame) -> dict[tuple, bool | None]:
    """(algo, fold) -> whether ``scaled_default`` moved a distance parameter there (``scaled_changed`` of
    its ok runs); None when no run says."""
    out: dict[tuple, bool | None] = {}
    if runs.empty or "scaled_changed" not in runs:
        return out
    for r in runs[(runs["arm"] == "scaled_default") & (runs["status"] == "ok")].to_dict("records"):
        v = r.get("scaled_changed")
        if isinstance(v, list):
            out[(r["algo"], r["fold"])] = out.get((r["algo"], r["fold"])) or bool(v)
    return out


def dir_folds(out_dir: Path) -> list[str]:
    """The streams ``out_dir`` holds, sorted: those its run rows name and those its campaign's inventory plans."""
    out_dir = Path(out_dir)
    have = {r.get("fold") for r in C.read_jsonl(out_dir / "runs.jsonl")} if (out_dir / "runs.jsonl").exists() else set()
    camp = out_dir / "campaign" / "manifest.json"
    if camp.exists():
        inv = json.loads(camp.read_text(encoding="utf-8")).get("inventory", {})
        have |= {j.get("fold") for j in [*inv.get("jobs", []), *inv.get("skipped", [])]}
    return sorted(f for f in have if isinstance(f, str))


def read_folds(out_dir: Path, folds) -> list[str] | None:
    """``folds``, the streams a contrast reading is restricted to (``--folds``), checked against ``out_dir``: None
    without a restriction. A stream named twice, a scaling-sensitivity twin (no contrast reads one) or a stream the
    dir does not hold (``dir_folds``) is refused: the reading would hold no row of it, with nothing said."""
    if folds is None:
        return None
    folds = list(folds)
    twice = sorted({f for f in folds if folds.count(f) > 1})
    twins = [f for f in folds if f in C.TWIN_FOLDS]
    absent = sorted(set(folds) - set(dir_folds(out_dir)))
    if not folds or twice or twins or absent:
        raise SystemExit(f"--folds must name streams {out_dir} holds, each once and none a scaling twin: "
                         + "; ".join(x for x in (not folds and "none named", twice and f"named twice: {twice}",
                                                  twins and f"twins: {twins}", absent and f"not held: {absent}") if x))
    return folds


def contrast_tables(out_dir: Path, threshold: float = C.MIN_CEILING_GAIN, n_boot: int = 2000,
                    boot_seed: int = 0, level: float = 0.95,
                    headroom: dict | None = None, folds=None) -> dict[str, pd.DataFrame]:
    """The five ``CONTRASTS`` on ``out_dir``'s latest ok runs, for ARI and (where the windows have it) NMI.

    ``scaled_default`` of an algorithm without a distance parameter reads its ``default`` windows in
    ``confstream - scaled_default`` (so every algorithm is compared), never in ``scaled_default - default``
    (where it would read 0 by construction); that contrast is also read on the cells whose scaled
    configuration actually differs (``e1_changed_only``: BIRCH's zero ``threshold`` stays zero).

    ``headroom`` (``{"gap", "ceiling", "split"}``): every contrast but ``scaled_default-default`` is also read on the cells that have headroom
    (``HEADROOM_SUBSET``), decided on ARI from the dir's ``confstream`` and ``frozen_prefix``; with ``split``
    ``alternate`` the cells are filtered on one half of the replicates and the subset is read on the other half,
    with ``cross`` each half filters for the other and the two readings are pooled
    (``analysis_support.replicate_halves``); with ``crossfit`` each direction is a subset of its own
    (``headroom_a``, ``headroom_b``) and ``headroom`` holds only the mean of the two in ``groups``
    (``analysis_support.crossfit_groups``). ``headroom_cells`` lists every cell per filtering half and why it is
    in or out, ``headroom`` counts the cells per stream group. The ceiling is checked over ``ceiling_arms``.

    ``folds`` (``--folds``, checked by ``read_folds``): every table is built on those streams only, the coverage
    and the costs too; every stream of the dir when None.

    ``chain``: the contrasts read along ``CHAINS`` (``chain_table``)."""
    from . import analysis_support as AS

    folds = read_folds(out_dir, folds)
    runs = AS.run_table(out_dir)
    if folds is not None:
        runs = runs[runs["fold"].isin(folds)]
    tw = AS.tail_windows(out_dir, runs, extra=AS.SUPPORT_EXTRA)
    filled_tw, filled = AS.fill_identical_windows(tw)
    changed = _scaled_changed(runs)
    head_cells, readings, halves = pd.DataFrame(columns=[*AS.HEADROOM_COLS, "filter_half"]), [], (set(), set(), set())
    # the arms of the ceiling check, the filtering halves, and the cells the subset reads a difference on
    arms, n_filters, read_cells, split = [], 0, set(), None
    if headroom is not None:
        split = headroom["split"]
        if split not in AS.HEADROOM_SPLITS:
            raise SystemExit(f"headroom split {split!r} is not one of {AS.HEADROOM_SPLITS}")
        halves = AS.replicate_halves(filled_tw)
        half = {"a": AS.half_windows(filled_tw, halves[0], halves[2]),
                "b": AS.half_windows(filled_tw, halves[1], halves[2])}
        # (the half that filters, the windows the cells are filtered on, the windows that are then read)
        directions = {"none": [("all", filled_tw, filled_tw)], "alternate": [("a", half["a"], half["b"])],
                      "cross": [("a", half["a"], half["b"]), ("b", half["b"], half["a"])],
                      "crossfit": [("a", half["a"], half["b"]), ("b", half["b"], half["a"])]}[split]
        arms = ceiling_arms(filled_tw["arm"]) if len(filled_tw) else []
        n_filters = len(directions)
        parts = []
        for name, filter_tw, read_tw in directions:
            hc = AS.headroom_cells(filter_tw, AS.METRICS[HEADROOM_METRIC], headroom["gap"], headroom["ceiling"], arms,
                                   anchor=HEADROOM_ANCHOR)
            if split != "none" and not (halves[0] and halves[1]):
                hc = hc.assign(eligible=False, reason="no replicate left to read after the split")
            parts.append(hc.assign(filter_half=name))
            readings.append((name, read_tw, set(zip(hc.loc[hc["eligible"], "algo"], hc.loc[hc["eligible"], "fold"]))))
        head_cells = pd.concat(parts, ignore_index=True)
    pairs, cells, algo_blocks, blocks, groups, support = [], [], [], [], [], []
    for a, b, what in CONTRASTS:
        source = filled_tw if (a, b) != ("scaled_default", "default") else tw
        for metric, col in AS.METRICS.items():
            if col not in source or source[col].notna().sum() == 0:
                continue
            p = AS.paired_contrast(source, a, b, col)
            subsets = [("all", p)]
            if (a, b) == ("scaled_default", "default") and len(p):
                keep = [changed.get((al, f)) is True for al, f in zip(p["algo"], p["fold"])]
                subsets.append(("e1_changed_only", p[keep]))
            if len(p):
                support += point_support_rows(p, f"{a}-{b}", metric)
                subsets.append((POINT_IDENTICAL_SUBSET, point_identical_pairs(p)))
            if any(ok for _, _, ok in readings) and (a, b) != ("scaled_default", "default"):
                kept = []
                for _, read_tw, ok in readings:     # one reading per filtering half; their replicates are disjoint
                    q = p if read_tw is filled_tw else AS.paired_contrast(read_tw, a, b, col)
                    kept.append(q[[(al, f) in ok for al, f in zip(q["algo"], q["fold"])]])
                    # the cells this reading keeps a difference of (a row without one reads nothing)
                    read_cells |= {(al, f) for al, f, d in zip(q["algo"], q["fold"], q["delta"])
                                   if (al, f) in ok and pd.notna(d)}
                if split == "crossfit":             # each direction is a subset of its own, never pooled in a cell
                    subsets += [(f"{HEADROOM_SUBSET}_{name}", k) for (name, _, _), k in zip(readings, kept)]
                else:
                    subsets.append((HEADROOM_SUBSET, pd.concat(kept, ignore_index=True)))
            both_ways = {}
            for subset, q in subsets:
                tag = {"contrast": f"{a}-{b}", "metric": metric, "subset": subset}
                agg = AS.aggregate_contrast(q, threshold, n_boot, boot_seed, level)
                if split == "crossfit" and subset.startswith(f"{HEADROOM_SUBSET}_"):
                    both_ways[subset[len(HEADROOM_SUBSET) + 1:]] = agg
                pairs.append(q.assign(**tag))
                for name, store in (("cells", cells), ("algo_blocks", algo_blocks), ("blocks", blocks),
                                    ("groups", groups)):
                    if len(agg[name]):
                        store.append(agg[name].assign(**tag, question=what))
            if both_ways:
                # the interval over source blocks stays at the level of the other group intervals of this table
                # (block_bootstrap's default), whatever --level is: --level is the level of a CELL's interval
                mean = AS.crossfit_groups(both_ways, n_boot, boot_seed)
                if len(mean):
                    groups.append(mean.assign(contrast=f"{a}-{b}", metric=metric, subset=HEADROOM_SUBSET, question=what))
    chain = chain_table(filled_tw, readings, split, threshold, n_boot, boot_seed, level)
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()  # noqa: E731
    expected = None
    camp = Path(out_dir) / "campaign" / "manifest.json"
    if camp.exists():
        inv = json.loads(camp.read_text(encoding="utf-8")).get("inventory", {})
        expected = {}
        for j in inv.get("jobs", []):
            # a job run_table leaves out by design is not expected either (contrasts.md names what it leaves out:
            # left_out_lines), nor is one of a stream the restriction leaves out
            if AS.left_out_reason(j) is not None or (folds is not None and j.get("fold") not in folds):
                continue
            expected[j["arm"]] = expected.get(j["arm"], 0) + 1
    summary = []
    if headroom is not None and len(head_cells):
        by_cell = head_cells.assign(group=head_cells["group"].astype(object)).groupby(["algo", "fold"], sort=True)
        # a cell is let in by every half only when every filtering half has a row of it and all are eligible
        every = by_cell["eligible"].all() & (by_cell["filter_half"].nunique() == n_filters)
        per = pd.DataFrame({"group": by_cell["group"].first(), "some": by_cell["eligible"].any(),
                            "every": every, "reason": by_cell["reason"].first()}).reset_index()
        per["read"] = [(al, f) in read_cells for al, f in zip(per["algo"], per["fold"])]
        for group in [*C.STREAM_GROUPS, "all"]:
            sub = per if group == "all" else per[per["group"] == group]
            if sub.empty:
                continue
            out = sub[~sub["some"]]                       # in no reading; counted by the first half's reason
            out_gap = out["reason"].str.startswith("gap ")
            out_top = out["reason"].str.contains(" above ") & ~out_gap
            whole = headroom["split"] == "none"
            summary.append({"group": group, "n_cells": int(len(sub)), "n_eligible": int(sub["some"].sum()),
                            "n_eligible_every_half": int(sub["every"].sum()), "n_read": int(sub["read"].sum()),
                            "n_excluded_gap": int(out_gap.sum()), "n_excluded_ceiling": int(out_top.sum()),
                            "n_excluded_other": int(len(out) - out_gap.sum() - out_top.sum()),
                            "gap": headroom["gap"], "ceiling": headroom["ceiling"], "split": headroom["split"],
                            "n_replicates_a": len(halves[2]) if whole else len(halves[0]),
                            "n_replicates_b": len(halves[2]) if whole else len(halves[1])})
    head_summary = pd.DataFrame(summary, columns=HEADROOM_SUMMARY_COLS)
    head_summary.attrs["ceiling_arms"] = arms          # for contrasts.md; not a column of headroom.csv
    return {"pairs": cat(pairs), "cells": cat(cells), "algo_blocks": cat(algo_blocks), "blocks": cat(blocks),
            "groups": cat(groups), "chain": chain,
            "point_support": pd.DataFrame(support, columns=POINT_SUPPORT_COLS),
            "costs": contrast_costs(out_dir, folds),
            "coverage": AS.coverage(runs, tw, expected),
            "filled": pd.DataFrame({"algo": filled, "scaled_default_read_from": "default"}),
            "headroom_cells": head_cells, "headroom": head_summary}


#: The subset of a contrast read only on the windows whose points are verified identical on both
#: sides: a supplementary reading, never the primary one (which is the common window support).
POINT_IDENTICAL_SUBSET = "point_identical_only"
#: The subset of a contrast read on the cells that have headroom (``analysis_support.headroom_cells``).
HEADROOM_SUBSET = "headroom"
#: The contrast whose gap lets a cell into ``HEADROOM_SUBSET``, and the measure (a key of
#: ``analysis_support.METRICS``) the cells are chosen on, whatever measure the contrast read on them reports.
#: The declared file states both (``headroom.anchor``, ``headroom.metric``) and ``main`` checks them.
HEADROOM_ANCHOR: tuple[str, str] = ("confstream", "frozen_prefix")
HEADROOM_METRIC = "ari"
HEADROOM_SUMMARY_COLS = ["group", "n_cells", "n_eligible", "n_eligible_every_half", "n_read", "n_excluded_gap",
                         "n_excluded_ceiling", "n_excluded_other", "gap", "ceiling", "split", "n_replicates_a",
                         "n_replicates_b"]
POINT_SUPPORT_COLS = [
    "contrast", "metric", "group", "n_replicate_pairs", "n_pair_windows", "n_point_identical", "n_point_differs",
    "n_point_undetermined", "n_window_id_differs", "share_point_identical", "share_point_undetermined",
    "n_pairs_all_identical", "n_pairs_any_identical", "status",
]


def point_identical_pairs(p: pd.DataFrame) -> pd.DataFrame:
    """``paired_contrast`` rows read on their verified-identical windows only (``delta_point_identical``);
    a pair without such a window keeps its row, undefined."""
    q = p.copy()
    q["delta"], q["a_mean"], q["b_mean"] = q["delta_point_identical"], q["a_mean_point_identical"], q["b_mean_point_identical"]
    q["n_common"] = pd.to_numeric(q["n_point_identical"], errors="coerce")
    q["n_point_differs"] = q["n_point_undetermined"] = 0
    q["note"] = q["note"].astype(object)
    q.loc[q["delta"].isna() & q["note"].isna(), "note"] = "no window with verified identical point support"
    return q


def point_support_rows(p: pd.DataFrame, contrast: str, metric: str) -> list[dict]:
    """Per stream group (and ``all``): the common windows of every replicate pair by point support.
    ``status`` says what the contrast may be called: ``verified identical`` only when every common window
    is; ``undetermined`` when a window has no record (logs without the per-point fingerprint); else
    ``differs on some windows``."""
    rows = []
    q = p.dropna(subset=["delta"])
    for group in [*C.STREAM_GROUPS, "all"]:
        sub = q if group == "all" else q[q["group"] == group]
        if sub.empty:
            continue
        n = {c: int(pd.to_numeric(sub[c], errors="coerce").fillna(0).sum())
             for c in ("n_common", "n_point_identical", "n_point_differs", "n_point_undetermined", "n_window_id_differs")}
        status = ("verified identical" if n["n_point_identical"] == n["n_common"] else
                  "undetermined" if n["n_point_undetermined"] else "differs on some windows")
        rows.append({
            "contrast": contrast, "metric": metric, "group": group, "n_replicate_pairs": int(len(sub)),
            "n_pair_windows": n["n_common"], **{k: n[k] for k in ("n_point_identical", "n_point_differs",
                                                                 "n_point_undetermined", "n_window_id_differs")},
            "share_point_identical": n["n_point_identical"] / n["n_common"] if n["n_common"] else np.nan,
            "share_point_undetermined": n["n_point_undetermined"] / n["n_common"] if n["n_common"] else np.nan,
            "n_pairs_all_identical": int((pd.to_numeric(sub["n_point_identical"], errors="coerce") == sub["n_common"]).sum()),
            "n_pairs_any_identical": int((pd.to_numeric(sub["n_point_identical"], errors="coerce") > 0).sum()),
            "status": status,
        })
    return rows


#: Per kind of ``analysis_support.left_out_reason``: the field that names what is left out, and what it is.
LEFT_OUT_WORDS: dict[str, tuple[str, str]] = {
    "diagnostic arm": ("arm", "the diagnostic arms ({names}; `_common.DIAGNOSTIC_ARMS`), a tuner selecting by labels"),
    "implementation variant": ("algo", "the implementation variants ({names}; `_common.IMPL_VARIANTS`), each read "
                                       "against the River class it re-implements, never beside the protocol "
                                       "algorithms"),
    "scaling twin": ("fold", "the scaling-sensitivity twins ({names}; `_common.TWIN_FOLDS`), read apart by "
                             "`report --scaling-sensitivity`"),
}


def left_out_lines(out_dir: Path, folds=None) -> list[str]:
    """The note of ``contrasts.md`` on the jobs its contrasts leave out by design, or nothing: per kind of
    ``analysis_support.left_out_reason`` that ``out_dir`` holds (on the streams ``folds`` when given), what is left
    out, its jobs in the campaign's inventory and how many of those are on file (latest attempts, skips aside), or,
    in a dir without an inventory, its runs on file. A run the inventory does not plan (a reference rerun) is not
    counted, and a job of two kinds counts under the first. ``coverage.csv`` and ``costs.csv`` leave these jobs out:
    the coverage expects the inventory's other jobs, those the contrasts read."""
    from . import analysis_support as AS

    out_dir = Path(out_dir)
    camp = out_dir / "campaign" / "manifest.json"
    jobs = json.loads(camp.read_text(encoding="utf-8")).get("inventory", {}).get("jobs") if camp.exists() else None
    runs = out_dir / "runs.jsonl"
    on_file = ([r for r in AS.latest_attempts(C.read_jsonl(runs)).values() if r.get("status") != "skipped"]
               if runs.exists() else [])
    planned = None if jobs is None else {AS.job_identity(j) for j in jobs}
    kinds: dict[str, dict] = {}
    for source, rows in (("planned", jobs or []), ("on_file", on_file)):
        for r in rows:
            kind = AS.left_out_reason(r)
            if kind is None or (folds is not None and r.get("fold") not in folds):
                continue
            if source == "on_file" and planned is not None and AS.job_identity(r) not in planned:
                continue
            k = kinds.setdefault(kind, {"planned": 0, "on_file": 0, "names": set()})
            k[source] += 1
            k["names"].add(str(r.get(LEFT_OUT_WORDS[kind][0])))
    if not kinds:
        return []
    named = []
    for kind in AS.LEFT_OUT_KINDS:
        if kind in kinds:
            k = kinds[kind]
            names = [f"`{n}` of `{C.IMPL_VARIANTS[n]}`" if kind == "implementation variant" else f"`{n}`"
                     for n in sorted(k["names"])]
            what = LEFT_OUT_WORDS[kind][1].format(names=", ".join(names))
            count = (f"{k['planned']} jobs in the campaign's inventory, {k['on_file']} of them on file"
                     if jobs is not None else f"{k['on_file']} runs on file")
            named.append(f"{what}: {count}")
    return [f"**Left out by design.** The contrasts read none of these jobs, and the table below neither expects nor "
            f"counts them (nor does `costs.csv`): {'; '.join(named)}."
            + (" A job of two kinds is counted under the first named." if len(named) > 1 else "")
            + " So a job the table counts as missing is a job of the campaign's inventory, on a stream read here, "
            "that the reading does not leave out, with no row on file.", ""]


def write_contrasts(out_dir: Path, rep_dir: Path | None = None, threshold: float = C.MIN_CEILING_GAIN,
                    level: float = 0.95, headroom: dict | None = None, head: tuple[str, ...] = (),
                    folds=None) -> list[Path]:
    """``contrast_tables`` into ``<rep>/contrasts/``: one CSV per level, ``coverage.csv`` and ``contrasts.md``.
    ``folds``: the streams read (``--folds``), refused before anything is written when the dir does not hold one."""
    out_dir = Path(out_dir)
    folds = read_folds(out_dir, folds)
    held = len(dir_folds(out_dir)) if folds is not None else None
    rep = (Path(rep_dir) if rep_dir is not None else out_dir / C.REPORT_DIR.name) / "contrasts"
    rep.mkdir(parents=True, exist_ok=True)
    t = contrast_tables(out_dir, threshold, level=level, headroom=headroom, folds=folds)
    paths = []
    for name, df in t.items():
        if headroom is None and name in ("headroom_cells", "headroom"):
            continue                        # the rule was not asked for: no table of it
        path = rep / f"{name}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
    g = t["groups"]
    lines = [
        "# Paired contrasts", "",
        *head, *([""] if head else []),
        f"Out dir `{out_dir}`. Each contrast `a-b` is read per replicate on the tail windows both arms read "
        "(the common support): two online arms pair by tuner seed and model seed, a fixed arm's window mean (over its runs) "
        "stands beside every replicate of the online arm, two fixed arms are one replicate. Then per "
        "(algorithm, stream), per (algorithm, source block) with a block's variants averaged first, per block "
        "the mean over algorithms, and per stream group the mean over blocks: seeds never add a block. ARI is "
        "primary, NMI a sensitivity. The interval resamples source blocks (three or more); a difference "
        f"without significance is not read as equivalence. Practical threshold {threshold:g}: the share of "
        "(algorithm, stream) cells beyond +threshold and below -threshold is reported beside the continuous "
        "means. A failed job (error, timeout, oom) has no reading and is counted in `coverage.csv`, never "
        "scored. `confstream-random_online` keeps the search space, ensemble size and the schedule of births "
        "and evaluations; it caps no compute, so it is not a matched-compute comparison.", "",
        *([] if folds is None else [
            f"**Streams read.** This reading is restricted (`--folds`) to {len(folds)} of the {held} streams the "
            f"dir holds: {', '.join(f'`{f}`' for f in folds)}. Every table here (cells, pairs, blocks, groups, "
            "headroom, coverage, costs, point support, filled) is built on these streams only; the restriction "
            f"leaves the other {held - len(folds)} out.", ""]),
        "**Point support.** Two arms are paired on common windows, not on common points. Per common window "
        "(`point_support.csv`), the points each side's reading rests on are compared through the fingerprint "
        "of their positions (`lag_external_support_sha`, logged since 2026-11-04): `identical`, `differs`, or "
        "`undetermined` when a side has no record (logs written before). A count of points is never read as "
        "the same points. The primary reading stays on the common windows; the subset "
        f"`{POINT_IDENTICAL_SUBSET}` reads the windows with verified identical points only, a supplementary "
        "reading whose coverage is `share_point_identical`. A contrast with undetermined windows is not "
        "point-matched, and nothing here is recomputed on the intersection of points.", "",
        "**Replicates.** Per (algorithm, stream), `cells.csv` gives the standard error of the mean paired "
        f"difference over its replicates (`se`), its Student interval at level {level:g} (`--level`; the steps of "
        "the plan pass the declared `replicates.level`) and a verdict: `above` or `below` when the interval "
        "excludes zero, `undecided` "
        "when it holds zero. A replicate is a tuner seed on a real stream and a realisation (a data seed with its "
        "tuner seed) on a generated one, so `se` is the tuner's noise on the former and the data's with the "
        "tuner's on the latter. A cell with one replicate, or whose replicates all give the same difference (a "
        "deterministic pair), has no standard error and is counted as `no replicate`, never as a tie. The counts "
        "of cells by verdict (`n_cells_<verdict>` in `groups.csv`) are descriptive and unadjusted for the number "
        "of cells. The mean over algorithms hides the sign of the effect for each of them: below every pooled "
        "table stand the effect per algorithm and the pooled mean with each algorithm left out.", "",
    ]
    if headroom is not None:
        from .analysis_support import TWO_WAY_SPLITS as AS_TWO_WAY

        hs = t["headroom"]
        every = hs[hs["group"] == "all"].iloc[0] if len(hs) and (hs["group"] == "all").any() else None
        seeds = "the dir's sorted replicate seeds"
        which = "tuner seeds on a real stream, realisations on a generated one"
        how = {"alternate": f"filtered on the replicates at the even positions of {seeds} ({which}) and read on those "
                            "at the odd positions, so the cells are not selected on the readings they report",
               "cross": f"filtered twice, once on each half of the replicates (the even and the odd positions of "
                        f"{seeds}: {which}), and each half is read on the cells the other half let in; the two "
                        "readings are pooled. No replicate is read on a cell it helped to choose. But a cell that "
                        "only one half let in is read on the other half alone, the half that kept it out (or on "
                        "nothing, when that half holds no replicate of it), so not every replicate of an eligible "
                        "cell is read. On the contrast the cells are chosen by, the pooled mean of the subset then "
                        "reads low: there the reading is conservative, not unbiased; on another contrast it can "
                        "move either way",
               "crossfit": f"filtered twice, once on each half of the replicates (the even and the odd positions "
                           f"of {seeds}: {which}), and each half is read on the cells the other half let in. The "
                           f"two directions are aggregated apart (`{HEADROOM_SUBSET}_a`: the cells the even "
                           f"positions let in, read on the odd ones; `{HEADROOM_SUBSET}_b`: the reverse) and "
                           f"`{HEADROOM_SUBSET}` is the plain mean of the two (`delta_a`, `delta_b`; "
                           "`n_directions` is 1 where the other half let no cell in, and the row is then that one "
                           "direction alone). No replicate is read on a cell it helped to choose, and the two "
                           "readings of a cell are never averaged inside the cell. If the replicates of a cell are "
                           "independent draws, each direction reads the mean effect over the cells its filtering "
                           "half let in without the bias of that selection; the two directions read two such sets "
                           "of cells, and their mean weighs them equally whatever their sizes. A cell that only "
                           "one half let in is still read on the other half alone. The median, the blocks above "
                           "and below zero and the cell counts are in the two directions' own rows. The interval "
                           "of the mean redraws the source blocks once for both directions",
               "none": "filtered and read on the same replicates, so the subset is selected on what it reports and "
                       "reads high"}[headroom["split"]]
        halves_text = ("" if headroom["split"] == "none" else
                       " The halves are fixed by the seed numbers before any run, never by a reading. A fixed "
                       "configuration run once stands beside every replicate and so sits in both halves (in the "
                       "ceiling check and in a contrast against it): its part in the choice of the cells is not "
                       "split.")
        if every is None:
            counts = " No cell reads both procedures here."
        elif headroom["split"] in AS_TWO_WAY:
            counts = (f" Of {int(every['n_cells'])} cells, {int(every['n_eligible'])} are let in by at least one "
                      f"half ({int(every['n_eligible_every_half'])} by both) and {int(every['n_read'])} are read "
                      "by at least one contrast; ")
        else:
            counts = (f" Of {int(every['n_cells'])} cells, {int(every['n_eligible'])} have headroom and "
                      f"{int(every['n_read'])} are read by at least one contrast; ")
        if every is not None:
            counts += (f"{int(every['n_excluded_gap'])} are out for the gap and {int(every['n_excluded_ceiling'])} "
                       "for the ceiling.")
        if "ceiling_arms" not in hs.attrs:      # contrast_tables sets it on this very frame: a copy lost it
            raise RuntimeError("the headroom summary lost the arms of its ceiling check (DataFrame.attrs)")
        top_arms = ", ".join(hs.attrs["ceiling_arms"]) or "none"
        lines += [f"**Headroom.** A mechanism contrast can only show where there is room for it. The subset "
                  f"`{HEADROOM_SUBSET}` reads each contrast on the (algorithm, stream) cells where "
                  f"`{' - '.join(HEADROOM_ANCHOR)}` is "
                  f"above {headroom['gap']:g} {HEADROOM_METRIC.upper()} and no arm of the ceiling check is above "
                  f"{headroom['ceiling']:g} (`headroom_cells.csv`, with the reason a cell is out; `headroom.csv` "
                  f"counts them per stream group). The cells are chosen on {HEADROOM_METRIC.upper()}, for the NMI "
                  "readings too. The ceiling check is over the arms of the contrasts of this report that can be "
                  f"read here, both of whose arms the reading holds ({top_arms}), each on its tail mean; an arm that "
                  "no such contrast compares, such as `oracle_static`, is not in it. A cell is checked over those of "
                  "them it ran. `scaled_default-default` is not read on the subset, and no "
                  f"contrast is read on it where no cell is let in. The cells are {how}.{halves_text}{counts}", ""]
    present = set(t["cells"]["algo"]) if len(t["cells"]) else set()
    for v, ref in sorted(C.LABEL_VARIANTS.items()):
        if v in present and ref in present:
            lines += [f"**{v} and {ref} are both here.** {v} is {ref} under other labels: every mean over "
                      "algorithms counts that model twice. Read the `per_algorithm` rows, or one of the two.", ""]
    ps = t["point_support"]
    costs = t["costs"]
    from . import analysis_support as AS

    scal = scaling_text(AS.run_table(out_dir) if folds is None else
                        AS.run_table(out_dir).loc[lambda r: r["fold"].isin(folds)])
    if scal:
        lines += [f"**Stream scaling.** {scal}", ""]
    lines += ["**Cost.** Beside every contrast, what each side spent after the freeze (`costs.csv`): the ensemble's "
              "CPU seconds per run over the windows after the freeze window, the median ratio a / b over the "
              "(algorithm, stream) cells both arms ran, and the models evaluated per window. The online arm and "
              "the branches that keep renewing evaluate E + C models per window, the frozen single model one: a "
              "contrast between them is a difference in quality at that difference in cost, not at a matched "
              "budget.", ""]
    for a, b, what in CONTRASTS:
        sub = g[(g["contrast"] == f"{a}-{b}") & (g["level"] == "group")] if len(g) else g
        lines += [f"## `{a}-{b}`", "", what, ""]
        cols = ["metric", "subset", "unit", "delta_block_mean", "delta_block_median", "ci_low", "ci_high",
                "n_blocks", "n_blocks_above_0", "n_blocks_below_0", "n_algorithms", "n_cells",
                "share_cells_above_threshold", "share_cells_below_threshold", "n_pair_windows",
                "n_cells_above", "n_cells_below", "n_cells_undecided", "n_cells_no_replicate"]
        main = sub[sub["subset"] != POINT_IDENTICAL_SUBSET] if len(sub) else sub
        main_cols = list(cols)                  # the supplementary table below keeps the plain columns
        if "n_directions" in main:              # the crossfit reading: what the subset's row is a mean of
            at = main_cols.index("n_blocks")
            main_cols[at:at] = ["n_directions", "delta_a", "delta_b"]
            # the mean row leaves the other counts empty, which makes every count of the table a float: print
            # them as the counts they are
            counts = [c for c in main_cols if c.startswith("n_") and c in main]
            main = main.assign(**{c: pd.Series([None if pd.isna(v) else int(v) for v in main[c]], index=main.index,
                                               dtype=object) for c in counts})
        if len(main):
            lines += [_md_table(main, main_cols, 4), ""]
        else:
            lines += ["No common reading: one of the arms did not run here.", ""]
        by_algo = (g[(g["contrast"] == f"{a}-{b}") & g["level"].isin(["per_algorithm", "without_algorithm"])
                     & (g["metric"] == "ari") & (g["subset"] == "all")] if len(g) else g)
        if len(by_algo):
            lines += ["Per algorithm (its mean over source blocks) and the pooled mean with each algorithm left "
                      "out (ARI, every cell):", "",
                      _md_table(by_algo, ["level", "unit", "delta_block_mean", "n_blocks", "n_blocks_above_0",
                                          "n_blocks_below_0", "n_algorithms", "n_cells"], 4), ""]
        csub = costs[costs["contrast"] == f"{a}-{b}"] if len(costs) else costs
        if len(csub):
            lines += ["Cost after the freeze:", "", _md_table(csub, [c for c in COST_COLS if c != "contrast"], 3), ""]
        psub = ps[ps["contrast"] == f"{a}-{b}"] if len(ps) else ps
        if len(psub):
            lines += ["Point support of the common windows (replicate-pair windows):", "",
                      _md_table(psub, [c for c in POINT_SUPPORT_COLS if c != "contrast"], 4), ""]
        supp = sub[sub["subset"] == POINT_IDENTICAL_SUBSET] if len(sub) else sub
        if len(supp):
            lines += ["Supplementary, windows with verified identical point support only (the rest left out; "
                      "coverage above):", "", _md_table(supp, cols, 4), ""]
    ch = t["chain"]
    if len(ch):
        lines += ["## Chains", "",
                  "Each chain adds one ingredient per link, from prefix tuning to continued tuning (`CHAINS`). The "
                  "links are read on the windows every procedure of the chain scores, replicate by replicate, so "
                  "they sum to the chain anchor (last minus first on those windows). The pairwise anchor is the same "
                  "difference as the contrast above reads it, on the windows the two procedures score; the residual "
                  "(pairwise minus chain anchor) is what the windows and replicates a procedure of the chain lacks "
                  "move. The links are not an additive causal decomposition: another order of the ingredients would "
                  "give each another share. Per link: `chain.csv`.", "",
                  _md_table(ch[(ch["term"] != "link") & (ch["metric"] == "ari")],
                            ["chain", "subset", "group", "term", "delta", "n_blocks", "n_cells"], 4), ""]
    lines += ["## Coverage per arm", "", *left_out_lines(out_dir, folds),
              "Three member-window rates are kept apart, because a member can fail more than one way at once: "
              "`share_partition_*`, the sequential partition without a silhouette whatever the caps did (over "
              "`n_member_windows_partition_read`, the member-windows whose member ran); `share_infeasible_*`, "
              "shed by a cap whatever the partition (over `n_member_windows`, with the shed ones whose partition "
              "was valid or undefined counted apart); `share_member_error`. `share_floor_score` is the share "
              "scored at the floor for any reason, what the selection saw.", "",
              _md_table(t["coverage"], list(t["coverage"].columns), 4), ""]
    (rep / "contrasts.md").write_text("\n".join(lines), encoding="utf-8")
    paths.append(rep / "contrasts.md")
    return paths


#: The arm contrasts the scaling sensitivity reads under both scalings of the parameter-drift streams.
SENSITIVITY_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("confstream", "default"), ("confstream", "frozen_prefix"), ("frozen_prefix", "default"),
    ("confstream", "oracle_static"),
)


#: The pairs of arms whose rankings the unscaled check sets side by side, under both scalings of the
#: real streams (the agreement the main tables report as Kendall's tau).
RANKING_PAIRS: tuple[tuple[str, str], ...] = (
    ("default", "confstream"), ("default", "frozen_prefix"), ("default", "oracle_static"),
    ("confstream", "oracle_static"),
)
_SENSITIVITY_KEYS = ("cells", "arms", "contrasts", "real_cells", "real_arms", "real_contrasts", "real_rankings")


def scaling_sensitivity(out_dir: Path, metric: str = TAIL) -> dict[str, pd.DataFrame]:
    """Both scaling checks of the protocol, on ``metric``.

    The parameter-drift streams read in their coordinates (the protocol) beside their scaled twins
    (``_common.SCALED_TWIN_FOLDS``, standardised as the real streams are):

    - ``cells``: per (algorithm, stream, arm), the mean over seeds under each scaling and the difference;
    - ``arms``: per arm, the mean over the (algorithm, stream) cells read under both scalings;
    - ``contrasts``: per ``SENSITIVITY_CONTRASTS`` pair, the mean difference over the cells of the real
      streams, of the parameter-drift streams in their coordinates and of their scaled twins, on the
      (algorithm, stream) cells both arms read: how much of the gap between the drift streams and the real
      ones is left once both are preprocessed alike.

    The real streams that have an unscaled twin (``_common.UNSCALED_TWIN_FOLDS``), read standardised (the
    protocol) and in their supplied coordinates; a run's scaling is the one it records (``stream_scaling``):

    - ``real_cells``, ``real_arms``: as ``cells`` and ``arms``, ``unscaled_minus_scaled``;
    - ``real_contrasts``: per ``SENSITIVITY_CONTRASTS`` pair, the mean difference under each scaling over the
      (algorithm, stream) cells both arms read under both;
    - ``real_rankings``: per ``RANKING_PAIRS`` pair and scaling, the mean over streams of Kendall's tau-b
      between the two arms' rankings of the algorithms both read (``analyze.kendall_matrix``,
      ``complete_only``), and the share of streams on which both arms rank the same algorithm first.
    Implementation variants are left out, as in every main table."""
    runs = current_runs(out_dir, twins=True)
    if runs.empty or metric not in runs:
        return {k: pd.DataFrame() for k in _SENSITIVITY_KEYS}
    ok = runs[(runs["status"] == "ok") & ~runs["algo"].isin(list(C.IMPL_VARIANTS))].copy()
    ok[metric] = pd.to_numeric(ok[metric], errors="coerce")
    ok["base"] = [C.twin_base(f) for f in ok["fold"]]
    ok["version"] = ["scaled" if f in C.SCALED_TWIN_FOLDS else ("raw" if f in C.PARAM_DRIFT_FOLDS else None)
                     for f in ok["fold"]]
    ok["group"] = [_group_of(f) for f in ok["fold"]]
    drift = ok[ok["version"].notna()]
    cell = drift.groupby(["algo", "base", "arm", "version"])[metric].mean().unstack("version")
    for v in ("raw", "scaled"):
        if v not in cell:
            cell[v] = np.nan
    cell = cell.reset_index()
    cell["scaled_minus_raw"] = cell["scaled"] - cell["raw"]
    both = cell.dropna(subset=["raw", "scaled"])
    arms = both.groupby("arm").agg(n_cells=("raw", "size"), raw=("raw", "mean"), scaled=("scaled", "mean"),
                                   scaled_minus_raw=("scaled_minus_raw", "mean")).reset_index()
    real = ok[ok["group"] == "real"].groupby(["algo", "fold", "arm"])[metric].mean().unstack("arm")
    raw_c = cell.pivot_table(index=["algo", "base"], columns="arm", values="raw")
    sc_c = cell.pivot_table(index=["algo", "base"], columns="arm", values="scaled")
    rows = []
    for a, b in SENSITIVITY_CONTRASTS:
        row = {"contrast": f"{a}-{b}"}
        for name, tab in (("real", real), ("param_drift_raw", raw_c), ("param_drift_scaled", sc_c)):
            if a in tab and b in tab:
                d = (tab[a] - tab[b]).dropna()
                row[f"{name}_mean"], row[f"{name}_n_cells"] = (float(d.mean()) if len(d) else np.nan), int(len(d))
            else:
                row[f"{name}_mean"], row[f"{name}_n_cells"] = np.nan, 0
        row["drift_minus_real_raw"] = row["param_drift_raw_mean"] - row["real_mean"]
        row["drift_minus_real_scaled"] = row["param_drift_scaled_mean"] - row["real_mean"]
        rows.append(row)
    return {"cells": cell, "arms": arms, "contrasts": pd.DataFrame(rows), **_unscaled_check(ok, metric)}


def _unscaled_check(ok: pd.DataFrame, metric: str) -> dict[str, pd.DataFrame]:
    """The real-stream part of ``scaling_sensitivity``: each real stream with an unscaled twin, read under
    the scaling its runs record, standardised or not."""
    from conf_pipeline import analyze

    empty = {k: pd.DataFrame() for k in ("real_cells", "real_arms", "real_contrasts", "real_rankings")}
    bases = {C.twin_base(f) for f in C.UNSCALED_TWIN_FOLDS}
    sub = ok[[C.twin_base(f) in bases for f in ok["fold"]]].copy()
    if sub.empty:
        return empty
    sub["base"] = [C.twin_base(f) for f in sub["fold"]]
    scaling = sub["stream_scaling"] if "stream_scaling" in sub else pd.Series([None] * len(sub), index=sub.index)
    sub["version"] = ["unscaled" if (v is None or (isinstance(v, float) and np.isnan(v)) or v == "none")
                      else "scaled" for v in scaling]
    cell = sub.groupby(["algo", "base", "arm", "version"])[metric].mean().unstack("version")
    for v in ("scaled", "unscaled"):
        if v not in cell:
            cell[v] = np.nan
    cell = cell[["scaled", "unscaled"]].reset_index()
    cell["unscaled_minus_scaled"] = cell["unscaled"] - cell["scaled"]
    both = cell.dropna(subset=["scaled", "unscaled"])
    arms = both.groupby("arm").agg(n_cells=("scaled", "size"), scaled=("scaled", "mean"),
                                   unscaled=("unscaled", "mean"),
                                   unscaled_minus_scaled=("unscaled_minus_scaled", "mean")).reset_index()
    wide = {v: both.pivot_table(index=["algo", "base"], columns="arm", values=v) for v in ("scaled", "unscaled")}
    rows = []
    for a, b in SENSITIVITY_CONTRASTS:
        row = {"contrast": f"{a}-{b}"}
        if all(a in w and b in w for w in wide.values()):
            keep = (wide["scaled"][[a, b]].notna().all(axis=1) & wide["unscaled"][[a, b]].notna().all(axis=1))
            for v, w in wide.items():
                d = (w[a] - w[b])[keep]
                row[f"{v}_mean"] = float(d.mean()) if len(d) else np.nan
            row["n_cells"] = int(keep.sum())
        else:
            row.update({"scaled_mean": np.nan, "unscaled_mean": np.nan, "n_cells": 0})
        row["unscaled_minus_scaled"] = row["unscaled_mean"] - row["scaled_mean"]
        rows.append(row)
    rank_rows = []
    streams = sorted(set(both["base"]))
    for a, b in RANKING_PAIRS:
        row = {"arms": f"{a} vs {b}", "n_streams": len(streams)}
        for v in ("scaled", "unscaled"):
            summ = both[["algo", "base", "arm", v]].rename(columns={"base": "fold", v: metric})
            if {a, b} <= set(summ["arm"]):
                row[f"{v}_tau"] = float(analyze.kendall_matrix(summ, [a, b], metric, complete_only=True).loc[a, b])
                same = []
                for f in streams:
                    x = summ[(summ["fold"] == f) & (summ["arm"] == a)].set_index("algo")[metric]
                    y = summ[(summ["fold"] == f) & (summ["arm"] == b)].set_index("algo")[metric]
                    common = x.index.intersection(y.index)
                    if len(common) >= 2:
                        same.append(x[common].idxmax() == y[common].idxmax())
                row[f"{v}_same_winner_share"] = float(np.mean(same)) if same else np.nan
            else:
                row[f"{v}_tau"] = row[f"{v}_same_winner_share"] = np.nan
        rank_rows.append(row)
    return {"real_cells": cell, "real_arms": arms, "real_contrasts": pd.DataFrame(rows),
            "real_rankings": pd.DataFrame(rank_rows)}


def write_scaling_sensitivity(out_dir: Path) -> list[Path]:
    """``scaling_sensitivity`` into ``<out-dir>/report/scaling_sensitivity/``: CSVs and a ``.md``."""
    out_dir = Path(out_dir)
    rep = out_dir / C.REPORT_DIR.name / "scaling_sensitivity"
    rep.mkdir(parents=True, exist_ok=True)
    t = scaling_sensitivity(out_dir)
    paths = []
    for name, df in t.items():
        path = rep / f"{name}.csv"
        df.to_csv(path, index=False)
        paths.append(path)
    lines = ["# Scaling sensitivity", "", "## The parameter-drift streams and their scaled twins", "",
             "The protocol reads the parameter-drift streams in their supplied coordinates: they are built to change "
             "the best parameters (the coordinate scale, the cluster radius, the cluster count), and a rolling "
             "standardisation would undo the change. Their scaled twins (`" + "`, `".join(C.SCALED_TWIN_FOLDS) + "`) "
             "are the same streams standardised as the real ones are (River's `StandardScaler(window_size)`, learned "
             f"then transformed). The metric is `{TAIL}`, the mean over seeds per (algorithm, stream, arm). The twins "
             "never enter a main table, ranking or pool.", "",
             "## Per arm, over the cells read under both scalings", "", _md_table(t["arms"], list(t["arms"].columns), 4), "",
             "## The gap between the drift streams and the real ones, under each scaling", "",
             "Each contrast is the mean difference over (algorithm, stream) cells. `drift_minus_real_raw` compares the "
             "drift streams in their coordinates with the real streams, as the main tables do; "
             "`drift_minus_real_scaled` compares them once both are standardised alike, the part of the gap a "
             "difference of preprocessing cannot explain.", "", _md_table(t["contrasts"], list(t["contrasts"].columns), 4), "",
             "## Per algorithm, stream and arm", "", _md_table(t["cells"], list(t["cells"].columns), 4), "",
             "# The real streams with and without the scaler", "",
             "The protocol standardises the real streams. Their unscaled twins (`" + "`, `".join(C.UNSCALED_TWIN_FOLDS)
             + "`, one per source block) read the same streams in their supplied coordinates, so that the main "
             "readings can be set beside the same readings without the scaler: if the agreement of two arms' "
             "rankings, an arm contrast or the winner moves with the scaling, the main tables' reading depends on "
             "the preprocessing. A run's scaling is the one it records (`stream_scaling`); an out dir run with one "
             "scaling for every stream has no reading of the other.", "",
             "## Per arm, over the cells read under both scalings", "",
             _md_table(t["real_arms"], list(t["real_arms"].columns), 4), "",
             "## Arm contrasts under each scaling", "",
             _md_table(t["real_contrasts"], list(t["real_contrasts"].columns), 4), "",
             "## Agreement of two arms' rankings under each scaling", "",
             "Mean over the streams of Kendall's tau-b between the two arms' rankings of the algorithms both read, "
             "and the share of streams on which both rank the same algorithm first.", "",
             _md_table(t["real_rankings"], list(t["real_rankings"].columns), 4), "",
             "## Per algorithm, real stream and arm", "", _md_table(t["real_cells"], list(t["real_cells"].columns), 4), ""]
    md = rep / "scaling_sensitivity.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    return paths + [md]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(C.OUT))
    parser.add_argument("--contrasts", action="store_true",
                        help="write the mechanism campaign's paired contrasts (E1, E2, E5) into <out-dir>/report/contrasts/ "
                             "instead of the report")
    parser.add_argument("--scaling-sensitivity", action="store_true",
                        help="write both scaling checks (the parameter-drift streams beside their scaled twins, "
                             "the real streams beside their unscaled twins) into "
                             "<out-dir>/report/scaling_sensitivity/ instead of the report")
    parser.add_argument("--threshold", type=float, default=C.MIN_CEILING_GAIN,
                        help="with --contrasts: the practical-effect threshold (default the pre-declared 0.05)")
    parser.add_argument("--level", type=float, default=0.95,
                        help="with --contrasts: the level of the Student interval a cell's verdict is read from")
    parser.add_argument("--headroom-gap", type=float, default=None,
                        help="with --contrasts: also read the cells where confstream - frozen_prefix is above this")
    parser.add_argument("--headroom-ceiling", type=float, default=None,
                        help="with --contrasts: ... and where no procedure's tail ARI is above this")
    parser.add_argument("--headroom-split", default=None, choices=("none", "alternate", "cross", "crossfit"),
                        help="with --contrasts: filter and read the cells on the same replicates, on alternate ones, "
                             "each half filtering for the other and the readings pooled (cross), or each direction "
                             "read apart and the two averaged (crossfit)")
    parser.add_argument("--declared", default=None, help="with --contrasts: the declared analysis (default: the campaigns' file)")
    parser.add_argument("--require-declared", action="store_true",
                        help="with --contrasts: refuse a dir that names no declared analysis instead of reading it "
                             "unchecked (the steps of the run plan pass it)")
    parser.add_argument("--exploratory", action="store_true",
                        help="with --contrasts: read with values the dir's declared analysis does not state, into "
                             "<out-dir>/report/exploratory/contrasts/")
    parser.add_argument("--folds", default=None,
                        help="with --contrasts: read these streams only (comma-separated), each one the dir holds; "
                             "every table is built on them and contrasts.md says which were read")
    args = parser.parse_args(argv)
    if args.folds is not None and not args.contrasts:
        raise SystemExit("--folds belongs to --contrasts")
    if args.scaling_sensitivity:
        paths = write_scaling_sensitivity(Path(args.out_dir))
        C.relabel_reports(paths, args.out_dir)
        for p in paths:
            print(p)
        return
    if args.contrasts:
        from . import declared as D

        out_dir = Path(args.out_dir)
        given = {"gap": args.headroom_gap, "ceiling": args.headroom_ceiling, "split": args.headroom_split}
        path = Path(args.declared) if args.declared else None
        rep_dir = None
        if args.exploratory:
            head = D.head_lines(D.load(path), exploratory=True)
            rep_dir = out_dir / C.REPORT_DIR.name / "exploratory"
        else:
            declared = D.of_dir(out_dir, path, required=args.require_declared)
            if declared is None:
                if path is not None:
                    raise SystemExit(f"{out_dir} names no declared analysis, so --declared {path} cannot be checked "
                                     "against it: read it with --exploratory, or without --declared")
                head = [D.UNDECLARED]
            else:
                # a flag that is not given takes the declared value; one that is given must equal it
                given = {k: D.require(declared, f"headroom.{k}", v) for k, v in given.items()}
                # what the rule compares and on which measure are the code's: the declaration must say the same
                D.require(declared, "headroom.anchor", list(HEADROOM_ANCHOR))
                D.require(declared, "headroom.metric", HEADROOM_METRIC)
                D.require(declared, "replicates.level", args.level)
                head = [*D.head_lines(declared, exploratory=False), D.checked_line(path or D.DEFAULT)]
        some = [k for k, v in given.items() if v is not None]
        if some and len(some) < len(given):
            raise SystemExit(f"the headroom rule needs --headroom-gap, --headroom-ceiling and --headroom-split "
                             f"together; given: {some}")
        paths = write_contrasts(out_dir, rep_dir=rep_dir, threshold=args.threshold, level=args.level,
                                headroom=given if some else None, head=tuple(head),
                                folds=None if args.folds is None else [f for f in args.folds.split(",") if f])
        C.relabel_reports(paths, args.out_dir)
        for p in paths:
            print(p)
        return
    paths = write_report(Path(args.out_dir))
    C.relabel_reports(paths, args.out_dir)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
