"""Readers the campaign analyses share: who a job is, which attempt counts, which windows two arms
are compared on, and how a difference is averaged up to a source block.

- **Job identity** (``job_identity``): (algo, fold, arm, seed, model_seed, config_id), the model seed
  included and a missing seed (None or NaN, a deterministic fixed configuration under the split seed
  policy) read as None, never cast. ``latest_attempts`` keeps the last attempt of every job (a retry
  after an error replaces it); a ``skipped`` row stands only for a job with no attempt at all. A
  failed attempt keeps its status (``error``, ``timeout``, ``oom``): it is counted, never scored.
- **Tail windows** (``tail_windows``): the lagged per-window readings of every ok job from its
  ``tail_from`` on, one row per (job, window).
- **Arm readings** (``arm_windows``): per (algo, fold, window), the readings of one arm, one
  replicate per online run (its tuner seed and its model seed) or, for a fixed configuration, the
  mean of its runs (``n_runs``: one for a deterministic algorithm, one per fixed model seed
  otherwise). A fixed run is never read as a tuner-seed replicate.
- **Paired contrasts** (``paired_contrast``): ``a - b`` per replicate on the windows where both
  arms have a reading (the common support), beside each arm's own support. Two online arms pair by
  tuner seed AND model seed (the same tuner seed on another model seed is another replicate, missing
  on the other side); a fixed arm's window mean stands beside every online replicate of the other
  arm (``broadcast``); two fixed arms give one replicate.
- **Aggregation** (``aggregate_contrast``): replicates -> (algo, fold) -> (algo, source block),
  the variants of a block averaged before the blocks -> per block, the mean over algorithms -> per
  stream group, the mean over blocks. Tuner seeds never add a block; uncertainty, when there are
  enough blocks, resamples blocks.
- **Headroom** (``headroom_cells``, ``replicate_halves``): the cells where continued tuning beats prefix tuning and no procedure is at the ceiling, filtered on one half of the replicates and read on the other when asked.
- **Block scales** (``block_scales``, ``normalised``): a score on the scale of its source block, the block's
  best algorithm against a uniform pick among the algorithms.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import _common as C

#: Statuses of an attempt that ran and failed: counted in coverage, never turned into a score.
FAILED_STATUSES: tuple[str, ...] = ("error", "timeout", "oom")
IDENTITY: tuple[str, ...] = ("algo", "fold", "arm", "seed", "model_seed", "config_id")
#: The practical-effect threshold the campaign declared before running (``_common.MIN_CEILING_GAIN``).
THRESHOLD = C.MIN_CEILING_GAIN
#: Lagged per-window readings a contrast can be read on: ARI primary, NMI a sensitivity.
METRICS: dict[str, str] = {"ari": "lag_ari_win", "nmi": "lag_nmi_win"}
_EPS = 1e-12
#: Per lagged reading, the window-row field that fingerprints the points it was computed on
#: (``window.support_fingerprint`` of ``window.external_support``; ARI and NMI read the same points).
#: Runs written before 2026-11-04 have no such field.
SUPPORT_COLS: dict[str, str] = {"lag_ari_win": "lag_external_support_sha", "lag_nmi_win": "lag_external_support_sha"}
#: Where a window starts and ends in the stream (sample indices): the window's identity.
WINDOW_ID_COLS: tuple[str, ...] = ("start", "end")
#: The extra window-row fields ``tail_windows`` reads for point support.
SUPPORT_EXTRA: tuple[str, ...] = (*sorted(set(SUPPORT_COLS.values())), *WINDOW_ID_COLS)
#: A fixed arm's runs that read a window on different points: no one support stands for them.
MIXED = "<mixed>"
#: How the points of a common window compare between two replicates: ``identical`` (both logged the
#: fingerprint, the same, and the same window identity), ``differs`` (both logged it and it differs, a
#: fixed arm's runs disagree, or the window identities differ), ``undetermined`` (a side has no record).
POINT_SUPPORT_STATUSES: tuple[str, ...] = ("identical", "differs", "undetermined")


# --- identity and attempts ---------------------------------------------------------------------

def seed_key(v):
    """A seed as a key: None for a run without one (None, NaN, a missing value alike), else an int."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return int(v)


def _cid(v):
    return seed_key(v)


def job_identity(row: dict) -> tuple:
    """``IDENTITY`` of a run or window row. A row made before the seed split has no ``model_seed``:
    it is derived as that policy did (``run._model_seed_of``)."""
    from .run import _model_seed_of

    return (row.get("algo"), row.get("fold"), row.get("arm"), seed_key(row.get("seed")),
            seed_key(_model_seed_of(row)), _cid(row.get("config_id")))


def latest_attempts(rows: Iterable[dict]) -> dict[tuple, dict]:
    """Job identity -> the row that stands for it: the last attempt in file order, a ``skipped`` row
    only when the job has no attempt."""
    out: dict[tuple, dict] = {}
    for r in rows:
        if r.get("kind", "run") != "run":
            continue
        key = job_identity(r)
        if r.get("status") == "skipped" and key in out and out[key].get("status") != "skipped":
            continue
        out[key] = r
    return out


#: The kinds of job ``run_table`` leaves out by design (``left_out_reason``), in the order they are tested.
LEFT_OUT_KINDS: tuple[str, ...] = ("diagnostic arm", "implementation variant", "scaling twin")


def left_out_reason(job: dict, diagnostic: bool = False) -> str | None:
    """Why ``run_table`` leaves ``job`` (a run row or a campaign inventory's job: ``algo``, ``fold``, ``arm``) out by
    design, the first kind of ``LEFT_OUT_KINDS`` that applies, or None when it reads it: an arm of
    ``_common.DIAGNOSTIC_ARMS`` (a tuner selecting by labels, read only with ``diagnostic``), an implementation
    variant (``_common.IMPL_VARIANTS``, read against the River class it re-implements) or a scaling-sensitivity twin
    (``_common.TWIN_FOLDS``, read apart by ``report --scaling-sensitivity``). A reader that counts what ``run_table``
    reads tests its jobs with this, so that the two cannot drift."""
    if not diagnostic and job.get("arm") in C.DIAGNOSTIC_ARMS:
        return "diagnostic arm"
    if job.get("algo") in C.IMPL_VARIANTS:
        return "implementation variant"
    if job.get("fold") in C.TWIN_FOLDS:
        return "scaling twin"
    return None


def run_table(out_dir: Path, arms=None, diagnostic: bool = False) -> pd.DataFrame:
    """One row per job of ``runs.jsonl`` (its latest attempt), with ``IDENTITY`` columns normalised
    (``seed``/``model_seed``/``config_id`` None when absent). ``arms`` keeps only those arms; the
    diagnostic arms only with ``diagnostic``. Implementation variants are dropped; a label variant
    (``_common.LABEL_VARIANTS``) is a configuration's own algorithm here, read under its own name. What it leaves
    out by design is what ``left_out_reason`` names."""
    rows = []
    for key, r in latest_attempts(C.read_jsonl(Path(out_dir) / "runs.jsonl")).items():
        if arms is not None and r.get("arm") not in arms:
            continue
        if left_out_reason(r, diagnostic) is not None:
            continue
        rows.append({**r, **dict(zip(IDENTITY, key))})
    if not rows:
        return pd.DataFrame(columns=[*IDENTITY, "status"])
    return _keys_as_objects(pd.DataFrame(rows), [r for r in rows])


#: Identity columns that may hold None: kept as objects so a missing seed stays None (pandas would
#: otherwise read a column of ints and None as floats and NaN).
_NULLABLE_KEYS = ("seed", "model_seed", "config_id")


def _keys_as_objects(df: pd.DataFrame, records) -> pd.DataFrame:
    for k in _NULLABLE_KEYS:
        if k in df:
            df[k] = pd.Series([seed_key(r.get(k) if isinstance(r, dict) else r[IDENTITY.index(k)]) for r in records],
                              index=df.index, dtype=object)
    return df


# --- windows -----------------------------------------------------------------------------------

def tail_windows(out_dir: Path, runs: pd.DataFrame, metrics=tuple(METRICS.values()), extra=()) -> pd.DataFrame:
    """The lagged readings ``metrics`` of every ok job of ``runs`` (``run_table``) on its tail windows
    (window >= the run's ``tail_from``, else ``_common.FREEZE_AFTER_WINDOW``): one row per (job,
    window), ``IDENTITY`` + ``window`` + the metrics + ``extra`` (fields read as written, None when a
    row lacks one, e.g. ``SUPPORT_EXTRA``). The window rows of a job are read only when it has an ok
    latest attempt; a job repeated in the file keeps its last row per window."""
    extra = tuple(e for e in extra if e not in metrics)
    cols = [*IDENTITY, "window", *metrics, *extra]
    ok = runs[runs["status"] == "ok"] if len(runs) else runs
    start = {}
    for r in ok.to_dict("records"):
        key = (r["algo"], r["fold"], r["arm"], seed_key(r["seed"]), seed_key(r["model_seed"]), _cid(r["config_id"]))
        t = r.get("tail_from")
        start[key] = int(t) if t is not None and not (isinstance(t, float) and math.isnan(t)) else C.FREEZE_AFTER_WINDOW
    found: dict[tuple, tuple] = {}
    path = Path(out_dir) / C.WINDOWS_JSONL.name
    if path.exists() and start:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("kind", "window") != "window":
                    continue
                key = job_identity(r)
                if key not in start or int(r["window"]) < start[key]:
                    continue
                found[(*key, int(r["window"]))] = tuple(r.get(m) for m in (*metrics, *extra))
    rows = [(*k, *v) for k, v in found.items()]
    df = pd.DataFrame(rows, columns=cols)
    for m in metrics:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    return _keys_as_objects(df, rows)


def fill_identical_windows(tw: pd.DataFrame, arm: str = "scaled_default", source: str = "default") -> tuple[pd.DataFrame, list[str]]:
    """``tw`` with ``arm``'s rows of an algorithm whose ``arm`` configuration IS ``source``'s (``run.py``
    skips it: ``scaled_default`` of an algorithm without an absolute-distance parameter) copied from
    ``source``, flagged ``filled_from``; and the algorithms copied. An algorithm that ran ``arm`` keeps
    its own rows; nothing is made when no algorithm ran ``arm`` at all."""
    from .selection import _repeats_other

    tw = tw.copy()
    if "filled_from" not in tw:
        tw["filled_from"] = None
    if tw.empty or not (tw["arm"] == arm).any():
        return tw, []
    have = set(tw.loc[tw["arm"] == arm, "algo"])
    src = tw[(tw["arm"] == source) & tw["algo"].map(lambda a: _repeats_other(arm, a) and a not in have)]
    if src.empty:
        return tw, []
    return (pd.concat([tw, src.assign(arm=arm, filled_from=source)], ignore_index=True),
            sorted(map(str, set(src["algo"]))))


def arm_windows(tw: pd.DataFrame, arm: str, metric: str) -> pd.DataFrame:
    """Per (algo, fold, replicate, model_seed, window): ``arm``'s reading of ``metric``. An online arm
    has one replicate per run, named by its tuner seed (``replicate``) and its model seed
    (``model_seed``, None for an algorithm that takes none); a fixed arm (``_common.FIXED_ARMS``) one
    replicate, ``"fixed"`` (model seed None), the mean of its runs on the window, with ``n_runs`` the
    runs that read it. Two online runs on one (tuner seed, model seed) and window raise ``ValueError``:
    a replicate is one run.

    ``support`` and ``window_id`` say which points the reading rests on (``SUPPORT_COLS``) and where
    the window lies (``WINDOW_ID_COLS``), when ``tw`` carries them (else None): a run's own, or for a
    fixed arm the one its runs share (``MIXED`` when they differ, None when one has no record)."""
    cols = ["algo", "fold", "replicate", "model_seed", "window", "value", "n_runs", "support", "window_id"]
    sub = tw[(tw["arm"] == arm)].dropna(subset=[metric])
    if sub.empty:
        return pd.DataFrame(columns=cols)
    sub = sub.assign(support=_column(sub, SUPPORT_COLS.get(metric)), window_id=_window_ids(sub))
    # --data-seed per_run: on a generated stream a fixed arm runs once per realisation, under the seed of the
    # online run of that realisation, and each such run is a replicate of its own, paired with it (spec
    # 2026-11-12, section 3.2). Elsewhere a fixed arm's seed is a model seed or None, never a tuner seed.
    paired = pd.Series(False, index=sub.index)
    if arm in C.FIXED_ARMS:
        online = tw[~tw["arm"].isin(list(C.FIXED_ARMS))]
        online_seeds = {k: set(g["seed"].dropna()) for k, g in online.groupby(["algo", "fold"])}
        for k, g in sub.groupby(["algo", "fold"]):
            seeds = set(g["seed"].dropna())
            if seeds and g["seed"].notna().all() and seeds <= online_seeds.get(k, set()):
                paired.loc[g.index] = True
    parts = []
    fixed_rows = sub[~paired] if arm in C.FIXED_ARMS else sub.iloc[0:0]
    own_rows = sub[paired] if arm in C.FIXED_ARMS else sub
    if not fixed_rows.empty:
        g = fixed_rows.groupby(["algo", "fold", "window"], sort=True)
        part = pd.DataFrame({"value": g[metric].mean(), "n_runs": g.size(), "support": g["support"].agg(_agree),
                             "window_id": g["window_id"].agg(_agree)}).reset_index()
        part["replicate"] = "fixed"
        part["model_seed"] = None
        parts.append(part)
    if not own_rows.empty:
        part = own_rows[["algo", "fold", "seed", "model_seed", "window", metric, "support", "window_id"]].rename(
            columns={"seed": "replicate", metric: "value"})
        part["n_runs"] = 1
        key = list(zip(part["algo"], part["fold"], part["replicate"].map(seed_key), part["model_seed"].map(seed_key),
                       part["window"]))
        if len(set(key)) != len(key):
            raise ValueError(f"{arm}: two runs read one window under the same tuner seed and model seed")
        parts.append(part)
    out = pd.concat([x[cols] for x in parts], ignore_index=True)
    out = out[cols].reset_index(drop=True)
    out["model_seed"] = pd.Series([seed_key(v) for v in out["model_seed"]], index=out.index, dtype=object)
    for c in ("support", "window_id"):
        out[c] = pd.Series([_text(v) for v in out[c]], index=out.index, dtype=object)
    return out


def _text(v) -> str | None:
    """A record field as text, None for a missing one (None, NaN)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return str(v)


def _column(df: pd.DataFrame, col: str | None) -> list:
    return [_text(v) for v in df[col]] if col is not None and col in df else [None] * len(df)


def _window_ids(df: pd.DataFrame) -> list:
    """``"start-end"`` of every row, None where a row lacks either."""
    if not all(c in df for c in WINDOW_ID_COLS):
        return [None] * len(df)
    out = []
    for s, e in zip(df["start"], df["end"]):
        s, e = _text(s), _text(e)
        out.append(None if s is None or e is None else f"{int(float(s))}-{int(float(e))}")
    return out


def _agree(values) -> str | None:
    """The record a fixed arm's runs share on a window: None when one lacks it, ``MIXED`` when they differ."""
    vals = [_text(v) for v in values]
    if not vals or any(v is None for v in vals):
        return None
    return vals[0] if len(set(vals)) == 1 else MIXED


def point_support_status(support_a, support_b, window_a, window_b) -> str:
    """``POINT_SUPPORT_STATUSES`` of one common window of two replicates. A count of points is never
    read as a mask: only the fingerprints of the positions are compared."""
    if MIXED in (window_a, window_b):
        return "differs"                       # a fixed arm's runs read other windows: no one window to compare
    if window_a is not None and window_b is not None and window_a != window_b:
        return "differs"
    if support_a is None or support_b is None or window_a is None or window_b is None:
        return "undetermined"
    if MIXED in (support_a, support_b) or support_a != support_b:
        return "differs"
    return "identical"


def own_support(tw: pd.DataFrame, arm: str, metric: str) -> pd.DataFrame:
    """Per (algo, fold): the windows ``arm`` has a reading of ``metric`` on (any replicate), and its runs."""
    sub = tw[tw["arm"] == arm]
    if sub.empty:
        return pd.DataFrame(columns=["algo", "fold", "n_windows", "n_runs"])
    g = sub.groupby(["algo", "fold"], sort=True)
    return pd.DataFrame({
        "n_windows": g.apply(lambda d: int(d.dropna(subset=[metric])["window"].nunique())),
        "n_runs": g.apply(lambda d: int(d[["seed", "model_seed"]].astype(str).drop_duplicates().shape[0])),
    }).reset_index()


# --- paired contrasts --------------------------------------------------------------------------

CONTRAST_COLS = ["algo", "fold", "group", "block", "replicate", "model_seed", "broadcast", "a_n_runs", "b_n_runs",
                 "n_windows_a", "n_windows_b", "n_common", "a_mean", "b_mean", "delta",
                 # the common windows by point support (``point_support_status``), and the difference on
                 # the windows whose points are verified identical only (a supplementary reading)
                 "n_point_identical", "n_point_differs", "n_point_undetermined", "n_window_id_differs",
                 "a_mean_point_identical", "b_mean_point_identical", "delta_point_identical", "note"]


def paired_contrast(tw: pd.DataFrame, arm_a: str, arm_b: str, metric: str) -> pd.DataFrame:
    """``arm_a - arm_b`` per (algo, fold, replicate) on the windows both read (``CONTRAST_COLS``).

    Replicates: two online arms pair by (tuner seed, model seed); a replicate one side lacks, a model
    seed it ran on that the other did not included, is reported, undefined. An online arm against a
    fixed one reads the fixed arm's window means beside every (tuner seed, model seed) of the online
    arm (``broadcast``); two fixed arms are one replicate. A pair without a common window keeps its
    row, undefined, with the reason; an (algo, fold) with one arm only is reported the same."""
    a, b = arm_windows(tw, arm_a, metric), arm_windows(tw, arm_b, metric)
    rows = []
    cells = sorted(set(zip(a["algo"], a["fold"])) | set(zip(b["algo"], b["fold"])))
    for algo, fold in cells:
        ga = a[(a["algo"] == algo) & (a["fold"] == fold)]
        gb = b[(b["algo"] == algo) & (b["fold"] == fold)]
        group, block = _group_block(fold)
        base = {"algo": algo, "fold": fold, "group": group, "block": block}
        if ga.empty or gb.empty:
            rows.append({**base, "replicate": None, "note": f"no reading of {arm_a if ga.empty else arm_b}"})
            continue
        # a fixed arm is one replicate here unless it ran once per realisation (``arm_windows``)
        fixed_a, fixed_b = (ga["replicate"] == "fixed").all(), (gb["replicate"] == "fixed").all()
        fixed = ("fixed", None)
        if fixed_a and fixed_b:
            pairs = [(fixed, fixed, fixed, False)]
        elif fixed_a:
            pairs = [(fixed, r, r, True) for r in _replicates(gb)]
        elif fixed_b:
            pairs = [(r, fixed, r, True) for r in _replicates(ga)]
        else:
            pairs = [(r, r, r, False) for r in sorted(set(_replicates(ga)) | set(_replicates(gb)), key=str)]
        for ra, rb, (name, model), bc in pairs:
            xa = _replicate_rows(ga, ra).set_index("window")
            xb = _replicate_rows(gb, rb).set_index("window")
            row = {**base, "replicate": name, "model_seed": model, "broadcast": bc,
                   "a_n_runs": int(xa["n_runs"].max()) if len(xa) else 0,
                   "b_n_runs": int(xb["n_runs"].max()) if len(xb) else 0,
                   "n_windows_a": int(len(xa)), "n_windows_b": int(len(xb))}
            common = xa.index.intersection(xb.index)
            row["n_common"] = int(len(common))
            if xa.empty or xb.empty:
                row["note"] = (f"replicate {name} (model seed {'none' if model is None else model}) missing under "
                               f"{arm_a if xa.empty else arm_b}")
            elif not len(common):
                row["note"] = "no common window"
            else:
                va, vb = xa.loc[common, "value"].astype(float), xb.loc[common, "value"].astype(float)
                row.update(a_mean=float(va.mean()), b_mean=float(vb.mean()), delta=float((va - vb).mean()))
                status = pd.Series([point_support_status(xa.at[w, "support"], xb.at[w, "support"],
                                                         xa.at[w, "window_id"], xb.at[w, "window_id"])
                                    for w in common], index=common)
                row.update({f"n_point_{s}": int((status == s).sum()) for s in POINT_SUPPORT_STATUSES})
                row["n_window_id_differs"] = int(sum(
                    xa.at[w, "window_id"] is not None and xb.at[w, "window_id"] is not None
                    and xa.at[w, "window_id"] != xb.at[w, "window_id"] for w in common))
                same = status.index[status == "identical"]
                if len(same):
                    pa, pb = va.loc[same], vb.loc[same]
                    row.update(a_mean_point_identical=float(pa.mean()), b_mean_point_identical=float(pb.mean()),
                               delta_point_identical=float((pa - pb).mean()))
            rows.append(row)
    return pd.DataFrame(rows).reindex(columns=CONTRAST_COLS)


def _replicates(g: pd.DataFrame) -> list[tuple]:
    """The (replicate, model seed) pairs of ``arm_windows`` rows, sorted."""
    return sorted(set(zip(g["replicate"], (seed_key(v) for v in g["model_seed"]))), key=str)


def _replicate_rows(g: pd.DataFrame, rep: tuple) -> pd.DataFrame:
    name, model = rep
    keep = [r == name and seed_key(m) == model for r, m in zip(g["replicate"], g["model_seed"])]
    return g[keep]


def _group_block(fold: str) -> tuple[str | None, str | None]:
    try:
        return C.stream_group(fold), C.source_block(fold)
    except ValueError:
        return None, None


def block_bootstrap(values: pd.Series, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean of ``values`` (one per source block) over resampled blocks;
    NaN with fewer than three blocks (two blocks resample to three distinct means)."""
    v = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(v) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


#: What the replicates of one (algorithm, stream) say about a paired difference.
VERDICTS: tuple[str, ...] = ("above", "below", "undecided", "no replicate")


def replicate_summary(deltas, level: float = 0.95) -> dict:
    """The error of a mean paired difference over its replicates: their number, the standard error of the
    mean (``inference.paired_se``), the Student interval at ``level`` and a verdict: ``above`` or ``below``
    when the interval excludes zero, ``undecided`` when it holds zero. A difference that rests on one
    replicate (``replicate_status`` ``no replicate``), or on replicates that all give the same value
    (``replicates identical``: a deterministic pair, with no spread to estimate an error from), has no
    standard error and the verdict ``no replicate``: it is neither a tie nor a difference without error."""
    from . import inference as I

    v = [float(x) for x in deltas if not pd.isna(x)]
    out = {"n_replicates": len(v), "se": math.nan, "t_low": math.nan, "t_high": math.nan,
           "replicate_status": "ok", "verdict": "no replicate"}
    if len(v) < 2:
        out["replicate_status"] = "no replicate"
        return out
    se = I.paired_se(v)
    if se <= _EPS:
        out["replicate_status"] = "replicates identical"
        return out
    _, low, high = I.t_interval(v, level)
    out.update(se=se, t_low=low, t_high=high, verdict="above" if low > 0 else "below" if high < 0 else "undecided")
    return out


def aggregate_contrast(pairs: pd.DataFrame, threshold: float = THRESHOLD, n_boot: int = 2000,
                       boot_seed: int = 0, level: float = 0.95) -> dict[str, pd.DataFrame]:
    """The levels of one contrast (``paired_contrast`` rows):

    - ``cells``: per (algo, fold), the mean ``delta`` over its replicates with a reading, their count,
      and whether it clears ``+threshold`` or ``-threshold``; the standard error of that mean over the
      replicates, its Student interval at ``level`` and a verdict (``replicate_summary``);
    - ``algo_blocks``: per (algo, source block), the mean over the block's folds (variants) of the
      cell means;
    - ``blocks``: per source block, the mean over algorithms of ``algo_blocks``, with ``n_algorithms``;
    - ``groups``: per stream group, the mean over blocks of ``blocks`` (each block once whatever its
      variants or seeds), ``n_blocks``, ``n_algorithms``, a block-bootstrap interval when there are
      three blocks or more, the blocks above zero / below zero, and the share of cells beyond
      ``+-threshold``, and the cells by verdict (``n_cells_<verdict>``); ``per_algorithm`` rows: per
      algorithm, the mean over blocks and the blocks above and below zero; ``without_algorithm`` rows: the
      mean over blocks recomputed with that algorithm left out.
    """
    out: dict[str, pd.DataFrame] = {}
    p = pairs.dropna(subset=["delta"]) if len(pairs) else pairs
    if p.empty:
        empty = pd.DataFrame()
        return {"cells": empty, "algo_blocks": empty, "blocks": empty, "groups": empty}
    p = p.copy()
    for c in ("n_point_identical", "n_point_differs", "n_point_undetermined"):
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0) if c in p else 0
    cells = (p.groupby(["algo", "fold", "group", "block"], sort=True)
             .agg(delta=("delta", "mean"), n_replicates=("delta", "size"), n_common=("n_common", "min"),
                  n_pair_windows=("n_common", "sum"), n_point_identical=("n_point_identical", "sum"),
                  n_point_differs=("n_point_differs", "sum"), n_point_undetermined=("n_point_undetermined", "sum"))
             .reset_index())
    cells["above_threshold"] = cells["delta"] > threshold + _EPS
    cells["below_threshold"] = cells["delta"] < -threshold - _EPS
    keys = ["algo", "fold", "group", "block"]
    reps = {key: replicate_summary(g["delta"].tolist(), level) for key, g in p.groupby(keys, sort=True)}
    for col in ("se", "t_low", "t_high", "replicate_status", "verdict"):
        cells[col] = [reps[key][col] for key in zip(*(cells[k] for k in keys))]
    out["cells"] = cells
    ab = (cells.groupby(["algo", "group", "block"], sort=True)
          .agg(delta=("delta", "mean"), n_variants=("fold", "nunique")).reset_index())
    out["algo_blocks"] = ab
    blocks = (ab.groupby(["group", "block"], sort=True)
              .agg(delta=("delta", "mean"), n_algorithms=("algo", "nunique")).reset_index())
    out["blocks"] = blocks
    rows = []
    for group in [*C.STREAM_GROUPS, "all"]:
        bsub = blocks if group == "all" else blocks[blocks["group"] == group]
        csub = cells if group == "all" else cells[cells["group"] == group]
        if bsub.empty:
            continue
        lo, hi = block_bootstrap(bsub["delta"], n_boot, boot_seed)
        rows.append({
            "level": "group", "unit": group, "delta_block_mean": float(bsub["delta"].mean()),
            "delta_block_median": float(bsub["delta"].median()), "ci_low": lo, "ci_high": hi,
            "n_blocks": int(len(bsub)), "n_blocks_above_0": int((bsub["delta"] > _EPS).sum()),
            "n_blocks_below_0": int((bsub["delta"] < -_EPS).sum()),
            "n_algorithms": int(csub["algo"].nunique()), "n_cells": int(len(csub)),
            "share_cells_above_threshold": float(csub["above_threshold"].mean()),
            "share_cells_below_threshold": float(csub["below_threshold"].mean()),
            # replicate-pair windows behind the cells, by point support (``point_support_status``)
            "n_pair_windows": int(csub["n_pair_windows"].sum()),
            **{f"n_point_{s}": int(csub[f"n_point_{s}"].sum()) for s in POINT_SUPPORT_STATUSES},
            **{f"n_cells_{v.replace(' ', '_')}": int((csub["verdict"] == v).sum()) for v in VERDICTS},
        })
        absub = ab if group == "all" else ab[ab["group"] == group]
        for algo, g in absub.groupby("algo", sort=True):
            rows.append({"level": "per_algorithm", "unit": f"{group}/{algo}",
                         "delta_block_mean": float(g["delta"].mean()), "n_blocks": int(len(g)),
                         "n_blocks_above_0": int((g["delta"] > _EPS).sum()),
                         "n_blocks_below_0": int((g["delta"] < -_EPS).sum()), "n_algorithms": 1,
                         "n_cells": int(len(csub[csub["algo"] == algo]))})
        for algo in sorted(absub["algo"].unique()):
            rest = absub[absub["algo"] != algo]
            if rest.empty:
                continue
            left = rest.groupby(["group", "block"], sort=True)["delta"].mean()
            rows.append({"level": "without_algorithm", "unit": f"{group}/without {algo}",
                         "delta_block_mean": float(left.mean()), "n_blocks": int(len(left)),
                         "n_blocks_above_0": int((left > _EPS).sum()),
                         "n_blocks_below_0": int((left < -_EPS).sum()),
                         "n_algorithms": int(rest["algo"].nunique()),
                         "n_cells": int(len(csub[csub["algo"] != algo]))})
    out["groups"] = pd.DataFrame(rows)
    return out


# --- headroom: the cells where a mechanism contrast has room to show ------------------------------

HEADROOM_COLS = ["algo", "fold", "group", "block", "gap", "top_arm", "top_value", "eligible", "reason"]
#: Where a cell is filtered and where it is read: on the same replicates (``none``); filtered on every other
#: replicate and read on the rest (``alternate``); or each half filtering for the other, the two readings
#: pooled (``cross``): no replicate is read on a cell it helped to choose, but a cell that only one half lets in
#: is read on the other half alone, the half that kept it out, so not every replicate of an eligible cell is
#: read: on the contrast the cells are chosen by, the pooled mean reads low (a conservative reading there, not
#: an unbiased one), and on another contrast it can move either way. The halves are the even and
#: the odd positions of the sorted replicate seeds (tuner seeds on a real stream, realisations on a generated
#: one), fixed by the seed numbers before any run; a fixed run made once sits in both (``half_windows``).
#: ``crossfit`` filters as ``cross`` does but never pools the two readings in a cell: each direction is
#: aggregated apart and the two results are averaged (``crossfit_groups``). Each half is read on the cells the
#: other half let in, so no reading rests on the replicates that chose its cells; a cell that only one half let
#: in is still read on the other half alone.
HEADROOM_SPLITS: tuple[str, ...] = ("none", "alternate", "cross", "crossfit")
#: The splits in which each half of the replicates filters the cells the other half reads.
TWO_WAY_SPLITS: tuple[str, ...] = ("cross", "crossfit")


def crossfit_groups(directions: dict[str, dict[str, pd.DataFrame]], n_boot: int = 2000, boot_seed: int = 0,
                    level: float = 0.95) -> pd.DataFrame:
    """One contrast read both ways round: per row of ``groups`` (``level``, ``unit``), the mean over the
    directions of their ``delta_block_mean``.

    ``directions``: the name of a filtering half -> ``aggregate_contrast`` of the rows the OTHER half reads on
    the cells that half let in. Within one direction the cells are chosen without the replicates that are read,
    so, if the replicates of a cell are independent draws, its mean reads the mean effect over the cells its
    filtering half lets in without the bias of that selection. The two directions read two such sets of cells:
    their mean weighs the two equally whatever their sizes, and a row that only one direction has is that
    direction alone (``n_directions`` 1). The two readings of one cell are never averaged inside the cell: that
    pooling weighs a cell only one half let in as much as a cell both did, and reads low on the contrast the
    cells are chosen by (the ``cross`` split).
    A fixed configuration run once sits in both halves (``half_windows``): its part in the choice of the cells
    (the ceiling check) is not split.

    Columns: ``level``, ``unit``, ``delta_block_mean``, ``ci_low`` and ``ci_high`` (``group`` rows with three
    source blocks or more: the blocks either direction reads are redrawn together, each direction's mean over
    blocks is recomputed on the draw and the two are averaged; percentile interval at ``level``), ``n_blocks``
    (``group`` rows: the blocks either direction reads; other rows: the larger of the two directions' counts),
    ``n_directions`` (the directions that have the row: 1 when the other half let no cell of the unit in) and,
    per direction, ``delta_<name>`` and ``n_blocks_<name>``. A bootstrap draw from which one direction is absent
    is read on the other alone. The other columns of ``aggregate_contrast``'s ``groups`` (the median, the blocks
    above and below zero, the cell counts) are not combined: they stand in each direction's own rows."""
    names = list(directions)
    groups = {n: directions[n].get("groups", pd.DataFrame()) for n in names}
    keys: list[tuple] = []
    for n in names:
        if len(groups[n]):
            keys += [k for k in zip(groups[n]["level"], groups[n]["unit"]) if k not in keys]
    rows = []
    for lvl, unit in keys:
        delta, n_blocks = {}, {}
        for n in names:
            g = groups[n]
            hit = g[(g["level"] == lvl) & (g["unit"] == unit)] if len(g) else g
            delta[n] = float(hit["delta_block_mean"].iloc[0]) if len(hit) else np.nan
            n_blocks[n] = int(hit["n_blocks"].iloc[0]) if len(hit) else 0
        have = [v for v in delta.values() if v == v]
        row = {"level": lvl, "unit": unit, "delta_block_mean": float(np.mean(have)) if have else np.nan,
               "ci_low": np.nan, "ci_high": np.nan, "n_blocks": max(n_blocks.values()), "n_directions": len(have),
               **{f"delta_{n}": delta[n] for n in names}, **{f"n_blocks_{n}": n_blocks[n] for n in names}}
        if lvl == "group":
            per = []
            for n in names:
                b = directions[n].get("blocks", pd.DataFrame())
                b = b if not len(b) or unit == "all" else b[b["group"] == unit]
                per.append(pd.Series(b["delta"].to_numpy(dtype=float), index=list(zip(b["group"], b["block"])))
                           if len(b) else pd.Series(dtype=float))
            union = sorted(set().union(*(s.index for s in per)))
            row["n_blocks"] = len(union)
            if len(union) >= 3:
                arr = np.array([s.reindex(union).to_numpy(dtype=float) for s in per])      # directions x blocks
                idx = np.random.default_rng(boot_seed).integers(0, len(union), size=(n_boot, len(union)))
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)       # a draw one direction is absent from
                    means = np.nanmean(np.nanmean(arr[:, idx], axis=2), axis=0)
                means = means[~np.isnan(means)]
                if len(means):
                    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
                    row["ci_low"], row["ci_high"] = float(lo), float(hi)
        rows.append(row)
    cols = ["level", "unit", "delta_block_mean", "ci_low", "ci_high", "n_blocks", "n_directions",
            *[f"delta_{n}" for n in names], *[f"n_blocks_{n}" for n in names]]
    return pd.DataFrame(rows, columns=cols)


def replicate_halves(tw: pd.DataFrame) -> tuple[set, set, set]:
    """``(filter, read, every)``: the tuner seeds of the online runs of ``tw`` in ascending order, those at
    positions 0, 2, 4, ... and those at positions 1, 3, 5, ...; ``every`` is all of them. The split is by
    position, not by value, and never looks at a reading."""
    online = tw[~tw["arm"].isin(list(C.FIXED_ARMS))] if len(tw) else tw
    seeds = sorted({seed_key(s) for s in online["seed"]} - {None}) if len(online) else []
    return set(seeds[0::2]), set(seeds[1::2]), set(seeds)


def half_windows(tw: pd.DataFrame, keep: set, every: set) -> pd.DataFrame:
    """``tw`` restricted to the replicates of ``keep``: a row stays when its seed is in ``keep``, or is no
    replicate seed at all (a fixed run made once has no seed, or a model seed: it stands beside every
    replicate and so belongs to both halves)."""
    seed = tw["seed"].map(seed_key)
    return tw[seed.isin(list(keep)) | ~seed.isin(list(every))]


def headroom_cells(tw: pd.DataFrame, metric: str, gap: float, ceiling: float, arms,
                   anchor: tuple[str, str] = ("confstream", "frozen_prefix")) -> pd.DataFrame:
    """Per (algo, fold) that ``anchor[0]`` reads (``HEADROOM_COLS``): whether a mechanism contrast has room
    to show there.

    ``gap`` of the cell is ``anchor[0] - anchor[1]`` on their common tail windows, the mean over its
    replicates (``paired_contrast``); ``top_value`` the highest tail mean among ``arms`` (each arm's mean
    over its replicates of its mean over its own tail windows) and ``top_arm`` the arm that has it. A cell
    is ``eligible`` when its gap is above ``gap`` and no arm is above ``ceiling``; ``reason`` says why it is
    not. The mechanism contrasts add up to the anchor's gap, so a cell filtered and read on the same
    replicates is selected on what it reports: see ``replicate_halves``."""
    a, b = anchor
    pairs = paired_contrast(tw, a, b, metric)
    cells = (pairs.dropna(subset=["delta"]).groupby(["algo", "fold"], sort=True)["delta"].mean()
             if len(pairs) else pd.Series(dtype=float))
    means: dict[tuple, dict[str, float]] = {}
    for arm in arms:
        aw = arm_windows(tw, arm, metric)
        if aw.empty:
            continue
        # one key per replicate as text: a missing model seed is None, which a groupby key would drop
        aw = aw.assign(_replicate=[f"{r}|{m}" for r, m in zip(aw["replicate"], aw["model_seed"])])
        per_rep = aw.groupby(["algo", "fold", "_replicate"], sort=True)["value"].mean()
        for (algo, fold), v in per_rep.groupby(level=["algo", "fold"]).mean().items():
            means.setdefault((algo, fold), {})[arm] = float(v)
    rows = []
    for key in sorted(k for k, m in means.items() if a in m):
        algo, fold = key
        group, block = _group_block(fold)
        top_arm = max(sorted(means[key]), key=lambda arm: means[key][arm])
        top = means[key][top_arm]
        value = float(cells[key]) if key in cells.index else math.nan
        if b not in means[key] or math.isnan(value):
            reason = f"no reading of {b}" if b not in means[key] else f"no window {a} and {b} both read"
        elif value <= gap + _EPS:
            reason = f"gap {value:.3f} not above {gap:g}"
        elif top > ceiling + _EPS:
            reason = f"{top_arm} at {top:.3f} above {ceiling:g}"
        else:
            reason = "ok"
        rows.append({"algo": algo, "fold": fold, "group": group, "block": block, "gap": value, "top_arm": top_arm,
                     "top_value": top, "eligible": reason == "ok", "reason": reason})
    return pd.DataFrame(rows, columns=HEADROOM_COLS)


# --- scores on the scale of a source block ------------------------------------------------------

SCALE_COLS = ["group", "block", "n_algorithms", "algorithms", "q_best", "q_random", "denominator", "status"]
#: The smallest best-minus-uniform distance a block is put on its own scale with, by default (a placeholder:
#: ``followup equivalence`` and ``selection --lobo`` take it as a flag, the declared analysis states its own).
MIN_DENOMINATOR = 0.02


def block_scales(cells: pd.DataFrame, min_denominator: float = 0.0) -> pd.DataFrame:
    """The scale a score is normalised on within each source block (``SCALE_COLS``).

    ``cells``: ``algo, fold, value``, one row per (algorithm, stream) of ONE arm, the reference regime.
    Within a block an algorithm's score is its mean over the streams of the block it has a reading on;
    ``q_best`` is the best algorithm's, ``q_random`` the mean over the algorithms (what a uniform pick among
    them is expected to score) and ``denominator`` their difference. ``algorithms`` names them, sorted and
    ``;``-joined. A normalised score is ``(q - q_random) / denominator``: 1 for the block's best algorithm, 0
    for a uniform pick, negative below it. ``status`` is ``ok`` or says why the block has no scale: fewer
    than two algorithms, no spread among them, or a spread below ``min_denominator`` (the algorithms differ
    too little there for a ratio to mean anything). The scaling-sensitivity twins are left out."""
    c = cells.dropna(subset=["value"])
    c = c[~c["fold"].isin(C.TWIN_FOLDS)]
    rows = []
    if len(c):
        c = c.assign(block=c["fold"].map(C.source_block), group=c["fold"].map(C.stream_group))
        per = c.groupby(["group", "block", "algo"], sort=True)["value"].mean().reset_index()
        for (group, block), g in per.groupby(["group", "block"], sort=True):
            best, rand = float(g["value"].max()), float(g["value"].mean())
            den = best - rand
            if len(g) < 2:
                status = "fewer than two algorithms"
            elif den <= _EPS:
                status = "no spread among the algorithms"
            elif den < min_denominator - _EPS:
                status = f"denominator {den:.4g} below {min_denominator:g}"
            else:
                status = "ok"
            rows.append({"group": group, "block": block, "n_algorithms": int(len(g)),
                         "algorithms": ";".join(sorted(g["algo"])), "q_best": best, "q_random": rand,
                         "denominator": den, "status": status})
    return pd.DataFrame(rows, columns=SCALE_COLS)


def normalised(values: pd.DataFrame, scales: pd.DataFrame, value: str = "value",
               difference: bool = False) -> pd.DataFrame:
    """``values`` (rows with ``fold`` and ``value``) on the scale of their source block (``block_scales``):
    ``(v - q_random) / denominator``, or ``v / denominator`` when ``value`` holds a difference of two scores
    of one block (``difference``: the offset cancels). The rows of a block without a usable scale, and of the
    scaling-sensitivity twins, are dropped; ``values`` itself is not changed."""
    ok = scales[scales["status"] == "ok"].set_index("block")
    v = values[~values["fold"].isin(C.TWIN_FOLDS)]
    if not len(ok) or not len(v):
        return v.iloc[0:0].copy()
    block = v["fold"].map(C.source_block)
    keep = block.isin(ok.index)
    out, block = v[keep].copy(), block[keep]
    offset = 0.0 if difference else block.map(ok["q_random"]).to_numpy(dtype=float)
    out[value] = (out[value].to_numpy(dtype=float) - offset) / block.map(ok["denominator"]).to_numpy(dtype=float)
    return out


# --- coverage ----------------------------------------------------------------------------------

def _dict(v) -> dict:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            d = json.loads(v)
            return d if isinstance(d, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


#: The sequential partition's reasons for having no silhouette (``window.SILHOUETTE_REASONS`` but ``valid``).
UNDEFINED_REASONS: tuple[str, ...] = ("insufficient_points", "single_label", "one_label_per_point")
#: The caps a member can be shed by (``confstream.apply_feasibility``'s ``feasible_reason``), errors aside.
CAPS: tuple[str, ...] = ("memory", "micro_clusters", "runtime")

COVERAGE_COLS = [
    "arm", "n_jobs_expected", "n_jobs_on_file", "n_skipped", "n_ok", "n_error", "n_timeout", "n_oom", "n_missing",
    # member-windows of the ok runs: every member scored on every window
    "n_member_windows", "n_member_windows_partition_read",
    # partition validity, read from the silhouette's reason whatever the caps did; denominator: the
    # member-windows whose member ran (``n_member_windows_partition_read``)
    "share_partition_undefined", *[f"share_partition_{r}" for r in UNDEFINED_REASONS],
    # feasibility rejection by a cap, whatever the partition; denominator: ``n_member_windows``
    "share_infeasible", *[f"share_infeasible_{c}" for c in CAPS],
    "n_valid_partition_infeasible", "n_undefined_partition_infeasible",
    # the model raised; denominator: ``n_member_windows``
    "share_member_error",
    # scored at the floor for any reason (cap, undefined partition, error, unread signal): what the selection saw
    "share_floor_score",
    "share_member_windows_sentinel", "share_member_windows_fallback", "n_member_windows_snapshot",
    "n_member_windows_stability", "n_member_windows_diag_error",
    # the lagged incumbent's windows: its partition (denominator: those with an incumbent that ran) and its caps
    "n_lag_windows", "n_lag_windows_partition_read", "share_lag_partition_undefined", "share_lag_infeasible",
    "n_births", "n_births_ok", "n_member_evaluations", "n_member_evaluations_ok",
    "n_tail_windows_ari", "n_tail_windows_nmi",
]


def _add(store: dict, counts: dict) -> None:
    for k, v in counts.items():
        store[k] = store.get(k, 0) + int(v)


def coverage(runs: pd.DataFrame, tw: pd.DataFrame | None = None, expected: dict[str, int] | None = None) -> pd.DataFrame:
    """Per arm (``COVERAGE_COLS``): runnable jobs expected (``expected``: arm -> count, e.g. a campaign
    inventory's runnable jobs; else the jobs on file), the ``skipped`` rows on file apart, and their
    latest statuses. Then, over the member-windows of the ok runs, three readings kept apart because a
    member can fail more than one way at once:

    - **partition validity** from ``member_silhouette_reason_counts`` (each member-window's sequential
      partition, read before any cap): the share with no silhouette, per reason, over the member-windows
      whose member ran. A partition shed by a cap still counts here as what it was;
    - **feasibility rejection** from ``member_reason_feasibility_counts``: the share shed by each cap over
      every member-window, and how many of those had a valid or an undefined partition;
    - **member errors** over every member-window.

    ``share_floor_score`` is the share whose selection score is the floor for any of these reasons or an
    unread signal (``member_status_counts``). A run written before these counts existed leaves the shares
    that need them undefined, never derived from the score status. Also: sentinel and fallback predictions,
    snapshot and stability readings, failed diagnostics; the lagged incumbent's partition and caps; births
    and evaluations; tail windows with an ARI and an NMI reading. A job that failed adds to its status
    column only."""
    rows = []
    arms = sorted(set(runs["arm"]) | set(expected or {})) if len(runs) or expected else []
    for arm in arms:
        sub = runs[runs["arm"] == arm] if len(runs) else runs
        st = sub["status"].value_counts().to_dict() if len(sub) else {}
        ok = sub[sub["status"] == "ok"] if len(sub) else sub
        n_skipped = int(st.get("skipped", 0))
        runnable = int(len(sub)) - n_skipped
        n_exp = (expected or {}).get(arm, runnable)
        status, reasons, joint, lag_status, lag_reasons = {}, {}, {}, {}, {}
        have_reasons = have_joint = bool(len(ok))
        for r in ok.to_dict("records"):
            _add(status, _dict(r.get("member_status_counts")))
            _add(lag_status, _dict(r.get("lag_score_status_counts")))
            _add(lag_reasons, _dict(r.get("lag_silhouette_reason_counts")))
            if not isinstance(r.get("member_silhouette_reason_counts"), dict):
                have_reasons = False
            _add(reasons, _dict(r.get("member_silhouette_reason_counts")))
            if not isinstance(r.get("member_reason_feasibility_counts"), dict):
                have_joint = False
            _add(joint, _dict(r.get("member_reason_feasibility_counts")))
        n_mw = sum(status.values())
        n_read = sum(v for k, v in reasons.items() if k != "none")

        def share(num, den, known=True):
            return (num / den) if known and den else np.nan

        def total(col):
            return int(pd.to_numeric(ok[col], errors="coerce").fillna(0).sum()) if col in ok else 0

        def joint_count(pred):
            return sum(v for k, v in joint.items() if pred(*k.split("|", 1)))

        undefined = {r: reasons.get(r, 0) for r in UNDEFINED_REASONS}
        n_joint = sum(joint.values())
        lag_read = sum(v for k, v in lag_reasons.items() if k != "none")
        n_lag = sum(lag_status.values())
        tsub = tw[tw["arm"] == arm] if tw is not None and len(tw) else None
        rows.append({
            "arm": arm, "n_jobs_expected": n_exp, "n_jobs_on_file": runnable, "n_skipped": n_skipped,
            "n_ok": int(st.get("ok", 0)),
            "n_error": int(st.get("error", 0)), "n_timeout": int(st.get("timeout", 0)), "n_oom": int(st.get("oom", 0)),
            "n_missing": max(0, n_exp - runnable),
            "n_member_windows": n_mw, "n_member_windows_partition_read": n_read if have_reasons else np.nan,
            "share_partition_undefined": share(sum(undefined.values()), n_read, have_reasons),
            **{f"share_partition_{r}": share(undefined[r], n_read, have_reasons) for r in UNDEFINED_REASONS},
            "share_infeasible": share(joint_count(lambda _, f: f in CAPS), n_joint, have_joint),
            **{f"share_infeasible_{c}": share(joint_count(lambda _, f, c=c: f == c), n_joint, have_joint) for c in CAPS},
            "n_valid_partition_infeasible": joint_count(lambda r, f: r == "valid" and f in CAPS) if have_joint else np.nan,
            "n_undefined_partition_infeasible": (joint_count(lambda r, f: r in UNDEFINED_REASONS and f in CAPS)
                                                 if have_joint else np.nan),
            "share_member_error": share(status.get("member_error", 0), n_mw),
            "share_floor_score": share(sum(v for k, v in status.items() if k != "valid"), n_mw),
            "share_member_windows_sentinel": share(total("n_member_windows_sentinel"), n_mw),
            "share_member_windows_fallback": share(total("n_member_windows_fallback"), n_mw),
            "n_member_windows_snapshot": total("n_member_windows_snapshot"),
            "n_member_windows_stability": total("n_member_windows_stability"),
            "n_member_windows_diag_error": total("n_member_windows_diag_error"),
            "n_lag_windows": n_lag, "n_lag_windows_partition_read": lag_read,
            "share_lag_partition_undefined": share(sum(v for k, v in lag_reasons.items() if k in UNDEFINED_REASONS),
                                                   lag_read),
            "share_lag_infeasible": share(sum(v for k, v in lag_status.items() if k.startswith("infeasible_")),
                                          sum(v for k, v in lag_status.items() if k != "none")),
            "n_births": total("n_births"), "n_births_ok": total("n_births_ok"),
            "n_member_evaluations": total("n_member_evaluations"),
            "n_member_evaluations_ok": total("n_member_evaluations_ok"),
            "n_tail_windows_ari": int(tsub["lag_ari_win"].notna().sum()) if tsub is not None and "lag_ari_win" in tsub else 0,
            "n_tail_windows_nmi": int(tsub["lag_nmi_win"].notna().sum()) if tsub is not None and "lag_nmi_win" in tsub else 0,
        })
    return pd.DataFrame(rows).reindex(columns=COVERAGE_COLS)
