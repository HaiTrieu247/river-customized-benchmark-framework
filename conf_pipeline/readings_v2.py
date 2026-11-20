"""Readings of the v2 campaigns that answer the review's open points (spec 2026-11-12, section 12).

    python -m conf_pipeline.readings_v2 replay    --out-dir conf_pipeline/out/full_v2
    python -m conf_pipeline.readings_v2 scaling   --rolling .../full_v2 --prefix .../full_v2_prefix
    python -m conf_pipeline.readings_v2 criterion --silhouette .../full_v2 --signals .../signals_v2
    python -m conf_pipeline.readings_v2 factors   --out-dir conf_pipeline/out/e8_factorial
    python -m conf_pipeline.readings_v2 budgets   --dirs ec20_10=.../e3_mechanism_v2 ec15_7=... --out DIR
    python -m conf_pipeline.readings_v2 freeze    --online .../e3_mechanism_v2 --dirs 10=.../freeze_v2_k10 \
        20=.../e3_mechanism_v2 40=... 60=... --out DIR

Each writes CSV tables and a short markdown under ``<out-dir>/report/readings_v2/<name>/`` and reads only
``runs.jsonl``, ``windows.jsonl`` and the member and shadow logs. The functions take data frames, so the
tests state each rule on a table small enough to check by hand.

- ``replay`` (point 7): the online arm, the label replay and the static reference on ONE window set per
  (algorithm, stream, seed): the tail windows on which all three have a reading. The replay picks, on window
  t, the member with the best ARI on t-1 among those with a reading on both windows (ties: smallest id); with
  the shadow log its pool also holds the members the tuner had removed.
- ``scaling`` (point 4): each real source read without scaling (the ``*_raw`` twin), with the first window's
  statistics held fixed (the prefix campaign) and with the rolling scaler (the main run).
- ``criterion`` (point 4): the selection criterion is chosen on the other source blocks and read on the one
  held out, so no criterion is chosen with the ARI of the stream it is read on.
- ``factors`` (point 8): the mean of online minus frozen-prefix at each level of each design factor, with a
  percentile interval over the realisations, and the stationary controls beside them.
- ``freeze``: online minus the frozen arm at several freeze points, the protocol's among them, on each
  point's own region, on one region after the latest freeze, and by windows since the freeze; a sensitivity
  of the frozen regime, never a way to choose its freeze. Each frozen run must share the online run's
  predictions through its freeze (``prefix``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import _common as C
from . import inference as I

METRIC = "lag_ari_win_tail_mean"
ONLINE, FROZEN, DEFAULT, REFERENCE = "confstream", "frozen_prefix", "default", "oracle_static"
KEY = ["algo", "fold", "seed"]


# --- loading ----------------------------------------------------------------------------------------

def _frame(path: Path) -> pd.DataFrame:
    return pd.DataFrame(list(C.read_jsonl(path))) if Path(path).exists() else pd.DataFrame()


def ok_runs(out_dir: Path) -> pd.DataFrame:
    """The latest ok row of every run of ``out_dir`` (protocol algorithms, twins included)."""
    r = _frame(Path(out_dir) / "runs.jsonl")
    if r.empty:
        return r
    r = r[r.get("kind", "run") == "run"] if "kind" in r else r
    r = r.drop_duplicates(["algo", "fold", "arm", "seed", "model_seed", "config_id"], keep="last")
    return r[r["status"] == "ok"].reset_index(drop=True)


def cell_means(runs: pd.DataFrame, metric: str = METRIC) -> pd.DataFrame:
    """Per (algo, fold, arm): the mean of ``metric`` over the runs that have it."""
    if runs.empty:
        return pd.DataFrame(columns=["algo", "fold", "arm", "value", "n_runs"])
    g = runs.dropna(subset=[metric]).groupby(["algo", "fold", "arm"])[metric]
    return pd.DataFrame({"value": g.mean(), "n_runs": g.size()}).reset_index()


def _member_logs(out_dir: Path, sub: str, arm: str) -> pd.DataFrame:
    d = Path(out_dir) / sub
    rows = [r for p in sorted(d.glob(f"*__{arm}.jsonl")) for r in C.read_jsonl(p)] if d.is_dir() else []
    cols = ["algo", "fold", "seed", "member_id", "window", "ari_win"]
    return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)


# --- replay on a common window set (point 7) ----------------------------------------------------------

def replay_readings(members: pd.DataFrame) -> pd.DataFrame:
    """Per (algo, fold, seed, window t): the ARI on t of the member with the best ARI on t-1, among the members
    with a reading on both (ties: the smallest id). ``members``: ``algo, fold, seed, member_id, window, ari_win``."""
    cols = [*KEY, "window", "replay"]
    m = members.dropna(subset=["ari_win"])
    if m.empty:
        return pd.DataFrame(columns=cols)
    prev = m.assign(window=m["window"] + 1).rename(columns={"ari_win": "prev"})
    both = m.merge(prev[[*KEY, "member_id", "window", "prev"]], on=[*KEY, "member_id", "window"])
    both = both.sort_values([*KEY, "window", "prev", "member_id"], ascending=[True] * 4 + [False, True])
    pick = both.groupby([*KEY, "window"], sort=False).head(1)
    return pick.rename(columns={"ari_win": "replay"})[cols].reset_index(drop=True)


def replay_table(windows: pd.DataFrame, members: pd.DataFrame, shadow: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (algo, fold, seed): online, replay and reference means over the tail windows all three read, the two
    terms of the identity, and the windows left out. ``windows``: ``algo, fold, seed, arm, window, tail,
    lag_ari_win`` for the online arm and the reference (a reference run once is read beside every seed)."""
    w = windows[windows["tail"]]
    on = w[w["arm"] == ONLINE][[*KEY, "window", "lag_ari_win"]].rename(columns={"lag_ari_win": "online"})
    ref = w[w["arm"] == REFERENCE]
    paired = ref.dropna(subset=["seed"]).groupby([*KEY, "window"])["lag_ari_win"].mean().rename("reference")
    fixed = ref[ref["seed"].isna()].groupby(["algo", "fold", "window"])["lag_ari_win"].mean().rename("reference_fixed")
    t = on.merge(paired.reset_index(), on=[*KEY, "window"], how="left")
    t = t.merge(fixed.reset_index(), on=["algo", "fold", "window"], how="left")
    t["reference"] = t["reference"].fillna(t["reference_fixed"])
    t = t.merge(replay_readings(members), on=[*KEY, "window"], how="left")
    if shadow is not None and not shadow.empty:
        pool = pd.concat([members, shadow], ignore_index=True)
        t = t.merge(replay_readings(pool).rename(columns={"replay": "replay_shadow"}), on=[*KEY, "window"], how="left")
    need = ["online", "replay", "reference"]
    rows = []
    for key, g in t.groupby(KEY, dropna=False, sort=True):
        common = g.dropna(subset=need)
        row = dict(zip(KEY, key), n_tail=len(g), n_common=len(common),
                   **{f"n_without_{c}": int(g[c].isna().sum()) for c in need})
        if len(common):
            m = common[need].mean()
            row.update(online=m["online"], replay=m["replay"], reference=m["reference"],
                       selection_gap=m["replay"] - m["online"], reference_residual=m["reference"] - m["replay"])
            if "replay_shadow" in common:
                sh = common.dropna(subset=["replay_shadow"])
                row.update(n_common_shadow=len(sh),
                           shadow_gain=(sh["replay_shadow"] - sh["replay"]).mean() if len(sh) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def by_group(cells: pd.DataFrame, values: list[str]) -> pd.DataFrame:
    """Mean over (algo, fold) cells per stream group, seeds averaged first; the sensitivity twins left out."""
    c = cells[~cells["fold"].isin(C.TWIN_FOLDS)]
    if c.empty:
        return pd.DataFrame(columns=["group", "n_cells", *values])
    per = c.groupby(["algo", "fold"])[values].mean().reset_index()
    per["group"] = per["fold"].map(C.stream_group)
    out = per.groupby("group")[values].mean()
    out.insert(0, "n_cells", per.groupby("group").size())
    return out.reset_index()


def cmd_replay(out_dir: Path) -> dict[str, pd.DataFrame]:
    runs, win = ok_runs(out_dir), _frame(Path(out_dir) / "windows.jsonl")
    win = win[(win["kind"] == "window") & win["arm"].isin([ONLINE, REFERENCE])].copy()
    tail_from = runs.dropna(subset=["tail_from"]).groupby(["algo", "fold", "arm"])["tail_from"].first()
    win = win.merge(tail_from.reset_index(), on=["algo", "fold", "arm"], how="left")
    win["tail"] = win["window"] >= win["tail_from"]
    cells = replay_table(win, _member_logs(out_dir, "members", ONLINE), _member_logs(out_dir, "shadow", ONLINE))
    vals = [v for v in ("online", "replay", "reference", "selection_gap", "reference_residual", "shadow_gain")
            if v in cells]
    return {"cells": cells, "groups": by_group(cells.dropna(subset=["online"]), vals) if "online" in cells else cells}


# --- three scalings of the real sources (point 4) ------------------------------------------------------

def scaling_table(rolling: pd.DataFrame, prefix: pd.DataFrame) -> pd.DataFrame:
    """Per (algo, source stream, arm): the reading without scaling (the ``*_raw`` twin of the main run), with the
    first window's statistics (the prefix campaign) and with the rolling scaler (the main run)."""
    r = cell_means(rolling)
    raw = r[r["fold"].isin(C.UNSCALED_TWIN_FOLDS)].assign(fold=lambda d: d["fold"].map(C.twin_base))
    base = r[r["fold"].isin(set(raw["fold"]))]
    p = cell_means(prefix)
    key = ["algo", "fold", "arm"]
    t = (raw[[*key, "value"]].rename(columns={"value": "none"})
         .merge(p[[*key, "value"]].rename(columns={"value": "prefix"}), on=key, how="outer")
         .merge(base[[*key, "value"]].rename(columns={"value": "rolling"}), on=key, how="outer"))
    return t.sort_values(key).reset_index(drop=True)


def scaling_contrasts(table: pd.DataFrame, pairs=((ONLINE, DEFAULT), (ONLINE, FROZEN), (ONLINE, "scaled_default"))) -> pd.DataFrame:
    """Per contrast and scaling: the mean over the (algo, stream) cells that read both arms under all three."""
    rows = []
    for a, b in pairs:
        wide = table[table["arm"].isin([a, b])].pivot_table(index=["algo", "fold"], columns="arm",
                                                            values=["none", "prefix", "rolling"])
        wide = wide.dropna()
        row = {"contrast": f"{a} - {b}", "n_cells": len(wide)}
        for s in ("none", "prefix", "rolling"):
            row[s] = float((wide[(s, a)] - wide[(s, b)]).mean()) if len(wide) and (s, a) in wide and (s, b) in wide else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --- the criterion chosen leaving a source block out (point 4) -----------------------------------------

def criterion_choice(cells: pd.DataFrame) -> pd.DataFrame:
    """``cells``: ``algo, fold, arm, value`` on the real streams, one arm per criterion. Per held-out source
    block: the criterion with the best mean over the other blocks (each block weighted once, a block's value the
    mean of its cells; ties: the first in name order), its value on the held-out block, the silhouette's
    (``confstream``) and the difference."""
    c = cells[~cells["fold"].isin(C.TWIN_FOLDS)].copy()
    c["block"] = c["fold"].map(C.source_block)
    block = c.groupby(["block", "arm"])["value"].mean().unstack("arm")
    block = block.dropna(axis=1)                                   # a criterion needs a reading on every block
    rows = []
    for held in block.index:
        train = block.drop(index=held).mean().sort_index()
        if len(block) < 2 or train.isna().all():
            continue                                               # one block alone: nothing to choose on
        chosen = train.idxmax()
        rows.append({"held_out": held, "chosen": chosen, "training_mean": float(train[chosen]),
                     "chosen_value": float(block.loc[held, chosen]),
                     "silhouette_value": float(block.loc[held, ONLINE]) if ONLINE in block else np.nan,
                     "delta": float(block.loc[held, chosen] - block.loc[held, ONLINE]) if ONLINE in block else np.nan})
    return pd.DataFrame(rows)


# --- the factorial design (point 8) --------------------------------------------------------------------

FACTORS = ("type", "mechanism", "difficulty", "timing")


def design_of(fold: str) -> dict | None:
    """The factor levels of a factorial stream ``fd_<type>_<mechanism>_<difficulty>_<timing>``; None for another."""
    parts = fold.split("_")
    return dict(zip(FACTORS, parts[1:])) if parts[0] == "fd" and len(parts) == 5 else None


def paired_gain(runs: pd.DataFrame, a: str = ONLINE, b: str = FROZEN, metric: str = METRIC) -> pd.DataFrame:
    """Per (algo, fold, seed): ``a`` minus ``b`` on the runs both arms have (a seed is a realisation)."""
    w = runs[runs["arm"].isin([a, b])].pivot_table(index=KEY, columns="arm", values=metric).dropna()
    return (w[a] - w[b]).rename("gain").reset_index() if len(w) else pd.DataFrame(columns=[*KEY, "gain"])


def interval(per_seed: pd.Series, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the mean of ``per_seed`` (one value per realisation), realisations redrawn."""
    v = per_seed.to_numpy(dtype=float)
    if len(v) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def factor_effects(gain: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Per factor and level: the mean gain over the factorial streams at that level (algorithms and streams
    averaged within a realisation first), with the interval over realisations and the standard error of that
    mean over the realisations (``se``; NaN with one)."""
    g = gain.assign(design=gain["fold"].map(design_of)).dropna(subset=["design"])
    rows = []
    for f in FACTORS:
        lv = g.assign(level=g["design"].map(lambda d: d[f]))
        for level, sub in lv.groupby("level"):
            per_seed = sub.groupby("seed")["gain"].mean()
            lo, hi = interval(per_seed, n_boot)
            rows.append({"factor": f, "level": level, "gain": float(per_seed.mean()), "low": lo, "high": hi,
                         "se": I.paired_se(per_seed.tolist()), "n_realisations": int(len(per_seed)), "n_streams": int(sub["fold"].nunique())})
    return pd.DataFrame(rows)


def stationary_controls(runs: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """On the streams that never change: online minus frozen-prefix (a loss is the cost of tuning on), with its
    interval over realisations, the standard error of that mean over the realisations (``se``; NaN with one),
    and the online arm's mean number of incumbent switches."""
    s = runs[runs["fold"].str.contains("stationary")]
    gain = paired_gain(s)
    rows = []
    for fold, sub in gain.groupby("fold"):
        per_seed = sub.groupby("seed")["gain"].mean()
        lo, hi = interval(per_seed, n_boot)
        on = s[(s["fold"] == fold) & (s["arm"] == ONLINE)]
        rows.append({"fold": fold, "gain": float(per_seed.mean()), "low": lo, "high": hi,
                     "se": I.paired_se(per_seed.tolist()), "n_realisations": int(len(per_seed)),
                     "online_switches_mean": float(on["n_switches"].mean()) if "n_switches" in on else np.nan})
    return pd.DataFrame(rows)


# --- the freeze point of the frozen regime (sensitivity) ------------------------------------------------

WINDOW_COLS = [*KEY, "window", "lag_ari_win", "lag_pred_sha"]
#: Windows after the freeze, in blocks: the first a decision taken after the freeze can reach is k + 2.
AFTER_FREEZE_BLOCKS: tuple[tuple[int, int | None], ...] = ((2, 10), (11, 20), (21, 40), (41, None))


def arm_windows(out_dir: Path, arm: str) -> pd.DataFrame:
    """``WINDOW_COLS`` of every window row of ``arm`` in ``out_dir`` (read line by line: the file is large)."""
    rows = [{c: r.get(c) for c in WINDOW_COLS} for r in C.read_jsonl(Path(out_dir) / "windows.jsonl")
            if r.get("kind") == "window" and r.get("arm") == arm]
    w = pd.DataFrame(rows, columns=WINDOW_COLS)
    return w.drop_duplicates([*KEY, "window"], keep="last").reset_index(drop=True)


def _block(d: int) -> str | None:
    for lo, hi in AFTER_FREEZE_BLOCKS:
        if d >= lo and (hi is None or d <= hi):
            return f"{lo}-{hi}" if hi is not None else f"{lo}+"
    return None


def _groups_of(cells: pd.DataFrame, value: str, by: list[str], n_boot: int = 2000) -> pd.DataFrame:
    """Per ``by`` + stream group: streams and algorithms averaged within a seed (a realisation on a synthetic
    stream), then the mean over seeds with the interval that redraws them and the standard error of that mean
    over the realisations (``se``; NaN with one)."""
    c = cells.assign(group=cells["fold"].map(C.stream_group))
    rows = []
    for key, g in c.groupby([*by, "group"], sort=True):
        per_seed = g.groupby("seed")[value].mean()
        lo, hi = interval(per_seed, n_boot)
        rows.append({**dict(zip([*by, "group"], key)), value: float(per_seed.mean()), "low": lo, "high": hi,
                     "se": I.paired_se(per_seed.tolist()), "n_seeds": int(len(per_seed)), "n_cells": int(g[["algo", "fold"]].drop_duplicates().shape[0])})
    return pd.DataFrame(rows, columns=[*by, "group", value, "low", "high", "se", "n_seeds", "n_cells"])


def freeze_tables(online: pd.DataFrame, frozen: dict[int, pd.DataFrame], min_tail: int = 10,
                  n_boot: int = 2000) -> dict[str, pd.DataFrame]:
    """The online arm against the frozen arm at each freeze point ``k`` (``frozen``: k -> its window rows).

    A frozen run follows the online one through window k + 1 (the lagged reading scores window k + 1 with the
    model named after k under both regimes), so ``prefix`` counts the windows up to k + 1 whose predictions
    differ (``lag_pred_sha``): any is a run that parted early. ``cells``: per (k, algo, fold, seed), online,
    frozen and their difference averaged over the windows from ``tail_start(k)`` on that both read; a cell
    with fewer than ``min_tail`` such windows is left out and counted in ``own``'s ``n_short``. ``own`` reads
    each k on its own region, ``common`` every k on one region after the latest freeze (the cells every k
    has), ``since_freeze`` the difference by windows after the freeze (``AFTER_FREEZE_BLOCKS``)."""
    on = online[WINDOW_COLS].rename(columns={"lag_ari_win": "online", "lag_pred_sha": "sha_online"})
    cells, prefix, since, short = [], [], [], {}
    paired: dict[int, pd.DataFrame] = {}
    for k, fr in sorted(frozen.items()):
        m = on.merge(fr[WINDOW_COLS].rename(columns={"lag_ari_win": "frozen", "lag_pred_sha": "sha_frozen"}),
                     on=[*KEY, "window"])
        pre = m[m["window"] <= k + 1]
        both = pre.dropna(subset=["sha_online", "sha_frozen"])
        prefix.append({"k": k, "n_windows": int(len(pre)), "n_compared": int(len(both)),
                       "n_differ": int((both["sha_online"] != both["sha_frozen"]).sum())})
        tail = m[(m["window"] >= C.tail_start(k))].dropna(subset=["online", "frozen"])
        tail = tail.assign(gap=tail["online"] - tail["frozen"])
        n = tail.groupby(KEY).size()
        keep = n[n >= min_tail].index
        short[k] = int(m[m["window"] >= C.tail_start(k)][KEY].drop_duplicates().shape[0] - len(keep))
        tail = tail.set_index(KEY).loc[keep].reset_index() if len(keep) else tail.iloc[0:0]
        paired[k] = tail
        g = tail.groupby(KEY)
        cells.append(pd.DataFrame({"online": g["online"].mean(), "frozen": g["frozen"].mean(),
                                   "gap": g["gap"].mean(), "n_tail": g.size()}).reset_index().assign(k=k))
        blk = tail.assign(after_freeze=(tail["window"] - k).map(_block)).dropna(subset=["after_freeze"])
        since.append(blk.groupby([*KEY, "after_freeze"])["gap"].mean().reset_index().assign(k=k))
    cells = pd.concat(cells, ignore_index=True) if cells else pd.DataFrame(columns=["k", *KEY, "gap"])
    cells = cells[["k", *KEY, "online", "frozen", "gap", "n_tail"]]
    own = _groups_of(cells, "gap", ["k"], n_boot)
    own["n_short"] = own["k"].map(short)
    since = pd.concat(since, ignore_index=True) if since else pd.DataFrame(columns=["k", *KEY, "after_freeze", "gap"])
    since = _groups_of(since, "gap", ["k", "after_freeze"], n_boot)
    order = {(f"{lo}-{hi}" if hi is not None else f"{lo}+"): i for i, (lo, hi) in enumerate(AFTER_FREEZE_BLOCKS)}
    since = (since.assign(_o=since["after_freeze"].map(order)).sort_values(["k", "group", "_o"])
             .drop(columns="_o").reset_index(drop=True))
    start =C.tail_start(max(frozen)) if frozen else 0
    every = None
    for t in paired.values():
        ks = set(map(tuple, t.loc[t["window"] >= start, KEY].drop_duplicates().itertuples(index=False)))
        every = ks if every is None else every & ks
    common = []
    for k, t in paired.items():
        t = t[t["window"] >= start]
        t = t[[tuple(r) in (every or set()) for r in t[KEY].itertuples(index=False)]]
        g = t.groupby(KEY)
        common.append(pd.DataFrame({"gap": g["gap"].mean(), "n_windows": g.size()}).reset_index().assign(k=k))
    common = pd.concat(common, ignore_index=True) if common else pd.DataFrame(columns=["k", *KEY, "gap", "n_windows"])
    com = _groups_of(common, "gap", ["k"], n_boot)
    if len(common):
        com = com.merge(common.assign(group=common["fold"].map(C.stream_group))
                        .groupby(["k", "group"])["n_windows"].median().reset_index(), on=["k", "group"])
    com["from_window"] = start
    return {"cells": cells, "own": own, "common": com, "since_freeze": since, "prefix": pd.DataFrame(prefix)}


def frozen_at(out_dir: Path, k: int) -> pd.DataFrame:
    """The frozen arm's window rows of ``out_dir``, refused unless every frozen run there froze after ``k``."""
    runs = ok_runs(out_dir)
    runs = runs[runs["arm"] == FROZEN] if not runs.empty else runs
    seen = set(runs["freeze_after_window"].dropna().astype(int)) if "freeze_after_window" in runs else set()
    if seen != {k}:
        raise SystemExit(f"{out_dir}: the frozen runs froze after {sorted(seen) or 'no window'}, not {k}")
    return arm_windows(out_dir, FROZEN)


# --- quality against cost under the ensemble budgets (point 10) ----------------------------------------

BUDGET_ARMS = (ONLINE, FROZEN, "frozen_prefix_matched")


def latest_runs(out_dir: Path) -> pd.DataFrame:
    """The latest attempt of every run of ``out_dir``, whatever its status (a failed run still cost its time)."""
    r = _frame(Path(out_dir) / "runs.jsonl")
    if r.empty:
        return r
    r = r[r["kind"] == "run"] if "kind" in r else r
    return r.drop_duplicates(["algo", "fold", "arm", "seed", "model_seed", "config_id"], keep="last").reset_index(drop=True)


def budget_table(budgets: dict[str, pd.DataFrame], metric: str = METRIC) -> pd.DataFrame:
    """``budgets``: budget name -> its runs (``latest_runs``; rows without ``status`` read as ok). Per (budget,
    arm, stream group): the tail ARI over the (algo, fold, seed) runs that are ok under EVERY budget with that
    arm (seeds averaged within an (algo, fold) cell, then cells), so a run failing under one budget does not move
    another's point; the process hours of all the arm's runs in the group, failed ones included (``wall_s``),
    in total and per run; the runs and the failed ones. The twins and the implementation variants are left
    out; a budget with no run, and a group an arm has no run in, have no row."""
    cols = ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total", "hours_per_run", "n_runs",
            "n_failed", "n_cells"]
    frames = {}
    for name, runs in budgets.items():
        if runs.empty or "arm" not in runs:
            continue
        r = runs[runs["arm"].isin(BUDGET_ARMS) & ~runs["fold"].isin(C.TWIN_FOLDS)
                 & ~runs["algo"].isin(list(C.IMPL_VARIANTS))].copy()
        if r.empty:
            continue
        r["ok"] = r["status"].eq("ok") if "status" in r else True
        r["ok"] &= r[metric].notna()
        r["group"] = r["fold"].map(C.stream_group)
        frames[name] = r
    common = {}
    for arm in BUDGET_ARMS:
        sets = [set(map(tuple, f.loc[f["ok"] & (f["arm"] == arm), KEY].astype(str).values))
                for f in frames.values() if (f["arm"] == arm).any()]
        common[arm] = set.intersection(*sets) if sets else set()
    rows = []
    for name, r in sorted(frames.items()):
        for (arm, group), g in r.groupby(["arm", "group"], sort=True):
            keep = g["ok"] & pd.Series([k in common[arm] for k in map(tuple, g[KEY].astype(str).values)],
                                       index=g.index)
            cells = g[keep].groupby(["algo", "fold"])[metric].mean()
            hours = pd.to_numeric(g["wall_s"], errors="coerce").fillna(0.0).sum() / 3600.0
            rows.append({"budget": name, "e_size": int(g["e_size"].iloc[0]), "e_test": int(g["e_test"].iloc[0]),
                         "arm": arm, "group": group, "ari": float(cells.mean()) if len(cells) else np.nan,
                         "hours_total": float(hours), "hours_per_run": float(hours / len(g)), "n_runs": int(len(g)),
                         "n_failed": int((~g["ok"]).sum()), "n_cells": int(len(cells))})
    return pd.DataFrame(rows, columns=cols)


def budget_figure(table: pd.DataFrame, out: Path) -> list[Path]:
    """One figure per stream group: tail ARI against process hours, a line per arm through its budgets."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for group, g in table.dropna(subset=["ari"]).groupby("group", sort=True):
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for arm, a in g.groupby("arm", sort=True):
            a = a.sort_values("hours_total")
            ax.plot(a["hours_total"], a["ari"], marker="o", label=arm)
            for _, row in a.iterrows():
                ax.annotate(f"E{row['e_size']}C{row['e_test']}", (row["hours_total"], row["ari"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("process hours"), ax.set_ylabel("tail ARI"), ax.set_title(f"{group} streams")
        ax.legend(fontsize=7)
        fig.tight_layout()
        path = Path(out) / f"quality_cost_{group}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


# --- CLI ----------------------------------------------------------------------------------------------

def _markdown(df: pd.DataFrame) -> str:
    """A pipe table of ``df`` (floats to four decimals); pandas' own needs a package the repo does not require."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.4f}"
        return "" if v is None else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join(" --- " for _ in df.columns) + "|"
    return "\n".join([head, rule, *("| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False))])


def _save(out_dir: Path, name: str, tables: dict[str, pd.DataFrame], notes: list[str]) -> Path:
    rep = Path(out_dir) / C.REPORT_DIR.name / "readings_v2" / name
    rep.mkdir(parents=True, exist_ok=True)
    md = [f"# {name}", "", *notes, ""]
    for key, df in tables.items():
        df.to_csv(rep / f"{key}.csv", index=False)
        md += [f"## {key}", "", _markdown(df) if len(df) else "(no rows)", ""]
    (rep / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m conf_pipeline.readings_v2", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("replay").add_argument("--out-dir", type=Path, required=True)
    sp = sub.add_parser("scaling")
    sp.add_argument("--rolling", type=Path, required=True)
    sp.add_argument("--prefix", type=Path, required=True)
    sp = sub.add_parser("criterion")
    sp.add_argument("--silhouette", type=Path, required=True)
    sp.add_argument("--signals", type=Path, required=True)
    sub.add_parser("factors").add_argument("--out-dir", type=Path, required=True)
    sp = sub.add_parser("budgets")
    sp.add_argument("--dirs", nargs="+", required=True, metavar="NAME=DIR", help="one out dir per budget")
    sp.add_argument("--out", type=Path, required=True, help="where the table and figures go")
    sp = sub.add_parser("freeze")
    sp.add_argument("--online", type=Path, required=True, help="the out dir whose online arm every point pairs with")
    sp.add_argument("--dirs", nargs="+", required=True, metavar="K=DIR", help="the frozen arm frozen after window K")
    sp.add_argument("--out", type=Path, required=True, help="where the tables go")
    sp.add_argument("--min-tail", type=int, default=10, help="windows a cell needs after its freeze")
    a = ap.parse_args(argv)
    if a.command == "replay":
        rep = _save(a.out_dir, "replay", cmd_replay(a.out_dir), [
            "Online, label replay and static reference over the tail windows all three read, per (algo, fold, seed).",
            "`selection_gap` = replay - online; `reference_residual` = reference - replay; `shadow_gain` = the "
            "replay with the removed members in its pool minus the replay without."])
    elif a.command == "scaling":
        table = scaling_table(ok_runs(a.rolling), ok_runs(a.prefix))
        rep = _save(a.rolling, "scaling", {"cells": table, "contrasts": scaling_contrasts(table)}, [
            "Each real source without scaling (`*_raw`), with the first window's statistics held fixed, and with "
            "the rolling scaler; contrasts over the cells read all three ways."])
    elif a.command == "criterion":
        sil = cell_means(ok_runs(a.silhouette))
        sil = sil[sil["arm"] == ONLINE]
        cells = pd.concat([sil, cell_means(ok_runs(a.signals))], ignore_index=True)
        cells = cells[cells["fold"].map(lambda f: C.stream_group(f) == "real")]
        rep = _save(a.signals, "criterion", {"choice": criterion_choice(cells)}, [
            "The criterion chosen on the other source blocks, read on the block held out; `delta` is against the "
            "silhouette."])
    elif a.command == "budgets":
        dirs = dict(d.split("=", 1) for d in a.dirs)
        table = budget_table({name: latest_runs(Path(d)) for name, d in dirs.items()})
        rep = a.out / C.REPORT_DIR.name / "readings_v2" / "budgets"
        rep.mkdir(parents=True, exist_ok=True)
        _save(a.out, "budgets", {"quality_cost": table}, [
            "Tail ARI against process hours under each ensemble budget (E members, C challengers), per arm and "
            "stream group; the figures are `quality_cost_<group>.png` beside this file."])
        budget_figure(table, rep)
    elif a.command == "freeze":
        frozen = {int(k): frozen_at(Path(d), int(k)) for k, d in (x.split("=", 1) for x in a.dirs)}
        rep = _save(a.out, "freeze", freeze_tables(arm_windows(a.online, ONLINE), frozen, a.min_tail), [
            "Online minus the frozen arm frozen after window k, the protocol's k = 20 among them; read as a "
            "sensitivity of the frozen regime, not to choose its freeze. `own`: from window k + 2 on; `common`: "
            "every k on the windows after the latest freeze, on the cells every k has; `since_freeze`: by windows "
            "after the freeze; `prefix`: windows up to k + 1 where the frozen run's predictions differ from the "
            "online run's (expected 0). Intervals redraw the seeds (the realisations on a synthetic stream)."])
    else:
        runs = ok_runs(a.out_dir)
        rep = _save(a.out_dir, "factors", {"effects": factor_effects(paired_gain(runs)),
                                           "stationary": stationary_controls(runs)}, [
            "Online minus frozen-prefix at each level of each design factor, and on the stationary controls; "
            "intervals redraw the realisations."])
    read = {"replay": lambda: [a.out_dir], "factors": lambda: [a.out_dir],
            "scaling": lambda: [a.rolling, a.prefix], "criterion": lambda: [a.silhouette, a.signals],
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs],
            "freeze": lambda: [a.online, *[d.split("=", 1)[1] for d in a.dirs]]}[a.command]()
    C.relabel_reports([rep], *read)
    print(rep)


if __name__ == "__main__":
    main()
