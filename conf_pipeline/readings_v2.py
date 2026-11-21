"""Readings of the v2 campaigns that answer the review's open points (spec 2026-11-12, section 12).

    python -m conf_pipeline.readings_v2 replay    --out-dir conf_pipeline/out/full_v2
    python -m conf_pipeline.readings_v2 scaling   --rolling .../full_v2 --prefix .../full_v2_prefix
    python -m conf_pipeline.readings_v2 criterion --silhouette .../full_v2 --signals .../signals_v2
    python -m conf_pipeline.readings_v2 factors   --out-dir conf_pipeline/out/e8_factorial
    python -m conf_pipeline.readings_v2 budgets   --dirs ec20_10=.../e3_mechanism_v2 ec15_7=... --out DIR
    python -m conf_pipeline.readings_v2 freeze    --online .../e3_mechanism_v2 --dirs 10=.../freeze_v2_k10 \
        20=.../e3_mechanism_v2 40=... 60=... --out DIR
    python -m conf_pipeline.readings_v2 variant   --base .../full_v2 --variant .../fidelity_v2_birch_global5 \
        --differs-in pins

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
  percentile interval over the realisations, and beside it the same gain on each stationary control and on each
  same-identity variant, stream by stream.
- ``freeze``: online minus the frozen arm at several freeze points, the protocol's among them, on each
  point's own region, on one region after the latest freeze, and by windows since the freeze; a sensitivity
  of the frozen regime, never a way to choose its freeze. Each frozen run must share the online run's
  predictions through its freeze (``prefix``).
- ``variant``: the runs of a dir that reran part of another with one setting changed, beside the runs of that
  other dir with the same algorithm, stream, arm and seeds.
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


def is_stationary_control(fold: str) -> bool:
    """Whether ``stationary_controls`` reads ``fold``: a stream that never changes, by its name."""
    return "stationary" in fold


def same_identity_design(fold: str) -> str | None:
    """The design a same-identity variant (``param_drift.E8_SAME_ID_SCENARIOS``: the design's points, its label
    identities kept) is a variant of (``_common._VARIANT_OF``); None for another stream. Imported lazily, as
    ``_common._e8_folds`` does."""
    from benchmark.datasets.synthetic.param_drift import E8_SAME_ID_SCENARIOS

    return C._VARIANT_OF[fold] if fold in E8_SAME_ID_SCENARIOS else None


def _stream_gains(s: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Per stream of the runs ``s``: online minus frozen-prefix, with its interval over realisations, the standard
    error of that mean over the realisations (``se``; NaN with one), and the online arm's mean number of incumbent
    switches. ``stationary_controls`` and ``same_identity_variants`` read their streams with it."""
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


def stationary_controls(runs: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """On the streams that never change (``is_stationary_control``): online minus frozen-prefix (a loss is the cost
    of tuning on) per stream, as ``_stream_gains`` reads it."""
    return _stream_gains(runs[runs["fold"].map(is_stationary_control).astype(bool)], n_boot)


def same_identity_variants(runs: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """On each same-identity variant (``same_identity_design``): online minus frozen-prefix, as ``_stream_gains``
    reads it, with the design it is a variant of (``variant_of``) beside the stream. The design is not read here:
    a variant is read on its own."""
    t = _stream_gains(runs[runs["fold"].map(same_identity_design).notna()], n_boot)
    if len(t):
        t.insert(1, "variant_of", t["fold"].map(same_identity_design))
    return t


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


def machine_of(out_dir: Path) -> dict:
    """Where the runs of ``out_dir`` ran: ``cpu_model``, its distinct CPU models sorted and joined by "; ", and
    ``workers``, its distinct worker counts ascending and joined by a comma; several of either mean runs made on
    more than one machine or worker count. They are read from ``environment.jsonl`` when the dir has it: one
    record per run or sweep command that had jobs (``_common.record_environment``), with its ``cpu_model`` and
    the ``--workers`` of its ``argv``. A run record (``command`` ``conf_pipeline.run``) without the flag ran with
    ``run``'s default; a sweep record's ``argv`` is the command that invoked the sweep, so without the flag its
    count is not known. That file wins because the campaign manifest's ``hardware`` is rewritten by
    every launch and its history records no hardware: the manifest names the latest launch's machine only. Only
    without the file are they read from the manifest: its ``hardware`` and the ``workers`` of the launches that
    ran jobs (a launch ran jobs when it finished with more of its inventory's jobs holding a row than the launch
    that finished before it, or when it did not record its end: it may have run jobs before it stopped). A value
    that a record or a counted launch does not give makes it None; a dir with neither file gives None for both."""
    env = Path(out_dir) / C.ENVIRONMENT_JSONL.name
    if env.exists():
        from . import run as R

        flag = argparse.ArgumentParser(add_help=False)     # abbreviations allowed, as run's own parser allows them
        flag.add_argument("--workers", type=int)
        alone = R.build_parser().get_default("workers")
        records = list(C.read_jsonl(env))
        cpus, counts = {r.get("cpu_model") for r in records}, set()
        for r in records:
            n = flag.parse_known_args([str(a) for a in r.get("argv") or []])[0].workers
            counts.add(alone if n is None and r.get("command") == "conf_pipeline.run" else n)
    else:
        from . import campaign as K

        m = K.load_manifest(out_dir)
        if m is None:
            return {"workers": None, "cpu_model": None}
        cpus, counts, done = {(m.get("hardware") or {}).get("cpu_model")}, set(), 0
        for launch in m.get("history") or []:
            if "status" in launch:
                n = sum(v for arm in launch["status"].values() for status, v in arm.items() if status != "not run")
                if n <= done:
                    continue                               # it found nothing left to run
                done = n
            counts.add(None if launch.get("workers") is None else int(launch["workers"]))

    def joined(values: set, sep: str) -> str | None:
        return None if not values or None in values else sep.join(map(str, sorted(values)))

    return {"workers": joined(counts, ","), "cpu_model": joined(cpus, "; ")}


def _comparable(machine: dict | None, reference: dict | None) -> bool | None:
    """Whether the hours of a budget run on ``machine`` can be set on one axis with those of one run on
    ``reference`` (both ``machine_of``): True when each holds one CPU model and one worker count and the two pairs
    are equal. False when ``machine`` holds several of either (its runs are comparable with nothing), when
    ``reference`` does and ``machine`` is known, or when a value known on both sides differs. None otherwise: a
    machine or a reference that is not known is never read as comparable."""
    keys = ("cpu_model", "workers")
    mixed = lambda m: "; " in str(m.get("cpu_model") or "") or "," in str(m.get("workers") or "")  # noqa: E731
    known = lambda m: bool(m) and any(m.get(k) is not None for k in keys)  # noqa: E731
    if known(machine) and mixed(machine):
        return False
    if not known(machine) or not known(reference):
        return None
    if mixed(reference):
        return False
    same = [None if machine.get(k) is None or reference.get(k) is None else machine[k] == reference[k] for k in keys]
    return False if False in same else True if all(same) else None


def budget_table(budgets: dict[str, pd.DataFrame], metric: str = METRIC,
                 machines: dict[str, dict] | None = None) -> pd.DataFrame:
    """``budgets``: budget name -> its runs (``latest_runs``; rows without ``status`` read as ok). Per (budget,
    arm, stream group): the tail ARI over the (algo, fold, seed) runs that are ok under EVERY budget with that
    arm (seeds averaged within an (algo, fold) cell, then cells), so a run failing under one budget does not move
    another's point; the elapsed hours of all the arm's runs in the group, failed ones included (``wall_s``, the
    wall time inside each job process), in total and per run; the runs and the failed ones. The twins and the
    implementation variants are left out; a budget with no run, and a group an arm has no run in, have no row.
    ``machines`` (budget name -> ``machine_of`` its dir) gives each row its budget's ``workers`` and
    ``cpu_model``, and ``comparable``: whether its hours can be set on one axis with those of the protocol's own
    budget (the one budget of the table with ``_common.E_SIZE`` members and ``E_TEST`` challengers), as
    ``_comparable`` reads the two machines; with no such budget or more than one, None on every row but those of a
    budget whose runs were made on more than one machine or worker count (False). Without ``machines`` the three
    are None."""
    cols = ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total", "hours_per_run", "n_runs",
            "n_failed", "n_cells", "workers", "cpu_model", "comparable"]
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
    machines = machines or {}
    protocol = {r["budget"] for r in rows if (r["e_size"], r["e_test"]) == (C.E_SIZE, C.E_TEST)}
    reference = machines.get(protocol.pop()) if len(protocol) == 1 else None
    for r in rows:
        m = machines.get(r["budget"]) or {}
        r.update(workers=m.get("workers"), cpu_model=m.get("cpu_model"), comparable=_comparable(m, reference))
    return pd.DataFrame(rows, columns=cols)


def machine_note(table: pd.DataFrame) -> str:
    """The paragraph of the ``budgets`` reading on its cost axis: what the hours are, when the hours of two
    budgets can be set on one axis, and which budgets of ``table`` (``budget_table``) are not comparable with the
    protocol's own or not known to be."""
    ref = f"the protocol's own budget ({C.E_SIZE} members, {C.E_TEST} challengers)"
    protocol = sorted(set(table.loc[(table["e_size"] == C.E_SIZE) & (table["e_test"] == C.E_TEST), "budget"]))
    per = table.drop_duplicates("budget").set_index("budget")["comparable"]
    off = [b for b, v in per.items() if not pd.isna(v) and not v]
    unknown = [b for b, v in per.items() if pd.isna(v)]
    first = []
    if len(protocol) != 1:
        held = "not in this table" if not protocol else f"held by more than one budget ({', '.join(protocol)})"
        first, unknown = [f"No budget is marked comparable with {ref}: it is {held}."], []   # says it for all
    elif not off and not unknown:
        first = [f"Every budget ran on the machine of {ref}, with the same number of workers."]
    last = [*first, *([f"Not comparable with {ref}: {', '.join(off)}."] if off else []),
            *([f"Not known (no machine recorded for the budget or for the protocol's own): {', '.join(unknown)}."]
              if unknown else [])]
    return ("The hours are the elapsed wall time inside the job processes (`wall_s`), summed over the runs, failed "
            "runs included. They depend on the machine and on how many workers shared it: the hours of two budgets "
            "can be set on one axis only when both ran on one kind of machine (`cpu_model`) with the same number of "
            "workers (`workers`), as the dir's `environment.jsonl` records them (its campaign manifest without one). "
            "The same worker count is not the same load: which arms shared the pool with the budget's is not checked "
            "(in the run plan the protocol's own budget is read from the dir of the mechanism campaign, which runs "
            "other arms beside the budget's). "
            "A budget whose runs were made on more than one machine or worker count is listed as not comparable. "
            + " ".join(last))


def budget_marks(comparable: list) -> tuple[list[int], list[int]]:
    """How the quality-cost figure draws the budgets of one arm, given in the order of their hours (``comparable``
    of each, as ``budget_table`` gives it): the positions drawn with a filled marker and joined, in that order, by
    the arm's line (the budgets comparable with the protocol's own) and those drawn with a hollow marker and joined
    to nothing (not comparable, or not known: their hours cannot be read on the line's axis)."""
    solid = [i for i, v in enumerate(comparable) if not pd.isna(v) and bool(v)]
    return solid, [i for i in range(len(comparable)) if i not in solid]


#: What a hollow marker of the quality-cost figure says.
HOLLOW_NOTE = (f"hollow: not run on the machine and worker count of E{C.E_SIZE}C{C.E_TEST}, or not known; "
               "joined by no line")


def quality_cost_figure(g: pd.DataFrame, group: str):
    """The quality-cost figure of one stream group (``g``: its rows of ``budget_table``): tail ARI against elapsed
    hours; per arm, a line through the budgets comparable with the protocol's own (``budget_marks``) and a hollow
    marker, on no line, for each other budget, with ``HOLLOW_NOTE`` under the axes when there is one. Every budget
    is drawn. A table made without ``machines`` knows no machine, so all its budgets are hollow and no cost curve is
    drawn: the points are there to read, but none is set on one hours axis with another."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.4))
    any_hollow = False
    for arm, a in g.groupby("arm", sort=True):
        a = a.sort_values("hours_total").reset_index(drop=True)
        solid, hollow = budget_marks(a["comparable"].tolist())
        # the legend shows the arm as a line only when it has one
        (line,) = ax.plot(a.loc[solid, "hours_total"], a.loc[solid, "ari"], marker="o", label=arm if solid else None)
        ax.plot(a.loc[hollow, "hours_total"], a.loc[hollow, "ari"], linestyle="none", marker="o",
                markerfacecolor="none", color=line.get_color(), label=None if solid else arm)
        any_hollow |= bool(hollow)
        for _, row in a.iterrows():
            ax.annotate(f"E{row['e_size']}C{row['e_test']}", (row["hours_total"], row["ari"]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("elapsed hours"), ax.set_ylabel("tail ARI"), ax.set_title(f"{group} streams")
    ax.legend(fontsize=7)
    if any_hollow:
        fig.text(0.5, 0.01, HOLLOW_NOTE, ha="center", va="bottom", fontsize=6)
    fig.tight_layout(rect=(0, 0.04 if any_hollow else 0, 1, 1))
    return fig


def budget_figure(table: pd.DataFrame, out: Path) -> list[Path]:
    """One figure per stream group (``quality_cost_figure``): tail ARI against elapsed hours, a line per arm through
    the budgets comparable with the protocol's own, a hollow marker for each other budget."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for group, g in table.dropna(subset=["ari"]).groupby("group", sort=True):
        fig = quality_cost_figure(g, group)
        path = Path(out) / f"quality_cost_{group}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


# --- CLI ----------------------------------------------------------------------------------------------

# --- a variant dir beside its base dir ---------------------------------------------------------------------

#: What identifies a run in both dirs of a variant reading.
VARIANT_KEY = ["algo", "fold", "arm", "seed", "model_seed"]
#: The run-row fields that must be the same in a variant run and its base run, the one named by
#: ``--differs-in`` left out: what the run reads and how it is tuned and scored. Logging switches (shadow
#: members, the snapshot evaluation, member logs) are not in it: they change no reading.
VARIANT_PROTOCOL = ("h", "n_samples", "n_samples_cap", "e_size", "e_test", "freeze_after_window", "stream_scaling",
                    "scaling_window", "seed_policy", "score_partition", "tie_break", "selection_signal", "p_reset",
                    "half_life_frac", "lam", "runtime_factor", "max_memory_mb", "max_micro_clusters", "data_seed",
                    "stream_sha256", "pins")
VARIANT_PAIR_COLS = [*VARIANT_KEY, "base", "variant", "delta", "base_setting", "variant_setting", "status"]
VARIANT_CELL_COLS = ["algo", "fold", "arm", "group", "block", "base", "variant", "delta", "n_pairs", "se"]
VARIANT_GROUP_COLS = ["arm", "group", "n_blocks", "n_cells", "base", "variant", "delta", "t_low", "t_high",
                      "n_blocks_above_0", "n_blocks_below_0"]
VARIANT_SUMMARY_COLS = ["differs_in", "base_settings", "variant_settings", "n_pairs", "n_ok", "n_same_setting",
                        "n_protocol_differs", "n_no_reading", "n_base_only", "n_variant_only"]


def _setting(v) -> str:
    """A run-row value as text that compares across two frames: a missing value as ``None``, a whole number
    the same whether a frame holds it as an int or a float, a dict whatever the order of its keys."""
    import json

    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True, default=str)
    if v is None or pd.isna(v):
        return "None"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        return str(int(v)) if float(v).is_integer() else repr(float(v))
    return str(v)


def run_rows(out_dir: Path) -> pd.DataFrame:
    """Every run row of ``out_dir``, whatever its status: the runs the dir attempted."""
    r = _frame(Path(out_dir) / "runs.jsonl")
    return r[r["kind"] == "run"].reset_index(drop=True) if len(r) and "kind" in r else r


def _variant_base(base: pd.DataFrame, variant: pd.DataFrame, attempted: pd.DataFrame | None = None) -> pd.DataFrame:
    """The base runs a variant dir can pair with: those of the (algo, arm) and of the streams it ran.
    ``attempted`` (``run_rows`` of the variant dir) widens "ran" to every run the dir attempted, so that a
    stream or an arm it lost to failures still counts among the base runs left without a pair."""
    variant = attempted if attempted is not None and len(attempted) else variant
    if base.empty or variant.empty:
        return base.iloc[0:0]
    ran, folds = set(zip(variant["algo"], variant["arm"])), set(variant["fold"])
    keep = np.array([k in ran for k in zip(base["algo"], base["arm"])]) & base["fold"].isin(folds).to_numpy()
    return base[keep]


def variant_pairs(base: pd.DataFrame, variant: pd.DataFrame, differs_in: str, metric: str = METRIC) -> pd.DataFrame:
    """One row per run that the variant dir and the base dir both hold (``VARIANT_KEY``), restricted to the
    (algo, arm) the variant dir ran: the two readings of ``metric``, ``delta`` = variant - base, the value of
    ``differs_in`` on each side and a ``status``: ``ok``; ``same setting`` when the two runs do not differ in
    ``differs_in`` (the pair says nothing about it); or the protocol fields the two runs disagree on
    (``VARIANT_PROTOCOL`` without ``differs_in``), which makes the pair unreadable; or ``no reading`` when a
    run of an otherwise ok pair has no value of ``metric``. Only ``ok`` pairs are aggregated. A run only one
    dir holds is counted by ``variant_tables``' ``summary``."""
    if base.empty or variant.empty:
        return pd.DataFrame(columns=VARIANT_PAIR_COLS)
    base = _variant_base(base, variant)
    fields = [f for f in VARIANT_PROTOCOL if f != differs_in]
    key = lambda r: tuple(_setting(r.get(k)) for k in VARIANT_KEY)  # noqa: E731
    b = {key(r): r for r in base.to_dict("records")}
    rows = []
    for r in variant.to_dict("records"):
        o = b.get(key(r))
        if o is None:
            continue
        bad = [f for f in fields if _setting(r.get(f)) != _setting(o.get(f))]
        s_base, s_var = _setting(o.get(differs_in)), _setting(r.get(differs_in))
        status = (f"protocol differs: {', '.join(bad)}" if bad else "same setting" if s_base == s_var else "ok")
        vb, vv = pd.to_numeric(o.get(metric), errors="coerce"), pd.to_numeric(r.get(metric), errors="coerce")
        if status == "ok" and (pd.isna(vb) or pd.isna(vv)):
            status = "no reading"
        rows.append({**{k: r.get(k) for k in VARIANT_KEY}, "base": vb, "variant": vv, "delta": vv - vb,
                     "base_setting": s_base, "variant_setting": s_var, "status": status})
    return pd.DataFrame(rows, columns=VARIANT_PAIR_COLS)


def variant_tables(base: pd.DataFrame, variant: pd.DataFrame, differs_in: str, metric: str = METRIC,
                   attempted: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """``variant_pairs`` and its levels: ``cells`` (per (algo, fold, arm): the means over the ok pairs, their
    number and the standard error of the mean difference over them), ``groups`` (per arm and stream group: a
    source block's cells averaged first, then the blocks; a Student interval over the blocks, descriptive) and
    ``summary`` (the settings on each side, the pairs by status, the runs only one dir holds). ``n_base_only``
    counts the base's ok runs, among the (algo, arm) and the streams the variant dir ran or, with ``attempted``
    (``run_rows`` of the variant dir), attempted, that have no ok run of the variant dir beside them: a stream
    the variant dir lost to failures shows there, one it never started does not."""
    pairs = variant_pairs(base, variant, differs_in, metric)
    ok = pairs[(pairs["status"] == "ok") & pairs["delta"].notna()]
    cells = []
    for (algo, fold, arm), g in ok.groupby(["algo", "fold", "arm"], sort=True):
        cells.append({"algo": algo, "fold": fold, "arm": arm, "group": C.stream_group(fold), "block": C.source_block(fold),
                      "base": float(g["base"].mean()), "variant": float(g["variant"].mean()),
                      "delta": float(g["delta"].mean()), "n_pairs": int(len(g)), "se": I.paired_se(g["delta"].tolist())})
    cells = pd.DataFrame(cells, columns=VARIANT_CELL_COLS)
    groups = []
    for arm, ca in cells.groupby("arm", sort=True):
        blocks = ca.groupby(["group", "block"], sort=True)[["base", "variant", "delta"]].mean().reset_index()
        for group in [*C.STREAM_GROUPS, "all"]:
            bs = blocks if group == "all" else blocks[blocks["group"] == group]
            if bs.empty:
                continue
            _, low, high = I.t_interval(bs["delta"].tolist())
            groups.append({"arm": arm, "group": group, "n_blocks": int(len(bs)),
                           "n_cells": int(len(ca if group == "all" else ca[ca["group"] == group])),
                           "base": float(bs["base"].mean()), "variant": float(bs["variant"].mean()),
                           "delta": float(bs["delta"].mean()), "t_low": low, "t_high": high,
                           "n_blocks_above_0": int((bs["delta"] > 0).sum()), "n_blocks_below_0": int((bs["delta"] < 0).sum())})
    held = lambda df: {tuple(_setting(r.get(k)) for k in VARIANT_KEY) for r in df.to_dict("records")}  # noqa: E731
    kb, kv = held(_variant_base(base, variant, attempted)), held(variant)
    summary = pd.DataFrame([{
        "differs_in": differs_in,
        "base_settings": "; ".join(sorted(set(pairs["base_setting"]))), "variant_settings": "; ".join(sorted(set(pairs["variant_setting"]))),
        "n_pairs": int(len(pairs)), "n_ok": int((pairs["status"] == "ok").sum()),
        "n_same_setting": int((pairs["status"] == "same setting").sum()),
        "n_protocol_differs": int(pairs["status"].str.startswith("protocol differs").sum()) if len(pairs) else 0,
        "n_no_reading": int((pairs["status"] == "no reading").sum()),
        "n_base_only": len(kb - kv), "n_variant_only": len(kv - kb)}], columns=VARIANT_SUMMARY_COLS)
    return {"groups": pd.DataFrame(groups, columns=VARIANT_GROUP_COLS), "cells": cells, "pairs": pairs, "summary": summary}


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
    sp = sub.add_parser("variant")
    sp.add_argument("--base", type=Path, required=True, help="the out dir the variant is read beside")
    sp.add_argument("--variant", type=Path, required=True, help="the out dir that ran the other setting")
    sp.add_argument("--differs-in", required=True, help="the run-row field the two dirs differ in (pins, lam, ...)")
    sp.add_argument("--metric", default=METRIC, help="the run-row reading that is compared")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1 when no pair is ok or a pair differs in another protocol field")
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
        table = budget_table({name: latest_runs(Path(d)) for name, d in dirs.items()},
                             machines={name: machine_of(Path(d)) for name, d in dirs.items()})
        rep = a.out / C.REPORT_DIR.name / "readings_v2" / "budgets"
        rep.mkdir(parents=True, exist_ok=True)
        _save(a.out, "budgets", {"quality_cost": table}, [
            "Tail ARI against elapsed hours under each ensemble budget (E members, C challengers), per arm and "
            "stream group; the figures are `quality_cost_<group>.png` beside this file and draw every budget: a "
            "budget not comparable with the protocol's own, or not known to be, with a hollow marker and on no "
            "line.", "", machine_note(table)])
        budget_figure(table, rep)
    elif a.command == "freeze":
        frozen = {int(k): frozen_at(Path(d), int(k)) for k, d in (x.split("=", 1) for x in a.dirs)}
        rep = _save(a.out, "freeze", freeze_tables(arm_windows(a.online, ONLINE), frozen, a.min_tail), [
            "Online minus the frozen arm frozen after window k, the protocol's k = 20 among them; read as a "
            "sensitivity of the frozen regime, not to choose its freeze. `own`: from window k + 2 on; `common`: "
            "every k on the windows after the latest freeze, on the cells every k has; `since_freeze`: by windows "
            "after the freeze; `prefix`: windows up to k + 1 where the frozen run's predictions differ from the "
            "online run's (expected 0). Intervals redraw the seeds (the realisations on a synthetic stream)."])
    elif a.command == "variant":
        for d in (a.base, a.variant):               # before anything is written: a mistyped dir makes no report
            if not (Path(d) / "runs.jsonl").exists():
                raise SystemExit(f"{d} has no runs.jsonl: there is nothing to pair")
        base, variant = ok_runs(a.base), ok_runs(a.variant)
        for d, runs in ((a.base, base), (a.variant, variant)):
            if a.metric not in runs:
                raise SystemExit(f"--metric {a.metric}: no ok run of {d} carries it")
        tables = variant_tables(base, variant, a.differs_in, a.metric, attempted=run_rows(a.variant))
        # a reading other than the default one goes to a folder of its own: the plan's tables stay as they are
        rep = _save(a.variant, "variant" if a.metric == METRIC else f"variant_{a.metric}", tables, [
            f"The runs of this dir beside the runs of `{a.base}` with the same algorithm, stream, arm and seeds; "
            f"`delta` = this dir minus the base, on `{a.metric}`. The two dirs are meant to differ in "
            f"`{a.differs_in}` alone: a pair whose runs do not differ in it, or that differ in another protocol "
            "field, is listed in `pairs` with its status and is in no mean.",
            "`cells`: per (algorithm, stream, arm), over the ok pairs; `groups`: a source block's cells averaged "
            "first, then the blocks, with a Student interval over the blocks. Descriptive: no test is declared on "
            "this reading.",
            "`summary` counts the pairs by status and the runs only one dir holds. `n_no_reading`: pairs of which "
            "one run has no value of the reading. `n_base_only`: ok runs of the base, on the streams this dir "
            "attempted, with no ok run of this dir beside them (a failed job, a stream lost to failures); a stream "
            "this dir never started is not seen."])
        s = tables["summary"].iloc[0]
        if a.strict and (s["n_ok"] == 0 or s["n_protocol_differs"] > 0):
            C.relabel_reports([rep], a.base, a.variant)
            raise SystemExit(f"{rep}: {int(s['n_ok'])} ok pairs, {int(s['n_protocol_differs'])} pairs that differ in "
                             f"another protocol field, {int(s['n_no_reading'])} without a reading (see pairs.csv)")
    else:
        runs = ok_runs(a.out_dir)
        # the implementation variants are left out, as every reading of the paper leaves them out (run_table)
        left = sorted(set(runs["algo"]) & set(C.IMPL_VARIANTS)) if len(runs) else []
        runs = runs[~runs["algo"].isin(list(C.IMPL_VARIANTS))] if len(runs) else runs
        rep = _save(a.out_dir, "factors", {"effects": factor_effects(paired_gain(runs)),
                                           "stationary": stationary_controls(runs),
                                           "same_identity": same_identity_variants(runs)}, [
            "Online minus frozen-prefix: `effects` at each level of each design factor, over the factorial streams; "
            "`stationary` on each stationary control; `same_identity` on each same-identity variant "
            "(`param_drift.E8_SAME_ID_SCENARIOS`), beside the design it is a variant of (`variant_of`). A "
            "same-identity variant is read on its own, never beside its design, which e8_factorial does not run. "
            "Intervals redraw the realisations."
            + (f" The three tables leave out the implementation variants {', '.join(f'`{v}`' for v in left)} "
               "(`_common.IMPL_VARIANTS`): each is read against the River class it re-implements, never beside the "
               "protocol algorithms." if left else "")])
    read = {"replay": lambda: [a.out_dir], "factors": lambda: [a.out_dir],
            "scaling": lambda: [a.rolling, a.prefix], "criterion": lambda: [a.silhouette, a.signals],
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs], "variant": lambda: [a.base, a.variant],
            "freeze": lambda: [a.online, *[d.split("=", 1)[1] for d in a.dirs]]}[a.command]()
    C.relabel_reports([rep], *read)
    print(rep)


if __name__ == "__main__":
    main()
