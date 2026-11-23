"""Readings of the v2 campaigns that answer the review's open points (spec 2026-11-12, section 12).

    python -m conf_pipeline.readings_v2 replay    --out-dir conf_pipeline/out/full_v2
    python -m conf_pipeline.readings_v2 scaling   --rolling .../full_v2 --prefix .../full_v2_prefix
    python -m conf_pipeline.readings_v2 criterion --silhouette .../full_v2 --signals .../signals_v2
    python -m conf_pipeline.readings_v2 factors   --out-dir conf_pipeline/out/e8_factorial
    python -m conf_pipeline.readings_v2 budgets   --dirs ec20_10=.../e3_mechanism_v2 ec15_7=... --out DIR \
        [--reference ec20_10] [--margin M] [--strict]
    python -m conf_pipeline.readings_v2 freeze    --online .../e3_mechanism_v2 --dirs 10=.../freeze_v2_k10 \
        20=.../e3_mechanism_v2 40=... 60=... --out DIR
    python -m conf_pipeline.readings_v2 variant   --base .../full_v2 --variant .../fidelity_v2_birch_global5 \
        --differs-in pins
    python -m conf_pipeline.readings_v2 same-identity --variants .../e8_factorial --designs .../e3_mechanism_v2
    python -m conf_pipeline.readings_v2 inheritance --dir .../inherit [--base .../fresh] [--strict]
    python -m conf_pipeline.readings_v2 diversity --out-dir conf_pipeline/out/e3_mechanism_v2 [--strict]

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
- ``same-identity``: each same-identity variant of one dir beside its design's runs in another, with the same
  algorithm, arm and seeds, and whether the two runs made the same predictions; a sensitivity reading of the
  labelling, outside the declared families.
- ``diversity``: per run of a dir, from its member log, how many distinct configurations its active set holds and
  how many admitted challengers bring a configuration the set did not hold, on the evaluation windows.
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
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
    """Per (algo, fold, seed): ``a`` minus ``b`` on the runs both arms have (a seed is a realisation); no row when
    ``runs`` holds only one of the two arms."""
    w = runs[runs["arm"].isin([a, b])].pivot_table(index=KEY, columns="arm", values=metric).dropna()
    return ((w[a] - w[b]).rename("gain").reset_index() if len(w) and a in w and b in w
            else pd.DataFrame(columns=[*KEY, "gain"]))


def interval(per_seed: pd.Series, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the mean of ``per_seed`` (one value per realisation), realisations redrawn."""
    v = per_seed.to_numpy(dtype=float)
    if len(v) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


#: The columns of ``factor_effects`` and of ``_stream_gains``, which a table without a row keeps.
EFFECT_COLS = ["factor", "level", "gain", "low", "high", "se", "n_realisations", "n_streams"]
STREAM_GAIN_COLS = ["fold", "gain", "low", "high", "se", "n_realisations", "online_switches_mean"]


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
    return pd.DataFrame(rows, columns=EFFECT_COLS)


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
    return pd.DataFrame(rows, columns=STREAM_GAIN_COLS)


def stationary_controls(runs: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """On the streams that never change (``is_stationary_control``): online minus frozen-prefix (a loss is the cost
    of tuning on) per stream, as ``_stream_gains`` reads it."""
    return _stream_gains(runs[runs["fold"].map(is_stationary_control).astype(bool)], n_boot)


def same_identity_variants(runs: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """On each same-identity variant (``same_identity_design``): online minus frozen-prefix, as ``_stream_gains``
    reads it, with the design it is a variant of (``variant_of``) beside the stream. The design is not read here:
    a variant is read on its own (``same_identity_tables`` reads it beside its design's runs in another dir)."""
    t = _stream_gains(runs[runs["fold"].map(same_identity_design).notna()], n_boot)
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

#: The two small kept sets (``_common.BRANCH_ARMS``): after the freeze the E members of the ensemble at the freeze
#: are kept (E is the budget's: 20 at the protocol's own, 10 or 5 at the small budgets of the run plan), chosen among
#: every window (``frozen_ensemble``) or renewed by fresh copies of their configurations (``portfolio_renewal``),
#: and nothing new is searched for. They are read at the budgets whose dirs ran them.
KEPT_SET_ARMS = ("frozen_ensemble", "portfolio_renewal")
BUDGET_ARMS = (ONLINE, FROZEN, "frozen_prefix_matched", *KEPT_SET_ARMS)


def latest_runs(out_dir: Path) -> pd.DataFrame:
    """The latest attempt of every run of ``out_dir``, whatever its status (``budget_table`` counts the failed
    runs, whose time no row records)."""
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


def _budget_frames(budgets: dict[str, pd.DataFrame], metric: str = METRIC) -> dict[str, pd.DataFrame]:
    """Per budget of ``budgets`` (budget name -> its runs), the runs of the budget arms, the twins and the
    implementation variants left out, with ``ok`` (the run is ok and has ``metric``; rows without ``status`` read as
    ok) and the stream ``group``; a budget left with no run has no entry. ``metric``, ``wall_s``, ``e_size`` and
    ``e_test``, which a failed run's row lacks (``run._failed_row``), are columns even when no row has them."""
    frames = {}
    for name, runs in budgets.items():
        if runs.empty or "arm" not in runs:
            continue
        r = runs[runs["arm"].isin(BUDGET_ARMS) & ~runs["fold"].isin(C.TWIN_FOLDS)
                 & ~runs["algo"].isin(list(C.IMPL_VARIANTS))].copy()
        if r.empty:
            continue
        for c in (metric, "wall_s", "e_size", "e_test"):
            if c not in r:
                r[c] = np.nan
        r["ok"] = r["status"].eq("ok") if "status" in r else True
        r["ok"] &= r[metric].notna()
        r["group"] = r["fold"].map(C.stream_group)
        frames[name] = r
    return frames


def budget_table(budgets: dict[str, pd.DataFrame], metric: str = METRIC,
                 machines: dict[str, dict] | None = None, reference: str | None = None) -> pd.DataFrame:
    """``budgets``: budget name -> its runs (``latest_runs``; rows without ``status`` read as ok). Per (budget,
    arm, stream group): the tail ARI over the (algo, fold, seed) runs that are ok under EVERY budget with that
    arm (seeds averaged within an (algo, fold) cell, then cells), so a run failing under one budget does not move
    another's point; the elapsed hours of the arm's ok runs in the group (``wall_s``, the wall time inside each job
    process), in total and per ok run (NaN without one): a failed run's row records no duration
    (``run._failed_row``), so a failed run is in no hours and an arm with failed runs is understated (a timed-out
    run ran at least its time limit); the runs, failed ones included, and the failed ones. A failed row never
    decides the sizes: ``e_size`` and ``e_test`` are those of the slice's first ok run, or of the budget's first ok
    run when the slice has none, None when the budget has no ok run. The twins and the implementation variants are
    left out; a budget with no run, and a group an arm has no run in, have no row.
    ``machines`` (budget name -> ``machine_of`` its dir) gives each row its budget's ``workers`` and
    ``cpu_model``, and ``comparable``: whether its hours can be set on one axis with those of the reference budget
    (``reference_budget``: the budget ``reference`` names, which must be one of ``budgets``, or by default the
    protocol's own, the one budget of the table with ``_common.E_SIZE`` members and ``E_TEST`` challengers), as
    ``_comparable`` reads the two machines; with no such budget in the table or more than one, None on every row but
    those of a budget whose runs were made on more than one machine or worker count (False). Without ``machines``
    the three are None."""
    if reference is not None and reference not in budgets:
        raise ValueError(f"the reference budget {reference!r} is not one of the budgets {sorted(budgets)}")
    cols = ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total", "hours_per_run", "n_runs",
            "n_failed", "n_cells", "workers", "cpu_model", "comparable"]
    frames = _budget_frames(budgets, metric)
    common = {}
    for arm in BUDGET_ARMS:
        sets = [set(map(tuple, f.loc[f["ok"] & (f["arm"] == arm), KEY].astype(str).values))
                for f in frames.values() if (f["arm"] == arm).any()]
        common[arm] = set.intersection(*sets) if sets else set()
    rows = []
    for name, r in sorted(frames.items()):
        own = _sizes(r[r["ok"]])
        for (arm, group), g in r.groupby(["arm", "group"], sort=True):
            keep = g["ok"] & pd.Series([k in common[arm] for k in map(tuple, g[KEY].astype(str).values)],
                                       index=g.index)
            cells = g[keep].groupby(["algo", "fold"])[metric].mean()
            timed = pd.to_numeric(g.loc[g["ok"], "wall_s"], errors="coerce").dropna()   # a failed row has none
            hours = timed.sum() / 3600.0 if len(timed) else np.nan
            per_run = hours / len(timed) if len(timed) else np.nan
            e, c = (s if s is not None else b for s, b in zip(_sizes(g[g["ok"]]), own))
            rows.append({"budget": name, "e_size": e, "e_test": c,
                         "arm": arm, "group": group, "ari": float(cells.mean()) if len(cells) else np.nan,
                         "hours_total": float(hours), "hours_per_run": float(per_run), "n_runs": int(len(g)),
                         "n_failed": int((~g["ok"]).sum()), "n_cells": int(len(cells))})
    machines = machines or {}
    ref = machines.get(reference_budget(pd.DataFrame(rows, columns=cols), reference))
    for r in rows:
        m = machines.get(r["budget"]) or {}
        r.update(workers=m.get("workers"), cpu_model=m.get("cpu_model"), comparable=_comparable(m, ref))
    out = pd.DataFrame(rows, columns=cols)
    for c in ("e_size", "e_test"):                    # whole numbers beside None, not floats beside NaN
        if out[c].isna().any():
            out[c] = pd.Series([None if pd.isna(v) else int(v) for v in out[c]], index=out.index, dtype=object)
    return out


def _sizes(runs: pd.DataFrame) -> tuple[int | None, int | None]:
    """``e_size`` and ``e_test`` of the first of ``runs`` that records each; None for one none records."""
    first = [runs[c].dropna() for c in ("e_size", "e_test")]
    return tuple(int(v.iloc[0]) if len(v) else None for v in first)


def _reference(table: pd.DataFrame, reference: str | None = None) -> tuple[str, list[str]]:
    """How the budgets reading names the budget the others are set against, and the budgets of ``table``
    (``budget_table``'s columns) that are it: the budget ``reference`` names, or by default the protocol's own, every
    budget with ``_common.E_SIZE`` members and ``E_TEST`` challengers. A budget without a row is not in the table."""
    if reference is None:
        return (f"the protocol's own budget ({C.E_SIZE} members, {C.E_TEST} challengers)",
                sorted(set(table.loc[(table["e_size"] == C.E_SIZE) & (table["e_test"] == C.E_TEST), "budget"])))
    rows = table[table["budget"] == reference]
    if rows.empty:
        return f"the reference budget {reference}", []
    e, c = rows["e_size"].iloc[0], rows["e_test"].iloc[0]
    return f"the reference budget {reference} ({e} members, {c} challengers)", [reference]


def reference_budget(table: pd.DataFrame, reference: str | None = None) -> str | None:
    """The budget of ``table`` the others are set against (``_reference``); None when the table holds none, or more
    than one budget with the protocol's sizes."""
    held = _reference(table, reference)[1]
    return held[0] if len(held) == 1 else None


#: The columns of ``against_protocol``.
AGAINST_COLS = ["budget", "e_size", "e_test", "arm", "group", "reference", "value", "delta", "t_low", "t_high",
                "n_blocks", "n_blocks_above_0", "n_blocks_below_0", "n_cells", "margin", "inside_margin", "hours_ratio"]


def against_protocol(budgets: dict[str, pd.DataFrame], quality: pd.DataFrame, reference: str | None,
                     margin: float | None = None, metric: str = METRIC) -> pd.DataFrame:
    """Every (budget, arm) of ``budgets`` (``budget_table``'s input) set against the online arm of the budget
    ``reference``, continued tuning there; that arm itself has no row, the reference's other arms have one. Per
    stream group, ``delta``: this arm at this budget minus that online arm, paired on the (algo, fold, seed) runs both
    hold with an ok reading of ``metric``, averaged over the seeds of an (algo, fold) cell, then as ``variant_tables``
    averages (``_block_means``: in a source block each algorithm's cells, then the algorithms, then the blocks), with
    the Student interval over the blocks (``t_low``, ``t_high``: none with one block), the two sides averaged the
    same way (``reference``, ``value``) and the blocks above and below 0; the twins and the implementation variants
    left out, and a (budget, arm, group) with no ok paired run has no row. ``inside_margin``: whether that interval
    lies strictly within (-``margin``, +``margin``); None without an interval or without a margin. ``hours_ratio``:
    the elapsed time (``wall_s``) of this budget and arm summed over the runs ``delta`` pairs in the group, over
    that of the reference's online arm summed over the same runs (NaN when one of those runs records no duration
    or the reference's sum is 0), given only where ``quality`` (``budget_table`` of the same budgets) marks this
    budget ``comparable`` with the reference. A failed run has no reading and no duration (``run._failed_row``), so
    a run that failed on either side is in neither sum; ``n_failed`` of ``quality`` counts each side's failed runs.
    No row without a reference."""
    frames = _budget_frames(budgets, metric)
    if reference is None or reference not in frames:
        return pd.DataFrame(columns=AGAINST_COLS)
    ref = frames[reference]
    on = ref.loc[ref["ok"] & (ref["arm"] == ONLINE), [*KEY, metric, "wall_s"]].rename(
        columns={metric: "reference", "wall_s": "reference_s"})
    hours = quality.set_index(["budget", "arm", "group"]) if len(quality) else pd.DataFrame()
    rows = []
    for name, r in sorted(frames.items()):
        for arm, g in r[r["ok"]].groupby("arm", sort=True):
            if (name, arm) == (reference, ONLINE):
                continue
            pairs = g[[*KEY, metric, "wall_s"]].rename(columns={metric: "value", "wall_s": "value_s"}).merge(on, on=KEY)
            if pairs.empty:
                continue
            pairs["delta"] = pairs["value"] - pairs["reference"]
            pairs["group"] = pairs["fold"].map(C.stream_group)
            cells = pairs.groupby(["algo", "fold"], sort=True)[["reference", "value", "delta"]].mean().reset_index()
            cells = cells.assign(group=cells["fold"].map(C.stream_group), block=cells["fold"].map(C.source_block))
            for b in _block_means(cells, ["reference", "value", "delta"], C.STREAM_GROUPS):
                inside = (None if margin is None or pd.isna(b["t_low"])
                          else bool(-margin < b["t_low"] and b["t_high"] < margin))
                ratio = np.nan
                if (name, arm, b["group"]) in hours.index:
                    comparable = hours.loc[(name, arm, b["group"]), "comparable"]
                    paired = pairs[pairs["group"] == b["group"]]
                    mine, base = (pd.to_numeric(paired[c], errors="coerce").sum(skipna=False)
                                  for c in ("value_s", "reference_s"))
                    if not pd.isna(comparable) and bool(comparable) and base > 0:
                        ratio = float(mine / base)
                rows.append({"budget": name, "e_size": int(g["e_size"].iloc[0]), "e_test": int(g["e_test"].iloc[0]),
                             "arm": arm, **b, "margin": np.nan if margin is None else float(margin),
                             "inside_margin": inside, "hours_ratio": ratio})
    return pd.DataFrame(rows, columns=AGAINST_COLS)


def machine_note(table: pd.DataFrame, reference: str | None = None) -> str:
    """The paragraph of the ``budgets`` reading on its cost axis: what the hours are, when the hours of two
    budgets can be set on one axis, and which budgets of ``table`` (``budget_table``) are not comparable with the
    reference budget (the one ``reference`` names, by default the protocol's own: ``_reference``) or not known to
    be."""
    ref, protocol = _reference(table, reference)
    per = table.drop_duplicates("budget").set_index("budget")["comparable"]
    off = [b for b, v in per.items() if not pd.isna(v) and not v]
    unknown = [b for b, v in per.items() if pd.isna(v)]
    first = []
    if len(protocol) != 1:
        held = "not in this table" if not protocol else f"held by more than one budget ({', '.join(protocol)})"
        first, unknown = [f"No budget is marked comparable with {ref}: it is {held}."], []   # says it for all
    elif not off and not unknown:
        first = [f"Every budget ran on the machine of {ref}, with the same number of workers."]
    own = "the protocol's own" if reference is None else reference
    last = [*first, *([f"Not comparable with {ref}: {', '.join(off)}."] if off else []),
            *([f"Not known (no machine recorded for the budget or for {own}): {', '.join(unknown)}."]
              if unknown else [])]
    return ("The hours are the elapsed wall time inside the job processes (`wall_s`) of the ok runs with a "
            "reading, summed (`hours_total`) and per such run (`hours_per_run`); `n_failed` counts the other runs. A "
            "failed job (timeout, error, out of memory) has no recorded duration: it is counted in `n_runs` and "
            "`n_failed` and is not in the hours, so the hours of an arm with failed jobs are understated (a timed-out "
            "job ran at least its time limit). "
            "The hours depend on the machine and on how many workers shared it: the hours of two budgets "
            "can be set on one axis only when both ran on one kind of machine (`cpu_model`) with the same number of "
            "workers (`workers`), as the dir's `environment.jsonl` records them (its campaign manifest without one). "
            "The same worker count is not the same load: which arms shared the pool with the budget's is not checked "
            "(in the run plan the protocol's own budget is read from the dir of the mechanism campaign, which runs "
            "other arms beside the budget's). "
            "A budget whose runs were made on more than one machine or worker count is listed as not comparable. "
            + " ".join(last))


def against_note(table: pd.DataFrame, reference: str | None = None, margin: float | None = None) -> str:
    """The paragraph of the ``budgets`` reading on ``against_protocol``: what is set against what and how it is
    averaged, why ``delta`` is not the gap of two points of ``quality_cost``, at which budgets of ``table``
    (``budget_table``) each kept-set arm was read, what ``inside_margin`` means, how it differs from the verdict of
    ``followup equivalence`` and where its margin comes from, what the table can and cannot show, which of its rows
    repeat declared contrasts, and what ``hours_ratio`` is over and when it is given."""
    ref, held = _reference(table, reference)
    if len(held) != 1:
        why = "not in this table" if not held else f"held by more than one budget ({', '.join(held)})"
        return f"`against_protocol` has no rows: {ref} is {why}."
    if not ((table["budget"] == held[0]) & (table["arm"] == ONLINE)).any():
        return f"`against_protocol` has no rows: {ref} has no run of its online arm ({ONLINE})."
    order = table.sort_values(["e_size", "e_test"], ascending=False)
    at = {arm: list(dict.fromkeys(order.loc[order["arm"] == arm, "budget"])) for arm in KEPT_SET_ARMS}
    kept = "; ".join(f"{arm} at {', '.join(bs) if bs else 'no budget'}" for arm, bs in at.items())
    given = ("No margin was given (`--margin`): `margin` and `inside_margin` are empty." if margin is None else
             f"The margin, {margin} in tail ARI, is the value of `--margin`; the run plan's steps hand it the declared "
             "absolute equivalence margin (`equivalence.absolute` of the declared analysis), the one followup "
             "equivalence reads.")
    return (f"`against_protocol` sets each (budget, arm) against continued tuning at {ref}, its "
            f"online arm ({ONLINE}), which has no row of its own: every (budget, arm, stream group) with an ok paired "
            "run is listed and none is chosen; one without an ok paired run is left out. "
            "`delta` is this arm at this budget minus that online arm, on the (algorithm, stream, seed) runs both "
            "hold with an ok reading, averaged over the seeds of an (algorithm, stream) cell, then in a source block "
            "over each algorithm's cells, then over the algorithms, then over the blocks of the stream group, with a "
            f"{BLOCK_LEVEL:.0%} Student interval over the blocks (`t_low`, `t_high`; none with one block); "
            "`reference` and `value` are the two sides averaged the same way, and `n_blocks_above_0` and "
            "`n_blocks_below_0` count the blocks on each side of 0. `delta` is a paired difference that weighs each "
            "source block once, while `ari` in `quality_cost` is a flat mean over the (algorithm, stream) cells that "
            "every budget with the arm holds: the two weigh the streams differently (on the run plan's real streams "
            "INSECTS is one block of seven but 7 of the 13 streams) and need not stand on the same runs, so their "
            "gaps differ by construction and `delta` is not the gap between two points of `quality_cost`. "
            "The kept-set arms (the E members of the ensemble at the freeze, E being the budget's, kept after the "
            "freeze and chosen among, or renewed by fresh copies of their configurations; nothing new searched for) "
            f"are read at the budgets that ran them: {kept}. `inside_margin` "
            "is true when the whole interval lies strictly within (-`margin`, +`margin`), a difference shown smaller "
            "than the margin in either direction, and empty without an interval or without a margin. It is not the "
            "equivalence verdict of `followup equivalence`, which reads a 90% interval (two one-sided tests at 5% "
            f"each) and gives one of three verdicts: the {BLOCK_LEVEL:.0%} interval here is wider, so the flag is "
            "stricter, nearly out of reach with the three or four blocks of a synthetic group, and a false flag is "
            f"not evidence of a difference. {given} The table is descriptive: no combination of budget and arm was "
            "declared beforehand and the intervals are not adjusted over the combinations, so the table positions "
            "the kept sets and does not by itself show that a cheap simple procedure suffices. When the reference is "
            "the protocol's own budget, a row of one of its other arms on the real streams repeats, with the sign "
            "flipped and an unadjusted interval, the declared contrast of family `real` that sets the online arm "
            "against that arm, where the family declares one: the declared analysis reads it. "
            "`hours_ratio` is the hours of this budget and arm over those of the reference's online arm in the same "
            "stream group, each summed over the runs `delta` pairs, so that the two sides stand on the same runs; "
            "given only where `comparable` is True: between budgets run on one kind of machine with one number of "
            "workers. A job that failed (timeout, error, out of memory) has no recorded duration and no reading, so "
            "its run is in neither side: a budget whose jobs failed can look cheaper or dearer than it was (a "
            "timed-out job ran at least its time limit), and `n_failed` of both sides is in `quality_cost`.")


def budget_marks(comparable: list) -> tuple[list[int], list[int]]:
    """How the quality-cost figure draws the budgets of one arm, given in the order of their hours (``comparable``
    of each, as ``budget_table`` gives it): the positions drawn with a filled marker and joined, in that order, by
    the arm's line (the budgets comparable with the reference budget) and those drawn with a hollow marker and joined
    to nothing (not comparable, or not known: their hours cannot be read on the line's axis)."""
    solid = [i for i, v in enumerate(comparable) if not pd.isna(v) and bool(v)]
    return solid, [i for i in range(len(comparable)) if i not in solid]


def hollow_note(reference: str = f"E{C.E_SIZE}C{C.E_TEST}") -> str:
    """What a hollow marker of the quality-cost figure says, ``reference`` the label of the reference budget."""
    return f"hollow: not run on the machine and worker count of {reference}, or not known; joined by no line"


#: What a hollow marker of the quality-cost figure says when the reference is the protocol's own budget.
HOLLOW_NOTE = hollow_note()


def quality_cost_figure(g: pd.DataFrame, group: str, note: str = HOLLOW_NOTE):
    """The quality-cost figure of one stream group (``g``: its rows of ``budget_table``): tail ARI against elapsed
    hours; per arm, a line through the budgets comparable with the reference budget (``budget_marks``) and a hollow
    marker, on no line, for each other budget, with ``note`` (``hollow_note`` of the reference) under the axes when
    there is one. Every budget is drawn. A table made without ``machines`` knows no machine, so all its budgets are
    hollow and no cost curve is drawn: the points are there to read, but none is set on one hours axis with
    another."""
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
        fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=6)
    fig.tight_layout(rect=(0, 0.04 if any_hollow else 0, 1, 1))
    return fig


def budget_figure(table: pd.DataFrame, out: Path, reference: str | None = None) -> list[Path]:
    """One figure per stream group (``quality_cost_figure``): tail ARI against elapsed hours, a line per arm through
    the budgets comparable with the reference budget (``reference_budget``), a hollow marker for each other
    budget."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = table[table["budget"] == reference_budget(table, reference)]
    note = (hollow_note(f"E{ref['e_size'].iloc[0]}C{ref['e_test'].iloc[0]}") if len(ref)
            else HOLLOW_NOTE if reference is None else hollow_note(reference))
    paths = []
    for group, g in table.dropna(subset=["ari"]).groupby("group", sort=True):
        fig = quality_cost_figure(g, group, note)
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
#: ``--differs-in`` left out: what the run reads and how it is tuned and scored. The settings it leaves out are
#: in ``VARIANT_NOT_COMPARED``.
VARIANT_PROTOCOL = ("h", "n_samples", "n_samples_cap", "e_size", "e_test", "freeze_after_window", "stream_scaling",
                    "scaling_window", "seed_policy", "score_partition", "tie_break", "selection_signal", "p_reset",
                    "half_life_frac", "lam", "runtime_factor", "max_memory_mb", "max_micro_clusters", "data_seed",
                    "stream_sha256", "pins", "calibration_seed", "scaling_rule", "prefix_scaling", "sampler",
                    "reinit_after_freeze", "freeze_mode", "log_signals", "unit_override", "params_override",
                    "tail_freeze_window", "tail_from", "child_init")
#: The settings of a run that the pairing neither keys on (``VARIANT_KEY``) nor compares (``VARIANT_PROTOCOL``),
#: each with its kind and reason. ``logging``: a switch, a log's path or its schema: it writes a log or a reading
#: beside the run's and changes no reading (shadow members, snapshot readings, member logs). ``derived``: a field
#: that follows from compared ones, or from the code alone. ``not on rows``: a setting no run row carries,
#: compared between the campaign configs of the plan's variant steps instead (tests/test_v2_campaign_files.py).
VARIANT_NOT_COMPARED: dict[str, tuple[str, str]] = {
    "shadow_size": ("logging", "shadow members: scored apart, in no selection, drawing nothing from the tuner"),
    "snapshot_eval": ("logging", "snapshot readings, made on copies of the members"),
    "log_members": ("logging", "member logs (a campaign key; a job holds the log's path, member_log)"),
    "member_log": ("logging", "the member log's path"),
    "shadow_log": ("logging", "the shadow log's path"),
    "lifecycle_log": ("logging", "the lifecycle log's path"),
    "lifecycle_schema": ("logging", "the lifecycle log's schema"),
    "prediction_log": ("logging", "every member's predictions (a path on a job, true on a row)"),
    "tuner_seed": ("derived", "seed, seed_policy and arm"),
    "online_model_seed": ("derived", "model_seed of the arms that tune"),
    "config_id": ("derived", "it names the point unit_override or params_override gives"),
    "data_seed_mode": ("derived", "data_seed, and realisation under per_run"),
    "realisation": ("derived", "data_seed"),
    "external_metrics": ("derived", "cmm"),
    "min_true_classes": ("derived", "the code: no job sets it"),
    "tie_break_rule": ("derived", "tie_break"),
    "ari_basis": ("derived", "score_partition"),
    "start_params": ("derived", "algo, h and the stream"),
    "constructor_params": ("derived", "start_params and pins"),
    "cmm": ("not on rows", "whether CMM is read"),
    "signal_noise": ("not on rows", "how the label-free signals read a sentinel label"),
}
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


#: The level of the Student interval over the source blocks (``_block_means``).
BLOCK_LEVEL = 0.95


def _block_means(cells: pd.DataFrame, values: list[str], groups) -> list[dict]:
    """Per stream group of ``groups`` (``all``: every block) that has a cell: ``cells`` holds one row per (algo,
    fold) cell with its ``group``, its source ``block`` and ``values``, ``delta`` among them. In a source block each
    algorithm's cells are averaged first, then the algorithms, then the blocks, so that an algorithm that ran more
    streams of a block weighs no more; ``n_blocks``, ``n_cells``, the means of ``values``, the Student interval of
    ``delta`` over the blocks at ``BLOCK_LEVEL`` (``t_low``, ``t_high``; NaN with one block) and the blocks above
    and below 0."""
    per_algo = cells.groupby(["group", "block", "algo"], sort=True)[values].mean()
    blocks = per_algo.groupby(["group", "block"], sort=True)[values].mean().reset_index()
    out = []
    for group in groups:
        bs = blocks if group == "all" else blocks[blocks["group"] == group]
        if bs.empty:
            continue
        _, low, high = I.t_interval(bs["delta"].tolist(), BLOCK_LEVEL)
        out.append({"group": group, "n_blocks": int(len(bs)),
                    "n_cells": int(len(cells if group == "all" else cells[cells["group"] == group])),
                    **{v: float(bs[v].mean()) for v in values}, "t_low": low, "t_high": high,
                    "n_blocks_above_0": int((bs["delta"] > 0).sum()), "n_blocks_below_0": int((bs["delta"] < 0).sum())})
    return out


def variant_tables(base: pd.DataFrame, variant: pd.DataFrame, differs_in: str, metric: str = METRIC,
                   attempted: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """``variant_pairs`` and its levels: ``cells`` (per (algo, fold, arm): the means over the ok pairs, their
    number and the standard error of the mean difference over them), ``groups`` (per arm and stream group: in a
    source block, each algorithm's cells averaged first, then the algorithms, then the blocks, as
    ``analysis_support.aggregate_contrast`` averages, so that an algorithm that ran more streams of a block weighs
    no more; a Student interval over the blocks, descriptive; the implementation variants
    (``_common.IMPL_VARIANTS``) left out, each shown in ``cells`` against its own run in the base dir) and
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
    groups, values = [], ["base", "variant", "delta"]
    for arm, ca in cells[~cells["algo"].isin(list(C.IMPL_VARIANTS))].groupby("arm", sort=True):
        groups += [{"arm": arm, **g} for g in _block_means(ca, values, [*C.STREAM_GROUPS, "all"])]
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


VARIANT_GAIN_CELL_COLS = ["algo", "fold", "group", "block", "gain_base", "gain_variant", "delta", "n_pairs", "se"]
VARIANT_GAIN_GROUP_COLS = ["group", "n_blocks", "n_cells", "gain_base", "gain_variant", "delta", "t_low", "t_high",
                           "n_blocks_above_0", "n_blocks_below_0"]


def variant_gains(pairs: pd.DataFrame, online: str = ONLINE, frozen: str = FROZEN) -> dict[str, pd.DataFrame]:
    """The online minus frozen-prefix gain on each side of a variant reading: in every (algo, fold, seed) where both
    arms have an ok pair (``variant_pairs``), ``gain_base`` = base online - base frozen and ``gain_variant`` the same on
    the variant's side, ``delta`` their difference. ``gain_cells`` per (algo, fold): the means over the seeds, their
    number and the standard error of ``delta``; ``gains`` per stream group and over ``all``, as ``variant_tables``
    averages (``_block_means``: an algorithm's cells within a block, then the algorithms, then the blocks), with a
    Student interval over the blocks. The implementation variants (``_common.IMPL_VARIANTS``) are left out."""
    empty = {"gain_cells": pd.DataFrame(columns=VARIANT_GAIN_CELL_COLS),
             "gains": pd.DataFrame(columns=VARIANT_GAIN_GROUP_COLS)}
    ok = pairs[(pairs["status"] == "ok") & pairs["delta"].notna() & pairs["arm"].isin([online, frozen])
               & ~pairs["algo"].isin(list(C.IMPL_VARIANTS))]
    if ok.empty:
        return empty
    # string keys: a None in a groupby key drops the row (the seed of an online arm is an int, kept as text here)
    ok = ok.assign(seed=ok["seed"].map(lambda s: str(_setting(s))))
    w = ok.groupby(["algo", "fold", "seed", "arm"])[["base", "variant"]].mean().unstack("arm")
    both = [(v, a) for v in ("base", "variant") for a in (online, frozen)]
    if not all(c in w.columns for c in both):
        return empty
    w = w[both].dropna()
    if w.empty:
        return empty
    g = pd.DataFrame({"gain_base": w[("base", online)] - w[("base", frozen)],
                      "gain_variant": w[("variant", online)] - w[("variant", frozen)]})
    g["delta"] = g["gain_variant"] - g["gain_base"]
    cells = []
    for (algo, fold), c in g.groupby(level=["algo", "fold"], sort=True):
        cells.append({"algo": algo, "fold": fold, "group": C.stream_group(fold), "block": C.source_block(fold),
                      "gain_base": float(c["gain_base"].mean()), "gain_variant": float(c["gain_variant"].mean()),
                      "delta": float(c["delta"].mean()), "n_pairs": int(len(c)),
                      "se": I.paired_se(c["delta"].tolist())})
    cells = pd.DataFrame(cells, columns=VARIANT_GAIN_CELL_COLS)
    groups = _block_means(cells, ["gain_base", "gain_variant", "delta"], [*C.STREAM_GROUPS, "all"])
    return {"gain_cells": cells, "gains": pd.DataFrame(groups, columns=VARIANT_GAIN_GROUP_COLS)}


# --- inheritance: how the children of runs under child_init inherit came about -------------------------------------

INHERIT_COLS = ["algo", "group", "n_runs", "n_children", "n_in_place", "n_fresh", "share_in_place", "reasons",
                "inert", "error_share", "n_matched", "error_share_matched", "base_error_share", "wall_s", "wall_s_matched",
                "base_wall_s", "wall_ratio"]
#: The run a base run is matched with, for the error share and the time.
INHERIT_KEY = ["algo", "fold", "arm", "seed", "model_seed"]


def _count_into(total: dict, d) -> None:
    if not isinstance(d, dict):
        return
    for k, v in d.items():
        total[k] = total.get(k, 0) + int(v)


def _counts_text(d: dict) -> str:
    return "; ".join(f"{k} ({v})" for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))


def inheritance_table(runs: pd.DataFrame, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per algorithm, per stream group and over ``all``, of the ok runs made under ``child_init`` inherit: the children
    of the evolutionary sampler (``n_children``), how many were set in place on a copy of the parent's model and how
    many fell back to a fresh model, the share in place (NaN when no evolutionary child was logged: none born, or the
    rows carry no ``births_by_init``), each fallback reason and each parameter changed without effect
    on the copied state (``inert``) with its count, the share of member evaluations that raised (from
    ``member_status_counts``), and the summed ``wall_s``; ``error_share`` and ``wall_s`` cover ALL runs of the cell.
    With ``base`` (the same runs with fresh children; its rows with ``child_init`` other than fresh are ignored),
    ``n_matched`` counts the runs of the cell that have a base run (``INHERIT_KEY``), ``error_share_matched`` and
    ``wall_s_matched`` are the own error share and time over those runs only, ``base_error_share`` and
    ``base_wall_s`` the base's over the same runs, and ``wall_ratio = wall_s_matched / base_wall_s``. The like-for-like
    error comparison is ``error_share_matched`` with ``base_error_share``. Without a base, or without a matched run,
    the matched and base columns are NaN (``n_matched`` 0). Reads no score."""
    if runs.empty or "child_init" not in runs:
        return pd.DataFrame(columns=INHERIT_COLS)
    runs = runs[runs["child_init"] == "inherit"]
    if runs.empty:
        return pd.DataFrame(columns=INHERIT_COLS)
    key = lambda r: tuple(_setting(r.get(k)) for k in INHERIT_KEY)  # noqa: E731
    if base is not None and len(base) and "child_init" in base:
        base = base[base["child_init"].fillna("fresh") == "fresh"]
    matched = {key(r): r for r in base.to_dict("records")} if base is not None and len(base) else {}
    status_of = lambda r: r.get("member_status_counts") if isinstance(r.get("member_status_counts"), dict) else {}  # noqa: E731
    rows = []
    records = runs.to_dict("records")
    for algo in sorted({r["algo"] for r in records}):
        mine = [r for r in records if r["algo"] == algo]
        for group in [*C.STREAM_GROUPS, "all"]:
            rs = mine if group == "all" else [r for r in mine if C.stream_group(r["fold"]) == group]
            if not rs:
                continue
            paths, reasons, inert = {}, {}, {}
            evals = errors = 0
            wall = base_wall = 0.0
            m_evals = m_errors = 0
            base_evals = base_errors = 0
            n_matched = 0
            for r in rs:
                _count_into(paths, r.get("births_by_init"))
                _count_into(reasons, r.get("inherit_reasons"))
                _count_into(inert, r.get("inert_params"))
                status = status_of(r)
                evals += sum(status.values())
                errors += int(status.get("member_error", 0))
                b = matched.get(key(r))
                if b is not None:
                    n_matched += 1
                    wall += float(r["wall_s"])
                    m_evals += sum(status.values())
                    m_errors += int(status.get("member_error", 0))
                    base_wall += float(b["wall_s"])
                    bs = status_of(b)
                    base_evals += sum(bs.values())
                    base_errors += int(bs.get("member_error", 0))
            n_in, n_fresh = paths.get("in_place", 0), paths.get("fresh", 0)
            n = n_in + n_fresh
            rows.append({
                "algo": algo, "group": group, "n_runs": len(rs), "n_children": n, "n_in_place": n_in,
                "n_fresh": n_fresh, "share_in_place": n_in / n if n else np.nan, "reasons": _counts_text(reasons),
                "inert": _counts_text(inert), "error_share": errors / evals if evals else np.nan,
                "n_matched": n_matched, "error_share_matched": m_errors / m_evals if m_evals else np.nan,
                "base_error_share": base_errors / base_evals if base_evals else np.nan,
                "wall_s": float(sum(float(r["wall_s"]) for r in rs)),
                "wall_s_matched": wall if n_matched else np.nan,
                "base_wall_s": base_wall if n_matched else np.nan,
                "wall_ratio": wall / base_wall if n_matched and base_wall > 0 else np.nan})
    return pd.DataFrame(rows, columns=INHERIT_COLS)


# --- the same-identity variants beside their designs (sensitivity) ------------------------------------------------

#: The prediction hashes of a window row on which a variant's run and its design's are compared: those of the
#: predictions the incumbent (``pred_sha``) and the lagged member (``lag_pred_sha``) made in sequence over the window
#: (``confstream.prediction_hash``). Under ``score_partition: snapshot`` the lagged reading scores a snapshot of the
#: lagged member taken at the start of the window, whose hash (``pre_pred_sha``) only the member logs carry: the
#: check here is of the predictions the runs made in sequence.
PREDICTION_FIELDS = ("pred_sha", "lag_pred_sha")
#: The status of a variant run that no ok design run pairs with.
NO_DESIGN = "no design run"
SAME_ID_PAIR_COLS = ["algo", "fold", "variant_of", "arm", "seed", "model_seed", "variant", "design", "delta", "status"]
PREDICTION_COLS = ["same_predictions", "n_windows", "first_differing_window"]
SAME_ID_ARM_COLS = ["fold", "variant_of", "arm", "variant", "design", "delta", "low", "high", "se", "n_realisations",
                    "n_pairs", "n_same_predictions", "n_other_predictions", "n_not_logged"]
SAME_ID_GAIN_COLS = ["fold", "variant_of", "gain_variant", "gain_design", "delta", "low", "high", "se",
                     "n_realisations", "n_cells"]


def same_identity_pairs(designs: pd.DataFrame, variants: pd.DataFrame, metric: str = METRIC,
                        arms=None) -> pd.DataFrame:
    """Every run of a same-identity variant (``same_identity_design``) among ``variants`` under ``arms`` (by default
    the arms ``designs`` holds), beside the run of its design among ``designs`` with the same algorithm, arm, seed and
    model seed (both ok runs): ``variant_pairs`` on the variant's stream mapped to its design (``variant_of``), with
    ``stream_sha256``, the stream's digest, as the field the two runs differ in (it covers the labels; the points
    are the same). ``status`` is ``variant_pairs``', or ``NO_DESIGN`` for a variant run no design run pairs with;
    ``variant`` and ``design`` are the two readings of ``metric``, ``delta`` = variant - design."""
    if arms is None:
        arms = set(designs["arm"]) if len(designs) else set()
    v = (variants[variants["fold"].map(same_identity_design).notna() & variants["arm"].isin(list(arms))]
         if len(variants) else variants)
    if v.empty:
        return pd.DataFrame(columns=SAME_ID_PAIR_COLS)
    mapped = v.assign(fold=v["fold"].map(same_identity_design))
    key = lambda r: tuple(_setting(r.get(k)) for k in VARIANT_KEY)  # noqa: E731
    found = {key(p): p for p in variant_pairs(designs, mapped, "stream_sha256", metric).to_dict("records")}
    rows = []
    for fold, r in zip(v["fold"], mapped.to_dict("records")):
        p = found.get(key(r))
        read = ({"variant": pd.to_numeric(r.get(metric), errors="coerce"), "design": np.nan, "delta": np.nan,
                 "status": NO_DESIGN} if p is None else
                {"variant": p["variant"], "design": p["base"], "delta": p["delta"], "status": p["status"]})
        rows.append({"algo": r["algo"], "fold": fold, "variant_of": r["fold"], "arm": r["arm"], "seed": r.get("seed"),
                     "model_seed": r.get("model_seed"), **read})
    return pd.DataFrame(rows, columns=SAME_ID_PAIR_COLS)


def prediction_windows(out_dir: Path, folds, arms) -> pd.DataFrame:
    """``VARIANT_KEY``, the window and ``PREDICTION_FIELDS`` of every window row of ``out_dir`` on the streams
    ``folds`` under ``arms``, read line by line (the file is large); a field a row lacks is None."""
    cols = [*VARIANT_KEY, "window", *PREDICTION_FIELDS]
    folds, arms = set(folds), set(arms)
    rows = [{c: r.get(c) for c in cols} for r in C.read_jsonl(Path(out_dir) / "windows.jsonl")
            if r.get("kind") == "window" and r.get("fold") in folds and r.get("arm") in arms]
    return pd.DataFrame(rows, columns=cols)


def same_predictions(pairs: pd.DataFrame, variant_windows: pd.DataFrame, design_windows: pd.DataFrame) -> pd.DataFrame:
    """``pairs`` (``same_identity_pairs``) with ``PREDICTION_COLS``, read on the window rows of the two dirs
    (``prediction_windows``; the latest row of a window counts): ``same_predictions`` True when the variant run and
    its design run have the same windows and, on each, the same ``PREDICTION_FIELDS``, False when they do not, None
    when there is no design run or a run's rows carry no ``pred_sha`` (none logged, or no window row); ``n_windows``,
    the windows both runs have; ``first_differing_window``, the first window only one of them has or on which a hash
    differs."""
    def by_run(w: pd.DataFrame) -> dict:
        out: dict = {}
        for r in w.to_dict("records"):
            out.setdefault(tuple(_setting(r.get(k)) for k in VARIANT_KEY), {})[int(r["window"])] = tuple(
                _setting(r.get(f)) for f in PREDICTION_FIELDS)
        return out

    var, des = by_run(variant_windows), by_run(design_windows)
    logged = lambda run: any(h[0] != "None" for h in run.values())  # noqa: E731
    same, n, first = [], [], []
    for r in pairs.to_dict("records"):
        a = var.get(tuple(_setting(r[k]) for k in ("algo", "fold", "arm", "seed", "model_seed")), {})
        b = des.get(tuple(_setting(r[k]) for k in ("algo", "variant_of", "arm", "seed", "model_seed")), {})
        parted = sorted(w for w in {*a, *b} if a.get(w) != b.get(w))
        known = r["status"] != NO_DESIGN and logged(a) and logged(b)
        same.append(not parted if known else None)
        n.append(len(set(a) & set(b)))
        first.append(parted[0] if known and parted else None)
    # object columns, so that True, False and a window number stay what they are beside None
    return pairs.assign(same_predictions=pd.Series(same, index=pairs.index, dtype=object), n_windows=n,
                        first_differing_window=pd.Series(first, index=pairs.index, dtype=object))


def _prediction_counts(values) -> tuple[int, int, int]:
    """How many of ``values`` (``same_predictions``) are True, how many False and how many neither."""
    values = list(values)
    same, other = sum(v is True for v in values), sum(v is False for v in values)
    return same, other, len(values) - same - other


def same_identity_tables(pairs: pd.DataFrame, n_boot: int = 2000) -> dict[str, pd.DataFrame]:
    """``pairs`` (``same_predictions`` of ``same_identity_pairs``) and its two readings, over the ok pairs with a
    ``delta``, whatever their ``same_predictions``, the implementation variants (``_common.IMPL_VARIANTS``) left
    out. ``by_arm``, per variant and arm: in
    each realisation (seed) each algorithm's pairs averaged, then the algorithms; the means of ``variant``,
    ``design`` and ``delta`` over the realisations, the percentile interval of ``delta`` that redraws them
    (``interval``, as ``same_identity_variants`` reads a stream) and the standard error of that mean (``se``; NaN with
    one); the realisations, the pairs, and the pairs by ``same_predictions``. ``gains``, per variant: online minus
    frozen-prefix on the variant (``gain_variant``) and on the design (``gain_design``) in each (algorithm,
    realisation) cell with an ok pair under both arms, averaged over the algorithms within a realisation, then over
    the realisations; ``delta``, the paired difference of the two gains, with its interval and standard error."""
    ok = pairs[pairs["status"].eq("ok") & pairs["delta"].notna() & ~pairs["algo"].isin(list(C.IMPL_VARIANTS))]
    values = ["variant", "design", "delta"]
    by_arm = []
    for (fold, arm), g in ok.groupby(["fold", "arm"], sort=True):
        per = g.groupby(["seed", "algo"])[values].mean().groupby(level="seed")[values].mean()
        lo, hi = interval(per["delta"], n_boot)
        same, other, unknown = _prediction_counts(g["same_predictions"])
        by_arm.append({"fold": fold, "variant_of": same_identity_design(fold), "arm": arm,
                       **{v: float(per[v].mean()) for v in values}, "low": lo, "high": hi,
                       "se": I.paired_se(per["delta"].tolist()), "n_realisations": int(len(per)),
                       "n_pairs": int(len(g)), "n_same_predictions": same, "n_other_predictions": other,
                       "n_not_logged": unknown})
    gains, both = [], [(v, a) for v in ("variant", "design") for a in (ONLINE, FROZEN)]
    for fold, g in ok[ok["arm"].isin([ONLINE, FROZEN])].groupby("fold", sort=True):
        w = g.groupby(["seed", "algo", "arm"])[["variant", "design"]].mean().unstack("arm")
        w = w[both].dropna() if all(c in w for c in both) else w.iloc[0:0]
        if w.empty:
            continue
        cells = pd.DataFrame({"gain_variant": w[("variant", ONLINE)] - w[("variant", FROZEN)],
                              "gain_design": w[("design", ONLINE)] - w[("design", FROZEN)]})
        cells["delta"] = cells["gain_variant"] - cells["gain_design"]
        per = cells.groupby(level="seed").mean()
        lo, hi = interval(per["delta"], n_boot)
        gains.append({"fold": fold, "variant_of": same_identity_design(fold),
                      **{c: float(per[c].mean()) for c in ("gain_variant", "gain_design", "delta")}, "low": lo,
                      "high": hi, "se": I.paired_se(per["delta"].tolist()), "n_realisations": int(len(per)),
                      "n_cells": int(len(cells))})
    return {"pairs": pairs, "by_arm": pd.DataFrame(by_arm, columns=SAME_ID_ARM_COLS),
            "gains": pd.DataFrame(gains, columns=SAME_ID_GAIN_COLS)}


def same_identity_note(pairs: pd.DataFrame, designs: Path, metric: str, unread: list[str]) -> list[str]:
    """The paragraphs of the ``same-identity`` reading on ``pairs`` (``same_predictions``): what it reads and what a
    mean of per-window ARIs lets it show, how the pairs are formed, what ``same_predictions`` checks and how many
    pairs made the same predictions, how the two tables average. ``unread``: the arms of the variant runs that the
    designs dir ``designs`` did not run."""
    known = pairs[pairs["status"] != NO_DESIGN]
    same, other, unknown = _prediction_counts(known["same_predictions"])
    left = sorted(set(pairs["algo"]) & set(C.IMPL_VARIANTS))
    return [
        f"Each same-identity variant of this dir (`param_drift.E8_SAME_ID_SCENARIOS`) beside its design (`variant_of`) "
        f"in `{designs}`, on `{metric}`; `delta` = the variant minus the design. A variant is its design's points, "
        "realisation by realisation; what differs is whether a cluster keeps its label across a change (a component "
        "that persists keeps its class id in the variant and is given a new one in the design). This is a "
        "sensitivity reading, outside the declared families. A per-window ARI does not depend on "
        "how the classes of a window are named, so on a mean of per-window ARIs (the protocol's "
        f"`{METRIC}`) two runs with the same predictions can differ only on the windows that contain a change: "
        "their `delta` is small by construction, and exactly 0 on a design whose change falls on a window boundary (as "
        "`mixed_drift`'s does). This reading therefore cannot show that the labelling does not matter; that would "
        "need a metric that depends on label identity across windows.",
        "Pairs: each variant run with the design run of the same algorithm, arm, seed and model seed "
        "(`variant_pairs`, the variant's stream mapped to its design). The two runs must agree on every field of "
        "`VARIANT_PROTOCOL` but the stream's digest (`stream_sha256`, which covers the labels): a pair that differs in "
        "another field, whose two digests are the same (`same setting`) or that lacks a reading is listed in `pairs` "
        "with its status and is in no mean, as is a variant run with no ok design run beside it (`no design run`)."
        + (f" The variant runs under {', '.join(unread)}, which `{designs}` did not run, are not read." if unread
           else ""),
        "`same_predictions`: whether the two runs made the same predictions window by window: the same windows and, "
        "on each, the same hash of the incumbent's predictions (`pred_sha`) and of the lagged member's "
        "(`lag_pred_sha`); empty when a run's window rows carry no hash. Both hashes are of the predictions made in "
        "sequence over the window; under the snapshot rule (`score_partition: snapshot`) the lagged reading scores a "
        "snapshot of the lagged member taken at the start of the window, whose hash (`pre_pred_sha`) only the member "
        "logs carry, so the check is of the predictions the runs made in sequence. "
        "The algorithms never see a label and the selection signal is label-free, so the two runs are expected to make "
        "the same predictions. `delta` is the labelling's alone only for the pairs whose predictions agree; the means "
        "of `by_arm` and `gains` take every ok pair of a protocol algorithm, those whose predictions differ "
        "(`n_other_predictions`) or are not logged (`n_not_logged`) included. "
        f"Of the {len(known)} pairs with both runs, {same} made the same predictions, {other} did not "
        f"(`first_differing_window`: the first window where the two part) and {unknown} are not logged.",
        "`by_arm`: per variant and arm, over the ok pairs: in each realisation (seed) each algorithm's pairs averaged, "
        "then the algorithms; then the mean over the realisations, with the percentile interval that redraws them (as "
        "`factors` reads its `same_identity` table) and the standard error of that mean (`se`). `gains`: per variant, "
        f"online minus frozen-prefix (`{ONLINE}` - `{FROZEN}`) on the variant and on the design, in the (algorithm, "
        "realisation) cells with an ok pair under both arms, averaged as above, and the paired difference of the two "
        "gains (`delta`), with its interval and standard error. Descriptive: no test is declared on this reading."
        + (f" The two tables leave out the implementation variants {', '.join(f'`{v}`' for v in left)} "
           "(`_common.IMPL_VARIANTS`): `pairs` lists each beside its own design run, never beside the protocol "
           "algorithms." if left else "")]


def _markdown(df: pd.DataFrame) -> str:
    """A pipe table of ``df`` (floats to four decimals); pandas' own needs a package the repo does not require."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.4f}"
        return "" if v is None else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join(" --- " for _ in df.columns) + "|"
    return "\n".join([head, rule, *("| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False))])


# --- configuration diversity of the mechanism procedures --------------------------------------------------

DIVERSITY_STATS: tuple[str, ...] = ("unique_active_mean", "unique_active_last", "admitted_duplicate_rate",
                                    "admitted_novel_rate")
DIVERSITY_COUNTS: tuple[str, ...] = ("n_windows", "n_challengers", "n_admitted", "n_admitted_duplicate",
                                     "n_admitted_novel", "n_unresolved")
DIVERSITY_RUN_COLS = ["algo", "fold", "group", "arm", "seed", "model_seed", "from_window", *DIVERSITY_COUNTS,
                      *DIVERSITY_STATS]


def canonical_params(params) -> tuple:
    """A constructor configuration as the key two configurations are compared by: its items sorted by name; a float
    written with 12 significant digits, an integer-valued one as the integer; an int, a bool, a string or None as it
    is. Two children whose draws differ but resolve to the same constructor arguments (a rounded integer, the same
    categorical value) are one configuration; ``u`` is never compared."""
    def one(v):
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            f = float(v)
            return int(f) if f.is_integer() else float(f"{f:.12g}")
        return repr(v)

    return tuple(sorted((str(k), one(v)) for k, v in (params or {}).items()))


def run_diversity(rows: list[dict], from_window: int) -> dict:
    """One run's member-log rows (one per member and window; ``is_test`` true for a challenger scored on the
    window), on the windows >= ``from_window``:

    - ``unique_active_mean`` / ``unique_active_last``: the distinct configurations (``canonical_params``) among
      the window's active members, averaged over the windows / on the last one;
    - ``n_challengers``: the challengers scored on such a window whose fate the log shows (it has the next
      window); ``n_unresolved``: those of a window without a next one;
    - ``n_admitted``: the challengers active on the next window (accepted or filled); ``n_admitted_duplicate``:
      those whose configuration an active member of the window they were challenged on held (so a parent replaced
      on that same window still makes its clone a duplicate); ``n_admitted_novel``: the others;
    - ``admitted_duplicate_rate`` / ``admitted_novel_rate``: per challenger, None without one."""
    by_w: dict[int, dict[str, list]] = {}
    for r in rows:
        w = r.get("window")
        if w is None or int(w) < from_window:
            continue
        by_w.setdefault(int(w), {"active": [], "test": []})["test" if r.get("is_test") else "active"].append(r)
    windows = sorted(by_w)
    uniq = [len({canonical_params(r.get("params")) for r in by_w[w]["active"]}) for w in windows]
    n_ch = n_adm = n_dup = n_unres = 0
    for w in windows:
        nxt = by_w.get(w + 1)
        held = {canonical_params(r.get("params")) for r in by_w[w]["active"]}
        later = {r.get("member_id") for r in nxt["active"]} if nxt is not None else set()
        for r in by_w[w]["test"]:
            if nxt is None:
                n_unres += 1
                continue
            n_ch += 1
            if r.get("member_id") in later:
                n_adm += 1
                n_dup += canonical_params(r.get("params")) in held
    rate = lambda n: n / n_ch if n_ch else None  # noqa: E731
    return {"from_window": from_window, "n_windows": len(windows),
            "unique_active_mean": float(np.mean(uniq)) if uniq else None,
            "unique_active_last": uniq[-1] if uniq else None, "n_challengers": n_ch, "n_admitted": n_adm,
            "n_admitted_duplicate": n_dup, "n_admitted_novel": n_adm - n_dup, "n_unresolved": n_unres,
            "admitted_duplicate_rate": rate(n_dup), "admitted_novel_rate": rate(n_adm - n_dup)}


def _diversity_of_file(task) -> dict | None:
    path, from_window = task
    rows = list(C.read_jsonl(Path(path)))
    if not rows:
        return None
    first = rows[0]
    return {**{k: first.get(k) for k in ("algo", "fold", "arm", "seed", "model_seed")},
            **run_diversity(rows, from_window)}


def _group_of(fold) -> str:
    try:
        return C.stream_group(fold)
    except ValueError:
        return "other"


def diversity_tables(out_dir: Path, workers: int | None = None) -> dict[str, pd.DataFrame]:
    """``runs``: ``run_diversity`` of every ok run of ``out_dir`` with a member log, from its ``tail_from`` (the
    protocol's evaluation region when the row has none); ``cells``: per (algo, fold, arm), the mean over its runs;
    ``groups``: per (arm, stream group, and ``all``), the mean over its cells and ``n_cells``. Runs without a member
    log are left out and counted in ``groups`` (``n_runs_without_log``)."""
    from . import followup as F

    runs = ok_runs(out_dir)
    logs = F.member_logs(out_dir) if len(runs) else {}
    start = C.tail_start(C.FREEZE_AFTER_WINDOW)
    tails = runs["tail_from"] if "tail_from" in runs else pd.Series([None] * len(runs))
    todo, missing = [], {}
    for key, arm, t in zip(F._jobkeys(runs) if len(runs) else [], runs.get("arm", []), tails):
        t = pd.to_numeric(t, errors="coerce")
        if key in logs:
            todo.append((str(logs[key]), int(t) if pd.notna(t) else start))
        else:
            missing[arm] = missing.get(arm, 0) + 1
    n = workers if workers is not None else min(8, os.cpu_count() or 1)
    if n > 1 and len(todo) > 4:
        with Pool(n) as pool:
            parts = pool.map(_diversity_of_file, sorted(todo), chunksize=4)
    else:
        parts = [_diversity_of_file(t) for t in sorted(todo)]
    per = pd.DataFrame([p for p in parts if p is not None])
    if per.empty:
        empty = pd.DataFrame(columns=DIVERSITY_RUN_COLS)
        return {"runs": empty, "cells": empty, "groups": pd.DataFrame(columns=["arm", "group", "n_cells"])}
    per.insert(2, "group", [_group_of(f) for f in per["fold"]])
    per = per[DIVERSITY_RUN_COLS]
    for c in DIVERSITY_STATS:                    # a column of None only (no challenger anywhere) is not numeric
        per[c] = pd.to_numeric(per[c], errors="coerce")
    cells = (per.groupby(["algo", "fold", "group", "arm"], sort=True)
             .agg(n_runs=("seed", "size"), **{c: (c, "mean") for c in DIVERSITY_STATS},
                  n_challengers=("n_challengers", "sum"), n_unresolved=("n_unresolved", "sum"))
             .reset_index())
    rows = []
    for arm, g in cells.groupby("arm", sort=True):
        for group in [*C.STREAM_GROUPS, "all"]:
            sub = g if group == "all" else g[g["group"] == group]
            if sub.empty:
                continue
            rows.append({"arm": arm, "group": group, "n_cells": int(len(sub)),
                         **{c: float(sub[c].mean()) if sub[c].notna().any() else None for c in DIVERSITY_STATS},
                         "n_challengers": int(sub["n_challengers"].sum()),
                         "n_unresolved": int(sub["n_unresolved"].sum()),
                         "n_runs_without_log": int(missing.get(arm, 0))})
    return {"runs": per, "cells": cells, "groups": pd.DataFrame(rows)}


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
    sp.add_argument("--reference", metavar="NAME",
                    help="the budget of --dirs the others are set against (default: the one with the protocol's "
                         "E and C)")
    sp.add_argument("--margin", type=float, help="the margin of against_protocol, in tail ARI, greater than 0 "
                                                 "(without it the two margin columns are empty)")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1, after writing, when quality_cost has no rows or, with a reference named or found, "
                         "against_protocol has none")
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
    sp.add_argument("--gains", action="store_true",
                    help="also read the online minus frozen-prefix gain on each side, paired by algorithm, stream and "
                         "seed (gain_cells, gains); with --strict, exit 1 when no cell has both arms on both sides")
    sp = sub.add_parser("inheritance")
    sp.add_argument("--dir", type=Path, required=True, help="the out dir of runs made under child_init inherit")
    sp.add_argument("--base", type=Path, default=None,
                    help="the out dir of the same runs with fresh children (error share and time beside them)")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1, after writing, when the dir holds no ok run under child_init inherit")
    sp = sub.add_parser("diversity")
    sp.add_argument("--out-dir", type=Path, required=True)
    sp.add_argument("--workers", type=int, default=None, help="processes that read the member logs")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1, after writing, when no ok run of the dir has a member log to read")
    sp = sub.add_parser("same-identity")
    sp.add_argument("--variants", type=Path, required=True, help="the out dir that ran the same-identity variants")
    sp.add_argument("--designs", type=Path, required=True, help="the out dir that ran their designs")
    sp.add_argument("--metric", default=METRIC, help="the run-row reading that is compared")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1, after writing, when no pair of a protocol algorithm is ok, a pair differs in "
                         "another protocol field, or a pair's predictions differ (a pair not logged is no failure)")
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
        if a.reference is not None and a.reference not in dirs:        # before anything is written
            raise SystemExit(f"--reference {a.reference}: not a budget of --dirs ({', '.join(dirs)})")
        if a.margin is not None and not a.margin > 0:
            raise SystemExit(f"--margin {a.margin}: a margin must be greater than 0")
        runs = {name: latest_runs(Path(d)) for name, d in dirs.items()}
        table = budget_table(runs, machines={name: machine_of(Path(d)) for name, d in dirs.items()},
                             reference=a.reference)
        against = against_protocol(runs, table, reference_budget(table, a.reference), a.margin)
        rep = a.out / C.REPORT_DIR.name / "readings_v2" / "budgets"
        rep.mkdir(parents=True, exist_ok=True)
        own = "the protocol's own" if a.reference is None else f"the reference budget {a.reference}"
        _save(a.out, "budgets", {"quality_cost": table, "against_protocol": against}, [
            "Tail ARI against elapsed hours under each ensemble budget (E members, C challengers), per arm and "
            "stream group; the figures are `quality_cost_<group>.png` beside this file and draw every budget: a "
            f"budget not comparable with {own}, or not known to be, with a hollow marker and on no line.", "",
            machine_note(table, a.reference), "", against_note(table, a.reference, a.margin)])
        budget_figure(table, rep, a.reference)
        # the reference is named, or found when the table holds one budget with the protocol's sizes
        must = {"quality_cost": table, "against_protocol": against} if (
            a.reference is not None or reference_budget(table) is not None) else {"quality_cost": table}
        empty = [name for name, t in must.items() if t.empty]
        if a.strict and empty:
            C.relabel_reports([rep], *[d.split("=", 1)[1] for d in a.dirs])
            raise SystemExit(f"{rep}: {' and '.join(f'{name} has no rows' for name in empty)} (--strict)")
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
        left = sorted(set(tables["cells"]["algo"]) & set(C.IMPL_VARIANTS))
        gain_note = []
        if a.gains:
            tables = {**tables, **variant_gains(tables["pairs"])}
            gain_note = ["`gains`: online minus frozen-prefix on each side, `delta` = variant gain - base gain, paired "
                         "by algorithm, stream and seed; the interval over source blocks is descriptive. `gain_cells` "
                         "is its per-(algorithm, stream) level."]
        # a reading other than the default one goes to a folder of its own: the plan's tables stay as they are
        rep = _save(a.variant, "variant" if a.metric == METRIC else f"variant_{a.metric}", tables, [
            f"The runs of this dir beside the runs of `{a.base}` with the same algorithm, stream, arm and seeds; "
            f"`delta` = this dir minus the base, on `{a.metric}`. The two dirs are meant to differ in "
            f"`{a.differs_in}` alone: a pair whose runs do not differ in it, or that differ in another protocol "
            "field, is listed in `pairs` with its status and is in no mean.",
            "`cells`: per (algorithm, stream, arm), over the ok pairs; `groups`: in a source block, each algorithm's "
            "cells averaged first, then the algorithms, then the blocks, with a Student interval over the blocks. "
            "Descriptive: no test is declared on this reading."
            + (f" `groups` leaves out the implementation variants {', '.join(f'`{v}`' for v in left)} "
               "(`_common.IMPL_VARIANTS`): each is read here against its own run in the base dir, never beside the "
               "protocol algorithms; `pairs` and `cells` list them." if left else ""),
            "`summary` counts the pairs by status and the runs only one dir holds. `n_no_reading`: pairs of which "
            "one run has no value of the reading. `n_base_only`: ok runs of the base, on the streams this dir "
            "attempted, with no ok run of this dir beside them (a failed job, a stream lost to failures); a stream "
            "this dir never started is not seen.", *gain_note])
        s = tables["summary"].iloc[0]
        if a.strict and (s["n_ok"] == 0 or s["n_protocol_differs"] > 0):
            C.relabel_reports([rep], a.base, a.variant)
            raise SystemExit(f"{rep}: {int(s['n_ok'])} ok pairs, {int(s['n_protocol_differs'])} pairs that differ in "
                             f"another protocol field, {int(s['n_no_reading'])} without a reading (see pairs.csv)")
        if a.strict and a.gains and tables["gains"].empty:
            C.relabel_reports([rep], a.base, a.variant)
            raise SystemExit(f"{rep}: no cell with both arms on both sides (--gains --strict)")
    elif a.command == "inheritance":
        for d in (a.dir, a.base):                   # before anything is written: a mistyped dir makes no report
            if d is not None and not (Path(d) / "runs.jsonl").exists():
                raise SystemExit(f"{d} has no runs.jsonl: there is nothing to read")
        table = inheritance_table(ok_runs(a.dir), ok_runs(a.base) if a.base is not None else None)
        rep = _save(a.dir, "inheritance", {"inheritance": table}, [
            "How the children of the evolutionary sampler came about under child_init inherit, per algorithm and "
            "stream group: set in place on a copy of the parent's model (`n_in_place`) or built anew "
            "(`n_fresh`, with each `reasons` entry and its count); `inert` names the parameters a child changed "
            "without effect on the copied state. `share_in_place` is NaN when no evolutionary child was logged. "
            "`error_share` (share of member evaluations that raised) and `wall_s` cover all runs of the cell; with "
            "--base, `n_matched` counts the runs that have a base run, `error_share_matched` and `wall_s_matched` "
            "cover those runs only, and `base_error_share`, `base_wall_s` the base's over the same runs: compare "
            "`error_share_matched` with `base_error_share`; `wall_ratio` = `wall_s_matched` / `base_wall_s`. "
            "No score is read."])
        unmatched = a.base is not None and not table.empty and int(table["n_matched"].sum()) == 0
        if a.strict and (table.empty or unmatched):
            C.relabel_reports([rep], *[d for d in (a.dir, a.base) if d is not None])
            raise SystemExit(f"{a.dir}: no run under child_init inherit (--strict)" if table.empty else
                             f"{a.dir}: no run matched a run of --base {a.base} (--strict)")
    elif a.command == "diversity":
        tables = diversity_tables(a.out_dir, a.workers)
        rep = _save(a.out_dir, "diversity", tables, [
            "Per run, from its member log, on the evaluation windows (from `tail_from`): `unique_active_*`, the "
            "distinct configurations among the active members of a window; `admitted_duplicate_rate`, the share of "
            "challengers admitted (active on the next window) whose configuration an active member of the window "
            "they were challenged on already held; `admitted_novel_rate`, the share admitted with a configuration "
            "that window's active set did not hold. Configurations are compared on their constructor arguments "
            "(floats to 12 significant digits), never on the sampler's coordinates. A challenger of the last "
            "window has no next window and is counted in `n_unresolved`, in neither rate. `cells`: the mean over a "
            "cell's runs; `groups`: the mean over cells, per procedure and stream group. Descriptive: no interval, "
            "no test."])
        if a.strict and tables["runs"].empty:
            C.relabel_reports([rep], a.out_dir)
            raise SystemExit(f"{a.out_dir}: no ok run with a member log to read (--strict)")
    elif a.command == "same-identity":
        for d in (a.variants, a.designs):           # before anything is written: a mistyped dir makes no report
            if not (Path(d) / "runs.jsonl").exists():
                raise SystemExit(f"{d} has no runs.jsonl: there is nothing to pair")
        designs, variants = ok_runs(a.designs), ok_runs(a.variants)
        for d, runs in ((a.designs, designs), (a.variants, variants)):
            if a.metric not in runs:
                raise SystemExit(f"--metric {a.metric}: no ok run of {d} carries it")
        attempted = run_rows(a.designs)
        arms = set(attempted["arm"]) if "arm" in attempted else set()
        pairs = same_identity_pairs(designs, variants, a.metric, arms)
        windows = [prediction_windows(d, pairs[c], pairs["arm"]) for d, c in ((a.variants, "fold"),
                                                                              (a.designs, "variant_of"))]
        tables = same_identity_tables(same_predictions(pairs, *windows))
        unread = sorted({arm for f, arm in zip(variants["fold"], variants["arm"])
                         if same_identity_design(f) is not None} - arms)
        rep = _save(a.variants, "same_identity" if a.metric == METRIC else f"same_identity_{a.metric}", tables,
                    same_identity_note(tables["pairs"], a.designs, a.metric, unread))
        status = pairs["status"].astype(str)
        n_ok = int(((status == "ok") & ~pairs["algo"].isin(list(C.IMPL_VARIANTS))).sum())
        n_differ = int(status.str.startswith("protocol differs").sum())
        checked = tables["pairs"][tables["pairs"]["status"] != NO_DESIGN]
        _, n_other, n_unlogged = _prediction_counts(checked["same_predictions"])
        if a.strict and (n_ok == 0 or n_differ > 0 or n_other > 0):
            C.relabel_reports([rep], a.variants, a.designs)
            raise SystemExit(f"{rep}: {n_ok} ok pairs of protocol algorithms, {n_differ} pairs that differ in "
                             f"another protocol field, {n_other} pairs whose predictions differ, {n_unlogged} not "
                             f"logged, {int((status == 'no reading').sum())} without a reading, "
                             f"{int((status == NO_DESIGN).sum())} variant runs without a design run (see pairs.csv)")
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
            "same-identity variant is read here on its own, not beside its design: `readings_v2 same-identity` reads "
            "it beside its design's runs in another dir (in the run plan, e3_mechanism_v2's). "
            "Intervals redraw the realisations."
            + (f" The three tables leave out the implementation variants {', '.join(f'`{v}`' for v in left)} "
               "(`_common.IMPL_VARIANTS`): none is read beside the protocol algorithms." if left else "")])
    read = {"replay": lambda: [a.out_dir], "factors": lambda: [a.out_dir],
            "scaling": lambda: [a.rolling, a.prefix], "criterion": lambda: [a.silhouette, a.signals],
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs], "variant": lambda: [a.base, a.variant],
            "same-identity": lambda: [a.variants, a.designs],
            "inheritance": lambda: [d for d in (a.dir, a.base) if d is not None],
            "diversity": lambda: [a.out_dir],
            "freeze": lambda: [a.online, *[d.split("=", 1)[1] for d in a.dirs]]}[a.command]()
    C.relabel_reports([rep], *read)
    print(rep)


if __name__ == "__main__":
    main()
