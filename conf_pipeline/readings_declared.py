"""Readings of the analysis declared before the runs (conf_pipeline/campaigns/declared_v2.json).

    python -m conf_pipeline.readings_declared primary --out-dir conf_pipeline/out/e3_mechanism_v2
    python -m conf_pipeline.readings_declared sources --out-dir conf_pipeline/out/full_v2
    python -m conf_pipeline.readings_declared reference --out-dir conf_pipeline/out/full_v2
    python -m conf_pipeline.readings_declared headroom-probe --out-dir conf_pipeline/out/headroom_probe_v2

``primary``: every primary contrast of the families whose campaign made ``--out-dir``, at the family's
unit of inference (the source block), with an exact sign-flip test, Holm's correction within the family,
a t interval, and the value of every unit. The tables go under
``<out-dir>/report/readings_declared/primary/``. ``--exploratory`` reads a dir that was not made under
the declared file, or under another one (``--declared``), and writes under
``<out-dir>/report/exploratory/primary/`` instead: such a reading is never a declared one.

``sources``: which real source blocks the declared rule (``informative_source``) calls informative, from
``<out-dir>/label_reach.jsonl`` (read by ``label_reach.read_rows``, as ``robustness`` reads it); the tables go
under ``.../sources/``, and the summary records by which code the file was written and whether that is the
code of the dir's runs (``code_record``).

``headroom-probe``: the cells of the declared headroom rule (its anchor and metric) on a dir made to choose its
two thresholds, under every pair of ``--gaps`` x ``--ceilings`` and under the declared pair, each cell filtered
on every replicate the dir holds (the split ``none``): per (algorithm, stream) the gap, its replicates and the
top arm (``cells``), per pair the cells, source blocks and algorithms let in (``grid``). It informs the thresholds
and tests nothing; the tables go under ``.../headroom-probe/``, and a dir without an ok run of both anchor arms is
refused, with nothing written. The plan reads the probe with ``--exploratory``
(``build_v2.plan`` says why): the anchor, the metric and the declared pair are those of the file read, and the
notes say under which declared file the dir was made.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from . import _common as C
from . import analysis_support as AS
from . import declared as D
from . import inference as I

UNIT_COLS = ["family", "contrast", "unit", "delta", "n_algorithms"]
#: ``n_windows_total`` and ``n_single_class_stream`` count the whole stream (its fold row), ``n_windows`` the
#: windows read in the region.
SOURCE_FOLD_COLS = ["fold", "block", "status", "n_windows_total", "n_single_class_stream", "n_windows", "method",
                    "value"]
_SOURCE_FOLD_INTS = ("n_windows_total", "n_single_class_stream", "n_windows")
#: The plan step that writes ``label_reach.jsonl`` (``build_v2.plan``).
LABEL_REACH_STEP = "label reach of the real streams"
SOURCE_BLOCK_COLS = ["block", "n_folds", "folds", "status", "value", "min_ari", "informative"]
#: How the streams of one source block combine into the block's value.
BLOCK_RULES: tuple[str, ...] = ("mean", "max")
#: ``informative_source.method`` beside the methods of ``benchmark.evaluation.label_reach``: per stream, the best.
BEST_METHOD = "best"
RULE_KEYS = ("method", "representation", "block_rule", "min_ari", "from_window", "folds", "protocol")
_EPS = 1e-12


def unit_values(tw: pd.DataFrame, family: dict) -> pd.DataFrame:
    """One row per (contrast, unit) of ``family``: ``a - b`` on the family's stream group, one value per
    source block (``analysis_support.aggregate_contrast``'s ``blocks``: a block's variants are averaged
    first, then its algorithms weighted equally)."""
    if family["unit"] != "block":
        raise SystemExit(f"family {family['name']}: unit {family['unit']!r} is not read here, only 'block'")
    column = AS.METRICS[family["metric"]]
    rows = []
    for a, b in family["contrasts"]:
        blocks = AS.aggregate_contrast(AS.paired_contrast(tw, a, b, column))["blocks"]
        if not len(blocks):
            continue
        for _, r in blocks[blocks["group"] == family["group"]].iterrows():
            rows.append({"family": family["name"], "contrast": f"{a}-{b}", "unit": r["block"],
                         "delta": float(r["delta"]), "n_algorithms": int(r["n_algorithms"])})
    return pd.DataFrame(rows, columns=UNIT_COLS)


def primary_table(units: pd.DataFrame, family: dict) -> pd.DataFrame:
    """One row per declared contrast of ``family``, in the declared order: the number of units, their
    mean with a t interval, the units above and below zero, the exact sign-flip ``p``, the smallest
    ``p`` this number of units allows (``p_min``), Holm's adjustment within the family (``p_holm``),
    whether a rejection at the family's ``alpha`` is attainable at all, and whether the contrast is
    rejected (``p_holm <= alpha``).

    The family is what was declared before the runs, so Holm's number of tests is the number of
    declared contrasts, not the number that have data: a contrast without a value counts in the
    correction as a test with p = 1. Its own row keeps ``p`` NaN, ``p_holm`` None and ``rejected``
    False. ``attainable`` applies the same correction to the ``p_min`` of every declared contrast (1
    where a contrast has no value): a row is attainable when its adjusted ``p_min`` is at most
    ``alpha``, never for a row without a value. A rejected contrast is therefore always attainable."""
    from .robustness import holm

    rows = []
    for a, b in family["contrasts"]:
        name = f"{a}-{b}"
        values = units.loc[units["contrast"] == name, "delta"].tolist() if len(units) else []
        test = I.sign_flip_exact(values, family["alternative"])
        mean, low, high = I.t_interval(values)
        rows.append({"family": family["name"], "contrast": name, "n_units": test["n"], "mean": mean,
                     "t_low": low, "t_high": high, "n_above_0": int(sum(v > 0 for v in values)),
                     "n_below_0": int(sum(v < 0 for v in values)), "p": test["p"], "p_min": test["p_min"]})
    out = pd.DataFrame(rows)
    has_value = [p == p for p in out["p"]]
    alpha = float(family["alpha"])
    adjusted = holm([p if ok else 1.0 for p, ok in zip(out["p"], has_value)])
    adjusted = [p if ok else None for p, ok in zip(adjusted, has_value)]
    best = holm([pm if ok else 1.0 for pm, ok in zip(out["p_min"], has_value)])
    out["p_holm"] = pd.Series(adjusted, dtype=object)
    out["attainable"] = [bool(ok and pm <= alpha) for pm, ok in zip(best, has_value)]
    out["rejected"] = [bool(p is not None and p <= alpha) for p in adjusted]
    return out


def _check_rule(rule: dict) -> None:
    from benchmark.evaluation import label_reach as LR

    lack = [k for k in RULE_KEYS if k not in rule]
    if lack:
        raise SystemExit(f"informative_source lacks {lack}")
    if rule["method"] not in (*LR.METHODS, BEST_METHOD):
        raise SystemExit(f"informative_source: method {rule['method']!r} is not one of {(*LR.METHODS, BEST_METHOD)}")
    if rule["representation"] not in LR.REPRESENTATIONS:
        raise SystemExit(f"informative_source: representation {rule['representation']!r} is not one of "
                         f"{LR.REPRESENTATIONS}")
    if rule["block_rule"] not in BLOCK_RULES:
        raise SystemExit(f"informative_source: block_rule {rule['block_rule']!r} is not one of {BLOCK_RULES}")


def _protocol_problems(fold_rows: dict[str, dict], rule: dict, reading_rows: list[dict] = ()) -> list[str]:
    """Where a stream of ``label_reach.jsonl`` was read under another h, cap or scaling than the rule states.
    Checked on the stream's fold row and on its reading rows (once per stream and field); a reading row
    without one of the keys is not refused for it."""
    want = rule["protocol"]
    out = []
    for fold, row in sorted(fold_rows.items()):
        scaling = C.stream_scaling_of(fold, want["stream_scaling"])
        window = C.scaling_window(want["scaling_window"], want["h"]) if scaling != "none" else None
        for key, expected in (("h", want["h"]), ("n_samples_cap", want["n_samples"]), ("stream_scaling", scaling),
                              ("scaling_window", window)):
            if row.get(key) != expected:
                out.append(f"{fold}: {key} is {row.get(key)!r}, the declared protocol says {expected!r}")
            bad = [r[key] for r in reading_rows if r.get("fold") == fold and key in r and r[key] != expected]
            if bad:
                out.append(f"{fold}: {key} is {bad[0]!r} on its reading rows, the declared protocol says "
                           f"{expected!r}")
    return out


def source_table(rows: list[dict], rule: dict) -> dict[str, pd.DataFrame]:
    """Which real source blocks ``rule`` (the declared ``informative_source``) calls informative.

    ``rows``: the rows of ``label_reach.jsonl`` as ``conf_pipeline.label_reach.read_rows`` returns them (the
    readings a ``restart`` row cuts are gone before this function drops the rows that are not readings). Per stream of
    ``rule["folds"]`` (``folds``): the mean ARI of the rule's method on the rule's representation over the
    windows from ``from_window`` on (with ``best``, the method whose mean is highest; ties go to the first in
    name order). Per source block (``blocks``): the mean or the maximum of its streams (``block_rule``) and
    whether it reaches ``min_ari``. A block with a stream that was not read, or that has no reading in the
    region, or with fewer windows read than the region holds less the single-class ones, is ``incomplete``: its value is over the streams read and it is neither informative nor not.
    ``summary``: the blocks, those complete and those informative. A stream read under another h, cap or
    scaling than ``rule["protocol"]`` is refused."""
    from .label_reach import dedup_readings

    _check_rule(rule)
    wanted = list(rule["folds"])
    fold_list = [r for r in rows if r.get("kind") == "fold" and r.get("fold") in wanted]
    twice = sorted({r["fold"] for r in fold_list if sum(q["fold"] == r["fold"] for q in fold_list) > 1})
    if twice:
        raise SystemExit(f"label_reach.jsonl has more than one fold row for {', '.join(twice)}")
    fold_rows = {r["fold"]: r for r in fold_list}
    reading_rows = [r for r in rows if r.get("kind", "reading") == "reading" and r.get("fold") in fold_rows]
    problems = _protocol_problems(fold_rows, rule, reading_rows)
    if problems:
        raise SystemExit("label_reach.jsonl was not read under the declared protocol: " + "; ".join(problems))
    start = int(rule["from_window"])
    # a resumed write repeats rows: of the rows of one (stream, window, method, representation) the last stands
    readings = pd.DataFrame([r for r in dedup_readings(reading_rows)
                             if r.get("representation") == rule["representation"] and int(r["window"]) >= start],
                            columns=["fold", "window", "method", "ari"])
    readings["ari"] = pd.to_numeric(readings["ari"], errors="coerce")
    per = readings.dropna(subset=["ari"]).groupby(["fold", "method"], sort=True)["ari"].agg(["mean", "count"])
    rows_of = readings.groupby(["fold", "method"], sort=True).size()
    read = set(per.index.get_level_values(0)) if len(per) else set()
    folds = []
    for fold in wanted:
        row = {"fold": fold, "block": C.source_block(fold), "status": "ok", "n_windows_total": None,
               "n_single_class_stream": None, "n_windows": 0, "method": None, "value": math.nan}
        if fold not in fold_rows:
            row["status"] = "not read"
        else:
            row.update(n_windows_total=int(fold_rows[fold]["n_windows"]),
                       n_single_class_stream=int(fold_rows[fold]["n_single_class"]))
            mine = per.loc[fold] if fold in read else None
            if mine is not None and rule["method"] != BEST_METHOD:
                mine = mine[mine.index == rule["method"]]
            if mine is None or mine.empty:
                row["status"] = f"no reading from window {start} on"
            else:
                method = mine["mean"].idxmax()
                need = row["n_windows_total"] - start - row["n_single_class_stream"]
                n_rows = int(rows_of.get((fold, method), 0))
                if n_rows < need:
                    row["status"] = f"readings missing: {n_rows} of at least {need} windows from window {start} on"
                else:
                    row.update(method=method, value=float(mine.loc[method, "mean"]),
                               n_windows=int(mine.loc[method, "count"]))
        folds.append(row)
    ft = pd.DataFrame(folds, columns=SOURCE_FOLD_COLS)
    for col in _SOURCE_FOLD_INTS:        # integers in the CSV and the markdown, empty where the stream was not read
        ft[col] = pd.Series([None if r[col] is None else int(r[col]) for r in folds], index=ft.index, dtype=object)
    blocks = []
    for block, g in ft.groupby("block", sort=True):
        ok = g[g["status"] == "ok"]
        complete = len(ok) == len(g)
        value = math.nan
        if len(ok):
            value = float(ok["value"].mean() if rule["block_rule"] == "mean" else ok["value"].max())
        gaps = "; ".join(f"{f} ({s})" for f, s in zip(g["fold"], g["status"]) if s != "ok")
        blocks.append({"block": block, "n_folds": int(len(g)), "folds": ";".join(g["fold"]),
                       "status": "ok" if complete else f"incomplete: {gaps}", "value": value,
                       "min_ari": float(rule["min_ari"]),
                       "informative": bool(value >= float(rule["min_ari"]) - _EPS) if complete else None})
    bt = pd.DataFrame(blocks, columns=SOURCE_BLOCK_COLS)
    bt["informative"] = pd.Series([b["informative"] for b in blocks], index=bt.index, dtype=object)
    yes = sorted(b["block"] for b in blocks if b["informative"] is True)
    no = sorted(b["block"] for b in blocks if b["informative"] is False)
    summary = pd.DataFrame([{
        "n_blocks": len(blocks), "n_complete": len(yes) + len(no), "n_informative": len(yes),
        "informative": ";".join(yes), "not_informative": ";".join(no), "method": rule["method"],
        "representation": rule["representation"], "block_rule": rule["block_rule"],
        "min_ari": float(rule["min_ari"]), "from_window": start}])
    return {"summary": summary, "blocks": bt, "folds": ft}


#: The reference constructions of the ``reference`` reading: name -> whether the configurations taken from
#: the tuned runs are among the candidates.
BLOCKED_CONSTRUCTIONS: dict[str, bool] = {"blocked": True, "blocked_without_tuned": False}
#: The published reference: selected on the whole region and read on it (``oracle_static``).
CURRENT = "current"
#: The published reference read on the reporting blocks of the cells that have a ``blocked`` reference: the
#: same windows and the same cells as the blocked constructions, so that what stands between its rows and
#: theirs is the reference alone.
CURRENT_ON_REPORTING = "current_on_reporting_blocks"
REFERENCE_ARM = "oracle_static"
REFERENCE_SUMMARY_COLS = ["construction", "n_cells", "n_ok", "n_too_short", "n_other", "block_windows",
                          "min_blocks_per_half", "from_window"]
#: The columns of ``analysis_support.aggregate_contrast`` that count the points two paired runs share. Under the
#: blocked constructions an arm is set against one number, no window is paired with a window of the reference,
#: and these columns are left empty rather than filled with a zero that was never read.
UNPAIRED_COLS = ("n_point_identical", "n_point_differs", "n_point_undetermined")
#: What the ``reference`` table says of the published configuration inside the sweep's own runs, and the columns
#: of the table that averages it (``selection_table``).
PUBLISHED_COLS = ["published_config_id", "published_report_value", "selection_cost"]
SELECTION_COLS = ["construction", "group", "n_cells", "n_same_configuration", "n_blocks", "selection_cost", "t_low",
                  "t_high"]


def published_on_reporting(sweep_win: pd.DataFrame, published: dict, start: int, block: int, column: str) -> dict:
    """``{(algo, fold): value}``: the sweep's own mean of ``column``, over the reporting blocks of windows, of the
    configuration the published reference uses (``published``: ``{(algo, fold): config_id}``). The windows are
    those ``robustness.blocked_reference`` reports on, pooled the same way; a pair whose published
    configuration has no reading there is absent."""
    from . import robustness as R

    if not published or sweep_win.empty:
        return {}
    df = sweep_win[["algo", "fold", "config_id", "window", column]].copy()
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df["window"] = pd.to_numeric(df["window"], errors="coerce")
    df = df[(df["window"] >= int(start)) & (R.block_half(df["window"], start, block) == R.REPORT_HALF)].dropna(subset=[column])
    means = df.groupby(["algo", "fold", "config_id"])[column].mean()
    return {(a, f): float(means[(a, f, c)]) for (a, f), c in published.items() if (a, f, c) in means.index}


def selection_table(reference: pd.DataFrame) -> pd.DataFrame:
    """Per construction and stream group (``SELECTION_COLS``): the mean ``selection_cost`` of the cells that have
    one, a source block's algorithms averaged first (its streams within an algorithm before that), then the
    blocks; the cells whose published configuration is the very one the construction picks (cost 0 by
    construction); a Student interval over the blocks, descriptive."""
    rows = []
    have = reference[reference["selection_cost"].notna()] if len(reference) else reference
    for construction, g in (have.groupby("construction", sort=False) if len(have) else ()):
        g = g.assign(group=g["fold"].map(C.stream_group), block=g["fold"].map(C.source_block))
        per_algo = g.groupby(["group", "block", "algo"], sort=True)["selection_cost"].mean()
        blocks = per_algo.groupby(["group", "block"], sort=True).mean().reset_index()
        for group in [*C.STREAM_GROUPS, "all"]:
            bs = blocks if group == "all" else blocks[blocks["group"] == group]
            cs = g if group == "all" else g[g["group"] == group]
            if bs.empty:
                continue
            mean, low, high = I.t_interval(bs["selection_cost"].tolist())
            rows.append({"construction": construction, "group": group, "n_cells": int(len(cs)),
                         "n_same_configuration": int((cs["published_config_id"] == cs["config_id"]).sum()),
                         "n_blocks": int(len(bs)), "selection_cost": mean, "t_low": low, "t_high": high})
    return pd.DataFrame(rows, columns=SELECTION_COLS)


def reference_tables(tw: pd.DataFrame, sweep_win: pd.DataFrame, rule: dict, n_boot: int = 2000,
                     boot_seed: int = 0, level: float = 0.95, published: dict | None = None) -> dict[str, pd.DataFrame]:
    """Every arm of ``rule["arms"]`` against the static reference under four constructions, on the streams of
    ``rule["folds"]``: ``current`` (the published one: ``arm - oracle_static`` on every tail window,
    ``analysis_support.paired_contrast``), ``blocked`` and ``blocked_without_tuned``
    (``robustness.blocked_reference`` with and without the configurations taken from the tuned runs; the arm
    is then read on the reporting blocks only, the windows the reference was not picked on), and
    ``current_on_reporting_blocks`` (the published reference again, paired as ``current`` is, but on the
    reporting blocks and on the cells that have a ``blocked`` reference: the windows and the cells the blocked
    constructions read, so that the difference between its rows and theirs is the reference alone and the same
    for every arm, where ``current`` differs from them by the windows and the streams as well).

    ``tw``: ``analysis_support.tail_windows``; ``sweep_win``: ``robustness.load_sweep_measures``. Tables:
    ``reference`` (per construction and (algo, fold): the configuration, the reading it was picked on, the
    one it reports, the blocks in each half, the status), ``cells``, ``blocks`` and ``groups``
    (``analysis_support.aggregate_contrast`` of ``arm - reference`` per construction and arm: a replicate of
    the arm against the one reading of the reference: the reference's own noise is in no standard error, the
    window counts are the arm's reporting windows, and ``UNPAIRED_COLS`` are empty) and ``summary`` (the
    (algorithm, stream) cells with a reference, left out for a region too short, left out for another reason).

    ``published`` (``{(algo, fold): config_id}``, the configuration the published reference uses) adds
    ``PUBLISHED_COLS`` to ``reference``: the SWEEP's own reading of that configuration on the reporting blocks
    (``published_on_reporting``) and ``selection_cost``, that reading minus the construction's ``report_value``.
    Both numbers come from the sweep's runs on the same windows, so the cost holds no difference between a
    rerun and the sweep's run. Under ``blocked`` it is not negative when the two configurations are read on the
    same windows (the published one is the best over both halves, the blocked one over the selecting half), and
    it tends to overstate what the published configuration gains on the reporting blocks from having been
    picked on them too; under ``blocked_without_tuned`` it also holds what the tuned configurations add, and can
    be negative. ``selection`` (``selection_table``) averages it per stream group."""
    from . import robustness as R

    column = AS.METRICS["ari"]
    folds, start, block = list(rule["folds"]), int(rule["from_window"]), int(rule["block_windows"])
    tw = tw[tw["fold"].isin(folds)] if len(tw) else tw
    sweep_win = sweep_win[sweep_win["fold"].isin(folds)] if len(sweep_win) else sweep_win
    refs, levels, summary = [], {"cells": [], "blocks": [], "groups": []}, []

    def keep(agg, construction, arm, paired=True):
        for name, store in levels.items():
            df = agg[name]
            if not len(df):
                continue
            if not paired:
                df = df.assign(**{c: float("nan") for c in UNPAIRED_COLS if c in df})
            store.append(df.assign(construction=construction, arm=arm))

    for arm in rule["arms"]:
        if len(tw) and {arm, REFERENCE_ARM} <= set(tw["arm"]):
            keep(AS.aggregate_contrast(AS.paired_contrast(tw, arm, REFERENCE_ARM, column), n_boot=n_boot,
                                       boot_seed=boot_seed, level=level), CURRENT, arm)
    report_tw = tw[(tw["window"] >= start) & (R.block_half(tw["window"], start, block) == R.REPORT_HALF)] if len(tw) else tw
    on_reporting = published_on_reporting(sweep_win, published or {}, start, block, column)
    for construction, incumbents in BLOCKED_CONSTRUCTIONS.items():
        ref = R.blocked_reference(sweep_win, start, block, int(rule["min_blocks_per_half"]), incumbents, column)
        cells = list(zip(ref["algo"], ref["fold"]))
        ref["published_config_id"] = pd.Series([(published or {}).get(k) for k in cells], index=ref.index, dtype=object)
        ref["published_report_value"] = [on_reporting.get(k, float("nan")) for k in cells]
        ref["selection_cost"] = (ref["published_report_value"] - ref["report_value"]).where(ref["status"] == "ok")
        refs.append(ref.assign(construction=construction))
        short = ref["status"].str.startswith("region too short")
        summary.append({"construction": construction, "n_cells": int(len(ref)), "n_ok": int((ref["status"] == "ok").sum()),
                        "n_too_short": int(short.sum()), "n_other": int((~short & (ref["status"] != "ok")).sum()),
                        "block_windows": block, "min_blocks_per_half": int(rule["min_blocks_per_half"]),
                        "from_window": start})
        value = {(a, f): v for a, f, v, s in zip(ref["algo"], ref["fold"], ref["report_value"], ref["status"]) if s == "ok"}
        for arm in rule["arms"]:
            sub = report_tw[report_tw["arm"] == arm] if len(report_tw) else report_tw
            if not len(sub):
                continue
            runs = (sub.dropna(subset=[column]).groupby(["algo", "fold", "seed", "model_seed"], dropna=False, sort=True)[column]
                    .agg(a_mean="mean", n_common="size").reset_index())
            runs = runs[[(a, f) in value for a, f in zip(runs["algo"], runs["fold"])]]
            if not len(runs):
                continue
            runs["delta"] = runs["a_mean"] - [value[(a, f)] for a, f in zip(runs["algo"], runs["fold"])]
            runs["group"] = runs["fold"].map(C.stream_group)
            runs["block"] = runs["fold"].map(C.source_block)
            keep(AS.aggregate_contrast(runs, n_boot=n_boot, boot_seed=boot_seed, level=level), construction, arm,
                 paired=False)
        if construction == "blocked":
            # the published reference on the very windows and cells this construction reads
            like = report_tw[[(a, f) in value for a, f in zip(report_tw["algo"], report_tw["fold"])]] if len(report_tw) else report_tw
            for arm in rule["arms"]:
                if len(like) and {arm, REFERENCE_ARM} <= set(like["arm"]):
                    keep(AS.aggregate_contrast(AS.paired_contrast(like, arm, REFERENCE_ARM, column), n_boot=n_boot,
                                               boot_seed=boot_seed, level=level), CURRENT_ON_REPORTING, arm)
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()  # noqa: E731
    lead = ["construction", "arm"]
    out = {"reference": cat(refs)}
    for name, store in levels.items():
        df = cat(store)
        out[name] = df[[*lead, *[c for c in df.columns if c not in lead]]] if len(df) else df
    out["summary"] = pd.DataFrame(summary, columns=REFERENCE_SUMMARY_COLS)
    out["selection"] = selection_table(out["reference"])
    return out


def notes_reference(declared: dict, path: Path, sha256: str, exploratory: bool, rule: dict,
                    level: float = 0.95) -> list[str]:
    notes = D.head_lines(declared, exploratory)
    notes += [
        f"The static reference read without the windows it was picked on. Declared file: {D.shown(path)} "
        f"(SHA-256 {sha256}).",
        f"`{CURRENT}`: the published reference (the arm `{REFERENCE_ARM}`), the swept configuration with the best "
        "tail mean, rerun and read on the same windows: on a real stream it is picked on the windows it reports, "
        "and a deterministic algorithm's rerun is the very run it was picked on. Here `delta` is the arm minus "
        "that rerun on every tail window the two read, paired as every contrast of the reports is.",
        f"`blocked` and `blocked_without_tuned`: the windows from {rule['from_window']} on are cut into blocks of "
        f"{rule['block_windows']}; the blocks at even positions (the first one included) pick the configuration, "
        "those at odd positions report it, and under these two constructions an arm is read on the reporting "
        "blocks only. `blocked_without_tuned` leaves the configurations taken from the tuned runs out of the "
        "candidates. Here `delta` is a run of the arm, on its reporting windows, minus ONE number: the "
        "reference's mean over the reporting windows (`report_value`: every window weighs the same, and the "
        "windows of every seed the sweep ran are pooled). The standard error, the replicate count and the "
        "interval are the arm's alone: the reference's own noise is in none of them. `n_common` and "
        "`n_pair_windows` count the arm's reporting windows, and the point-support columns are empty, since no "
        "window is paired with a window of the reference.",
        f"`{CURRENT_ON_REPORTING}`: the published reference once more, paired with the arm as `{CURRENT}` is, but "
        "on the reporting blocks only and on the (algorithm, stream) cells that have a `blocked` reference. It "
        "reads the very windows and cells `blocked` reads, so the difference between its rows and the `blocked` "
        "rows is the reference alone, the same for every arm. For an algorithm that takes no model seed that "
        "difference is what the published reference loses when it is not read where it was picked (0 when both "
        "pick the same configuration). For an algorithm that takes a model seed it also holds the difference "
        "between the rerun of the published configuration and the sweep's own run of the configuration `blocked` "
        "picks, which is not zero even when the two are one configuration: `blocked` is read on the sweep's runs, "
        f"this construction on the rerun. The rows of `{CURRENT}` differ from the blocked ones by the windows and "
        "the cells as well, and are not to be set against them for that.",
        "`selection_cost` (in `reference`, averaged in `selection`) answers the same question for every algorithm, "
        "inside the sweep's own runs: `published_report_value` is the sweep's reading, on the reporting blocks, of "
        "the configuration the published reference uses, and `selection_cost` is that reading minus the "
        "`report_value` of the construction. No rerun enters it, so it is 0 wherever the published configuration "
        "is the one the construction picks (`n_same_configuration`). Under `blocked` it is not negative when the "
        "two configurations are read on the same windows: the published one is the best over both halves, the "
        "blocked one the best over the selecting half. It then holds what the published configuration gains on "
        "the reporting blocks from having been picked on them too, together with what it gains from having been "
        "picked on both halves, not on one, and so tends to overstate the first. Under `blocked_without_tuned` it "
        "also holds what the tuned configurations add, which that construction leaves out, and it can be "
        "negative. `selection` averages it per stream group, a source block's algorithms first, with a Student "
        "interval over the blocks (95%). Like `cells`, `blocks` and `groups` it is descriptive: under `blocked` "
        "an interval above zero follows from the construction and is no finding.",
        "What the blocks remove and what they leave. A configuration is no longer read on the windows that picked "
        "it, so the optimism of a maximum over the candidates is gone. Neighbouring windows resemble each other, "
        "which is why whole blocks alternate and not single windows; the windows at the edge of a block still "
        "neighbour a window of the other half, and a change of the stream inside the region can leave the two "
        "halves under different regimes. The two halves need not hold the same number of windows (a short last "
        "block, windows with a single class): `reference` gives the blocks of each half.",
        f"A stream needs {rule['min_blocks_per_half']} blocks in each half; `summary` counts the (algorithm, "
        "stream) cells left out for a region too short, and `reference` says why for each. Generated streams are "
        "not read here: their reference is picked on a realisation of its own, apart from the ones the arms run on.",
        "`scaled_default` of an algorithm without a distance parameter is its `default` (the run is skipped as "
        "identical): it reads the default's windows here, so that every arm is read on the same algorithms.",
        "`cells`, `blocks` and `groups` are `arm - reference` (negative: the arm is below the reference), "
        "aggregated as every contrast is: per (algorithm, stream), per source block, per stream group. The "
        f"interval of a cell is a Student interval over its replicates at level {level:g} (`replicates.level`); "
        "the interval of a group mean redraws the source blocks (95%). They are descriptive: no test is declared "
        "on them.",
    ]
    return notes


def cmd_reference(out_dir: Path, rule: dict, level: float = 0.95) -> dict[str, pd.DataFrame]:
    from . import robustness as R

    runs = AS.run_table(out_dir)
    tw = AS.tail_windows(out_dir, runs)
    # an algorithm without a distance parameter has no scaled_default run (it is its default): read the
    # default's windows there, as the contrast report does, so that every arm is read on the same algorithms
    tw, _ = AS.fill_identical_windows(tw)
    from . import report

    oracle = report._read_oracle(out_dir) or {}
    published = {(algo, fold): report._cid(entry.get("config_id")) for algo, by_fold in oracle.items()
                 for fold, entry in (by_fold or {}).items() if entry and entry.get("config_id") is not None}
    sweep_win, _, _ = R.load_sweep_measures(out_dir, columns=(AS.METRICS["ari"],))
    if sweep_win.empty:
        raise SystemExit(f"{Path(out_dir) / 'sweep_windows.jsonl'} is missing or empty: the reference is read from "
                         "the sweep's windows (the campaign's `sweep` stage)")
    return reference_tables(tw, sweep_win, rule, level=level, published=published)


#: The thresholds the grid of ``headroom-probe`` reads unless given (``--gaps``, ``--ceilings``), beside the
#: declared pair.
PROBE_GAPS: tuple[float, ...] = (0.02, 0.05, 0.10)
PROBE_CEILINGS: tuple[float, ...] = (0.80, 0.90, 0.95)
#: ``analysis_support.HEADROOM_COLS`` without what a pair of thresholds decides (``eligible``, ``reason``), and the
#: replicates of the gap (``n_replicates`` runs; ``gap_min`` and ``gap_max``, the gaps of the runs at the extremes).
PROBE_CELL_COLS = ["algo", "fold", "group", "block", "gap", "n_replicates", "gap_min", "gap_max", "top_arm",
                   "top_value"]
#: The campaigns whose contrasts the declared headroom rule filters (``build_v2.CONTRAST_ARGS``), and those of them
#: the probe stands in for (their generated streams): the notes of ``headroom-probe`` read their generated configs.
HEADROOM_CAMPAIGNS: tuple[str, ...] = ("e3_mechanism_v2", "e8_factorial", "full_v2")
PROBED_CAMPAIGNS: tuple[str, ...] = ("e3_mechanism_v2", "e8_factorial")
CAMPAIGNS_DIR = Path(__file__).resolve().parent / "campaigns"
PROBE_GRID_COLS = ["gap", "ceiling", "declared", "group", "n_cells", "n_cells_in", "n_blocks", "n_blocks_in",
                   "n_algorithms_in"]
HEADROOM_RULE_KEYS = ("gap", "ceiling", "split", "anchor", "metric")


def headroom_probe_tables(tw: pd.DataFrame, anchor, metric: str, arms, gaps, ceilings,
                          declared_pair) -> dict[str, pd.DataFrame]:
    """The cells of the headroom rule on ``tw`` (``analysis_support.tail_windows``) under every pair of ``gaps``
    x ``ceilings`` and under ``declared_pair`` (gap, ceiling), each let in or not by
    ``analysis_support.headroom_cells`` on every replicate of ``tw`` (the split ``none``).

    ``cells`` (``PROBE_CELL_COLS``): per (algorithm, stream) that ``anchor[0]`` reads, ``gap`` (``anchor[0] -
    anchor[1]`` on ``metric``, a key of ``analysis_support.METRICS``) and the highest tail mean among ``arms``
    (``top_arm``, ``top_value``), which no threshold changes; ``gap`` is the mean over the cell's replicates
    (``n_replicates``), whose own gaps run from ``gap_min`` to ``gap_max``. ``grid`` (``PROBE_GRID_COLS``): per pair, in
    ascending order (``declared``: the declared pair, one row when a pair of the lists equals it), and per stream
    group, then over every stream (``all``): the cells, the cells let in, their source blocks, the source blocks
    with a cell let in and the algorithms with a cell let in."""
    declared = (float(declared_pair[0]), float(declared_pair[1]))
    pairs = sorted({*((float(g), float(c)) for g in gaps for c in ceilings), declared})
    cells, grid = pd.DataFrame(columns=PROBE_CELL_COLS), []
    for gap, ceiling in pairs:
        hc = AS.headroom_cells(tw, AS.METRICS[metric], gap, ceiling, list(arms), anchor=tuple(anchor))
        cells = hc                                      # the same under every pair
        for group in [*C.STREAM_GROUPS, "all"]:
            sub = hc if group == "all" else hc[hc["group"] == group]
            if sub.empty:
                continue
            kept = sub[sub["eligible"].astype(bool)]
            grid.append({"gap": gap, "ceiling": ceiling, "declared": (gap, ceiling) == declared, "group": group,
                         "n_cells": int(len(sub)), "n_cells_in": int(len(kept)),
                         "n_blocks": int(sub["block"].nunique()), "n_blocks_in": int(kept["block"].nunique()),
                         "n_algorithms_in": int(kept["algo"].nunique())})
    # the gap of each replicate, beside the mean the rule filters on
    pairs = AS.paired_contrast(tw, anchor[0], anchor[1], AS.METRICS[metric]) if len(tw) else pd.DataFrame()
    per = (pairs.dropna(subset=["delta"]).groupby(["algo", "fold"])["delta"].agg(["size", "min", "max"])
           if len(pairs) else pd.DataFrame(columns=["size", "min", "max"]))
    keys = list(zip(cells["algo"], cells["fold"]))
    cells = cells.assign(n_replicates=[int(per.loc[k, "size"]) if k in per.index else 0 for k in keys],
                         gap_min=[float(per.loc[k, "min"]) if k in per.index else math.nan for k in keys],
                         gap_max=[float(per.loc[k, "max"]) if k in per.index else math.nan for k in keys])
    return {"cells": cells[PROBE_CELL_COLS].reset_index(drop=True),
            "grid": pd.DataFrame(grid, columns=PROBE_GRID_COLS)}


def cmd_headroom_probe(out_dir: Path, rule: dict, gaps, ceilings) -> tuple[dict[str, pd.DataFrame], list[str], list]:
    """``headroom_probe_tables`` of ``out_dir``'s ok runs under the declared headroom ``rule``, the ceiling checked
    over ``report.ceiling_arms`` of the arms of their tail windows (``analysis_support.tail_windows``): every arm of
    a contrast of ``report.CONTRASTS`` both of whose arms are among them, as ``report --contrasts`` checks it; with
    those arms and the data seeds the runs read (``data_seed`` of their rows). A dir without an ok run of each anchor
    arm has no cell to read and is refused (``SystemExit``)."""
    from .report import ceiling_arms

    runs = AS.run_table(out_dir)
    have = set(runs.loc[runs["status"] == "ok", "arm"]) if len(runs) else set()
    lack = [arm for arm in rule["anchor"] if arm not in have]
    if lack:
        raise SystemExit(f"{out_dir} holds no ok run of {' or '.join(lack)}, an arm of the declared anchor: there is "
                         "no cell to read, and nothing is written")
    tw, _ = AS.fill_identical_windows(AS.tail_windows(out_dir, runs))
    arms = ceiling_arms(tw["arm"]) if len(tw) else []
    seeds = sorted({int(s) for s in runs.get("data_seed", pd.Series(dtype=object)) if s is not None and s == s})
    tables = headroom_probe_tables(tw, rule["anchor"], rule["metric"], arms, gaps, ceilings,
                                   (rule["gap"], rule["ceiling"]))
    return tables, arms, seeds


def made_under_line(out_dir: Path, sha256: str) -> str:
    """Under which declared analysis the campaign that made ``out_dir`` ran, beside the file read here
    (``sha256``): after a decision the two differ, and an exploratory reading of the dir says so."""
    import json

    manifest = Path(out_dir) / D.CAMPAIGN_MANIFEST
    ref = ((json.loads(manifest.read_text(encoding="utf-8")).get("config") or {}).get("declared_analysis")
           if manifest.exists() else None)
    if not ref:
        return ("The dir names no declared analysis (it has no campaign manifest, or one written before the analysis "
                "was declared).")
    if ref.get("sha256") == sha256:
        return f"The dir was made under the declared file read here: its campaign names {ref.get('file')}."
    return (f"The dir was made under another declared analysis than the one read here: its campaign names "
            f"{ref.get('file')} with SHA-256 {ref.get('sha256')}. The anchor, the metric and the pair marked "
            "`declared` are those of the file read here.")


def _generated(name: str) -> dict:
    """The generated config of campaign ``name`` (``CAMPAIGNS_DIR``; what ``build_v2 --check`` checks against the
    generator), empty when there is none."""
    import json

    path = CAMPAIGNS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _cells_of(cfg: dict):
    """``(fold, n_replicates)`` of every cell a campaign config runs (a scaling twin, read apart, left out)."""
    for g in cfg.get("groups", []):
        for f in g.get("folds", cfg["folds"]):
            if f not in C.TWIN_FOLDS:
                yield f, len(g["tuner_seeds"])


def _span(values) -> str:
    """``a to b`` for consecutive integers, else the values joined; ``none`` for none."""
    v = sorted(values)
    if not v:
        return "none"
    return f"{v[0]} to {v[-1]}" if len(v) > 1 and v == list(range(v[0], v[-1] + 1)) else ", ".join(map(str, v))


def evaluation_data_seeds(names=PROBED_CAMPAIGNS) -> list[int]:
    """The data seeds of the evaluation realisations of the generated streams of the campaigns ``names``, from their
    generated configs (``per_run``: tuner seed + ``_common.DATA_SEED_OFFSET``)."""
    out = set()
    for name in names:
        cfg = _generated(name)
        if cfg and cfg["protocol"].get("data_seed") == C.DATA_SEED_PER_RUN:
            for g in cfg["groups"]:
                if any(C.is_synthetic(f) for f in g.get("folds", cfg["folds"])):
                    out |= {int(s) + C.DATA_SEED_OFFSET for s in g["tuner_seeds"]}
    return sorted(out)


def protocol_line(out_dir: Path) -> str:
    """Whether the protocol the campaign manifest of ``out_dir`` records (``protocol``, what a resume compares),
    ``data_seed`` left out, is the one the campaigns of ``PROBED_CAMPAIGNS`` are generated with now."""
    import json

    from . import manifest as M

    path = Path(out_dir) / D.CAMPAIGN_MANIFEST
    recorded = (json.loads(path.read_text(encoding="utf-8")).get("protocol") if path.exists() else None)
    if not isinstance(recorded, dict):
        return (f"The dir's campaign manifest records no protocol: it cannot be compared with the protocol "
                f"{' and '.join(PROBED_CAMPAIGNS)} are generated with now.")
    parts = []
    for name in PROBED_CAMPAIGNS:
        now = _generated(name).get("protocol")
        if now is None:
            parts.append(f"{name} has no generated config")
            continue
        keys = [k for k in sorted((set(recorded) | set(now)) - {"data_seed"})
                if M.canonical(recorded.get(k, "<absent>")) != M.canonical(now.get(k, "<absent>"))]
        if keys:
            parts.append(f"{name}'s differs in {', '.join(keys)}")
    if not parts:
        return (f"The protocol the dir's campaign manifest records is, data_seed left out, the protocol "
                f"{' and '.join(PROBED_CAMPAIGNS)} are generated with now.")
    return ("The protocol the dir's campaign manifest records is NOT, data_seed left out, the protocol the probe "
            f"stands in for: {'; '.join(parts)}. The cells read here were made under another protocol than the cells "
            "the thresholds will filter.")


def notes_headroom_probe(declared: dict, path: Path, sha256: str, exploratory: bool, tables: dict, arms,
                         data_seeds, made_under: str, protocol: str = "") -> list[str]:
    rule = declared["headroom"]
    a, b = rule["anchor"]
    evaluation = f"data seeds {_span(evaluation_data_seeds())}"
    if data_seeds == [C.SELECTION_DATA_SEED]:
        seeds = (f"The runs read data seed {C.SELECTION_DATA_SEED} (`_common.SELECTION_DATA_SEED`), the realisation "
                 "of every generated stream set aside for choosing: the sweep chooses the static reference of the "
                 f"generated streams on it too, and the readings of the evaluation realisations ({evaluation}) do not "
                 "read it.")
    else:
        read = (f"data seed {', '.join(str(s) for s in data_seeds)}" if data_seeds
                else "no data seed (no generated stream)")
        seeds = (f"The runs read {read}, not the realisation set aside for choosing alone (data seed "
                 f"{C.SELECTION_DATA_SEED}): the readings of the evaluation realisations ({evaluation}) may read "
                 "these cells again.")
    # what the declared rule filters a cell on, in the campaigns whose contrasts it filters
    per_kind = {"generated": set(), "real": set()}
    with_real = []
    for name in HEADROOM_CAMPAIGNS:
        for f, n in _cells_of(_generated(name)):
            per_kind["generated" if C.is_synthetic(f) else "real"].add(n)
            if not C.is_synthetic(f) and name not in with_real:
                with_real.append(name)
    split = rule["split"]
    halves = split != "none"

    def kept(n):                                       # the replicates a filtering half holds of n
        return f"{(n + 1) // 2} or {n // 2}" if n % 2 else str(n // 2)

    counts = "; ".join((f"{' or '.join(kept(n) for n in sorted(ns))} of the " if halves else "the ")
                       + f"{' or '.join(map(str, sorted(ns)))} replicates of a {kind} stream"
                       for kind, ns in per_kind.items() if ns)
    how = {"none": "filters a cell on the mean of all its replicates",
           "alternate": "filters a cell on the mean of one half of its replicates (the even positions of the sorted "
                        "seeds) and reads the other",
           "cross": "filters a cell for each half of its replicates on the mean of the other half",
           "crossfit": "filters a cell for each half of its replicates on the mean of the other half"}.get(
        split, f"filters under the split {split}")
    got = sorted({int(n) for n in tables["cells"]["n_replicates"] if n})
    runs = _span(got) if got else "no"
    rule_line = (f"Here a cell's gap is the mean of {runs} runs (`n_replicates`; `gap_min` and `gap_max` are the gaps "
                 "of its runs at the extremes). The runs of a cell read one realisation and differ by the tuner "
                 "seed, so their spread is the tuner's, not that of the realisations the declared rule averages "
                 f"over. The declared rule (split `{split}`) {how}: {counts or 'no campaign config read'}, in "
                 f"{', '.join(HEADROOM_CAMPAIGNS)}. A cell near a threshold here may fall on the other side there.")
    real_line = (f"The two thresholds also apply to the real-stream cells of {' and '.join(with_real)}, which this "
                 "probe does not read." if with_real else "")
    grid = tables["grid"]
    every = grid[grid["declared"].astype(bool) & (grid["group"] == "all")]
    pair = f"The declared pair (gap {float(rule['gap']):g}, ceiling {float(rule['ceiling']):g}): "
    if len(every):
        r = every.iloc[0]
        pair += (f"over every stream, {r['n_cells_in']} of {r['n_cells']} cells let in; source blocks with a cell "
                 f"let in: {r['n_blocks_in']} of {r['n_blocks']}; algorithms with a cell let in: "
                 f"{r['n_algorithms_in']}.")
    else:
        pair += "no cell to read."
    return D.head_lines(declared, exploratory) + [
        f"The cells of the headroom rule, read to inform its two thresholds (`headroom.gap`, `headroom.ceiling`) "
        f"before the lock. The table tests nothing and decides nothing. Declared file: {D.shown(path)} (SHA-256 "
        f"{sha256}).",
        made_under,
        *([protocol] if protocol else []),
        seeds,
        f"`gap` is `{a} - {b}` on {rule['metric'].upper()} (the declared anchor and metric) over the tail windows both "
        "read, the mean over a cell's replicates; `top_value` is the highest tail mean among the arms of the "
        "ceiling check and `top_arm` the arm that has it. A pair of thresholds lets a cell in when its gap is "
        "above the gap and no arm of the ceiling check is above the ceiling, as `report --contrasts` does. Each "
        "cell is filtered here on the mean of every replicate the dir holds (the split `none`).",
        rule_line,
        *([real_line] if real_line else []),
        f"The ceiling is checked on {', '.join(arms) or 'no arm'}, the arms of the contrasts this dir holds. The "
        "declared rule checks every arm a contrast compares, so on a campaign that runs more arms a cell let in "
        "here can be kept out by an arm this dir did not run.",
        "`grid`: per pair of thresholds and per stream group, then over every stream (`all`): the cells, the cells "
        "let in (`n_cells_in`), their source blocks, the source blocks with a cell let in and the algorithms with "
        "a cell let in. `declared` marks the pair the declared file states.",
        pair,
    ]


def _floats(text: str) -> tuple[float, ...]:
    try:
        return tuple(float(v) for v in text.split(",") if v.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"a comma-separated list of numbers, got {text!r}") from None


def families_of(declared: dict, out_dir: Path) -> list[dict]:
    """The declared families whose campaign made ``out_dir``: a campaign writes into the dir of its name,
    so a family is matched by the last component of ``out_dir`` alone. The preflight's miniature of a
    campaign (``_preflight/<campaign>``) is therefore read as that campaign, which is how the plan runs
    this reading once before the lock."""
    return [fam for fam in declared.get("families", []) if fam["campaign"] == Path(out_dir).name]


def notes_for(declared: dict, path: Path, sha256: str, exploratory: bool) -> list[str]:
    """The notes written above the tables. ``declared["families"]`` are the families read; ``path`` and
    ``sha256`` the declared file read. The first line is ``EXPLORATORY`` on an exploratory reading; then,
    while the file still lists ``placeholders``, a line naming them, since those values are not decisions
    yet."""
    notes = D.head_lines(declared, exploratory)
    notes.append(f"The primary contrasts declared before the runs, one value per source block. Declared file: "
                 f"{D.shown(path)} (SHA-256 {sha256}).")
    notes += [f"family {fam['name']}: alternative {fam['alternative']}, alpha {fam['alpha']}"
              for fam in declared.get("families", [])]
    notes += ["`p`: exact sign-flip test under the family's alternative; `p_min`: the smallest p this number of "
              "units allows; `p_holm`: Holm's adjustment within the family, every declared contrast counted (one "
              "without a value as p = 1); `attainable`: whether a rejection at the family's alpha is possible at "
              "all, Holm's adjustment applied to the `p_min` of every declared contrast.",
              "The decision (`rejected`) is the Holm-adjusted exact p at the family's alpha. The t interval "
              "(`t_low`, `t_high`) is a 95% Student interval on the units, unadjusted and descriptive: it decides "
              "nothing.",
              "Holm's procedure compares the smallest p of a family with alpha / m (m declared contrasts), the next "
              "with alpha / (m - 1), and so on, and stops at the first that fails. With seven units a two-sided "
              "exact p is 2 / 2 ** 7 = 0.0156 when all seven units lie on one side and at least 4 / 2 ** 7 = 0.0313 "
              "otherwise: with three declared contrasts at alpha 0.05 the first two rejections of a family each "
              "need all seven units on one side (0.0156 against 0.0167, then against 0.025); the third does not "
              "(0.0313 against 0.05).",
              "Every other quantity of the reports is descriptive."]
    return notes


#: What each representation of ``benchmark.evaluation.label_reach`` is, in words.
REPRESENTATION_WORDS: dict[str, str] = {
    "raw": "the features as the runs read them, after the protocol's stream scaling",
    "standardised": "the features standardised within each window",
}


def code_record(rows: list[dict], folds, out_dir: Path) -> dict:
    """By which code ``label_reach.jsonl`` was written, and whether that is the code of the dir's runs:
    ``label_reach_code`` (the ``code_sha256`` of the fold rows of ``folds``, ``;``-joined, ``not recorded`` for a
    row without one), ``runs_code`` (``code.code_sha256`` of ``<out_dir>/manifest.json``, None without it) and
    ``code_matches_runs``: False when a recorded code differs from the runs', True when every fold row records
    the runs' code, None when either side is missing. Recorded, never a refusal."""
    import json

    codes = [r.get("code_sha256") for r in rows if r.get("kind") == "fold" and r.get("fold") in set(folds)]
    manifest = Path(out_dir) / "manifest.json"
    runs = (json.loads(manifest.read_text(encoding="utf-8")).get("code") or {}).get("code_sha256") \
        if manifest.exists() else None
    if runs is None or not codes:
        matches = None
    elif any(c is not None and c != runs for c in codes):
        matches = False
    else:
        matches = None if any(c is None for c in codes) else True
    shown = sorted({c or "not recorded" for c in codes})
    return {"label_reach_code": ";".join(shown) or "not recorded", "runs_code": runs, "code_matches_runs": matches}


def notes_sources(declared: dict, path: Path, sha256: str, exploratory: bool, code: dict | None = None) -> list[str]:
    rule = declared["informative_source"]
    method = ("the best of batch k-means, Ward and DBSCAN" if rule["method"] == BEST_METHOD
              else {"kmeans": "batch k-means"}.get(rule["method"], rule["method"]))
    rep = rule["representation"]
    notes = D.head_lines(declared, exploratory) + [
        f"How far the class labels of each real source block can be reached. Declared file: {D.shown(path)} (SHA-256 "
        f"{sha256}).",
        f"Per stream: the mean window ARI of {method} (given the window's true number of classes) on the "
        f"{rep} features ({REPRESENTATION_WORDS.get(rep, rep)}), from window {int(rule['from_window'])} on, the "
        f"region the procedures are compared on. Per block: the {rule['block_rule']} of its streams. A block is "
        f"informative at {float(rule['min_ari']):g} or more.",
        "The reference is label-informed and reads one window at a time: it says whether the labels are reachable "
        "from the features at all, not how well a stream clusterer can do. It uses no result of any procedure.",
        "A block with a stream that was not read, or with fewer windows read in the region than it holds, is incomplete: it is counted "
        "neither as informative nor as not. In `folds`, `n_windows_total` and `n_single_class_stream` count the "
        "whole stream; `n_windows` counts the windows read in the region.",
    ]
    if code is not None:
        verdict = {True: "same code", False: "DIFFERENT code", None: "not comparable"}[code["code_matches_runs"]]
        runs = (f"the dir's runs were made by {code['runs_code']} (`manifest.json`)" if code["runs_code"]
                else "the dir has no run manifest (`manifest.json`) to compare with")
        notes.append(f"Code: `label_reach.jsonl` was written by {code['label_reach_code']}; {runs}: {verdict}. "
                     "This is recorded, not checked. The plan's step sets a file written by other code aside and "
                     "reads the streams again by itself (`label_reach --fresh-on-code-change`); after a change to "
                     f"the protocol, move the file and the markers of the step `{LABEL_REACH_STEP}` aside.")
    return notes


def cmd_primary(out_dir: Path, declared: dict) -> dict[str, pd.DataFrame]:
    families = families_of(declared, out_dir)
    if not families:
        raise SystemExit(f"no declared family names the campaign {Path(out_dir).name}")
    runs = AS.run_table(out_dir)
    tw = AS.tail_windows(out_dir, runs, extra=AS.SUPPORT_EXTRA)
    units = pd.concat([unit_values(tw, fam) for fam in families], ignore_index=True)
    table = pd.concat([primary_table(units[units["family"] == fam["name"]], fam) for fam in families],
                      ignore_index=True)
    return {"primary": table, "units": units}


def cmd_sources(out_dir: Path, declared: dict) -> dict[str, pd.DataFrame]:
    """``source_table`` of ``<out_dir>/label_reach.jsonl``; its ``summary`` also says by which code the file was
    written and whether that is the code of the dir's runs (``code_record``)."""
    from .label_reach import read_rows

    path = Path(out_dir) / "label_reach.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: it is written by the plan step '{LABEL_REACH_STEP}' "
                         "(conf_pipeline/campaigns/v2_all.json), which reads the real streams under the protocol")
    if "informative_source" not in declared:
        raise SystemExit("the declared analysis has no informative_source rule")
    rows = read_rows(path)
    tables = source_table(rows, declared["informative_source"])
    code = code_record(rows, declared["informative_source"]["folds"], out_dir)
    summary = tables["summary"]
    for key, value in code.items():
        summary[key] = pd.Series([value], index=summary.index, dtype=object)
    return tables


def _save(out_dir: Path, name: str, tables: dict[str, pd.DataFrame], notes: list[str], exploratory: bool) -> Path:
    from .readings_v2 import _markdown

    rep = Path(out_dir) / C.REPORT_DIR.name / ("exploratory" if exploratory else "readings_declared") / name
    rep.mkdir(parents=True, exist_ok=True)
    md = [f"# {name}", "", *notes, ""]
    for key, df in tables.items():
        df.to_csv(rep / f"{key}.csv", index=False)
        md += [f"## {key}", "", _markdown(df) if len(df) else "(no rows)", ""]
    (rep / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m conf_pipeline.readings_declared", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("primary", "sources", "reference", "headroom-probe"):
        sp = sub.add_parser(name)
        sp.add_argument("--out-dir", type=Path, required=True)
        sp.add_argument("--declared", type=Path, default=None, help="the declared analysis (default: the campaigns' file)")
        sp.add_argument("--exploratory", action="store_true",
                        help="read a dir that was not made under the declared file; the tables go under "
                             "report/exploratory/")
        if name == "reference":
            sp.add_argument("--block-windows", type=int, default=None, help="windows per block (declared: "
                                                                             "static_reference.block_windows)")
            sp.add_argument("--min-blocks", type=int, default=None, help="blocks a stream needs in each half")
            sp.add_argument("--from-window", type=int, default=None, help="the first window of the region read")
        if name == "headroom-probe":
            sp.add_argument("--gaps", type=_floats, default=PROBE_GAPS,
                            help="comma-separated gap thresholds the grid reads beside the declared one")
            sp.add_argument("--ceilings", type=_floats, default=PROBE_CEILINGS,
                            help="comma-separated ceilings the grid reads beside the declared one")
    a = ap.parse_args(argv)
    declared = D.load(a.declared) if a.exploratory else D.check(a.out_dir, a.declared)
    path = Path(a.declared or D.DEFAULT)
    sha = D.sha256_of(path)
    if a.command == "primary":
        notes = notes_for({**declared, "families": families_of(declared, a.out_dir)}, path, sha, a.exploratory)
        tables = cmd_primary(a.out_dir, declared)
    elif a.command == "reference":
        if "static_reference" not in declared:
            raise SystemExit("the declared analysis has no static_reference rule")
        given = {"block_windows": a.block_windows, "min_blocks_per_half": a.min_blocks, "from_window": a.from_window}
        rule = dict(declared["static_reference"])
        if a.exploratory:               # an exploratory reading may take other values; a declared one may not
            rule.update({k: v for k, v in given.items() if v is not None})
        else:
            for k, v in given.items():
                D.require(declared, f"static_reference.{k}", v)
        # the level of a cell's interval is the declared one, as in the other readings; an exploratory reading
        # of a file that states none falls back on the usual 0.95
        level = (float((declared.get("replicates") or {}).get("level", 0.95)) if a.exploratory
                 else float(D.require(declared, "replicates.level")))
        tables = cmd_reference(a.out_dir, rule, level=level)
        notes = notes_reference(declared, path, sha, a.exploratory, rule, level=level)
    elif a.command == "headroom-probe":
        lack = [k for k in HEADROOM_RULE_KEYS if k not in (declared.get("headroom") or {})]
        if lack:
            raise SystemExit("the declared analysis has no headroom rule (it lacks "
                             + ", ".join(f"headroom.{k}" for k in lack) + ")")
        if declared["headroom"]["metric"] not in AS.METRICS:
            raise SystemExit(f"headroom.metric {declared['headroom']['metric']!r} is not one of {sorted(AS.METRICS)}")
        tables, arms, seeds = cmd_headroom_probe(a.out_dir, declared["headroom"], a.gaps, a.ceilings)
        notes = notes_headroom_probe(declared, path, sha, a.exploratory, tables, arms, seeds,
                                     made_under_line(a.out_dir, sha), protocol_line(a.out_dir))
    else:
        tables = cmd_sources(a.out_dir, declared)
        code = {k: tables["summary"].iloc[0][k] for k in ("label_reach_code", "runs_code", "code_matches_runs")}
        notes = notes_sources(declared, path, sha, a.exploratory, code=code)
    rep = _save(a.out_dir, a.command, tables, notes, a.exploratory)
    C.relabel_reports([rep], a.out_dir)
    print(rep)


if __name__ == "__main__":
    main()
