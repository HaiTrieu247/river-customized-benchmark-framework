"""Readings of the analysis declared before the runs (conf_pipeline/campaigns/declared_v2.json).

    python -m conf_pipeline.readings_declared primary --out-dir conf_pipeline/out/e3_mechanism_v2

``primary``: every primary contrast of the families whose campaign made ``--out-dir``, at the family's
unit of inference (the source block), with an exact sign-flip test, Holm's correction within the family,
a t interval, and the value of every unit. The tables go under
``<out-dir>/report/readings_declared/primary/``. ``--exploratory`` reads a dir that was not made under
the declared file, or under another one (``--declared``), and writes under
``<out-dir>/report/exploratory/primary/`` instead: such a reading is never a declared one.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import _common as C
from . import analysis_support as AS
from . import declared as D
from . import inference as I

UNIT_COLS = ["family", "contrast", "unit", "delta", "n_algorithms"]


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
    notes = []
    if exploratory:
        notes.append("EXPLORATORY: this dir was not checked against the declared analysis.")
    if declared.get("placeholders"):
        notes.append("PLACEHOLDERS NOT DECIDED: " + ", ".join(declared["placeholders"]) + ". These values of the "
                     "declared file are runnable placeholders, not yet the author's decisions.")
    notes.append(f"The primary contrasts declared before the runs, one value per source block. Declared file: "
                 f"{path} (SHA-256 {sha256}).")
    notes += [f"family {fam['name']}: alternative {fam['alternative']}, alpha {fam['alpha']}"
              for fam in declared.get("families", [])]
    notes += ["`p`: exact sign-flip test under the family's alternative; `p_min`: the smallest p this number of "
              "units allows; `p_holm`: Holm's adjustment within the family, every declared contrast counted (one "
              "without a value as p = 1); `attainable`: whether a rejection at the family's alpha is possible at "
              "all, Holm's adjustment applied to the `p_min` of every declared contrast.",
              "The decision (`rejected`) is the Holm-adjusted exact p at the family's alpha. The t interval "
              "(`t_low`, `t_high`) is a 95% Student interval on the units, unadjusted and descriptive: it decides "
              "nothing.",
              "With seven units and three declared contrasts, a two-sided rejection at alpha 0.05 needs all seven "
              "units on one side (2 / 2 ** 7 = 0.0156, times 3 = 0.047).",
              "Every other quantity of the reports is descriptive."]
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
    sp = sub.add_parser("primary")
    sp.add_argument("--out-dir", type=Path, required=True)
    sp.add_argument("--declared", type=Path, default=None, help="the declared analysis (default: the campaigns' file)")
    sp.add_argument("--exploratory", action="store_true",
                    help="read a dir that was not made under the declared file; the tables go under report/exploratory/")
    a = ap.parse_args(argv)
    declared = D.load(a.declared) if a.exploratory else D.check(a.out_dir, a.declared)
    path = Path(a.declared or D.DEFAULT)
    notes = notes_for({**declared, "families": families_of(declared, a.out_dir)}, path, D.sha256_of(path),
                      a.exploratory)
    print(_save(a.out_dir, "primary", cmd_primary(a.out_dir, declared), notes, a.exploratory))


if __name__ == "__main__":
    main()
