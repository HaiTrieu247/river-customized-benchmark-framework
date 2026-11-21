"""conf_pipeline.readings_declared: the primary contrasts, on tables small enough to check by hand."""
import json

import pandas as pd
import pytest

from conf_pipeline import _common as C
from conf_pipeline import readings_declared as RD

FAM = {"name": "real", "campaign": "e3_mechanism_v2", "group": "real", "unit": "block", "metric": "ari",
       "alternative": "two-sided", "alpha": 0.05,
       "contrasts": [["confstream", "frozen_prefix"], ["confstream", "portfolio_renewal"],
                     ["frozen_ensemble", "frozen_prefix"]]}


def _units(values_by_contrast):
    rows = [("real", contrast, f"b{i}", v, 8) for contrast, values in values_by_contrast.items()
            for i, v in enumerate(values)]
    return pd.DataFrame(rows, columns=["family", "contrast", "unit", "delta", "n_algorithms"])


def _tw(rows):
    df = pd.DataFrame(rows, columns=["algo", "fold", "arm", "seed", "model_seed", "config_id", "window", "lag_ari_win"])
    return df.astype({"seed": object, "model_seed": object, "config_id": object})


def test_seven_blocks_of_one_sign_pass_holm_over_three_contrasts_and_only_just():
    u = _units({"confstream-frozen_prefix": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
                "confstream-portfolio_renewal": [0.01, -0.01, 0.02, -0.02, 0.0, 0.01, -0.01],
                "frozen_ensemble-frozen_prefix": [0.03, 0.02, -0.01, 0.04, 0.01, 0.02, 0.05]})
    t = RD.primary_table(u, FAM).set_index("contrast")
    first = t.loc["confstream-frozen_prefix"]
    assert first["p"] == pytest.approx(2 / 128) and first["p_min"] == pytest.approx(2 / 128)
    assert first["p_holm"] == pytest.approx(3 * 2 / 128) and bool(first["rejected"]) and bool(first["attainable"])
    assert (first["n_units"], first["n_above_0"], first["n_below_0"]) == (7, 7, 0)
    assert first["mean"] == pytest.approx(0.04) and first["t_low"] < 0.04 < first["t_high"]
    assert not bool(t.loc["confstream-portfolio_renewal", "rejected"])
    assert list(t.index) == ["confstream-frozen_prefix", "confstream-portfolio_renewal",
                             "frozen_ensemble-frozen_prefix"]


def test_a_family_of_four_units_can_never_be_rejected_and_the_table_says_so():
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"]]}
    row = RD.primary_table(_units({"confstream-frozen_prefix": [0.2, 0.3, 0.4, 0.5]}), fam).iloc[0]
    assert row["p"] == pytest.approx(2 / 16) and not bool(row["attainable"]) and not bool(row["rejected"])


def test_a_contrast_without_a_value_keeps_its_row_and_is_counted_by_holm():
    """The family is what was declared: a contrast without a value is a test with p = 1 in the correction."""
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"], ["confstream", "portfolio_renewal"]]}
    t = RD.primary_table(_units({"confstream-frozen_prefix": [0.1] * 7}), fam).set_index("contrast")
    empty = t.loc["confstream-portfolio_renewal"]
    assert empty["n_units"] == 0 and not bool(empty["rejected"]) and not bool(empty["attainable"])
    assert empty["p"] != empty["p"] and empty["p_holm"] is None
    assert t.loc["confstream-frozen_prefix", "p_holm"] == pytest.approx(2 * 2 / 128)


def test_attainable_follows_holm_over_the_smallest_p_values_and_never_contradicts_rejected():
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"], ["confstream", "portfolio_renewal"]]}
    u = _units({"confstream-frozen_prefix": [0.1] * 7, "confstream-portfolio_renewal": [0.2] * 6})
    t = RD.primary_table(u, fam).set_index("contrast")
    assert t["p"].tolist() == pytest.approx([2 / 128, 2 / 64])
    assert t["p_holm"].tolist() == pytest.approx([0.03125, 0.03125])
    assert t["rejected"].map(bool).tolist() == [True, True]
    assert t["attainable"].map(bool).tolist() == [True, True]


def test_the_unit_is_the_source_block_with_the_insects_variants_as_one():
    rows = []
    for fold, gain in (("covtype", 0.10), ("insects_abrupt_balanced", 0.20), ("insects_gradual_balanced", 0.40)):
        for w in (22, 23):
            rows.append(("DBSTREAM", fold, "confstream", 101, None, None, w, 0.5 + gain))
            rows.append(("DBSTREAM", fold, "frozen_prefix", 101, None, None, w, 0.5))
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"]]}
    u = RD.unit_values(_tw(rows), fam)
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    assert u.set_index("unit")["delta"].to_dict() == pytest.approx(
        {C.source_block("covtype"): 0.10, C.source_block("insects_abrupt_balanced"): 0.30})
    assert set(u["contrast"]) == {"confstream-frozen_prefix"} and set(u["family"]) == {"real"}


def test_a_stream_of_another_group_does_not_enter_the_family():
    rows = []
    for fold in ("covtype", "scale_drift"):
        rows.append(("DBSTREAM", fold, "confstream", 101, None, None, 22, 0.9))
        rows.append(("DBSTREAM", fold, "frozen_prefix", 101, None, None, 22, 0.5))
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"]]}
    assert list(RD.unit_values(_tw(rows), fam)["unit"]) == [C.source_block("covtype")]


def test_a_unit_other_than_the_block_is_refused():
    with pytest.raises(SystemExit, match="only 'block'"):
        RD.unit_values(_tw([]), {**FAM, "unit": "realisation"})


def test_a_family_is_read_on_the_dir_of_its_campaign_only(tmp_path):
    declared = {"families": [FAM]}
    assert RD.families_of(declared, tmp_path / "e3_mechanism_v2") == [FAM]
    assert RD.families_of(declared, tmp_path / "full_v2") == []


def _notes_text(notes):
    return "\n".join(notes)


def test_the_notes_name_the_file_its_hash_each_family_and_what_decides(tmp_path):
    path = tmp_path / "declared.json"
    notes = RD.notes_for({"placeholders": [], "families": [FAM]}, path, "f" * 64, exploratory=False)
    text = _notes_text(notes)
    assert str(path) in text and "f" * 64 in text
    assert "family real: alternative two-sided, alpha 0.05" in text
    assert "95% Student interval" in text and "unadjusted" in text and "descriptive" in text
    assert "Holm-adjusted exact p" in text
    assert "first two rejections" in text and "all seven units on one side" in text
    assert "times 3 = 0.047" not in text and "the third does not" in text
    assert not any(n.startswith(("PLACEHOLDERS", "EXPLORATORY")) for n in notes)


def test_the_third_rejection_of_a_family_does_not_need_every_unit_on_one_side():
    """What the notes say: once two contrasts are rejected, Holm tests the last one at alpha itself."""
    one_side = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    six_of_seven = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, -0.01]
    u = _units({"confstream-frozen_prefix": one_side, "confstream-portfolio_renewal": one_side,
                "frozen_ensemble-frozen_prefix": six_of_seven})
    third = RD.primary_table(u, FAM).set_index("contrast").loc["frozen_ensemble-frozen_prefix"]
    assert (third["n_above_0"], third["n_below_0"]) == (6, 1) and third["p"] == pytest.approx(4 / 128)
    assert third["p_holm"] == pytest.approx(3 * 2 / 128) and bool(third["rejected"])
    # the same contrast beside two that are not rejected meets alpha / 3 first, and fails it
    mixed = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.0]
    u = _units({"confstream-frozen_prefix": mixed, "confstream-portfolio_renewal": mixed,
                "frozen_ensemble-frozen_prefix": six_of_seven})
    alone = RD.primary_table(u, FAM).set_index("contrast").loc["frozen_ensemble-frozen_prefix"]
    assert alone["p_holm"] == pytest.approx(3 * 4 / 128) and not bool(alone["rejected"])


def test_undecided_placeholders_come_first_and_exploratory_before_them(tmp_path):
    declared = {"placeholders": ["families", "headroom"], "families": [FAM]}
    notes = RD.notes_for(declared, tmp_path / "d.json", "0" * 64, exploratory=False)
    assert notes[0].startswith("PLACEHOLDERS NOT DECIDED: families, headroom")
    assert "not yet the author's decisions" in notes[0]
    both = RD.notes_for(declared, tmp_path / "d.json", "0" * 64, exploratory=True)
    assert both[0].startswith("EXPLORATORY") and both[1].startswith("PLACEHOLDERS NOT DECIDED: families, headroom")
    only = RD.notes_for({**declared, "placeholders": []}, tmp_path / "d.json", "0" * 64, exploratory=True)
    assert only[0].startswith("EXPLORATORY") and not any(n.startswith("PLACEHOLDERS") for n in only)


# --- the command path: main -> cmd_primary -> _save on a small results dir ------------------------------

#: confstream, frozen_prefix, portfolio_renewal and frozen_ensemble read on three real source blocks
ARM_VALUES = {"confstream": {"covtype": 0.6, "electricity": 0.7, "shuttle": 0.8},
              "frozen_prefix": {"covtype": 0.5, "electricity": 0.5, "shuttle": 0.5},
              "portfolio_renewal": {"covtype": 0.55, "electricity": 0.55, "shuttle": 0.55},
              "frozen_ensemble": {"covtype": 0.45, "electricity": 0.45, "shuttle": 0.45}}


def _results_dir(root, declared_sha):
    import json

    from tests.test_conf_report import _run, _window, _write_jsonl

    out = root / "e3_mechanism_v2"
    runs, windows = [], []
    for arm, by_fold in ARM_VALUES.items():
        for fold, value in by_fold.items():
            runs.append(_run("DBSTREAM", arm, 101, fold=fold, model_seed=None, tail_from=20))
            # window 5 is before the tail and must not be read
            windows += [_window("DBSTREAM", arm, 101, w, fold=fold, model_seed=None,
                                lag_ari_win=0.0 if w == 5 else value) for w in (5, 20, 21)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(
        json.dumps({"config": {"declared_analysis": {"file": "declared.json", "sha256": declared_sha}}}),
        encoding="utf-8")
    return out


def _declared_file(tmp_path, placeholders=()):
    import json

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": list(placeholders), "families": [FAM]}), encoding="utf-8")
    return path


def test_the_command_writes_the_primary_table_and_every_unit_under_readings_declared(tmp_path):
    from conf_pipeline import declared as D

    file = _declared_file(tmp_path)
    out = _results_dir(tmp_path, D.sha256_of(file))
    RD.main(["primary", "--out-dir", str(out), "--declared", str(file)])
    rep = out / "report" / "readings_declared" / "primary"
    units = pd.read_csv(rep / "units.csv")
    got = {(r.contrast, r.unit): r.delta for r in units.itertuples()}
    want = {}
    for a, b in FAM["contrasts"]:
        for fold in ("covtype", "electricity", "shuttle"):
            want[(f"{a}-{b}", C.source_block(fold))] = ARM_VALUES[a][fold] - ARM_VALUES[b][fold]
    assert got == pytest.approx(want)
    assert set(units["family"]) == {"real"} and set(units["n_algorithms"]) == {1}
    primary = pd.read_csv(rep / "primary.csv").set_index("contrast")
    assert list(primary.index) == [f"{a}-{b}" for a, b in FAM["contrasts"]]
    assert (primary["n_units"] == 3).all() and not primary["rejected"].any() and not primary["attainable"].any()
    assert primary.loc["confstream-frozen_prefix", "p"] == pytest.approx(2 / 8)
    md = (rep / "primary.md").read_text(encoding="utf-8")
    assert str(file) in md and D.sha256_of(file) in md and "EXPLORATORY" not in md
    assert not (out / "report" / "exploratory").exists()


def test_the_command_refuses_a_dir_made_under_another_declared_file(tmp_path):
    file = _declared_file(tmp_path)
    out = _results_dir(tmp_path, "0" * 64)
    with pytest.raises(SystemExit, match="changed since"):
        RD.main(["primary", "--out-dir", str(out), "--declared", str(file)])
    assert not (out / "report").exists()


def test_an_exploratory_reading_is_written_apart_and_says_so(tmp_path):
    file = _declared_file(tmp_path, placeholders=["families"])
    out = _results_dir(tmp_path, "0" * 64)
    RD.main(["primary", "--out-dir", str(out), "--declared", str(file), "--exploratory"])
    rep = out / "report" / "exploratory" / "primary"
    assert (rep / "primary.csv").exists() and (rep / "units.csv").exists()
    assert len(pd.read_csv(rep / "units.csv")) == 9
    assert not (out / "report" / "readings_declared").exists()
    lines = (rep / "primary.md").read_text(encoding="utf-8").splitlines()
    assert lines[2].startswith("EXPLORATORY") and lines[3].startswith("PLACEHOLDERS NOT DECIDED: families")


# --- the sources: how far the labels of each real source block can be reached -----------------------------

RULE = {"method": "kmeans", "representation": "raw", "block_rule": "mean", "min_ari": 0.10, "from_window": 22,
        "folds": ["covtype", "insects_abrupt_balanced", "insects_gradual_balanced", "shuttle"],
        "protocol": {"h": 1000, "n_samples": 100000, "stream_scaling": "protocol", "scaling_window": None}}


def _reach_rows(values, **protocol):
    """``label_reach.jsonl`` rows. ``values``: fold -> {(method, representation): the ARI on windows 22 and 23};
    window 21, before the region, reads 0.9 and must not be read."""
    base = {"h": 1000, "n_samples_cap": 100000, "stream_scaling": "rolling_standard", "scaling_window": 1000,
            **protocol}
    rows = []
    for fold, by in values.items():
        for (method, rep), ari in by.items():
            rows += [{"kind": "reading", "fold": fold, **base, "window": w, "method": method, "representation": rep,
                      "ari": 0.9 if w < 22 else ari} for w in (21, 22, 23)]
        rows.append({"kind": "fold", "fold": fold, **base, "n_windows": 24, "n_single_class": 1})
    return rows


FOUR = {"covtype": {("kmeans", "raw"): 0.04, ("ward", "raw"): 0.50, ("kmeans", "standardised"): 0.60},
        "insects_abrupt_balanced": {("kmeans", "raw"): 0.05}, "insects_gradual_balanced": {("kmeans", "raw"): 0.25},
        "shuttle": {("kmeans", "raw"): 0.10}}


def test_a_source_block_is_informative_when_its_streams_mean_reading_reaches_the_declared_threshold():
    t = RD.source_table(_reach_rows(FOUR), RULE)
    blocks = t["blocks"].set_index("block")
    assert blocks.loc["covtype", "value"] == pytest.approx(0.04) and blocks.loc["covtype", "informative"] is False
    assert blocks.loc["insects", "value"] == pytest.approx(0.15) and blocks.loc["insects", "informative"] is True
    assert blocks.loc["insects", "n_folds"] == 2
    assert blocks.loc["shuttle", "informative"] is True                      # a value at the threshold counts
    (s,) = t["summary"].to_dict("records")
    assert (s["n_blocks"], s["n_complete"], s["n_informative"]) == (3, 3, 2)
    assert s["informative"] == "insects;shuttle" and s["not_informative"] == "covtype"
    folds = t["folds"].set_index("fold")
    assert folds.loc["covtype", "n_windows"] == 2 and folds.loc["covtype", "n_single_class_stream"] == 1
    assert folds.loc["covtype", "method"] == "kmeans"


def test_the_rule_can_take_the_best_method_of_a_stream_and_the_best_stream_of_a_block():
    best = RD.source_table(_reach_rows(FOUR), {**RULE, "method": "best"})["folds"].set_index("fold")
    assert best.loc["covtype", "method"] == "ward" and best.loc["covtype", "value"] == pytest.approx(0.50)
    top = RD.source_table(_reach_rows(FOUR), {**RULE, "block_rule": "max"})["blocks"].set_index("block")
    assert top.loc["insects", "value"] == pytest.approx(0.25)


def test_a_block_with_a_stream_that_was_not_read_is_neither_informative_nor_not():
    rows = _reach_rows({f: v for f, v in FOUR.items() if f != "insects_gradual_balanced"})
    t = RD.source_table(rows, {**RULE, "min_ari": 0.01})
    ins = t["blocks"].set_index("block").loc["insects"]
    assert ins["informative"] is None and ins["status"].startswith("incomplete: insects_gradual_balanced")
    (s,) = t["summary"].to_dict("records")
    assert (s["n_blocks"], s["n_complete"], s["n_informative"]) == (3, 2, 2)


def test_a_file_read_under_another_protocol_is_refused():
    with pytest.raises(SystemExit, match="covtype: h is 500, the declared protocol says 1000"):
        RD.source_table(_reach_rows(FOUR, h=500), RULE)
    with pytest.raises(SystemExit, match="stream_scaling is 'none'"):
        RD.source_table(_reach_rows(FOUR, stream_scaling="none", scaling_window=None), RULE)


@pytest.mark.parametrize("change, message", [({"method": "spectral"}, "method"), ({"representation": "pca"},
                                             "representation"), ({"block_rule": "median"}, "block_rule")])
def test_a_rule_naming_an_unknown_method_representation_or_block_rule_is_refused(change, message):
    with pytest.raises(SystemExit, match=message):
        RD.source_table([], {**RULE, **change})


def _sources_dir(tmp_path, manifest=True):
    from conf_pipeline import declared as D
    from tests.test_conf_report import _write_jsonl

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["informative_source"], "families": [FAM],
                                "informative_source": RULE}), encoding="utf-8")
    out = tmp_path / "full_v2"
    _write_jsonl(out / "label_reach.jsonl", _reach_rows(FOUR))
    if manifest:
        (out / "campaign").mkdir()
        (out / "campaign" / "manifest.json").write_text(json.dumps(
            {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    return out, path


def test_the_sources_command_reads_the_dirs_label_reach_file_and_writes_three_tables(tmp_path):
    out, path = _sources_dir(tmp_path)
    RD.main(["sources", "--out-dir", str(out), "--declared", str(path)])
    rep = out / "report" / "readings_declared" / "sources"
    assert pd.read_csv(rep / "summary.csv").loc[0, "n_informative"] == 2
    assert len(pd.read_csv(rep / "blocks.csv")) == 3 and len(pd.read_csv(rep / "folds.csv")) == 4
    lines = (rep / "sources.md").read_text(encoding="utf-8").splitlines()
    assert lines[2].startswith("PLACEHOLDERS NOT DECIDED: informative_source")
    assert "k-means" in "\n".join(lines) and "from window 22" in "\n".join(lines)


def test_before_the_runs_the_sources_are_read_as_exploratory_and_a_missing_file_says_what_to_run(tmp_path):
    out, path = _sources_dir(tmp_path, manifest=False)
    with pytest.raises(SystemExit, match="no campaign manifest"):
        RD.main(["sources", "--out-dir", str(out), "--declared", str(path)])
    RD.main(["sources", "--out-dir", str(out), "--declared", str(path), "--exploratory"])
    assert (out / "report" / "exploratory" / "sources" / "blocks.csv").exists()
    assert not (out / "report" / "readings_declared").exists()
    (out / "label_reach.jsonl").unlink()
    with pytest.raises(SystemExit, match="written by the plan step 'label reach of the real streams'"):
        RD.main(["sources", "--out-dir", str(out), "--declared", str(path), "--exploratory"])


def test_two_fold_rows_for_one_stream_are_refused():
    rows = _reach_rows(FOUR) + [r for r in _reach_rows(FOUR) if r["kind"] == "fold" and r["fold"] == "shuttle"]
    with pytest.raises(SystemExit, match="more than one fold row for shuttle"):
        RD.source_table(rows, RULE)


def test_reading_rows_under_another_protocol_are_refused_even_when_the_fold_row_matches():
    rows = _reach_rows(FOUR) + [{**r, "h": 500} for r in _reach_rows(FOUR) if r["kind"] == "reading"
                                and r["fold"] == "covtype"]
    with pytest.raises(SystemExit, match="covtype: h is 500 on its reading rows"):
        RD.source_table(rows, RULE)


def test_a_repeated_reading_row_does_not_change_the_value_or_the_window_count():
    rows = _reach_rows(FOUR)
    once = RD.source_table(rows, RULE)["folds"].set_index("fold")
    twice = RD.source_table(rows + [r for r in rows if r["kind"] == "reading"], RULE)["folds"].set_index("fold")
    assert twice.loc["covtype", "n_windows"] == once.loc["covtype", "n_windows"] == 2
    assert twice.loc["covtype", "value"] == pytest.approx(once.loc["covtype", "value"])


def test_the_two_readers_of_the_label_reach_file_agree_on_a_stream_after_an_interrupted_write(tmp_path):
    """A resumed write repeats a reading row: robustness and the declared reading take the same last one."""
    from conf_pipeline import robustness as R

    rows = _reach_rows({"covtype": {("kmeans", "raw"): 0.4}})
    first = next(r for r in rows if r["kind"] == "reading" and r["window"] == 22)
    rows.insert(rows.index(first), {**first, "ari": 0.1})               # the interrupted write, read again later
    (tmp_path / "label_reach.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    _, reach = R.reach_of_dir(tmp_path, pd.DataFrame({"tail_from": [22]}))
    declared = RD.cmd_sources(tmp_path, {"informative_source": {**RULE, "folds": ["covtype"]}})["folds"]
    assert reach.set_index("fold").loc["covtype", "reach_raw"] == pytest.approx(0.4)
    assert declared.set_index("fold").loc["covtype", "value"] == pytest.approx(0.4)


def _code_dir(tmp_path, fold_code, run_code):
    rows = [{**r, **({"code_sha256": fold_code} if r["kind"] == "fold" and fold_code else {})}
            for r in _reach_rows(FOUR)]
    out = tmp_path / "full_v2"
    out.mkdir()
    (out / "label_reach.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if run_code:
        (out / "manifest.json").write_text(json.dumps({"code": {"code_sha256": run_code}}), encoding="utf-8")
    return out


@pytest.mark.parametrize("fold_code, run_code, matches, words", [
    ("a" * 64, "a" * 64, True, "same code"), ("a" * 64, "b" * 64, False, "DIFFERENT code"),
    (None, "b" * 64, None, "not comparable"), ("a" * 64, None, None, "not comparable")])
def test_the_sources_say_whether_the_label_reach_file_and_the_runs_came_from_the_same_code(
        tmp_path, fold_code, run_code, matches, words):
    out = _code_dir(tmp_path, fold_code, run_code)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM], "informative_source": RULE}),
                    encoding="utf-8")
    RD.main(["sources", "--out-dir", str(out), "--declared", str(path), "--exploratory"])
    rep = out / "report" / "exploratory" / "sources"
    (s,) = pd.read_csv(rep / "summary.csv", keep_default_na=False).to_dict("records")
    assert s["label_reach_code"] == (fold_code or "not recorded")
    assert str(s["code_matches_runs"]) == {True: "True", False: "False", None: ""}[matches]
    md = (rep / "sources.md").read_text(encoding="utf-8")
    assert words in md and (fold_code or "not recorded") in md and (run_code or "no run manifest") in md


def test_the_sources_say_what_each_representation_is_and_count_whole_streams_as_integers(tmp_path):
    out, path = _sources_dir(tmp_path)
    rows = _reach_rows({f: v for f, v in FOUR.items() if f != "shuttle"})
    (out / "label_reach.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    RD.main(["sources", "--out-dir", str(out), "--declared", str(path)])
    rep = out / "report" / "readings_declared" / "sources"
    text = (rep / "folds.csv").read_text(encoding="utf-8")
    assert "n_single_class_stream" in text.splitlines()[0] and ".0," not in text
    folds = pd.read_csv(rep / "folds.csv").set_index("fold")
    assert folds.loc["covtype", "n_single_class_stream"] == 1 and folds.loc["shuttle", "status"] == "not read"
    md = (rep / "sources.md").read_text(encoding="utf-8")
    assert "raw features (the features as the runs read them, after the protocol's stream scaling)" in md
    assert "| 24 | 1 | 2 |" in md and "| shuttle | shuttle | not read |  |  | 0 |" in md
    std = {"placeholders": [], "informative_source": {**RULE, "representation": "standardised"}}
    assert "standardised within each window" in "\n".join(RD.notes_sources(std, path, "0" * 64, False))


def test_a_stream_with_fewer_windows_read_than_its_region_holds_makes_its_block_incomplete():
    rows = _reach_rows(FOUR)
    for r in rows:
        if r["kind"] == "fold" and r["fold"] == "insects_gradual_balanced":
            r["n_windows"] = 30                          # region 22..29: 8 windows, at most 1 single-class
    t = RD.source_table(rows, {**RULE, "min_ari": 0.01})
    f = t["folds"].set_index("fold").loc["insects_gradual_balanced"]
    assert f["status"] == "readings missing: 2 of at least 7 windows from window 22 on"
    ins = t["blocks"].set_index("block").loc["insects"]
    assert ins["informative"] is None and ins["status"].startswith("incomplete: insects_gradual_balanced")


def test_run_as_a_module_the_way_the_plan_does_the_sources_step_reports_a_missing_file(tmp_path):
    import os
    import subprocess
    import sys

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM], "informative_source": RULE}),
                    encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_declared", "sources", "--out-dir",
                           str(tmp_path / "empty"), "--declared", str(path), "--exploratory"],
                          cwd=C.REPO_ROOT, env={**os.environ, "PYTHONHASHSEED": "0"}, capture_output=True, text=True)
    assert done.returncode != 0 and "label_reach.jsonl" in done.stderr


def test_the_notes_of_both_readings_print_the_declared_file_relative_to_the_repository():
    from pathlib import Path

    from conf_pipeline import declared as D

    primary = "\n".join(RD.notes_for({"placeholders": [], "families": [FAM]}, D.DEFAULT, "f" * 64, exploratory=False))
    sources = "\n".join(RD.notes_sources({"placeholders": [], "informative_source": RULE}, D.DEFAULT, "f" * 64,
                                         exploratory=False))
    for text in (primary, sources):
        assert "Declared file: conf_pipeline/campaigns/declared_v2.json" in text
        assert str(Path.home()) not in text


# --- the static reference read without the windows it was picked on (plan 3b of 2026-11-20) --------------

REF_RULE = {"block_windows": 5, "min_blocks_per_half": 2, "from_window": 22, "folds": ["covtype", "shuttle"],
            "arms": ["default", "confstream"]}


def _reference_dir(tmp_path, manifest=True):
    """DBSTREAM. covtype, windows 20..39: confstream reads 0.50 on two seeds, default 0.30 (one run). The sweep
    holds a configuration that is high on the selecting blocks only (1), a steady one (2) and a tuned run's
    configuration that is higher still where it is picked (the published reference: its rerun is that run).
    shuttle, windows 20..25: a region of four windows, too short for blocks of five."""
    from conf_pipeline import declared as D
    from tests.test_conf_report import _run, _window, _write_jsonl

    half = lambda w: (w - 22) // 5 % 2  # noqa: E731
    tuned = C.INCUMBENT_ID_BASE + 1
    sweep = {1: lambda w: 0.40 if half(w) else 0.90, 2: lambda w: 0.60, tuned: lambda w: 0.45 if half(w) else 0.95}
    arms = {"confstream": {101: lambda w: 0.50, 102: lambda w: 0.50}, "default": {None: lambda w: 0.30},
            "oracle_static": {None: sweep[tuned]}}
    out = tmp_path / "full_v2"
    runs, windows, sw = [], [], []
    for fold, last in (("covtype", 39), ("shuttle", 25)):
        for arm, by_seed in arms.items():
            for s, value in by_seed.items():
                runs.append(_run("DBSTREAM", arm, s, fold=fold, model_seed=None, tail_from=22))
                windows += [_window("DBSTREAM", arm, s, w, fold=fold, model_seed=None, lag_ari_win=value(w))
                            for w in range(20, last + 1)]
        sw += [{"algo": "DBSTREAM", "fold": fold, "seed": None, "config_id": cid, "window": w, "lag_ari_win": value(w)}
               for cid, value in sweep.items() for w in range(20, last + 1)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    _write_jsonl(out / "sweep_windows.jsonl", sw)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["static_reference"], "families": [FAM],
                                "static_reference": REF_RULE, "replicates": {"level": 0.95}}), encoding="utf-8")
    if manifest:
        (out / "campaign").mkdir()
        (out / "campaign" / "manifest.json").write_text(json.dumps(
            {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    return out, path


def test_the_reference_reading_sets_every_arm_beside_four_constructions_of_the_reference(tmp_path):
    out, _ = _reference_dir(tmp_path)
    t = RD.cmd_reference(out, REF_RULE)
    ref = t["reference"].set_index(["construction", "fold"])
    assert ref.loc[("blocked", "covtype"), "config_source"] == "incumbent"
    assert ref.loc[("blocked", "covtype"), "report_value"] == pytest.approx(0.45)
    assert ref.loc[("blocked_without_tuned", "covtype"), "config_id"] == 1
    assert ref.loc[("blocked_without_tuned", "covtype"), "report_value"] == pytest.approx(0.40)
    assert ref.loc[("blocked", "shuttle"), "status"].startswith("region too short")
    cells = t["cells"].set_index(["construction", "arm", "fold"])["delta"]
    # the published reference is the tuned configuration read where it was picked: (10 * 0.95 + 8 * 0.45) / 18
    assert cells[("current", "confstream", "covtype")] == pytest.approx(0.50 - 13.1 / 18)
    assert cells[("blocked", "confstream", "covtype")] == pytest.approx(0.05)      # 0.50 - 0.45, reporting blocks
    # the published reference on the same reporting blocks: here it is the tuned configuration `blocked` picks,
    # so the two rows agree; `current` differs from them by the windows it reads
    assert cells[("current_on_reporting_blocks", "confstream", "covtype")] == pytest.approx(0.05)
    assert cells[("current_on_reporting_blocks", "default", "covtype")] == pytest.approx(-0.15)
    assert ("current_on_reporting_blocks", "confstream", "shuttle") not in cells.index   # no blocked reference there
    like = t["cells"].set_index(["construction", "arm", "fold"]).loc[("current_on_reporting_blocks", "confstream", "covtype")]
    assert like["n_common"] == 8 and not pd.isna(like["n_point_undetermined"])     # paired on the reporting windows
    assert cells[("blocked_without_tuned", "confstream", "covtype")] == pytest.approx(0.10)
    assert cells[("blocked", "default", "covtype")] == pytest.approx(-0.15)
    assert ("blocked", "confstream", "shuttle") not in cells.index                 # no reference, no reading
    assert ("current", "confstream", "shuttle") in cells.index                     # the published one is read there
    two = t["cells"].set_index(["construction", "arm", "fold"]).loc[("blocked", "confstream", "covtype")]
    assert two["n_replicates"] == 2                                                # one row per tuner seed
    # no window of the arm is paired with a window of the reference there: the point-support counts stay empty
    by = t["cells"].set_index(["construction", "arm", "fold"])
    assert all(pd.isna(two[c]) for c in RD.UNPAIRED_COLS) and two["n_common"] == 8  # the arm's reporting windows
    assert not any(pd.isna(by.loc[("current", "confstream", "covtype"), c]) for c in RD.UNPAIRED_COLS)
    grp = t["groups"].query("level == 'group' and unit == 'real' and arm == 'confstream'").set_index("construction")
    assert pd.isna(grp.loc["blocked", "n_point_undetermined"]) and not pd.isna(grp.loc["current", "n_point_undetermined"])
    s = t["summary"].set_index("construction")
    assert tuple(s.loc["blocked", ["n_cells", "n_ok", "n_too_short", "n_other"]]) == (2, 1, 1, 0)
    assert list(t["summary"].columns) == RD.REFERENCE_SUMMARY_COLS
    g = t["groups"].query("level == 'group' and unit == 'real' and arm == 'confstream'").set_index("construction")
    assert g.loc["blocked", "delta_block_mean"] == pytest.approx(0.05) and g.loc["blocked", "n_blocks"] == 1


def test_the_reference_command_checks_the_declared_blocks_and_reads_others_only_as_exploratory(tmp_path):
    out, path = _reference_dir(tmp_path)
    RD.main(["reference", "--out-dir", str(out), "--declared", str(path)])
    rep = out / "report" / "readings_declared" / "reference"
    assert {p.name for p in rep.iterdir()} == {"reference.csv", "cells.csv", "blocks.csv", "groups.csv",
                                               "summary.csv", "selection.csv", "reference.md"}
    md = (rep / "reference.md").read_text(encoding="utf-8")
    assert "PLACEHOLDERS NOT DECIDED: static_reference" in md and "blocks of 5" in md and "descriptive" in md
    assert "minus ONE number" in md and "the reference's own noise is in none of them" in md
    assert "under these two constructions an arm is read on the reporting blocks only" in md
    with pytest.raises(SystemExit, match="static_reference.block_windows = 1 was asked for"):
        RD.main(["reference", "--out-dir", str(out), "--declared", str(path), "--block-windows", "1"])
    RD.main(["reference", "--out-dir", str(out), "--declared", str(path), "--exploratory", "--block-windows", "1",
             "--min-blocks", "1"])
    other = out / "report" / "exploratory" / "reference"
    assert (other / "reference.md").read_text(encoding="utf-8").startswith("# reference\n\nEXPLORATORY")
    assert pd.read_csv(other / "summary.csv")["n_ok"].tolist() == [2, 2]            # blocks of one: shuttle has enough
    assert pd.read_csv(rep / "summary.csv")["block_windows"].tolist() == [5, 5]     # the declared reading is untouched


def test_the_reference_command_refuses_a_dir_without_the_sweeps_windows_or_without_the_rule(tmp_path):
    out, path = _reference_dir(tmp_path)
    (out / "sweep_windows.jsonl").unlink()
    with pytest.raises(SystemExit, match="sweep_windows.jsonl is missing or empty"):
        RD.main(["reference", "--out-dir", str(out), "--declared", str(path)])
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no static_reference rule"):
        RD.main(["reference", "--out-dir", str(out), "--declared", str(bare), "--exploratory"])


def test_the_reference_command_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    out, path = _reference_dir(tmp_path)
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_declared", "reference", "--out-dir", str(out),
                           "--declared", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("reference") and (out / "report" / "readings_declared" / "reference").is_dir()


def test_the_reference_reading_reads_every_arm_on_the_same_algorithms(tmp_path):
    """RepStream has no distance parameter, so it has no scaled_default run: its default's windows are read."""
    from tests.test_conf_report import _run, _window, _write_jsonl

    out = tmp_path / "full_v2"
    values = {"DBSTREAM": {"default": 0.30, "scaled_default": 0.35, "oracle_static": 0.50},
              "RepStream": {"default": 0.20, "oracle_static": 0.50}}
    runs, windows, sw = [], [], []
    for algo, arms in values.items():
        for arm, v in arms.items():
            runs.append(_run(algo, arm, None, fold="covtype", model_seed=None, tail_from=22))
            windows += [_window(algo, arm, None, w, fold="covtype", model_seed=None, lag_ari_win=v) for w in range(20, 40)]
        sw += [{"algo": algo, "fold": "covtype", "seed": None, "config_id": 1, "window": w, "lag_ari_win": 0.50}
               for w in range(20, 40)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    _write_jsonl(out / "sweep_windows.jsonl", sw)
    t = RD.cmd_reference(out, {**REF_RULE, "arms": ["default", "scaled_default"]})
    cells = t["cells"].set_index(["construction", "arm", "algo"])["delta"]
    for construction in ("current", "blocked", "blocked_without_tuned", "current_on_reporting_blocks"):
        assert cells[(construction, "scaled_default", "DBSTREAM")] == pytest.approx(-0.15)     # its own run
        assert cells[(construction, "scaled_default", "RepStream")] == pytest.approx(-0.30)    # its default's windows
    g = t["groups"].query("level == 'group' and unit == 'real'")
    assert set(g["n_algorithms"]) == {2}                                    # every arm, every construction


def test_the_reference_reading_takes_the_level_of_a_cells_interval_from_the_declaration(tmp_path):
    out, path = _reference_dir(tmp_path)
    RD.main(["reference", "--out-dir", str(out), "--declared", str(path)])
    md = (out / "report" / "readings_declared" / "reference" / "reference.md").read_text(encoding="utf-8")
    assert "at level 0.95 (`replicates.level`)" in md and "(algorithm, stream) cells left out" in md
    assert "`current_on_reporting_blocks`" in md and "reads the default's windows here" in md
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM], "static_reference": REF_RULE,
                                 "replicates": {"level": 0.90}}), encoding="utf-8")
    RD.main(["reference", "--out-dir", str(out), "--declared", str(other), "--exploratory"])
    assert "at level 0.9 (`replicates.level`)" in (out / "report" / "exploratory" / "reference" / "reference.md").read_text()
    bare = tmp_path / "bare.json"                 # a declared file that states no level: refused, unless exploratory
    bare.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM], "static_reference": REF_RULE}),
                    encoding="utf-8")
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "bare.json", "sha256": D_sha(bare)}}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="states no replicates.level"):
        RD.main(["reference", "--out-dir", str(out), "--declared", str(bare)])
    RD.main(["reference", "--out-dir", str(out), "--declared", str(bare), "--exploratory"])


def D_sha(path):
    from conf_pipeline import declared as D

    return D.sha256_of(path)


# --- the published configuration inside the sweep's own runs (plan 4 of 2026-11-20) ---------------------

def _publish(out, config_id):
    """Write ``oracle_static.json``: the published reference of DBSTREAM uses ``config_id`` on both streams."""
    (out / "oracle_static.json").write_text(json.dumps(
        {"DBSTREAM": {fold: {"config_id": config_id} for fold in ("covtype", "shuttle")}}), encoding="utf-8")


def test_the_selection_cost_is_read_inside_the_sweeps_own_runs(tmp_path):
    out, _ = _reference_dir(tmp_path)
    _publish(out, C.INCUMBENT_ID_BASE + 1)                  # the tuned configuration: best over the whole region
    t = RD.cmd_reference(out, REF_RULE)
    ref = t["reference"].set_index(["construction", "fold"])
    assert set(RD.PUBLISHED_COLS) <= set(t["reference"].columns)
    row = ref.loc[("blocked", "covtype")]                   # blocked picks that same configuration
    assert (row["published_config_id"], row["published_report_value"]) == (C.INCUMBENT_ID_BASE + 1, pytest.approx(0.45))
    assert row["selection_cost"] == pytest.approx(0.0)
    plain = ref.loc[("blocked_without_tuned", "covtype")]   # config 1 reports 0.40; the published one reads 0.45 there
    assert plain["selection_cost"] == pytest.approx(0.05) and plain["published_report_value"] == pytest.approx(0.45)
    assert pd.isna(ref.loc[("blocked", "shuttle"), "selection_cost"])            # no blocked reference: no cost
    s = t["selection"].set_index(["construction", "group"])
    assert list(t["selection"].columns) == RD.SELECTION_COLS
    assert tuple(s.loc[("blocked", "real"), ["n_cells", "n_same_configuration", "n_blocks"]]) == (1, 1, 1)
    assert s.loc[("blocked", "real"), "selection_cost"] == pytest.approx(0.0)
    assert s.loc[("blocked_without_tuned", "real"), "selection_cost"] == pytest.approx(0.05)
    assert s.loc[("blocked_without_tuned", "real"), "n_same_configuration"] == 0


def test_the_selection_cost_holds_no_difference_between_a_rerun_and_the_sweeps_run(tmp_path):
    from tests.test_conf_report import _write_jsonl

    out, _ = _reference_dir(tmp_path)
    _publish(out, C.INCUMBENT_ID_BASE + 1)
    rows = [json.loads(line) for line in (out / "windows.jsonl").read_text().splitlines()]
    for r in rows:                                          # a seeded algorithm: the rerun is another run
        if r["arm"] == "oracle_static" and r.get("lag_ari_win") is not None:
            r["lag_ari_win"] += 0.02
    _write_jsonl(out / "windows.jsonl", rows)
    t = RD.cmd_reference(out, REF_RULE)
    cells = t["cells"].set_index(["construction", "arm", "fold"])["delta"]
    like, blocked = cells[("current_on_reporting_blocks", "confstream", "covtype")], cells[("blocked", "confstream", "covtype")]
    assert blocked - like == pytest.approx(0.02)            # one configuration, and still the two rows differ
    ref = t["reference"].set_index(["construction", "fold"])
    assert ref.loc[("blocked", "covtype"), "selection_cost"] == pytest.approx(0.0)       # the sweep against itself


def test_without_a_published_configuration_the_reference_table_keeps_its_columns_empty(tmp_path):
    out, _ = _reference_dir(tmp_path)                       # no oracle_static.json in the dir
    t = RD.cmd_reference(out, REF_RULE)
    assert set(RD.PUBLISHED_COLS) <= set(t["reference"].columns)
    assert t["reference"]["selection_cost"].isna().all() and t["selection"].empty
    assert list(t["selection"].columns) == RD.SELECTION_COLS
    assert RD.published_on_reporting(pd.DataFrame(), {("A", "f"): 1}, 22, 5, "lag_ari_win") == {}


# --- the headroom probe: the rule's cells on the realisation set aside for choosing (plan 4b) -------------------

HEADROOM_RULE = {"gap": 0.05, "ceiling": 0.90, "split": "crossfit", "anchor": ["confstream", "frozen_prefix"],
                 "metric": "ari"}
#: (algo, fold) -> (confstream, frozen_prefix) on every tail window of the one replicate; None: the arm did not run.
#: k_drift and k_drift_same_ids are one source block; scale_drift another (both param_drift); static_overlap
#: (other_synth) a third.
PROBE_CELLS = {("DBSTREAM", "scale_drift"): (0.60, 0.40), ("DBSTREAM", "k_drift"): (0.97, 0.90),
               ("DBSTREAM", "k_drift_same_ids"): (0.43, 0.40), ("DBSTREAM", "static_overlap"): (0.50, 0.50),
               ("STREAMKMeans", "scale_drift"): (0.85, 0.70), ("STREAMKMeans", "static_overlap"): (0.70, 0.62),
               ("STREAMKMeans", "k_drift"): (0.55, None)}


def _probe_dir(tmp_path, sha=None):
    from conf_pipeline import declared as D
    from tests.test_conf_report import _run, _window, _write_jsonl

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["headroom.gap", "headroom.ceiling"], "families": [FAM],
                                "headroom": HEADROOM_RULE}), encoding="utf-8")
    out = tmp_path / "headroom_probe_v2"
    runs, windows = [], []
    for (algo, fold), values in PROBE_CELLS.items():
        for arm, v in zip(HEADROOM_RULE["anchor"], values):
            if v is None:
                continue
            runs.append(_run(algo, arm, 101, fold=fold, model_seed=None, tail_from=22, data_seed=1000))
            # window 21 is before the tail and must not be read
            windows += [_window(algo, arm, 101, w, fold=fold, model_seed=None, lag_ari_win=0.0 if w == 21 else v)
                        for w in (21, 22, 23)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": sha or D.sha256_of(path)}}}),
        encoding="utf-8")
    return out, path


def _grid_counts(grid, gap, ceiling, group):
    row = grid[(grid["gap"] == gap) & (grid["ceiling"] == ceiling) & (grid["group"] == group)]
    assert len(row) == 1, (gap, ceiling, group)
    return tuple(int(row.iloc[0][c]) for c in ("n_cells", "n_cells_in", "n_blocks", "n_blocks_in", "n_algorithms_in"))


def test_the_headroom_probe_counts_what_each_pair_of_thresholds_lets_in_and_marks_the_declared_pair(tmp_path):
    out, path = _probe_dir(tmp_path)
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path), "--gaps", "0.02,0.25",
             "--ceilings", "0.95"])
    rep = out / "report" / "readings_declared" / "headroom-probe"
    assert {p.name for p in rep.iterdir()} == {"cells.csv", "grid.csv", "headroom-probe.md"}
    cells = pd.read_csv(rep / "cells.csv").set_index(["algo", "fold"])
    assert list(cells.columns) == ["group", "block", "gap", "n_replicates", "gap_min", "gap_max", "top_arm",
                                   "top_value"] and len(cells) == 7
    assert cells.loc[("DBSTREAM", "k_drift"), "gap"] == pytest.approx(0.07)
    assert cells.loc[("DBSTREAM", "k_drift"), "top_value"] == pytest.approx(0.97)
    assert cells.loc[("DBSTREAM", "k_drift_same_ids"), "block"] == "k_drift"
    assert pd.isna(cells.loc[("STREAMKMeans", "k_drift"), "gap"])          # no reading of frozen_prefix: never let in
    grid = pd.read_csv(rep / "grid.csv")
    # the two pairs of the flags and the declared one, each per group and over all streams
    assert sorted({(g, c) for g, c in zip(grid["gap"], grid["ceiling"])}) == [(0.02, 0.95), (0.05, 0.90), (0.25, 0.95)]
    assert set(grid.loc[grid["declared"], "gap"]) == {0.05} and set(grid.loc[grid["declared"], "ceiling"]) == {0.90}
    assert list(grid["group"].unique()) == ["param_drift", "other_synth", "all"]
    # cells, let in, source blocks, blocks with a cell let in, algorithms with a cell let in
    assert _grid_counts(grid, 0.05, 0.90, "all") == (7, 3, 3, 2, 2)       # DB and SK scale_drift, SK static_overlap
    assert _grid_counts(grid, 0.05, 0.90, "param_drift") == (5, 2, 2, 1, 2)
    assert _grid_counts(grid, 0.05, 0.90, "other_synth") == (2, 1, 1, 1, 1)
    # a lower gap lets in DB k_drift_same_ids (0.03), so the block k_drift; DB k_drift (0.97) stays above 0.95
    assert _grid_counts(grid, 0.02, 0.95, "all") == (7, 4, 3, 3, 2)
    assert _grid_counts(grid, 0.25, 0.95, "all") == (7, 0, 3, 0, 0)       # no cell has a gap above 0.25
    md = (rep / "headroom-probe.md").read_text(encoding="utf-8")
    assert "PLACEHOLDERS NOT DECIDED: headroom.gap, headroom.ceiling" in md and "EXPLORATORY" not in md
    assert "tests nothing" in md and "The dir was made under the declared file read here" in md
    assert ("data seed 1000 (`_common.SELECTION_DATA_SEED`), the realisation of every generated stream set aside for "
            "choosing: the sweep chooses the static reference of the generated streams on it too, and the readings of "
            "the evaluation realisations (data seeds 1001 to 1010) do not read it.") in md
    assert "The ceiling is checked on confstream, frozen_prefix" in md and "every arm a contrast compares" in md
    assert ("The declared pair (gap 0.05, ceiling 0.9): over every stream, 3 of 7 cells let in; source blocks with a "
            "cell let in: 2 of 3; algorithms with a cell let in: 2.") in md


def test_by_default_the_grid_holds_the_declared_pair_once_among_nine(tmp_path):
    out, path = _probe_dir(tmp_path)
    t = RD.cmd_headroom_probe(out, HEADROOM_RULE, RD.PROBE_GAPS, RD.PROBE_CEILINGS)[0]
    every = t["grid"].query("group == 'all'")
    assert len(every) == 9 and int(every["declared"].sum()) == 1
    assert (every.loc[every["declared"], ["gap", "ceiling"]].values.tolist()) == [[0.05, 0.90]]
    assert _grid_counts(t["grid"], 0.10, 0.80, "all") == (7, 1, 3, 1, 1)        # DB scale_drift only (SK's is at 0.85)
    assert _grid_counts(t["grid"], 0.10, 0.80, "other_synth") == (2, 0, 1, 0, 0)


def test_the_headroom_probe_refuses_a_dir_made_under_another_declared_file_unless_exploratory(tmp_path):
    out, path = _probe_dir(tmp_path, sha="0" * 64)
    with pytest.raises(SystemExit, match="changed since"):
        RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path)])
    assert not (out / "report").exists()
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path), "--exploratory"])
    rep = out / "report" / "exploratory" / "headroom-probe"
    assert (rep / "headroom-probe.md").read_text(encoding="utf-8").startswith("# headroom-probe\n\nEXPLORATORY")
    assert len(pd.read_csv(rep / "grid.csv").query("group == 'all'")) == 9
    assert not (out / "report" / "readings_declared").exists()
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no headroom rule"):
        RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(bare), "--exploratory"])


def test_read_as_the_plan_reads_it_after_the_decision_the_probe_marks_the_decided_pair_and_names_its_own_file(
        tmp_path):
    """The plan's step passes --exploratory: once the author has decided the thresholds, the file on disk is no
    longer the one the dir was made under, and the reading takes the pair from the file on disk."""
    from conf_pipeline import declared as D

    out, made_under = _probe_dir(tmp_path)
    decided = tmp_path / "decided.json"
    decided.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM],
                                   "headroom": {**HEADROOM_RULE, "gap": 0.10, "ceiling": 0.80}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since"):                    # without the flag: refused
        RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(decided)])
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(decided), "--exploratory"])
    rep = out / "report" / "exploratory" / "headroom-probe"
    grid = pd.read_csv(rep / "grid.csv")
    every = grid.query("group == 'all'")
    assert every.loc[every["declared"], ["gap", "ceiling"]].values.tolist() == [[0.10, 0.80]]
    assert len(every) == 9 and _grid_counts(grid, 0.10, 0.80, "all") == (7, 1, 3, 1, 1)
    md = (rep / "headroom-probe.md").read_text(encoding="utf-8")
    assert md.startswith("# headroom-probe\n\nEXPLORATORY") and "PLACEHOLDERS" not in md
    assert (f"The dir was made under another declared analysis than the one read here: its campaign names "
            f"declared.json with SHA-256 {D.sha256_of(made_under)}.") in md
    assert D.sha256_of(decided) in md and "The declared pair (gap 0.1, ceiling 0.8): over every stream, 1 of 7" in md


def test_the_headroom_probe_says_so_when_its_runs_read_another_realisation(tmp_path):
    out, path = _probe_dir(tmp_path)
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    (out / "runs.jsonl").write_text("\n".join(json.dumps({**r, "data_seed": 1001}) for r in rows) + "\n")
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path)])
    md = (out / "report" / "readings_declared" / "headroom-probe" / "headroom-probe.md").read_text(encoding="utf-8")
    assert "data seed 1001" in md and "not the realisation set aside for choosing" in md


def test_the_headroom_probe_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    out, path = _probe_dir(tmp_path)
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_declared", "headroom-probe", "--out-dir",
                           str(out), "--declared", str(path), "--gaps", "0.05", "--ceilings", "0.9"],
                          capture_output=True, text=True, cwd=str(C.REPO_ROOT))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("headroom-probe")
    grid = pd.read_csv(out / "report" / "readings_declared" / "headroom-probe" / "grid.csv")
    assert len(grid) == 3 and grid["declared"].all()           # the one pair is the declared one: per group and all


def test_the_headroom_probe_checks_the_ceiling_over_the_arms_report_checks_it_over(tmp_path, monkeypatch):
    from conf_pipeline import report
    from tests.test_conf_report import _run, _window, _write_jsonl

    out, path = _probe_dir(tmp_path)
    # default above the ceiling on every cell: no contrast readable on this dir compares it (no scaled_default)
    runs = [*C.read_jsonl(out / "runs.jsonl")]
    windows = [*C.read_jsonl(out / "windows.jsonl")]
    for algo, fold in PROBE_CELLS:
        runs.append(_run(algo, "default", None, fold=fold, model_seed=None, tail_from=22, data_seed=1000))
        windows += [_window(algo, "default", None, w, fold=fold, model_seed=None, lag_ari_win=0.99) for w in (22, 23)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    tables, arms, _ = RD.cmd_headroom_probe(out, HEADROOM_RULE, RD.PROBE_GAPS, RD.PROBE_CEILINGS)
    assert arms == report.ceiling_arms(["default", "confstream", "frozen_prefix"]) == ["confstream", "frozen_prefix"]
    assert _grid_counts(tables["grid"], 0.05, 0.90, "all") == (7, 3, 3, 2, 2)          # as without the default rows
    # the probe asks report's function: the two cannot drift
    monkeypatch.setattr(report, "ceiling_arms", lambda present: ["frozen_prefix"])
    assert RD.cmd_headroom_probe(out, HEADROOM_RULE, RD.PROBE_GAPS, RD.PROBE_CEILINGS)[1] == ["frozen_prefix"]


# --- the headroom probe: two runs per cell, the rule it informs, the protocol it was made under (fix round of 4b) ---

#: (algo, fold) -> tuner seed -> (confstream, frozen_prefix) on every tail window of that run; None: the arm did not
#: run. DBSTREAM on scale_drift: one run above 0.05 and one below, mean above; STREAMKMeans on static_overlap: one run
#: above, mean below; DBSTREAM on k_drift ran one seed.
TWO_RUNS = {("DBSTREAM", "scale_drift"): {101: (0.60, 0.40), 102: (0.44, 0.40)},
            ("STREAMKMeans", "static_overlap"): {101: (0.50, 0.50), 102: (0.58, 0.50)},
            ("DBSTREAM", "k_drift"): {101: (0.70, 0.60)},
            ("STREAMKMeans", "k_drift"): {101: (0.55, None), 102: (0.57, None)}}


def _two_run_dir(tmp_path, split="crossfit", protocol=None):
    """The probe's layout with two tuner seeds on data seed 1000, a declared file of ``split``, and a campaign
    manifest that records ``protocol`` (none recorded when None)."""
    from conf_pipeline import declared as D
    from tests.test_conf_report import _run, _window, _write_jsonl

    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM],
                                "headroom": {**HEADROOM_RULE, "split": split}}), encoding="utf-8")
    out = tmp_path / "headroom_probe_v2"
    runs, windows = [], []
    for (algo, fold), by_seed in TWO_RUNS.items():
        for seed, values in by_seed.items():
            for arm, v in zip(HEADROOM_RULE["anchor"], values):
                if v is not None:
                    runs.append(_run(algo, arm, seed, fold=fold, model_seed=None, tail_from=22, data_seed=1000))
                    windows += [_window(algo, arm, seed, w, fold=fold, model_seed=None, lag_ari_win=v)
                                for w in (22, 23)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}},
         **({"protocol": protocol} if protocol is not None else {})}), encoding="utf-8")
    return out, path


def _md(out):
    return (out / "report" / "readings_declared" / "headroom-probe" / "headroom-probe.md").read_text(encoding="utf-8")


def test_a_cell_shows_its_runs_beside_their_mean_and_the_grid_filters_on_the_mean(tmp_path):
    out, path = _two_run_dir(tmp_path)
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path)])
    rep = out / "report" / "readings_declared" / "headroom-probe"
    cells = pd.read_csv(rep / "cells.csv").set_index(["algo", "fold"])
    db, sk = cells.loc[("DBSTREAM", "scale_drift")], cells.loc[("STREAMKMeans", "static_overlap")]
    assert (db["n_replicates"], db["gap"], db["gap_min"], db["gap_max"]) == (2, pytest.approx(0.12),
                                                                              pytest.approx(0.04), pytest.approx(0.20))
    assert (sk["n_replicates"], sk["gap"], sk["gap_min"], sk["gap_max"]) == (2, pytest.approx(0.04),
                                                                              pytest.approx(0.0), pytest.approx(0.08))
    assert cells.loc[("DBSTREAM", "k_drift"), "n_replicates"] == 1
    assert cells.loc[("STREAMKMeans", "k_drift"), "n_replicates"] == 0          # no reading of frozen_prefix
    assert pd.isna(cells.loc[("STREAMKMeans", "k_drift"), "gap_min"])
    # on the mean, as the declared rule filters: DBSTREAM's scale_drift in (one run below 0.05), STREAMKMeans's
    # static_overlap out (one run above)
    assert _grid_counts(pd.read_csv(rep / "grid.csv"), 0.05, 0.90, "all") == (4, 2, 3, 2, 1)
    md = _md(out)
    assert "Here a cell's gap is the mean of 1 to 2 runs (`n_replicates`" in md
    assert "so their spread is the tuner's, not that of the realisations the declared rule averages over" in md
    # the numbers of the generated configs: ten realisations of a generated stream, five tuner seeds of a real one
    assert ("The declared rule (split `crossfit`) filters a cell for each half of its replicates on the mean of the "
            "other half: 5 of the 10 replicates of a generated stream; 3 or 2 of the 5 replicates of a real stream, in "
            "e3_mechanism_v2, e8_factorial, full_v2. A cell near a threshold here may fall on the other side "
            "there.") in md
    assert ("The two thresholds also apply to the real-stream cells of e3_mechanism_v2 and full_v2, which this probe "
            "does not read.") in md


def test_the_note_on_the_declared_split_follows_the_split_declared(tmp_path):
    out, path = _two_run_dir(tmp_path, split="none")
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path)])
    md = _md(out)
    assert ("The declared rule (split `none`) filters a cell on the mean of all its replicates: the 10 replicates of a "
            "generated stream; the 5 replicates of a real stream") in md
    assert "half" not in md.split("The declared rule (split `none`)")[1].split("\n")[0]


def test_the_notes_say_whether_the_probe_was_made_under_the_protocol_of_the_campaigns_it_stands_in_for(tmp_path):
    now = RD._generated("e3_mechanism_v2")["protocol"]
    assert now == RD._generated("e8_factorial")["protocol"]
    same, path = _two_run_dir(tmp_path / "same", protocol={**now, "data_seed": C.SELECTION_DATA_SEED})
    RD.main(["headroom-probe", "--out-dir", str(same), "--declared", str(path)])
    assert ("The protocol the dir's campaign manifest records is, data_seed left out, the protocol e3_mechanism_v2 "
            "and e8_factorial are generated with now.") in _md(same)
    moved, path = _two_run_dir(tmp_path / "moved", protocol={**now, "data_seed": 1000, "h": 500, "e_size": 10})
    RD.main(["headroom-probe", "--out-dir", str(moved), "--declared", str(path)])
    assert ("The protocol the dir's campaign manifest records is NOT, data_seed left out, the protocol the probe "
            "stands in for: e3_mechanism_v2's differs in e_size, h; e8_factorial's differs in e_size, h.") in _md(moved)
    bare, path = _two_run_dir(tmp_path / "bare")
    RD.main(["headroom-probe", "--out-dir", str(bare), "--declared", str(path)])
    assert "The dir's campaign manifest records no protocol" in _md(bare)


def test_the_ceiling_is_checked_on_a_third_arm_a_readable_contrast_compares(tmp_path):
    from tests.test_conf_report import _run, _window, _write_jsonl

    out, path = _probe_dir(tmp_path)
    runs, windows = [*C.read_jsonl(out / "runs.jsonl")], [*C.read_jsonl(out / "windows.jsonl")]
    # frozen_ensemble - frozen_prefix is readable here: frozen_ensemble at 0.95 keeps DBSTREAM's scale_drift out
    runs.append(_run("DBSTREAM", "frozen_ensemble", 101, fold="scale_drift", model_seed=None, tail_from=22,
                     data_seed=1000))
    windows += [_window("DBSTREAM", "frozen_ensemble", 101, w, fold="scale_drift", model_seed=None, lag_ari_win=0.95)
                for w in (22, 23)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    tables, arms, _ = RD.cmd_headroom_probe(out, HEADROOM_RULE, RD.PROBE_GAPS, RD.PROBE_CEILINGS)
    assert arms == ["confstream", "frozen_ensemble", "frozen_prefix"]
    cells = tables["cells"].set_index(["algo", "fold"])
    assert cells.loc[("DBSTREAM", "scale_drift"), "top_arm"] == "frozen_ensemble"
    assert _grid_counts(tables["grid"], 0.05, 0.90, "all") == (7, 2, 3, 2, 1)     # (7, 3, 3, 2, 2) on the anchor alone


def test_a_dir_without_an_ok_run_of_both_anchor_arms_is_refused_and_nothing_is_written(tmp_path):
    import subprocess
    import sys

    from tests.test_conf_report import _run, _write_jsonl

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="holds no ok run of confstream or frozen_prefix"):
        RD.main(["headroom-probe", "--out-dir", str(empty), "--exploratory"])
    one = tmp_path / "one"
    _write_jsonl(one / "runs.jsonl", [_run("DBSTREAM", "confstream", 101, fold="scale_drift", model_seed=None),
                                      _run("DBSTREAM", "frozen_prefix", 101, fold="scale_drift", model_seed=None,
                                           status="error")])
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_declared", "headroom-probe", "--out-dir",
                           str(one), "--exploratory"], capture_output=True, text=True, cwd=str(C.REPO_ROOT))
    assert done.returncode == 1 and "holds no ok run of frozen_prefix, an arm of the declared anchor" in done.stderr
    assert sorted(p.name for p in empty.iterdir()) == [] and sorted(p.name for p in one.iterdir()) == ["runs.jsonl"]


def test_the_evaluation_seeds_the_notes_name_come_from_the_generated_configs(tmp_path, monkeypatch):
    assert RD.evaluation_data_seeds() == list(range(1001, 1011))
    e3 = RD._generated("e3_mechanism_v2")
    for g in e3["groups"]:
        if any(C.is_synthetic(f) for f in g.get("folds", e3["folds"])):
            g["tuner_seeds"] = [101, 102, 103]
    (tmp_path / "campaigns").mkdir()
    (tmp_path / "campaigns" / "e3_mechanism_v2.json").write_text(json.dumps(e3), encoding="utf-8")
    monkeypatch.setattr(RD, "CAMPAIGNS_DIR", tmp_path / "campaigns")
    assert RD.evaluation_data_seeds() == [1001, 1002, 1003]
    out, path = _two_run_dir(tmp_path)
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path)])
    assert "the readings of the evaluation realisations (data seeds 1001 to 1003) do not read it" in _md(out)
