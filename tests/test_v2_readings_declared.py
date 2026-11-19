"""conf_pipeline.readings_declared: the primary contrasts, on tables small enough to check by hand."""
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
    assert "all seven units on one side" in text
    assert not any(n.startswith(("PLACEHOLDERS", "EXPLORATORY")) for n in notes)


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
