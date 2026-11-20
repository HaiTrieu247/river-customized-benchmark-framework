"""conf_pipeline.declared: what a reading may and may not do with the analysis declared before the runs."""
import json
from pathlib import Path

import pytest

from conf_pipeline import declared as D

FAM = {"name": "real", "campaign": "e3_mechanism_v2", "group": "real", "unit": "block", "metric": "ari",
       "alternative": "two-sided", "alpha": 0.05, "contrasts": [["confstream", "frozen_prefix"]]}


def _file(tmp_path, families):
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": families,
                                "equivalence": {"absolute": 0.05, "relative": 0.25}}), encoding="utf-8")
    return path


def _campaign_dir(root, sha):
    out = root / "out"
    (out / "campaign").mkdir(parents=True)
    config = {"declared_analysis": {"file": "x", "sha256": sha}} if sha else {}
    (out / "campaign" / "manifest.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    return out


def test_the_file_on_disk_loads_and_states_its_placeholders():
    d = D.load()
    assert d["schema"] == 1 and d["families"] and isinstance(d["placeholders"], list)


def test_a_family_with_four_primary_contrasts_or_none_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="at most 3"):
        D.load(_file(tmp_path, [{**FAM, "contrasts": [["a", "b"]] * 4}]))
    with pytest.raises(SystemExit, match="at most 3"):
        D.load(_file(tmp_path, [{**FAM, "contrasts": []}]))


def test_a_file_without_a_family_list_is_refused(tmp_path):
    for body in ({"schema": 1, "placeholders": []}, {"schema": 1, "families": {"real": FAM}}):
        path = tmp_path / "declared.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        with pytest.raises(SystemExit, match="no family list"):
            D.load(path)


@pytest.mark.parametrize("key", ["campaign", "group", "unit", "metric", "alternative", "alpha", "contrasts"])
def test_a_family_lacking_a_key_is_refused_by_its_name(tmp_path, key):
    with pytest.raises(SystemExit, match=f"family real lacks.*{key}"):
        D.load(_file(tmp_path, [{k: v for k, v in FAM.items() if k != key}]))


def test_a_family_without_a_name_is_refused_by_its_position(tmp_path):
    with pytest.raises(SystemExit, match=r"family #2 lacks.*name"):
        D.load(_file(tmp_path, [FAM, {k: v for k, v in FAM.items() if k != "name"}]))


def test_two_families_of_one_name_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="family real is declared twice"):
        D.load(_file(tmp_path, [FAM, {**FAM, "group": "synthetic"}]))


@pytest.mark.parametrize("over, problem", [
    ({"alternative": "both"}, "alternative 'both'"),
    ({"metric": "purity"}, "metric 'purity'"),
    ({"alpha": 0}, "alpha 0"),
    ({"alpha": 1.0}, "alpha 1.0"),
    ({"alpha": "0.05"}, "alpha '0.05'"),
    ({"alpha": True}, "alpha True"),
    ({"contrasts": [["confstream"]]}, "not a pair of two different strings"),
    ({"contrasts": [["confstream", "confstream"]]}, "not a pair of two different strings"),
    ({"contrasts": [["confstream", 3]]}, "not a pair of two different strings"),
    ({"contrasts": ["ab"]}, "not a pair of two different strings"),
    ({"contrasts": [["confstream", "frozen_prefix"], ["confstream", "frozen_prefix"]]}, "repeated"),
    ({"contrasts": [["confstream", "frozen_prefix"], ["frozen_prefix", "confstream"]]}, "repeated"),
])
def test_a_malformed_family_is_refused_when_the_file_is_loaded(tmp_path, over, problem):
    with pytest.raises(SystemExit) as caught:
        D.load(_file(tmp_path, [{**FAM, **over}]))
    message = str(caught.value)
    assert message.startswith("family real") and problem in message, message


def test_a_dir_made_under_this_file_is_accepted_and_any_other_is_refused(tmp_path):
    f = _file(tmp_path, [FAM])
    assert D.check(_campaign_dir(tmp_path / "a", D.sha256_of(f)), f)["families"][0]["name"] == "real"
    with pytest.raises(SystemExit, match="changed since"):
        D.check(_campaign_dir(tmp_path / "b", "0" * 64), f)
    with pytest.raises(SystemExit, match="before the analysis was declared"):
        D.check(_campaign_dir(tmp_path / "c", None), f)
    with pytest.raises(SystemExit, match="no campaign manifest"):
        D.check(tmp_path / "nowhere", f)


def test_a_reading_cannot_be_handed_a_value_that_was_not_declared(tmp_path):
    d = D.load(_file(tmp_path, [FAM]))
    assert D.value(d, "equivalence.relative") == 0.25
    assert D.require(d, "equivalence.absolute") == 0.05 == D.require(d, "equivalence.absolute", 0.05)
    with pytest.raises(SystemExit, match="declared analysis says 0.05"):
        D.require(d, "equivalence.absolute", 0.02)


def test_a_dir_made_before_any_declaration_has_none_and_one_made_under_it_is_checked(tmp_path):
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [],
                                "equivalence": {"absolute": 0.05}}), encoding="utf-8")
    old = tmp_path / "old"
    old.mkdir()
    assert D.of_dir(old, path) is None                                    # no campaign manifest
    (old / "campaign").mkdir()
    (old / "campaign" / "manifest.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert D.of_dir(old, path) is None                                    # a campaign that names no declaration
    new = tmp_path / "new"
    (new / "campaign").mkdir(parents=True)
    ref = {"file": "declared.json", "sha256": D.sha256_of(path)}
    (new / "campaign" / "manifest.json").write_text(json.dumps({"config": {"declared_analysis": ref}}),
                                                    encoding="utf-8")
    assert D.of_dir(new, path)["equivalence"] == {"absolute": 0.05}
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since"):
        D.of_dir(new, path)


def test_every_reading_opens_with_the_same_lines_on_what_was_checked(tmp_path):
    declared = {"placeholders": ["families", "headroom"]}
    assert [n.split(":")[0] for n in D.head_lines(declared, exploratory=True)] == ["EXPLORATORY",
                                                                                 "PLACEHOLDERS NOT DECIDED"]
    assert D.head_lines(declared, exploratory=False)[0].startswith("PLACEHOLDERS NOT DECIDED: families, headroom")
    assert D.head_lines({"placeholders": []}, exploratory=False) == [] == D.head_lines(None, exploratory=False)
    path = tmp_path / "declared.json"
    path.write_text("{}", encoding="utf-8")
    line = D.checked_line(path)
    assert line.startswith("DECLARED") and str(path) in line and D.sha256_of(path) in line and "checked" in line
    assert D.UNDECLARED.startswith("NOT DECLARED")


def test_a_key_the_declared_analysis_does_not_state_is_refused_by_name():
    declared = {"equivalence": {"absolute": 0.05}}
    with pytest.raises(SystemExit, match="states no equivalence.relative"):
        D.require(declared, "equivalence.relative", 0.25)
    assert D.require(declared, "equivalence.absolute", 0.05) == 0.05


def test_a_reading_prints_the_declared_file_relative_to_the_repository_never_the_home_directory():
    assert D.shown(D.DEFAULT) == "conf_pipeline/campaigns/declared_v2.json"
    line = D.checked_line(D.DEFAULT)
    assert "conf_pipeline/campaigns/declared_v2.json" in line and str(Path.home()) not in line
    outside = Path("/somewhere/else/declared.json")
    assert D.shown(outside) == str(outside)                         # a file outside the repository: as given


def test_a_dir_that_names_no_declaration_says_its_values_are_those_of_its_flags():
    assert D.UNDECLARED.startswith("NOT DECLARED")
    assert "flags" in D.UNDECLARED and "placeholders" in D.UNDECLARED


# --- a reading of the run plan refuses a dir that names no declared analysis (plan 4 of 2026-11-20) -------

def test_a_required_declaration_refuses_a_dir_that_names_none(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    assert D.of_dir(bare) is None                                           # read as it always was
    with pytest.raises(SystemExit, match="names no declared analysis .* --require-declared was given"):
        D.of_dir(bare, required=True)
    old = tmp_path / "old"                                                   # a manifest written before the declaration
    (old / "campaign").mkdir(parents=True)
    (old / "campaign" / "manifest.json").write_text(json.dumps({"config": {"name": "full_v2"}}), encoding="utf-8")
    assert D.of_dir(old) is None
    with pytest.raises(SystemExit, match="names no declared analysis"):
        D.of_dir(old, required=True)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": []}), encoding="utf-8")
    new = tmp_path / "new"
    (new / "campaign").mkdir(parents=True)
    (new / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    assert D.of_dir(new, path, required=True) == D.load(path)               # a declared dir is read as before


def test_the_declared_readings_refuse_an_undeclared_dir_under_require_declared(tmp_path):
    from conf_pipeline import followup as F
    from conf_pipeline import report
    from conf_pipeline import selection as S
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "v2", arms=("default", "scaled_default", "confstream", "frozen_prefix"),
                       algos=("DenStream", "RepStream", "SOStream", "HPStreamStableLabels"))   # no manifest: undeclared
    calls = ((report.main, ["--out-dir", str(out), "--contrasts"]),
             (F.main, ["equivalence", "--out-dir", str(out), "--n-boot", "20", "--min-denominator", "0"]),
             (S.main, ["--out-dir", str(out), "--lobo", "--lobo-plan-from-runs"]))
    for main, argv in calls:
        with pytest.raises(SystemExit, match="names no declared analysis .* --require-declared was given"):
            main([*argv, "--require-declared"])
    assert not (out / "report").exists()                                     # refused before anything is written
    for main, argv in calls:                                                 # without the flag: read as before
        main(argv)
    assert (out / "report" / "contrasts" / "contrasts.md").exists()
    with pytest.raises(SystemExit, match="--require-declared belongs to --lobo"):
        S.main(["--out-dir", str(out), "--require-declared"])
