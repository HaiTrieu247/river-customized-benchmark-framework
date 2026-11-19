"""conf_pipeline.declared: what a reading may and may not do with the analysis declared before the runs."""
import json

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
