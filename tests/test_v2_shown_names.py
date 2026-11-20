"""The name a report prints for a label variant that stands for its reference (_common.shown_names)."""
import sys

from conf_pipeline import _common as C
from conf_pipeline import analyze, report
from conf_pipeline import followup as F
from conf_pipeline import robustness as R
from conf_pipeline import selection as S
from tests._split_fixture import make_out_dir

V2 = ("DenStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")
ARMS = ("default", "scaled_default", "confstream", "frozen_prefix")
REPORTS = (".csv", ".md", ".dat", ".txt")


def test_a_label_variant_is_printed_under_its_references_name_only_where_the_reference_never_ran():
    assert C.shown_names(V2) == {"HPStreamStableLabels": "HPStream"}
    assert C.shown_names(("HPStream", "HPStreamStableLabels", "DenStream")) == {}
    assert C.shown_names(("DenStream", "DenStreamPatchedFast")) == {}       # an implementation variant keeps its name
    assert C.shown_names(["HPStreamStableLabels", None, float("nan")]) == {"HPStreamStableLabels": "HPStream"}


def test_relabelling_rewrites_whole_names_in_reports_and_never_touches_the_logs(tmp_path):
    out = make_out_dir(tmp_path / "v2", arms=ARMS, algos=V2)
    assert C.algos_on_file(out) == set(V2)
    rep = out / "report"
    rep.mkdir()
    (rep / "t.csv").write_text("algo,candidates,value\nHPStreamStableLabels,DenStream;HPStreamStableLabels,1\n")
    (rep / "t.md").write_text("# t\n\nHPStreamStableLabels wins; see members/HPStreamStableLabels__covtype__seed101.jsonl\n")
    (rep / "fig.png").write_bytes(b"\x89PNG HPStreamStableLabels")
    logs = (out / "runs.jsonl").read_text()
    changed = C.relabel_reports([rep], out)
    assert {p.name for p in changed} == {"t.csv", "t.md"}
    assert (rep / "t.csv").read_text() == "algo,candidates,value\nHPStream,DenStream;HPStream,1\n"
    md = (rep / "t.md").read_text()
    assert "HPStream wins" in md and "members/HPStreamStableLabels__covtype__seed101.jsonl" in md   # a file name is kept
    last = md.rstrip().splitlines()[-1]
    assert last.startswith(C.SHOWN_NOTE) and "`HPStream` is the class `HPStreamStableLabels`" in last
    assert (out / "runs.jsonl").read_text() == logs and b"HPStreamStableLabels" in (rep / "fig.png").read_bytes()
    assert C.relabel_reports([rep], out) == []                               # done once: nothing more to rewrite
    both = make_out_dir(tmp_path / "both", arms=ARMS, algos=("DenStream", "HPStream", "HPStreamStableLabels"))
    (both / "t.csv").write_text("algo\nHPStreamStableLabels\n")
    assert C.relabel_reports([both / "t.csv"], both) == []                   # the reference ran too: both keep their names
    assert "HPStreamStableLabels" in (both / "t.csv").read_text()


def _texts(folder):
    return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix in REPORTS}


def test_the_report_commands_print_hpstream_on_a_dir_without_the_reference(tmp_path):
    out = make_out_dir(tmp_path / "v2", arms=ARMS, algos=V2)
    analyze.main(["--out-dir", str(out)])
    F.main(["equivalence", "--out-dir", str(out), "--n-boot", "50", "--min-denominator", "0"])
    report.main(["--out-dir", str(out)])
    report.main(["--out-dir", str(out), "--contrasts"])
    S.main(["--out-dir", str(out), "--lobo", "--lobo-plan-from-runs"])
    S.main(["--out-dir", str(out)])
    texts = _texts(out / "report")
    assert len(texts) > 20 and any("HPStream" in t for t in texts.values())
    for name, text in texts.items():
        body = "\n".join(line for line in text.splitlines() if not line.startswith(C.SHOWN_NOTE))
        assert "HPStreamStableLabels" not in body.replace("HPStreamStableLabels__", ""), name
        if name.endswith(".md"):
            assert text.rstrip().splitlines()[-1].startswith(C.SHOWN_NOTE), name
    assert "HPStreamStableLabels" in (out / "runs.jsonl").read_text()        # the logs keep the class that ran
    header = (out / "report" / "ranks_confstream.csv").read_text().splitlines()[0].split(",")
    assert "HPStream" in header and "HPStreamStableLabels" not in header


def test_a_dir_that_holds_the_reference_too_is_written_as_before(tmp_path):
    out = make_out_dir(tmp_path / "both", arms=ARMS, algos=("DenStream", "HPStream", "RepStream", "HPStreamStableLabels"))
    report.main(["--out-dir", str(out), "--contrasts"])
    texts = _texts(out / "report")
    assert any("HPStreamStableLabels" in t for t in texts.values())
    assert not any(C.SHOWN_NOTE in t for t in texts.values())


def test_robustness_and_the_declared_readings_hand_their_files_to_the_relabelling(tmp_path, monkeypatch):
    from conf_pipeline import readings_declared as RD
    from tests.test_conf_robustness import _toy_out_dir
    from tests.test_v2_readings_declared import _sources_dir

    seen = []
    monkeypatch.setattr(C, "relabel_reports", lambda paths, *dirs: seen.append((list(paths), dirs)) or [])
    toy = _toy_out_dir(tmp_path / "toy")
    monkeypatch.setattr(sys, "argv", ["robustness", "--out-dir", str(toy), "--n-boot", "20"])
    R.main()
    paths, dirs = seen[-1]
    assert [str(d) for d in dirs] == [str(toy)] and any(str(p).endswith("robustness.md") for p in paths)
    out, declared = _sources_dir(tmp_path)                    # writes tmp_path/declared.json and tmp_path/full_v2
    RD.main(["sources", "--out-dir", str(out), "--declared", str(declared)])
    paths, dirs = seen[-1]
    assert [str(d) for d in dirs] == [str(out)] and str(paths[0]).endswith("sources")


def _printed(folder, names):
    """The report files ``names`` of ``folder`` print HPStream, never the class outside a file name, and an .md
    ends with the note."""
    for name in names:
        text = (folder / name).read_text(encoding="utf-8")
        body = "\n".join(line for line in text.splitlines() if not line.startswith(C.SHOWN_NOTE))
        assert "HPStream" in body and "HPStreamStableLabels" not in body.replace("HPStreamStableLabels__", ""), name
        if name.endswith(".md"):
            assert text.rstrip().splitlines()[-1].startswith(C.SHOWN_NOTE), name


def test_the_snapshot_evaluation_of_a_run_prints_hpstream(tmp_path):
    import json

    from conf_pipeline import identity_audit as IA
    from tests.test_snapshot_eval import _run

    rows = [r for r in _run(True) if r["kind"] == "window"]
    for r in rows:
        r.update(algo="HPStreamStableLabels", fold="static_overlap", arm="confstream")
    (tmp_path / "windows.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows) + "\n")
    (tmp_path / "runs.jsonl").write_text(json.dumps({"kind": "run", "algo": "HPStreamStableLabels",
                                                     "fold": "static_overlap", "arm": "confstream", "seed": 1,
                                                     "status": "ok"}) + "\n")
    md = IA.main(["--read-run", str(tmp_path)])
    _printed(md.parent, ("per_stream.csv", "per_group.csv", "snapshot_eval.md"))
    assert "HPStreamStableLabels" in (tmp_path / "windows.jsonl").read_text()     # the log keeps the class


def test_the_repeatability_check_prints_hpstream_before_a_strict_failure(tmp_path):
    import pytest

    from conf_pipeline import repeat as RP
    from tests.test_conf_repeat import _split_dir

    a = _split_dir(tmp_path / "a", 101, 201, members=False, algo="HPStreamStableLabels", arm="confstream")
    b = _split_dir(tmp_path / "b", 101, 201, members=False, algo="HPStreamStableLabels", arm="confstream")
    with pytest.raises(SystemExit):                                     # no member logs: the strict check fails
        RP.main(["--a", str(a), "--b", str(b), "--out", str(tmp_path / "rep"), "--strict", "--require-members"])
    _printed(tmp_path / "rep", ("jobs.csv", "repeat.md"))


def test_analyze_and_robustness_hand_every_dir_they_read_to_the_relabelling(tmp_path, monkeypatch):
    from tests.test_conf_robustness import _toy_out_dir

    seen = []
    monkeypatch.setattr(C, "relabel_reports", lambda paths, *dirs: seen.append((list(paths), dirs)) or [])
    out = make_out_dir(tmp_path / "v2", arms=ARMS, algos=V2)
    full = make_out_dir(tmp_path / "full", arms=ARMS, algos=("DenStream", "HPStream", "SOStream"))
    analyze.main(["--out-dir", str(out), "--full-out-dir", str(full)])
    assert [str(d) for d in seen[-1][1]] == [str(out), str(full)]
    toy = _toy_out_dir(tmp_path / "toy")
    monkeypatch.setattr(sys, "argv", ["robustness", "--out-dir", str(toy), "--n-boot", "20",
                                      "--reference-dir", f"rerun={full}"])
    R.main()
    assert [str(d) for d in seen[-1][1]] == [str(toy), str(full)]


def test_a_table_read_back_from_a_report_joins_the_class_that_ran():
    import pandas as pd

    names = C.shown_names(V2)
    mine = pd.DataFrame({"algo": ["all", "DenStream", "HPStreamStableLabels"], "point": [0.1, 0.2, 0.3]})
    printed = mine.assign(algo=["all", "DenStream", "HPStream"])
    for published in (printed, mine):                      # a file already relabelled, and one written before
        j = C.under_shown_names(mine, names).merge(C.under_shown_names(published, names), on="algo",
                                                   suffixes=("", "_pub"))
        assert list(j["algo"]) == ["all", "DenStream", "HPStream"] and (j["point"] == j["point_pub"]).all()
    assert C.under_shown_names(mine, {}) is mine                             # a dir that holds the reference
    assert list(C.under_shown_names(mine[["point"]], names).columns) == ["point"]


def test_the_post_freeze_reproduction_check_keeps_the_variants_rows_in_a_relabelled_report(tmp_path):
    import pandas as pd

    out = make_out_dir(tmp_path / "v2", arms=ARMS, algos=V2)
    F.cmd_post_freeze(out, n_boot=20, workers=1)
    pf = out / "report" / "followup" / "post-freeze"
    con = pd.read_csv(pf / "contrasts.csv")
    first = con["start"].iloc[0]
    con = con[(con["subset"] == "all runs") & (con["start"] == first)
              & con["contrast"].isin(["confstream - default", "confstream - frozen_prefix"])]
    assert (con["algo"] == "HPStreamStableLabels").any()
    pub = con[["contrast", "unit", "group", "algo", "point", "low", "high"]].rename(columns={"contrast": "statistic"})
    pub = pub.assign(reference=R.REFERENCE_CONSTRUCTIONS[0], metric="ari",
                     algo=pub["algo"].replace({"HPStreamStableLabels": "HPStream"}))
    (out / "report" / "robustness").mkdir(parents=True, exist_ok=True)
    pub.to_csv(out / "report" / "robustness" / "unit_statistics.csv", index=False)
    F.cmd_post_freeze(out, n_boot=20, workers=1)
    rep = pd.read_csv(pf / "reproduction.csv")
    row = rep[rep["check"].str.contains("report/robustness/unit_statistics.csv", regex=False)].iloc[0]
    assert row["n"] == len(pub) and row["max_abs_diff"] < 1e-9
