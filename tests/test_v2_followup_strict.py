"""followup post-freeze --strict: a timing violation is an exit code (spec 2026-11-12, section 12.1)."""
import pandas as pd
import pytest

from conf_pipeline import followup as F


def _audit(tmp_path, n_bad):
    rep = F.followup_dir(tmp_path, "post-freeze")
    path = rep / "timing_audit.csv"
    pd.DataFrame([{"check": "first scored window", "source": "members", "n_checked": 10, "n_violations": n_bad,
                   "example": ""}], columns=F.AUDIT_COLS).to_csv(path, index=False)
    return [path]


def test_strict_passes_a_clean_audit_and_fails_a_violated_or_empty_one(tmp_path):
    assert F.audit_verdict(_audit(tmp_path, 0)) == (True, "10 checks made, 0 violations")
    ok, note = F.audit_verdict(_audit(tmp_path, 3))
    assert not ok and "3 violations" in note
    (tmp_path / "e").mkdir()
    rep = F.followup_dir(tmp_path / "e", "post-freeze")
    pd.DataFrame(columns=F.AUDIT_COLS).to_csv(rep / "timing_audit.csv", index=False)
    ok, note = F.audit_verdict([rep / "timing_audit.csv"])
    assert not ok and "nothing was checked" in note


def test_the_audit_reads_the_window_rows_of_the_sensitivity_twins_too(tmp_path):
    """Found on the preflight of full_v2: the lifecycle log holds the twins' decisions, and the window rows the
    audit joined them with left the twins out, so every decision on a twin read as a violation."""
    import json

    rows = [{"kind": "window", "algo": "DBSTREAM", "fold": fold, "seed": 101, "arm": "confstream", "window": 1,
             "incumbent_id": 0, "status": "ok"} for fold in ("covtype", "covtype_raw", "scale_drift_std")]
    (tmp_path / "windows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert set(F._window_rows(tmp_path)["fold"]) == {"covtype", "covtype_raw", "scale_drift_std"}


def test_the_unit_bootstrap_leaves_the_twins_out_and_survives_a_table_of_twins_only():
    """Found on the preflight: lagged-validity crashed (np.concatenate of nothing) on cells of twin streams."""
    cells = pd.DataFrame({"algo": ["DBSTREAM"] * 3, "fold": ["covtype", "covtype_raw", "scale_drift_std"],
                          "value": [0.2, 0.9, 0.9]})
    b = F.unit_bootstrap(cells, n_boot=20)
    real = b[(b["group"] == "real") & (b["algo"] == "pooled")]
    assert len(real) == 1 and real["point"].iloc[0] == pytest.approx(0.2)
    assert F.unit_bootstrap(cells[cells["fold"] != "covtype"], n_boot=20).empty
