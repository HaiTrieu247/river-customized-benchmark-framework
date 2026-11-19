"""The release bundle (conf_pipeline.release): what it holds, that it is immutable, that --verify catches a change."""
import json
import os
import stat
from pathlib import Path

import pytest

from conf_pipeline import release as RL

PROV = {"framework": {"commit": "abc123", "dirty": False, "changed_files": []},
        "river": {"commit": "def456", "dirty": False, "changed_files": []},
        "code_sha256": "c0de", "python": "3.13.0", "packages_sha256": "p4ck"}


def _out_dir(root: Path, name: str, with_sweep=True) -> Path:
    d = root / "conf_pipeline" / "out" / name
    (d / "members").mkdir(parents=True)
    (d / "report").mkdir()
    (d / "runs.jsonl").write_text('{"kind": "run", "status": "ok"}\n')
    (d / "windows.jsonl").write_text('{"kind": "window"}\n')
    if with_sweep:
        (d / "sweep.jsonl").write_text("{}\n")
    (d / "manifest.json").write_text(json.dumps({"streams": {"covtype": {"content_sha256": "aa"},
                                                             "scale_drift/data_seed=1001": {"content_sha256": "bb"}}}))
    (d / "members" / "A__covtype__seed101__confstream.jsonl").write_text("{}\n")
    (d / "report" / "summary.csv").write_text("a,b\n1,2\n")
    return d


def _plan(root: Path, out_dirs):
    plan = {"name": "p", "state_dir": str(root / "state"), "steps": [
        {"name": "read", "module": "conf_pipeline.report", "args": ["--out-dir", "conf_pipeline/out/full_v2"]},
        {"name": "budgets", "module": "conf_pipeline.readings_v2",
         "args": ["budgets", "--dirs", "e=conf_pipeline/out/full_v2_prefix", "--out", "conf_pipeline/out/full_v2"]},
        {"name": "data check", "module": "conf_pipeline.label_reach", "args": ["--folds", "rialto"]}]}
    (root / "state").mkdir()
    (root / "state" / "runall.jsonl").write_text('{"step": "read", "passed": true}\n')
    path = root / "plan.json"
    path.write_text(json.dumps(plan))
    return path


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, b = _out_dir(tmp_path, "full_v2"), _out_dir(tmp_path, "full_v2_prefix", with_sweep=False)
    plan = _plan(tmp_path, [a, b])
    bundle = RL.build([Path("conf_pipeline/out/full_v2"), Path("conf_pipeline/out/full_v2_prefix")],
                      tmp_path / "bundle", plan_path=plan, provenance=PROV, code_archives=False)
    return tmp_path, bundle


def test_the_bundle_holds_every_listed_part(built):
    _, bundle = built
    m = json.loads((bundle / "MANIFEST.json").read_text())
    assert m["provenance"]["framework"]["commit"] == "abc123"
    files = set(m["files"])
    for f in ("results/full_v2/runs.jsonl", "results/full_v2/windows.jsonl", "results/full_v2/sweep.jsonl",
              "results/full_v2/manifest.json", "results/full_v2/members/A__covtype__seed101__confstream.jsonl",
              "results/full_v2/report/summary.csv", "configs/plan.json", "runall.jsonl", "data_checksums.json",
              "environment/packages.txt", "rebuild.sh", "README.md"):
        assert f in files, f
    assert "sweep.jsonl" in m["out_dirs"]["full_v2_prefix"]["absent"]
    assert "sweep.jsonl" not in m["out_dirs"]["full_v2"]["absent"]
    sums = json.loads((bundle / "data_checksums.json").read_text())
    assert sums["full_v2"]["scale_drift/data_seed=1001"] == "bb"


def test_every_file_is_read_only_and_the_bundle_verifies(built):
    _, bundle = built
    for p in bundle.rglob("*"):
        if p.is_file():
            assert not (p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)), p
    assert RL.verify(bundle) == []


def test_verify_names_a_changed_a_missing_and_an_unlisted_file(built):
    _, bundle = built
    target = bundle / "results" / "full_v2" / "runs.jsonl"
    os.chmod(target, 0o644)
    target.write_text('{"kind": "run", "status": "error"}\n')
    gone = bundle / "results" / "full_v2" / "report" / "summary.csv"
    os.chmod(gone.parent, 0o755)
    gone.unlink()
    os.chmod(bundle / "results", 0o755)
    (bundle / "results" / "stray.txt").write_text("x")
    problems = RL.verify(bundle)
    assert any("changed" in p and "results/full_v2/runs.jsonl" in p for p in problems)
    assert any("missing" in p and "summary.csv" in p for p in problems)
    assert any("not listed" in p and "stray.txt" in p for p in problems)


def test_the_rebuild_script_reads_the_bundle_and_leaves_data_checks_out(built):
    _, bundle = built
    sh = (bundle / "rebuild.sh").read_text()
    assert 'python -m conf_pipeline.report --out-dir "$WORK/full_v2" || failed=' in sh
    assert sh.rstrip().endswith('echo "every step rebuilt into $WORK"')
    assert '"e=$WORK/full_v2_prefix"' in sh and "conf_pipeline/out/" not in sh
    assert "label_reach" not in sh


def test_a_bundle_is_never_written_over_and_a_dirty_tree_is_refused(built, tmp_path):
    root, bundle = built
    with pytest.raises(SystemExit, match="exists"):
        RL.build([Path("conf_pipeline/out/full_v2")], bundle, provenance=PROV, code_archives=False)
    dirty = {**PROV, "framework": {"commit": "abc123", "dirty": True, "changed_files": ["conf_pipeline/run.py"]}}
    with pytest.raises(SystemExit, match="run.py"):
        RL.build([Path("conf_pipeline/out/full_v2")], root / "b2", provenance=dirty, code_archives=False)
    ok = RL.build([Path("conf_pipeline/out/full_v2")], root / "b3", provenance=dirty, code_archives=False,
                  allow_dirty=True)
    assert json.loads((ok / "MANIFEST.json").read_text())["provenance"]["framework"]["dirty"] is True


def test_logs_can_be_left_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _out_dir(tmp_path, "full_v2")
    b = RL.build([Path("conf_pipeline/out/full_v2")], tmp_path / "b", provenance=PROV, code_archives=False,
                 logs="none")
    files = json.loads((b / "MANIFEST.json").read_text())["files"]
    assert not any("/members/" in f for f in files) and "results/full_v2/runs.jsonl" in files


def test_the_out_dirs_of_a_plan_are_its_campaigns_and_its_readers(tmp_path, monkeypatch):
    from conf_pipeline import campaign as K

    monkeypatch.chdir(tmp_path)
    base = json.loads((Path(K.__file__).parent / "campaigns" / "e3_mechanism.json").read_text())
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({**base, "out_dir": "conf_pipeline/out/x"}))
    plan = {"name": "p", "state_dir": str(tmp_path / "s"), "steps": [
        {"name": "x runs", "campaign": str(cfg), "stage": "runs"},
        {"name": "x2", "campaign": str(cfg), "stage": "runs", "config_name": "x2",
         "override": {"out_dir": "conf_pipeline/out/x2"}},
        {"name": "rep", "module": "conf_pipeline.report", "args": ["--out-dir", "conf_pipeline/out/y"]}]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    dirs, configs = RL.plan_out_dirs(path)
    assert dirs == [Path("conf_pipeline/out/x"), Path("conf_pipeline/out/x2")]
    assert {p.name for p in configs} == {"c.json", "x2.json"}


def test_verify_on_a_directory_that_is_not_a_bundle_says_so(tmp_path):
    assert RL.verify(tmp_path) == [f"missing: MANIFEST.json ({tmp_path} is not a release bundle)"]


def test_the_rebuild_script_runs_on_and_reports_the_steps_that_failed(built, tmp_path):
    import subprocess

    _, bundle = built
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text('#!/bin/sh\ncase "$*" in *readings_v2*) exit 3;; esac\nexit 0\n')
    os.chmod(fake / "python", 0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "WORK": str(tmp_path / "w")}
    proc = subprocess.run(["sh", "rebuild.sh"], cwd=bundle, env=env, capture_output=True, text=True)
    assert proc.returncode == 1 and "budgets" in proc.stderr and "read" not in proc.stderr.replace("readings", "")
    assert (tmp_path / "w" / "full_v2" / "runs.jsonl").exists()


# --- found by the review of plan 5 ------------------------------------------------------------------

def _two_level_plan(tmp_path):
    """A plan like v2_all.json: a preflight of a campaign under _preflight/, the campaign itself, a module
    step that writes a dir of its own, and a reader."""
    from conf_pipeline import campaign as K

    base = json.loads((Path(K.__file__).parent / "campaigns" / "e3_mechanism.json").read_text())
    cfg = tmp_path / "full_v2.json"
    cfg.write_text(json.dumps({**base, "out_dir": "conf_pipeline/out/full_v2"}))
    for d in ("conf_pipeline/out/full_v2", "conf_pipeline/out/_preflight/full_v2", "conf_pipeline/out/prelock"):
        _out_dir(tmp_path, d.removeprefix("conf_pipeline/out/"))
    plan = {"name": "p", "state_dir": str(tmp_path / "state"), "steps": [
        {"name": "preflight full_v2 runs", "campaign": str(cfg), "stage": "runs", "config_name": "preflight_full_v2",
         "override": {"out_dir": "conf_pipeline/out/_preflight/full_v2"}, "require_ok": True},
        {"name": "label reach", "module": "conf_pipeline.label_reach",
         "args": ["--folds", "rialto", "--out-dir", "conf_pipeline/out/prelock"]},
        {"name": "full_v2 runs", "campaign": str(cfg), "stage": "runs"},
        {"name": "rep", "module": "conf_pipeline.report", "args": ["--out-dir", "conf_pipeline/out/full_v2"]}]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path, cfg


def test_a_plan_with_a_preflight_releases_both_under_their_own_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path, cfg = _two_level_plan(tmp_path)
    dirs, configs = RL.plan_out_dirs(path)
    assert dirs == [Path("conf_pipeline/out/_preflight/full_v2"), Path("conf_pipeline/out/prelock"),
                    Path("conf_pipeline/out/full_v2")]
    assert cfg in configs and any(p.name == "preflight_full_v2.json" for p in configs)
    bundle = RL.build(dirs, tmp_path / "bundle", plan_path=path, configs=configs, provenance=PROV,
                      code_archives=False)
    files = json.loads((bundle / "MANIFEST.json").read_text())["files"]
    assert "results/full_v2/runs.jsonl" in files and "results/_preflight/full_v2/runs.jsonl" in files
    assert "results/prelock/runs.jsonl" in files and "configs/full_v2.json" in files


def test_a_build_that_fails_midway_leaves_nothing_behind_and_can_be_retried(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _out_dir(tmp_path, "full_v2")
    real = RL.shutil.copytree
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real(*a, **k)

    monkeypatch.setattr(RL.shutil, "copytree", flaky)
    with pytest.raises(OSError, match="disk full"):
        RL.build([Path("conf_pipeline/out/full_v2")], tmp_path / "b", provenance=PROV, code_archives=False)
    assert not (tmp_path / "b").exists() and not list(tmp_path.glob(".b.partial*"))
    monkeypatch.setattr(RL.shutil, "copytree", real)
    assert RL.verify(RL.build([Path("conf_pipeline/out/full_v2")], tmp_path / "b", provenance=PROV,
                              code_archives=False)) == []


def test_the_manifest_hash_is_kept_outside_the_bundle_and_verify_checks_it(built):
    root, bundle = built
    side = bundle.parent / f"{bundle.name}.MANIFEST.sha256"
    assert side.read_text().split()[0] == RL.sha256(bundle / "MANIFEST.json")
    # rewrite one file and its manifest entry consistently: only the hash outside the bundle catches it
    target = bundle / "results" / "full_v2" / "runs.jsonl"
    for p in (target, bundle / "MANIFEST.json"):
        os.chmod(p, 0o644)
    target.write_text("forged\n")
    m = json.loads((bundle / "MANIFEST.json").read_text())
    m["files"]["results/full_v2/runs.jsonl"]["sha256"] = RL.sha256(target)
    (bundle / "MANIFEST.json").write_text(json.dumps(m))
    assert any("MANIFEST.json" in p for p in RL.verify(bundle))


def test_the_rebuild_writes_outside_the_bundle_by_default(built):
    _, bundle = built
    sh = (bundle / "rebuild.sh").read_text()
    assert 'WORK="${WORK:-$(dirname "$PWD")/$(basename "$PWD").rebuilt}"' in sh
    readme = (bundle / "README.md").read_text()
    assert '$(basename "$PWD").src' in readme and "mkdir -p src/" not in readme


@pytest.mark.parametrize("who, prov_over", [
    ("framework", {"framework": {"commit": "unknown", "dirty": None, "changed_files": []}}),
    ("river", {"river": {"commit": "def456", "dirty": True, "changed_files": ["river/cluster/x.py"]}}),
])
def test_an_unknown_or_dirty_tree_of_either_repository_is_refused(tmp_path, monkeypatch, who, prov_over):
    monkeypatch.chdir(tmp_path)
    _out_dir(tmp_path, "full_v2")
    with pytest.raises(SystemExit, match=who):
        RL.build([Path("conf_pipeline/out/full_v2")], tmp_path / "b", provenance={**PROV, **prov_over},
                 code_archives=False)


def test_each_dir_says_whether_its_runs_came_from_the_code_released(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _out_dir(tmp_path, "full_v2")
    m = json.loads((d / "manifest.json").read_text())
    (d / "manifest.json").write_text(json.dumps({**m, "code": {"code_sha256": "old"}}))
    b = RL.build([Path("conf_pipeline/out/full_v2")], tmp_path / "b", provenance=PROV, code_archives=False)
    entry = json.loads((b / "MANIFEST.json").read_text())["out_dirs"]["full_v2"]
    assert entry["run_code_sha256"] == "old" and entry["code_matches_release"] is False


# --- found by the review of the declared analysis (plan 1 of 2026-11-19) -------------------------------

def _declared_plan(tmp_path):
    """A plan like v2_all.json since the declared analysis: a campaign whose config names the declared file
    by its hash, and the primary reading on the campaign's dir."""
    from conf_pipeline import campaign as K

    declared = tmp_path / "conf_pipeline" / "campaigns" / "declared_v2.json"
    declared.parent.mkdir(parents=True)
    declared.write_text('{"schema": 1, "placeholders": [], "families": []}\n')
    ref = {"file": "conf_pipeline/campaigns/declared_v2.json", "sha256": RL.sha256(declared)}
    base = json.loads((Path(K.__file__).parent / "campaigns" / "e3_mechanism.json").read_text())
    cfg = tmp_path / "e3_mechanism_v2.json"
    cfg.write_text(json.dumps({**base, "out_dir": "conf_pipeline/out/e3_mechanism_v2", "declared_analysis": ref}))
    plan = {"name": "p", "state_dir": str(tmp_path / "state"), "steps": [
        {"name": "e3 runs", "campaign": str(cfg), "stage": "runs"},
        {"name": "primary contrasts (e3_mechanism_v2)", "module": "conf_pipeline.readings_declared",
         "blocking": False, "args": ["primary", "--out-dir", "conf_pipeline/out/e3_mechanism_v2"]}]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path, ref


def _name_declared(d: Path, ref) -> None:
    (d / "campaign").mkdir(exist_ok=True)
    (d / "campaign" / "manifest.json").write_text(json.dumps({"config": {"declared_analysis": ref}}))


def test_the_bundle_holds_the_declared_file_and_reruns_the_primary_reading(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path, ref = _declared_plan(tmp_path)
    _name_declared(_out_dir(tmp_path, "e3_mechanism_v2"), ref)
    dirs, configs = RL.plan_out_dirs(path)
    assert dirs == [Path("conf_pipeline/out/e3_mechanism_v2")]
    assert Path("conf_pipeline/campaigns/declared_v2.json") in configs
    bundle = RL.build(dirs, tmp_path / "bundle", plan_path=path, configs=configs, provenance=PROV,
                      code_archives=False)
    m = json.loads((bundle / "MANIFEST.json").read_text())
    assert m["files"]["configs/declared_v2.json"]["sha256"] == ref["sha256"]
    sh = (bundle / "rebuild.sh").read_text()
    assert 'python -m conf_pipeline.readings_declared primary --out-dir "$WORK/e3_mechanism_v2" || failed=' in sh
    entry = m["out_dirs"]["e3_mechanism_v2"]
    assert entry["declared_sha256"] == ref["sha256"] and entry["declared_matches_release"] is True


def test_each_dir_says_whether_its_campaign_named_the_bundled_declared_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path, ref = _declared_plan(tmp_path)
    _name_declared(_out_dir(tmp_path, "e3_mechanism_v2"), {**ref, "sha256": "0" * 64})
    _out_dir(tmp_path, "full_v2")                       # no campaign manifest: nothing to compare
    dirs, configs = RL.plan_out_dirs(path)
    b = RL.build([*dirs, Path("conf_pipeline/out/full_v2")], tmp_path / "b", plan_path=path, configs=configs,
                 provenance=PROV, code_archives=False)
    out = json.loads((b / "MANIFEST.json").read_text())["out_dirs"]
    assert out["e3_mechanism_v2"]["declared_matches_release"] is False
    assert out["full_v2"]["declared_sha256"] is None and out["full_v2"]["declared_matches_release"] is None


def test_the_label_reach_file_goes_into_the_bundle_and_is_not_missed_where_it_never_was(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = _out_dir(tmp_path, "full_v2")
    _out_dir(tmp_path, "full_v2_prefix", with_sweep=False)
    (a / "label_reach.jsonl").write_text('{"kind": "fold", "fold": "covtype"}\n')
    bundle = RL.build([Path("conf_pipeline/out/full_v2"), Path("conf_pipeline/out/full_v2_prefix")],
                      tmp_path / "bundle", provenance=PROV, code_archives=False)
    m = json.loads((bundle / "MANIFEST.json").read_text())
    assert "results/full_v2/label_reach.jsonl" in m["files"]
    assert "results/full_v2_prefix/label_reach.jsonl" not in m["files"]
    assert "label_reach.jsonl" not in m["out_dirs"]["full_v2_prefix"]["absent"]
