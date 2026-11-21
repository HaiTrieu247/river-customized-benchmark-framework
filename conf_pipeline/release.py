"""An immutable release of a finished experimental plan (spec 2026-11-12, section 12.8).

    python -m conf_pipeline.release --plan conf_pipeline/campaigns/v2_all.json --into release_v2
    python -m conf_pipeline.release --out-dirs conf_pipeline/out/full_v2 --into release_full_v2
    python -m conf_pipeline.release --verify release_v2

A bundle holds:

- ``MANIFEST.json``: every file of the bundle with its size and SHA-256; the framework's and River's
  commits and whether their trees were clean (``manifest.code_provenance``); the Python version; for every
  out dir, the result files it did not have, whether its runs came from the code released
  (``code_matches_release``) and whether its campaign named the declared analysis bundled in ``configs/``
  by that file's hash (``declared_matches_release``; None when nothing is compared);
- ``environment/packages.txt``: every installed distribution as ``name==version``;
- ``code/framework.tar`` and ``code/river.tar``: ``git archive HEAD`` of both repositories;
- ``configs/``: the plan file, every campaign config it runs, derived ones included, and the declared
  analysis those configs name;
- ``results/<out dir>/``: the result tables (``runs.jsonl``, ``windows.jsonl``, ``sweep*.jsonl``,
  ``oracle_static.json``, ``environment.jsonl``, and ``label_reach.jsonl`` where a dir has it), the run and campaign manifests, the reports and, with
  ``--logs copy`` (the default), the member, shadow, lifecycle and prediction logs;
- ``data_checksums.json``: the content hash of every stream each out dir read, from its run manifest;
- ``data_check.json`` and ``data_check_against_runs.json``, when the plan's data check (``conf_pipeline.data_check``)
  has written its file: the digests of the streams taken before the runs, and for each stream whether the
  digests the out dirs recorded for it at that cap equal them (the release's last message names the streams
  whose digests differ; a file of another layout stops the release before anything is written);
- ``runall.jsonl``: the plan's step log, when there is one;
- ``rebuild.sh``: every reading step of the plan (report, analyze, robustness, selection, followup,
  readings_v2, readings_declared, identity_audit, repeat) with its paths moved into the bundle; it copies ``results/`` to a
  work dir first, since the bundle is read-only;
- ``README.md``.

A bundle is never written into a directory that has content, and every file of it is made read-only.
It is refused when the framework's tree has changes that are not committed, unless ``--allow-dirty``.
``--verify`` recomputes every hash and lists the files that changed, went missing or were added.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import _common as C

RESULT_FILES = ("runs.jsonl", "windows.jsonl", "sweep.jsonl", "sweep_windows.jsonl", "oracle_static.json",
                "manifest.json", "environment.jsonl")
#: Result files only some dirs have by design (the k-means reference is read once, into the main run's dir):
#: copied where they exist, never reported absent.
OPTIONAL_FILES = ("label_reach.jsonl",)
ALWAYS_DIRS = ("campaign", "report")
LOG_DIRS = ("members", "shadow", "lifecycle", "predictions")
#: The modules whose steps only read results and write reports: what ``rebuild.sh`` reruns.
READER_MODULES = ("conf_pipeline.report", "conf_pipeline.analyze", "conf_pipeline.robustness",
                  "conf_pipeline.selection", "conf_pipeline.followup", "conf_pipeline.readings_v2",
                  "conf_pipeline.readings_declared", "conf_pipeline.identity_audit", "conf_pipeline.repeat")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_out_dirs(plan_path: Path) -> tuple[list[Path], list[Path]]:
    """The out dirs of a plan, in plan order, once each: every campaign stage's (the preflight's included), and
    every existing dir a module step names with ``--out-dir`` (the data check's); and the configs the campaign
    stages run, base and derived, with the declared analysis they name (``declared_analysis.file``, relative
    to the repository like the plan's other paths)."""
    from . import campaign as K
    from . import runall

    plan = runall.load_plan(plan_path)
    dirs, configs = [], []
    for step in plan["steps"]:
        if "campaign" in step:
            cfg_path = runall.step_config(plan, step)
            cfg = K.load_config(cfg_path)
            candidates = [Path(cfg["out_dir"])]
            declared = [Path(cfg["declared_analysis"]["file"])] if cfg.get("declared_analysis") else []
            for c in (Path(step["campaign"]), cfg_path, *declared):
                if c not in configs:
                    configs.append(c)
        elif step.get("module") == "conf_pipeline.release":
            continue
        else:
            args = step.get("args", [])
            candidates = [Path(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--out-dir"]
            candidates = [c for c in candidates if c.is_dir()]
        for c in candidates:
            if c not in dirs:
                dirs.append(c)
    return dirs, configs


def data_check_files(plan: dict) -> list[Path]:
    """The files the plan's data checks write (the ``--out`` of each ``conf_pipeline.data_check`` step)."""
    return [Path(s["args"][s["args"].index("--out") + 1]) for s in plan["steps"]
            if s.get("module") == "conf_pipeline.data_check" and "--out" in s.get("args", [])]


def read_data_check(path: Path) -> dict:
    """``path`` as ``conf_pipeline.data_check`` writes it (``request.n_samples``; per stream, ``stream_sha256``
    and ``data_seed``). A file of another layout stops the release with a ``SystemExit`` that names it."""
    try:
        check = json.loads(Path(path).read_text(encoding="utf-8"))
        cap, streams = check["request"]["n_samples"], check["streams"]
        if not ((cap is None or isinstance(cap, int)) and isinstance(streams, dict) and all(
                isinstance(e, dict) and {"stream_sha256", "data_seed"} <= set(e) for e in streams.values())):
            raise ValueError("request.n_samples is not a count, or a stream lacks stream_sha256 or data_seed")
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"{path} does not have the layout conf_pipeline.data_check writes ({type(e).__name__}: {e}). "
                         "Nothing was released: make it again with the plan's data check, or move it aside") from None
    return check


def data_check_note(compared: dict) -> str:
    """One line on a comparison ``against_data_check`` made: the streams whose run digest differs from the pre-run
    one, by name, or that every digest the runs recorded is the pre-run one, or that the check holds no stream."""
    streams = compared["streams"]
    differ = [f for f, s in streams.items() if s["matches"] is False]
    unread = [f for f, s in streams.items() if s["matches"] is None]
    n_compared = len(streams) - len(unread)
    if not streams:
        line = "the check holds no stream, so no digest was compared"
    elif differ:
        line = (f"{len(differ)} of the {len(streams)} stream{'' if len(streams) == 1 else 's'} "
                f"{'has' if len(differ) == 1 else 'have'} a run digest other than the pre-run one: {', '.join(differ)}")
    elif n_compared:
        line = (f"every run digest equals the pre-run one on the {n_compared} stream{'' if n_compared == 1 else 's'} "
                f"compared")
    else:
        line = "no released run read a stream of the check at its cap"
    return line + (f" (not read by a released run at the check's cap: {', '.join(unread)})"
                   if unread and len(unread) < len(streams) else "")


def against_data_check(check: dict, out_dirs) -> dict:
    """Each stream of a data check beside the digests the run manifests of ``out_dirs`` recorded for it at the
    check's cap, under ``<out dir>/<stream>`` (a scaling twin reads the points of the fold it copies, so it is
    compared too; a dir that read the stream at another cap, as a preflight does, is not). ``matches``: every
    recorded digest equals the one taken before the runs; None when none was recorded or the check had none."""
    cap = check["request"]["n_samples"]
    recorded = []
    for d in out_dirs:
        mf = Path(d) / "manifest.json"
        streams = json.loads(mf.read_text(encoding="utf-8")).get("streams", {}) if mf.exists() else {}
        recorded += [(f"{result_key(d)}/{name}", s) for name, s in sorted(streams.items())
                     if s.get("content_sha256") and s.get("n_samples_cap") == cap]
    out = {}
    for fold, entry in check["streams"].items():
        mine = {where: s["content_sha256"] for where, s in recorded
                if C.twin_base(s.get("fold", "")) == fold and s.get("data_seed") == entry.get("data_seed")}
        pre = entry.get("stream_sha256")
        out[fold] = {"pre_run": pre, "recorded": mine,
                     "matches": None if not (pre and mine) else all(v == pre for v in mine.values())}
    return {"n_samples": cap, "streams": out}


def result_key(d: Path) -> str:
    """Where an out dir goes under ``results/``: its path below ``conf_pipeline/out`` (so the preflight's
    ``_preflight/full_v2`` and the run's ``full_v2`` stay apart), else its name."""
    p = Path(d)
    if p.parts[:2] == ("conf_pipeline", "out") and len(p.parts) > 2:
        return Path(*p.parts[2:]).as_posix()
    try:
        return p.resolve().relative_to(C.OUT.resolve()).as_posix()
    except ValueError:
        return p.name


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _map_path(value: str, names: dict[str, str]) -> str:
    """``value`` with an out dir it names (or names a file under) moved to ``$WORK/<name>``; a ``KEY=DIR``
    argument is mapped on its right side."""
    if "=" in value and not value.startswith("-"):
        key, _, rest = value.partition("=")
        mapped = _map_path(rest, names)
        return f"{key}={mapped}" if mapped != rest else value
    best = max((d for d in names if value == d or value.startswith(d + "/")), key=len, default=None)
    return value if best is None else "$WORK/" + names[best] + value[len(best):]


def rebuild_script(plan: dict | None, names: dict[str, str]) -> str:
    lines = ["#!/bin/sh",
             "# Rebuild the reports of this release from its results. Run from the bundle's root, with the",
             "# framework of code/framework.tar on PYTHONPATH (README.md). The bundle is read-only, so the",
             "# results are copied to $WORK (default: beside the bundle) and every report is written there.",
             "# A step that fails is listed at the end and the others still run.",
             "set -e", 'WORK="${WORK:-$(dirname "$PWD")/$(basename "$PWD").rebuilt}"', 'mkdir -p "$WORK"', 'cp -R results/. "$WORK"/',
             'chmod -R u+w "$WORK"', "export PYTHONHASHSEED=0", "set +e", 'failed=""', ""]
    steps = [s for s in (plan or {}).get("steps", []) if s.get("module") in READER_MODULES]
    if not steps:
        steps = [{"name": f"report {n}", "module": "conf_pipeline.report", "args": ["--out-dir", d]}
                 for d, n in names.items()]
    for s in steps:
        args = " ".join(f'"{_map_path(a, names)}"' if "$WORK" in _map_path(a, names) else a
                        for a in (x.replace("{workers}", "${WORKERS:-1}") for x in s["args"]))
        label = s["name"].replace('"', "'")
        lines += [f"# {s['name']}", f'python -m {s["module"]} {args} || failed="$failed\n  {label}"', ""]
    lines += ['if [ -n "$failed" ]; then printf "steps that failed:$failed\n" >&2; exit 1; fi',
              'echo "every step rebuilt into $WORK"']
    return "\n".join(lines) + "\n"


def _archive(repo: Path, target: Path) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", "-o", str(target), "HEAD"], check=True,
                       capture_output=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def _refusal(prov: dict) -> str | None:
    """Why ``prov`` cannot be released as a clean revision, or None."""
    for repo in ("framework", "river"):
        info = prov.get(repo, {})
        if info.get("commit") in (None, "unknown") or info.get("dirty") is None:
            return f"the {repo} checkout has no known commit (no git repository): its revision cannot be recorded"
        if info.get("dirty"):
            return (f"the {repo} tree has changes that are not committed: "
                    + ", ".join(info.get("changed_files") or ["(unlisted)"]))
    return None


def _make_writable(root: Path) -> None:
    for p in [root, *root.rglob("*")]:
        try:
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
        except OSError:
            pass


def build(out_dirs: list[Path], into: Path, plan_path: Path | None = None, configs: list[Path] = (),
          extra: list[Path] = (), logs: str = "copy", allow_dirty: bool = False, provenance: dict | None = None,
          code_archives: bool = True) -> Path:
    """Write the bundle of ``out_dirs`` into ``into`` (a path with no content) and return it. The bundle is
    written into a hidden sibling and renamed at the end, so a build that fails leaves nothing behind; the
    hash of its ``MANIFEST.json`` is written beside it (``<into>.MANIFEST.sha256``), outside the bundle."""
    from . import manifest as M

    into = Path(into)
    if into.exists() and (not into.is_dir() or any(into.iterdir())):
        raise SystemExit(f"{into} exists and has content: a release is written once, into a new directory")
    if logs not in ("copy", "none"):
        raise SystemExit("--logs is copy or none")
    prov = provenance if provenance is not None else M.code_provenance()
    why = _refusal(prov)
    if why and not allow_dirty:
        raise SystemExit(why + ". Commit them (or release from a clone), or pass --allow-dirty to record it.")
    keys = [result_key(d) for d in out_dirs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise SystemExit(f"two out dirs would go to the same place in the bundle: {dup}")
    checks = []
    if plan_path is not None:
        from . import runall

        # read before anything is written, so that a file of another layout leaves nothing behind
        checks = [(p, read_data_check(p)) for p in data_check_files(runall.load_plan(plan_path)) if p.is_file()]
    partial = into.parent / f".{into.name}.partial-{os.getpid()}"
    if partial.exists():
        _make_writable(partial)
        shutil.rmtree(partial)
    try:
        _write(partial, out_dirs, keys, prov, why, plan_path, configs, extra, logs, code_archives, checks)
        if into.exists():
            into.rmdir()
        os.rename(partial, into)
    except BaseException:
        if partial.exists():
            _make_writable(partial)
            shutil.rmtree(partial, ignore_errors=True)
        raise
    side = into.parent / f"{into.name}.MANIFEST.sha256"
    side.write_text(f"{sha256(into / 'MANIFEST.json')}  MANIFEST.json\n", encoding="utf-8")
    return into


def _write(into: Path, out_dirs, keys, prov, why, plan_path, configs, extra, logs, code_archives, checks=()) -> None:
    from . import manifest as M

    plan = None
    if plan_path is not None:
        from . import runall

        plan = runall.load_plan(plan_path)
    into.mkdir(parents=True)
    names, report = {}, {}
    # every file that goes to configs/, by its name there: a dir's campaign names its declared analysis by
    # file and hash, compared below with the file of that name in the bundle
    bundled = {Path(c).name: sha256(Path(c)) for c in configs if Path(c).is_file()}
    for d, key in zip(out_dirs, keys):
        d = Path(d)
        names[str(d)] = key
        dst = into / "results" / key
        absent = [f for f in RESULT_FILES if not (d / f).exists()]
        for f in RESULT_FILES:
            if (d / f).exists():
                _copy(d / f, dst / f)
        for f in OPTIONAL_FILES:
            if (d / f).exists():
                _copy(d / f, dst / f)
        for sub in ALWAYS_DIRS + (LOG_DIRS if logs == "copy" else ()):
            if (d / sub).is_dir():
                shutil.copytree(d / sub, dst / sub)
        run_code = None
        if (d / "manifest.json").exists():
            run_code = (json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("code") or {}).get("code_sha256")
        declared = None
        if (d / "campaign" / "manifest.json").exists():
            campaign = json.loads((d / "campaign" / "manifest.json").read_text(encoding="utf-8"))
            declared = (campaign.get("config") or {}).get("declared_analysis")
        declared_name = Path(declared.get("file") or "").name if declared else None
        report[key] = {"source": str(d), "absent": absent,
                       "logs": logs if any((d / s).is_dir() for s in LOG_DIRS) else "none in the dir",
                       "run_code_sha256": run_code,
                       "code_matches_release": None if run_code is None else run_code == prov.get("code_sha256"),
                       "declared_sha256": declared.get("sha256") if declared else None,
                       "declared_matches_release": (None if declared_name not in bundled
                                                    else bundled[declared_name] == declared.get("sha256"))}
    sums = {}
    for d, key in zip(out_dirs, keys):
        mf = Path(d) / "manifest.json"
        if mf.exists():
            streams = json.loads(mf.read_text(encoding="utf-8")).get("streams", {})
            sums[key] = {k: v.get("content_sha256") for k, v in sorted(streams.items())}
    (into / "data_checksums.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
    for cfg in configs:
        _copy(Path(cfg), into / "configs" / Path(cfg).name)
    if plan_path is not None:
        _copy(Path(plan_path), into / "configs" / Path(plan_path).name)
        log = Path(plan["state_dir"]) / "runall.jsonl"
        if log.exists():
            _copy(log, into / "runall.jsonl")
        for check, content in checks:
            _copy(check, into / check.name)
            compared = against_data_check(content, out_dirs)
            (into / f"{check.stem}_against_runs.json").write_text(json.dumps(compared, indent=2), encoding="utf-8")
    for x in extra:
        x = Path(x)
        (shutil.copytree(x, into / "extra" / x.name) if x.is_dir() else _copy(x, into / "extra" / x.name))
    from benchmark.reports.environment import package_lock

    (into / "environment").mkdir(exist_ok=True)
    (into / "environment" / "packages.txt").write_text("\n".join(package_lock()["packages"]) + "\n", encoding="utf-8")
    archives = {}
    if code_archives:
        archives["framework"] = _archive(C.REPO_ROOT, into / "code" / "framework.tar")
        river = M._river_root()
        archives["river"] = bool(river) and _archive(river, into / "code" / "river.tar")
    (into / "rebuild.sh").write_text(rebuild_script(plan, names), encoding="utf-8")
    (into / "README.md").write_text(_readme(prov, report, archives, why), encoding="utf-8")
    files = {}
    for p in sorted(into.rglob("*")):
        if p.is_file():
            files[p.relative_to(into).as_posix()] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "provenance": prov, "not_clean": why,
                "out_dirs": report, "code_archives": archives, "logs": logs, "files": files}
    (into / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    for p in sorted(into.rglob("*"), reverse=True):
        if p.is_file():
            os.chmod(p, 0o555 if p.name == "rebuild.sh" else 0o444)
        elif p.is_dir():
            os.chmod(p, 0o555)
    os.chmod(into, 0o555)


def verify(bundle: Path, manifest_sha256: str | None = None) -> list[str]:
    """What differs from the bundle's manifest: changed, missing and unlisted files (empty when it is intact).
    The manifest itself is checked against ``manifest_sha256``, or against ``<bundle>.MANIFEST.sha256`` beside
    the bundle when that file is there: a manifest rewritten together with a file is caught only that way."""
    bundle = Path(bundle)
    if not (bundle / "MANIFEST.json").exists():
        return [f"missing: MANIFEST.json ({bundle} is not a release bundle)"]
    side = bundle.parent / f"{bundle.name}.MANIFEST.sha256"
    expected = manifest_sha256 or (side.read_text(encoding="utf-8").split()[0] if side.exists() else None)
    head = []
    if expected is not None and sha256(bundle / "MANIFEST.json") != expected:
        head.append(f"changed: MANIFEST.json (its hash is not {expected})")
    listed = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    problems = []
    for rel, entry in sorted(listed.items()):
        p = bundle / rel
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif sha256(p) != entry["sha256"]:
            problems.append(f"changed: {rel}")
    present = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()} - {"MANIFEST.json"}
    problems += [f"not listed: {rel}" for rel in sorted(present - set(listed))]
    return head + problems


def _readme(prov: dict, report: dict, archives: dict, why: str | None) -> str:
    fw, rv = prov.get("framework", {}), prov.get("river", {})
    lines = ["# Release", "",
             f"Framework commit `{fw.get('commit')}`, River commit `{rv.get('commit')}`, Python {prov.get('python')}.",
             "Both trees clean." if why is None else f"Not a clean revision: {why}.", "",
             "Check the bundle: `python -m conf_pipeline.release --verify .` checks every file against",
             "`MANIFEST.json`, and `MANIFEST.json` against the hash in `../<bundle>.MANIFEST.sha256` (keep that",
             "hash apart from the bundle, e.g. publish it).", "",
             "Rebuild the reports (nothing is written inside the bundle):", "",
             '1. `SRC="$(dirname "$PWD")/$(basename "$PWD").src"`, then extract the two archives side by side there, as',
             "   the framework expects (`build_river_path`): `mkdir -p \"$SRC/river\" \"$SRC/river-customized-benchmark-framework\"`,",
             "   `tar -xf code/river.tar -C \"$SRC/river\"`, `tar -xf code/framework.tar -C \"$SRC/river-customized-benchmark-framework\"`.",
             "2. Build River's compiled parts in `$SRC/river` (its README: `pip install -e .` in an environment made",
             "   from `environment/packages.txt`).",
             '3. From this directory: `PYTHONPATH="$SRC/river-customized-benchmark-framework" sh rebuild.sh`. The',
             "   reports go to `$WORK`, by default `../<bundle>.rebuilt/`. A step that fails is listed at the end.",
             "   `followup figure` compares with the paper's data files, which are not in the framework: it reports",
             "   them as not found. With `--logs none` the readers of the member logs fail.",
             "", "## Results", ""]
    for name, r in report.items():
        code = {True: "same code as this release", False: "other code than this release",
                None: "code not recorded"}[r["code_matches_release"]]
        declared = {True: "declared analysis as bundled in configs/",
                    False: "another declared analysis than the one bundled in configs/",
                    None: "declared analysis not compared"}[r["declared_matches_release"]]
        lines.append(f"- `results/{name}/` from `{r['source']}`; {code}; {declared}; logs: {r['logs']}; absent: "
                     + (", ".join(r["absent"]) if r["absent"] else "none"))
    lines += ["", "## Code archives", ""]
    lines += [f"- {k}: {'code/' + k + '.tar' if v else 'not written (no git checkout)'}" for k, v in archives.items()] or [
        "- not written"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m conf_pipeline.release", description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--plan", type=Path, help="a runall plan: release every out dir its campaigns write")
    src.add_argument("--out-dirs", type=Path, nargs="+", help="release these out dirs")
    src.add_argument("--verify", type=Path, metavar="BUNDLE", help="check a bundle against its manifest")
    ap.add_argument("--manifest-sha256", default=None,
                    help="with --verify: the published hash of MANIFEST.json (default: <bundle>.MANIFEST.sha256)")
    ap.add_argument("--into", type=Path, help="a new directory for the bundle")
    ap.add_argument("--logs", default="copy", choices=("copy", "none"),
                    help="copy the member, shadow, lifecycle and prediction logs (default) or leave them out")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more files or directories to include")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    if a.verify:
        problems = verify(a.verify, a.manifest_sha256)
        print("\n".join(problems) if problems else f"{a.verify}: every file matches MANIFEST.json")
        return 1 if problems else 0
    if a.into is None:
        raise SystemExit("--into is required")
    into, extra = a.into.resolve(), [x.resolve() for x in a.extra]      # before the plan's chdir
    if a.plan:
        plan_path = a.plan.resolve()
        os.chdir(C.REPO_ROOT)          # a plan's paths are relative to the repo, as runall reads them
        dirs, configs = plan_out_dirs(plan_path)
    else:
        plan_path, dirs, configs = None, a.out_dirs, []
    missing = [str(d) for d in dirs if not Path(d).is_dir()]
    if missing:
        raise SystemExit(f"out dirs not found: {missing}")
    out = build(dirs, into, plan_path=plan_path, configs=configs, extra=extra, logs=a.logs,
                allow_dirty=a.allow_dirty)
    # the comparisons of the plan's data checks with the runs, as the bundle holds them
    notes = [f"\ndata check ({p.name}): " + data_check_note(json.loads(p.read_text(encoding="utf-8")))
             for p in sorted(out.glob("*_against_runs.json"))]
    print(f"release written to {out}; MANIFEST.json {sha256(out / 'MANIFEST.json')} "
          f"(also in {out.parent / (out.name + '.MANIFEST.sha256')}); check it with --verify {out}" + "".join(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
