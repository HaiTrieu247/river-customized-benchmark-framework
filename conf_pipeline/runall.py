"""One command for a whole experimental plan: every campaign stage and every check, in order, resumable.

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers 32

A plan is a JSON file (spec: docs/superpowers/specs/2026-11-12-full-run-v2-design.md, section 5.2)::

    {"name": "v2_all", "state_dir": "conf_pipeline/out/_runall/v2_all",
     "steps": [
       {"name": "full_v2 runs", "campaign": "conf_pipeline/campaigns/full_v2.json", "stage": "runs"},
       {"name": "post-freeze audit", "module": "conf_pipeline.followup",
        "args": ["post-freeze", "--out-dir", "conf_pipeline/out/full_v2"], "blocking": true}]}

Two kinds of step:

- a **campaign stage** (``campaign``, ``stage``; optional ``override``, a dict merged into the campaign
  config, written under the state dir, so one config file serves several protocols). It is run by
  ``conf_pipeline.campaign --stage S --execute`` and is done when ``campaign.stage_missing`` is empty:
  every job of the stage has a row, an error or a timeout included. A stage that ends with jobs still
  missing stops the plan (``require_complete``, default true);
- a **command** (``module``, ``args``), done once it has exited 0 (a marker in the state dir). A
  ``blocking`` command (default true) that fails stops the plan; a non-blocking one that fails is printed
  ``[fail]`` and recorded (its row in the log has ``passed`` false), the plan goes on past it, and it is named in
  the last line of an execution that goes on to the end (exit code 0).

A step may name its ``phase``: ``prelock`` for the cheap steps that are run before the code is locked (the
preflight, the reference of the sources, the repeat sample), ``probe`` (below), ``run`` (the default) for the rest;
``--phase`` runs or lists one phase. A prelock step answers for the code, the installed packages and the declared
analysis it ran under: the marker of a command records the code fingerprint, the hash of the packages and the hash
of the plan's declared file, the manifest of a campaign stage the code, the packages and the hash of its config
(which names the declared file by its hash). Once one of them has changed (an edit of a ``.py`` file the
fingerprint covers; a package installed or upgraded; a regeneration of the campaign files after a decision) the
step is no longer done and runs again; the out dir of a prelock campaign stage made under
another one is set aside (renamed, never deleted) first. The prelock steps stand after what they read: when
one of them is run, the markers of the prelock
commands after it in the plan are marked ``redo``, and those commands run again. Once a step of phase ``run``
has left a result, a plain ``--execute`` no longer makes a stale prelock step again: it stops, and the prelock
phase is made again only when it is asked for (``--phase prelock`` or ``--only``). A plan may name its declared
analysis (``declared``, a path): while that file lists ``placeholders``, no ``run`` step is executed.

A step of phase ``probe`` is a measurement that informs a decision of the author's (a timeout, a threshold of the
declared analysis), made once before the lock and never again, although the decision changes the code and the
declared file: running it marks nothing, and a probe command or a complete probe stage is never stale, whatever
changed. Complete means that every job of the present config's inventory has a row. A probe stage that is not
complete, also one whose inventory has grown since its dir was made, and whose manifest names other code, other
packages or another config is not the probe as it is specified now: asked for, its dir is set aside as a stale
prelock dir is, and the stage is made again. A complete probe stage in which no job succeeded stops the command
until its dir is renamed by hand. A probe step runs with ``--phase probe`` or ``--only``, the placeholders do not
hold it back, and a plain ``--execute`` passes it by while it is not done. An ``--execute``
whose ``--phase`` or ``--only`` leaves out prelock steps that are not done, or complete prelock stages whose jobs do
not pass (``verdict``), says so in one line, and goes on.

A command of phase ``run`` or ``probe`` answers for what it read: ``reads`` lists the out dirs it reads, and its
marker records the identity of each (``dir_identity``) as the command found it, or None for a dir that a campaign
stage before it in the plan had not completed (``read_record``). While a record differs from the identity the dir
has now, the step is not done (``reread``) and runs again; nothing is renamed and nothing is marked. A dir made
again in a later second, or moved away, has another identity; a dir recorded as None has another once its
campaign has written a manifest. A step marked ``always`` (a command of phase ``prelock``) runs at the start of
every ``--execute``, before any other step and whatever ``--phase`` and ``--only`` select: it is never done, leaves
no marker, marks nothing, and stops the command when it fails. Markers are written whole (a temporary file, then
``os.replace``); one that cannot be parsed, or that is not a JSON object, stops the command.

A command marked ``waits_for_all`` (the release) bundles what the steps before it make. Reached by the plain
command or ``--phase`` while a step before it, an ``always`` step aside, is not done, or is a complete campaign stage
whose jobs do not pass (``verdict``), it is not run: it is printed ``[wait]``, its row in the log names the steps it
waited for, and it runs once they are done and pass, or by itself with ``--only``, which first says how many of them
are not done or did not pass. Run so, it writes no marker: it stays not done, and the plan runs it again once they
are done and pass. The last line of the execution names a step that waited, as it names one that failed without
blocking.

``{workers}`` in an argument is replaced by ``--workers``. Running the same command again skips what is
done: that is the resume. ``--dry-run`` (the default) lists the steps, what is done and how many jobs each
campaign stage holds, and writes nothing but the derived configs; ``--status`` prints the same as JSON.
The hours a campaign costs are projected by ``conf_pipeline.cost --campaign CONFIG --from MEASURED_DIR``,
which needs a measured out dir and is therefore not called here.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import _common as C
from . import campaign as K


#: The phases of a plan; a step without one is a ``run`` step.
PRELOCK, PROBE, RUN = "prelock", "probe", "run"
PHASES: tuple[str, ...] = (PRELOCK, PROBE, RUN)


@functools.lru_cache(maxsize=1)
def _code() -> str:
    """The fingerprint of the code as it is now (``manifest.code_fingerprint``), computed once per process."""
    from . import manifest

    return manifest.code_fingerprint()


@functools.lru_cache(maxsize=1)
def _packages() -> str:
    """The hash of the installed packages as they are now (``environment.package_lock``, what a campaign manifest
    records as ``code.packages_sha256``), computed once per process."""
    from benchmark.reports.environment import package_lock

    return package_lock()["sha256"]


def dir_identity(out_dir: Path | str) -> str | None:
    """The identity of a campaign's out dir: the time of the event that opens its manifest's history (``created``,
    which ``campaign.check_resume`` makes when the runs stage of a campaign first writes its manifest into the dir).
    A resume and an extension (more jobs) append events after it, and the sweep and oracle stages do not write the
    manifest, so it is the same for every stage of one dir, across a resume and across an extension. A dir made
    again opens a history of its own, stamped in local clock time to the second and without a time zone
    (``%Y-%m-%dT%H:%M:%S``): it keeps the identity only when its manifest's creation is stamped with the same local
    time, to the second, as the one it replaces. None for a dir without a manifest (or with one that has no
    history, which no campaign writes)."""
    history = (K.load_manifest(Path(out_dir)) or {}).get("history") or [{}]
    return history[0].get("time")


def undecided(plan: dict) -> list[str]:
    """The entries the plan's declared analysis (``plan["declared"]``, a path) still lists under ``placeholders``
    (each names a value such as ``headroom.gap``, or a whole block); none for a plan that names no declared file."""
    path = plan.get("declared")
    if not path or not Path(path).exists():
        return []
    return list(json.loads(Path(path).read_text(encoding="utf-8")).get("placeholders") or [])


def _declared_sha(plan: dict) -> str | None:
    """The SHA-256 of the plan's declared analysis as the file stands now; None for a plan that names none."""
    path = plan.get("declared")
    if not path or not Path(path).exists():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_aside(out_dir: Path, code: str | None) -> Path:
    """Rename ``out_dir`` to ``<name>.stale-<first eight of the code it was made under>`` beside it (a counter
    is added when that name is taken) and return the new path. Nothing is deleted."""
    out_dir = Path(out_dir)
    base = f"{out_dir.name}.stale-{(code or 'unknown')[:8]}"
    target, n = out_dir.with_name(base), 1
    while target.exists():
        n += 1
        target = out_dir.with_name(f"{base}-{n}")
    out_dir.rename(target)
    return target


def merge(base: dict, over: dict) -> dict:
    """``base`` with ``over`` merged in, dict by dict (a list or a scalar in ``over`` replaces)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    lack = [k for k in ("name", "state_dir", "steps") if k not in plan]
    if lack:
        raise SystemExit(f"plan lacks {lack}")
    names = [s.get("name") for s in plan["steps"]]
    if None in names or len(set(names)) != len(names):
        raise SystemExit("every step needs a name of its own")
    for s in plan["steps"]:
        if ("campaign" in s) == ("module" in s):
            raise SystemExit(f"step {s['name']!r}: give either campaign (with stage) or module (with args)")
        if "campaign" in s and s.get("stage") not in K.STAGES:
            raise SystemExit(f"step {s['name']!r}: stage must be one of {K.STAGES}")
        if "campaign" in s and not Path(s["campaign"]).exists():
            raise SystemExit(f"step {s['name']!r}: no campaign config at {s['campaign']}")
        if s.get("phase", RUN) not in PHASES:
            raise SystemExit(f"step {s['name']!r}: phase must be one of {PHASES}")
        if s.get("always") and ("campaign" in s or s.get("phase", RUN) != PRELOCK):
            raise SystemExit(f"step {s['name']!r}: always is given to a command of phase {PRELOCK} only (a campaign "
                             f"stage is made once, a step of phase {PROBE} is a measurement made once, and one of "
                             f"phase {RUN} waits on the placeholders)")
        if s.get("waits_for_all") and ("campaign" in s or s.get("always")):
            raise SystemExit(f"step {s['name']!r}: waits_for_all is given to a command that is not always (a campaign "
                             f"stage is made by its jobs, and an always step runs before every other step)")
    if plan.get("declared"):
        try:
            json.loads(Path(plan["declared"]).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SystemExit(f"the plan's declared analysis {plan['declared']} cannot be read ({e}): the steps of "
                             f"phase {RUN} wait on its placeholders, so a plan that names it needs it") from e
    return plan


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def step_config(plan: dict, step: dict) -> Path:
    """The campaign config a step runs: the file it names, or that file with the step's override merged in,
    written under the state dir (the same bytes on every call, so the campaign manifest sees one config)."""
    src = Path(step["campaign"])
    if not step.get("override"):
        return src
    cfg = merge(json.loads(src.read_text(encoding="utf-8")), step["override"])
    target = Path(plan["state_dir"]) / "configs" / f"{_slug(step.get('config_name') or step['name'])}.json"
    text = json.dumps(cfg, indent=2, sort_keys=True)
    if not target.exists() or target.read_text(encoding="utf-8") != text:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return target


def _marker(plan: dict, step: dict) -> Path:
    return Path(plan["state_dir"]) / "done" / f"{_slug(step['name'])}.json"


def _read_marker(path: Path) -> dict | None:
    """The marker at ``path``, None when there is none. One that cannot be parsed, or that holds a JSON value other
    than an object, stops the command: whether its step is done cannot be told."""
    if not path.exists():
        return None
    move = "move it aside (rename it) and run again; its step then counts as not done"
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit(f"the marker {path} cannot be parsed ({e}): {move}") from e
    if not isinstance(result, dict):
        raise SystemExit(f"the marker {path} is not a JSON object (it holds {json.dumps(result)[:40]}): {move}")
    return result


def _write_marker(path: Path, result: dict) -> None:
    """Write a marker whole: into a temporary file in the same dir, then ``os.replace``, so that a process that dies
    while writing leaves the marker as it was (or none) and at most the temporary file, which nothing reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, path)


def _out_dir(plan: dict, step: dict) -> Path:
    """The out dir of a campaign step: its config's, with the step's override merged in."""
    with contextlib.redirect_stdout(io.StringIO()):
        return Path(K.load_config(step_config(plan, step))["out_dir"])


def begun(plan: dict) -> str | None:
    """The first step of phase ``run`` that has left a result (a command with a marker, a campaign stage whose
    out dir holds a manifest), or None while the run phase has not begun: a result of phase ``prelock`` or
    ``probe`` does not begin it."""
    for s in plan["steps"]:
        if s.get("phase", RUN) != RUN:
            continue
        if _marker(plan, s).exists() if "module" in s else K.load_manifest(_out_dir(plan, s)) is not None:
            return s["name"]
    return None


def protected_steps_under(plan: dict, out_dir: Path) -> list[str]:
    """The campaign stages of phase ``run`` or ``probe`` whose out dir is ``out_dir`` or lies inside it: what
    would move with ``out_dir`` if it were set aside. The results of neither phase are made again."""
    out_dir = Path(out_dir).resolve()
    held = []
    for s in plan["steps"]:
        if s.get("phase", RUN) in (RUN, PROBE) and "campaign" in s:
            theirs = _out_dir(plan, s).resolve()
            if theirs == out_dir or out_dir in theirs.parents:
                held.append(s["name"])
    return held


def redo_after(plan: dict, step: dict) -> list[str]:
    """Mark the markers of the prelock commands that stand after ``step`` in the plan, and return their names.
    The prelock steps stand after what they read, so a command that ran before ``step`` was made again has
    read what is no longer there. A marker is marked (``redo`` names the step), not removed; the command
    writes a new one when it has run again."""
    names = [s["name"] for s in plan["steps"]]
    marked = []
    for later in plan["steps"][names.index(step["name"]) + 1:]:
        m = _marker(plan, later)
        if later.get("phase", RUN) != PRELOCK or "module" not in later or later.get("always") or not m.exists():
            continue
        result = _read_marker(m)
        if not result.get("redo"):
            _write_marker(m, {**result, "redo": step["name"]})
            marked.append(later["name"])
    return marked


def step_state(plan: dict, step: dict) -> dict:
    """``{"done": bool, ...}``: a campaign stage with its missing jobs counted, a command with its marker.
    A ``prelock`` step made under other code, other packages or another declared analysis than the present ones is
    ``stale`` and not done: a command whose marker names another code fingerprint, another hash of the installed
    packages or another hash of the plan's declared file (or lacks one that the present has), a campaign stage
    whose dir's manifest names another code, other packages or another config hash (the config names the declared
    analysis by its hash). What a manifest does not record is not compared, so a manifest without them, and a dir
    without a manifest, are not stale. A prelock command whose marker is marked ``redo`` (``redo_after``) is not
    done either; ``redo`` names the step that was made again after it. A step of phase ``run`` is never stale, nor
    is a ``probe`` command or a complete ``probe`` stage: what it measured stands for the decision it informed.
    Completeness is judged against the inventory of the present config (``campaign.stage_missing``). A ``probe``
    stage that is not complete (a job of that inventory has no row, also when the inventory has grown since the dir
    was made) and whose dir's manifest names another code, other packages or another config hash is not the probe
    as it is specified now, and is stale as a prelock stage is.
    A command of phase ``run`` or
    ``probe`` that has ``reads`` is done only while its marker records each dir of them with the identity it has
    now (``dir_identity``); ``reread`` names the dirs that differ, every one for a marker that records none. An
    ``always`` step is never done, whatever its marker says."""
    prelock = step.get("phase", RUN) == PRELOCK
    probe = step.get("phase", RUN) == PROBE
    if "module" in step:
        if step.get("always"):
            return {"kind": "command", "done": False, "always": True}
        result = _read_marker(_marker(plan, step))
        stale = bool(prelock and result is not None and (result.get("code") != _code()
                                                          or result.get("packages") != _packages()
                                                          or result.get("declared") != _declared_sha(plan)))
        redo = result.get("redo") if prelock and result is not None and not stale else None
        record = (result or {}).get("reads")
        record = record if isinstance(record, dict) else {}
        reread = [] if prelock or result is None else [d for d in step.get("reads") or []
                                                        if d not in record or record[d] != dir_identity(d)]
        return {"kind": "command", "done": result is not None and not stale and not redo and not reread,
                **({"stale": True} if stale else {}), **({"redo": redo} if redo else {}),
                **({"reread": reread} if reread else {}),
                **({"result": result} if result is not None else {})}
    cfg_path = step_config(plan, step)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = K.load_config(cfg_path)
        out_dir = Path(cfg["out_dir"])
        missing = K.stage_missing(cfg, out_dir, step["stage"])
        counts = K.stage_counts(cfg, out_dir, step["stage"])
        n_jobs = K.inventory(cfg, out_dir)["n_runnable"] if step["stage"] == "runs" else None
        manifest = (K.load_manifest(out_dir) or {}) if prelock or probe else {}
        made = manifest.get("code", {}).get("code_sha256")
        packages = manifest.get("code", {}).get("packages_sha256")
        other_config = manifest.get("config_sha256") is not None and manifest["config_sha256"] != K.config_sha256(cfg)
    other = bool((made is not None and made != _code()) or (packages is not None and packages != _packages())
                 or other_config)
    # a probe stage complete for the present config's inventory is the measurement and is never made again; one that
    # is not complete for it is not the probe as specified now
    stale = other and (prelock or (probe and bool(missing)))
    return {"kind": "campaign", "config": str(cfg_path), "out_dir": str(out_dir), "stage": step["stage"],
            "done": not missing and not stale, "n_missing": len(missing), "first_missing": missing[:1], "counts": counts,
            **({"stale": True, "made_under": made} if stale else {}),
            **({"n_jobs": n_jobs} if n_jobs is not None else {})}


def read_record(plan: dict, step: dict) -> dict:
    """What a command of phase ``run`` or ``probe`` answers for, recorded in its marker: each dir of its ``reads``
    with its ``dir_identity`` as the command starts, or None for a dir that a campaign stage standing before the
    step in the plan has not completed (a job of it has no row). The plain command does not go past such a stage of
    phase ``prelock`` or ``run``: it stops before running it, or runs it and stops if it is still unfinished
    (``require_complete``, the default). It passes an unfinished stage of phase ``probe`` by, and ``--phase`` and
    ``--only`` run the step without the stages they leave out. A reading of an unfinished dir answers for no state
    of it. Recorded as None, it equals the identity of a dir that has no campaign manifest yet, so the step stays
    done until the campaign writes one; it differs from the identity of a dir that has one (completing the stage
    does not change that identity), and the step then runs again."""
    names = [s["name"] for s in plan["steps"]]
    stages = [(s, _out_dir(plan, s).resolve()) for s in plan["steps"][:names.index(step["name"])] if "campaign" in s]
    record = {}
    for d in step.get("reads") or []:
        unfinished = [s for s, out in stages if out == Path(d).resolve() and step_state(plan, s)["n_missing"]]
        record[d] = None if unfinished else dir_identity(d)
    return record


def verdict(counts: dict, step: dict) -> tuple[bool, str]:
    """Whether a campaign stage whose jobs all have a row lets the plan go on, and the counts as a note. A job
    that failed or timed out has a result and is not rerun (a campaign never retries); but a stage in which
    no job succeeded is broken, not finished, and a step marked ``require_ok`` (the preflight) passes only
    when every job is ok."""
    note = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    bad = sum(v for k, v in counts.items() if k not in ("ok", "skipped"))
    if counts and not counts.get("ok"):
        return False, f"no job of the stage succeeded ({note})"
    if step.get("require_ok") and bad:
        return False, f"{bad} jobs did not succeed and the step requires every job ok ({note})"
    return True, note


def _command(plan: dict, step: dict, workers: int) -> list[str]:
    if "module" in step:
        return [sys.executable, "-m", step["module"], *[a.replace("{workers}", str(workers)) for a in step["args"]]]
    return [sys.executable, "-m", "conf_pipeline.campaign", "--config", str(step_config(plan, step)),
            "--stage", step["stage"], "--execute", "--workers", str(workers)]


def blocks(step: dict) -> bool:
    """Whether a failure of ``step`` stops the plan: a campaign stage's and an ``always`` step's do, a command's
    does unless it says ``"blocking": false``."""
    return "campaign" in step or bool(step.get("always")) or bool(step.get("blocking", True))


def not_done_before(plan: dict, step: dict) -> list[str]:
    """The steps standing before ``step`` in the plan, ``always`` steps aside, that are not done as things stand now
    (``step_state``, one call each), and the complete campaign stages among them whose jobs do not pass
    (``verdict``), at which the plain command stops: what a ``waits_for_all`` step waits for."""
    names = [s["name"] for s in plan["steps"]]
    pending = []
    for s in plan["steps"][:names.index(step["name"])]:
        if not s.get("always"):
            st = step_state(plan, s)
            if not st["done"] or (st["kind"] == "campaign" and not verdict(st["counts"], s)[0]):
                pending.append(s["name"])
    return pending


def run_step(plan: dict, step: dict, workers: int, marker: bool = True) -> tuple[bool, str]:
    """Run one step; ``(passed, note)``. ``passed`` False: the step failed, which stops the plan when it ``blocks``.
    A command that exits 0 writes its marker (an ``always`` step none, nor one run with ``marker`` False); the marker
    of a command of phase ``run`` or ``probe`` that has ``reads`` records what it read (``read_record``, taken before
    it starts)."""
    env = {**os.environ, "PYTHONHASHSEED": C.PYTHONHASHSEED}
    answers = "module" in step and not step.get("always") and step.get("phase", RUN) != PRELOCK and step.get("reads")
    reads = read_record(plan, step) if answers else None
    t0 = time.time()
    code = subprocess.run(_command(plan, step, workers), env=env, cwd=str(C.REPO_ROOT)).returncode
    took = round(time.time() - t0, 1)
    if "module" in step:
        if code == 0:
            if marker and not step.get("always"):
                _write_marker(_marker(plan, step), {
                    "exit": 0, "seconds": took, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "code": _code(),
                    "packages": _packages(), "declared": _declared_sha(plan),
                    **({"reads": reads} if reads is not None else {})})
            return True, f"ok in {took}s"
        if blocks(step):
            return False, f"exit {code}: a blocking step failed"
        return False, f"exit {code} (not blocking, recorded)"
    state = step_state(plan, step)
    if code != 0:
        return False, f"exit {code}; {state['n_missing']} jobs of the stage missing"
    if not state["done"] and step.get("require_complete", True):
        return False, f"{state['n_missing']} jobs of the stage still missing (first: {state['first_missing']})"
    passed, note = verdict(state["counts"], step)
    return passed, f"{note}; {took}s"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list the steps and what is done (the default)")
    mode.add_argument("--execute", action="store_true", help="run every step that is not done, in order")
    mode.add_argument("--status", action="store_true", help="the state of every step, as JSON")
    parser.add_argument("--only", default=None, help="comma-separated step names: run or list these only")
    parser.add_argument("--phase", default=None, choices=PHASES,
                        help="run or list the steps of this phase only (prelock: what is run before the code is "
                             "locked; probe: the measurements made once, before the lock, for a decision)")
    args = parser.parse_args(argv)
    plan_path = Path(args.plan).resolve()
    os.chdir(C.REPO_ROOT)          # the paths of a plan and of its configs are relative to the repo
    plan = load_plan(plan_path)
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    unknown = (only or set()) - {s["name"] for s in plan["steps"]}
    if unknown:
        raise SystemExit(f"--only names no step of the plan: {sorted(unknown)}")
    always = [s for s in plan["steps"] if s.get("always")]        # run first, whatever is selected
    steps = [s for s in plan["steps"] if (only is None or s["name"] in only) and not s.get("always")
             and (args.phase is None or s.get("phase", RUN) == args.phase)]
    open_keys = undecided(plan)
    if not args.execute:
        states = {s["name"]: step_state(plan, s) for s in always + steps}
        if args.status:
            print(json.dumps({"plan": plan["name"], "steps": states}, indent=2))
            return 0
        for i, s in enumerate(always + steps, 1):
            st = states[s["name"]]
            what = (f"{st['stage']} of {st['config']}: {st['n_missing']} missing"
                    + (f" of {st['n_jobs']}" if "n_jobs" in st else "") if st["kind"] == "campaign"
                    else " ".join(_command(plan, s, args.workers)[2:]))
            label = ("always" if st.get("always") else "stale" if st.get("stale") else "redo" if st.get("redo")
                     else "reread" if st.get("reread") else "done" if st["done"] else "todo")
            print(f"  {i:2d}. [{label}] {s['name']}: {what}")
        if open_keys:
            print(f"{len(open_keys)} placeholders of {plan['declared']} are not decided ({', '.join(open_keys)}): "
                  f"the steps of phase {RUN} are refused until that list is empty")
        print("dry run: nothing executed. Hours: python -m conf_pipeline.cost --campaign CONFIG --from MEASURED_DIR")
        return 0
    log = Path(plan["state_dir"]) / "runall.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)

    def record(**row) -> None:
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")

    _code(), _packages()                     # read once, at the start: every marker of this execution names them
    for s in always:                         # before any other step; a check, it marks no step redo
        print(f"[always] {s['name']}", flush=True)
        passed, note = run_step(plan, s, args.workers)
        record(step=s["name"], passed=passed, note=note)
        print(f"[{'ok  ' if passed else 'STOP'}] {s['name']}: {note}", flush=True)
        if not passed:
            return 1
    asked = args.phase is not None or only is not None
    if asked:
        chosen, left = {s["name"] for s in steps}, []
        for s in plan["steps"]:
            if s.get("phase", RUN) == PRELOCK and s["name"] not in chosen and not s.get("always"):
                st = step_state(plan, s)   # a complete stage whose jobs do not pass stops the plain command too
                if not st["done"] or (st["kind"] == "campaign" and not verdict(st["counts"], s)[0]):
                    left.append(s["name"])
        if left:
            one = len(left) == 1
            print(f"note: {len(left)} step{'' if one else 's'} of phase {PRELOCK} {'is' if one else 'are'} not done "
                  f"or did not pass under the present code, packages and declared analysis ({', '.join(left[:3])}"
                  f"{', ...' if len(left) > 3 else ''}); this command does not make {'it' if one else 'them'}")
    began = None if asked else begun(plan)   # unasked, a stale prelock step is made again only before that
    failed, waited = [], []                  # named in the last line: failed without blocking, waited (waits_for_all)
    for s in steps:
        state = step_state(plan, s)
        phase = s.get("phase", RUN)
        prelock = phase == PRELOCK
        if state["done"]:
            passed, note = verdict(state.get("counts", {}), s) if state["kind"] == "campaign" else (True, "")
            # a complete probe dir is never set aside (step_state): only a rename by hand lets the probe be made again;
            # nor is a prelock dir that is not stale (a job that ran out of memory or was killed leaves one), nor a dir
            # of phase run, which is never stale: the plain command stops at such a stage at every execution
            hint = (f". runall never sets a complete {PROBE} dir aside: for the probe to be made again, rename "
                    f"{state['out_dir']} by hand and run with --phase {PROBE}" if not passed and phase == PROBE else
                    f". runall sets a {PRELOCK} dir aside only when it is stale (made under other code, other packages "
                    f"or another campaign config), and this one is not: to make the stage again, rename "
                    f"{state['out_dir']} by hand and run again" if not passed and prelock else
                    f". A campaign never runs a job again, so the stage stays as it is: the steps after it run when "
                    f"they are named with --only (comma-separated), and the stage is made again from the start only "
                    f"after {state['out_dir']} is renamed by hand" if not passed else "")
            print(f"[{'skip' if passed else 'STOP'}] {s['name']}: done" + (f" ({note})" if note else "") + hint)
            if not passed:
                return 1
            continue
        if phase == PROBE and not asked:
            print(f"[probe] {s['name']}: not run or not complete; it informs a decision of the author's and runs "
                  f"with --phase {PROBE}")
            continue
        if phase == RUN and open_keys:
            print(f"[STOP] {s['name']}: the declared analysis {plan['declared']} still lists placeholders "
                  f"({', '.join(open_keys)}); decide them, regenerate the campaign files, and run again. Only the "
                  f"steps of phases {PRELOCK} and {PROBE} run before that (--phase {PROBE}: the measurements the "
                  f"timeout and the headroom thresholds are decided from).")
            return 1
        if state.get("stale") and began:
            print(f"[STOP] {s['name']}: made under other code, other packages, another declared analysis or another "
                  f"campaign config than the present ones, and phase {RUN} has begun ({began!r} has left a result). "
                  f"Nothing was renamed. To make the steps of phase {PRELOCK} again as the code, the packages and "
                  f"the campaign files now stand, run with --phase {PRELOCK}; to go on with phase {RUN} alone, run "
                  f"with --phase {RUN}.")
            return 1
        if state.get("stale") and state["kind"] == "campaign":
            held = [n for n in protected_steps_under(plan, Path(state["out_dir"])) if n != s["name"]]
            if held:
                of = " and ".join(dict.fromkeys(x.get("phase", RUN) for x in plan["steps"] if x["name"] in held))
                print(f"[STOP] {s['name']}: {state['out_dir']} was made under other code, other packages or another "
                      f"campaign config (a config names the declared analysis by its hash), but it also holds the "
                      f"results of phase {of} ({', '.join(held)}) and is not set aside. Give the {PRELOCK} stage an "
                      f"out dir of its own.")
                return 1
            aside = set_aside(Path(state["out_dir"]), state.get("made_under"))
            if phase == PROBE:
                n, one = state["n_missing"], state["n_missing"] == 1
                print(f"[stale] {s['name']}: {state['out_dir']} is not complete for the inventory of the present "
                      f"config ({n} job{'' if one else 's'} of it {'has' if one else 'have'} no row) and was made "
                      f"under other code, other packages or another campaign config, and is set aside as {aside}")
            else:
                print(f"[stale] {s['name']}: {state['out_dir']} was made under other code, other packages or another "
                      f"campaign config (a config names the declared analysis by its hash) and is set aside as "
                      f"{aside}")
            record(step=s["name"], set_aside=str(aside), made_under=state.get("made_under"))
        pending = not_done_before(plan, s) if s.get("waits_for_all") else []
        if pending:
            one, first = len(pending) == 1, ", ".join(pending[:3]) + (", ..." if len(pending) > 3 else "")
            counted = (f"{len(pending)} step{'' if one else 's'} before it {'is' if one else 'are'} not done or did "
                       f"not pass ({first})")
            if only is None:                 # the plain command or --phase: it bundles what they make, so it waits
                reread_too = (f"; its marker does not answer for the dirs it reads as they stand now "
                              f"({', '.join(state['reread'])}) either, so it reads them again when it runs"
                              if state.get("reread") else "")
                print(f"[wait] {s['name']}: {counted}; it bundles what they make, and runs once they are done and "
                      f"pass, or by itself with --only {s['name']}{reread_too}", flush=True)
                record(step=s["name"], waited_for=pending)
                waited.append(s["name"])
                continue
            print(f"note: {s['name']} is run by --only while {counted}: it bundles what is there now, writes no "
                  f"marker and stays not done, and the plan runs it again once they are done and pass")
        if state.get("reread"):
            print(f"[reread] {s['name']}: its marker does not answer for the dirs it reads as they stand now "
                  f"({', '.join(state['reread'])})")
        if prelock:
            again = redo_after(plan, s)
            if again:
                print(f"[redo ] {s['name']}: the {PRELOCK} commands after it run again ({', '.join(again)})")
        elif not asked:
            began = began or s["name"]
        print(f"[run ] {s['name']}", flush=True)
        # run by --only before the steps it bundles are done: no marker, so that the plan runs it again after them
        passed, note = run_step(plan, s, args.workers, marker=False) if pending else run_step(plan, s, args.workers)
        record(step=s["name"], passed=passed, note=note)
        if not passed and not blocks(s):
            failed.append(s["name"])
            print(f"[fail] {s['name']}: {note}", flush=True)
            continue
        print(f"[{'ok  ' if passed else 'STOP'}] {s['name']}: {note}", flush=True)
        if not passed:
            return 1
    kinds = []
    if failed:
        kinds.append(f"{len(failed)} step{'' if len(failed) == 1 else 's'} that failed without blocking "
                     f"({', '.join(failed)})")
    if waited:
        one = len(waited) == 1
        kinds.append(f"{len(waited)} step{'' if one else 's'} that waited for the steps before "
                     f"{'it' if one else 'them'} ({', '.join(waited)})")
    if kinds:
        one = len(failed) + len(waited) == 1
        print(f"plan ended with {' and '.join(kinds)}; {log} holds {'its row' if one else 'the row of each'}")
    else:
        print("plan complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
