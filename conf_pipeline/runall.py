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
  ``blocking`` command (default true) that fails stops the plan; a non-blocking one is recorded and passed.

A step may name its ``phase``: ``prelock`` for the cheap steps that are run before the code is locked (the
preflight, the reference of the sources, the repeat sample), ``run`` (the default) for the rest; ``--phase``
runs or lists one phase. A prelock step answers for the code and the declared analysis it ran under: the
marker of a command records the code fingerprint and the hash of the plan's declared file, the manifest of a
campaign stage the code and the hash of its config (which names the declared file by its hash). Once either
has changed (an edit of a ``.py`` file the fingerprint covers; a regeneration of the campaign files after a
decision) the step is no longer done and runs again; the out dir of a prelock campaign stage made under
another one is set aside (renamed, never deleted) first. The prelock steps stand after what they read: when
one of them is run, the markers of the prelock
commands after it in the plan are marked ``redo``, and those commands run again. Once a step of phase ``run``
has left a result, a plain ``--execute`` no longer makes a stale prelock step again: it stops, and the prelock
phase is made again only when it is asked for (``--phase prelock`` or ``--only``). A plan may name its declared
analysis (``declared``, a path): while that file lists ``placeholders``, no ``run`` step is executed.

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
PRELOCK, RUN = "prelock", "run"
PHASES: tuple[str, ...] = (PRELOCK, RUN)


@functools.lru_cache(maxsize=1)
def _code() -> str:
    """The fingerprint of the code as it is now (``manifest.code_fingerprint``), computed once per process."""
    from . import manifest

    return manifest.code_fingerprint()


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


def _out_dir(plan: dict, step: dict) -> Path:
    """The out dir of a campaign step: its config's, with the step's override merged in."""
    with contextlib.redirect_stdout(io.StringIO()):
        return Path(K.load_config(step_config(plan, step))["out_dir"])


def begun(plan: dict) -> str | None:
    """The first step of phase ``run`` that has left a result (a command with a marker, a campaign stage whose
    out dir holds a manifest), or None while the run phase has not begun."""
    for s in plan["steps"]:
        if s.get("phase", RUN) != RUN:
            continue
        if _marker(plan, s).exists() if "module" in s else K.load_manifest(_out_dir(plan, s)) is not None:
            return s["name"]
    return None


def run_steps_under(plan: dict, out_dir: Path) -> list[str]:
    """The campaign stages of phase ``run`` whose out dir is ``out_dir`` or lies inside it: what would move
    with ``out_dir`` if it were set aside."""
    out_dir = Path(out_dir).resolve()
    held = []
    for s in plan["steps"]:
        if s.get("phase", RUN) == RUN and "campaign" in s:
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
        if later.get("phase", RUN) != PRELOCK or "module" not in later or not m.exists():
            continue
        result = json.loads(m.read_text(encoding="utf-8"))
        if not result.get("redo"):
            m.write_text(json.dumps({**result, "redo": step["name"]}))
            marked.append(later["name"])
    return marked


def step_state(plan: dict, step: dict) -> dict:
    """``{"done": bool, ...}``: a campaign stage with its missing jobs counted, a command with its marker.
    A ``prelock`` step made under other code or another declared analysis than the present ones is ``stale``
    and not done: a command whose marker names another code fingerprint or another hash of the plan's declared
    file (or lacks one that the plan has), a campaign stage whose dir's manifest names another code or another
    config hash (the config names the declared analysis by its hash). What a manifest does not record is not
    compared, so a manifest without them, and a dir without a manifest, are not stale; the installed packages
    are not compared either. A prelock command whose marker is marked ``redo`` (``redo_after``) is not done
    either; ``redo`` names the step that was made again after it."""
    prelock = step.get("phase", RUN) == PRELOCK
    if "module" in step:
        m = _marker(plan, step)
        result = json.loads(m.read_text(encoding="utf-8")) if m.exists() else None
        stale = bool(prelock and result is not None and (result.get("code") != _code()
                                                          or result.get("declared") != _declared_sha(plan)))
        redo = result.get("redo") if prelock and result is not None and not stale else None
        return {"kind": "command", "done": result is not None and not stale and not redo,
                **({"stale": True} if stale else {}), **({"redo": redo} if redo else {}),
                **({"result": result} if result is not None else {})}
    cfg_path = step_config(plan, step)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = K.load_config(cfg_path)
        out_dir = Path(cfg["out_dir"])
        missing = K.stage_missing(cfg, out_dir, step["stage"])
        counts = K.stage_counts(cfg, out_dir, step["stage"])
        n_jobs = K.inventory(cfg, out_dir)["n_runnable"] if step["stage"] == "runs" else None
        manifest = (K.load_manifest(out_dir) or {}) if prelock else {}
        made = manifest.get("code", {}).get("code_sha256")
        other_config = manifest.get("config_sha256") is not None and manifest["config_sha256"] != K.config_sha256(cfg)
    stale = bool(prelock and ((made is not None and made != _code()) or other_config))
    return {"kind": "campaign", "config": str(cfg_path), "out_dir": str(out_dir), "stage": step["stage"],
            "done": not missing and not stale, "n_missing": len(missing), "first_missing": missing[:1], "counts": counts,
            **({"stale": True, "made_under": made} if stale else {}),
            **({"n_jobs": n_jobs} if n_jobs is not None else {})}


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


def run_step(plan: dict, step: dict, workers: int) -> tuple[bool, str]:
    """Run one step; ``(passed, note)``. ``passed`` False stops the plan."""
    env = {**os.environ, "PYTHONHASHSEED": C.PYTHONHASHSEED}
    t0 = time.time()
    code = subprocess.run(_command(plan, step, workers), env=env, cwd=str(C.REPO_ROOT)).returncode
    took = round(time.time() - t0, 1)
    if "module" in step:
        if code == 0:
            m = _marker(plan, step)
            m.parent.mkdir(parents=True, exist_ok=True)
            m.write_text(json.dumps({"exit": 0, "seconds": took, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "code": _code(), "declared": _declared_sha(plan)}))
            return True, f"ok in {took}s"
        if step.get("blocking", True):
            return False, f"exit {code}: a blocking step failed"
        return True, f"exit {code} (not blocking, recorded)"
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
                        help="run or list the steps of this phase only (prelock: what is run before the code is locked)")
    args = parser.parse_args(argv)
    plan_path = Path(args.plan).resolve()
    os.chdir(C.REPO_ROOT)          # the paths of a plan and of its configs are relative to the repo
    plan = load_plan(plan_path)
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    unknown = (only or set()) - {s["name"] for s in plan["steps"]}
    if unknown:
        raise SystemExit(f"--only names no step of the plan: {sorted(unknown)}")
    steps = [s for s in plan["steps"] if (only is None or s["name"] in only)
             and (args.phase is None or s.get("phase", RUN) == args.phase)]
    open_keys = undecided(plan)
    if not args.execute:
        states = {s["name"]: step_state(plan, s) for s in steps}
        if args.status:
            print(json.dumps({"plan": plan["name"], "steps": states}, indent=2))
            return 0
        for i, s in enumerate(steps, 1):
            st = states[s["name"]]
            what = (f"{st['stage']} of {st['config']}: {st['n_missing']} missing"
                    + (f" of {st['n_jobs']}" if "n_jobs" in st else "") if st["kind"] == "campaign"
                    else " ".join(_command(plan, s, args.workers)[2:]))
            label = "stale" if st.get("stale") else "redo" if st.get("redo") else "done" if st["done"] else "todo"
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

    _code()                                  # read once, at the start: every marker of this execution names it
    asked = args.phase is not None or only is not None
    began = None if asked else begun(plan)   # unasked, a stale prelock step is made again only before that
    for s in steps:
        state = step_state(plan, s)
        prelock = s.get("phase", RUN) == PRELOCK
        if state["done"]:
            passed, note = verdict(state.get("counts", {}), s) if state["kind"] == "campaign" else (True, "")
            print(f"[{'skip' if passed else 'STOP'}] {s['name']}: done" + (f" ({note})" if note else ""))
            if not passed:
                return 1
            continue
        if not prelock and open_keys:
            print(f"[STOP] {s['name']}: the declared analysis {plan['declared']} still lists placeholders "
                  f"({', '.join(open_keys)}); decide them, regenerate the campaign files, and run again. Only the "
                  f"steps of phase {PRELOCK} run before that.")
            return 1
        if state.get("stale") and began:
            print(f"[STOP] {s['name']}: made under other code, another declared analysis or another campaign config "
                  f"than the present ones, and phase {RUN} has begun ({began!r} has left a result). Nothing was "
                  f"renamed. To make the steps of phase {PRELOCK} again as the code and the campaign files now "
                  f"stand, run with --phase {PRELOCK}; to go on with phase {RUN} alone, run with --phase {RUN}.")
            return 1
        if state.get("stale") and state["kind"] == "campaign":
            held = run_steps_under(plan, Path(state["out_dir"]))
            if held:
                print(f"[STOP] {s['name']}: {state['out_dir']} was made under other code or another campaign "
                      f"config (a config names the declared analysis by its hash), but it also holds the results "
                      f"of phase {RUN} ({', '.join(held)}) and is not set aside. Give the {PRELOCK} stage an out "
                      f"dir of its own.")
                return 1
            aside = set_aside(Path(state["out_dir"]), state.get("made_under"))
            print(f"[stale] {s['name']}: {state['out_dir']} was made under other code or another campaign config "
                  f"(a config names the declared analysis by its hash) and is set aside as {aside}")
            record(step=s["name"], set_aside=str(aside), made_under=state.get("made_under"))
        if prelock:
            again = redo_after(plan, s)
            if again:
                print(f"[redo ] {s['name']}: the {PRELOCK} commands after it run again ({', '.join(again)})")
        elif not asked:
            began = began or s["name"]
        print(f"[run ] {s['name']}", flush=True)
        passed, note = run_step(plan, s, args.workers)
        record(step=s["name"], passed=passed, note=note)
        print(f"[{'ok  ' if passed else 'STOP'}] {s['name']}: {note}", flush=True)
        if not passed:
            return 1
    print("plan complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
