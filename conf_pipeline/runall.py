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

``{workers}`` in an argument is replaced by ``--workers``. Running the same command again skips what is
done: that is the resume. ``--dry-run`` (the default) lists the steps, what is done and how many jobs each
campaign stage holds, and writes nothing but the derived configs; ``--status`` prints the same as JSON.
The hours a campaign costs are projected by ``conf_pipeline.cost --campaign CONFIG --from MEASURED_DIR``,
which needs a measured out dir and is therefore not called here.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import _common as C
from . import campaign as K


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


def step_state(plan: dict, step: dict) -> dict:
    """``{"done": bool, ...}``: a campaign stage with its missing jobs counted, a command with its marker."""
    if "module" in step:
        m = _marker(plan, step)
        return {"kind": "command", "done": m.exists(),
                **({"result": json.loads(m.read_text(encoding="utf-8"))} if m.exists() else {})}
    cfg_path = step_config(plan, step)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = K.load_config(cfg_path)
        out_dir = Path(cfg["out_dir"])
        missing = K.stage_missing(cfg, out_dir, step["stage"])
        counts = K.stage_counts(cfg, out_dir, step["stage"])
        n_jobs = K.inventory(cfg, out_dir)["n_runnable"] if step["stage"] == "runs" else None
    return {"kind": "campaign", "config": str(cfg_path), "out_dir": str(out_dir), "stage": step["stage"],
            "done": not missing, "n_missing": len(missing), "first_missing": missing[:1], "counts": counts,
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
            m.write_text(json.dumps({"exit": 0, "seconds": took, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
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
    args = parser.parse_args(argv)
    plan_path = Path(args.plan).resolve()
    os.chdir(C.REPO_ROOT)          # the paths of a plan and of its configs are relative to the repo
    plan = load_plan(plan_path)
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    unknown = (only or set()) - {s["name"] for s in plan["steps"]}
    if unknown:
        raise SystemExit(f"--only names no step of the plan: {sorted(unknown)}")
    steps = [s for s in plan["steps"] if only is None or s["name"] in only]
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
            print(f"  {i:2d}. [{'done' if st['done'] else 'todo'}] {s['name']}: {what}")
        print("dry run: nothing executed. Hours: python -m conf_pipeline.cost --campaign CONFIG --from MEASURED_DIR")
        return 0
    log = Path(plan["state_dir"]) / "runall.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    for s in steps:
        state = step_state(plan, s)
        if state["done"]:
            passed, note = verdict(state.get("counts", {}), s) if state["kind"] == "campaign" else (True, "")
            print(f"[{'skip' if passed else 'STOP'}] {s['name']}: done" + (f" ({note})" if note else ""))
            if not passed:
                return 1
            continue
        print(f"[run ] {s['name']}", flush=True)
        passed, note = run_step(plan, s, args.workers)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": s["name"], "passed": passed, "note": note,
                                "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        print(f"[{'ok  ' if passed else 'STOP'}] {s['name']}: {note}", flush=True)
        if not passed:
            return 1
    print("plan complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
