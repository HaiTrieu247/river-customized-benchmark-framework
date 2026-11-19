"""A5 driver: batch clustering with the true number of classes on every window of every fold.

Cuts each fold into windows of ``h`` samples, as ``run.py`` does (window ``w`` holds
samples ``w*h`` to ``(w+1)*h - 1``), and writes what
:func:`benchmark.evaluation.label_reach.window_readings` reads on each into
``<out-dir>/label_reach.jsonl``: one ``kind = "reading"`` row per (window, method,
representation), then one ``kind = "fold"`` row once the fold is finished. A window
whose labels hold one class has no reading; the fold row counts such windows. A fold
with its ``fold`` row on file is skipped, so an interrupted command resumes by running
it again; a request under another h, cap or scaling than a fold row on file is refused
before anything is read (``protocol_fields``). The fold row records the code that wrote
it (``code_sha256``, ``manifest.code_fingerprint``). No tuning run is involved;
``robustness`` and ``readings_declared`` read the file through ``read_rows``.

Run from the repo root::

    .venv/bin/python -m conf_pipeline.label_reach --out-dir conf_pipeline/out/full --workers 8
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import _common as C  # first: it puts the river tree on sys.path

from benchmark.evaluation import label_reach as LR  # noqa: E402

OUT_NAME = "label_reach.jsonl"
#: The fields of a fold row a later request must match for the fold to count as read (``main``).
PROTOCOL_KEYS: tuple[str, ...] = ("h", "n_samples_cap", "stream_scaling", "scaling_window")


def protocol_fields(fold: str, h: int = C.H, n_samples: int | None = C.N_SAMPLES_CAP,
                    min_samples: int = LR.MIN_SAMPLES, stream_scaling: str = C.STREAM_SCALING,
                    scaling_window: int | None = C.SCALING_WINDOW) -> dict:
    """The protocol fields of every row of ``fold``: ``h``, ``n_samples_cap``, ``min_samples`` and the stream
    scaling as the runs resolve it for this fold (``_common.stream_scaling_of``), with its window (one window
    ``h`` by default, None for an unscaled stream)."""
    scaling = C.stream_scaling_of(fold, stream_scaling or "none")
    window = C.scaling_window(scaling_window, h) if scaling != "none" else None
    return {"fold": fold, "h": h, "n_samples_cap": n_samples, "min_samples": min_samples,
            "stream_scaling": scaling, "scaling_window": window}


def fold_rows(fold: str, h: int = C.H, n_samples: int | None = C.N_SAMPLES_CAP,
              eps_grid=LR.EPS_GRID, min_samples: int = LR.MIN_SAMPLES, stream_scaling: str = C.STREAM_SCALING,
              scaling_window: int | None = C.SCALING_WINDOW, code_sha256: str | None = None) -> list[dict]:
    """Every reading of one fold, then its ``fold`` row; the stream scaled as the benchmark's runs scale it.
    ``code_sha256``: the code that wrote the rows, recorded on the fold row (None: not recorded)."""
    from benchmark.datasets.scaling import scale_stream

    t0 = time.perf_counter()
    base = protocol_fields(fold, h, n_samples, min_samples, stream_scaling, scaling_window)
    stream_scaling, window_size = base["stream_scaling"], base["scaling_window"]
    rows, xs, ys = [], [], []
    n_seen = window = n_single = 0
    for x, y in scale_stream(C.load_fold(fold, n_samples), stream_scaling, window_size):
        if n_samples is not None and n_seen >= n_samples:
            break
        xs.append(dict(x))
        ys.append(y)
        n_seen += 1
        if len(xs) < h:
            continue
        readings = LR.window_readings(xs, ys, eps_grid=eps_grid, min_samples=min_samples)
        n_single += not readings
        rows += [{"kind": "reading", **base, "window": window, "start": n_seen - h, "end": n_seen - 1, **r}
                 for r in readings]
        xs, ys = [], []
        window += 1
    rows.append({"kind": "fold", **base, "n_windows": window, "n_single_class": n_single,
                 "n_samples": n_seen, "eps_grid": list(eps_grid), "wall_s": time.perf_counter() - t0,
                 "code_sha256": code_sha256})
    return rows


def _is_reading(row: dict) -> bool:
    return row.get("kind", "reading") == "reading"


def dedup_readings(rows: list[dict]) -> list[dict]:
    """``rows`` with, of several ``reading`` rows of one (fold, window, method, representation), only the last
    (a resumed write repeats the readings of the fold it was interrupted in); every other row unchanged, the
    order of the rows kept."""
    def key(r):
        return r.get("fold"), int(r["window"]), r.get("method"), r.get("representation")

    last = {key(r): i for i, r in enumerate(rows) if _is_reading(r)}
    return [r for i, r in enumerate(rows) if not _is_reading(r) or last[key(r)] == i]


def read_rows(path: Path) -> list[dict]:
    """The rows of a ``label_reach.jsonl`` as its readers take them (``dedup_readings``)."""
    return dedup_readings(list(C.read_jsonl(Path(path))))


def done_folds(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {r["fold"] for r in C.read_jsonl(path) if r.get("kind") == "fold"}


def protocol_problems(path: Path, folds: list[str], **request) -> list[str]:
    """Where a fold row on file was read under other ``PROTOCOL_KEYS`` than ``request`` (``protocol_fields``'
    arguments) gives that fold: one entry per (fold, field)."""
    if not path.exists():
        return []
    on_file = {r["fold"]: r for r in C.read_jsonl(path) if r.get("kind") == "fold"}
    out = []
    for fold in folds:
        if fold not in on_file:
            continue
        want = protocol_fields(fold, **request)
        for key in PROTOCOL_KEYS:
            if on_file[fold].get(key) != want[key]:
                out.append(f"{fold}: {key} is {on_file[fold].get(key)!r} on file, {want[key]!r} was asked for")
    return out


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", default=",".join(C.FOLDS))
    parser.add_argument("--h", type=int, default=C.H)
    parser.add_argument("--n-samples", type=int, default=C.N_SAMPLES_CAP, help="0 = whole stream")
    parser.add_argument("--min-samples", type=int, default=LR.MIN_SAMPLES,
                        help="DBSCAN's min_samples (a placeholder default)")
    parser.add_argument("--eps-grid", default=",".join(f"{v:.6g}" for v in LR.EPS_GRID),
                        help="DBSCAN radii as multiples of the window's median pairwise distance")
    parser.add_argument("--out-dir", default=str(C.OUT))
    parser.add_argument("--stream-scaling", default=C.STREAM_SCALING, choices=C.STREAM_SCALING_RULES,
                        help="match the runs' --stream-scaling")
    parser.add_argument("--scaling-window", type=int, default=C.SCALING_WINDOW, help="default: one window h")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="override a lock left by a dead process")
    args = parser.parse_args(argv)

    from . import manifest

    path = Path(args.out_dir) / OUT_NAME
    n_samples = args.n_samples or None
    eps_grid = tuple(float(v) for v in _csv(args.eps_grid))
    request = dict(h=args.h, n_samples=n_samples, min_samples=args.min_samples, stream_scaling=args.stream_scaling,
                   scaling_window=args.scaling_window)
    with C.JsonlLock(path, force=args.force):
        problems = protocol_problems(path, _csv(args.folds), **request)
        if problems:
            raise SystemExit(f"{path} holds folds read under another protocol than this request: "
                             + "; ".join(problems) + ". Delete the file (and the plan's markers of this step) to "
                             "read the streams again, or ask for the protocol it was read under.")
        todo = [f for f in _csv(args.folds) if f not in done_folds(path)]
        print(f"{len(todo)} folds to read ({path})")
        kwargs = dict(**request, eps_grid=eps_grid, code_sha256=manifest.code_fingerprint() if todo else None)
        if args.workers <= 1:
            results = ((f, fold_rows(f, **kwargs)) for f in todo)
        else:
            pool = ProcessPoolExecutor(max_workers=args.workers)
            futures = {pool.submit(fold_rows, f, **kwargs): f for f in todo}
            results = ((futures[fut], fut.result()) for fut in as_completed(futures))
        for fold, rows in results:
            for row in rows:  # the fold row comes last: a fold is done only once all of it is on file
                C.append_jsonl(path, row)
            print(f"  {fold}: {rows[-1]['n_windows']} windows, {rows[-1]['n_single_class']} single-class, "
                  f"{rows[-1]['wall_s']:.0f}s")
        if args.workers > 1:
            pool.shutdown()


if __name__ == "__main__":
    main()
