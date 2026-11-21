"""The streams a plan reads, checked before anything runs: each fold loaded as a run loads it.

    python -m conf_pipeline.data_check --folds covtype --n-samples 100000 --h 1000 --expect covtype=99 --out FILE

Each fold is loaded by ``_common.load_fold`` and cut at the cap by ``manifest.CappedStream``, as
``run._run_one_child`` does (a generated fold is drawn from ``_common.DATA_SEED``, the data seed ``run``
defaults to), and read once. Its entry holds the number of observations read (at most the cap), of features
(distinct feature names) and of distinct labels, the number of the last window under ``h`` (``last_window``: the
count ``build_v2.STREAM_WINDOWS`` states), the digest a run of the fold at that cap records (``stream_sha256`` on
its run row, ``streams.<fold>.content_sha256`` in its manifest: the same hash over the same samples, taken before
any scaling) and where the data came from (``_common.fold_source``). A fold that cannot be loaded or read is a
problem: its error is recorded and the other folds are still read. A fold that loads with no observation is a
problem. With ``--expect``, a fold whose last window is not the expected one is a problem too, and so is a fold
the option names that ``--folds`` does not read (a misspelt name would otherwise check nothing).

The JSON file holds the request, the code fingerprint (``manifest.code_fingerprint``), one entry per fold and
the problems, and is written through a temporary file. Every problem is printed; the exit status is 1 when
there is one, once the file is written, and 0 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import _common as C
from . import manifest as M


def last_window(n: int, h: int) -> int | None:
    """The number of the last window a run of ``n`` observations reads under ``h``: the windows are numbered
    from 0, one per ``h`` observations, and a partial window at the end is not read. None below one window."""
    return n // h - 1 if n >= h else None


def read_fold(fold: str, cap: int | None, h: int) -> dict:
    """The entry of one fold; an error of the loader or of the stream is recorded, never raised."""
    try:
        source = C.fold_source(fold)
    except KeyError:
        source = None
    entry = {"source": source, "data_seed": C.DATA_SEED if C.is_synthetic(fold) else None, "n_samples": None,
             "n_features": None, "n_labels": None, "last_window": None, "stream_sha256": None, "error": None}
    try:
        stream = M.CappedStream(C.load_fold(fold, n_samples=cap, data_seed=C.DATA_SEED), cap)
        names, labels = set(), set()
        for x, y in stream:
            names.update(x)
            labels.add(y)
    except Exception as e:  # noqa: BLE001 -- a fold that cannot be read is reported, and the others still are
        entry["error"] = f"{type(e).__name__}: {e}"
        return entry
    n = stream.digest.n
    entry.update(n_samples=n, n_features=len(names), n_labels=len(labels), last_window=last_window(n, h),
                 stream_sha256=stream.digest.hexdigest())
    return entry


def _expect(text: str) -> dict[str, int]:
    try:
        return {k.strip(): int(v) for k, v in (part.split("=") for part in text.split(",") if part.strip())}
    except ValueError:
        raise argparse.ArgumentTypeError(f"--expect takes FOLD=WINDOW,..., got {text!r}") from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m conf_pipeline.data_check", description=__doc__.splitlines()[0])
    p.add_argument("--folds", required=True, type=lambda v: [f.strip() for f in v.split(",") if f.strip()],
                   help="comma-separated folds")
    p.add_argument("--n-samples", type=int, required=True, help="the cap a run reads the folds at (0: whole stream)")
    p.add_argument("--h", type=int, required=True, help="the window length the last window is counted under")
    p.add_argument("--expect", type=_expect, default=None, metavar="FOLD=WINDOW,...",
                   help="the last window each named fold must reach")
    p.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cap = a.n_samples or None
    streams, problems = {}, []
    for fold in a.folds:
        entry = streams[fold] = read_fold(fold, cap, a.h)
        if entry["error"] is not None:
            problems.append(f"{fold}: cannot be read ({entry['error']})")
            print(f"{fold}: cannot be read", flush=True)
            continue
        print(f"{fold}: {entry['n_samples']} observations, {entry['n_features']} features, {entry['n_labels']} "
              f"labels, last window {entry['last_window']}, sha256 {entry['stream_sha256'][:12]}", flush=True)
        want = (a.expect or {}).get(fold)
        if entry["n_samples"] == 0:
            problems.append(f"{fold}: loads with no observation")
        elif want is not None and entry["last_window"] != want:
            problems.append(f"{fold}: last window {entry['last_window']} ({entry['n_samples']} observations under "
                            f"h {a.h}, cap {cap}), expected {want}")
    problems += [f"{fold}: --expect names it, but --folds does not read it"
                 for fold in a.expect or {} if fold not in a.folds]
    out = {"request": {"folds": a.folds, "n_samples": cap, "h": a.h, "expect": a.expect},
           "code_sha256": M.code_fingerprint(), "streams": streams, "problems": problems}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2, default=C._json_default) + "\n", encoding="utf-8")
    os.replace(tmp, a.out)
    for problem in problems:
        print(f"PROBLEM {problem}")
    print(f"wrote {a.out}: {len(streams)} folds, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
