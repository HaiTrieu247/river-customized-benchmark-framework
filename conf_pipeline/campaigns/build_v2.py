"""Writes the campaign configs and the plan of the v2 full run (spec 2026-11-12, sections 2-6 and 12).

    python -m conf_pipeline.campaigns.build_v2          # rewrites conf_pipeline/campaigns/*_v2*.json, v2_all.json
    python -m conf_pipeline.campaigns.build_v2 --check  # writes nothing; exit 1 if a file on disk is not what it writes

The files are generated so that the stream lists, the seeds and the protocol are stated once.
``tests/test_v2_campaign_files.py`` checks that the files on disk are what this module writes, and so does the
plan's first step (``--check``), before anything runs. ``--check`` also checks a filled ``TIMEOUT_MEASUREMENT``
against the dir it names (``measurement_problems``), and refuses a ``TIMEOUT_MEASUREMENT`` left None once
``DECLARED["placeholders"]`` is empty; nothing else here reads that dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from conf_pipeline import _common as C
from conf_pipeline import variants as V

HERE = Path(__file__).resolve().parent
#: What the dir of ``TIMEOUT_MEASUREMENT["from"]`` is relative to, as the paths of the plan are: the repository.
ROOT = C.REPO_ROOT
OUT = "conf_pipeline/out"
#: HPStream is read through its label-stable variant in every v2 run (user's decision, 2026-11-12).
ALGOS = ["DenStream", "CluStream", "HPStreamStableLabels", "RepStream", "DBSTREAM", "STREAMKMeans", "SOStream",
         "BIRCH", "DenStreamPatchedFast"]
REAL_SEEDS = [101, 102, 103, 104, 105]
SYNTH_SEEDS = list(range(101, 111))            # ten realisations: data seeds 1001-1010
REAL = list(C.REAL_FOLDS_V2)
REAL_TWINS = list(C.UNSCALED_TWIN_FOLDS_V2)
SYNTH = list(C.SYNTH_FOLDS)
SYNTH_TWINS = list(C.SCALED_TWIN_FOLDS)
MAIN_ARMS = ["default", "scaled_default", "confstream", "frozen_prefix"]
E3_ARMS = ["frozen_prefix", "frozen_reinit", "frozen_ensemble", "portfolio_renewal", "clone_after_prefix",
           "random_after_prefix", "confstream", "frozen_prefix_matched"]
#: The factorial's arms on every stream of its design, and the mechanism branches (those of ``E3_ARMS``, the keys
#: of ``_common.BRANCH_ARMS``) it runs on a part of the design besides (``e8_mechanism_folds``).
E8_BASE_ARMS = ["default", "confstream", "frozen_prefix"]
E8_BRANCH_ARMS = ["frozen_ensemble", "portfolio_renewal", "clone_after_prefix", "random_after_prefix"]
#: The mechanism branches full_v2_prefix runs beside the main arms: the renewal contrasts under a scaler fitted on
#: the first window and then held fixed, where a stored summary keeps its meaning (GPT-feedback-2, 2.1). Parent-clone
#: renewal is not among them (2.2): T - ZPR is read under the rolling scaler and on the designed streams only.
FIXED_SCALER_BRANCH_ARMS = ["frozen_reinit", "frozen_ensemble", "portfolio_renewal"]

PROTOCOL = {
    "seed_policy": "split", "model_seed": 201, "fixed_model_seeds": [201], "data_seed": "per_run",
    "h": C.H, "e_size": C.E_SIZE, "e_test": C.E_TEST, "freeze_after_window": C.FREEZE_AFTER_WINDOW,
    "n_samples": C.N_SAMPLES_CAP, "p_reset": C.P_RESET, "half_life_frac": C.HALF_LIFE_FRAC, "lam": None,
    "runtime_gate": False, "max_memory_mb": C.MAX_MEMORY_MB, "max_micro_clusters": C.MAX_MICRO_CLUSTERS,
    "tie_break": "micro_clusters", "log_members": True, "signals": [], "signal_noise": "label", "cmm": True,
    "score_partition": "snapshot", "stream_scaling": "protocol", "scaling_window": None, "equivalence_margin": 0.05,
}
#: Set on 2026-12-04 from the timeout probe (campaign timeout_probe_v2, phase probe), run on the machine of the full
#: run (``TIMEOUT_MEASUREMENT``): 38 h. Before the measurement it was a placeholder of 48 h, twice the projection
#: e3_mechanism.json carries for its longest job.
OPERATIONAL = {"timeout_s": 136800, "workers": 16,
               "timeout_source": "38 h: 3 x the longest job the timeout probe measured on the machine of the full "
                                 "run (campaign timeout_probe_v2, phase probe: CluStream kdd99 confstream, tuner "
                                 "seed 101, 44 600.9 s), rounded up to a whole hour"}
#: The measurement ``OPERATIONAL["timeout_s"]`` is set from, filled in by the author once the timeout probe has
#: run: ``from`` (the out dir measured), ``longest_s`` (its longest job, in seconds) and ``factor`` (timeout_s is
#: factor x longest_s, rounded up to an hour). While it is None the campaign condition ``timeout_measured``
#: stays open (``closed_conditions``).
TIMEOUT_MEASUREMENT: dict | None = {"from": "conf_pipeline/out/timeout_probe_v2", "longest_s": 44600.92644872799,
                                    "factor": 3}
#: The timeout the timeout probe's reading proposes (``conf_pipeline.cost --propose-timeout``) is this many times
#: the longest job the probe measured, rounded up to an hour: the factor covers the arms, streams, tuner seeds,
#: pinned settings (a campaign's ``protocol.pins``), fixed sampling schedules (a ``protocol.lam`` other than None)
#: and child initialisations (a ``protocol.child_init`` other than fresh) the probe does not run and the load of a
#: full machine. The author's to change.
TIMEOUT_FACTOR = 3
#: The timeout probe's own limit, one week. It measures the jobs ``OPERATIONAL["timeout_s"]`` is set from, so it does
#: not run under that value: its limit only stops a job that would not finish in a week, and a job it stops is
#: written ``timeout`` and makes the proposed timeout a lower bound (``conf_pipeline.cost`` says so).
TIMEOUT_PROBE_LIMIT_S = 7 * 24 * 3600
#: Words of the placeholder ``OPERATIONAL["timeout_source"]``: once ``TIMEOUT_MEASUREMENT`` is filled in,
#: ``closed_conditions`` refuses a ``timeout_source`` that still holds them.
TIMEOUT_PLACEHOLDER_WORDS = "to be replaced"


def closed_conditions(built: dict | None = None) -> dict:
    """The campaign conditions (``campaign.OPEN_CONDITIONS``) every v2 campaign closes: id -> how (``by``) and
    what closes it (``note``). ``timeout_measured`` is closed once ``TIMEOUT_MEASUREMENT`` is filled in, and
    refused unless it gives ``OPERATIONAL["timeout_s"]`` (the note states how the timeout was derived and what the
    factor covers) and ``OPERATIONAL["timeout_source"]`` no longer holds ``TIMEOUT_PLACEHOLDER_WORDS``. ``built``:
    the campaigns as ``campaigns`` generates them, which it passes once the timeout probe is built; when the
    measurement names the probe's out dir there, the note also says what the probe runs, read off its config (its
    jobs counted by ``campaign.inventory``), and names the settings the campaigns pin and the sampling schedules
    (``lam``) they fix that it does not; otherwise it says only what the measurement states and names what the factor
    covers by kind. The timeout probe runs under a limit of its own (``TIMEOUT_PROBE_LIMIT_S``) and closes
    ``timeout_measured`` by decision, with a note of its own (``campaigns``). The dir the measurement names is read by
    ``--check`` alone (``measurement_problems``)."""
    # a preflight miniature inherits the key with the rest of its campaign's config; its status is not read
    out = {
        # the decision of the paper's author of 2026-11-21: repeatability is claimed on one machine only
        "two_machines": {"by": "decision", "note": (
            "repeatability is claimed on one machine only (the plan's blocking repeat check compares two runs of "
            "the same jobs there); repeatability across machines is not checked and not claimed, and the paper "
            "states that as a limitation.")},
        # prelock steps of plan(); tests/test_v2_campaign_files.py checks every item the note names against the
        # generated repeat sample and the plan, and that the timeout probe runs every matched arm a campaign lists
        "real_stream_smoke": {"by": "evidence", "note": (
            "the plan's steps 'repeat sample a' and 'repeat sample b' each run 12 jobs: the algorithms CluStream, "
            "DBSTREAM and STREAMKMeans on the streams covtype and scale_drift (covtype is real) under the arms "
            "default and confstream, with full_v2's protocol in every key but the cap: "
            f"h {PROTOCOL['h']}, E {PROTOCOL['e_size']}, C {PROTOCOL['e_test']}, 30 000 observations. The plan's "
            "blocking step 'repeat check' requires every job ok and identical in the two runs (windows, member "
            "logs, shadow logs, lifecycle). This smoke does not cover the campaigns' other algorithms, arms and "
            "streams, nor the larger ensemble frozen_prefix_matched builds before the freeze "
            "(_common.matched_sizes), which before the lock runs at full length only in the timeout probe "
            "(campaign timeout_probe_v2, phase probe).")},
    }
    m = TIMEOUT_MEASUREMENT
    if m is not None:
        # the product rounded to the microsecond first, as in cost.proposed_timeout: 2.2 x 54 000 s is 33 h, not 34
        derived = math.ceil(round(m["factor"] * m["longest_s"], 6) / 3600) * 3600
        if derived != OPERATIONAL["timeout_s"]:
            raise SystemExit(f"TIMEOUT_MEASUREMENT gives timeout_s = {derived} ({m['factor']} x {m['longest_s']} s, "
                             f"rounded up to an hour), but OPERATIONAL['timeout_s'] is {OPERATIONAL['timeout_s']}: "
                             f"set OPERATIONAL['timeout_s'] to {derived}, or correct TIMEOUT_MEASUREMENT")
        if TIMEOUT_PLACEHOLDER_WORDS in OPERATIONAL["timeout_source"]:
            raise SystemExit(f"TIMEOUT_MEASUREMENT is filled in, but OPERATIONAL['timeout_source'] still holds the "
                             f"placeholder's words {TIMEOUT_PLACEHOLDER_WORDS!r}: write in "
                             "OPERATIONAL['timeout_source'] where the timeout comes from (for instance "
                             f"{m['factor']} x the longest job of {m['from']})")
        covered = ("the streams, arms, tuner seeds, pinned settings, fixed sampling schedules and child "
                   "initialisations it did not run")
        tail = " as far as its jobs did not keep every worker busy"
        probe = (built or {}).get("timeout_probe_v2")
        if probe is not None and ROOT / m["from"] == ROOT / probe["out_dir"]:
            from conf_pipeline import campaign as K

            def listed(what: str, xs) -> str:
                """``what``, plural for more than one item, then the items of ``xs`` once each: 'the arms a and b'."""
                xs = [str(x) for x in dict.fromkeys(xs)]
                return (f"{what}{'s' if len(xs) > 1 else ''} "
                        + (xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]))

            groups = probe["groups"]
            n_algos = len(dict.fromkeys(a for g in groups for a in g["algos"]))
            folds = [f for g in groups for f in g.get("folds", probe["folds"])]
            arms = [a for g in groups for a in g.get("arms", probe["arms"])]
            seeds = [s for g in groups for s in g["tuner_seeds"]]
            protocol = ("full_v2's protocol" if probe["protocol"] == built["full_v2"]["protocol"]
                        else "a protocol other than full_v2's")
            # the settings a campaign's protocol pins (review point 9) and the probe's does not
            pins = [f"{p} of {n}" for n, c in built.items() for p in c["protocol"].get("pins") or []
                    if p not in (probe["protocol"].get("pins") or [])]
            # the campaigns whose protocol fixes the sampling schedule (lam) at a value the probe's does not
            lams = [f"{c['protocol']['lam']} of {n}" for n, c in built.items()
                    if c["protocol"].get("lam") is not None and c["protocol"]["lam"] != probe["protocol"].get("lam")]
            # the campaigns whose children are made otherwise than built anew (a child_init other than fresh) and
            # otherwise than the probe's, as for lam: a fresh campaign is not named beside a probe that inherits
            inits = [f"{c['protocol']['child_init']} of {n}" for n, c in built.items()
                     if c["protocol"].get("child_init", "fresh") != "fresh"
                     and c["protocol"]["child_init"] != probe["protocol"].get("child_init", "fresh")]
            kinds = ["streams", "arms", "tuner seeds", *(["pinned settings"] if pins else []),
                     *(["fixed sampling schedules"] if lams else []),
                     *(["child initialisations"] if inits else [])]
            which = [*([listed("the pin", pins)] if pins else []), *([listed("the fixed lam", lams)] if lams else []),
                     *([listed("the child initialisation", inits)] if inits else [])]
            covered = (f"the {', '.join(kinds[:-1])} and {kinds[-1]} it did not run"
                       + (f" ({'; '.join(which)})" if which else ""))
            # its jobs as the campaign plans them: a fixed arm on a real stream runs once per fixed model seed, or once
            # for a deterministic algorithm, not once per tuner seed (on a generated stream under per-run data seeds,
            # once per realisation)
            n_jobs = len(K.inventory(probe, Path(probe["out_dir"]))["jobs"])
            tail = (f", since the probe runs {n_jobs} job{'s' if n_jobs > 1 else ''}: once fewer of them are left than "
                    "there are workers, those still running have idle workers beside them, where a campaign of many "
                    "more jobs than workers keeps every worker busy for nearly all of its run. "
                    f"{m['from']} is the out dir of the campaign {probe['name']}, which runs {n_algos} "
                    f"algorithm{'s' if n_algos > 1 else ''} on {listed('the stream', folds)} under "
                    f"{listed('the arm', arms)}, with {listed('tuner seed', seeds)} and {protocol}")
        out["timeout_measured"] = {"by": "evidence", "note": (
            f"timeout_s is {m['factor']} x the longest job of {m['from']} ({m['longest_s']} s), rounded up to an hour; "
            f"the factor covers what the measurement does not hold: {covered}, and the load of a full machine{tail}")}
    return out


#: The analysis declared before the runs (docs/ECML2027_WEAKNESSES_AND_PLAN.md, work package 1): the primary
#: contrasts of each family, the equivalence margins, the rule that calls a real source informative, the
#: headroom rule of the mechanism contrasts and the rule that picks the paper's main axis (``axis_rule``, read
#: by no code). Every entry of "placeholders" names a value (``headroom.gap``) or a whole block of values
#: (``families``) that is still a runnable placeholder, not a decision: the author decides it before the lock
#: and takes its name off the list. The file is written beside the campaigns, every
#: campaign names it by its hash, and conf_pipeline.declared refuses a reading that departs from it.
DECLARED = {
    "schema": 1,
    # emptied on 2026-12-04: the thirteen values it listed were decided as written on 2026-12-02
    "placeholders": [],
    # the second contrast is continued tuning minus parent-clone renewal (plan 7): configuration perturbation with the
    # replacement rule held fixed; it replaced continued minus portfolio renewal, which carried the difference of
    # replacement rule
    "families": [
        {"name": "real", "campaign": "e3_mechanism_v2", "group": "real", "unit": "block", "metric": "ari",
         "alternative": "two-sided", "alpha": 0.05,
         "contrasts": [["confstream", "frozen_prefix"], ["confstream", "clone_after_prefix"],
                       ["frozen_ensemble", "frozen_prefix"]]},
    ],
    # absolute: in tail ARI; relative: on the scale of a source block (analysis_support.block_scales under
    # scale_arm), where 1 is the distance from a uniform pick among the algorithms to the block's best one
    "equivalence": {"absolute": PROTOCOL["equivalence_margin"], "relative": 0.25, "scale_arm": "confstream",
                    "min_denominator": 0.02},
    # the level of the Student interval a cell's verdict is read from, over its replicates (report --contrasts,
    # analyze's paired win/tie/loss, followup equivalence's pairs)
    "replicates": {"level": 0.95},
    # a real source block is called informative when batch clustering given the true number of classes reaches
    # its labels: per stream the mean window ARI of `method` (or "best": the best of label_reach's methods) on
    # the `representation` ("raw": the features as the runs read them, after the protocol's scaling) from
    # `from_window` on; per block the `block_rule` ("mean" or "max") of its streams; informative at `min_ari`
    "informative_source": {
        "method": "kmeans", "representation": "raw", "block_rule": "mean", "min_ari": 0.10,
        "from_window": C.tail_start(PROTOCOL["freeze_after_window"]), "folds": REAL,
        "protocol": {k: PROTOCOL[k] for k in ("h", "n_samples", "stream_scaling", "scaling_window")},
    },
    # the mechanism contrasts are also read on the (algorithm, stream) cells that have headroom: `anchor` (a - b,
    # confstream - frozen_prefix) above `gap` and no arm a contrast compares above `ceiling`, both on `metric`
    # (tail ARI, whatever measure the contrast read on the cells reports; report.HEADROOM_ANCHOR and
    # HEADROOM_METRIC, checked by report --contrasts); `split`: the cells are filtered and read on the same
    # replicates ("none"), filtered on every other replicate and read on the rest ("alternate"), or each half
    # filters for the other and both readings are pooled ("cross": no replicate is read on a cell it helped to
    # choose, but a cell only one half lets in is read on the other half alone, so on the contrast the cells
    # are chosen by the pooled mean reads low, a conservative reading there and not an unbiased one, and on
    # another contrast it can move either way), or "crossfit": each half filters for the other, each direction
    # is aggregated apart and the two are averaged (no pooling inside a cell, so the selection adds no bias when
    # the replicates of a cell are independent draws); the halves are the even and the odd positions of the
    # sorted replicate seeds, fixed by the seed numbers before any run
    "headroom": {"gap": 0.05, "ceiling": 0.90, "split": "crossfit", "anchor": ["confstream", "frozen_prefix"],
                 "metric": "ari"},
    # the static reference read without the windows it was picked on (readings_declared reference): the windows
    # of a real stream from `from_window` on are cut into blocks of `block_windows`; the blocks at even positions
    # pick the swept configuration, those at odd positions report it, and each of `arms` is read on the reporting
    # blocks; a stream needs `min_blocks_per_half` blocks in each half. `block_windows` and `min_blocks_per_half`
    # are the placeholders; the region, the streams and the arms are the protocol's
    "static_reference": {"block_windows": 5, "min_blocks_per_half": 2,
                         "from_window": C.tail_start(PROTOCOL["freeze_after_window"]), "folds": REAL,
                         "arms": ["default", "scaled_default", "confstream", "frozen_prefix"]},

    # the held-out choice of an algorithm (selection --lobo): the selector the online-based choice is compared
    # with, how a selector's training score combines the training blocks, the smallest spread a block is put on
    # its own scale with, the regimes every selector's training panel must hold (selection.LOBO_REGIMES once
    # the plan step's flags are applied) and the band of a pick, in tail ARI
    "heldout_choice": {"comparator": "default", "train_score": "raw", "train_scale": "selector",
                       "min_denominator": 0.02, "regimes": ["default", "scaled_default", "confstream", "frozen_prefix"],
                       "band": C.MIN_CEILING_GAIN},
    # a declaration only: no code reads it
    "axis_rule": {
        "statement": "The paper keeps algorithm choice as its main axis only if the held-out choice contrast has "
                     "the same sign in at least min_blocks_same_sign of the real source blocks; otherwise its main "
                     "axis is what continued tuning adds over prefix tuning and where the gain comes from.",
        "min_blocks_same_sign": 6,
    },
}
DECLARED_FILE = "declared_v2.json"
DECLARED_TEXT = json.dumps(DECLARED, indent=2) + "\n"
DECLARED_REF = {"file": f"conf_pipeline/campaigns/{DECLARED_FILE}",
                "sha256": hashlib.sha256(DECLARED_TEXT.encode("utf-8")).hexdigest()}
#: The declared arguments of the two readings checked against ``DECLARED`` beside the primary contrasts, built
#: once: the plan hands the same list to the reading on full_v2's miniature (preflight) and on full_v2.
LEVEL_ARGS = ["--level", str(DECLARED["replicates"]["level"])]
#: What every step that writes the paired contrasts is handed, so that the miniature and the real dirs are read alike.
CONTRAST_ARGS = ["--contrasts", *LEVEL_ARGS, "--headroom-gap", str(DECLARED["headroom"]["gap"]),
                 "--headroom-ceiling", str(DECLARED["headroom"]["ceiling"]),
                 "--headroom-split", DECLARED["headroom"]["split"], "--require-declared"]
EQUIVALENCE_ARGS = ["--margin", str(DECLARED["equivalence"]["absolute"]),
                    "--relative-margin", str(DECLARED["equivalence"]["relative"]),
                    "--scale-arm", DECLARED["equivalence"]["scale_arm"],
                    "--min-denominator", str(DECLARED["equivalence"]["min_denominator"]), *LEVEL_ARGS,
                    "--require-declared"]
_HC = DECLARED["heldout_choice"]
HELDOUT_CHOICE_ARGS = ["--lobo",
                       *(["--lobo-frozen-selector"] if "frozen_prefix" in _HC["regimes"] else []),
                       *(["--lobo-without-scaled-default"] if "scaled_default" not in _HC["regimes"] else []),
                       "--lobo-comparator", _HC["comparator"], "--lobo-score", _HC["train_score"],
                       "--lobo-train-scale", _HC["train_scale"], "--lobo-min-denominator", str(_HC["min_denominator"]),
                       "--band", str(_HC["band"]), "--require-declared"]
REFERENCE = {"n_points": C.SWEEP_N_POINTS, "sobol_seed": 1, "model_seeds": [301], "incumbents": True}
#: The protocol's own budget (20 members, 10 challengers) is not run again as a budget: on every arm a budget runs
#: (online, frozen prefix, budget-matched frozen prefix, and the kept sets ``KEPT_SET_ARMS``) its jobs are exactly
#: e3_mechanism_v2's, under the same protocol, seeds and streams, so the quality-cost reading takes that point from
#: e3's dir, on each of those arms. The cost axis is the
#: elapsed wall time inside the job processes (``wall_s``), which depends on the machine and on the number of
#: workers that run beside each job, and the budgets run weeks after e3: the two must run on one kind of machine
#: with one number of workers. The quality-against-cost reading marks each budget whose hours are not comparable
#: with the protocol's own (``readings_v2.budget_table``, columns ``workers``, ``cpu_model``, ``comparable``).
#: tests/test_v2_campaign_files.py checks that the jobs still match.
BASE_BUDGET = "ec20_10"
RUN_BUDGETS = [t for t in V.EC_GRID if t != BASE_BUDGET]
#: A small kept set, what prefix tuning leaves at a small budget: the mechanism branches that, after the freeze, keep
#: the E members of the ensemble at the freeze (E being the budget's: 10 or 5 at ``KEPT_SET_BUDGETS``, 20 at the
#: protocol's own) and go on choosing among them (frozen_ensemble) or renew their models by fresh copies of their
#: configurations (portfolio_renewal), and search for nothing new. They run beside budgets_v2's own arms at
#: ``KEPT_SET_BUDGETS`` alone (the stage's override replaces the campaign's arms), and e3_mechanism_v2 runs them at
#: the protocol's own budget.
KEPT_SET_ARMS = ["frozen_ensemble", "portfolio_renewal"]
KEPT_SET_BUDGETS = ["ec10_5", "ec5_2"]


def budget_dir(tag: str) -> str:
    """Where the runs of one budget of ``variants.EC_GRID`` are read from."""
    return f"{OUT}/e3_mechanism_v2" if tag == BASE_BUDGET else f"{OUT}/budgets_v2_{tag}"


#: The last window of each stream at the protocol's cap and h (windows are numbered 1 .. n/h - 1): from the
#: loaders' sizes where they state one (INSECTS, Rialto), from the runs of conf_pipeline/out/full
#: (2026-10-20) for covtype, kdd99, electricity and shuttle; Sensor's prefix and every synthetic stream reach
#: the cap. tests/test_v2_campaign_files.py checks the stated sizes.
STREAM_WINDOWS: dict[str, int] = {
    "covtype": 99, "kdd99": 99, "insects_abrupt_balanced": 51, "insects_abrupt_imbalanced": 99,
    "insects_gradual_balanced": 23, "insects_gradual_imbalanced": 99, "insects_incremental_balanced": 56,
    "insects_incremental_abrupt_balanced": 78, "insects_incremental_reoccurring_balanced": 78, "electricity": 44,
    "shuttle": 48, "rialto": 81, "sensor": 99, **{f: 99 for f in C.SYNTH_FOLDS},
}
#: Freeze points read beside the protocol's (window 20) as a sensitivity, never to choose it: the protocol's
#: freeze stays where it was declared. Only the frozen arm is run again, since the online arm does not depend
#: on the freeze (run.arm_config), and the reading pairs each point with e3_mechanism_v2's online arm.
FREEZE_POINTS = [10, 40, 60]
#: A stream is run at a freeze point only if at least this many windows are read after it.
MIN_FREEZE_TAIL = 10


def freeze_folds(k: int) -> list[str]:
    """The streams with at least ``MIN_FREEZE_TAIL`` windows from ``tail_start(k)`` on, in protocol order."""
    return [f for f in (*REAL, *SYNTH) if STREAM_WINDOWS[f] - C.tail_start(k) + 1 >= MIN_FREEZE_TAIL]


def freeze_dir(k: int) -> str:
    return f"{OUT}/e3_mechanism_v2" if k == C.FREEZE_AFTER_WINDOW else f"{OUT}/freeze_v2_k{k}"


def _groups(real, synth, algos=ALGOS):
    g = []
    if real:
        g.append({"name": "real_five_tuner_seeds", "algos": algos, "folds": real, "tuner_seeds": REAL_SEEDS})
    if synth:
        g.append({"name": "generated_ten_realisations", "algos": algos, "folds": synth, "tuner_seeds": SYNTH_SEEDS})
    return g


def _campaign(name, description, real, synth, arms, protocol=None, reference=None, algos=ALGOS, groups=None):
    cfg = {"schema": 1, "name": name, "description": description, "out_dir": f"{OUT}/{name}",
           "folds": [*real, *synth], "arms": arms, "groups": groups or _groups(real, synth, algos),
           "protocol": {**PROTOCOL, **(protocol or {})}, "locked_to_repo_constants": [],
           "operational": dict(OPERATIONAL), "declared_analysis": dict(DECLARED_REF),
           "closed_conditions": closed_conditions()}
    if reference:
        cfg["reference"] = dict(reference)
    return cfg


def e8_folds() -> list[str]:
    from benchmark.datasets.synthetic.param_drift import factorial_scenarios

    return [*factorial_scenarios(fraction="half"), "stationary_k4", "stationary_k10", "k_drift_same_ids",
            "mixed_drift_same_ids"]


def e8_mechanism_folds() -> list[str]:
    """The streams of e8_factorial that also run the mechanism branches: of the half fraction, the abrupt
    streams of the difficulties overlap and imbalance (eight: each of the four mechanisms of change once early
    and once late), then the stationary controls of those two difficulties."""
    from benchmark.datasets.synthetic.param_drift import factorial_scenarios

    # the half fraction gives each abrupt (mechanism, difficulty) one timing, by the parity of their level indices:
    # two difficulties of unlike parity see each mechanism of change once early and once late. Four pairs do
    # (overlap or noise with imbalance or irrelevant); under overlap and noise, say, location and density would only
    # be seen early and scale and count only late. Under any of the four, the early and the late stream of a
    # mechanism also differ in difficulty: timing is aliased with the mechanism-by-difficulty interaction (for
    # location, overlap is early and imbalance late; for scale, the reverse). No reading of the branch contrasts per
    # mechanism or per timing is declared: report --contrasts pools the ten streams per stream group and over all ten,
    # with no breakdown by mechanism or by timing. The anchor alone is read by level of each factor, over the 48
    # factorial streams of e8_folds, and stream by stream on its six stationary controls and two same-identity
    # variants (readings_v2 factors), each variant also beside its design, which e3_mechanism_v2 runs (readings_v2
    # same-identity)
    pair = ("overlap", "imbalance")
    drift = [f for f in factorial_scenarios(fraction="half", controls=False)
             if f.startswith("fd_abrupt_") and f.split("_")[3] in pair]
    return [*drift, *(f"fd_stationary_{d}" for d in pair)]


#: The lam lam_v2 and lam_real_v2 run under: confStream's published value, by which sigma shrinks by ``2 ** -lam``
#: per generation whatever the stream's length. The protocol's rule (``lam`` None) needs that length: run sets lam per
#: stream from its windows (``_common.lambda_for``), which gives ``LAM_RULE`` on the generated streams. Every generated
#: stream has the same length, so on lam_v2's streams the rule is a constant too: lam_v2 measures how much a result
#: depends on the value of lam (``LAM_FIXED`` against ``LAM_RULE``) on streams of one length, and does not by itself
#: show whether a schedule needs the stream's length, which varies only among the real streams (the rule gives from 0.1
#: to 0.5 there, ``STREAM_WINDOWS``), none of which lam_v2 runs; lam_real_v2 runs every real stream whose length moved
#: the rule off ``LAM_RULE`` (``lam_real_folds``). lam_real_v2 runs this one value, so a difference there can come from
#: the value of lam alone and does not by itself show that a schedule needs the length; no difference would show that,
#: on those streams, one not told the length does as well.
LAM_FIXED = 0.05
#: What the protocol's rule gives on every stream that reaches the declared cap, as every generated stream does: the
#: stream runs n_samples / h windows, so the rule gives this value whatever the stream's own length. On a real stream
#: that ends before the cap the rule's value comes from the stream's own length (``lam_real_folds``).
LAM_RULE = C.lambda_for(PROTOCOL["n_samples"] // PROTOCOL["h"], PROTOCOL["half_life_frac"])


def lam_folds() -> list[str]:
    """The streams of lam_v2: those of e8_factorial's half fraction (``e8_folds``) whose change comes late, where
    a narrowed schedule is expected to matter most, in e8_folds' order."""
    from benchmark.datasets.synthetic.param_drift import factorial_scenarios

    late = factorial_scenarios(timings=("late",), controls=False)
    return [f for f in e8_folds() if f in late]


def lam_real_folds() -> list[str]:
    """The streams of lam_real_v2, in the protocol's order (``REAL``): every real stream on which the stream's length
    moved the protocol's rule off ``LAM_RULE``, its value at the cap. A stream that reaches the declared cap runs
    n_samples // h windows, so on it the rule gives ``LAM_RULE`` whatever the stream's own length, a value set by the
    cap alone, as on every generated stream; on a stream that ends before the cap the rule's value comes from the
    stream's own length. Every real stream that ends before the cap gets from it another value than ``LAM_RULE``
    (tests/test_v2_campaign_files.py checks it), so these are the real streams on which the protocol's schedule
    depended on the stream's length."""
    # the rule as run computes it: n / h windows, the last one numbered n / h - 1; the tolerance keeps a value equal
    # to LAM_RULE out
    return [f for f in REAL if C.lambda_for(STREAM_WINDOWS[f] + 1, PROTOCOL["half_life_frac"]) > LAM_RULE + 1e-9]


#: inherit_v2 (plan 6, work item M): the algorithms whose children inherit their parent's model, as the author chose
#: them after the pilot (docs/INHERIT_PILOT.md); every one has a rule (benchmark.tuning.inherit.RULES). CluStream
#: has a rule too but is not run: under River's CluStream a child inherits only when it keeps max_micro_clusters,
#: which is fixed at construction, and the pilot set under 1% of CluStream's children in place.
INHERIT_ALGOS = ["SOStream", "DBSTREAM", "DenStream"]
INHERIT_CHILD_INIT = "inherit"


def inherit_folds() -> list[str]:
    """The streams of inherit_v2: one real stream per source block, the block's first in the protocol's order
    (``_common._first_of_each_block``), so that INSECTS weighs as the one block it is; then the parameter-drift
    streams, the group where the parameters must change."""
    return [*C._first_of_each_block(REAL), *C.PARAM_DRIFT_FOLDS]


def campaigns() -> dict[str, dict]:
    out = {}
    out["full_v2"] = _campaign(
        "full_v2", "The v2 full run: 13 real streams in 7 source blocks (5 tuner seeds), 7 generated streams (10 "
        "realisations each), their sensitivity twins, the four operational arms, shadow members and snapshot "
        "readings, and a static reference in three stages.",
        [*REAL, *REAL_TWINS], [*SYNTH, *SYNTH_TWINS], MAIN_ARMS,
        protocol={"shadow_size": 10, "snapshot_eval": True}, reference=REFERENCE)
    out["e3_mechanism_v2"] = _campaign(
        "e3_mechanism_v2", "Review point 3: parameter change, renewal and continued selection, branched from one "
        "prefix, under the v2 protocol and seeds; parent-clone renewal (clone_after_prefix) holds the tuner's renewal "
        "and replacement rule and copies its parents' configurations, so that continued tuning minus it reads "
        "configuration perturbation alone.", REAL, SYNTH, E3_ARMS)
    out["full_v2_prefix"] = _campaign(
        "full_v2_prefix", "Review point 4: the real streams standardised with the first window's statistics, then "
        "held fixed, beside full_v2 (rolling) and its *_raw twins (none); with the main arms, the three mechanism "
        "branches of build_v2.FIXED_SCALER_BRANCH_ARMS, so that renewal is also read where a stored summary keeps its "
        "meaning. Parent-clone renewal is not run here: continued tuning minus it is read under the rolling scaler "
        "only. The contrasts, the prefix identity (with s and the fitted scaling) and the diversity reading are those "
        "of e3_mechanism_v2 (CONTRAST_CAMPAIGNS).", REAL, [], [*MAIN_ARMS, *FIXED_SCALER_BRANCH_ARMS],
        protocol={"stream_scaling": "none", "prefix_scaling": "standard"})
    out["signals_v2"] = _campaign(
        "signals_v2", "Review point 4: label-free selection criteria other than the silhouette, on the real streams; "
        "the criterion is chosen leaving one source block out.", REAL, [], list(C.SIGNAL_ARMS))
    mechanism = e8_mechanism_folds()
    from benchmark.datasets.synthetic.param_drift import E8_SAME_ID_SCENARIOS

    # the designs of e8_factorial's same-identity variants, which e3_mechanism_v2 runs, and the arms a variant (a
    # stream of the group that runs the base arms alone) and its design both run
    designs = [C._VARIANT_OF[f] for f in e8_folds() if f in E8_SAME_ID_SCENARIOS]
    both = [a for a in E8_BASE_ARMS if a in E3_ARMS]
    out["e8_factorial"] = _campaign(
        "e8_factorial", "Review point 8: the half-fraction factorial of drift type, mechanism, difficulty and "
        "timing, its stationary controls and the same-identity variants, ten realisations each. The default, "
        "online and frozen-prefix arms run on every stream; the mechanism branches also run on ten of them "
        "(build_v2.e8_mechanism_folds): the abrupt streams of the difficulties overlap and imbalance, each "
        "mechanism of change once early and once late, and the stationary controls of those two difficulties. "
        "Within a mechanism of change the early and the late stream also differ in difficulty (timing is aliased "
        "with the mechanism-by-difficulty interaction), as under the three other balanced pairs of difficulties; no "
        "reading of the branch contrasts per mechanism or per timing is declared: report --contrasts pools the ten "
        "streams per stream group (the eight drift streams; the two controls, whose two source blocks are too few "
        "for an interval) and over all ten, with no breakdown by mechanism or by timing. readings_v2 factors reads "
        "online minus frozen-prefix on every stream: by level of each factor over the 48 factorial streams, and "
        "stream by stream on the six stationary controls and the two same-identity variants, each variant on its own. "
        f"readings_v2 same-identity reads each variant beside its design ({' and '.join(designs)}), which "
        "e3_mechanism_v2 runs on the same realisations under the same protocol: run by run, on the arms a variant and "
        f"its design both run ({' and '.join(both)}). A variant and its design are the same points and differ in "
        "whether a cluster that persists across a change keeps its label; the reading's default metric is a mean of "
        "per-window ARIs, and a per-window ARI does not depend on how a window's classes are named, so two runs with "
        "the same predictions can differ only on the windows that contain a change: the reading cannot show that the "
        "labelling does not matter.",
        [], e8_folds(), [*E8_BASE_ARMS, *E8_BRANCH_ARMS],
        groups=[{"name": "other_streams_three_arms", "algos": ALGOS,
                 "folds": [f for f in e8_folds() if f not in mechanism], "tuner_seeds": SYNTH_SEEDS,
                 "arms": list(E8_BASE_ARMS)},
                {"name": "mechanism_streams_seven_arms", "algos": ALGOS, "folds": mechanism,
                 "tuner_seeds": SYNTH_SEEDS}])
    budget_arms = ["confstream", "frozen_prefix", "frozen_prefix_matched"]
    out["budgets_v2"] = _campaign(
        "budgets_v2", "Review point 10: quality against cost under the ensemble sizes of variants.EC_GRID; runall "
        f"overrides e_size, e_test and out_dir per budget. Every budget runs these {len(budget_arms)} arms; at "
        f"{' and '.join(KEPT_SET_BUDGETS)} (build_v2.KEPT_SET_BUDGETS) runall also overrides the arms, to run "
        f"{' and '.join(KEPT_SET_ARMS)} beside them, the small kept sets prefix tuning leaves at a small budget. The "
        f"protocol's own budget ({BASE_BUDGET}) is not run here: its jobs are e3_mechanism_v2's on all "
        f"{len(budget_arms) + len(KEPT_SET_ARMS)} arms, and the reading takes them from there on every arm a budget "
        "runs.", REAL, SYNTH, budget_arms)
    out["freeze_v2"] = _campaign(
        "freeze_v2", "Sensitivity of the frozen regime to its freeze point: the frozen arm at the windows of "
        "build_v2.FREEZE_POINTS, read beside e3_mechanism_v2's online arm and its frozen arm at the protocol's "
        "window 20. runall overrides freeze_after_window, the streams long enough (build_v2.freeze_folds) and "
        "out_dir per point; the protocol's freeze is not chosen from these runs.", REAL, SYNTH, ["frozen_prefix"])
    for tag, algo, pin in (("birch_global5", "BIRCH", "BIRCH.n_macro_clusters=5"),
                           ("birch_global20", "BIRCH", "BIRCH.n_macro_clusters=20"),
                           ("hpstream_init2000", "HPStreamStableLabels", "HPStreamStableLabels.n_samples_init=2000")):
        # BIRCH's global phase re-clusters on every prediction (about 0.25 s per observation, measured
        # 2026-11-12): an online arm of 20 such members cannot finish, so the comparison is on the default arm
        arms = ["default"] if algo == "BIRCH" else ["default", "confstream"]
        out[f"fidelity_v2_{tag}"] = _campaign(
            f"fidelity_v2_{tag}", f"Review point 9: {pin} beside the protocol's {algo} in full_v2.", REAL, [],
            arms, protocol={"pins": [pin]}, algos=[algo])
    lam = lam_folds()
    # what the rule gives on the real streams, whose lengths differ: n / h windows, the last one numbered n / h - 1
    real_rule = [C.lambda_for(STREAM_WINDOWS[f] + 1, PROTOCOL["half_life_frac"]) for f in REAL]
    # streams per pair of a mechanism of change and a difficulty (fd_<type>_<mechanism>_<difficulty>_<timing>), on
    # lam_v2's streams and on every factorial stream of e8_factorial's half fraction
    from benchmark.datasets.synthetic.param_drift import factorial_scenarios

    half = factorial_scenarios(fraction="half", controls=False)
    cross, cross_e8 = (Counter(tuple(f.split("_")[2:4]) for f in fs) for fs in (lam, half))
    counts = lambda c: " or ".join(str(n) for n in sorted(set(c.values())))  # noqa: E731
    out["lam_v2"] = _campaign(
        "lam_v2", f"Sensitivity to the value of the sampling schedule's lam, outside the declared families: the online "
        f"and frozen-prefix arms under a fixed lam of {LAM_FIXED} (confStream's published value, which needs no stream "
        f"length) in place of the protocol's rule, which gives {LAM_RULE} on these streams of "
        f"{PROTOCOL['n_samples'] // PROTOCOL['h']} windows (_common.lambda_for). Every generated stream has that "
        "length, so on these streams the rule is a constant too: the campaign measures how much a result depends on "
        f"the value of lam ({LAM_FIXED} against {LAM_RULE}) on streams of one length, and does not by itself show "
        "whether a schedule needs the stream's length, which varies only among the real streams (the rule gives from "
        f"{min(real_rule)} to {max(real_rule)} there), none of which it runs: lam_real_v2 runs the same two arms under "
        f"the same fixed lam on every real stream whose length moved the rule off {LAM_RULE}, its value at the cap "
        "(build_v2.lam_real_folds); read there, a difference does not by itself show that the schedule needs the "
        f"length. lam_v2 runs the {len(lam)} streams of "
        "e8_factorial's half fraction whose change comes late (build_v2.lam_folds), on e8_factorial's realisations "
        "and tuner seeds, so that every run has its twin in e8_factorial, with every algorithm but the implementation "
        "variants (_common.IMPL_VARIANTS), which its two readings would leave out of their means. readings_v2 "
        "variant --differs-in lam reads it beside e8_factorial, and readings_v2 factors reads online minus "
        "frozen-prefix by level of each factor, to be set beside the row timing = late of e8_factorial's (its step "
        "'factor effects'), the only row there that stands on the same streams: every other row there reads "
        "e8_factorial's early streams, with or without the late ones, and on these streams mechanism and difficulty "
        "are not crossed evenly "
        f"({counts(cross)} streams per pair of a mechanism of change and a difficulty, where e8_factorial's "
        f"{len(half)} factorial streams hold {counts(cross_e8)} of each pair), so a row of one level set beside "
        "e8_factorial's row of that level mixes the schedule with the streams. No step gives a paired interval for "
        "the change in gain between the two schedules. No prefix-identity check is made on lam_v2: that the "
        "frozen-prefix arm runs the online arm's run up to the freeze is certified on e3_mechanism_v2 and "
        "e8_factorial, under the protocol's rule (the steps 'e3 prefix identity' and 'e8 prefix identity').",
        [], lam, ["confstream", "frozen_prefix"],
        protocol={"lam": LAM_FIXED},
        algos=[a for a in ALGOS if a not in C.IMPL_VARIANTS])
    lam_real = lam_real_folds()
    rule = dict(zip(REAL, real_rule))
    # the windows of the tail, from tail_start on, whose mean (lag_ari_win_tail_mean) the variant reading compares
    tail_from = C.tail_start(PROTOCOL["freeze_after_window"])
    # each rule value to three significant digits (1/6 as 0.167), the ratios to the fixed value as they are
    listed = [f"{f} {rule[f]:.3g} ({STREAM_WINDOWS[f] + 1} windows, {STREAM_WINDOWS[f] - tail_from + 1} of them read "
              "after the freeze)" for f in lam_real]
    blocks = list(dict.fromkeys(C.source_block(f) for f in lam_real))
    n_insects = sum(C.source_block(f) == "insects" for f in lam_real)
    ratios = {f: rule[f] / LAM_FIXED for f in lam_real}
    farthest = max(ratios, key=ratios.get)
    out["lam_real_v2"] = _campaign(
        "lam_real_v2", "One fixed sampling schedule, not told the stream's length, beside the protocol's rule, which "
        "is told it, on every real stream whose length moved the rule off its value at the cap, outside the declared "
        f"families: the online and frozen-prefix arms under lam_v2's fixed lam of {LAM_FIXED} in place of the rule, "
        f"on the {len(lam_real)} real streams that end before the protocol's cap "
        f"({PROTOCOL['n_samples'] // PROTOCOL['h']} windows of {PROTOCOL['h']} observations), so that the rule's value "
        f"comes from the stream's own length and differs from the {LAM_RULE} it gives at the cap "
        "(build_v2.lam_real_folds; _common.lambda_for of the stream's windows; the windows read after the freeze are "
        f"those from window {tail_from} on, the tail whose mean the reading compares): " + ", ".join(listed[:-1])
        + " and " + listed[-1] + f". The other {len(REAL) - len(lam_real)} real streams reach the cap, so on them the "
        f"rule gives {LAM_RULE}, a value set by the cap alone, as on every generated stream: lam_v2 is its "
        "counterpart on generated streams, where every stream has that one length. A difference here can come from "
        f"the value of lam alone (the rule gives {min(ratios.values()):g} to {max(ratios.values()):g} times the fixed "
        f"value on these streams, the most on {farthest}, and {LAM_RULE / LAM_FIXED:g} times on lam_v2's) and does "
        "not by itself show that a schedule needs the length; no difference would show that, on these streams, one "
        "not told the length does as well. lam_real_v2 runs every algorithm but the implementation variants "
        "(_common.IMPL_VARIANTS), which its reading leaves out of its means by stream group, on e3_mechanism_v2's "
        "tuner seeds and under its protocol but lam, so that every run has its twin in e3_mechanism_v2, run there "
        "under the rule. readings_v2 variant --differs-in lam --strict reads it beside e3_mechanism_v2, pairing each "
        "run with its twin there: the run of the same algorithm, stream, arm, tuner seed and model seed. Its limits: "
        f"the {len(lam_real)} streams hold {len(blocks)} source blocks (every INSECTS variant is one block, "
        f"_common.source_block), {len(REAL_SEEDS)} tuner seeds each, and these two arms alone (no default arm and no "
        "mechanism branch); the table by stream group (groups.csv) averages a block's streams for each algorithm "
        f"first, so the {n_insects} INSECTS streams weigh together as one of the {len(blocks)} blocks, and "
        f"{farthest}, where the two schedules differ most, is read on its own only in the tables that keep the "
        "streams apart: cells.csv (per algorithm, stream and arm) and pairs.csv (per run); no step reads the "
        "online-minus-frozen gain under the fixed lam on these streams, nor gives a paired interval for its change "
        "between the two schedules (the reading compares each arm with its twin). No prefix-identity check is made on "
        "lam_real_v2: that the frozen-prefix arm runs the online arm's run up to the freeze is certified on "
        "e3_mechanism_v2 and e8_factorial, under the protocol's rule (the steps 'e3 prefix identity' and 'e8 prefix "
        "identity').",
        lam_real, [], ["confstream", "frozen_prefix"],
        protocol={"lam": LAM_FIXED},
        algos=[a for a in ALGOS if a not in C.IMPL_VARIANTS])
    inherit = inherit_folds()
    out["inherit_v2"] = _campaign(
        "inherit_v2", "Children that inherit their parent's model, as confStream makes them, beside children built "
        "anew, outside the declared families: the online and frozen-prefix arms with child_init inherit, under which "
        "a child of the evolutionary sampler is a copy of its parent's model, taken once the parent has learned the "
        "last window, with the child's parameters set on it by its algorithm's rule (benchmark.tuning.inherit), and "
        "is built anew and replayed on the last window, as under the protocol, where the rule refuses (a DenStream "
        "child whose n_samples_init is not ahead of the points its parent has buffered); the first generation and "
        "every renewal are built anew. Each run counts its "
        "children by path, with every fallback reason (births_by_init, inherit_reasons), and readings_v2 inheritance "
        "reports the share set in place per algorithm. The stored state is copied as it is: where River decays a "
        "weight lazily from a micro-cluster's last update, the time since that update is decayed under the child's "
        f"factor. inherit_v2 runs {', '.join(INHERIT_ALGOS)}, the algorithms the pilot found clean "
        "(docs/INHERIT_PILOT.md). CluStream has a rule but is not run: under River's CluStream a child inherits only "
        "when it keeps max_micro_clusters, which is fixed at construction, and the pilot set under 1% of CluStream's "
        "children in place (docs/INHERIT_PILOT.md). The others have no rule. It runs one real stream per source block "
        f"({', '.join(f for f in inherit if f in REAL)}) on e3_mechanism_v2's tuner seeds and the "
        f"{len(C.PARAM_DRIFT_FOLDS)} parameter-drift streams on its realisations, under e3_mechanism_v2's protocol "
        "but child_init, so that every run has its twin in e3_mechanism_v2. readings_v2 variant --differs-in "
        "child_init --gains --strict reads it beside e3_mechanism_v2: each arm beside its twin, and the online minus "
        "frozen-prefix gain under inheritance beside the same gain there, paired by algorithm, stream and seed. No "
        "prefix-identity check is made on inherit_v2.",
        [f for f in inherit if f in REAL], [f for f in inherit if f not in REAL], ["confstream", "frozen_prefix"],
        protocol={"child_init": INHERIT_CHILD_INIT}, algos=list(INHERIT_ALGOS))
    out["full_v2_repeat"] = _campaign(
        "full_v2_repeat", "Repeatability sample and pre-lock smoke: 12 jobs at the protocol's h, E and C on 30 000 "
        "observations, run twice by runall and compared by conf_pipeline.repeat.",
        ["covtype"], ["scale_drift"], ["default", "confstream"],
        # full_v2's protocol in every key but the cap (tests/test_v2_campaign_files.py checks it)
        protocol={"n_samples": 30000, "shadow_size": 10, "snapshot_eval": True},
        groups=[{"name": "sample", "algos": ["CluStream", "DBSTREAM", "STREAMKMeans"], "tuner_seeds": [101]}])
    # the two probes (PROBE_STEPS): each run once before the lock for a decision of the author's, never again.
    # The matched arm's sizes before the freeze on kdd99, whose windows 1-99 are scored (window 0 calibrates)
    e_m, c_m, _ = C.matched_sizes(STREAM_WINDOWS["kdd99"], PROTOCOL["freeze_after_window"], PROTOCOL["e_size"],
                                  PROTOCOL["e_test"])
    out["timeout_probe_v2"] = _campaign(
        "timeout_probe_v2", "The jobs operational.timeout_s is measured on, run once before the lock: every "
        "algorithm on kdd99 under full_v2's protocol, one tuner seed, on the arm that tunes throughout (confstream) "
        "and on frozen_prefix_matched, which evaluates as many models but builds before the freeze the largest "
        f"ensemble any arm builds ({e_m} members and {c_m} challengers over the {STREAM_WINDOWS['kdd99']} scored "
        f"windows, against the protocol's {PROTOCOL['e_size']} and {PROTOCOL['e_test']}); the only full-length run "
        "of that ensemble before the lock. e3_mechanism_v2 and budgets_v2 run frozen_prefix_matched without shadow "
        "members or snapshot readings: measured with them, its time is on the conservative side for a timeout. The "
        "timeout proposed is build_v2.TIMEOUT_FACTOR times its longest job, rounded up to an hour.",
        ["kdd99"], [], ["confstream", "frozen_prefix_matched"], protocol=dict(out["full_v2"]["protocol"]),
        groups=[{"name": "kdd99_one_tuner_seed", "algos": ALGOS, "tuner_seeds": [101]}])
    # it measures the jobs the timeout is set from, so it runs under a limit of its own, not under that timeout.
    # timeout_measured is closed for it by decision with a note that says so: the condition's own reason (the
    # timeout a projection) is false here. Its manifest's status then reads "eligible on the known measurement
    # issues"; a probe's status is not read for the paper
    out["timeout_probe_v2"]["operational"].update(timeout_s=TIMEOUT_PROBE_LIMIT_S, timeout_source=(
        "one week (build_v2.TIMEOUT_PROBE_LIMIT_S): this probe measures the jobs the other campaigns' timeout is set "
        "from, so it does not run under that timeout. Its own limit only stops a job that would not finish in a "
        "week, and a job it stops makes the proposed timeout a lower bound, as conf_pipeline.cost says."))
    out["timeout_probe_v2"]["closed_conditions"]["timeout_measured"] = {"by": "decision", "note": (
        "this campaign is the measurement the campaigns' timeout is set from: it runs under a limit of its own of one "
        f"week ({TIMEOUT_PROBE_LIMIT_S} s, build_v2.TIMEOUT_PROBE_LIMIT_S), not under the campaigns' timeout")}
    evaluation = f"{SYNTH_SEEDS[0] + C.DATA_SEED_OFFSET} to {SYNTH_SEEDS[-1] + C.DATA_SEED_OFFSET}"
    out["headroom_probe_v2"] = _campaign(
        "headroom_probe_v2", "The cells the thresholds of the headroom rule (headroom.gap, headroom.ceiling) are "
        "chosen on, run once before the lock: the generated streams of e3_mechanism_v2 and the ten streams on which "
        "e8_factorial runs the mechanism branches, two tuner seeds (two runs of the tuner on one realisation, so "
        "that the reading shows how far a cell's gap moves between runs), the two arms of the declared anchor, and "
        "every "
        "algorithm but the implementation variants (_common.IMPL_VARIANTS), which the contrast readings leave out "
        f"(analysis_support.run_table). All on data seed {C.SELECTION_DATA_SEED}, the realisation set aside for "
        "choosing (the sweep chooses the static reference of the generated streams on it too); the readings of the "
        f"evaluation realisations (data seeds {evaluation}) do not read it. Read by readings_declared headroom-probe.",
        [], [*SYNTH, *mechanism], list(DECLARED["headroom"]["anchor"]), protocol={"data_seed": C.SELECTION_DATA_SEED},
        groups=[{"name": "selection_realisation", "algos": [a for a in ALGOS if a not in C.IMPL_VARIANTS],
                 "tuner_seeds": [101, 102]}])
    if TIMEOUT_MEASUREMENT is not None:
        # the note that closes timeout_measured by evidence, made again now that the timeout probe is built, so that
        # it says what the probe runs when the measurement names the probe's dir (closed_conditions)
        closed = closed_conditions(out)["timeout_measured"]
        for c in out.values():
            if c["closed_conditions"]["timeout_measured"]["by"] == "evidence":
                c["closed_conditions"]["timeout_measured"] = dict(closed)
    return out


#: The preflight: every campaign in miniature, first, every job required ok. A campaign never retries a
#: failed job and refuses to resume after a code change, so a crash must be found before the long runs.
PREFLIGHT_PROTOCOL = {"n_samples": 3000, "h": 300, "e_size": 4, "e_test": 2, "freeze_after_window": 3}
#: The campaigns the preflight runs no miniature of: the repeat sample, itself a trial before the lock, and the
#: two probes, measurements made once at the protocol's size (``PROBE_STEPS``) that a miniature would not make.
NO_MINIATURE = ("full_v2_repeat", "timeout_probe_v2", "headroom_probe_v2")
#: The campaigns that run the mechanism branches, by the short name their steps carry: the plan reads their paired
#: contrasts (``report --contrasts``) and checks the prefix their branches share (``prefix_identity_step``), each once
#: on the miniature before the lock (``preflight <name> contrasts``, ``preflight <name> prefix identity``) and once on
#: the runs (``<name> contrasts``, ``<name> prefix identity``). full_v2's contrasts are read on its runs only.
#: full_v2_prefix joins them with the three branches it runs under the fixed scaler; its diversity reading
#: (``diversity_step``) runs with the other two.
CONTRAST_CAMPAIGNS = {"e3_mechanism_v2": "e3", "e8_factorial": "e8", "full_v2_prefix": "fixed-scaler"}
#: The tuner seeds of a preflight miniature: one, except for the campaigns of ``CONTRAST_CAMPAIGNS``, whose
#: contrast report splits the replicates of a cell into two halves (filter / read) under the declared
#: ``headroom.split``: with one seed there is nothing to read, so their miniatures run two. lam_v2's miniature runs
#: those of e8_factorial's and lam_real_v2's those of e3_mechanism_v2's, the miniatures each is read beside
#: (``preflight_override``).
PREFLIGHT_SEEDS = [101]
PREFLIGHT_SEEDS_SPLIT = [101, 102]
PREFLIGHT_FOLDS = ("covtype", "covtype_raw", "scale_drift", "scale_drift_std")
#: The mechanism miniature reads one stream more: the interval of the declared headroom reading redraws source
#: blocks and needs three of them (analysis_support.crossfit_groups), where the two streams above give two. The
#: budgets' miniature reads the same streams, so that the trial of the quality-cost reading pairs it with the
#: mechanism miniature on all three and computes the interval over two blocks of one stream group. e8_factorial's
#: miniature runs a same-identity variant whose design is one of them (``preflight_override``), so that the trial of
#: the reading of the variants beside their designs has pairs.
PREFLIGHT_FOLDS_E3 = (*PREFLIGHT_FOLDS, "k_drift")
#: full_v2_prefix's miniature: one real stream of each of three source blocks, for the interval over blocks of its
#: contrast report (the real streams alone are read there, so PREFLIGHT_FOLDS would leave one).
PREFLIGHT_FOLDS_FIXED_SCALER = ("covtype", "electricity", "rialto")
#: The ensemble budget of budgets_v2's miniature: smaller than the preflight protocol's, which e3_mechanism_v2's
#: miniature runs, so that the trial of the quality-cost reading reads a budget beside that miniature as its
#: reference.
PREFLIGHT_BUDGET = {"e_size": 2, "e_test": 1}

#: The reading of the static reference on blocks, on full_v2's miniature: its region is five windows long, so
#: the declared blocks of five would leave every stream out and the selection would never run. The preflight
#: reads blocks of one window from the miniature's own region start, as an exploratory reading (the declared
#: values are not the ones read; the check of a declared value is a unit test's matter).
PREFLIGHT_REFERENCE_ARGS = ["--exploratory", "--from-window",
                            str(C.tail_start(PREFLIGHT_PROTOCOL["freeze_after_window"])),
                            "--block-windows", "1", "--min-blocks", "2"]


def preflight_override(name: str, cfg: dict) -> dict:
    if name == "e8_factorial":
        # what its contrast report reads: two streams the mechanism branches run on and the stationary control of
        # the first one's difficulty, three source blocks, so that the interval over blocks is computed
        mechanism = e8_mechanism_folds()
        difficulty = mechanism[0].split("_")[3]          # fd_<type>_<mechanism>_<difficulty>_<timing>
        folds = [*mechanism[:2], f"fd_stationary_{difficulty}"]
    else:
        wanted = (PREFLIGHT_FOLDS_E3 if name in ("e3_mechanism_v2", "budgets_v2")
                  else PREFLIGHT_FOLDS_FIXED_SCALER if name == "full_v2_prefix" else PREFLIGHT_FOLDS)
        folds = [f for f in cfg["folds"] if f in wanted] or cfg["folds"][:2]
    algos = list(dict.fromkeys(a for g in cfg["groups"] for a in g["algos"]))
    over = {"name": f"preflight_{name}", "out_dir": f"{OUT}/_preflight/{name}", "folds": folds,
            "groups": [{"name": "preflight", "algos": algos,
                        "tuner_seeds": list(PREFLIGHT_SEEDS_SPLIT if name in CONTRAST_CAMPAIGNS else PREFLIGHT_SEEDS)}],
            "protocol": dict(PREFLIGHT_PROTOCOL),
            # each job of the two BIRCH miniatures (fidelity_v2_birch_global5, _global20) took about 750 s on
            # 2026-11-20, and a miniature requires every job ok: an hour leaves them almost five times that
            "operational": {"timeout_s": 3600, "workers": 16, "timeout_source": "preflight: a miniature"}}
    if name == "e8_factorial":
        # the campaign's layout in miniature, so that the trial reads it before the lock, its groups in the campaign's
        # order: the first stream of the group that runs arms of its own and the first same-identity variant of that
        # group whose design e3_mechanism_v2's miniature runs (so that the trial of the reading beside the designs
        # has pairs), with those arms, then the streams above with every arm, a group that adds arms to the run
        # manifest the first one wrote
        from benchmark.datasets.synthetic.param_drift import E8_SAME_ID_SCENARIOS

        own = next(g for g in cfg["groups"] if "arms" in g)
        designs = preflight_override("e3_mechanism_v2", campaigns()["e3_mechanism_v2"])["folds"]
        variant = next(f for f in own["folds"] if f in E8_SAME_ID_SCENARIOS and C._VARIANT_OF[f] in designs)
        group = {k: v for k, v in over["groups"][0].items() if k != "name"}
        over["folds"] = [*folds, own["folds"][0], variant]
        over["groups"] = [{"name": "preflight_own_arms", **group, "folds": [own["folds"][0], variant],
                           "arms": list(own["arms"])},
                          {"name": "preflight_every_arm", **group, "folds": folds}]
    if name == "lam_v2":
        # the twins of its runs in e8_factorial's miniature, so that the trial beside it has pairs: the streams of
        # this campaign that a group of that miniature runs under every arm of this one, on that group's tuner seeds
        e8 = campaigns()["e8_factorial"]
        e8_mini = preflight_override("e8_factorial", e8)
        twin = next(g for g in e8_mini["groups"] if set(cfg["arms"]) <= set(g.get("arms", e8["arms"]))
                    and set(g.get("folds", e8_mini["folds"])) & set(cfg["folds"]))
        over["folds"] = [f for f in twin.get("folds", e8_mini["folds"]) if f in cfg["folds"]]
        over["groups"][0]["tuner_seeds"] = list(twin["tuner_seeds"])
    if name == "lam_real_v2":
        # the twins of its runs in e3_mechanism_v2's miniature, so that the trial beside it has pairs: that miniature
        # runs none of this campaign's streams, so this one runs the real streams of that one, which runs every arm
        # of e3_mechanism_v2 on them, on that one's tuner seeds
        e3_mini = preflight_override("e3_mechanism_v2", campaigns()["e3_mechanism_v2"])
        over["folds"] = [f for f in e3_mini["folds"] if f in REAL]
        over["groups"][0]["tuner_seeds"] = list(e3_mini["groups"][0]["tuner_seeds"])
    if name == "inherit_v2":
        # the twins of its runs in e3_mechanism_v2's miniature, so that the trial beside it has pairs: the streams of
        # this campaign that miniature runs, on its tuner seeds (both arms run there)
        e3_mini = preflight_override("e3_mechanism_v2", campaigns()["e3_mechanism_v2"])
        over["folds"] = [f for f in e3_mini["folds"] if f in cfg["folds"]]
        over["groups"][0]["tuner_seeds"] = list(e3_mini["groups"][0]["tuner_seeds"])
    if name == "budgets_v2":
        # every arm a budget runs, the kept sets included, at a budget below the preflight protocol's
        over["arms"] = [*cfg["arms"], *KEPT_SET_ARMS]
        over["protocol"].update(PREFLIGHT_BUDGET)
    if "reference" in cfg:
        over["reference"] = {"n_points": 2}
    return over


def contrast_args(name: str, folds) -> list[str]:
    """The arguments of the paired contrasts (``report --contrasts``) of campaign ``name`` on a dir of the streams
    ``folds``: the declared rule (``CONTRAST_ARGS``) and, for e8_factorial, the restriction to the streams of
    ``e8_mechanism_folds`` among ``folds``. On those every arm ran, so the anchor contrast and the branch contrasts
    that decompose it stand on the same cells and one ceiling rule applies to every cell; the anchor on every stream
    of the campaign is ``readings_v2 factors``, by level of each factor on the factorial streams and stream by stream
    on the stationary controls and the same-identity variants. The run's step and the trial on the miniature both
    take their arguments from here, the trial with the mechanism streams its miniature holds."""
    if name != "e8_factorial":
        return list(CONTRAST_ARGS)
    return ["--folds", ",".join(f for f in e8_mechanism_folds() if f in folds), *CONTRAST_ARGS]


#: The campaigns that rerun part of another one with one setting changed, read beside it by ``readings_v2 variant``:
#: variant -> (base, the setting the two differ in, ``--differs-in``). Three rerun part of full_v2 with one
#: constructor value pinned (review point 9); lam_v2 reruns two arms of e8_factorial on its late streams under a
#: fixed lam, and lam_real_v2 the same two arms of e3_mechanism_v2 under the same lam on every real stream whose
#: length moved the rule off its value at the cap (``lam_real_folds``); inherit_v2 reruns the same two arms of
#: e3_mechanism_v2 with children that inherit their parent's model (``protocol.child_init``) on one real stream per
#: source block and the parameter-drift streams (``inherit_folds``). The run phase runs and reads them in this
#: order. The reader of a variant dir is run on the miniature of each, beside its base's, before the lock: two of them
#: hold only a fixed arm of a deterministic algorithm (a run without a seed), the other four online arms, and the
#: pairing keys of the two kinds differ.
VARIANT_CAMPAIGNS = {**dict.fromkeys(("fidelity_v2_birch_global5", "fidelity_v2_birch_global20",
                                      "fidelity_v2_hpstream_init2000"), ("full_v2", "pins")),
                     "lam_v2": ("e8_factorial", "lam"), "lam_real_v2": ("e3_mechanism_v2", "lam"),
                     "inherit_v2": ("e3_mechanism_v2", "child_init")}
#: The variant readings that also read the online minus frozen-prefix gain on each side (readings_v2 variant --gains).
VARIANT_GAINS: tuple[str, ...] = ("inherit_v2",)


def variant_args(variant: str, root: str = OUT) -> list[str]:
    """The arguments of ``readings_v2 variant`` on the dir of ``variant`` beside its base's (``VARIANT_CAMPAIGNS``),
    both under ``root``: the campaigns' own dirs, or their miniatures' (``{OUT}/_preflight``). The run's step and
    its trial on the miniatures both take their arguments from here."""
    base, setting = VARIANT_CAMPAIGNS[variant]
    return ["variant", "--base", f"{root}/{base}", "--variant", f"{root}/{variant}", "--differs-in", setting,
            *(["--gains"] if variant in VARIANT_GAINS else []), "--strict"]


def lam_factors_step(root: str = OUT) -> dict:
    """``readings_v2 factors`` on lam_v2's dir under ``root``: online minus frozen-prefix by level of each factor
    under the fixed lam, to be set beside the row timing = late of e8_factorial's (the step 'factor effects'), the
    only row there that stands on lam_v2's streams; no step gives a paired interval for the change in gain between
    the two schedules. On the campaign's dir (``OUT``), a reading of the run phase, not blocking; on its miniature's
    (``{OUT}/_preflight``), the trial of that reading before the lock, blocking, with the same arguments but the
    dir."""
    d, trial = f"{root}/lam_v2", root != OUT
    return {"name": f"{'preflight ' if trial else ''}lam_v2 factor effects", "module": "conf_pipeline.readings_v2",
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}


def inheritance_step(root: str = OUT) -> dict:
    """``readings_v2 inheritance`` on inherit_v2's dir under ``root``, beside e3_mechanism_v2's: the share of children
    set in place per algorithm, the fallback reasons, the error share and the time against fresh children. On the
    campaigns' dirs (``OUT``), a reading of the run phase, not blocking; on their miniatures' (``{OUT}/_preflight``),
    the trial of that reading before the lock, blocking, with the same arguments but the dirs."""
    d, base, trial = f"{root}/inherit_v2", f"{root}/e3_mechanism_v2", root != OUT
    return {"name": f"{'preflight ' if trial else ''}inherit_v2 inheritance", "module": "conf_pipeline.readings_v2",
            **({} if trial else {"blocking": False}), "args": ["inheritance", "--dir", d, "--base", base, "--strict"],
            "reads": [base, d]}


def same_identity_step(root: str = OUT) -> dict:
    """``readings_v2 same-identity`` on the dirs under ``root``: each same-identity variant of e8_factorial beside its
    design in e3_mechanism_v2, paired on algorithm, arm, seed and model seed, a sensitivity reading outside the
    declared families. On the campaigns' dirs (``OUT``), a reading of the run phase, not blocking; on their
    miniatures' (``{OUT}/_preflight``), the trial of that reading before the lock, blocking, with the same arguments
    but the dirs."""
    variants, designs, trial = f"{root}/e8_factorial", f"{root}/e3_mechanism_v2", root != OUT
    return {"name": f"{'preflight ' if trial else ''}same-identity variants beside e3_mechanism_v2",
            "module": "conf_pipeline.readings_v2", **({} if trial else {"blocking": False}),
            "args": ["same-identity", "--variants", variants, "--designs", designs, "--strict"],
            "reads": [designs, variants]}


def prefix_identity_step(name: str, root: str = OUT) -> dict:
    """``followup prefix-identity --strict`` on the dir under ``root`` of campaign ``name``, one of
    ``CONTRAST_CAMPAIGNS`` (those that run the mechanism branches): whether every branch ran the online arm's run up
    to the freeze window, which the contrasts through the branch arms rest on, and exit 1 unless every pair of branches
    is certified so by the prediction hashes, the incumbents and the logged readings. On the campaign's dir
    (``OUT``), a reading of the run phase, not blocking; on its miniature's (``{OUT}/_preflight``), the trial of
    that reading before the lock, blocking, with the same arguments but the dir."""
    d, trial = f"{root}/{name}", root != OUT
    return {"name": f"{'preflight ' if trial else ''}{CONTRAST_CAMPAIGNS[name]} prefix identity",
            "module": "conf_pipeline.followup", **({} if trial else {"blocking": False}),
            "args": ["prefix-identity", "--out-dir", d, "--strict"], "reads": [d]}


def diversity_step(name: str, root: str = OUT) -> dict:
    """``readings_v2 diversity --strict`` on the dir under ``root`` of campaign ``name``, one of ``CONTRAST_CAMPAIGNS``:
    the configurations each procedure holds and admits after the freeze, from the member logs; exit 1 when no ok run
    has a member log. On the campaign's dir (``OUT``) a reading of the run phase, not blocking; on its miniature's
    (``{OUT}/_preflight``) the trial of that reading before the lock, blocking, with the same arguments but the dir."""
    d, trial = f"{root}/{name}", root != OUT
    return {"name": f"{'preflight ' if trial else ''}{CONTRAST_CAMPAIGNS[name]} diversity",
            "module": "conf_pipeline.readings_v2", **({} if trial else {"blocking": False}),
            "args": ["diversity", "--out-dir", d, "--strict"], "reads": [d]}


def factor_effects_step(root: str = OUT) -> dict:
    """``readings_v2 factors`` on e8_factorial's dir under ``root``: online minus frozen-prefix by level of each factor
    over the factorial streams, and stream by stream on the stationary controls and the same-identity variants. On the
    campaign's dir (``OUT``), a reading of the run phase, not blocking; on its miniature's (``{OUT}/_preflight``), the
    trial of that reading before the lock, blocking, with the same arguments but the dir."""
    d, trial = f"{root}/e8_factorial", root != OUT
    return {"name": f"{'preflight ' if trial else ''}factor effects", "module": "conf_pipeline.readings_v2",
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}


def budget_name(protocol: dict) -> str:
    """The name of the ensemble budget a protocol runs, as variants.EC_GRID names its budgets: ec<E>_<C>."""
    return f"ec{protocol['e_size']}_{protocol['e_test']}"


def quality_cost_step(root: str = OUT) -> dict:
    """``readings_v2 budgets --strict`` on the dirs under ``root``: tail ARI against hours under each budget, and
    every (budget, arm) against the online arm of the reference budget with the declared absolute equivalence margin
    (the one ``EQUIVALENCE_ARGS`` hands followup equivalence); the tables are written, then the command exits 1 when
    ``quality_cost`` or ``against_protocol`` has no rows. On the campaigns' dirs (``OUT``) the budgets of
    variants.EC_GRID, the protocol's own (``BASE_BUDGET``, the reference) read from e3_mechanism_v2's dir, a reading of
    the run phase, not blocking; on the miniatures' (``{OUT}/_preflight``), the trial of that reading before the lock,
    blocking: e3_mechanism_v2's miniature, the reference, and budgets_v2's, each named after its budget
    (``budget_name``) under the miniatures' protocol. The tables go to the reference's dir."""
    trial = root != OUT
    if trial:
        camps = campaigns()
        mini = {n: preflight_override(n, camps[n]) for n in ("e3_mechanism_v2", "budgets_v2")}
        named = lambda n: budget_name({**camps[n]["protocol"], **mini[n]["protocol"]})  # noqa: E731
        dirs, reference = {named(n): f"{root}/{n}" for n in mini}, named("e3_mechanism_v2")
    else:
        dirs, reference = {tag: budget_dir(tag) for tag in V.EC_GRID}, BASE_BUDGET
    return {"name": f"{'preflight ' if trial else ''}quality against cost", "module": "conf_pipeline.readings_v2",
            **({} if trial else {"blocking": False}),
            "args": ["budgets", "--dirs", *[f"{k}={d}" for k, d in dirs.items()], "--out", dirs[reference],
                     "--reference", reference, "--margin", str(DECLARED["equivalence"]["absolute"]), "--strict"],
            "reads": list(dirs.values())}


def own_budget_step(tag: str | None = None, root: str = OUT) -> dict:
    """``readings_v2 budgets --strict`` on the dir of one small budget alone, that budget its own reference: every arm
    the budget ran, its two kept sets (``KEPT_SET_ARMS``) among them, against continued tuning at the same budget,
    with the declared absolute equivalence margin. ``quality_cost_step`` sets the same kept sets against continued
    tuning at the protocol's own budget; the two readings answer different questions (what a small kept set loses
    to the tuner the protocol runs, and what it loses to the tuner of its own size), both are run, and neither is
    chosen here. The tables go to the budget's own dir, apart from those of ``quality_cost_step`` (the reference's
    dir, e3_mechanism_v2's). On the campaigns' dirs (``OUT``), ``tag`` one of ``KEPT_SET_BUDGETS``: a reading of the
    run phase, not blocking. On the miniatures' (``{OUT}/_preflight``, whatever ``tag``), the trial of that reading
    before the lock, blocking: budgets_v2's miniature alone, which runs the kept sets, named after its budget
    (``budget_name``) under the miniatures' protocol."""
    trial = root != OUT
    if trial:
        camps = campaigns()
        mini = preflight_override("budgets_v2", camps["budgets_v2"])
        tag, d = budget_name({**camps["budgets_v2"]["protocol"], **mini["protocol"]}), f"{root}/budgets_v2"
    else:
        if tag not in KEPT_SET_BUDGETS:
            raise ValueError(f"{tag!r} is not a budget that runs the kept sets ({', '.join(KEPT_SET_BUDGETS)})")
        d = budget_dir(tag)
    return {"name": "preflight kept sets at their own budget" if trial else f"kept sets at their own budget {tag}",
            "module": "conf_pipeline.readings_v2", **({} if trial else {"blocking": False}),
            "args": ["budgets", "--dirs", f"{tag}={d}", "--out", d, "--reference", tag,
                     "--margin", str(DECLARED["equivalence"]["absolute"]), "--strict"],
            "reads": [d]}


#: The campaigns a declared family names, in the order of the declaration: each gets the declared reading once
#: on its miniature (preflight) and once on its runs.
FAMILY_CAMPAIGNS = tuple(dict.fromkeys(fam["campaign"] for fam in DECLARED["families"]))
#: A step whose name starts with one of these belongs to the phase run before the code is locked (runall.PRELOCK):
#: the checks of the campaign files and of the real streams, the preflight, the reference of the sources, the
#: repeat sample and its check.
PRELOCK_STEPS = ("precheck ", "preflight ", "label reach", "repeat ")
#: A step whose name starts with one of these belongs to the phase of the measurements made once, before the lock,
#: for a decision of the author's, and never made again (runall.PROBE): the timeout probe and the headroom probe.
PROBE_STEPS = ("timeout probe ", "headroom probe ")


def primary_preflight_name(campaign: str) -> str:
    """The name of the preflight step of the declared reading on ``campaign``'s miniature: the plain name while
    the families name one campaign, the campaign's name added when they name several (a step's name is its own)."""
    return ("preflight primary contrasts" if len(FAMILY_CAMPAIGNS) == 1
            else f"preflight primary contrasts ({campaign})")


def plan() -> dict:
    cfg = lambda n: f"conf_pipeline/campaigns/{n}.json"  # noqa: E731
    state = f"{OUT}/_runall/v2_all"
    # every command step names the out dirs it reads (``reads``): the dirs of the campaign stages whose results it
    # opens, none for a command that reads no campaign's results
    steps = [
        # blocking, first: a decision edited here and not regenerated would otherwise run, consistently, under the
        # campaign files of the previous one. Run at every execution (always), whatever --phase and --only select:
        # it compares the files every other step is built from with what this module writes, and a hand edit of a
        # file, or an edit of this module not followed by a regeneration, can make them differ at any time; once
        # TIMEOUT_MEASUREMENT is filled in it also reads the manifest and the run rows of the dir the measurement
        # names (measurement_problems), and once DECLARED lists no placeholder it stops while TIMEOUT_MEASUREMENT is
        # None (every campaign but the timeout probe would record timeout_measured as open). It takes about a second,
        # nearly all of it importing the framework (once TIMEOUT_MEASUREMENT is filled in, also the modules that plan
        # the timeout probe's jobs and read the measured dir): little beside any step it precedes, so it runs at every
        # execution. Not the data check: it reads about a million observations
        {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2", "args": ["--check"],
         "reads": [], "always": True},
        # blocking: every real stream loads as a run loads it and reaches the last window STREAM_WINDOWS states
        # (which decides the streams of a freeze point and how the readings count windows); the digests are kept
        # in the plan's state dir, where the release compares them with those the runs record
        {"name": "precheck data of the real streams", "module": "conf_pipeline.data_check",
         "args": ["--folds", ",".join(REAL), "--n-samples", str(PROTOCOL["n_samples"]), "--h", str(PROTOCOL["h"]),
                  "--expect", ",".join(f"{f}={STREAM_WINDOWS[f]}" for f in REAL),
                  "--out", f"{state}/data_check.json"], "reads": []},
    ]
    for name, c in campaigns().items():
        if name in NO_MINIATURE:
            continue
        for stage in (("runs", "sweep", "oracle") if "reference" in c else ("runs",)):
            steps.append({"name": f"preflight {name} {stage}", "campaign": cfg(name), "stage": stage,
                          "config_name": f"preflight_{name}", "override": preflight_override(name, c),
                          "require_ok": True})
        if name == "full_v2":
            # blocking: the two other readings checked against the declared file run once on full_v2's miniature,
            # with the very arguments of their real steps, so that a crash or a refusal is found before the lock
            mini = f"{OUT}/_preflight/full_v2"
            steps += [{"name": "preflight equivalence", "module": "conf_pipeline.followup",
                       "args": ["equivalence", "--out-dir", mini, *EQUIVALENCE_ARGS], "reads": [mini]},
                      {"name": "preflight held-out choice", "module": "conf_pipeline.selection",
                       "args": ["--out-dir", mini, *HELDOUT_CHOICE_ARGS], "reads": [mini]},
                      # the sweep and its windows exist by now: the three stages of the miniature ran above
                      {"name": "preflight static reference on blocks", "module": "conf_pipeline.readings_declared",
                       "args": ["reference", "--out-dir", mini, *PREFLIGHT_REFERENCE_ARGS], "reads": [mini]},
                      # the same reading as the real step runs it: the check against the declared file and
                      # the declared values. The declared region starts after the miniature's last window, so
                      # the blocked constructions have no cell here: the step answers for the declared path alone
                      {"name": "preflight static reference (declared path)", "module": "conf_pipeline.readings_declared",
                       "args": ["reference", "--out-dir", mini], "reads": [mini]},
                      # the two readings of the main run, with the arguments of their real steps: the miniature
                      # runs full_v2's protocol, whose snapshot readings and member and lifecycle logs they read
                      {"name": "preflight challenger timing audit", "module": "conf_pipeline.followup",
                       "args": ["post-freeze", "--out-dir", mini, "--workers", "{workers}", "--strict"],
                       "reads": [mini]},
                      {"name": "preflight partition identity", "module": "conf_pipeline.identity_audit",
                       "args": ["--read-run", mini], "reads": [mini]}]
        if name in VARIANT_CAMPAIGNS:
            # blocking: the reader of a variant dir runs once on each miniature beside its base's (made above)
            pre, base = f"{OUT}/_preflight", VARIANT_CAMPAIGNS[name][0]
            steps.append({"name": f"preflight {name} beside {base}", "module": "conf_pipeline.readings_v2",
                          "args": variant_args(name, pre), "reads": [f"{pre}/{base}", f"{pre}/{name}"]})
        if name == "lam_v2":
            # blocking: the factors reading on a miniature of late streams alone, as the run phase reads lam_v2
            steps.append(lam_factors_step(f"{OUT}/_preflight"))
        if name == "inherit_v2":
            # blocking: the inheritance reading on this miniature beside e3_mechanism_v2's (made above)
            steps.append(inheritance_step(f"{OUT}/_preflight"))
        if name == "budgets_v2":
            # blocking: the quality-cost reading on this miniature beside e3_mechanism_v2's (made above), the reference
            steps.append(quality_cost_step(f"{OUT}/_preflight"))
            # blocking: the same reading on this miniature alone, its own budget the reference (the kept sets
            # against continued tuning at their own budget)
            steps.append(own_budget_step(root=f"{OUT}/_preflight"))
        if name in FAMILY_CAMPAIGNS:
            # blocking: the declared reading runs once on the miniature of every campaign a declared family names,
            # before the lock, so that a crash of it is found now; the miniature's dir is named after its
            # campaign, which is how the reading matches the family (readings_declared.families_of)
            steps.append({"name": primary_preflight_name(name), "module": "conf_pipeline.readings_declared",
                          "args": ["primary", "--out-dir", f"{OUT}/_preflight/{name}"],
                          "reads": [f"{OUT}/_preflight/{name}"]})
        if name in CONTRAST_CAMPAIGNS:
            # blocking: the contrast report checks the headroom rule against the declared file and runs it once on
            # the miniature, which has two tuner seeds so that the split reads a filtering half and a reading half
            # (half_windows, the two directions of the declared split, each aggregated apart, and their mean)
            steps.append({"name": f"preflight {CONTRAST_CAMPAIGNS[name]} contrasts", "module": "conf_pipeline.report",
                          "args": ["--out-dir", f"{OUT}/_preflight/{name}",
                                   *contrast_args(name, preflight_override(name, c)["folds"])],
                          "reads": [f"{OUT}/_preflight/{name}"]})
        if name == "e8_factorial":
            # blocking: the same-identity variant of this miniature beside its design in e3_mechanism_v2's (made above)
            steps.append(same_identity_step(f"{OUT}/_preflight"))
            # blocking: the factors reading of the run phase on this miniature
            steps.append(factor_effects_step(f"{OUT}/_preflight"))
        if name in CONTRAST_CAMPAIGNS:
            # blocking: the check of the prefix the branches share, under --strict, as the run phase reads the dir
            steps.append(prefix_identity_step(name, f"{OUT}/_preflight"))
            # blocking: the diversity reading of the run phase on this miniature
            steps.append(diversity_step(name, f"{OUT}/_preflight"))
    # blocking, before the lock: the k-means reference of every real stream under the protocol's h, cap and
    # scaling, written where robustness and the declared reading of the sources look. The file is not a
    # campaign result (campaign.guard_out_dir does not count it), so full_v2's campaign still starts in this dir.
    steps += [
        {"name": "label reach of the real streams", "module": "conf_pipeline.label_reach",
         "args": ["--folds", ",".join(REAL), "--h", str(PROTOCOL["h"]), "--n-samples", str(PROTOCOL["n_samples"]),
                  "--stream-scaling", PROTOCOL["stream_scaling"],
                  *(["--scaling-window", str(PROTOCOL["scaling_window"])] if PROTOCOL["scaling_window"] is not None
                    else []),
                  "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--fresh-on-code-change"],
         # it reads the streams, and in full_v2's dir only the file it writes there: no campaign's results
         "reads": []},
        # blocking, before the lock: the table informative_source.min_ari is decided from, read on the real
        # streams themselves; exploratory because no campaign has made the dir yet
        {"name": "label reach by source block (pre-lock)", "module": "conf_pipeline.readings_declared",
         "args": ["sources", "--out-dir", f"{OUT}/full_v2", "--exploratory"], "reads": [f"{OUT}/full_v2"]},
    ]
    for side in ("a", "b"):
        steps.append({"name": f"repeat sample {side}", "campaign": cfg("full_v2_repeat"), "stage": "runs",
                      "config_name": f"full_v2_repeat_{side}", "override": {"out_dir": f"{OUT}/full_v2_repeat_{side}"}})
    steps.append({"name": "repeat check", "module": "conf_pipeline.repeat",
                  "args": ["--a", f"{OUT}/full_v2_repeat_a", "--b", f"{OUT}/full_v2_repeat_b", "--strict",
                           "--require-members"],
                  "reads": [f"{OUT}/full_v2_repeat_a", f"{OUT}/full_v2_repeat_b"]})
    # phase probe, run once with --phase probe; neither reading blocks: each informs a value and decides nothing.
    # The author sets OPERATIONAL["timeout_s"] and TIMEOUT_MEASUREMENT from what the first one prints
    probe = f"{OUT}/timeout_probe_v2"
    steps += [
        {"name": "timeout probe runs", "campaign": cfg("timeout_probe_v2"), "stage": "runs"},
        # --timeout: the jobs projected past the timeout the other campaigns run under. Without it the reading takes
        # the probe's own limit of a week from its config and lists no job by construction: a job past that limit
        # is stopped, and a job that did not finish is no measurement
        {"name": "timeout probe reading", "module": "conf_pipeline.cost", "blocking": False,
         "args": ["--from", probe, "--campaign", cfg("timeout_probe_v2"), "--stat", "max",
                  "--timeout", str(OPERATIONAL["timeout_s"]),
                  "--propose-timeout", str(TIMEOUT_FACTOR), "--out", f"{probe}/report/cost.csv"],
         "reads": [probe]},
        {"name": "headroom probe runs", "campaign": cfg("headroom_probe_v2"), "stage": "runs"},
        # --exploratory: the probe is made under the declared file as it stands before the author decides the two
        # thresholds, so after the decision its dir no longer names the file on disk, and the release's rebuild.sh
        # reruns every reading of the plan. The reading still takes the anchor, the metric and the declared pair
        # from the file on disk, and says under which file the dir was made
        {"name": "headroom probe reading", "module": "conf_pipeline.readings_declared", "blocking": False,
         "args": ["headroom-probe", "--out-dir", f"{OUT}/headroom_probe_v2", "--exploratory"],
         "reads": [f"{OUT}/headroom_probe_v2"]},
    ]
    # phase run: each campaign's stages, then the readings they complete. A command step stands right after the
    # last campaign stage it reads (``reads``), so that a run cut short still leaves the tables of every campaign
    # that finished; the campaigns the paper rests on most run first (full_v2, the mechanism campaign, the
    # factorial, the freeze points), then the campaigns read beside full_v2, e8_factorial or e3_mechanism_v2 (the
    # scalings, the criteria, the fidelity variants, the fixed lam on generated and on real streams), and the budgets
    # last. The readings of a campaign close with those the declared analysis names on it (``declared_readings``). No
    # reading but the timing audit blocks; each can be rerun
    full, e3 = f"{OUT}/full_v2", f"{OUT}/e3_mechanism_v2"

    def declared_readings(name: str) -> list[dict]:
        """The readings of campaign ``name``'s dir that the declared analysis names: the primary contrasts declared
        before the runs when a family names the campaign (``FAMILY_CAMPAIGNS``), the paired contrasts when it runs
        the mechanism branches (``CONTRAST_CAMPAIGNS``)."""
        d, out = f"{OUT}/{name}", []
        if name in FAMILY_CAMPAIGNS:
            out.append({"name": f"primary contrasts ({name})", "module": "conf_pipeline.readings_declared",
                        "blocking": False, "args": ["primary", "--out-dir", d], "reads": [d]})
        if name in CONTRAST_CAMPAIGNS:
            out.append({"name": f"{CONTRAST_CAMPAIGNS[name]} contrasts", "module": "conf_pipeline.report",
                        "blocking": False, "args": ["--out-dir", d, *contrast_args(name, campaigns()[name]["folds"])],
                        "reads": [d]})
        return out

    steps.append({"name": "full_v2 runs", "campaign": cfg("full_v2"), "stage": "runs"})
    # blocking: a challenger scored on a window it had learned would void every later stage (spec 12.1); tried on
    # full_v2's miniature before the lock (preflight challenger timing audit)
    steps.append({"name": "challenger timing audit", "module": "conf_pipeline.followup",
                  "args": ["post-freeze", "--out-dir", full, "--workers", "{workers}", "--strict"], "reads": [full]})
    # not blocking: the reading has no pass criterion (it writes descriptive tables), so blocking it would only ever
    # catch a crash, and a crash is looked for before the lock by its blocking trial on the miniature (preflight
    # partition identity). A crash of this step is recorded, does not stop the plan, and the step can be run again
    steps.append({"name": "partition identity on the run", "module": "conf_pipeline.identity_audit",
                  "blocking": False,
                  "args": ["--read-run", full], "reads": [full]})
    steps.append({"name": "full_v2 sweep", "campaign": cfg("full_v2"), "stage": "sweep"})
    steps.append({"name": "full_v2 oracle", "campaign": cfg("full_v2"), "stage": "oracle"})
    # readings of the finished runs that the framework already has
    for sub, extra in (("survivors", []), ("lagged-validity", []), ("equivalence", EQUIVALENCE_ARGS)):
        steps.append({"name": f"full_v2 {sub}", "module": "conf_pipeline.followup", "blocking": False,
                      "args": [sub, "--out-dir", full, *extra], "reads": [full]})
    # E8's recovery after drift (needs the static reference: the drift streams of full_v2 have one)
    steps.append({"name": "full_v2 recovery", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["recovery", "--out-dir", full], "reads": [full]})
    # which real source blocks the declared rule calls informative, read under the declared file
    steps.append({"name": "informative sources", "module": "conf_pipeline.readings_declared", "blocking": False,
                  "args": ["sources", "--out-dir", full], "reads": [full]})
    # the static reference of the real streams picked on every other block of windows and read on the rest
    steps.append({"name": "static reference on blocks", "module": "conf_pipeline.readings_declared",
                  "blocking": False, "args": ["reference", "--out-dir", full], "reads": [full]})
    # the readings written for the review's open points (conf_pipeline.readings_v2): this one, and below each other
    # one after the last campaign it reads
    steps.append({"name": "replay on common windows", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["replay", "--out-dir", full], "reads": [full]})
    # the reports the paper's tables and figures are read from
    for name, module, args in (
            ("full_v2 report", "conf_pipeline.report", ["--out-dir", full]),
            ("full_v2 contrasts", "conf_pipeline.report", ["--out-dir", full, *CONTRAST_ARGS]),
            ("full_v2 scaling sensitivity", "conf_pipeline.report", ["--out-dir", full, "--scaling-sensitivity"]),
            ("full_v2 analysis", "conf_pipeline.analyze", ["--out-dir", full, *LEVEL_ARGS]),
            ("full_v2 robustness", "conf_pipeline.robustness", ["--out-dir", full]),
            ("full_v2 selection", "conf_pipeline.selection", ["--out-dir", full]),
            ("full_v2 held-out choice", "conf_pipeline.selection", ["--out-dir", full, *HELDOUT_CHOICE_ARGS]),
            ("full_v2 figure data", "conf_pipeline.followup", ["figure", "--out-dir", full])):
        steps.append({"name": name, "module": module, "blocking": False, "args": args, "reads": [full]})
    steps += declared_readings("full_v2")
    steps.append({"name": "e3_mechanism_v2 runs", "campaign": cfg("e3_mechanism_v2"), "stage": "runs"})
    # E3's check that the branches share the online arm's prefix, here and after e8_factorial's runs: under --strict a
    # pair not certified by the prediction hashes, the incumbents and the logged readings, or a dir with no pair,
    # exits 1. Not blocking: the failure is printed
    # [fail] and named in the last line of the execution, and the release, which waits for every step before it,
    # waits for it
    steps.append(prefix_identity_step("e3_mechanism_v2"))
    steps += declared_readings("e3_mechanism_v2")
    steps.append(diversity_step("e3_mechanism_v2"))
    steps.append({"name": "e8_factorial runs", "campaign": cfg("e8_factorial"), "stage": "runs"})
    steps.append(prefix_identity_step("e8_factorial"))
    steps.append(factor_effects_step())
    # each same-identity variant beside its design, which e3_mechanism_v2 ran above on the same realisations
    steps.append(same_identity_step())
    steps += declared_readings("e8_factorial")
    steps.append(diversity_step("e8_factorial"))
    for k in FREEZE_POINTS:
        folds = freeze_folds(k)
        steps.append({"name": f"freeze_v2 k{k}", "campaign": cfg("freeze_v2"), "stage": "runs",
                      "config_name": f"freeze_v2_k{k}",
                      "override": {"name": f"freeze_v2_k{k}", "out_dir": freeze_dir(k), "folds": folds,
                                   "groups": _groups([f for f in REAL if f in folds], [f for f in SYNTH if f in folds]),
                                   "protocol": {"freeze_after_window": k}}})
    # every freeze point beside e3_mechanism_v2's online arm; the protocol's window 20 is e3's own frozen arm
    steps.append({"name": "freeze points", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["freeze", "--online", e3, "--dirs",
                           *[f"{k}={freeze_dir(k)}" for k in sorted([*FREEZE_POINTS, C.FREEZE_AFTER_WINDOW])],
                           "--out", e3],
                  "reads": [e3, *(freeze_dir(k) for k in FREEZE_POINTS)]})
    # the campaigns read beside another one: the scalings and the criteria of review point 4 beside full_v2, then
    # each variant beside its base (VARIANT_CAMPAIGNS: the same algorithm, stream, arm and seeds), lam_v2's factor
    # effects (set beside the row timing = late of e8_factorial's) after its reading beside e8_factorial
    for name, reading, base, args in (
            ("full_v2_prefix", "three scalings", full,
             ["scaling", "--rolling", full, "--prefix", f"{OUT}/full_v2_prefix"]),
            ("signals_v2", "criterion choice", full,
             ["criterion", "--silhouette", full, "--signals", f"{OUT}/signals_v2"]),
            *((v, f"{v} beside {b}", f"{OUT}/{b}", variant_args(v)) for v, (b, _) in VARIANT_CAMPAIGNS.items())):
        steps.append({"name": f"{name} runs", "campaign": cfg(name), "stage": "runs"})
        if name in CONTRAST_CAMPAIGNS:
            # full_v2_prefix: the branches must share their prefix, s and fitted scaling before any contrast is read
            steps.append(prefix_identity_step(name))
        steps.append({"name": reading, "module": "conf_pipeline.readings_v2", "blocking": False, "args": args,
                      "reads": [base, f"{OUT}/{name}"]})
        steps += declared_readings(name)
        if name in CONTRAST_CAMPAIGNS:
            steps.append(diversity_step(name))
        if name == "lam_v2":
            steps.append(lam_factors_step())
        if name == "inherit_v2":
            steps.append(inheritance_step())
    for tag in RUN_BUDGETS:
        over = {"name": f"budgets_v2_{tag}", "out_dir": f"{OUT}/budgets_v2_{tag}", "protocol": dict(V.EC_GRID[tag])}
        if tag in KEPT_SET_BUDGETS:
            # the campaign's arms and the kept sets: runall.merge replaces a list
            over["arms"] = [*campaigns()["budgets_v2"]["arms"], *KEPT_SET_ARMS]
        steps.append({"name": f"budgets_v2 {tag}", "campaign": cfg("budgets_v2"), "stage": "runs",
                      "config_name": f"budgets_v2_{tag}", "override": over})
        if tag in KEPT_SET_BUDGETS:
            # the kept sets against continued tuning at this very budget, read as soon as the budget has run
            steps.append(own_budget_step(tag))
    # the protocol's own budget is read from e3's dir (BASE_BUDGET): among its rows, the kept sets of the small
    # budgets against continued tuning at the protocol's budget
    steps.append(quality_cost_step())
    # last: the immutable release of every out dir above (refused on a tree with uncommitted changes). It copies the
    # dir of every campaign stage of the plan, of the three phases (release.plan_out_dirs), so it reads them all,
    # each once: a miniature made again makes it read again, as a campaign of the run phase made again does. A
    # release is written once, into a dir with no content: one that must be read again is refused until
    # conf_pipeline/out/release_v2 is moved aside, with release_v2.MANIFEST.sha256 beside it renamed to match (a
    # refused release leaves that file as it is; one that succeeds writes its own there, and --verify of the old
    # bundle looks for <bundle>.MANIFEST.sha256). The author is told by the [reread] line of the release followed
    # by its [fail] line, and by the last line of the execution, which names it. It also bundles the reports the
    # readings write, which its reads do not answer for: it waits for every step before it (waits_for_all). While
    # one of them is not done (a reading that failed, a probe not run, a stale prelock step under --phase run) or
    # did not pass (a miniature with a failed job under --phase run), the plain command and --phase print [wait]
    # instead of running it and name it in the last line. --only release runs it anyway, after a line that says how
    # many steps before it are not done or did not pass, and writes no marker: the release stays not done, so a later
    # plain command tries it again once those steps are done and pass, and that release is refused while release_v2
    # has content ([fail] release) until the bundle made by --only is moved aside as above
    configs = campaigns()
    stage_dirs = [(s.get("override") or {}).get("out_dir", configs[Path(s["campaign"]).stem]["out_dir"])
                  for s in steps if "campaign" in s]
    steps.append({"name": "release", "module": "conf_pipeline.release", "blocking": False,
                  "args": ["--plan", "conf_pipeline/campaigns/v2_all.json", "--into", f"{OUT}/release_v2"],
                  "reads": list(dict.fromkeys(stage_dirs)), "waits_for_all": True})
    for step in steps:
        step["phase"] = ("prelock" if step["name"].startswith(PRELOCK_STEPS)
                         else "probe" if step["name"].startswith(PROBE_STEPS) else "run")
    return {"name": "v2_all", "state_dir": state,
            "declared": f"conf_pipeline/campaigns/{DECLARED_FILE}", "steps": steps}


def measurement_problems() -> list[str]:
    """What ``--check`` finds wrong with a filled ``TIMEOUT_MEASUREMENT``, read off the dir it names (``from``,
    relative to ``ROOT``): the dir or its campaign manifest missing; a key of the protocol the manifest records
    (``protocol``, what ``campaign.check_resume`` compares on a resume) that differs from full_v2's protocol as
    generated now; a longest measured ok job (``cost.longest_measured``) other than ``longest_s``. None while the
    measurement is not filled in. ``closed_conditions`` and the generator's normal run do not read the dir."""
    m = TIMEOUT_MEASUREMENT
    if m is None:
        return []
    from conf_pipeline import cost
    from conf_pipeline import manifest as M

    d = Path(m["from"]) if Path(m["from"]).is_absolute() else ROOT / m["from"]
    path = d / "campaign" / "manifest.json"
    if not path.is_file():
        return [f"TIMEOUT_MEASUREMENT names {m['from']}, which has no campaign manifest ({path}): the measurement "
                "cannot be checked against the protocol and the jobs it was made of"]
    recorded = json.loads(path.read_text(encoding="utf-8")).get("protocol") or {}
    now = campaigns()["full_v2"]["protocol"]
    differ = [f"{k} ({M.canonical(recorded.get(k, '<absent>'))} there, {M.canonical(now.get(k, '<absent>'))} now)"
              for k in sorted(set(recorded) | set(now))
              if M.canonical(recorded.get(k, "<absent>")) != M.canonical(now.get(k, "<absent>"))]
    out = [f"TIMEOUT_MEASUREMENT names {m['from']}, made under another protocol than full_v2's as generated now: "
           + "; ".join(differ)] if differ else []
    longest = cost.longest_measured(d)
    if longest is None or float(longest["wall_s"]) != float(m["longest_s"]):
        found = "has no ok job with a wall_s" if longest is None else (
            f"has {longest['wall_s']} s as its longest ok job ({longest['algo']} {longest['fold']} {longest['arm']})")
        out.append(f"TIMEOUT_MEASUREMENT gives longest_s = {m['longest_s']}, but {m['from']} {found}")
    return out


def files() -> dict[str, str]:
    """File name -> text, for every campaign, the declared analysis and the plan."""
    out = {f"{name}.json": json.dumps(cfg, indent=2) + "\n" for name, cfg in campaigns().items()}
    out[DECLARED_FILE] = DECLARED_TEXT
    out["v2_all.json"] = json.dumps(plan(), indent=2) + "\n"
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m conf_pipeline.campaigns.build_v2",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="write nothing: name every file on disk that differs from what this module writes or "
                             "is missing, every problem of a filled TIMEOUT_MEASUREMENT with the dir it names "
                             "(measurement_problems), and a TIMEOUT_MEASUREMENT left None once DECLARED lists no "
                             "placeholder, and exit 1 if there is one")
    args = parser.parse_args(argv)
    texts = files()
    if args.check:
        bad = []
        for name, text in texts.items():
            path = HERE / name
            if not path.exists():
                bad.append(f"missing: {path}")
            elif path.read_bytes() != text.encode("utf-8"):
                bad.append(f"differs: {path}")
        problems = measurement_problems()
        # the decisions declared made while the measurement the timeout is set from is not recorded: the campaigns
        # generated now close timeout_measured nowhere but in the timeout probe. Kept apart from the problems (a
        # filled measurement that its dir does not bear out), whose way out reads TIMEOUT_MEASUREMENT['from']. While
        # a placeholder is listed, runall refuses the run phase, and the prelock and probe phases need no measurement
        unmeasured = not DECLARED["placeholders"] and TIMEOUT_MEASUREMENT is None
        for line in bad + problems:
            print(line)
        if unmeasured:
            closing = [n for n, c in campaigns().items() if "timeout_measured" in c["closed_conditions"]]
            print("the declared analysis lists no placeholder any more, but the timeout measurement is not recorded "
                  "(TIMEOUT_MEASUREMENT is None): every campaign generated now"
                  + (f" but {', '.join(closing)}" if closing else "") + " records the campaign condition "
                  "timeout_measured as open, so that its measurement status is paper confirmation NOT ELIGIBLE. Fill "
                  "in TIMEOUT_MEASUREMENT in build_v2.py (from, longest_s, factor) from the reading of the timeout "
                  "probe (the plan's step 'timeout probe reading'), with OPERATIONAL['timeout_s'] and "
                  "OPERATIONAL['timeout_source'], then regenerate the files with python -m "
                  "conf_pipeline.campaigns.build_v2. If the measurement has to be made first, list one entry in "
                  "DECLARED['placeholders'] again, one that names a key of DECLARED, such as 'headroom.gap' "
                  "(tests/test_v2_campaign_files.py fails on any other name; this check passes while the list holds "
                  "one, and the run phase is refused while it does), regenerate the files, run the plan with "
                  "--execute --phase probe, fill in TIMEOUT_MEASUREMENT as above, then empty the list again and "
                  "regenerate the files")
        if problems:
            # the way out: the plan's first step stops every --execute until then, --phase probe included. During
            # the run phase only a dir moved or changed by hand gives a problem, and putting it back edits no file;
            # the two edits of this module are accepted by the generator (closed_conditions checks timeout_s and
            # timeout_source only while the measurement is filled in), but they change the code fingerprint
            print("to go on:\n"
                  f"  - if the dir the measurement names ({TIMEOUT_MEASUREMENT['from']}) was moved, renamed or "
                  "changed, put it back as it was: nothing else is needed, and no file is edited;\n"
                  "  - before the code lock only (an edit of build_v2.py changes the code fingerprint, and once the "
                  "run phase has begun the campaigns that are not complete refuse to resume and the prelock steps "
                  "are stale): either correct TIMEOUT_MEASUREMENT in build_v2.py to what the dir holds, with "
                  "OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], then regenerate the files with python "
                  "-m conf_pipeline.campaigns.build_v2; or make the measurement again, in this order: (1) if "
                  "DECLARED['placeholders'] is empty, list one entry in it again, one that names a key of DECLARED, "
                  "such as 'headroom.gap' (tests/test_v2_campaign_files.py fails on any other name; this check "
                  "refuses a TIMEOUT_MEASUREMENT left None once the list is empty, and the run phase is refused while "
                  "the list holds one); (2) set TIMEOUT_MEASUREMENT back to None, with OPERATIONAL['timeout_s'] "
                  "back to the value it had before the measurement and OPERATIONAL['timeout_source'] back to the "
                  f"placeholder's text (which holds {TIMEOUT_PLACEHOLDER_WORDS!r}); (3) regenerate the files; (4) "
                  f"rename the timeout probe's dir ({campaigns()['timeout_probe_v2']['out_dir']}) by hand if it is "
                  "there; (5) run the plan with --execute --phase probe; (6) fill in TIMEOUT_MEASUREMENT from its step "
                  "'timeout probe reading', with OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], and only "
                  "then empty DECLARED['placeholders'] again if (1) listed an entry; (7) regenerate the files")
        if bad:
            print(f"{len(bad)} of the {len(texts)} files in {HERE} {'is' if len(bad) == 1 else 'are'} not what the "
                  "generator writes: run python -m conf_pipeline.campaigns.build_v2")
        if bad or problems or unmeasured:
            return 1
        print(f"the {len(texts)} files in {HERE} are what the generator writes")
        return 0
    for name, text in texts.items():
        (HERE / name).write_text(text, encoding="utf-8")
        print(f"wrote {HERE / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
