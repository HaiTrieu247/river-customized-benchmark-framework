"""Writes the campaign configs and the plan of the v2 full run (spec 2026-11-12, sections 2-6 and 12).

    python -m conf_pipeline.campaigns.build_v2          # rewrites conf_pipeline/campaigns/*_v2*.json, v2_all.json

The files are generated so that the stream lists, the seeds and the protocol are stated once.
``tests/test_v2_campaign_files.py`` checks that the files on disk are what this module writes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from conf_pipeline import _common as C
from conf_pipeline import variants as V

HERE = Path(__file__).resolve().parent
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
E3_ARMS = ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix", "confstream",
           "frozen_prefix_matched"]

PROTOCOL = {
    "seed_policy": "split", "model_seed": 201, "fixed_model_seeds": [201], "data_seed": "per_run",
    "h": C.H, "e_size": C.E_SIZE, "e_test": C.E_TEST, "freeze_after_window": C.FREEZE_AFTER_WINDOW,
    "n_samples": C.N_SAMPLES_CAP, "p_reset": C.P_RESET, "half_life_frac": C.HALF_LIFE_FRAC, "lam": None,
    "runtime_gate": False, "max_memory_mb": C.MAX_MEMORY_MB, "max_micro_clusters": C.MAX_MICRO_CLUSTERS,
    "tie_break": "micro_clusters", "log_members": True, "signals": [], "signal_noise": "label", "cmm": True,
    "score_partition": "snapshot", "stream_scaling": "protocol", "scaling_window": None, "equivalence_margin": 0.05,
}
#: Placeholder until the pre-lock smoke measures a gate-free job (spec section 6.3): 48 h, twice the
#: projection e3_mechanism.json carries for its longest job.
OPERATIONAL = {"timeout_s": 172800, "workers": 16,
               "timeout_source": "48 h, twice e3_mechanism.json's projection for its longest job; to be replaced by "
                                 "the measurement of the pre-lock smoke (spec 2026-11-12, section 6.3)"}

#: The analysis declared before the runs (docs/ECML2027_WEAKNESSES_AND_PLAN.md, work package 1): the primary
#: contrasts of each family, the equivalence margins, the rule that calls a real source informative, the
#: headroom rule of the mechanism contrasts and the rule that picks the paper's main axis (``axis_rule``, read
#: by no code). Every key listed under "placeholders" holds a runnable placeholder,
#: not a decision: the author replaces it before the lock. The file is written beside the campaigns, every
#: campaign names it by its hash, and conf_pipeline.declared refuses a reading that departs from it.
DECLARED = {
    "schema": 1,
    "placeholders": ["families", "equivalence.relative", "informative_source", "headroom", "axis_rule"],
    "families": [
        {"name": "real", "campaign": "e3_mechanism_v2", "group": "real", "unit": "block", "metric": "ari",
         "alternative": "two-sided", "alpha": 0.05,
         "contrasts": [["confstream", "frozen_prefix"], ["confstream", "portfolio_renewal"],
                       ["frozen_ensemble", "frozen_prefix"]]},
    ],
    "equivalence": {"absolute": PROTOCOL["equivalence_margin"], "relative": 0.25},
    "informative_source": {"method": "kmeans", "min_ari": 0.10},
    "headroom": {"gap": 0.05, "ceiling": 0.90},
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
REFERENCE = {"n_points": C.SWEEP_N_POINTS, "sobol_seed": 1, "model_seeds": [301], "incumbents": True}
#: The protocol's own budget (20 members, 10 challengers) is not run again as a budget: on the budget arms
#: (online, frozen prefix, budget-matched frozen prefix) its jobs are exactly e3_mechanism_v2's, under the same
#: protocol, seeds and streams, so the quality-cost reading takes that point from e3's dir. The two must then
#: run on one kind of machine, as the cost axis is process time. tests/test_v2_campaign_files.py checks that
#: the jobs still match.
BASE_BUDGET = "ec20_10"
RUN_BUDGETS = [t for t in V.EC_GRID if t != BASE_BUDGET]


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
           "operational": dict(OPERATIONAL), "declared_analysis": dict(DECLARED_REF)}
    if reference:
        cfg["reference"] = dict(reference)
    return cfg


def e8_folds() -> list[str]:
    from benchmark.datasets.synthetic.param_drift import factorial_scenarios

    return [*factorial_scenarios(fraction="half"), "stationary_k4", "stationary_k10", "k_drift_same_ids",
            "mixed_drift_same_ids"]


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
        "prefix, under the v2 protocol and seeds.", REAL, SYNTH, E3_ARMS)
    out["full_v2_prefix"] = _campaign(
        "full_v2_prefix", "Review point 4: the real streams standardised with the first window's statistics, then "
        "held fixed, beside full_v2 (rolling) and its *_raw twins (none).", REAL, [], MAIN_ARMS,
        protocol={"stream_scaling": "none", "prefix_scaling": "standard"})
    out["signals_v2"] = _campaign(
        "signals_v2", "Review point 4: label-free selection criteria other than the silhouette, on the real streams; "
        "the criterion is chosen leaving one source block out.", REAL, [], list(C.SIGNAL_ARMS))
    out["e8_factorial"] = _campaign(
        "e8_factorial", "Review point 8: the half-fraction factorial of drift type, mechanism, difficulty and "
        "timing, its stationary controls and the same-identity variants, ten realisations each.",
        [], e8_folds(), ["default", "confstream", "frozen_prefix"])
    out["budgets_v2"] = _campaign(
        "budgets_v2", "Review point 10: quality against cost under the ensemble sizes of variants.EC_GRID; runall "
        "overrides e_size, e_test and out_dir per budget. The protocol's own budget (ec20_10) is not run here: "
        "its jobs are e3_mechanism_v2's on these three arms, and the reading takes them from there.", REAL, SYNTH,
        ["confstream", "frozen_prefix", "frozen_prefix_matched"])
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
    out["full_v2_repeat"] = _campaign(
        "full_v2_repeat", "Repeatability sample and pre-lock smoke: 12 jobs at the protocol's h, E and C on 30 000 "
        "observations, run twice by runall and compared by conf_pipeline.repeat.",
        ["covtype"], ["scale_drift"], ["default", "confstream"], protocol={"n_samples": 30000},
        groups=[{"name": "sample", "algos": ["CluStream", "DBSTREAM", "STREAMKMeans"], "tuner_seeds": [101]}])
    return out


#: The preflight: every campaign in miniature, first, every job required ok. A campaign never retries a
#: failed job and refuses to resume after a code change, so a crash must be found before the long runs.
PREFLIGHT_PROTOCOL = {"n_samples": 3000, "h": 300, "e_size": 4, "e_test": 2, "freeze_after_window": 3}
PREFLIGHT_FOLDS = ("covtype", "covtype_raw", "scale_drift", "scale_drift_std")


def preflight_override(name: str, cfg: dict) -> dict:
    folds = [f for f in cfg["folds"] if f in PREFLIGHT_FOLDS] or cfg["folds"][:2]
    algos = list(dict.fromkeys(a for g in cfg["groups"] for a in g["algos"]))
    over = {"name": f"preflight_{name}", "out_dir": f"{OUT}/_preflight/{name}", "folds": folds,
            "groups": [{"name": "preflight", "algos": algos, "tuner_seeds": [101]}],
            "protocol": dict(PREFLIGHT_PROTOCOL),
            "operational": {"timeout_s": 1800, "workers": 16, "timeout_source": "preflight: a miniature"}}
    if "reference" in cfg:
        over["reference"] = {"n_points": 2}
    return over


def plan() -> dict:
    cfg = lambda n: f"conf_pipeline/campaigns/{n}.json"  # noqa: E731
    steps = []
    for name, c in campaigns().items():
        if name == "full_v2_repeat":
            continue
        for stage in (("runs", "sweep", "oracle") if "reference" in c else ("runs",)):
            steps.append({"name": f"preflight {name} {stage}", "campaign": cfg(name), "stage": stage,
                          "config_name": f"preflight_{name}", "override": preflight_override(name, c),
                          "require_ok": True})
        if name == "e3_mechanism_v2":
            # blocking: the declared reading runs once on the miniature before the lock, so that a crash of it
            # is found now; the miniature's dir is named after its campaign, which is how the reading matches
            # the family (readings_declared.families_of)
            steps.append({"name": "preflight primary contrasts", "module": "conf_pipeline.readings_declared",
                          "args": ["primary", "--out-dir", f"{OUT}/_preflight/e3_mechanism_v2"]})
    steps += [
        {"name": "label reach of rialto and sensor", "module": "conf_pipeline.label_reach", "blocking": False,
         "args": ["--folds", "rialto,sensor", "--out-dir", f"{OUT}/full_v2_prelock", "--workers", "{workers}"]},
    ]
    for side in ("a", "b"):
        steps.append({"name": f"repeat sample {side}", "campaign": cfg("full_v2_repeat"), "stage": "runs",
                      "config_name": f"full_v2_repeat_{side}", "override": {"out_dir": f"{OUT}/full_v2_repeat_{side}"}})
    steps.append({"name": "repeat check", "module": "conf_pipeline.repeat",
                  "args": ["--a", f"{OUT}/full_v2_repeat_a", "--b", f"{OUT}/full_v2_repeat_b", "--strict",
                           "--require-members"]})
    steps.append({"name": "full_v2 runs", "campaign": cfg("full_v2"), "stage": "runs"})
    # blocking: a challenger scored on a window it had learned would void every later stage (spec 12.1)
    steps.append({"name": "challenger timing audit", "module": "conf_pipeline.followup",
                  "args": ["post-freeze", "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--strict"]})
    steps.append({"name": "partition identity on the run", "module": "conf_pipeline.identity_audit",
                  "blocking": False,
                  "args": ["--read-run", f"{OUT}/full_v2"]})
    steps.append({"name": "full_v2 sweep", "campaign": cfg("full_v2"), "stage": "sweep"})
    steps.append({"name": "full_v2 oracle", "campaign": cfg("full_v2"), "stage": "oracle"})
    for name in ("e3_mechanism_v2", "full_v2_prefix", "fidelity_v2_birch_global5", "fidelity_v2_birch_global20",
                 "fidelity_v2_hpstream_init2000", "signals_v2"):
        steps.append({"name": f"{name} runs", "campaign": cfg(name), "stage": "runs"})
    for tag in RUN_BUDGETS:
        steps.append({"name": f"budgets_v2 {tag}", "campaign": cfg("budgets_v2"), "stage": "runs",
                      "config_name": f"budgets_v2_{tag}",
                      "override": {"name": f"budgets_v2_{tag}", "out_dir": f"{OUT}/budgets_v2_{tag}",
                                   "protocol": dict(V.EC_GRID[tag])}})
    for k in FREEZE_POINTS:
        folds = freeze_folds(k)
        steps.append({"name": f"freeze_v2 k{k}", "campaign": cfg("freeze_v2"), "stage": "runs",
                      "config_name": f"freeze_v2_k{k}",
                      "override": {"name": f"freeze_v2_k{k}", "out_dir": freeze_dir(k), "folds": folds,
                                   "groups": _groups([f for f in REAL if f in folds], [f for f in SYNTH if f in folds]),
                                   "protocol": {"freeze_after_window": k}}})
    steps.append({"name": "e8_factorial runs", "campaign": cfg("e8_factorial"), "stage": "runs"})
    # readings of the finished runs that the framework already has; none blocks, each can be rerun
    for sub, extra in (("survivors", []), ("lagged-validity", []),
                       ("equivalence", ["--margin", str(PROTOCOL["equivalence_margin"])])):
        steps.append({"name": f"full_v2 {sub}", "module": "conf_pipeline.followup", "blocking": False,
                      "args": [sub, "--out-dir", f"{OUT}/full_v2", *extra]})
    # E8's recovery after drift (needs the static reference: the drift streams of full_v2 have one) and E3's
    # check that the branches share the online arm's prefix
    steps.append({"name": "full_v2 recovery", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["recovery", "--out-dir", f"{OUT}/full_v2"]})
    steps.append({"name": "e3 prefix identity", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["prefix-identity", "--out-dir", f"{OUT}/e3_mechanism_v2"]})
    # the primary contrasts declared before the runs, one reading per campaign a family names
    for campaign_name in dict.fromkeys(fam["campaign"] for fam in DECLARED["families"]):
        steps.append({"name": f"primary contrasts ({campaign_name})", "module": "conf_pipeline.readings_declared",
                      "blocking": False, "args": ["primary", "--out-dir", f"{OUT}/{campaign_name}"]})
    # the readings written for the review's open points (conf_pipeline.readings_v2)
    for name, args in (("replay on common windows", ["replay", "--out-dir", f"{OUT}/full_v2"]),
                       ("three scalings", ["scaling", "--rolling", f"{OUT}/full_v2", "--prefix", f"{OUT}/full_v2_prefix"]),
                       ("criterion choice", ["criterion", "--silhouette", f"{OUT}/full_v2",
                                             "--signals", f"{OUT}/signals_v2"]),
                       ("factor effects", ["factors", "--out-dir", f"{OUT}/e8_factorial"]),
                       ("freeze points", ["freeze", "--online", f"{OUT}/e3_mechanism_v2", "--dirs",
                                          *[f"{k}={freeze_dir(k)}"
                                            for k in sorted([*FREEZE_POINTS, C.FREEZE_AFTER_WINDOW])],
                                          "--out", f"{OUT}/e3_mechanism_v2"])):
        steps.append({"name": name, "module": "conf_pipeline.readings_v2", "blocking": False, "args": args})
    # the reports the paper's tables and figures are read from; none blocks, each can be rerun
    full = f"{OUT}/full_v2"
    for name, module, args in (
            ("full_v2 report", "conf_pipeline.report", ["--out-dir", full]),
            ("full_v2 contrasts", "conf_pipeline.report", ["--out-dir", full, "--contrasts"]),
            ("full_v2 scaling sensitivity", "conf_pipeline.report", ["--out-dir", full, "--scaling-sensitivity"]),
            ("full_v2 analysis", "conf_pipeline.analyze", ["--out-dir", full]),
            ("full_v2 robustness", "conf_pipeline.robustness", ["--out-dir", full]),
            ("full_v2 selection", "conf_pipeline.selection", ["--out-dir", full]),
            ("full_v2 held-out choice", "conf_pipeline.selection", ["--out-dir", full, "--lobo",
                                                                    "--lobo-frozen-selector"]),
            ("full_v2 figure data", "conf_pipeline.followup", ["figure", "--out-dir", full]),
            ("e3 contrasts", "conf_pipeline.report", ["--out-dir", f"{OUT}/e3_mechanism_v2", "--contrasts"]),
            ("quality against cost", "conf_pipeline.readings_v2",
             ["budgets", "--dirs", *[f"{tag}={budget_dir(tag)}" for tag in V.EC_GRID],
              "--out", f"{OUT}/e3_mechanism_v2"])):
        steps.append({"name": name, "module": module, "blocking": False, "args": args})
    # last: the immutable release of every out dir above (refused on a tree with uncommitted changes)
    steps.append({"name": "release", "module": "conf_pipeline.release", "blocking": False,
                  "args": ["--plan", "conf_pipeline/campaigns/v2_all.json", "--into", f"{OUT}/release_v2"]})
    return {"name": "v2_all", "state_dir": f"{OUT}/_runall/v2_all", "steps": steps}


def files() -> dict[str, str]:
    """File name -> text, for every campaign, the declared analysis and the plan."""
    out = {f"{name}.json": json.dumps(cfg, indent=2) + "\n" for name, cfg in campaigns().items()}
    out[DECLARED_FILE] = DECLARED_TEXT
    out["v2_all.json"] = json.dumps(plan(), indent=2) + "\n"
    return out


def main() -> None:
    for name, text in files().items():
        (HERE / name).write_text(text, encoding="utf-8")
        print(f"wrote {HERE / name}")


if __name__ == "__main__":
    main()
