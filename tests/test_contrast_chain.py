"""The chain reading of the mechanism contrasts (report.chain_table): links read on the windows every arm of the
chain scores, so that they sum to the chain's two ends, and the residual against the pairwise reading."""

from __future__ import annotations

import pandas as pd
import pytest

from conf_pipeline import report

MAIN = list(report.CHAINS["main"])


def _tw(values: dict, windows=range(22, 26), drop=()) -> pd.DataFrame:
    """Tail windows of one algorithm on three real streams (three source blocks), two tuner seeds: ``values[arm]`` is
    the arm's ARI on every window; ``drop`` holds (arm, fold, seed, window) left out."""
    rows = []
    for fold in ("covtype", "electricity", "rialto"):
        for seed in (101, 102):
            for arm, v in values.items():
                for w in windows:
                    if (arm, fold, seed, w) in drop:
                        continue
                    rows.append({"algo": "SOStream", "fold": fold, "arm": arm, "seed": seed, "tuner_seed": seed,
                                 "model_seed": 201, "config_id": None, "window": w, "lag_ari_win": v,
                                 "lag_nmi_win": None})
    return pd.DataFrame(rows)


def test_a_chain_needs_its_two_ends_and_one_arm_between():
    assert report.chain_arms("main", MAIN) == MAIN
    assert report.chain_arms("main", ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "confstream"]) == \
        ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "confstream"]          # full_v2_prefix
    assert report.chain_arms("main", ["frozen_prefix", "confstream"]) == []
    assert report.chain_arms("single_configuration", ["frozen_prefix", "frozen_reinit"]) == []


def test_the_links_sum_to_the_chain_anchor_on_every_replicate():
    tw = _tw(dict(zip(MAIN, (0.1, 0.2, 0.25, 0.4, 0.5))))
    found = report.chain_pairs(tw, MAIN, "lag_ari_win")
    links = [f"{b}-{a}" for a, b in zip(MAIN, MAIN[1:])]
    assert list(found) == [*links, "confstream-frozen_prefix"]
    total = sum(found[k].set_index(["fold", "replicate"])["delta"] for k in links)
    anchor = found["confstream-frozen_prefix"].set_index(["fold", "replicate"])["delta"]
    assert (total - anchor).abs().max() == pytest.approx(0.0, abs=1e-12)
    assert found["clone_after_prefix-portfolio_renewal"]["delta"].tolist() == pytest.approx([0.15] * 6)


def test_a_window_one_arm_lacks_leaves_every_link_and_the_residual_shows_it():
    # clone_after_prefix lacks window 25 of one replicate; confstream reads much higher there
    values = dict(zip(MAIN, (0.1, 0.2, 0.25, 0.4, 0.5)))
    tw = _tw(values, drop={("clone_after_prefix", "covtype", 101, 25)})
    tw.loc[(tw["arm"] == "confstream") & (tw["fold"] == "covtype") & (tw["seed"] == 101) & (tw["window"] == 25),
           "lag_ari_win"] = 0.9
    found = report.chain_pairs(tw, MAIN, "lag_ari_win")
    row = lambda k: found[k][(found[k]["fold"] == "covtype") & (found[k]["replicate"] == 101)].iloc[0]  # noqa: E731
    assert row("confstream-frozen_prefix")["n_common"] == 3 and row("confstream-frozen_prefix")["delta"] == \
        pytest.approx(0.4)
    table = report.chain_table(tw, [], None, 0.05, 200, 0, 0.95)
    main = table[(table["chain"] == "main") & (table["subset"] == "all") & (table["group"] == "all")]
    by = main.set_index("term")["delta"]
    assert by["residual"] == pytest.approx(by["pairwise_anchor"] - by["chain_anchor"])
    assert by["residual"] > 0                                     # the pairwise reading holds the window the chain left out
    links = main[main["term"] == "link"]["delta"].sum()
    assert links == pytest.approx(by["chain_anchor"])


def test_the_chain_table_has_its_columns_and_its_four_terms():
    tw = _tw(dict(zip(MAIN, (0.1, 0.2, 0.25, 0.4, 0.5))))
    table = report.chain_table(tw, [], None, 0.05, 200, 0, 0.95)
    assert list(table.columns) == report.CHAIN_COLS
    assert set(table["chain"]) == {"main"}                        # no frozen_reinit here: one chain only
    assert set(table["term"]) == {"link", "chain_anchor", "pairwise_anchor", "residual"}
