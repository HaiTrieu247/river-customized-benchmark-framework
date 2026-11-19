"""Scores on the scale of a source block (analysis_support.block_scales, normalised), by hand."""
import pandas as pd
import pytest

from conf_pipeline import analysis_support as AS

CELLS = pd.DataFrame([("A", "insects_abrupt_balanced", 0.2), ("A", "insects_gradual_balanced", 0.4),
                      ("B", "insects_abrupt_balanced", 0.1), ("B", "insects_gradual_balanced", 0.1),
                      ("A", "covtype", 0.05), ("B", "covtype", 0.05), ("A", "shuttle", 0.9),
                      ("A", "covtype_raw", 0.99)], columns=["algo", "fold", "value"])


def test_a_block_scale_is_the_best_algorithm_against_a_uniform_pick_its_streams_averaged_first():
    s = AS.block_scales(CELLS, min_denominator=0.02).set_index("block")
    assert s.loc["insects", ["q_best", "q_random", "denominator"]].tolist() == pytest.approx([0.3, 0.2, 0.1])
    assert s.loc["insects", "status"] == "ok" and s.loc["insects", "n_algorithms"] == 2
    assert s.loc["insects", "group"] == "real"
    assert s.loc["covtype", "status"] == "no spread among the algorithms"      # the unscaled twin is not read
    assert s.loc["shuttle", "status"] == "fewer than two algorithms"
    tight = AS.block_scales(CELLS, min_denominator=0.2).set_index("block")
    assert tight.loc["insects", "status"] == "denominator 0.1 below 0.2"


def test_scores_and_differences_go_onto_the_scale_of_their_block_and_a_block_without_one_is_dropped():
    scales = AS.block_scales(CELLS, min_denominator=0.02)
    values = pd.DataFrame([("A", "insects_abrupt_balanced", 0.3), ("B", "insects_gradual_balanced", 0.1),
                           ("A", "covtype", 0.05)], columns=["algo", "fold", "value"])
    n = AS.normalised(values, scales)
    assert n["fold"].tolist() == ["insects_abrupt_balanced", "insects_gradual_balanced"]   # covtype has no scale
    assert n["value"].tolist() == pytest.approx([1.0, -1.0])
    d = AS.normalised(values, scales, difference=True)
    assert d["value"].tolist() == pytest.approx([3.0, 1.0])
    assert values["value"].tolist() == [0.3, 0.1, 0.05]                                    # the input is not touched
    assert AS.normalised(values, scales.iloc[0:0]).empty


def test_a_block_scale_names_the_algorithms_it_was_read_over():
    s = AS.block_scales(CELLS, min_denominator=0.02).set_index("block")
    assert list(AS.SCALE_COLS).index("algorithms") == list(AS.SCALE_COLS).index("n_algorithms") + 1
    assert s.loc["insects", "algorithms"] == "A;B" and s.loc["shuttle", "algorithms"] == "A"


def test_a_missing_difference_of_any_float_type_is_left_out_of_the_replicates():
    import numpy as np

    got = AS.replicate_summary([0.1, np.float32("nan"), 0.3, None, float("nan"), np.float64("nan")])
    assert got["n_replicates"] == 2 and got["se"] == pytest.approx(0.1)


def test_the_smallest_denominator_has_one_default():
    from conf_pipeline import followup as F
    from conf_pipeline import selection as S
    from conf_pipeline.campaigns import build_v2 as B

    assert F.MIN_DENOMINATOR == AS.MIN_DENOMINATOR == 0.02
    assert B.DECLARED["equivalence"]["min_denominator"] == B.DECLARED["heldout_choice"]["min_denominator"] == 0.02
    import inspect

    assert inspect.signature(S.write_lobo).parameters["min_denominator"].default == AS.MIN_DENOMINATOR
