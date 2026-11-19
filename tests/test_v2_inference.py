"""conf_pipeline.inference: every rule on a sample small enough to enumerate by hand."""
import math

import pytest

from conf_pipeline import inference as I


def test_three_values_of_one_sign_reach_the_smallest_two_sided_p():
    r = I.sign_flip_exact([1.0, 2.0, 3.0])
    assert (r["n"], r["n_arrangements"]) == (3, 8)
    assert r["p"] == pytest.approx(2 / 8) and r["p_min"] == pytest.approx(2 / 8)
    assert r["mean"] == pytest.approx(2.0)


def test_a_mixed_sign_sample_counts_every_arrangement_at_least_as_extreme():
    # the sums of +-1 +-2 +-3 are 6, 0, 2, -4, 4, -2, 0, -6; the observed sum is 2
    r = I.sign_flip_exact([1.0, -2.0, 3.0])
    assert r["p"] == pytest.approx(6 / 8) and r["mean"] == pytest.approx(2 / 3)


def test_seven_blocks_of_one_sign_give_two_over_128():
    assert I.sign_flip_exact([0.1] * 7)["p"] == pytest.approx(2 / 128)


def test_the_one_sided_alternatives():
    assert I.sign_flip_exact([1.0, 2.0, 3.0], "greater")["p"] == pytest.approx(1 / 8)
    assert I.sign_flip_exact([1.0, 2.0, 3.0], "less")["p"] == pytest.approx(1.0)
    assert I.sign_flip_exact([1.0, 2.0, 3.0], "greater")["p_min"] == pytest.approx(1 / 8)


def test_a_zero_value_keeps_the_test_valid():
    # |values| = 0, 1, 2: the sums are 3, 3, 1, 1, -1, -1, -3, -3; observed 3
    r = I.sign_flip_exact([0.0, 1.0, 2.0])
    assert r["p"] == pytest.approx(4 / 8)
    assert I.sign_flip_exact([0.0, 0.0])["p"] == pytest.approx(1.0)


def test_missing_values_are_dropped_and_an_empty_sample_has_no_p():
    assert I.sign_flip_exact([1.0, None, float("nan"), 2.0])["n"] == 2
    empty = I.sign_flip_exact([])
    assert empty["n"] == 0 and math.isnan(empty["p"]) and math.isnan(empty["p_min"])


def test_more_units_than_can_be_enumerated_and_an_unknown_alternative_are_refused():
    with pytest.raises(ValueError, match="at most"):
        I.sign_flip_exact([1.0] * (I.MAX_EXACT_N + 1))
    with pytest.raises(ValueError, match="alternative"):
        I.sign_flip_exact([1.0], "both")


def test_the_t_interval_and_the_standard_error_by_hand():
    mean, low, high = I.t_interval([1.0, 2.0, 3.0])
    half = 4.302652729911275 / math.sqrt(3)          # t(0.975, 2 df) times sd / sqrt(n), sd = 1
    assert mean == pytest.approx(2.0) and (low, high) == pytest.approx((2 - half, 2 + half))
    assert I.paired_se([1.0, 2.0, 3.0]) == pytest.approx(1 / math.sqrt(3))
    assert math.isnan(I.paired_se([1.0])) and math.isnan(I.t_interval([1.0])[1])
    assert math.isnan(I.t_interval([])[0])
