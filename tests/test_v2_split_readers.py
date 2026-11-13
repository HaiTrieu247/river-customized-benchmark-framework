"""Readers on a split-policy dir: a deterministic algorithm's fixed runs have no seed (found on the v2 preflight)."""
import math

import pandas as pd

from conf_pipeline import robustness as RB


def test_a_seed_list_skips_the_seedless_run_of_a_deterministic_algorithm():
    assert RB._seed_list([None]) is None
    assert RB._seed_list([None, 301, 101.0, float("nan")]) == "101,301"
    assert RB._seed_list([]) is None
