"""The v2 panel: 13 real streams in 7 source blocks, 7 synthetic ones; FOLDS untouched."""
from conf_pipeline import _common as C


def test_the_v2_panel_adds_rialto_and_sensor_and_leaves_the_old_panel_alone():
    assert C.REAL_FOLDS_V2 == C.REAL_FOLDS + ("rialto", "sensor")
    assert C.FOLDS_V2 == C.REAL_FOLDS_V2 + C.SYNTH_FOLDS
    assert len(C.REAL_FOLDS_V2) == 13 and len(C.FOLDS_V2) == 20
    assert len(C.FOLDS) == 18 and "rialto" not in C.FOLDS


def test_the_v2_real_streams_form_seven_source_blocks_and_are_real():
    assert len({C.source_block(f) for f in C.REAL_FOLDS_V2}) == 7
    assert {C.stream_group(f) for f in C.REAL_FOLDS_V2} == {"real"}


def test_one_unscaled_twin_per_v2_block():
    assert C.UNSCALED_TWIN_FOLDS_V2 == (
        "covtype_raw", "kdd99_raw", "insects_abrupt_balanced_raw", "electricity_raw", "shuttle_raw",
        "rialto_raw", "sensor_raw")
    assert set(C.UNSCALED_TWIN_FOLDS_V2) <= set(C.UNSCALED_TWIN_FOLDS)
