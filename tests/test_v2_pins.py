"""A pin reaches the model as given (spec section 4.2)."""
from conf_pipeline import run
from conf_pipeline.spaces import clamp_init_buffers


def _inner(model):
    # the adapter wraps the River estimator; walk to the object that owns n_samples_init
    for obj in (model, getattr(model, "model", None), getattr(model, "clusterer", None)):
        if obj is not None and hasattr(obj, "n_samples_init"):
            return obj
    raise AssertionError("no n_samples_init on the adapter; read benchmark.algorithms for the attribute path")


def test_a_pinned_init_buffer_is_not_clamped_but_an_unpinned_one_is():
    params = {"n_samples_init": 2000}
    assert clamp_init_buffers("HPStream", params, 1000)["n_samples_init"] == 1000
    pinned = run._make_adapter_factory("HPStream", 1000, pinned=frozenset({"n_samples_init"}))(dict(params), 201)
    assert _inner(pinned).n_samples_init == 2000
    clamped = run._make_adapter_factory("HPStream", 1000)(dict(params), 201)
    assert _inner(clamped).n_samples_init == 1000


def test_a_pin_on_another_parameter_changes_nothing_about_the_clamp():
    f = run._make_adapter_factory("HPStream", 1000, pinned=frozenset({"decaying_factor"}))
    assert _inner(f({"n_samples_init": 2000}, 201)).n_samples_init == 1000


def test_a_run_records_the_constructor_params_of_a_pinned_start():
    from benchmark.tuning.confstream import EnsembleConfig
    from conf_pipeline.spaces import SPACES, start_params

    data = [({"a": float(i % 7), "b": float(i % 3)}, i % 2) for i in range(1500)]
    rows = run.run_ensemble(algo="HPStream", space=SPACES["HPStream"], start=[start_params("HPStream", 500, d=2)],
                            dataset=data, fold="static_easy", seed=1, arm="default",
                            cfg=EnsembleConfig(e_size=1, e_test=0, runtime_factor=None), h=500, n_samples=1500,
                            lam=0.05, pins={"n_samples_init": 1000})
    assert rows[-1]["constructor_params"]["n_samples_init"] == 1000
