"""Batch axes, stream state and Python exceptions at the process boundary."""

import inspect

import numpy as np
import pytest

import stochastic_rs as sr
from process_cases import CASES


@pytest.mark.parametrize("dtype", ["f32", "float32", np.float32, np.dtype("f4"), "f64", "float64", np.float64])
def test_process_dtype(dtype):
    expected = {"f32": np.float32, "f64": np.float64}.get(dtype, dtype)
    process = sr.Gbm(0.03, 0.1, 7, 100.0, seed=7, dtype=dtype)
    assert process.sample().dtype == expected
    assert process.sample_par(2).dtype == expected


@pytest.mark.parametrize("dtype", ["double", "f16", np.int32, 1, object()])
def test_process_rejects_bad_dtype(dtype):
    with pytest.raises(ValueError, match="dtype"):
        sr.Gbm(0.03, 0.1, 7, 100.0, dtype=dtype)


@pytest.mark.parametrize(
    "model, args, shape",
    [
        ("Gbm", (0.03, 0.1, 7, 100.0), (7,)),
        ("Heston", (1.0, 0.04, 0.4, -0.5, 0.03, 9, 100.0, 0.04), (2, 9)),
        ("Sabr", (0.3, 0.5, -0.2, 17), (2, 17)),
        ("Poisson", (2.0, 8), (9,)),
        ("Hawkes", (2.0, 0.4, 1.0, 8), (9,)),
        ("Fbs", (0.55, 3, 5, 1.0), (3, 5)),
        ("MultiGbm", ([0.03, 0.01], [0.2, 0.3], [[1, 0], [0, 1]], 7, [1.0, 1.0]), (2, 7)),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_batch_preserves_dimensions_and_seed(model, args, shape, dtype):
    cls = getattr(sr, model)
    assert cls.__module__ == "stochastic_rs"
    first = cls(*args, seed=11, dtype=dtype)
    empty = first.sample_par(0)
    assert empty.shape == (0, *shape)
    assert empty.dtype == dtype
    actual = first.sample_par(4)
    assert actual.shape == (4, *shape)
    assert actual.flags.c_contiguous
    reference = cls(*args, seed=11, dtype=dtype)
    expected = reference.sample_par(4)
    np.testing.assert_array_equal(actual, expected)
    assert first.sample_par(0).shape == empty.shape
    following = first.sample_par(3)
    np.testing.assert_array_equal(following, reference.sample_par(3))
    assert not np.shares_memory(actual, following)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("model, args", [("Poisson", (3.0,)), ("Hawkes", (3.0, 0.3, 1.0))])
def test_time_horizon_preserves_ragged_arrivals(model, args):
    proc = getattr(sr, model)(*args, t_max=2.0, seed=1)
    assert proc.sample_par(0) == []
    arrivals = proc.sample_par(21)
    reference = getattr(sr, model)(*args, t_max=2.0, seed=1)
    for row, expected in zip(arrivals, reference.sample_par(21), strict=True):
        np.testing.assert_array_equal(row, expected)
    assert isinstance(arrivals, list)
    assert len({len(row) for row in arrivals}) > 1
    assert all(row.ndim == 1 and np.all(np.diff(row) > 0) for row in arrivals)


def test_process_keyword_names():
    process = sr.Sabr(nu=0.3, beta=0.5, rho=-0.2, n=17, f0=1.0, alpha0=0.2)
    assert process.sample()[1][0] == 0.2
    assert "seasonal_d" in inspect.signature(sr.Sarima).parameters
    assert "lambda_" in inspect.signature(sr.Cfou).parameters
    assert not hasattr(sr, "PyGbm")
    assert not hasattr(sr, "RoughHeston") or sr.Fheston is not sr.RoughHeston


def test_callback_errors_keep_their_python_type_and_traceback():
    class CurveError(Exception):
        pass

    def missing(t):
        raise CurveError("curve error")

    with pytest.raises(TypeError, match="callable"):
        sr.HullWhite(0.0, 0.5, 0.1, 8)
    proc = sr.HullWhite(missing, 0.5, 0.1, 8, seed=1)
    assert proc.sample_par(0).shape == (0, 8)
    with pytest.raises(CurveError, match="curve error"):
        proc.sample()
    with pytest.raises(CurveError, match="curve error"):
        proc.sample_par(3)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_process_streams_and_batch_axes(name, dtype):
    make = CASES[name]
    model = make(dtype)
    assert type(model) is getattr(sr, name)
    assert type(model).__module__ == "stochastic_rs"
    assert type(model).__doc__
    with pytest.raises(ValueError, match="dtype"):
        make("f16")

    if name == "BrownianBridgeQmc":
        assert model.paths(0).shape == (0, 8)
        draws = model.paths(3)
        assert draws.shape == (3, 8) and draws.dtype == dtype
        np.testing.assert_array_equal(draws, make(dtype).paths(3))
        return

    empty = model.sample_par(0)
    draws = model.sample_par(3)
    replay = make(dtype).sample_par(3)
    if name == "MultivariateHawkes":
        assert empty == [] and isinstance(draws, list)
        for actual, expected in zip(draws, replay, strict=True):
            assert len(actual) == 2
            # Eight arrivals shared between two components, plus their time-zero entries.
            assert sum(map(len, actual)) == 10
            for row, same in zip(actual, expected, strict=True):
                assert row.ndim == 1 and row.dtype == dtype
                np.testing.assert_array_equal(row, same)
        return

    if name == "Cfou":
        dtype = np.complex64 if dtype is np.float32 else np.complex128
    assert empty.dtype == draws.dtype == dtype
    shape = np.asarray(model.sample()).shape
    assert empty.shape == (0, *shape) and draws.shape == (3, *shape)
    assert draws.flags.c_contiguous and np.isfinite(draws).all()
    np.testing.assert_array_equal(draws, replay)


@pytest.mark.parametrize("factors", [1, 2, 3, 17])
def test_multifactor_heston_uses_the_native_device_limits(factors):
    v0 = [0.02] * factors
    model = sr.MultifactorHeston(
        100.0,
        v0,
        [1.0] * factors,
        v0,
        [0.1] * factors,
        [-0.5] * factors,
        0.03,
        9,
        boundary="absorption",
        seed=3,
    )
    assert model.device_ready() == (factors <= 2)
    assert (model.device_fallback() is None) == (factors <= 2)
    assert model.sample_par(0).shape == (0, 1 + factors, 9)
    assert model.sample_par(2).shape == (2, 1 + factors, 9)
    spot, *variances = model.sample()
    assert spot[0] == 100.0
    assert [row[0] for row in variances] == v0


def test_process_specific_errors_are_python_exceptions():
    with pytest.raises(ValueError, match="same length"):
        sr.MultifactorHeston(1.0, [0.04], [1.0], [], [0.1], [0.0], 0.0, 9)
    with pytest.raises(ValueError, match="transform"):
        sr.TransformedOu(0.5, 0.1, 0.2, 0.3, "acos", 9)
    with pytest.raises(ValueError, match="kernel"):
        sr.VolterraSquareRoot(("bad",), 1.0, 0.04, 0.1, 9, 0.04)
    with pytest.raises(ValueError):
        sr.RlHeston(0.2, 100, -0.1, 1.0, 0.04, 0.1, -0.5, 0.0, 9)
    with pytest.raises(ValueError):
        sr.Lmm([0.0, 0.5, 1.0], [0.02, 0.03], [0.1, 0.2], 9, correlation=np.eye(3))


def test_kernel_sum_and_callback_error_on_a_worker():
    def error(t, x):
        raise LookupError("missing coefficient")

    process = sr.VolterraSde(
        ("sum", [0.5, 1.0], [0.2, 0.8]),
        error,
        lambda t, x: 0.1,
        9,
        seed=3,
    )
    with pytest.raises(LookupError, match="missing coefficient"):
        process.sample_par(4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "model, args, options",
    [
        (sr.Gbm, (0.05, 0.2, 34, 100.0), {}),
        (sr.Ou, (1.5, 0.08, 0.1, 34, 0.2), {}),
        (sr.Cir, (1.5, 0.04, 0.55, 34, 0.01), {"boundary": "reflect"}),
        (sr.Heston, (2.0, 0.04, 0.4, -0.7, 0.03, 34, 100.0, 0.04), {}),
        (sr.Heston, (2.0, 0.04, 1.0, -0.7, 0.03, 34, 100.0, 0.04), {"scheme": "qe"}),
    ],
)
def test_terminal_sampling_matches_full_paths_and_the_next_draw(model, args, options, dtype):
    direct = model(*args, **options, seed=109, dtype=dtype)
    replay = model(*args, **options, seed=109, dtype=dtype)
    terminal = direct.sample_terminal_spot if model is sr.Heston else direct.sample_terminal
    with pytest.raises(OverflowError):
        terminal(-1)
    for m in (0, 1, 65, 479, 480, 513):
        actual = terminal(m=m)
        paths = replay.sample_par(m)
        expected = paths[:, 0, -1] if model is sr.Heston else paths[:, -1]
        assert actual.shape == (m,) and actual.dtype == dtype and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(direct.sample(), replay.sample())


@pytest.mark.parametrize("device", ["accelerate", "metal", "cuda"])
def test_terminal_sampling_does_not_redirect_a_device_stream(device):
    try:
        sr.probe_device(device)
    except (ValueError, RuntimeError) as error:
        pytest.skip(str(error))
    kwargs = dict(device=device, dtype=np.float32, seed=42)
    model = sr.Gbm(0.05, 0.2, 9, 100.0, **kwargs)
    with pytest.raises(ValueError, match="sample_par"):
        model.sample_terminal(3)
    reference = sr.Gbm(0.05, 0.2, 9, 100.0, **kwargs)
    np.testing.assert_array_equal(model.sample_par(3), reference.sample_par(3))
