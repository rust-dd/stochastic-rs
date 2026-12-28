"""Surrogate (AI) binding coverage, only in `maturin develop --features ai` builds: the published
wheels leave candle out, so the module is skipped when the classes are absent."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import stochastic_rs as sr

if not hasattr(sr, "HestonNn"):
    pytest.skip("built without the ai feature", allow_module_level=True)


def _synthetic(params: np.ndarray, lb: np.ndarray, ub: np.ndarray, out: int) -> np.ndarray:
    x = (params - 0.5 * (lb + ub)) / (0.5 * (ub - lb))
    k = np.arange(out)
    surf = 0.2 + 0.03 * k / out
    surf = np.broadcast_to(surf, (params.shape[0], out)).copy()
    for j in range(params.shape[1]):
        surf += (0.08 + 0.02 * (j + 1)) * x[:, [j]] * np.sin((k + 1) * (j + 1) * 0.11)
    return surf


def test_heston_nn_trains_predicts_and_calibrates(tmp_path):
    model = sr.HestonNn()
    lb, ub = np.array(model.param_lb), np.array(model.param_ub)
    assert model.input_dim == 5 and model.output_dim == 88
    assert len(model.strikes) == 11 and len(model.maturities) == 8
    assert model.strikes == sorted(model.strikes, reverse=True)
    assert model.maturities == sorted(model.maturities)
    assert len(sr.RBergomiNn().strikes) == 11
    rng = np.random.default_rng(3)
    params = lb + rng.uniform(size=(256, 5)) * (ub - lb)
    surfaces = _synthetic(params, lb, ub, 88)
    report = model.train(params, surfaces, epochs=20, seed=1)
    assert len(report["val_rmse"]) == 20 and np.isfinite(report["val_rmse"][-1])
    theta = list(lb + 0.4 * (ub - lb))
    surface = model.predict_surface(theta)
    assert surface.shape == (88,)
    surface2, jacobian = model.predict_surface_with_jacobian(theta)
    assert np.allclose(surface, surface2, atol=1e-6) and jacobian.shape == (88, 5)
    fit = sr.calibrate_surrogate(model, surface)
    assert fit.converged and fit.in_bounds and fit.rmse < 1e-5
    assert np.allclose(fit.params, theta, atol=1e-2 * (ub - lb))
    model.save(str(tmp_path / "heston_nn"))
    loaded = sr.HestonNn.load(str(tmp_path / "heston_nn"))
    assert np.allclose(loaded.predict_surface(theta), surface, atol=1e-5)
    for trained in (model, loaded):
        restored = pickle.loads(pickle.dumps(trained))
        np.testing.assert_array_equal(restored.predict_surface(theta), trained.predict_surface(theta))
    with pytest.raises(ValueError):
        sr.calibrate_surrogate(model, surface[:10])
    with pytest.raises(ValueError):
        sr.calibrate_surrogate("not a model", surface)


def test_one_seed_gives_one_network():
    lb, ub = np.array(sr.HestonNn().param_lb), np.array(sr.HestonNn().param_ub)
    rng = np.random.default_rng(5)
    params = lb + rng.uniform(size=(64, 5)) * (ub - lb)
    surfaces = _synthetic(params, lb, ub, 88)
    theta = list(lb + 0.4 * (ub - lb))

    def trained(seed: int) -> np.ndarray:
        model = sr.HestonNn(seed=seed)
        model.train(params, surfaces, epochs=3, seed=1)
        return model.predict_surface(theta)

    first = trained(5)
    assert np.isfinite(first).all()
    assert np.array_equal(first, trained(5))
    second = trained(6)
    assert np.isfinite(second).all() and not np.array_equal(first, second)


def test_the_ascending_grid_goes_in_with_its_axes():
    model = sr.HestonNn()
    lb, ub = np.array(model.param_lb), np.array(model.param_ub)
    rng = np.random.default_rng(3)
    params = lb + rng.uniform(size=(256, 5)) * (ub - lb)
    model.train(params, _synthetic(params, lb, ub, 88), epochs=20, seed=1)
    theta = list(lb + 0.4 * (ub - lb))
    n_t, n_k = len(model.maturities), len(model.strikes)
    grid = model.predict_surface(theta).reshape(n_t, n_k)[:, ::-1]
    strikes = sorted(k * 100.0 for k in model.strikes)
    axes = dict(strikes=strikes, maturities=model.maturities, spot=100.0)
    fit = sr.calibrate_surrogate(model, grid, **axes)
    assert fit.converged and fit.rmse < 1e-5
    assert np.allclose(fit.params, theta, atol=1e-2 * (ub - lb))
    misread = sr.calibrate_surrogate(model, np.ascontiguousarray(grid).ravel())
    assert not np.allclose(misread.params, theta, atol=1e-2 * (ub - lb))
    off = dict(axes, strikes=[k * 1.01 if i == 2 else k for i, k in enumerate(strikes)])
    with pytest.raises(ValueError, match=r"strikes\[2\]"):
        sr.calibrate_surrogate(model, grid, **off)
    with pytest.raises(ValueError):
        sr.calibrate_surrogate(model, grid)
    with pytest.raises(ValueError):
        sr.calibrate_surrogate(model, grid, strikes=strikes)


@pytest.mark.parametrize("cls", [sr.HestonNn, sr.OneFactorNn, sr.RBergomiNn])
def test_batched_predictions_preserve_parameter_and_grid_order(cls):
    model = cls(seed=7)
    lower, upper = np.array(model.param_lb), np.array(model.param_ub)
    params = lower + np.random.default_rng(42).uniform(size=(64, model.input_dim)) * (upper - lower)
    with pytest.raises(ValueError, match="not trained"):
        model.predict_surfaces(params)
    model.train(params, _synthetic(params, lower, upper, model.output_dim), epochs=3, seed=5)
    points = np.vstack([lower, upper, params[[3, 8, 3]], lower - 0.1 * (upper - lower)])
    for rows in (points, points[::-2], np.asfortranarray(points), points[:1].astype(np.float32)):
        expected = np.stack([model.predict_surface(row) for row in rows])
        actual = model.predict_surfaces(rows)
        assert actual.shape == (len(rows), model.output_dim)
        assert actual.dtype == np.float64 and actual.flags.c_contiguous
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(model.predict_surfaces(points.tolist()), model.predict_surfaces(points))
    assert model.predict_surfaces(params[:0]).shape == (0, model.output_dim)
    with pytest.raises(ValueError, match="width"):
        model.predict_surfaces(params[:0, 1:])
    with pytest.raises(ValueError, match="width"):
        model.predict_surfaces(params[:, :-1])


@pytest.mark.parametrize("kwargs", [
    {"epochs": 0}, {"batch_size": 0}, {"learning_rate": 0.0},
    {"learning_rate": np.nan}, {"learning_rate": np.inf}, {"learning_rate": -0.5},
    {"test_ratio": np.nan}, {"device_data_budget_bytes": 1},
])
def test_bad_training_never_commits_partial_state(kwargs):
    model = sr.HestonNn(hidden_dim=4)
    lb, ub = np.array(model.param_lb), np.array(model.param_ub)
    params = np.linspace(lb, ub, 17)
    surfaces = _synthetic(params, lb, ub, model.output_dim)
    invalid = {"epochs": 1, **kwargs}
    with pytest.raises(ValueError):
        model.train(params, surfaces, **invalid)
    assert "trained=True" not in repr(model)
    with pytest.raises(ValueError, match="not trained"):
        model.predict_surface(params[0])

    model.train(params, surfaces, epochs=1)
    original = model.predict_surfaces(params)
    with pytest.raises(ValueError):
        model.train(params, surfaces + 1, **invalid)
    np.testing.assert_array_equal(model.predict_surfaces(params), original)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict_surfaces(params), original)


def test_training_streams_batches_and_rejects_nonfinite_data():
    model = sr.HestonNn(hidden_dim=4)
    lb, ub = np.array(model.param_lb), np.array(model.param_ub)
    params = np.linspace(lb, ub, 19)
    surfaces = _synthetic(params, lb, ub, model.output_dim)
    budget = 4 * (model.input_dim + model.output_dim) * np.dtype("f4").itemsize
    model.train(params, surfaces, epochs=2, batch_size=4, device_data_budget_bytes=budget)
    expected = model.predict_surface(params[0])
    for values, bad in [(params, np.nan), (surfaces, np.inf)]:
        old = values[-1, -1]
        values[-1, -1] = bad
        with pytest.raises(ValueError, match="finite"):
            model.train(params, surfaces, epochs=1)
        values[-1, -1] = old
        np.testing.assert_array_equal(model.predict_surface(params[0]), expected)


def test_surrogate_weights_may_mask_some_but_not_all_quotes():
    model = sr.HestonNn(hidden_dim=4)
    lb, ub = np.array(model.param_lb), np.array(model.param_ub)
    params = np.linspace(lb, ub, 19)
    surfaces = _synthetic(params, lb, ub, model.output_dim)
    weights = np.zeros(model.output_dim)
    with pytest.raises(ValueError, match="positive"):
        sr.calibrate_surrogate(model, surfaces[0], weights=weights)
    model.train(params, surfaces, epochs=2)
    weights[1:] = 1.0
    market = model.predict_surface(params[9])
    market[0] += 1
    fit = sr.calibrate_surrogate(model, market, initial=params[9], weights=weights)
    assert fit.converged
    assert fit.rmse == pytest.approx(1 / np.sqrt(model.output_dim), rel=1e-5)
