"""Scalar and NumPy pricing use the same Rust contract and model."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import math

import numpy as np
import pytest

import stochastic_rs as sr
from quant_cases import CASES


def test_model_reuse_and_numpy_broadcasting():
    model = sr.BsmPricer(sigma=0.2)
    s = np.array([[95.0], [101.0]])
    strikes = np.arange(90, 115, 5, dtype=np.float32)[::-2]
    side = ["put", "call", "p"]
    expected = [[model.price(spot, strike, 0.02, 0.01, 1, kind)
                 for strike, kind in zip(strikes, side)] for spot in s[:, 0]]
    actual = model.price(s, strikes, 0.02, 0.01, 1.0, side)
    assert actual.shape == (2, 3)
    np.testing.assert_array_equal(actual, expected)
    assert model.price(s, [], 0.02, 0, 1).shape == (2, 0)
    assert math.isnan(model.price(100, 100, 0.02, 0, -1))
    with pytest.raises(ValueError, match="broadcast"):
        model.price([99, 100], strikes, 0.02, 0.01, 1)


def test_constructor_failure_and_shared_model():
    with pytest.raises(ValueError):
        sr.BsmPricer(sigma=-0.1)
    model = sr.HestonPricer(0.04, 1.5, 0.04, 0.3, -0.5)
    def prices(_):
        return model.price(100, [90, 100, 110], 0.02, 0.0, 1.0)
    with ThreadPoolExecutor(4) as pool:
        for value in pool.map(prices, range(16)):
            np.testing.assert_array_equal(value, prices(0))


@pytest.mark.parametrize("method,settings", [
    ("adams", {"steps": 16}),
    ("pade", {"order": 4}),
    ("lifted", {"factors": 8, "ratio": 2.5, "steps": 48}),
])
def test_rough_heston_characteristic_function_and_prices(method, settings):
    model = sr.RoughHeston(0.04, 1.0, 0.04, 0.3, -0.65, 0.1, method=method, **settings)
    assert model.chf(1, 0j) == pytest.approx(1.0)
    assert model.chf(1, -1j) == pytest.approx(1.0)
    c, p = model.price(100, 95, 0.03, 0.01, 1.0, ["call", "put"])
    assert c > p > 0
    assert c - p == pytest.approx(100 * math.exp(-0.01) - 95 * math.exp(-0.03))
    assert model.price(100, 95, 0.03, 0.01, 0) == 5


def test_rough_heston_fit_reuses_its_pricing_method():
    params = (0.04, 1.0, 0.04, 0.3, -0.65, 0.1)
    model = sr.RoughHeston(*params)
    strikes = [85, 95, 100, 105, 115]
    slices = [sr.MarketSlice(strikes, model.price(100, strikes, 0.03, 0.01, t),
                             [True] * len(strikes), tau=t) for t in (0.5, 1)]
    fit = sr.RoughHestonCalibrator(slices, 100, 0.03, 0.01).calibrate(initial_guess=params)
    assert isinstance(fit, sr.RoughHestonCalibrationResult)
    assert fit.rmse < 1e-8
    assert fit.hurst == pytest.approx(0.1)
    assert fit.to_model().price(100, 100, 0.03, 0.01, 1) == pytest.approx(
        model.price(100, 100, 0.03, 0.01, 1)
    )


def test_rough_heston_rejects_unsupported_methods_and_parameters():
    args = (0.04, 1.0, 0.04, 0.3, -0.65, 0.1)
    for kwargs in ({"method": "unknown"}, {"order": 5}, {"steps": 0, "method": "adams"},
                   {"ratio": 1, "method": "lifted"}, {"method": "pade", "steps": 32}):
        with pytest.raises(ValueError):
            sr.RoughHeston(*args, **kwargs)
    with pytest.raises(ValueError):
        sr.RoughHeston(*args[:-1], 0.5)


def test_named_calibration_result():
    strikes = np.arange(80, 125, 5, dtype="f4")
    prices = sr.BsmPricer(0.23).price(100, strikes, 0.03, 0, 1)
    quotes = sr.MarketSlice(strikes, prices, [True] * len(prices), tau=1)
    fit = sr.BsmCalibrator([quotes], 100, 0.03).calibrate()
    assert isinstance(fit, sr.BsmCalibrationResult)
    assert fit.converged
    assert abs(fit.sigma - 0.23) < 1e-8
    assert fit.rmse < 1e-6
    assert fit.iterations > 0
    assert fit.params == (fit.sigma,)


@pytest.mark.parametrize(
    "name",
    [name for name in CASES if name.endswith("CalibrationResult") and name != "HestonSlvCalibrationResult"],
)
def test_result_diagnostics_are_reconstructible_by_name(name):
    result = CASES[name]()
    cls = type(result)
    kwargs = {field: getattr(result, field) for field in inspect.signature(cls).parameters}
    rebuilt = cls(**kwargs)
    assert rebuilt.params == result.params
    assert rebuilt.rmse == result.rmse
    assert rebuilt.converged == result.converged
    with pytest.raises(AttributeError):
        rebuilt.rmse = 1.0


def test_reusable_short_rate_models():
    for model in (sr.CirBond(0.3, 0.04, 0.01), sr.VasicekBond(0.3, 0.04, 0.01)):
        grid = model.price([[0.03], [0.05]], [0, 1, 5])
        assert grid.shape == (2, 3)
        np.testing.assert_array_equal(grid[:, 0], [1, 1])
        assert grid[0, 2] == model.price(r_t=0.03, tau=5)
        assert grid[0, 2] > grid[1, 2]
        with pytest.raises(ValueError, match="tau"):
            model.price(0.03, -1.0)
    with pytest.raises(ValueError):
        sr.CirBond(0.3, math.nan, 0.01)


def test_analytic_bond_limits_match_high_precision_prices():
    cir = sr.CirBond(20, 0.04, 0.1)
    assert cir.price(0.03, 40) == pytest.approx(0.20200152254695766, abs=2e-15)
    for speed in [1e-18, 0.0]:
        hw = sr.HullWhiteBond(speed, 0.1, 2.0, 5.0, 0.95, 0.8, 0.04)
        assert hw.price(0.07, 5.0) == pytest.approx(0.5644800387668542, abs=2e-15)
        vasicek = sr.VasicekBond(speed, 0.04, 0.1)
        assert vasicek.price(0.03, 1.0) == pytest.approx(0.9720642913612205, abs=2e-15)
    deterministic = sr.CirBond(0.3, 0.04, 0.0)
    assert deterministic.price(0.03, 30) == pytest.approx(0.311401942910204, abs=2e-15)
    with pytest.raises(ValueError):
        sr.CirBond(-0.2, 0.04, 0.1)
    with pytest.raises(ValueError):
        sr.VasicekBond(0.3, 0.04, -0.01)


def test_hull_white_reuses_curve_but_validates_fixed_maturity():
    curve = sr.DiscountCurve.from_zero_rates([1, 2, 5], [0.03] * 3)
    model = sr.HullWhiteBond.from_curve(curve, 0.5, 0.01)
    quotes = model.price(0.03, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(quotes, np.exp(-0.03 * np.arange(3)), atol=1e-10)
    fixed = sr.HullWhiteBond(0.5, 0.01, 0.0, 2.0, 1.0, math.exp(-0.06), 0.03)
    assert fixed.price(0.03, 2.0) == pytest.approx(quotes[-1])
    with pytest.raises(ValueError, match="tau"):
        fixed.price(0.03, 1.0)


def test_seeded_monte_carlo_grid_has_one_estimate_per_query():
    model = sr.McBarrierPricer(0.2, 130, "up_out", n_paths=128, n_steps=16, seed=3)
    grid = model.price(100, [90, 100], 0.03, 0, 1.0, ["call", "put"])
    assert grid.shape == (2,)
    for estimate, k, side in zip(grid, (90, 100), ("call", "put")):
        scalar = model.price(100, k, 0.03, 0, 1.0, side)
        assert isinstance(estimate, sr.McEstimate)
        assert estimate.n_samples == scalar.n_samples
        assert estimate.mean == scalar.mean
        assert estimate.std_err == scalar.std_err


def test_invalid_orders_leave_the_book_intact():
    book = sr.OrderBook()
    book.add_order("sell", 100, 2)
    original = book.depth()
    for size in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError):
            book.add_order("buy", 100, size)
        with pytest.raises(ValueError):
            book.execute_order("buy", size)
    with pytest.raises(ValueError):
        book.add_order("buy", math.nan, 10)
    assert book.depth() == original
