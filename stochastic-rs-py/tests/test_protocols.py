"""Protocol tests use native constructors, factories, mutations and fitted values."""

from datetime import date
import inspect
from importlib.metadata import version
import pickle

import numpy as np
import pytest
import stochastic_rs as sr


def roundtrip(value):
    other = pickle.loads(pickle.dumps(value))
    assert type(other) is type(value)
    assert other == value
    assert repr(other) == repr(value)
    return other


def test_native_exports_identity_and_metadata():
    assert sr.__version__ == version("stochastic-rs")
    assert len(set(sr.__all__)) == len(sr.__all__)
    for name in sr.__all__:
        cls = getattr(sr, name)
        assert not name.startswith("Py")
        assert cls.__doc__, name
        if inspect.isclass(cls):
            assert cls.__module__ == "stochastic_rs"
            assert cls.__hash__ is None


def test_repr_and_eq_use_the_configured_seed_and_defaults():
    a = sr.Normal(0.0, 1.0, seed=7)
    assert a == sr.Normal(sigma=1.0, mu=0.0, seed=7, dtype=None)
    assert a != sr.Normal(0.0, 1.0, seed=8)
    assert a != sr.Gbm(0, 1, 10, 4)
    assert repr(a).startswith("Normal(mu=0.0, sigma=1.0, seed=7")
    first = a.sample(32)
    np.testing.assert_array_equal(roundtrip(a).sample(32), first)
    with pytest.raises(TypeError):
        hash(a)


def test_numpy_inputs_are_snapshots():
    start = np.array([100.0, 80.0])
    model = sr.MultiGbm([0.03, 0.01], [0.2, 0.3], np.eye(2), 8, start, seed=74)
    start[:] = -1
    np.testing.assert_array_equal(roundtrip(model).sample(), model.sample())


@pytest.mark.parametrize("dtype", [object, str])
def test_curve_factory_accepts_non_numeric_array_storage(dtype):
    rates = np.array([0.03, 0.02], dtype=dtype)
    curve = sr.DiscountCurve.from_zero_rates([1.0, 2.0], rates)
    assert roundtrip(curve).zero_rate(1.0) == curve.zero_rate(1.0)
    rates[1] = 0.01
    assert curve != sr.DiscountCurve.from_zero_rates([1.0, 2.0], rates)


def test_array_equality_preserves_nan_and_shape():
    from stochastic_rs._protocols import _equal

    for dtype in (float, object):
        values = np.array([float("nan"), 1.0], dtype=dtype)
        assert _equal(values, pickle.loads(pickle.dumps(values)))
        assert not _equal(values, values.reshape(1, 2))


def test_calibrated_and_fitted_parameters_are_current():
    c = sr.Clayton(theta=2.0)
    c.set_theta(3.0)
    assert c == sr.Clayton(theta=3.0)
    assert roundtrip(c).theta() == 3.0
    d = sr.GaussianMultivariate()
    d.fit(sr.Clayton(theta=2).sample(200, seed=7))
    np.testing.assert_array_equal(d.corr, roundtrip(d).corr)
    fit = sr.RescaledRange().estimate(np.random.default_rng(42).normal(size=1024))
    assert roundtrip(fit).hurst == fit.hurst


def test_native_factory_and_nested_values_roundtrip():
    curve = sr.DiscountCurve.from_zero_rates([0.5, 1.0], [0.02, 0.03])
    assert roundtrip(curve).zero_rate(0.75) == curve.zero_rate(0.75)
    day = date(2026, 12, 28)
    calendar = sr.Calendar.target()
    calendar.add_holiday(day)
    assert not roundtrip(calendar).is_business_day(day)
    builder = sr.ScheduleBuilder(date(2024, 1, 15), date(2026, 1, 15))
    builder.frequency("SemiAnnual")
    schedule = builder.build()
    assert roundtrip(schedule).dates == schedule.dates


def test_fitted_pricers_preserve_prices_without_repeating_the_fit():
    from quant_cases import CASES

    quotes = ((95.0, 0.25, 8.0), (100.0, 0.5, 7.5), (105.0, 1.0, 6.0))
    options = [sr.HscmMarketOption(k, t, price, 0.03) for k, t, price in quotes]
    model = sr.HscmCalibrator(100.0, options, max_iter=3).calibrate_to_model()
    assert isinstance(model, sr.HestonStochCorrPricer)
    assert "HscmCalibrator" not in repr(model)
    query = (100.0, 100.0, 0.03, 0.0, 0.5)
    assert roundtrip(model).price_call(*query) == model.price_call(*query)

    cal = CASES["HestonSlvCalibrator"]()
    opts = dict(n_paths=64, steps_per_year=12, seed=111)
    direct = cal.calibrate_to_model(**opts)
    fitted = cal.calibrate().to_model(**opts)
    assert isinstance(direct, sr.HestonSlvPricer)
    assert "HestonSlvCalibrator" not in repr(direct)
    query = (100.0, 100.0, 0.02, 0.0, 0.5)
    assert roundtrip(direct) == roundtrip(fitted)
    assert roundtrip(direct).price_call(*query) == fitted.price_call(*query)


def test_order_book_keeps_live_orders_and_next_identifier():
    book = sr.OrderBook()
    key, _ = book.add_order("buy", 102.0, 4.0)
    book.execute_order("sell", 1.0)
    restored = roundtrip(book)
    assert restored.depth() == book.depth()
    assert restored.cancel_order(key)
    assert restored.add_order("buy", 103.0, 1.0) == book.add_order("buy", 103.0, 1.0)


def test_factory_defaults_and_spelling_compare_equal():
    rates = [0.02, 0.03]
    a = sr.DiscountCurve.from_zero_rates([1, 2], rates)
    b = sr.DiscountCurve.from_zero_rates(maturities=[1, 2], zero_rates=rates, interp="linear")
    rates[0] = 0.08
    assert a == b
    assert repr(a) == repr(b)
    assert roundtrip(b).zero_rate(1) == a.zero_rate(1)
    assert a.zero_rate(1) == pytest.approx(0.02, abs=1e-15)
