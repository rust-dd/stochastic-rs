"""Public call Greeks, multi-asset payoffs and Fourier volatility estimates."""

import math

import numpy as np
import pytest

import stochastic_rs as sr

ASSETS = ((100.0, 0.0625, 1.0, 0.0625, 0.0, 0.0), (100.0, 0.04, 1.0, 0.04, 0.0, 0.0))
CORR = [[1.0, 0.2], [0.2, 1.0]]


def test_gbm_greeks_replay_and_match_vanilla_call():
    model = sr.GbmMalliavinGreeks(0.2, n_paths=4096, n_steps=17, seed=41)
    exact = sr.BsmPricer(0.2)
    query = (100.0, 100.0, 0.03, 0.01, 1.0)
    for name in ("delta", "gamma", "vega", "rho"):
        entry = getattr(model, name)
        estimate = entry(*query)
        assert isinstance(estimate, sr.McEstimate)
        assert estimate.n_samples == 4096 and estimate.std_err > 0
        assert entry(*query).mean == estimate.mean
        assert abs(estimate.mean - getattr(exact, name)(*query)) < 6 * estimate.std_err
    with pytest.raises(ValueError):
        sr.GbmMalliavinGreeks(0)
    with pytest.raises(ValueError):
        sr.GbmMalliavinGreeks(0.2, n_steps=1)


def test_heston_call_estimators_and_el_khatib_have_errors():
    params = (0.04, 1.5, 0.04, 0.2, -0.5)
    sampler = sr.HestonMalliavinGreeks(*params, n_paths=1024, n_steps=17, seed=52)
    for estimate in (sampler.delta, sampler.delta_el_khatib, sampler.delta_pathwise, sampler.gamma, sampler.vega_v0):
        result = estimate(100, 100, 0.03, 1)
        assert result.n_samples == 1024
        assert math.isfinite(result.mean) and result.std_err > 0
    assert math.isnan(sampler.delta(100, 100, 0.03, -1).mean)
    with pytest.raises(ValueError):
        sr.HestonMalliavinGreeks(*params, n_paths=0)


def test_multi_asset_payoffs_and_greeks():
    engine = sr.MtGreeks(ASSETS, CORR, 0.0, 1.0, 9, 0.01, 64, seed=42)
    digital = sr.MtPayoff("digital_put_2d", strikes=[100.0, 100.0])
    deltas = engine.all_deltas(digital)
    assert deltas.shape == (2,)
    assert deltas[0] == pytest.approx(engine.delta(digital, 0))
    assert math.isfinite(engine.cross_gamma(digital, 0, 1))
    assert math.isfinite(engine.vega(digital, 0))
    assert math.isfinite(engine.vega_v0(digital, 0))
    for payoff in (
        sr.MtPayoff("call", strike=100, asset=0),
        sr.MtPayoff("put", strike=100, asset=1),
        sr.MtPayoff("basket_call", strike=100, weights=[0.6, 0.4]),
        sr.MtPayoff("worst_of_put", strike=100),
        digital,
    ):
        assert 0.0 <= engine.price(payoff) <= 100
    with pytest.raises(ValueError):
        engine.price(sr.MtPayoff("basket_call", strike=100, weights=[0.6]))
    with pytest.raises(ValueError):
        sr.MtPayoff("call", strikes=[100, 100])
    with pytest.raises(ValueError):
        engine.delta(digital, 3)
    with pytest.raises(ValueError):
        sr.MtGreeks(ASSETS, np.eye(1), 0.0, 1.0, 9, 0.01, 32)
    unsupported = np.array(ASSETS)
    unsupported[0, 4:] = (0.2, -0.3)
    with pytest.raises(ValueError):
        sr.MtGreeks(unsupported, CORR, 0.0, 1.0, 9, 0.01, 32).delta(digital, 0)


def test_fourier_malliavin_variance_and_covariance():
    times = np.linspace(0.0, 1.0, 128)
    x = np.sin(12 * times) / 10
    vol = sr.FmVol(x, times, 1.0)
    iv = vol.integrated_variance()
    # For 127 increments the default variance uses all 127 DFT bins.
    # Integrated covariance uses a Fejér window even for the same series.
    dx = np.diff(x)
    assert iv == pytest.approx(dx @ dx)
    n = len(dx) // 2
    freq = np.arange(-n, n + 1)
    coeff = np.exp(-2j * np.pi * freq[:, None] * times[:-1]) @ dx
    expected = np.sum((1 - abs(freq) / (n + 1)) * abs(coeff) ** 2) / (n + 1)
    assert vol.integrated_covariance(vol) == pytest.approx(expected)
    assert math.isfinite(vol.integrated_leverage())
    with pytest.raises(ValueError):
        sr.FmVol(x, times, 1, n_freq=20)
    assert vol.spot_variance([0.25, 0.75]).shape == (2,)
    np.testing.assert_allclose(vol.spot_covariance(vol, [0.5]), vol.spot_variance([0.5]))
    with pytest.raises(ValueError):
        sr.FmVol(x, times[::-1], 1.0)
    with pytest.raises(ValueError):
        vol.spot_variance([math.nan])
