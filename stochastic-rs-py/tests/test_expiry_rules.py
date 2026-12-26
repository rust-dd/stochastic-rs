"""The pricers at expiry, Kemna and Vorst's geometric Asian, and a barrier at zero volatility."""

import math

import pytest
import stochastic_rs as sr

QUERY = dict(k=100.0, r=0.05, q=0.02)


@pytest.mark.parametrize(
    "s, k, r, q, tau, v, call, put",
    [
        # The law of ln G integrated by mpmath at 50 digits.
        (100.0, 105.0, 0.05, 0.02, 0.75, 0.25, 3.1533660465714502, 7.2593885793044147),
        (110.0, 100.0, 0.03, 0.0, 2.0, 0.4, 18.307267848961415, 8.5437326880311886),
        # Haug (2007) 4.20.1 prints this put as 4.6922.
        (80.0, 85.0, 0.05, -0.03, 0.25, 0.2, 0.48188555462727999, 4.6922213122453357),
    ],
)
def test_the_geometric_asian_is_kemna_and_vorsts(s, k, r, q, tau, v, call, put):
    got = sr.AsianPricer(sigma=v).call_put(s, k, r, q, tau)
    assert got == pytest.approx((call, put), rel=1e-12)


@pytest.mark.parametrize("s", [90.0, 100.0, 110.0])
@pytest.mark.parametrize(
    "model, scale",
    [
        (sr.AsianPricer(sigma=0.25), 1.0),
        (sr.BjerksundStensland2002Pricer(sigma=0.25), 1.0),
        (sr.BachelierPricer(sigma=20.0), 1.0),
        (sr.QuantoPricer(sigma=0.2, r_f=0.05, sigma_fx=0.12, rho=0.3, fixed_rate=1.5), 1.5),
    ],
)
def test_an_expired_option_is_its_payoff_and_a_negative_maturity_nan(model, scale, s):
    call, put = model.call_put(s=s, tau=0.0, **QUERY)
    assert (call, put) == (scale * max(s - 100.0, 0.0), scale * max(100.0 - s, 0.0))
    assert all(math.isnan(x) for x in model.call_put(s=s, tau=-1.0, **QUERY))


def test_the_bachelier_vega_is_nan_at_expiry():
    assert math.isnan(sr.BachelierPricer(sigma=20.0).vega(s=110.0, tau=0.0, **QUERY))
    assert sr.BachelierPricer(sigma=20.0).vega(s=110.0, tau=1.0, **QUERY) > 0.0


def test_bsm_is_nan_for_a_spot_that_is_not_positive_before_expiry():
    assert all(math.isnan(x) for x in sr.BsmPricer(sigma=0.2).call_put(s=0.0, tau=1.0, **QUERY))
    assert sr.BsmPricer(sigma=0.2).call_put(s=0.0, tau=0.0, **QUERY) == (0.0, 100.0)


@pytest.mark.parametrize("s, k", [(0.0, 100.0), (-5.0, 100.0), (100.0, 0.0), (100.0, -5.0)])
@pytest.mark.parametrize(
    "model",
    [
        sr.BsmPricer(sigma=0.2),
        sr.AsianPricer(sigma=0.25),
        sr.BjerksundStensland2002Pricer(sigma=0.25),
        sr.QuantoPricer(sigma=0.2, r_f=0.05, sigma_fx=0.12, rho=0.3, fixed_rate=1.5),
    ],
)
def test_a_lognormal_pricer_is_nan_for_a_spot_or_strike_that_is_not_positive(model, s, k):
    assert all(math.isnan(x) for x in model.call_put(s=s, k=k, r=0.05, q=0.02, tau=1.0))
    assert not any(math.isnan(x) for x in model.call_put(s=s, k=k, r=0.05, q=0.02, tau=0.0))


def test_bachelier_prices_a_negative_spot_and_strike():
    call, put = sr.BachelierPricer(sigma=20.0).call_put(s=-5.0, k=-3.0, r=0.05, q=0.02, tau=1.0)
    assert call > 0.0 and put > 0.0


@pytest.mark.parametrize("barrier_type, h", [("up_in", 97.0), ("down_in", 103.0)])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_a_knocked_in_barrier_at_zero_volatility_with_its_forward_at_the_strike(barrier_type, h, option_type):
    pricer = sr.BarrierPricer(sigma=0.0, h=h, barrier_type=barrier_type, rebate=3.0)
    assert pricer.price(100.0, 100.0, 0.03, 0.03, 1.0, option_type) == 0.0


@pytest.mark.parametrize(
    "barrier_type, option_type, h, want",
    [
        # The path 100 e^{0.03 t} ends at 103.0454 and meets 102 at t* = ln(1.02) / 0.03.
        ("up_out", "call", 102.0, 3.0 * math.exp(-0.05 * math.log(1.02) / 0.03)),
        ("up_out", "call", 120.0, math.exp(-0.05) * (100.0 * math.exp(0.03) - 95.0)),
        ("up_in", "call", 102.0, math.exp(-0.05) * (100.0 * math.exp(0.03) - 95.0)),
        ("up_in", "put", 120.0, 3.0 * math.exp(-0.05)),
    ],
)
def test_a_barrier_at_zero_volatility_prices_its_deterministic_path(barrier_type, option_type, h, want):
    pricer = sr.BarrierPricer(sigma=0.0, h=h, barrier_type=barrier_type, rebate=3.0)
    assert pricer.price(100.0, 95.0, 0.05, 0.02, 1.0, option_type) == pytest.approx(want, rel=1e-12)
