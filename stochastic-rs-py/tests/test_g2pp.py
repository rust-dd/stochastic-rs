"""G2++ bond, swaption and rate option prices per unit notional."""

import math

import numpy as np
import pytest

import stochastic_rs as sr


def model():
    return sr.G2ppPricer(a=0.1, b=0.3, sigma=0.01, eta=0.015, rho=-0.65, phi=0.025)


def test_g2pp_term_structure_and_swaptions():
    p = model()
    assert p.zero_coupon_price(0.0) == 1.0
    times = np.array([1.5, 2.0, 2.9, 3.8, 5.0])
    accruals = [0.25, 0.5, 0.875, 0.91, 1.15]
    payer = p.price_swaption(direction="payer", strike=0.027, tau=1.25, coupon_times=times, accruals=accruals)
    receiver = p.price_swaption("Receiver", 0.027, 1.25, times.tolist(), accruals)
    assert payer == pytest.approx(0.007713226717555943, rel=0, abs=2e-14)
    assert receiver == pytest.approx(0.013065874208829762, rel=0, abs=2e-14)
    annuity = sum(d * p.zero_coupon_price(t) for d, t in zip(accruals, times))
    swap = p.zero_coupon_price(1.25) - p.zero_coupon_price(5.0) - 0.027 * annuity
    assert payer - receiver == pytest.approx(swap, rel=0, abs=2e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_g2pp_cap_and_floor_reset_today(dtype):
    p = model()
    times = np.array([0.25, 0.75, 1, 1.8, 3], dtype=dtype)
    accruals = np.array([0.25, 0.5, 0.25, 0.8, 1.2], dtype=dtype)
    cap = p.price_cap_floor(kind="cap", strike=0.02, start=0.0, coupon_times=times, accruals=accruals)
    floor = p.price_cap_floor("FLOOR", 0.02, 0.0, times, accruals)
    tol = 2e-14 if dtype == np.float64 else 2e-9
    assert cap == pytest.approx(0.01900592057335405, rel=0, abs=tol)
    assert floor == pytest.approx(0.004285607924883372, rel=0, abs=tol)


def test_g2pp_invalid_inputs():
    with pytest.raises(ValueError, match="sigma_x"):
        sr.G2ppPricer(0.1, 0.3, -0.01, 0.015, 0, 0.025)
    with pytest.raises(ValueError, match="rho"):
        sr.G2ppPricer(0.1, 0.3, 0.01, 0.015, math.nan, 0.025)
    p = model()
    with pytest.raises(ValueError, match="direction"):
        p.price_swaption("cap", 0.03, 1.0, [2.0], [1.0])
    with pytest.raises(ValueError, match="kind"):
        p.price_cap_floor("payer", 0.03, 1.0, [2.0], [1.0])
    assert math.isnan(p.price_swaption("payer", 0.03, 1.0, [2.0], []))
    assert math.isnan(p.price_cap_floor("floor", 0.03, 1.0, [1.0], [1.0]))
