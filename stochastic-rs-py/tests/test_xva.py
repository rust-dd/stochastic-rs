"""Swap exposures and the curves used for credit valuation."""

import numpy as np
import pytest
import stochastic_rs as sr


def test_a_swap_exposure_without_a_fixed_rate_is_at_par_and_a_nan_one_raises():
    curve = sr.DiscountCurve.from_zero_rates(np.array([0.5, 1.0, 5.0, 10.0]), np.full(4, 0.03), interp="log_df")
    times = [1.0, 2.0, 3.0, 4.0, 5.0]
    at_par = sr.HullWhiteSwapExposure(0.1, 0.01, 1e6, times)
    fixed = sr.HullWhiteSwapExposure(0.1, 0.01, 1e6, times, fixed_rate=at_par.par_rate(curve))
    epe = [swap.profile(curve, paths=64, seed=3).epe() for swap in (at_par, fixed)]
    assert np.array_equal(epe[0], epe[1]) and max(epe[0]) > 0.0
    with pytest.raises(ValueError, match="fixed_rate must satisfy `fixed_rate.is_finite\\(\\)`, got fixed_rate = NaN"):
        sr.HullWhiteSwapExposure(0.1, 0.01, 1e6, times, fixed_rate=float("nan"))
    with pytest.raises(ValueError, match="payment_times\\[0\\].is_finite"):
        sr.HullWhiteSwapExposure(0.1, 0.01, 1e6, [float("inf")])


@pytest.mark.parametrize(
    ("factory", "times", "values"),
    [
        (sr.SurvivalCurve, [2, 1], [0.01, 0.1]),
        (sr.SurvivalCurve, [1, 2], [0.01, -0.01]),
        (sr.SurvivalCurve, [1, 2], [0.01]),
        (sr.SurvivalCurve.from_survival_probs, [1, 2], [0.8, 0.9]),
        (sr.SurvivalCurve.from_survival_probs, [0, 2], [0.9, 0.8]),
        (sr.SurvivalCurve.from_survival_probs, [1, 1], [0.9, 0.8]),
        (sr.SurvivalCurve.from_survival_probs, [1], [0.9, 0.8]),
        (sr.SurvivalCurve.from_default_probs, [1, 2], [0.2, 0.1]),
        (sr.SurvivalCurve.from_default_probs, [0, 2], [1e-20, 0.1]),
        (sr.SurvivalCurve.from_default_probs, [1, 2], [0.1]),
        (sr.DiscountCurve.from_zero_rates, [1, 2], [0.02]),
        (sr.DiscountCurve.from_zero_rates, [1], [0.02, 0.03]),
    ],
)
def test_credit_curves_reject_invalid_pillars(factory, times, values):
    with pytest.raises(ValueError):
        factory(times, values)


def test_flat_survival_interval_has_no_cva_even_with_negative_rates():
    discount = sr.DiscountCurve.from_zero_rates([1, 2], [-0.01, -0.02])
    assert discount.discount_factor(2) > discount.discount_factor(1) > 1
    profile = sr.ExposureProfile.from_mtm(np.array([[0.0, 100.0]]), [1, 2], quantile=0.95)
    curve = sr.SurvivalCurve.from_survival_probs([0, 1, 2], [1.0, 0.8, 0.8])
    assert curve.conditional_default_probability(1, 2) == 0
    assert profile.cva(curve, discount, 0.6) == 0
