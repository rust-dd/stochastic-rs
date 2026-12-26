"""The exotic pricers' Python classes against their Rust values."""

import math

import pytest
import stochastic_rs as sr

LIBM = {"rel": 1e-12, "abs": 0.0}


@pytest.mark.parametrize(
    "barrier_type, option_type, plain, with_rebate",
    [
        ("up_in", "call", 8.99025449535496, 11.009446300496926),
        ("up_in", "put", 0.14288692243022005, 2.162078727572185),
        ("up_out", "call", 2.133507432703177, 2.987440430778903),
        ("up_out", "put", 8.083950125023785, 8.93788312309951),
        ("down_in", "call", 0.3854876045521558, 2.1726177751007674),
        ("down_in", "put", 7.055231729522353, 8.842361900070964),
        ("down_out", "call", 10.738274323505967, 11.83254742187439),
        ("down_out", "put", 1.1716053179316517, 2.2658784163000742),
    ],
)
def test_the_barrier_pricer_keeps_its_prices(barrier_type, option_type, plain, with_rebate):
    h = 130.0 if barrier_type.startswith("up") else 80.0
    query = (100.0, 100.0, 0.05, 0.02, 1.0, option_type)
    assert sr.BarrierPricer(0.25, h, barrier_type).price(*query) == pytest.approx(plain, **LIBM)
    assert sr.BarrierPricer(0.25, h, barrier_type, rebate=3.0).price(*query) == pytest.approx(with_rebate, **LIBM)


def test_the_double_barrier_pricer_keeps_its_prices():
    pinned = [
        ("call", 90.0, 1.0, 1.7990839293170673),
        ("call", 100.0, 1.0, 2.1200695605968036),
        ("call", 110.0, 0.25, 6.769301632410013),
        ("put", 90.0, 1.0, 4.1516621028716365),
        ("put", 100.0, 0.25, 4.448559533559411),
    ]
    for option_type, s, t, price in pinned:
        pricer = sr.DoubleBarrierPricer(0.25, 130.0, 70.0)
        assert pricer.price(s, 100.0, 0.05, 0.02, t, option_type) == pytest.approx(price, **LIBM), (option_type, s, t)
    for sigma, h_upper, price in [(1e-9, 108.32870687582458, 6.665563224788113), (1e-10, 108.32870677832874, 6.665564841963476)]:
        pricer = sr.DoubleBarrierPricer(sigma, h_upper, 70.0)
        assert pricer.price(100.0, 100.0, 0.05, -0.03, 1.0) == pytest.approx(price, rel=4.8e-16 / sigma, abs=0.0), sigma


def test_the_lookback_pricers_keep_their_prices():
    floating = sr.FloatingLookbackPricer
    fixed = sr.FixedLookbackPricer
    pinned = [
        (floating(0.25).price(100, 0.05, 0.02, 1), 19.29808796226954),
        (floating(0.25, s_min=90).price(100, 0.05, 0.02, 1), 20.83910394711078),
        (floating(0.25).price(100, 0.05, 0.02, 1, "put"), 19.418793165628067),
        (floating(0.25, s_max=110).price(100, 0.05, 0.02, 1, "put"), 20.878121871030842),
        (fixed(0.25).price(100, 90, 0.05, 0.02, 1), 31.828012291239318),
        (fixed(0.25, s_max=110).price(100, 105, 0.05, 0.02, 1), 19.018899629131397),
        (fixed(0.25).price(100, 110, 0.05, 0.02, 1, "put"), 25.91345732667257),
        (fixed(0.25, s_min=90).price(100, 95, 0.05, 0.02, 1, "put"), 13.18603194400309),
        (floating(0.25).price(100, 0.05, 0.05, 1), 17.537359445903526),
    ]
    for actual, price in pinned:
        assert actual == pytest.approx(price, **LIBM)


def test_the_chooser_compound_and_cliquet_pricers_keep_their_prices():
    haug = sr.SimpleChooserPricer(0.25, 0.25)
    assert haug.price(50, 50, 0.08, 0.0, 0.5) == pytest.approx(6.10707749816234, **LIBM)
    with_yield = sr.SimpleChooserPricer(0.3, 0.4)
    assert with_yield.price(100, 95, 0.05, 0.02, 1) == pytest.approx(19.398120558726195, **LIBM)
    for compound_type, price in [
        ("call_on_call", 6.5922904220493415),
        ("call_on_put", 3.856686630328778),
        ("put_on_call", 0.40641749646062775),
        ("put_on_put", 0.5677385853441723),
    ]:
        assert sr.CompoundPricer(0.25, 5, 0.25, compound_type).price(100, 100, 0.05, 0.02, 1) == pytest.approx(price, **LIBM)
    for floor, cap, price in [
        (None, None, 2.8859742821983847),
        (0.0, None, 34.69196090198439),
        (None, 0.04, -13.683474058824492),
        (-0.01, 0.04, 12.670379765513067),
    ]:
        pricer = sr.CliquetPricer(0.25, 100.0, 12, local_floor=floor, local_cap=cap)
        assert pricer.price(0.04, 0.01, 1) == pytest.approx(price, **LIBM)


def test_the_variance_swap_pricer_keeps_its_strikes():
    swap = sr.VarianceSwapPricer()
    assert swap.forward(100, 0.05, 0.02, 0.5) == pytest.approx(101.51130646157189, **LIBM)
    assert swap.fair_strike_bsm(0.2) == pytest.approx(0.04, **LIBM)
    assert swap.fair_strike_heston(0.04, 1.5, 0.06, 0.5) == pytest.approx(0.04592977473976039, **LIBM)
    strikes = [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0]
    otm = [0.02, 0.11, 0.48, 1.57, 5.2, 2.31, 0.83, 0.25, 0.07]
    assert swap.fair_strike_replication(strikes, otm, 100, 0.05, 0.02, 0.5) == pytest.approx(0.043994906076447834, **LIBM)


@pytest.mark.parametrize(
    "build",
    [
        lambda sigma: sr.BarrierPricer(sigma, 130, "up_out"),
        lambda sigma: sr.DoubleBarrierPricer(sigma, 130, 70),
        lambda sigma: sr.FloatingLookbackPricer(sigma),
        lambda sigma: sr.FixedLookbackPricer(sigma),
        lambda sigma: sr.SimpleChooserPricer(sigma, 0.4),
        lambda sigma: sr.CompoundPricer(sigma, 5, 0.25, "coc"),
        lambda sigma: sr.CliquetPricer(sigma, 100, 12),
    ],
)
def test_an_exotic_pricer_takes_a_finite_non_negative_volatility(build):
    build(0.0)
    for sigma in (-0.25, math.inf, math.nan):
        with pytest.raises(ValueError, match=r"sigma must satisfy `sigma\.is_finite\(\) && sigma >= 0\.0`"):
            build(sigma)


def test_an_exotic_pricer_at_zero_volatility_prices_its_deterministic_limit_or_nan():
    chooser = sr.SimpleChooserPricer(0.0, 0.5)
    assert chooser.price(100, 100, 0.05, 0.02, 1) == pytest.approx(2.896924880604118, **LIBM)
    floored = sr.CliquetPricer(0.0, 100.0, 12, local_floor=0.0)
    assert floored.price(0.04, 0.01, 1) == pytest.approx(2.8859742821983847, **LIBM)
    corridor = sr.DoubleBarrierPricer(0.0, 130, 70)
    assert corridor.price(100, 100, 0.05, 0.02, 1) == pytest.approx(2.896924880604118, **LIBM)
    barrier = sr.BarrierPricer(0.0, 130, "up_out")
    assert barrier.price(100, 100, 0.05, 0.02, 1) == pytest.approx(2.896924880604118, **LIBM)
    for price in [
        sr.FloatingLookbackPricer(0.0).price(100, 0.05, 0.02, 1),
        sr.CompoundPricer(0.0, 5, 0.25, "coc").price(100, 100, 0.05, 0.02, 1),
    ]:
        assert math.isnan(price)


def test_a_breached_or_expired_barrier_pays_out_and_a_query_outside_the_domain_is_nan():
    knocked_out = sr.BarrierPricer(0.2, 80, "down_out")
    assert knocked_out.price(75, 100, 0.05, 0.0, 0.5, "put") == 0.0
    assert knocked_out.price(75, 100, 0.05, 0.0, 0.0, "put") == 0.0
    up_out = sr.BarrierPricer(0.25, 130, "up_out", rebate=3)
    assert up_out.price(135, 100, 0.05, 0.02, 1) == 3.0
    knocked_in = sr.BarrierPricer(0.25, 80, "down_in")
    query = (75, 100, 0.05, 0.02, 1)
    assert knocked_in.price(*query) == pytest.approx(sr.BsmPricer(0.25).price(*query), **LIBM)
    for barrier_type, option_type, rebate, payoff in [
        ("up_in", "call", 3.0, 3.0),
        ("up_out", "put", 0.0, 0.0),
        ("down_out", "call", 0.0, 0.0),
    ]:
        h = 130.0 if barrier_type.startswith("up") else 80.0
        pricer = sr.BarrierPricer(0.25, h, barrier_type, rebate)
        assert pricer.price(100, 100, 0.05, 0.02, 0, option_type) == payoff
    for t in (-1.0, math.nan):
        assert math.isnan(sr.BarrierPricer(0.25, 130, "up_out").price(100, 100, 0.05, 0.02, t))
        assert math.isnan(sr.DoubleBarrierPricer(0.25, 130, 70).price(100, 100, 0.05, 0.02, t))
        assert math.isnan(sr.FloatingLookbackPricer(0.25).price(100, 0.05, 0.02, t))


def test_the_double_barrier_and_the_lookbacks_pay_out_at_expiry():
    assert sr.DoubleBarrierPricer(0.25, 130, 70).price(110, 100, 0.05, 0.02, 0) == 10.0
    assert sr.DoubleBarrierPricer(0.25, 130, 70).price(90, 100, 0.05, 0.02, 0, "put") == 10.0
    assert sr.DoubleBarrierPricer(0.25, 130, 70).price(140, 100, 0.05, 0.02, 1) == 0.0
    assert sr.DoubleBarrierPricer(0.25, 130, 70).price(60, 100, 0.05, 0.02, 1, "put") == 0.0
    assert sr.FloatingLookbackPricer(0.25).price(100, 0.05, 0.02, 0) == 0.0
    assert sr.FixedLookbackPricer(0.25).price(100, 90, 0.05, 0.02, 0) == 10.0
    assert sr.FixedLookbackPricer(0.25).price(100, 110, 0.05, 0.02, 0, "put") == 10.0


def test_the_variance_swap_strikes_are_nan_for_a_maturity_outside_their_domain():
    strikes = [90.0, 100.0, 110.0]
    for t in (0.0, -1.0, math.nan):
        assert math.isnan(sr.VarianceSwapPricer.fair_strike_replication(strikes, [1.0, 2.0, 1.0], 100, 0.05, 0.02, t))
    assert math.isnan(sr.VarianceSwapPricer.fair_strike_heston(0.04, 1.5, 0.06, -1.0))
    assert sr.VarianceSwapPricer.fair_strike_heston(0.04, 1.5, 0.06, 0.0) == 0.04


def test_the_cliquet_and_the_simple_chooser_pay_out_at_expiry_and_a_query_outside_the_domain_is_nan():
    assert sr.CliquetPricer(0.25, 100, 12, local_floor=0.0).price(0.04, 0.01, 0) == 0.0
    assert sr.CliquetPricer(0.25, 100, 12, local_floor=0.01).price(0.04, 0.01, 0) == 100.0 * 12.0 * 0.01
    assert math.isnan(sr.CliquetPricer(0.25, 100, 12).price(0.04, 0.01, -1))
    assert sr.SimpleChooserPricer(0.25, 0).price(110, 100, 0.05, 0.02, 0) == 10.0
    assert sr.SimpleChooserPricer(0.25, 0).price(100, 100, 0.05, 0.02, 0) == 0.0
    for t1, t in [(0.0, -1.0), (0.5, 0.0), (1.5, 1.0), (-0.1, 1.0)]:
        assert math.isnan(sr.SimpleChooserPricer(0.25, t1).price(100, 100, 0.05, 0.02, t))
    for t1, t2 in [(0.25, 0.1), (0.25, math.nan), (-0.25, 1.0)]:
        assert math.isnan(sr.CompoundPricer(0.25, 5, t1, "coc").price(100, 100, 0.05, 0.02, t2))
    assert math.isnan(sr.VarianceSwapPricer.fair_strike_replication([90, 100, 110], [1, 2, 1], 0, 0.05, 0.02, 0.5))
    assert math.isnan(sr.FixedLookbackPricer(0.25, s_max=math.nan).price(100, 90, 0.05, 0.02, 1))
    assert math.isnan(sr.BarrierPricer(0.25, math.nan, "up_out").price(100, 100, 0.05, 0.02, 0))
    assert math.isnan(sr.DoubleBarrierPricer(0.25, 130, math.nan).price(110, 100, 0.05, 0.02, 0))


def test_a_compound_decided_at_0_prices_its_exercise_value():
    call_on_call = sr.CompoundPricer(0.25, 5, 0, "coc")
    assert call_on_call.price(100, 100, 0.05, 0.02, 1) == pytest.approx(6.123761928058123, **LIBM)
    assert sr.CompoundPricer(0.25, 5, 0, "pop").price(100, 100, 0.05, 0.02, 1) == 0.0
    assert sr.CompoundPricer(0.25, 5, 0, "pop").price(110, 100, 0.05, 0.02, 0) == 5.0


def test_the_exotics_answer_at_their_edges():
    assert sr.VarianceSwapPricer.fair_strike_heston(0.04, 0.0, 0.04, math.inf) == 0.04
    assert math.isnan(sr.VarianceSwapPricer.fair_strike_heston(0.04, math.nan, 0.04, 1.0))
    deciding_now = sr.SimpleChooserPricer(0.25, 0)
    assert deciding_now.price(100, 100, 0.03, 0.03, 1) == pytest.approx(9.653647626602911, **LIBM)
    assert sr.DoubleBarrierPricer(0.25, 130, 70).price(0, 100, 0.05, 0.02, 0) == 0.0
    expired_put = sr.FixedLookbackPricer(0.25)
    assert expired_put.price(0, 100, 0.05, 0.02, 0, "put") == 100.0
    assert sr.SimpleChooserPricer(0.25, 0).price(0, 100, 0.05, 0.02, 0) == 100.0
    assert math.isnan(sr.SimpleChooserPricer(0.25, 0).price(0, 100, 0.05, 0.02, 1))
    assert sr.CompoundPricer(0.25, 5, 0, "poc").price(0, 100, 0.05, 0.02, 0) == 5.0
    assert math.isnan(sr.CompoundPricer(0.25, 5, 0, "poc").price(0, 100, 0.05, 0.02, 1))


def test_the_mc_barrier_pricer_sees_q_and_replays_its_seed():
    seeded = sr.McBarrierPricer(0.2, 130, "up_out", n_paths=4_000, n_steps=64, seed=11)
    args = (100.0, 100.0, 0.03, 0.0, 1.0)
    first, second = seeded.price(*args), seeded.price(*args)
    assert (first.mean, first.std_err, first.n_samples) == (second.mean, second.std_err, 4_000)
    assert first.mean == sr.McBarrierPricer(0.2, 130, "up_out", n_paths=4_000, n_steps=64, seed=11).price(*args).mean
    assert first.mean != sr.McBarrierPricer(0.2, 130, "up_out", n_paths=4_000, n_steps=64, seed=12).price(*args).mean
    # Broadie, Glasserman & Kou (1997)
    shifted = 130.0 * math.exp(0.5826 * 0.2 * math.sqrt(1.0 / 64))
    for q in (0.0, 0.04):
        estimate = seeded.price(100, 100, 0.03, q, 1)
        closed = sr.BarrierPricer(0.2, shifted, "up_out").price(100, 100, 0.03, q, 1)
        assert abs(estimate.mean - closed) < 4.0 * estimate.std_err + 0.1
    assert seeded.price(100, 100, 0.03, 0.04, 1).mean < first.mean
    assert sr.McBarrierPricer(0.2, 130, "up_out", n_paths=500, n_steps=16).price(*args).n_samples == 500
    with pytest.raises(ValueError, match="n_paths must satisfy `n_paths >= 1`"):
        sr.McBarrierPricer(0.2, 130, "up_out", n_paths=0)
