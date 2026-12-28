"""Bivariate Clayton copula binding: theta-from-tau, seed-deterministic sampling, sample shape,
and samples that are valid uniforms on the unit square."""

from __future__ import annotations

import numpy as np
import pytest
import stochastic_rs as sr
from copula_cases import BIVARIATE, CORR, MULTIVARIATE


def _fitted_clayton(tau: float):
    c = sr.Clayton(tau=tau)
    c.compute_theta()
    return c


def test_clayton_reports_the_cell_in_the_supplied_view():
    data = np.array([[1.25, 0.3], [0.4, 0.5], [0.6, 0.7]])
    with pytest.raises(ValueError, match=r"column 1 holds 1\.25 at row 2"):
        sr.Clayton(theta=2.0).pdf(data[::-1, ::-1])


def test_clayton_seed_determinism():
    a = _fitted_clayton(0.5).sample(1000, seed=42)
    b = _fitted_clayton(0.5).sample(1000, seed=42)
    assert np.allclose(a, b)


def test_clayton_sample_shape():
    s = _fitted_clayton(0.5).sample(1000, seed=1)
    assert s.shape == (1000, 2)


def test_clayton_samples_are_uniform_marginals():
    s = _fitted_clayton(0.4).sample(20_000, seed=3)
    # Each margin should be ~Uniform(0,1): mean ≈ 0.5, all in (0,1).
    assert np.all(s > 0.0) and np.all(s < 1.0)
    assert abs(float(np.mean(s[:, 0])) - 0.5) < 0.02
    assert abs(float(np.mean(s[:, 1])) - 0.5) < 0.02


def test_clayton_distinct_seeds_differ():
    a = _fitted_clayton(0.5).sample(1000, seed=1)
    b = _fitted_clayton(0.5).sample(1000, seed=2)
    assert not np.allclose(a, b)


def test_clayton_positive_dependence():
    # Clayton with τ = 0.6 is strongly positively dependent: the empirical
    # Spearman correlation of the two margins must be clearly positive.
    s = _fitted_clayton(0.6).sample(20_000, seed=7)
    corr = np.corrcoef(s[:, 0], s[:, 1])[0, 1]
    assert corr > 0.5


def test_clayton_samples_finite():
    s = _fitted_clayton(0.3).sample(5000, seed=9)
    assert np.all(np.isfinite(s))


def test_bb1_bb7_fit_and_tails():
    truth = sr.Bb1(theta=0.8, delta=1.6)
    lower, upper = truth.tail_dependence()
    assert abs(lower - 2 ** (-1 / (0.8 * 1.6))) < 1e-12
    assert abs(upper - (2 - 2 ** (1 / 1.6))) < 1e-12
    raw = truth.sample(3000, seed=42)
    uv = sr.pseudo_observations(raw)
    assert uv.shape == (3000, 2) and uv.min() > 0 and uv.max() < 1
    assert np.allclose(np.sort(uv[:, 0]), np.arange(1, 3001) / 3001)
    fitted = sr.Bb1()
    fitted.fit(uv)
    assert abs(fitted.theta() - 0.8) < 0.25 and abs(fitted.delta() - 1.6) < 0.25
    assert np.all(fitted.pdf(uv[:10]) > 0) and np.all(np.diff(fitted.cdf(np.column_stack([np.linspace(0.1, 0.9, 5)] * 2))) > 0)
    bb7 = sr.Bb7(theta=1.7, delta=0.9)
    lo, up = bb7.tail_dependence()
    assert abs(up - (2 - 2 ** (1 / 1.7))) < 1e-12 and abs(lo - 2 ** (-1 / 0.9)) < 1e-12
    bb7.set_tau(0.4)
    theta = bb7.compute_theta()
    assert theta > 1.0


def test_copula_gof_separates_families():
    # The true-family p-value is uniform under the null: best of three data seeds.
    p_right = max(
        sr.copula_gof(
            "clayton", sr.pseudo_observations(_fitted_clayton(0.6).sample(600, seed=s)), replications=40, seed=100
        )[1]
        for s in (5, 6, 7)
    )
    uv = sr.pseudo_observations(_fitted_clayton(0.6).sample(600, seed=5))  # theta = 3
    stat_right, _ = sr.copula_gof("clayton", uv, replications=1, seed=100)
    stat_wrong, p_wrong = sr.copula_gof("gaussian", uv, replications=40, seed=100)
    assert p_right > 0.05 and p_wrong < 0.05
    assert stat_wrong > stat_right


def test_fit_vine_recovers_a_clayton_edge():
    uv = sr.pseudo_observations(_fitted_clayton(0.5).sample(2000, seed=7))  # theta = 2
    fit = sr.fit_vine(uv, structure="dvine", criterion="aic")
    assert fit["families"] == [["clayton"]]
    assert abs(fit["parameters"][0][0][0] - 2.0) < 0.3
    assert fit["parameter_count"] == 1 and fit["bic"] > fit["aic"]
    fit_c = sr.fit_vine(uv, structure="cvine", criterion="bic", families=["independence", "gaussian", "frank"])
    assert fit_c["families"][0][0] in ("gaussian", "frank")
    assert sorted(fit_c["order"]) == [0, 1]


def test_kendall_tau_b_matrix_and_empirical_copula_ranks():
    # (1,1,2,3) x (1,2,2,3): four concordant pairs, one tie per margin, so tau-b = 4 / sqrt(5 * 5)
    # = 0.8 (tau-a is 2/3).
    tied = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [3.0, 3.0]])
    tau = sr.kendall_tau_matrix(tied)
    assert abs(tau[0, 1] - 0.8) < 1e-15 and tau[0, 1] == tau[1, 0] and tau[0, 0] == tau[1, 1] == 1.0
    with pytest.raises(ValueError):
        sr.kendall_tau_matrix(tied[:1])

    ec = sr.EmpiricalCopula2D(np.array([3.0, 1.0, 2.0, 4.0]), np.array([10.0, 30.0, 20.0, 40.0]))
    ranks = ec.rank_data()
    # rank / (n + 1)
    assert np.array_equal(ranks, np.array([[0.6, 0.2], [0.2, 0.6], [0.4, 0.4], [0.8, 0.8]]))
    # C_n(0.5, 0.5): of the rank pairs (3,1), (1,3), (2,2), (4,4) only (2,2) lies at or below
    # (2.5, 2.5) of n + 1 = 5.
    assert np.mean((ranks[:, 0] <= 0.5) & (ranks[:, 1] <= 0.5)) == 0.25
    assert {tuple(row) for row in ec.sample(50, seed=3)} <= {tuple(row) for row in ranks}
    with pytest.raises(ValueError):
        sr.EmpiricalCopula2D(np.array([1.0, 2.0]), np.array([1.0]))


def test_pseudo_observations_share_mean_ranks_and_propagate_nan():
    # Tied values take the mean of their ranks (R's `rank`, scipy's `rankdata`), so row order cannot
    # change the result.
    a = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [3.0, 3.0]])
    ua, ub = sr.pseudo_observations(a), sr.pseudo_observations(a[[1, 0, 2, 3]])
    assert np.array_equal(ua, np.array([[0.3, 0.2], [0.3, 0.5], [0.6, 0.5], [0.8, 0.8]]))
    assert np.array_equal(ub, ua[[1, 0, 2, 3]])
    assert abs(sr.kendall_tau_matrix(ua)[0, 1] - 0.8) < 1e-15 and abs(sr.kendall_tau_matrix(ub)[0, 1] - 0.8) < 1e-15
    # A column holding a NaN is all NaN, at any size, and the other columns keep their ranks.
    holed = np.column_stack([np.arange(100.0), np.arange(100.0)[::-1]])
    holed[50, 0] = np.nan
    out = sr.pseudo_observations(holed)
    assert np.isnan(out[:, 0]).all() and np.array_equal(out[:, 1], np.arange(100, 0, -1) / 101)


def test_set_theta_replaces_a_pending_tau():
    clayton = sr.Clayton(tau=0.5)
    clayton.set_theta(4.0)
    assert abs(clayton.tau() - 2.0 / 3.0) < 1e-15
    assert abs(clayton.compute_theta() - 4.0) < 1e-12
    bb1 = sr.Bb1(tau=0.5, delta=1.5)
    bb1.set_theta(0.8)
    assert abs(bb1.tau() - 0.5) > 0.01 and abs(bb1.compute_theta() - 0.8) < 1e-12

@pytest.mark.parametrize("name, args", BIVARIATE.items())
def test_every_bivariate_family(name, args):
    model = getattr(sr, name)(*args)
    draws = model.sample(16, seed=87)
    np.testing.assert_array_equal(draws, model.sample(16, seed=87))
    assert draws.shape == (16, 2)
    assert np.all((draws > 0) & (draws < 1))
    points = [[0.35, 0.6], [0.8, 0.3]]
    assert np.all((model.cdf(points) >= 0) & (model.cdf(points) <= np.min(points, axis=1) + 1e-12))
    assert np.all(model.pdf(points) >= 0)
    assert model.rosenblatt(points).shape == (2, 2)
    assert len(model.tail_dependence()) == 2


@pytest.mark.parametrize("build", MULTIVARIATE.values(), ids=MULTIVARIATE.keys())
def test_every_multivariate_family(build):
    model = build()
    x = model.sample(24, seed=71)
    np.testing.assert_array_equal(x, model.sample(24, seed=71))
    assert x.shape == (24, 2)
    assert np.all((x > 0) & (x < 1))
    assert np.all(np.isfinite(model.log_pdf(x)))
    assert np.allclose(model.pdf(x), np.exp(model.log_pdf(x)))
    assert np.all((model.cdf(x[:2]) >= 0.0) & (model.cdf(x[:2]) <= 1.0))


@pytest.mark.parametrize("vine", [sr.CVine, sr.DVine, sr.RVine])
def test_vine_order_and_conditional_probabilities(vine):
    x = np.array([[0.2, 0.4, 0.8], [0.5, 0.9, 0.6]])
    assert np.array_equal(vine(3, order=[2, 0, 1]).rosenblatt(x), x[:, [2, 0, 1]])
    with pytest.raises(ValueError):
        vine(3, order=[0, 1, 1])
    c = vine(2, pairs=[[("gaussian", [0.6])]])
    pair = sr.GaussianCopula(0.6)
    np.testing.assert_allclose(c.rosenblatt(x[:, :2]), pair.rosenblatt(x[:, [1, 0]]))
    np.testing.assert_allclose(c.pdf(x[:, :2]), pair.pdf(x[:, :2]))


def test_nested_copula_preserves_structure_and_checks_child_parameters():
    root = sr.NacNode(0.5, [0], [sr.NacNode(1.0, [1, 2])])
    c = sr.NestedArchimedean("clayton", root, 3)
    assert c.dim == 3 and c.root.children[0].leaves == [1, 2]
    with pytest.raises(ValueError):
        sr.NestedArchimedean("clayton", sr.NacNode(1.5, [0], root.children), 3)


def test_failed_calls_preserve_domain_errors():
    for call in [
        lambda: sr.GaussianCopula(1.5), lambda: sr.TCopula(nu=-5),
        lambda: sr.MarshallOlkin(alpha=0.1), lambda: sr.TMultivariate(nu=0),
        lambda: sr.GaussianMultivariate([[1.0, 1.4], [1.4, 1.0]]),
        lambda: sr.DVine(2, pairs=[[("gaussian", [1.4])]]),
    ]:
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("corr", [None, CORR])
def test_multivariate_t_preserves_the_choice_to_fit_nu_after_pickle(corr):
    import pickle

    first = sr.TMultivariate(CORR, 2.5).sample(200, seed=7)
    second = sr.TMultivariate(CORR, 16.0).sample(200, seed=91)
    estimated = sr.TMultivariate(corr)
    fixed = sr.TMultivariate(corr, 4.0)
    assert estimated != fixed
    for model in (estimated, fixed):
        model.fit(first)
    assert fixed.nu == 4.0
    assert estimated.nu != 4.0
    reference = sr.TMultivariate()
    reference.fit(second)
    assert reference.nu != estimated.nu
    for model, expected in ((estimated, reference.nu), (fixed, 4.0)):
        restored = pickle.loads(pickle.dumps(model))
        assert restored == model
        restored.fit(second)
        assert restored.nu == pytest.approx(expected)
