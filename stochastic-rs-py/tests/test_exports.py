"""Exercise every published constructor, factory and function on small inputs."""

from datetime import date
from functools import partial
import pickle

import numpy as np
import pytest
import stochastic_rs as sr
from copula_cases import BIVARIATE, MULTIVARIATE
from process_cases import CASES as PROCESSES
from quant_cases import CASES as QUANT

LAWS = {
    "AlphaStable": (1.5, 0.0, 1.0, 0.0), "Beta": (2, 3), "Binomial": (20, 0.3),
    "Cauchy": (0., 1.), "ChiSquared": (3,), "Exp": (1,), "Gamma": (2, 1),
    "GeneralizedHyperbolic": (0.5, 2, 0, 1, 0), "Gig": (0.5, 2, 2),
    "Geometric": (0.3,), "Gev": (0, 1, 0.2), "Gpd": (0, 1, 0.2),
    "Hypergeometric": (50, 20, 10), "InverseGauss": (1, 1),
    "JohnsonSu": (0, 1, 0, 1), "LogNormal": (0, 1), "Normal": (0, 1),
    "NormalInverseGauss": (2, 0, 1, 0), "Pareto": (1, 3),
    "PoissonDistribution": (2,), "SobolSeq": (3,), "SkewT": (5, 0.2),
    "StudentT": (5,), "TemperedStable": (0.6, 2, 1), "Uniform": (0, 1),
    "VarianceGamma": (0.2, 0.2, 0, 0), "Weibull": (1, 2),
}

_rng = np.random.default_rng(42)
X, Y = _rng.standard_normal((2, 256))
WALK = X.cumsum()
LEVELS = np.column_stack((WALK, 1.2 * WALK + Y))
UV = sr.Clayton(theta=2.0).sample(80, seed=3)
PRICES = 100 * np.exp(0.01 * WALK)
VAR = np.exp(-3.2 + 0.05 * Y)
DATA = {
    "AdfTest": (X,), "AndersonDarling": (X,), "BnsJumpTest": (X,),
    "BipowerVariation": (X,), "Cusum": (X, 0.5, 4), "Dfa": (),
    "ErsTest": (X,), "EngleGranger": tuple(LEVELS.T), "EwmaVariance": (X,),
    "GarchFit": (X,), "GaussianKde": (X, 0.3),
    "GaussianHmm": ([0.6, 0.4], [[0.8, 0.2], [0.3, 0.7]], [0, 1], [1, 1]),
    "GevFit": (X,), "GpdFit": (abs(X),), "GpdPwm": (abs(X),), "Gph": (),
    "Granger": (X, Y, 2), "HarRv": (VAR,), "HestonNmleCekf": (PRICES,),
    "Higuchi": (), "HillEstimator": (abs(X), 15), "JarqueBera": (X,),
    "Johansen": (LEVELS,), "JohnsonSuFit": (X,), "KpssTest": (X,),
    "LeeMyklandJumpTest": (X, 16), "LeybourneMcCabeTest": (X,),
    "Pelt": (X, 10), "PeriodogramFft": (X,), "PhillipsPerronTest": (X,),
    "PotFit": (X, 0.5), "PreAveragedVariance": (X, 0.5),
    "RealizedKernel": (X,), "RealizedMoments": (X,), "RescaledRange": (),
    "ShapiroFrancia": (X,), "SkewTFit": (X,), "TwoScaleRv": (PRICES, 8),
    "VarianceGammaFit": (X,), "Variations": (), "Variogram": (),
    "Vecm": (LEVELS,), "Wavelet": (), "Whittle": (),
    "NacNode": (0.5, [0, 1]), "EmpiricalCopula2D": (X, Y),
}

CLASSES = {
    **PROCESSES, **QUANT, **MULTIVARIATE,
    "FdResult": lambda: sr.Higuchi().estimate(WALK),
    "FouEstimate": lambda: sr.FouEstimate.v2(X, hurst_override=0.5),
    "FukasawaHurst": lambda: sr.FukasawaHurst.from_log_rv(Y, 1, 1 / 250),
    "HestonMle": lambda: sr.HestonMle.nmle(PRICES, VAR, 0.02),
    "HurstResult": lambda: sr.RescaledRange().estimate(X),
}
for name, args in (LAWS | DATA | BIVARIATE).items():
    CLASSES[name] = partial(getattr(sr, name), *args)

FUNCTIONS = {
    "probe_device": ("cpu",), "easter_sunday": (2025,), "imm_date": (2025, 3),
    "days_between": (date(2025, 1, 1), date(2025, 1, 3), sr.DayCount("Act360")),
    "multi_period_kyle": (1, 0.5, 3), "roll_spread": (PRICES,),
    "effective_spread": (PRICES, PRICES + 0.1),
    "corwin_schultz_spread": (PRICES + 1, PRICES - 1),
    "propagator_price_impact": (X,), "ledoit_wolf_shrinkage": (LEVELS,),
    "sample_covariance": (LEVELS,), "empirical_cvar": (X, 0.05),
    "copula_gof": ("clayton", UV, 1), "corr_to_tau": (0.4,), "fit_vine": (UV,),
    "kendall_tau_matrix": (LEVELS,), "pseudo_observations": (LEVELS,),
    "tau_matrix_to_corr_matrix": (np.eye(2),), "tau_to_corr": (0.2,),
    "block_maxima": (X, 16), "mean_excess": (X, [0.1, 0.2]),
    "random_walk_metropolis": ([0], lambda z: -0.5 * z[0] ** 2, [1.0], 5, 2),
}

if hasattr(sr, "HestonNn"):
    CLASSES.update(HestonNn=sr.HestonNn, RBergomiNn=sr.RBergomiNn, OneFactorNn=sr.OneFactorNn)
    CLASSES["SurrogateCalibrationResult"] = lambda: sr.SurrogateCalibrationResult([0.1], 0.0, 0.0, True, True, 2, "fitted")
    # Successful training, fitting and save/load are covered by test_ai.
    FUNCTIONS["calibrate_surrogate"] = (sr.HestonNn(), np.zeros(2))


def test_exhaustive_exports():
    assert set(CLASSES).isdisjoint(FUNCTIONS)
    assert set(sr.__all__) == set(CLASSES) | set(FUNCTIONS)


@pytest.mark.parametrize("name", sorted(CLASSES))
def test_public_type(name):
    value = CLASSES[name]()
    assert type(value) is getattr(sr, name)
    assert ("±" if name == "McEstimate" else name) in repr(value)
    restored = pickle.loads(pickle.dumps(value))
    assert type(restored) is type(value)
    assert restored == value


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_public_function(name):
    function = getattr(sr, name)
    if name == "calibrate_surrogate":
        with pytest.raises((ValueError, RuntimeError)):
            function(*FUNCTIONS[name])
    else:
        assert function(*FUNCTIONS[name]) is not None


@pytest.mark.parametrize("name", sorted(LAWS))
def test_law_pickle(name):
    original = getattr(sr, name)(*LAWS[name], seed=42)
    restored = pickle.loads(pickle.dumps(original))
    assert original == restored
    np.testing.assert_array_equal(original.sample(8), restored.sample(8))
