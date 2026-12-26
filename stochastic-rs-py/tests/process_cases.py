"""Small process constructors for the Python surface and stream tests."""

import numpy as np

import stochastic_rs as sr


def _curve(t):
    return 0.02


def _surface(t, x):
    return 0.01


def _jump():
    return 0.1


CASES = {
    "Adg": lambda dtype=None: sr.Adg(
        _curve, _curve, [0.1], _curve, _curve, _curve, 9, 1, [0.1], seed=3, dtype=dtype
    ),
    "Agarch": lambda dtype=None: sr.Agarch(0.02, [0.1], [0.1], [0.7], 9, seed=3, dtype=dtype),
    "AitSahalia": lambda dtype=None: sr.AitSahalia(
        0.01, 0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 9, 1.0, seed=3, dtype=dtype
    ),
    "AlphaStableSubordinator": lambda dtype=None: sr.AlphaStableSubordinator(0.6, 1.0, 9, seed=3, dtype=dtype),
    "Ar": lambda dtype=None: sr.Ar([0.1], 0.1, 9, seed=3, dtype=dtype),
    "Arch": lambda dtype=None: sr.Arch(0.01, [0.05], 9, seed=3, dtype=dtype),
    "Arima": lambda dtype=None: sr.Arima([0.1], [0.1], 1, 0.1, 9, seed=3, dtype=dtype),
    "Bates": lambda dtype=None: sr.Bates(
        1.0, 0.0, 0.08, 2.0, 0.3, -0.5, _jump, 9, mu=0.03, s0=1.0, v0=0.04, seed=3, dtype=dtype
    ),
    "BatesSvj": lambda dtype=None: sr.BatesSvj(
        1.0, 0.03, 0.1, 0.08, 2.0, 0.3, -0.5, 9, mu=0.03, s0=1.0, v0=0.04, seed=3, dtype=dtype
    ),
    "Bergomi": lambda dtype=None: sr.Bergomi(0.2, 0.01, -0.3, 9, 0.04, 100.0, seed=3, dtype=dtype),
    "Bessel": lambda dtype=None: sr.Bessel(2.0, 9, 1.0, seed=3, dtype=dtype),
    "BilateralGamma": lambda dtype=None: sr.BilateralGamma(1.1, 2.0, 1.1, 2.0, 9, seed=3, dtype=dtype),
    "BilateralGammaMotion": lambda dtype=None: sr.BilateralGammaMotion(
        0.2, 1.1, 2.0, 1.1, 2.0, 9, seed=3, dtype=dtype
    ),
    "BlackKarasinski": lambda dtype=None: sr.BlackKarasinski(_curve, 0.5, 0.1, 9, 0.03, seed=3, dtype=dtype),
    "Bm": lambda dtype=None: sr.Bm(9, device="cpu", seed=3, dtype=dtype),
    "Bns": lambda dtype=None: sr.Bns(100.0, 0.04, 1.0, 0.03, 0.2, 1.0, 9, seed=3, dtype=dtype),
    "BrownianBridge": lambda dtype=None: sr.BrownianBridge(0.1, 9, seed=3, dtype=dtype),
    "BrownianBridgeQmc": lambda dtype=None: sr.BrownianBridgeQmc(8, 1.0, seed=3, dtype=dtype),
    "Cbms": lambda dtype=None: sr.Cbms(-0.1, 9, seed=3, dtype=dtype),
    "Cev": lambda dtype=None: sr.Cev(0.03, 0.2, 0.6, 9, 1.0, seed=3, dtype=dtype),
    "Cfbms": lambda dtype=None: sr.Cfbms(0.6, -0.1, 9, seed=3, dtype=dtype),
    "Cfgns": lambda dtype=None: sr.Cfgns(0.6, -0.1, 9, seed=3, dtype=dtype),
    "Cfou": lambda dtype=None: sr.Cfou(0.6, 0.4, 0.3, 0.2, 9, seed=3, dtype=dtype),
    "Cgmy": lambda dtype=None: sr.Cgmy(0.1, 2.0, 2.0, 0.6, 9, 16, seed=3, dtype=dtype),
    "Cgns": lambda dtype=None: sr.Cgns(-0.1, 9, seed=3, dtype=dtype),
    "Cheyette": lambda dtype=None: sr.Cheyette(_curve, 0.5, _surface, 9, seed=3, dtype=dtype),
    "Cir": lambda dtype=None: sr.Cir(1.0, 0.02, 0.1, 9, 0.02, seed=3, dtype=dtype),
    "Cir2F": lambda dtype=None: sr.Cir2F(
        (1.0, 0.02, 0.1, 0.01), (0.5, 0.03, 0.2, 0.01), _curve, 9, seed=3, dtype=dtype
    ),
    "CirPlusPlus": lambda dtype=None: sr.CirPlusPlus(1.0, 0.02, 0.1, _curve, 9, 0.02, seed=3, dtype=dtype),
    "Ckls": lambda dtype=None: sr.Ckls(0.02, 0.01, 0.1, 0.5, 9, 1.0, seed=3, dtype=dtype),
    "CompoundCustom": lambda dtype=None: sr.CompoundCustom(_jump, _jump, n=8, seed=3, dtype=dtype),
    "CompoundPoisson": lambda dtype=None: sr.CompoundPoisson(_jump, 1.0, n=8, seed=3, dtype=dtype),
    "Ctrw": lambda dtype=None: sr.Ctrw("exponential", 1.0, n=9, seed=3, dtype=dtype),
    "Cts": lambda dtype=None: sr.Cts(2.0, 2.0, 0.6, 9, 16, seed=3, dtype=dtype),
    "CustomJt": lambda dtype=None: sr.CustomJt(_jump, n=8, seed=3, dtype=dtype),
    "DisplacedDiffusion": lambda dtype=None: sr.DisplacedDiffusion(0.03, 0.2, 0.1, 9, 1.0, seed=3, dtype=dtype),
    "DoubleHeston": lambda dtype=None: sr.DoubleHeston(
        100, 0.04, 0.02, 1, 0.04, 0.2, -0.5, 2, 0.03, 0.1, -0.3, 0.01, 9, seed=3, dtype=dtype
    ),
    "DuffieKan": lambda dtype=None: sr.DuffieKan(
        0.5, 0.05, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 9, seed=3, dtype=dtype
    ),
    "DuffieKanJumpExp": lambda dtype=None: sr.DuffieKanJumpExp(
        0.5, 0.05, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 1.0, 0.1, 9, seed=3, dtype=dtype
    ),
    "Egarch": lambda dtype=None: sr.Egarch(-0.1, [0.1], [0.1], [0.5], 9, seed=3, dtype=dtype),
    "FbatesSvj": lambda dtype=None: sr.FbatesSvj(
        0.2, 0.01, 100, 0.04, 0.04, 1.0, 0.2, -0.5, 1, -0.02, 0.1, 9, seed=3, dtype=dtype
    ),
    "Fbm": lambda dtype=None: sr.Fbm(0.6, 9, seed=3, dtype=dtype),
    "Fbs": lambda dtype=None: sr.Fbs(0.6, 3, 5, 1.0, seed=3, dtype=dtype),
    "Fcir": lambda dtype=None: sr.Fcir(0.6, 1.0, 0.02, 0.1, 9, 0.02, seed=3, dtype=dtype),
    "FellerLogistic": lambda dtype=None: sr.FellerLogistic(0.3, 1.0, 0.1, 9, 0.2, seed=3, dtype=dtype),
    "FellerRoot": lambda dtype=None: sr.FellerRoot(0.1, 0.1, 0.1, 9, 0.2, seed=3, dtype=dtype),
    "Fgbm": lambda dtype=None: sr.Fgbm(0.6, 0.03, 0.2, 9, 1.0, seed=3, dtype=dtype),
    "Fgn": lambda dtype=None: sr.Fgn(0.6, 9, seed=3, dtype=dtype),
    "Fheston": lambda dtype=None: sr.Fheston(0.3, 0.04, 0.8, 0.1, 9, 0.04, seed=3, dtype=dtype),
    "Fjacobi": lambda dtype=None: sr.Fjacobi(0.6, 0.1, 0.9, 0.1, 9, 0.5, seed=3, dtype=dtype),
    "Fou": lambda dtype=None: sr.Fou(0.6, 0.5, 0.2, 0.1, 9, seed=3, dtype=dtype),
    "FouqueOu2D": lambda dtype=None: sr.FouqueOu2D(0.5, 0.2, 0.1, 0.03, 9, seed=3, dtype=dtype),
    "Fvasicek": lambda dtype=None: sr.Fvasicek(0.6, 0.5, 0.02, 0.1, 9, seed=3, dtype=dtype),
    "GammaSubordinator": lambda dtype=None: sr.GammaSubordinator(0.1, 1.0, 9, seed=3, dtype=dtype),
    "Garch": lambda dtype=None: sr.Garch(0.1, [0.2], [0.5], 9, seed=3, dtype=dtype),
    "GaussianPolynomialVolatility": lambda dtype=None: sr.GaussianPolynomialVolatility(
        ("exponential", 1.0, 1.0), [0.1, 0.2], 9, seed=3, dtype=dtype
    ),
    "Gbm": lambda dtype=None: sr.Gbm(0.03, 0.2, 9, 100.0, seed=3, dtype=dtype),
    "GbmIh": lambda dtype=None: sr.GbmIh(0.03, 0.2, 9, 100.0, seed=3, dtype=dtype),
    "GbmLog": lambda dtype=None: sr.GbmLog(mu=0.03, sigma=0.2, n=9, s0=100.0, seed=3, dtype=dtype),
    "GjrGarch": lambda dtype=None: sr.GjrGarch(0.02, [0.1], [0.1], [0.5], 9, seed=3, dtype=dtype),
    "Gn": lambda dtype=None: sr.Gn(9, seed=3, dtype=dtype),
    "Gompertz": lambda dtype=None: sr.Gompertz(0.5, 0.2, 0.01, 9, 0.2, seed=3, dtype=dtype),
    "Hawkes": lambda dtype=None: sr.Hawkes(1.0, 0.2, 0.5, n=8, seed=3, dtype=dtype),
    "HawkesJd": lambda dtype=None: sr.HawkesJd(
        0.03, 0.2, 1.0, 0.1, 0.5, -0.02, 0.1, 9, 1.0, seed=3, dtype=dtype
    ),
    "Heston": lambda dtype=None: sr.Heston(
        1.0, 0.04, 0.2, -0.5, 0.03, 9, 100.0, 0.04, device="cpu", seed=3, dtype=dtype
    ),
    "Heston2D": lambda dtype=None: sr.Heston2D(
        [1, 1], [0.04, 0.04], [0.01, 0.01], [0.04, 0.04], [1, 1], [0.2, 0.2], [0.0] * 6, 9, seed=3, dtype=dtype
    ),
    "HestonHullWhite2F": lambda dtype=None: sr.HestonHullWhite2F(
        1.0, 0.04, 0.2, _curve, 0.5, 0.01, 0.01, 0.8, np.eye(4), 9, 1.0, 0.04, seed=3, dtype=dtype
    ),
    "HestonLog": lambda dtype=None: sr.HestonLog(
        mu=0.03, kappa=1, theta=0.04, xi=0.2, rho=-0.5, n=9, s0=100, v0=0.04, seed=3, dtype=dtype
    ),
    "HestonSlv": lambda dtype=None: sr.HestonSlv(
        1.0, 0.04, 0.2, -0.5, 0.03, 0.7, _surface, 9, 100.0, 0.04, seed=3, dtype=dtype
    ),
    "HestonStochCorr": lambda dtype=None: sr.HestonStochCorr(
        0.01, 100, 0.04, 1, 0.04, 0.2, -0.2, 1, 0, 0.1, 0.1, 9, seed=3, dtype=dtype
    ),
    "Hjm": lambda dtype=None: sr.Hjm(
        _curve, _curve, _surface, _surface, _surface, _surface, _surface, 9, seed=3, dtype=dtype
    ),
    "Hkde": lambda dtype=None: sr.Hkde(
        0.01, 1.0, 0.04, 0.2, -0.5, 0.04, 1, 0.4, 3, 4, 9, 100, seed=3, dtype=dtype
    ),
    "HoLee": lambda dtype=None: sr.HoLee(0.01, 9, forward_curve=_curve, seed=3, dtype=dtype),
    "HullWhite": lambda dtype=None: sr.HullWhite(_curve, 0.5, 0.1, 9, seed=3, dtype=dtype),
    "HullWhite2F": lambda dtype=None: sr.HullWhite2F(
        _curve, 0.5, 0.01, 0.02, -0.3, 0.8, 9, seed=3, dtype=dtype
    ),
    "Hyperbolic": lambda dtype=None: sr.Hyperbolic(0.5, 0.2, 9, seed=3, dtype=dtype),
    "Hyperbolic2": lambda dtype=None: sr.Hyperbolic2(0.1, 0.5, 0.2, 0.03, 0.2, 9, seed=3, dtype=dtype),
    "IgSubordinator": lambda dtype=None: sr.IgSubordinator(0.2, 0.5, 9, seed=3, dtype=dtype),
    "InverseAlphaStableSubordinator": lambda dtype=None: sr.InverseAlphaStableSubordinator(
        0.6, 1.0, 9, u_steps=128, seed=3, dtype=dtype
    ),
    "Jacobi": lambda dtype=None: sr.Jacobi(0.1, 0.9, 0.1, 9, 0.5, seed=3, dtype=dtype),
    "JumpFou": lambda dtype=None: sr.JumpFou(0.6, 0.5, 0.02, 0.1, _jump, 1.0, 9, seed=3, dtype=dtype),
    "JumpFouCustom": lambda dtype=None: sr.JumpFouCustom(
        0.6, 0.5, 0.02, 0.1, _jump, _jump, 9, seed=3, dtype=dtype
    ),
    "Kimura": lambda dtype=None: sr.Kimura(0.5, 0.1, 9, 0.5, seed=3, dtype=dtype),
    "Kobol": lambda dtype=None: sr.Kobol(0.3, 0.5, 0.5, 2.0, 2.0, 0.6, 9, 16, seed=3, dtype=dtype),
    "Kou": lambda dtype=None: sr.Kou(0.03, 0.2, 1.0, 0.1, _jump, 9, 1.0, seed=3, dtype=dtype),
    "LevyDiffusion": lambda dtype=None: sr.LevyDiffusion(0.03, 0.2, _jump, 1.0, 9, 1.0, seed=3, dtype=dtype),
    "Lfsm": lambda dtype=None: sr.Lfsm(1.7, 0.0, 0.7, 0.2, 9, seed=3, dtype=dtype),
    "LiftedHeston": lambda dtype=None: sr.LiftedHeston(
        0.1, 100.0, 0.04, 1.0, 0.04, 0.2, -0.5, 0.03, 9, factors=4, seed=3, dtype=dtype
    ),
    "LinearSde": lambda dtype=None: sr.LinearSde(0.1, 0.1, 0.1, 9, seed=3, dtype=dtype),
    "Lmm": lambda dtype=None: sr.Lmm([0.0, 0.5, 1.0], [0.02, 0.03], [0.1, 0.2], 9, seed=3, dtype=dtype),
    "Logistic": lambda dtype=None: sr.Logistic(0.5, 0.1, 9, 0.1, seed=3, dtype=dtype),
    "Ma": lambda dtype=None: sr.Ma([0.1], 0.2, 9, seed=3, dtype=dtype),
    "Mcgns": lambda dtype=None: sr.Mcgns(np.eye(2), 9, seed=3, dtype=dtype),
    "Merton": lambda dtype=None: sr.Merton(0.03, 0.2, 1.0, 0.1, _jump, 9, 1.0, seed=3, dtype=dtype),
    "MjdLog": lambda dtype=None: sr.MjdLog(
        mu=0.03, sigma=0.2, lambda_=1.0, nu=0.0, omega=0.1, n=9, s0=100.0, seed=3, dtype=dtype
    ),
    "ModifiedCir": lambda dtype=None: sr.ModifiedCir(0.5, 0.1, 9, 1.0, seed=3, dtype=dtype),
    "MultiGbm": lambda dtype=None: sr.MultiGbm(
        [0.01, 0.02], [0.2, 0.2], np.eye(2), 9, [1.0, 2.0], seed=3, dtype=dtype
    ),
    "MultifactorHeston": lambda dtype=None: sr.MultifactorHeston(
        100, [0.02] * 3, [1] * 3, [0.02] * 3, [0.1] * 3, [-0.5] * 3, 0.03, 9, seed=3, dtype=dtype
    ),
    "MultifactorSabr": lambda dtype=None: sr.MultifactorSabr(
        1.0, 0.2, [0.5], [0.5, 0.5], [-0.1, -0.1], [0.2, 0.3], 9, seed=3, dtype=dtype
    ),
    "MultivariateHawkes": lambda dtype=None: sr.MultivariateHawkes(
        [1.0, 1.0], [[0.1, 0.2], [0.1, 0.2]], [[1, 1], [1, 1]], n=8, seed=3, dtype=dtype
    ),
    "Nig": lambda dtype=None: sr.Nig(0.01, 0.2, 0.1, 9, seed=3, dtype=dtype),
    "NonlinearSde": lambda dtype=None: sr.NonlinearSde(
        0.01, 0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 9, 1.0, seed=3, dtype=dtype
    ),
    "Ou": lambda dtype=None: sr.Ou(0.5, 0.2, 0.1, 9, seed=3, dtype=dtype),
    "Pearson": lambda dtype=None: sr.Pearson(0.5, 0.02, 0.1, 0.1, 0.1, 9, seed=3, dtype=dtype),
    "Poisson": lambda dtype=None: sr.Poisson(1.0, n=8, seed=3, dtype=dtype),
    "PoissonSubordinator": lambda dtype=None: sr.PoissonSubordinator(1.0, 9, seed=3, dtype=dtype),
    "Quadratic": lambda dtype=None: sr.Quadratic(0.1, 0.1, 0.1, 0.1, 9, seed=3, dtype=dtype),
    "RadialOu": lambda dtype=None: sr.RadialOu(0.5, 0.1, 9, 0.2, seed=3, dtype=dtype),
    "Rdts": lambda dtype=None: sr.Rdts(2.0, 2.0, 0.6, 9, 16, seed=3, dtype=dtype),
    "RegimeSwitchingDiffusion": lambda dtype=None: sr.RegimeSwitchingDiffusion(
        0.01, [[-0.1, 0.1], [0.3, -0.3]], [0.1, 0.2], 0, 9, 100.0, seed=3, dtype=dtype
    ),
    "RlBlackScholes": lambda dtype=None: sr.RlBlackScholes(0.1, 100.0, 0.03, 0.2, 9, seed=3, dtype=dtype),
    "RlFbm": lambda dtype=None: sr.RlFbm(0.15, 9, seed=3, dtype=dtype),
    "RlFou": lambda dtype=None: sr.RlFou(0.2, 0.5, 0.03, 0.1, 9, seed=3, dtype=dtype),
    "RlHeston": lambda dtype=None: sr.RlHeston(
        0.1, 100.0, 0.04, 1.5, 0.04, 0.3, -0.5, 0.03, 9, seed=3, dtype=dtype
    ),
    "RoughBergomi": lambda dtype=None: sr.RoughBergomi(
        0.1, 0.2, 0.01, -0.2, 9, 0.04, 100.0, seed=3, dtype=dtype
    ),
    "Sabr": lambda dtype=None: sr.Sabr(0.2, 0.6, -0.5, 9, 1.0, 0.1, seed=3, dtype=dtype),
    "Sarima": lambda dtype=None: sr.Sarima([0.1], [0.2], [0.1], [0.1], 0, 0, 2, 0.1, 9, seed=3, dtype=dtype),
    "SquaredBessel": lambda dtype=None: sr.SquaredBessel(2.0, 9, 1.0, seed=3, dtype=dtype),
    "Svcgmy": lambda dtype=None: sr.Svcgmy(
        2.0, 2.0, 0.6, 0.5, 0.1, 0.2, -0.2, 9, 16, v0=0.04, seed=3, dtype=dtype
    ),
    "TemperedStableSubordinator": lambda dtype=None: sr.TemperedStableSubordinator(
        0.6, 0.5, 1.0, 0.1, 9, seed=3, dtype=dtype
    ),
    "TengScp": lambda dtype=None: sr.TengScp(0.5, 0.1, 0.02, 0.1, 9, seed=3, dtype=dtype),
    "ThreeHalf": lambda dtype=None: sr.ThreeHalf(0.5, 0.1, 0.02, 9, 0.1, seed=3, dtype=dtype),
    "TransformedOu": lambda dtype=None: sr.TransformedOu(0.6, 0.1, 0.2, 0.3, "tanh", 9, seed=3, dtype=dtype),
    "VanEmmerich": lambda dtype=None: sr.VanEmmerich(0.6, 0.1, 0.2, 0.3, 9, seed=3, dtype=dtype),
    "Vasicek": lambda dtype=None: sr.Vasicek(0.5, 0.02, 0.1, 9, seed=3, dtype=dtype),
    "Verhulst": lambda dtype=None: sr.Verhulst(0.5, 1.0, 0.01, 9, 0.1, seed=3, dtype=dtype),
    "Vg": lambda dtype=None: sr.Vg(0.03, 0.2, 0.1, 9, seed=3, dtype=dtype),
    "Volterra": lambda dtype=None: sr.Volterra("fbm", 0.2, 9, seed=3, dtype=dtype),
    "VolterraSde": lambda dtype=None: sr.VolterraSde(
        ("fractional", 0.2, 12), _surface, _surface, 9, seed=3, dtype=dtype
    ),
    "VolterraSquareRoot": lambda dtype=None: sr.VolterraSquareRoot(
        ("gamma", 0.2, 0.3, 12), 1.5, 0.04, 0.1, 9, 0.04, seed=3, dtype=dtype
    ),
    "Wishart": lambda dtype=None: sr.Wishart(
        2.5, -np.eye(2), np.eye(2) * 0.1, np.eye(2), 9, seed=3, dtype=dtype
    ),
    "Wn": lambda dtype=None: sr.Wn(9, seed=3, dtype=dtype),
    "WuZhang": lambda dtype=None: sr.WuZhang(
        [0.125], [2.0], [0.0], [0.1], [0.03], [1.0], 1, 9, seed=3, dtype=dtype
    ),
}
