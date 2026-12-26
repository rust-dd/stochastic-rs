"""Small, deterministic examples for all exported pricing and calibration classes."""

from datetime import date

import numpy as np
import stochastic_rs as sr

HESTON = (0.04, 1.5, 0.04, 0.3, -0.7)
ROUGH = (*HESTON, 0.1)
G2 = (0.1, 0.3, 0.01, 0.015, -0.65)
QUOTES = [(1.0, 2.0, 0.22, 0.5, "payer"), (2.0, 2.0, 0.20, 0.5, "payer")]
STRIKES = [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0]
PRICES = [22.5, 14.5, 11.1, 8.4, 6.3, 4.5, 2.3]
RETURNS = [[1, 2, 1], [2, 5, 0], [3, 0, 2], [4, 2, 3]]
GRID = np.linspace(-0.5, 0.5, 21)


def _curve():
    return sr.DiscountCurve.from_zero_rates([0.5, 1, 5, 10], [0.03] * 4)


def _schedule():
    return sr.ScheduleBuilder(date(2024, 1, 15), date(2026, 1, 15))


def _slice():
    return sr.MarketSlice(STRIKES, PRICES, [True] * len(STRIKES), tau=1.0)


def _smile(theta):
    model = sr.SsviParams(-0.4, 0.6, 0.4)
    return (GRID, [model.total_variance(k, theta) for k in GRID], theta)


def _leverage():
    return sr.LeverageSurface([70, 130], [0.0, 1.0], [[1.0, 1.0], [1.0, 1.0]])


def _slv():
    strikes = np.linspace(80.0, 120.0, 9)
    times = [0.25, 0.5, 0.75, 1.0]
    calls = sr.HestonFourier(*HESTON).price(100, strikes, 0.02, 0.0, np.array(times)[:, None])
    return sr.HestonSlvCalibrator(
        100, 0.02, 0, strikes, times, calls, heston=HESTON, local_vol=np.full_like(calls, 0.2),
        n_particles=128, steps_per_year=8, seed=7,
    )


CASES = {
    "AlmgrenChrissPlan": lambda: sr.AlmgrenChrissPlan(1e6, 5.0, 5, 0.95, 2.5e-7, 2.5e-6, 1e-6),
    "AsianPricer": lambda: sr.AsianPricer(0.2),
    "AssetOrNothingPricer": lambda: sr.AssetOrNothingPricer(0.2),
    "BachelierPricer": lambda: sr.BachelierPricer(20.0),
    "BarrierPricer": lambda: sr.BarrierPricer(0.2, 130, "up_out"),
    "BatesFourier": lambda: sr.BatesFourier(*HESTON, 0.5, -0.05, 0.1),
    "BjerksundStensland2002Pricer": lambda: sr.BjerksundStensland2002Pricer(0.2),
    "BlackKarasinskiSwaptionCalibrator": lambda: sr.BlackKarasinskiSwaptionCalibrator(QUOTES, _curve(), 0.03, 0.03),
    "BsmCalibrator": lambda: sr.BsmCalibrator([_slice()], 100, 0.01),
    "BsmFourier": lambda: sr.BsmFourier(0.2),
    "BsmPricer": lambda: sr.BsmPricer(0.2),
    "BusinessDayConvention": lambda: sr.BusinessDayConvention("Following"),
    "Calendar": lambda: sr.Calendar("US"),
    "CarrMadanPricer": lambda: sr.CarrMadanPricer(),
    "CashOrNothingPricer": lambda: sr.CashOrNothingPricer(1, 0.2),
    "CdoTranche": lambda: sr.CdoTranche([(1, 0.4, 0.02)], 0, 0.03, 0.05, [1, 2, 3], 0.3),
    "CdsIndex": lambda: sr.CdsIndex([(1, 0.4, 0.02)], 0.01, 1e7, "2026-03-20", "2031-06-20"),
    "CgmyFourier": lambda: sr.CgmyFourier(0.4, 5, 10, 0.6),
    "CgmysvCalibrator": lambda: sr.CgmysvCalibrator([_slice()], 100, 0.01, 0),
    "CirBond": lambda: sr.CirBond(0.3, 0.04, 0.1),
    "CliquetPricer": lambda: sr.CliquetPricer(0.25, 100, 12),
    "CompoundPricer": lambda: sr.CompoundPricer(0.25, 5, 0.25, "call_on_put"),
    "CosEngine": lambda: sr.CosEngine(),
    "DayCount": lambda: sr.DayCount("Act360"),
    "DiscountCurve": _curve,
    "DoubleBarrierPricer": lambda: sr.DoubleBarrierPricer(0.25, 130, 70),
    "DoubleHestonCalibrator": lambda: sr.DoubleHestonCalibrator([_slice()], 100, 0.01),
    "DoubleHestonFourier": lambda: sr.DoubleHestonFourier(*HESTON, *HESTON),
    "DrawdownStats": lambda: sr.DrawdownStats([100, 95, 102]),
    "EssviSurface": lambda: sr.EssviSurface.calibrate([0.5, 1], [_smile(0.02), _smile(0.04)]),
    "ExpectedShortfall": lambda: sr.ExpectedShortfall([-0.03, 0, 0.02]),
    "ExposureProfile": lambda: sr.ExposureProfile.from_mtm([[1, 2], [-3, 0]], [0.25, 0.5]),
    "FamaMacBeth": lambda: sr.FamaMacBeth(RETURNS, [[1], [2], [1], [4]]),
    "FixedLookbackPricer": lambda: sr.FixedLookbackPricer(0.25),
    "FloatingLookbackPricer": lambda: sr.FloatingLookbackPricer(0.25),
    "G2ppPricer": lambda: sr.G2ppPricer(*G2, 0.03),
    "G2ppSwaptionCalibrator": lambda: sr.G2ppSwaptionCalibrator(QUOTES, _curve(), 0.03),
    "GapPricer": lambda: sr.GapPricer(110, 0.2),
    "HestonAdiPricer": lambda: sr.HestonAdiPricer(*HESTON),
    "HestonCalibrator": lambda: sr.HestonCalibrator([_slice()], 100, 0.01),
    "HestonFourier": lambda: sr.HestonFourier(*HESTON),
    "HestonPricer": lambda: sr.HestonPricer(*HESTON),
    "HestonSlvCalibrationResult": lambda: _slv().calibrate(),
    "HestonSlvCalibrator": _slv,
    "HestonSlvPricer": lambda: sr.HestonSlvPricer(1.5, 0.04, 0.3, -0.7, 0.04, 0.8, _leverage()),
    "HkdeCalibrator": lambda: sr.HkdeCalibrator([_slice()], 100, 0.01),
    "HkdeFourier": lambda: sr.HkdeFourier(*HESTON, 0.5, 0.4, 10, 5),
    "HscmCalibrator": lambda: sr.HscmCalibrator(100, [sr.HscmMarketOption(100, 1, 8.4, 0.01)]),
    "HscmMarketOption": lambda: sr.HscmMarketOption(100, 1, 8.4, 0.01),
    "HestonStochCorrPricer": lambda: sr.HestonStochCorrPricer(*HESTON, 2, -0.5, 0.1, 0.1),
    "HullWhiteBond": lambda: sr.HullWhiteBond.from_curve(_curve(), 0.3, 0.01),
    "HullWhiteCallableBond": lambda: sr.HullWhiteCallableBond(0.04, 0.3, 0.04, 0.01, 3.0, 36),
    "HullWhiteSwapExposure": lambda: sr.HullWhiteSwapExposure(0.1, 0.01, 1e6, [1, 2, 3]),
    "HullWhiteSwaptionCalibrator": lambda: sr.HullWhiteSwaptionCalibrator(QUOTES, _curve()),
    "ImpliedVolSurface": lambda: sr.ImpliedVolSurface.from_heston(sr.HestonFourier(*HESTON), 100, 0.01, 0, STRIKES, [0.5, 1]),
    "KirkSpreadPricer": lambda: sr.KirkSpreadPricer(0.2, 0.3, 0.4),
    "KouFourier": lambda: sr.KouFourier(0.2, 0.5, 0.4, 10, 5),
    "KyleEquilibrium": lambda: sr.KyleEquilibrium(1, 1),
    "LeverageSurface": _leverage,
    "LevyCalibrator": lambda: sr.LevyCalibrator([_slice()], 100, 0.01, 0, "vg"),
    "MarketSlice": _slice,
    "FmVol": lambda: sr.FmVol(np.sin(np.arange(32)), np.linspace(0, 1, 32), 1.0),
    "GbmMalliavinGreeks": lambda: sr.GbmMalliavinGreeks(0.2, 128, 9, seed=3),
    "HestonMalliavinGreeks": lambda: sr.HestonMalliavinGreeks(*HESTON, 128, 9, seed=3),
    "MtPayoff": lambda: sr.MtPayoff("digital_put_2d", strikes=[100, 100]),
    "MtGreeks": lambda: sr.MtGreeks(
        [(100.0, 0.04, 1.0, 0.04, 0.0, 0.0)] * 2, np.eye(2), 0.0, 1.0, 9, 0.01, 32, seed=3
    ),
    "McBarrierPricer": lambda: sr.McBarrierPricer(0.2, 130, "up_out", n_paths=32, n_steps=8, seed=3),
    "McEstimate": lambda: sr.McEstimate(0.5, 0.01, 256),
    "Merton1976Pricer": lambda: sr.Merton1976Pricer(0.25, 1, 0.4),
    "MertonJdFourier": lambda: sr.MertonJdFourier(0.2, 0.5, -0.05, 0.1),
    "MultiCurve": lambda: sr.MultiCurve(_curve()),
    "NelsonSiegel": lambda: sr.NelsonSiegel(0.03, -0.01, 0.01, 0.5),
    "NigFourier": lambda: sr.NigFourier(15, -5, 0.5),
    "OrderBook": lambda: sr.OrderBook(),
    "PairsStrategy": lambda: sr.PairsStrategy([2, 4, 5, 7], [1, 2, 3, 4]),
    "Pca": lambda: sr.Pca(RETURNS),
    "QuantoPricer": lambda: sr.QuantoPricer(0.2, 0.05, 0.12, 0.3, 1.5),
    "RBergomiCalibrator": lambda: sr.RBergomiCalibrator(100, 0.01, [(1.0, [90, 100, 110])]),
    "RoughHeston": lambda: sr.RoughHeston(*ROUGH),
    "RoughHestonCalibrator": lambda: sr.RoughHestonCalibrator([_slice()], 100, 0.01, 0),
    "SabrCalibrator": lambda: sr.SabrCalibrator(STRIKES, PRICES, 100, 0.01, 1),
    "SabrCapletCalibrator": lambda: sr.SabrCapletCalibrator(0.03, 1, 1, [0.02, 0.03, 0.04], [0.3, 0.25, 0.3]),
    "SabrPricer": lambda: sr.SabrPricer(0.2, 1, 0.4, -0.3),
    "Schedule": lambda: _schedule().build(),
    "ScheduleBuilder": _schedule,
    "SimpleChooserPricer": lambda: sr.SimpleChooserPricer(0.25, 0.5),
    "SsviCalibrator": lambda: sr.SsviCalibrator([_smile(0.02), _smile(0.04)]),
    "SsviParams": lambda: sr.SsviParams(-0.4, 0.6, 0.4),
    "SuperSharePricer": lambda: sr.SuperSharePricer(120, 0.25),
    "SurvivalCurve": lambda: sr.SurvivalCurve([1, 2], [0.02, 0.03]),
    "Svensson": lambda: sr.Svensson(0.03, -0.01, 0.01, 0.02, 0.5, 2),
    "SviCalibrator": lambda: sr.SviCalibrator(*_smile(0.04)[:2]),
    "SviRawParams": lambda: sr.SviRawParams(0.02, 0.1, -0.4, 0.05, 0.2),
    "SvjCalibrator": lambda: sr.SvjCalibrator([_slice()], 100, 0.01),
    "VaR": lambda: sr.VaR([-0.03, 0, 0.02]),
    "VarianceGammaFourier": lambda: sr.VarianceGammaFourier(0.2, -0.1, 0.2),
    "VarianceSwapPricer": lambda: sr.VarianceSwapPricer(),
    "VasicekBond": lambda: sr.VasicekBond(0.3, 0.04, 0.01),
    "ZeroCouponInflationCurve": lambda: sr.ZeroCouponInflationCurve([1, 2], [0.02, 0.03]),
}

for _model, _params in {
    "BlackKarasinskiSwaption": (0.1, 0.2),
    "Bsm": (0.2,),
    "Cgmysv": (0.5, 5.0, 4.0, 2.0, 0.04, 0.1, -0.3, 0.04),
    "DoubleHeston": HESTON * 2,
    "G2ppSwaption": G2,
    "Heston": HESTON,
    "Hkde": (*HESTON, 0.5, 0.4, 10, 5),
    "Hscm": (1.5, 0.04, 0.3, 0.04, 2, -0.5, 0.1, -0.7, 0.1),
    "HullWhiteSwaption": (0.3, 0.01),
    "Levy": (0.2, -0.1, 0.2),
    "RoughHeston": ROUGH,
    "Sabr": (0.2, 1, 0.4, -0.3),
    "SabrCaplet": (0.2, 1, 0.4, -0.3),
    "Ssvi": (-0.4, 0.6, 0.4),
    "Svi": (0.02, 0.1, -0.4, 0.05, 0.2),
    "Svj": (*HESTON, 0.5, -0.05, 0.1),
}.items():
    _name = _model + "CalibrationResult"
    CASES[_name] = lambda name=_name, params=_params: getattr(sr, name)(params, 1e-8, True)

CASES["RBergomiCalibrationResult"] = lambda: sr.RBergomiCalibrationResult((0.1, -0.7, 2, 0.04), 0.1, True, 0.01)
