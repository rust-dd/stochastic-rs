use pyo3::prelude::*;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
  use stochastic_rs_quant::python::PyAsianPricer;
  use stochastic_rs_quant::python::PyAssetOrNothingPricer;
  use stochastic_rs_quant::python::PyBachelierPricer;
  use stochastic_rs_quant::python::PyBarrierPricer;
  use stochastic_rs_quant::python::PyBatesFourier;
  use stochastic_rs_quant::python::PyBjerksundStensland2002Pricer;
  use stochastic_rs_quant::python::PyBsmCalibrator;
  use stochastic_rs_quant::python::PyBsmFourier;
  use stochastic_rs_quant::python::PyBsmPricer;
  use stochastic_rs_quant::python::PyCarrMadanPricer;
  use stochastic_rs_quant::python::PyCashOrNothingPricer;
  use stochastic_rs_quant::python::PyCgmyFourier;
  use stochastic_rs_quant::python::PyCirBond;
  use stochastic_rs_quant::python::PyCliquetPricer;
  use stochastic_rs_quant::python::PyCompoundPricer;
  use stochastic_rs_quant::python::PyCosEngine;
  use stochastic_rs_quant::python::PyDoubleBarrierPricer;
  use stochastic_rs_quant::python::PyDoubleHestonCalibrator;
  use stochastic_rs_quant::python::PyDoubleHestonFourier;
  use stochastic_rs_quant::python::PyDrawdownStats;
  use stochastic_rs_quant::python::PyEssviSurface;
  use stochastic_rs_quant::python::PyExpectedShortfall;
  use stochastic_rs_quant::python::PyFixedLookbackPricer;
  use stochastic_rs_quant::python::PyFloatingLookbackPricer;
  use stochastic_rs_quant::python::PyG2ppPricer;
  use stochastic_rs_quant::python::PyGapPricer;
  use stochastic_rs_quant::python::PyHestonAdiPricer;
  use stochastic_rs_quant::python::PyHestonCalibrator;
  use stochastic_rs_quant::python::PyHestonFourier;
  use stochastic_rs_quant::python::PyHestonPricer;
  use stochastic_rs_quant::python::PyHestonSlvCalibrationResult;
  use stochastic_rs_quant::python::PyHestonSlvCalibrator;
  use stochastic_rs_quant::python::PyHestonSlvPricer;
  use stochastic_rs_quant::python::PyHestonStochCorrPricer;
  use stochastic_rs_quant::python::PyHkdeCalibrator;
  use stochastic_rs_quant::python::PyHkdeFourier;
  use stochastic_rs_quant::python::PyHscmCalibrator;
  use stochastic_rs_quant::python::PyHscmMarketOption;
  use stochastic_rs_quant::python::PyHullWhiteBond;
  use stochastic_rs_quant::python::PyHullWhiteCallableBond;
  use stochastic_rs_quant::python::PyImpliedVolSurface;
  use stochastic_rs_quant::python::PyKirkSpreadPricer;
  use stochastic_rs_quant::python::PyKouFourier;
  use stochastic_rs_quant::python::PyLeverageSurface;
  use stochastic_rs_quant::python::PyLevyCalibrator;
  use stochastic_rs_quant::python::PyMarketSlice;
  use stochastic_rs_quant::python::PyMcBarrierPricer;
  use stochastic_rs_quant::python::PyMcEstimate;
  use stochastic_rs_quant::python::PyMerton1976Pricer;
  use stochastic_rs_quant::python::PyMertonJdFourier;
  use stochastic_rs_quant::python::PyNigFourier;
  use stochastic_rs_quant::python::PyQuantoPricer;
  use stochastic_rs_quant::python::PyRBergomiCalibrator;
  use stochastic_rs_quant::python::PySabrCalibrator;
  use stochastic_rs_quant::python::PySabrPricer;
  use stochastic_rs_quant::python::PySimpleChooserPricer;
  use stochastic_rs_quant::python::PySsviCalibrator;
  use stochastic_rs_quant::python::PySsviParams;
  use stochastic_rs_quant::python::PySuperSharePricer;
  use stochastic_rs_quant::python::PySviCalibrator;
  use stochastic_rs_quant::python::PySviRawParams;
  use stochastic_rs_quant::python::PySvjCalibrator;
  use stochastic_rs_quant::python::PyVaR;
  use stochastic_rs_quant::python::PyVarianceGammaFourier;
  use stochastic_rs_quant::python::PyVarianceSwapPricer;
  use stochastic_rs_quant::python::PyVasicekBond;

  m.add_class::<PyBsmPricer>()?;
  m.add_class::<PyBachelierPricer>()?;
  m.add_class::<PyHestonPricer>()?;
  m.add_class::<PyHestonAdiPricer>()?;
  m.add_class::<PyLeverageSurface>()?;
  m.add_class::<PyHestonSlvPricer>()?;
  m.add_class::<PySabrPricer>()?;
  m.add_class::<PyMerton1976Pricer>()?;
  m.add_class::<PyQuantoPricer>()?;
  m.add_class::<PyAsianPricer>()?;
  m.add_class::<PyBarrierPricer>()?;
  m.add_class::<PyCashOrNothingPricer>()?;
  m.add_class::<PyAssetOrNothingPricer>()?;
  m.add_class::<PyFloatingLookbackPricer>()?;
  m.add_class::<PyBjerksundStensland2002Pricer>()?;
  m.add_class::<PyVarianceSwapPricer>()?;
  m.add_class::<PyBsmFourier>()?;
  m.add_class::<PyHestonFourier>()?;
  m.add_class::<PyDoubleHestonFourier>()?;
  m.add_class::<PyHkdeFourier>()?;
  m.add_class::<PyVarianceGammaFourier>()?;
  m.add_class::<PyCgmyFourier>()?;
  m.add_class::<PyMertonJdFourier>()?;
  m.add_class::<PyKouFourier>()?;
  m.add_class::<PyNigFourier>()?;
  m.add_class::<PyBatesFourier>()?;
  m.add_class::<PyCarrMadanPricer>()?;
  m.add_class::<PyCosEngine>()?;
  m.add_class::<PyVasicekBond>()?;
  m.add_class::<PyCirBond>()?;
  m.add_class::<PyG2ppPricer>()?;
  m.add_class::<PyHullWhiteBond>()?;
  m.add_class::<PyHullWhiteCallableBond>()?;
  m.add_class::<PyMarketSlice>()?;
  m.add_class::<PyBsmCalibrator>()?;
  m.add_class::<PyHestonCalibrator>()?;
  m.add_class::<PyHestonSlvCalibrator>()?;
  m.add_class::<PyHestonSlvCalibrationResult>()?;
  m.add_class::<PySabrCalibrator>()?;
  m.add_class::<PySvjCalibrator>()?;
  m.add_class::<PyDoubleHestonCalibrator>()?;
  m.add_class::<PyLevyCalibrator>()?;
  m.add_class::<PySviRawParams>()?;
  m.add_class::<PySsviParams>()?;
  m.add_class::<PyCompoundPricer>()?;
  m.add_class::<PySimpleChooserPricer>()?;
  m.add_class::<PyCliquetPricer>()?;
  m.add_class::<PyGapPricer>()?;
  m.add_class::<PySuperSharePricer>()?;
  m.add_class::<PyFixedLookbackPricer>()?;
  m.add_class::<PyDoubleBarrierPricer>()?;
  m.add_class::<PyMcBarrierPricer>()?;
  m.add_class::<PyMcEstimate>()?;
  m.add_class::<stochastic_rs_quant::python::PyFmVol>()?;
  m.add_class::<stochastic_rs_quant::python::PyGbmMalliavinGreeks>()?;
  m.add_class::<stochastic_rs_quant::python::PyHestonMalliavinGreeks>()?;
  m.add_class::<stochastic_rs_quant::python::PyMtGreeks>()?;
  m.add_class::<stochastic_rs_quant::python::PyMtPayoff>()?;
  m.add_class::<PyKirkSpreadPricer>()?;
  m.add_class::<PyImpliedVolSurface>()?;
  m.add_class::<PySviCalibrator>()?;
  m.add_class::<PySsviCalibrator>()?;
  m.add_class::<PyEssviSurface>()?;
  m.add_class::<PyHkdeCalibrator>()?;
  m.add_class::<PyHestonStochCorrPricer>()?;
  m.add_class::<PyHscmMarketOption>()?;
  m.add_class::<PyHscmCalibrator>()?;
  m.add_class::<PyRBergomiCalibrator>()?;
  m.add_class::<PyVaR>()?;
  m.add_class::<PyExpectedShortfall>()?;
  m.add_class::<PyDrawdownStats>()?;

  use stochastic_rs_quant::python::PyAlmgrenChrissPlan;
  use stochastic_rs_quant::python::PyBlackKarasinskiSwaptionCalibrator;
  use stochastic_rs_quant::python::PyBusinessDayConvention;
  use stochastic_rs_quant::python::PyCalendar;
  use stochastic_rs_quant::python::PyCdoTranche;
  use stochastic_rs_quant::python::PyCdsIndex;
  use stochastic_rs_quant::python::PyCgmysvCalibrator;
  use stochastic_rs_quant::python::PyDayCount;
  use stochastic_rs_quant::python::PyDiscountCurve;
  use stochastic_rs_quant::python::PyExposureProfile;
  use stochastic_rs_quant::python::PyG2ppSwaptionCalibrator;
  use stochastic_rs_quant::python::PyHullWhiteSwapExposure;
  use stochastic_rs_quant::python::PyHullWhiteSwaptionCalibrator;
  use stochastic_rs_quant::python::PyKyleEquilibrium;
  use stochastic_rs_quant::python::PyMultiCurve;
  use stochastic_rs_quant::python::PyNelsonSiegel;
  use stochastic_rs_quant::python::PyOrderBook;
  use stochastic_rs_quant::python::PySabrCapletCalibrator;
  use stochastic_rs_quant::python::PySchedule;
  use stochastic_rs_quant::python::PyScheduleBuilder;
  use stochastic_rs_quant::python::PySurvivalCurve;
  use stochastic_rs_quant::python::PySvensson;
  use stochastic_rs_quant::python::PyZeroCouponInflationCurve;
  m.add_class::<PyAlmgrenChrissPlan>()?;
  m.add_class::<PyKyleEquilibrium>()?;
  m.add_class::<PyOrderBook>()?;
  m.add_class::<PyDiscountCurve>()?;
  m.add_class::<PySurvivalCurve>()?;
  m.add_class::<PyMultiCurve>()?;
  m.add_class::<PyCdsIndex>()?;
  m.add_class::<PyCdoTranche>()?;
  m.add_class::<PyExposureProfile>()?;
  m.add_class::<PyHullWhiteSwapExposure>()?;
  m.add_class::<PyHullWhiteSwaptionCalibrator>()?;
  m.add_class::<PyBlackKarasinskiSwaptionCalibrator>()?;
  m.add_class::<PyG2ppSwaptionCalibrator>()?;
  m.add_class::<PyNelsonSiegel>()?;
  m.add_class::<PySvensson>()?;
  m.add_class::<PyZeroCouponInflationCurve>()?;
  m.add_class::<PySabrCapletCalibrator>()?;
  m.add_class::<PyCgmysvCalibrator>()?;
  m.add_class::<PyDayCount>()?;
  m.add_class::<PyBusinessDayConvention>()?;
  m.add_class::<PyCalendar>()?;
  m.add_class::<PyScheduleBuilder>()?;
  m.add_class::<PySchedule>()?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::py_days_between,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::py_easter_sunday,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::py_imm_date,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::multi_period_kyle,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::roll_spread,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::effective_spread,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::corwin_schultz_spread,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::propagator_price_impact,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::ledoit_wolf_shrinkage,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::sample_covariance,
    m
  )?)?;
  m.add_function(pyo3::wrap_pyfunction!(
    stochastic_rs_quant::python::empirical_cvar,
    m
  )?)?;
  {
    use stochastic_rs_quant::python::PyFamaMacBeth;
    use stochastic_rs_quant::python::PyPairsStrategy;
    use stochastic_rs_quant::python::PyPca;
    m.add_class::<PyPca>()?;
    m.add_class::<PyFamaMacBeth>()?;
    m.add_class::<PyPairsStrategy>()?;
  }
  m.add_class::<stochastic_rs_quant::python::PyBlackKarasinskiSwaptionCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyBsmCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyCgmysvCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyDoubleHestonCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyG2ppSwaptionCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyHestonCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyHkdeCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyHscmCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyHullWhiteSwaptionCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyLevyCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyRBergomiCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PySabrCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PySabrCapletCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PySsviCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PySviCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PySvjCalibrationResult>()?;
  m.add_class::<stochastic_rs_quant::python::PyRoughHeston>()?;
  m.add_class::<stochastic_rs_quant::python::PyRoughHestonCalibrator>()?;
  m.add_class::<stochastic_rs_quant::python::PyRoughHestonCalibrationResult>()?;
  Ok(())
}
