use pyo3::prelude::*;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
  use stochastic_rs_stats::python;

  m.add_class::<python::PyADFTest>()?;
  m.add_class::<python::PyAndersonDarling>()?;
  m.add_class::<python::PyBNSJumpTest>()?;
  m.add_class::<python::PyBipowerVariation>()?;
  m.add_class::<python::PyCusum>()?;
  m.add_class::<python::PyDfa>()?;
  m.add_class::<python::PyERSTest>()?;
  m.add_class::<python::PyEngleGranger>()?;
  m.add_class::<python::PyEwmaVariance>()?;
  m.add_class::<python::PyFdResult>()?;
  m.add_class::<python::PyFouEstimate>()?;
  m.add_class::<python::PyFukasawaHurst>()?;
  m.add_class::<python::PyGarchFit>()?;
  m.add_class::<python::PyGaussianHmm>()?;
  m.add_class::<python::PyGaussianKDE>()?;
  m.add_class::<python::PyGevFit>()?;
  m.add_class::<python::PyGpdFit>()?;
  m.add_class::<python::PyGpdPwm>()?;
  m.add_class::<python::PyGph>()?;
  m.add_class::<python::PyGranger>()?;
  m.add_class::<python::PyHarRv>()?;
  m.add_class::<python::PyHestonMLE>()?;
  m.add_class::<python::PyHestonNMLECEKF>()?;
  m.add_class::<python::PyHiguchi>()?;
  m.add_class::<python::PyHillEstimator>()?;
  m.add_class::<python::PyHurstResult>()?;
  m.add_class::<python::PyJarqueBera>()?;
  m.add_class::<python::PyJohansen>()?;
  m.add_class::<python::PyJohnsonSuFit>()?;
  m.add_class::<python::PyKPSSTest>()?;
  m.add_class::<python::PyLeeMyklandJumpTest>()?;
  m.add_class::<python::PyLeybourneMcCabeTest>()?;
  m.add_class::<python::PyPelt>()?;
  m.add_class::<python::PyPeriodogramFFT>()?;
  m.add_class::<python::PyPhillipsPerronTest>()?;
  m.add_class::<python::PyPotFit>()?;
  m.add_class::<python::PyPreAveragedVariance>()?;
  m.add_class::<python::PyRealizedKernel>()?;
  m.add_class::<python::PyRealizedMoments>()?;
  m.add_class::<python::PyRescaledRange>()?;
  m.add_class::<python::PyShapiroFrancia>()?;
  m.add_class::<python::PySkewTFit>()?;
  m.add_class::<python::PyTwoScaleRV>()?;
  m.add_class::<python::PyVarianceGammaFit>()?;
  m.add_class::<python::PyVariations>()?;
  m.add_class::<python::PyVariogram>()?;
  m.add_class::<python::PyVecm>()?;
  m.add_class::<python::PyWavelet>()?;
  m.add_class::<python::PyWhittle>()?;
  m.add_function(pyo3::wrap_pyfunction!(python::block_maxima, m)?)?;
  m.add_function(pyo3::wrap_pyfunction!(python::mean_excess, m)?)?;
  m.add_function(pyo3::wrap_pyfunction!(python::random_walk_metropolis, m)?)?;
  Ok(())
}
