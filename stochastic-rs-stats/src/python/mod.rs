//! PyO3 wrappers for `stochastic-rs-stats`.
//!
//! Each class takes numpy arrays and answers a result object: a test's decision or an estimate.

#![cfg(feature = "python")]
#![allow(
  clippy::too_many_arguments,
  reason = "a constructor's arguments are its Python keyword signature"
)]

mod changepoint;
mod cointegration;
mod distfit;
mod evt;
mod garch;
mod hmm;
mod hurst;
mod mcmc;
mod misc;
mod mle;
mod normality;
mod realized;
mod stationarity;

pub use changepoint::PyCusum;
pub use changepoint::PyPelt;
pub use changepoint::PyPeriodogramFFT;
pub use cointegration::PyEngleGranger;
pub use cointegration::PyGranger;
pub use cointegration::PyJohansen;
pub use cointegration::PyVecm;
pub use distfit::PyGpdPwm;
pub use distfit::PyJohnsonSuFit;
pub use distfit::PySkewTFit;
pub use distfit::PyVarianceGammaFit;
pub use evt::PyGevFit;
pub use evt::PyGpdFit;
pub use evt::PyHillEstimator;
pub use evt::PyPotFit;
pub use evt::block_maxima;
pub use evt::mean_excess;
pub use garch::PyGarchFit;
pub use hmm::PyGaussianHmm;
pub use hurst::PyDfa;
pub use hurst::PyFdResult;
pub use hurst::PyFouEstimate;
pub use hurst::PyFukasawaHurst;
pub use hurst::PyGph;
pub use hurst::PyHiguchi;
pub use hurst::PyHurstResult;
pub use hurst::PyRescaledRange;
pub use hurst::PyVariations;
pub use hurst::PyVariogram;
pub use hurst::PyWavelet;
pub use hurst::PyWhittle;
pub use mcmc::random_walk_metropolis;
pub use misc::PyGaussianKDE;
pub use mle::PyHestonMLE;
pub use mle::PyHestonNMLECEKF;
pub use normality::PyAndersonDarling;
pub use normality::PyJarqueBera;
pub use normality::PyShapiroFrancia;
pub use realized::PyBNSJumpTest;
pub use realized::PyBipowerVariation;
pub use realized::PyEwmaVariance;
pub use realized::PyHarRv;
pub use realized::PyLeeMyklandJumpTest;
pub use realized::PyPreAveragedVariance;
pub use realized::PyRealizedKernel;
pub use realized::PyRealizedMoments;
pub use realized::PyTwoScaleRV;
pub use stationarity::PyADFTest;
pub use stationarity::PyERSTest;
pub use stationarity::PyKPSSTest;
pub use stationarity::PyLeybourneMcCabeTest;
pub use stationarity::PyPhillipsPerronTest;

/// A `StatsError` as the `ValueError` the wrappers raise.
pub(crate) fn stats_error(e: crate::StatsError) -> pyo3::PyErr {
  pyo3::exceptions::PyValueError::new_err(e.to_string())
}

type Series<'py> = numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>;
type Matrix<'py> = numpy::PyArrayLike2<'py, f64, numpy::AllowTypeChange>;

fn compute<T: Send>(
  py: pyo3::Python<'_>,
  f: impl FnOnce() -> pyo3::PyResult<T> + Send,
) -> pyo3::PyResult<T> {
  py.detach(|| stochastic_rs_distributions::python::value_error_on_panic(f))?
}
