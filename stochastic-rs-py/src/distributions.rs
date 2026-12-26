use pyo3::prelude::*;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
  m.add_class::<stochastic_rs_distributions::alpha_stable::PyAlphaStable>()?;
  m.add_class::<stochastic_rs_distributions::beta::PyBeta>()?;
  m.add_class::<stochastic_rs_distributions::binomial::PyBinomial>()?;
  m.add_class::<stochastic_rs_distributions::cauchy::PyCauchy>()?;
  m.add_class::<stochastic_rs_distributions::chi_square::PyChiSquared>()?;
  m.add_class::<stochastic_rs_distributions::exp::PyExp>()?;
  m.add_class::<stochastic_rs_distributions::gamma::PyGamma>()?;
  m.add_class::<stochastic_rs_distributions::generalized_hyperbolic::PyGeneralizedHyperbolic>()?;
  m.add_class::<stochastic_rs_distributions::generalized_inverse_gauss::PyGig>()?;
  m.add_class::<stochastic_rs_distributions::geometric::PyGeometric>()?;
  m.add_class::<stochastic_rs_distributions::gev::PyGev>()?;
  m.add_class::<stochastic_rs_distributions::gpd::PyGpd>()?;
  m.add_class::<stochastic_rs_distributions::hypergeometric::PyHypergeometric>()?;
  m.add_class::<stochastic_rs_distributions::inverse_gauss::PyInverseGauss>()?;
  m.add_class::<stochastic_rs_distributions::johnson_su::PyJohnsonSu>()?;
  m.add_class::<stochastic_rs_distributions::lognormal::PyLogNormal>()?;
  m.add_class::<stochastic_rs_distributions::normal::PyNormal>()?;
  m.add_class::<stochastic_rs_distributions::normal_inverse_gauss::PyNormalInverseGauss>()?;
  m.add_class::<stochastic_rs_distributions::pareto::PyPareto>()?;
  m.add_class::<stochastic_rs_distributions::poisson::PyPoissonD>()?;
  m.add_class::<stochastic_rs_distributions::qmc::sobol::PySobolSeq>()?;
  m.add_class::<stochastic_rs_distributions::skew_t::PySkewT>()?;
  m.add_class::<stochastic_rs_distributions::studentt::PyStudentT>()?;
  m.add_class::<stochastic_rs_distributions::tempered_stable::PyTemperedStable>()?;
  m.add_class::<stochastic_rs_distributions::uniform::PyUniform>()?;
  m.add_class::<stochastic_rs_distributions::variance_gamma::PyVarianceGamma>()?;
  m.add_class::<stochastic_rs_distributions::weibull::PyWeibull>()?;
  Ok(())
}
