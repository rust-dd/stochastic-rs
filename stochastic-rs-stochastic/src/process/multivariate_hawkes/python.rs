use super::*;

py_typed_process!(
  /// Arrival times by component. Each batch is a list of tuples of event arrays.
  PyMultivariateHawkes, MultivariateHawkes, "MultivariateHawkes",
  sig: (mu, alpha, beta, n=None, t_max=None),
  params: (
    mu: Vec<f64>,
    alpha: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
    beta: numpy::PyArrayLike2<'_, f64, numpy::AllowTypeChange>,
    n: Option<usize>,
    t_max: Option<f64>,
  ),
  shape: |p| None,
  build: |F, src| {
    let horizon = match crate::python_params::horizon_from_kwargs(n, t_max)? {
      Horizon::Events(n) => Horizon::Events(n),
      Horizon::Until(t) => Horizon::Until(t as F),
    };
    MultivariateHawkes::new(
      ndarray::Array1::from_iter(mu.into_iter().map(|x| x as F)),
      alpha.as_array().mapv(|x| x as F),
      beta.as_array().mapv(|x| x as F),
      horizon,
      src,
    )
  },
);
