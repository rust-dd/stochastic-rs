use super::*;

py_typed_process!(
  /// Forward and volatility with piecewise constant SABR coefficients between knots.
  PyMultifactorSabr, MultifactorSabr, "MultifactorSabr",
  sig: (f0, alpha0, knots, beta, rho, nu, n, t=None),
  params: (
    f0: f64,
    alpha0: f64,
    knots: Vec<f64>,
    beta: Vec<f64>,
    rho: Vec<f64>,
    nu: Vec<f64>,
    n: usize,
    t: Option<f64>,
  ),
  shape: |p| Some(&[2, p.n][..]),
  build: |F, src| {
    MultifactorSabr::new(
      Some(f0 as F),
      Some(alpha0 as F),
      knots.into_iter().map(|x| x as F).collect(),
      beta.into_iter().map(|x| x as F).collect(),
      rho.into_iter().map(|x| x as F).collect(),
      nu.into_iter().map(|x| x as F).collect(),
      n,
      t.map(|x| x as F),
      src,
    )
  },
);
