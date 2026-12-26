use super::*;

py_typed_process!(
  /// Two correlated Heston assets, ordered as log-price and variance for each asset.
  PyHeston2D, Heston2D, "Heston2D",
  sig: (x0, v0, mu, theta, kappa, sigma, rho, n, t=None, boundary=None),
  params: (
    x0: [f64; 2],
    v0: [f64; 2],
    mu: [f64; 2],
    theta: [f64; 2],
    kappa: [f64; 2],
    sigma: [f64; 2],
    rho: [f64; 6],
    n: usize,
    t: Option<f64>,
    boundary: Option<crate::python_params::PyVarianceBoundary>,
  ),
  shape: |p| Some(&[4, p.n][..]),
  build: |F, src| {
    Heston2D::new(
      x0.map(|x| x as F),
      v0.map(|x| x as F),
      mu.map(|x| x as F),
      theta.map(|x| x as F),
      kappa.map(|x| x as F),
      sigma.map(|x| x as F),
      rho.map(|x| x as F),
      n,
      t.map(|x| x as F),
      crate::python_params::boundary(boundary),
      src,
    )
  },
);
