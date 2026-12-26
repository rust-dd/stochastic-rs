use super::*;

py_typed_process!(
  /// Joint spot, variance and stochastic correlation paths.
  PyHestonStochCorr, HestonStochCorr, "HestonStochCorr",
  sig: (r, s0, v0, kappa_v, mu_v, sigma_v, rho0, kappa_r, mu_r, sigma_r, rho2, n, t=None, boundary=None),
  params: (
    r: f64,
    s0: f64,
    v0: f64,
    kappa_v: f64,
    mu_v: f64,
    sigma_v: f64,
    rho0: f64,
    kappa_r: f64,
    mu_r: f64,
    sigma_r: f64,
    rho2: f64,
    n: usize,
    t: Option<f64>,
    boundary: Option<crate::python_params::PyVarianceBoundary>,
  ),
  shape: |p| Some(&[3, p.n][..]),
  build: |F, src| {
    HestonStochCorr::new(
      r as F,
      s0 as F,
      v0 as F,
      kappa_v as F,
      mu_v as F,
      sigma_v as F,
      rho0 as F,
      kappa_r as F,
      mu_r as F,
      sigma_r as F,
      rho2 as F,
      n,
      t.map(|x| x as F),
      src,
    )
    .with_boundary(crate::python_params::boundary(boundary))
  },
);
