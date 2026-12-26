use super::LiftedHeston;

py_process_2x1d!(PyLiftedHeston, LiftedHeston, "LiftedHeston",
  sig: (hurst, s0, v0, kappa, theta, nu, rho, mu, n, t=None, factors=20, ratio=2.5, seed=None, dtype=None),
  params: (hurst: f64, s0: f64, v0: f64, kappa: f64, theta: f64, nu: f64, rho: f64, mu: f64,
           n: usize, t: Option<f64>, factors: usize, ratio: f64),
  device
);
