use super::*;

py_typed_process!(
  /// Correlation from an OU process, transformed by tanh or arctan.
  PyTransformedOu, TransformedOu, "TransformedOu",
  sig: (kappa, mu, sigma, rho0, transform, n, t=None),
  params: (
    kappa: f64,
    mu: f64,
    sigma: f64,
    rho0: f64,
    transform: &str,
    n: usize,
    t: Option<f64>,
  ),
  shape: |p| Some(&[p.n][..]),
  build: |F, src| {
    let transform = match transform {
      "tanh" => Transformation::Tanh,
      "arctan" => Transformation::Arctan,
      _ => {
        return Err(pyo3::exceptions::PyValueError::new_err(
          "transform must be tanh or arctan",
        ));
      }
    };
    TransformedOu::new(
      kappa as F,
      mu as F,
      sigma as F,
      rho0 as F,
      transform,
      n,
      t.map(|x| x as F),
      src,
    )
  },
);
