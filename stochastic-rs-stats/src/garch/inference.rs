//! The inverse-Hessian and Bollerslev–Wooldridge sandwich covariances at the optimum.
//!
//! The Hessian and the per-observation scores are central differences in the natural parameters.

use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_distributions::linalg::inverse;

use super::GarchSpec;
use super::recursion;

pub(super) struct Inference {
  /// $(-H)^{-1}$.
  pub covariance: Array2<f64>,
  /// $H^{-1} J H^{-1}$.
  pub robust_covariance: Array2<f64>,
}

/// Central-difference Hessian of the summed log-likelihood and per-observation
/// scores, with steps $10^{-4}\max(|\theta_i|, \text{scale}_i)$.
pub(super) fn sandwich(
  spec: &GarchSpec,
  natural: &[f64],
  returns: &[f64],
  backcast: f64,
  scales: &[f64],
  f0: f64,
) -> Inference {
  let k = natural.len();
  let n = returns.len();
  let steps = Array1::from_shape_fn(k, |i| 1e-4 * natural[i].abs().max(scales[i]));
  let mut path = recursion::Likelihood::new(*spec, returns, backcast);
  let mut point = Array1::from_iter(natural.iter().copied());
  let bumped = point.as_slice_mut().unwrap();
  let mut hessian = Array2::<f64>::zeros((k, k));
  let mut scores = Array2::<f64>::zeros((n, k));
  for i in 0..k {
    let h = steps[i];
    // The diagonal stencil also gives each observation's score in the same parameter.
    bumped[i] = natural[i] + h;
    let mut score = scores.column_mut(i);
    let plus = path.sum_terms(bumped, |t, value| score[t] = value);
    bumped[i] = natural[i] - h;
    let minus = path.sum_terms(bumped, |t, value| score[t] -= value);
    score /= 2.0 * h;
    hessian[[i, i]] = (plus - 2.0 * f0 + minus) / (h * h);
    for j in (i + 1)..k {
      let g = steps[j];
      let mut ll = |si: f64, sj: f64| {
        bumped[i] = natural[i] + si;
        bumped[j] = natural[j] + sj;
        path.total(bumped)
      };
      let mixed = (ll(h, g) - ll(h, -g) - ll(-h, g) + ll(-h, -g)) / (4.0 * h * g);
      bumped[j] = natural[j];
      hessian[[i, j]] = mixed;
      hessian[[j, i]] = mixed;
    }
    bumped[i] = natural[i];
  }
  let opg = scores.t().dot(&scores);

  let neg_hessian = -&hessian;
  let covariance =
    inverse(neg_hessian.view()).unwrap_or_else(|| Array2::from_elem((k, k), f64::NAN));
  let robust_covariance = covariance.dot(&opg).dot(&covariance);
  Inference {
    covariance,
    robust_covariance,
  }
}
