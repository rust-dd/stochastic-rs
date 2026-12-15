//! Fractional Heston grid and its Volterra memory sum.
//! Reference: Abi Jaber & El Euch (2019), SIAM J. Fin. Math. 10(2), DOI 10.1137/18M1170236

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;

use super::Fheston;
use crate::traits::FloatExt;

#[derive(Debug)]
pub(super) struct Grid<T> {
  pub(super) mean: Array1<T>,
  pub(super) decay: T,
  powers: Array1<T>,
  rounded: Option<Array1<T>>,
  exponent: T,
  dt: T,
}

impl<T: FloatExt> Grid<T> {
  pub(super) fn new<S: SeedExt, B>(model: &Fheston<T, S, B>) -> Self {
    let dt = model.dt();
    let decay = (-model.kappa * dt).exp();
    let mut mean = Array1::from_elem(model.n, model.v0.powi(2));
    for i in 1..model.n {
      mean[i] = model.theta + (mean[i - 1] - model.theta) * decay;
    }
    let exponent = model.hurst - T::from_f64_fast(0.5);
    let times = Array1::from_shape_fn(model.n, |i| T::from_usize_(i) * dt);
    let exact = times
      .as_slice()
      .unwrap()
      .windows(2)
      .all(|t| t[1] - t[0] == dt);
    let powers = Array1::from_shape_fn(model.n.saturating_sub(1), |i| times[i + 1].powf(exponent));
    Self {
      mean,
      decay,
      powers,
      rounded: (!exact).then_some(times),
      exponent,
      dt,
    }
  }

  pub(super) fn integrate(&self, z: &[T], out: &mut [T]) {
    out.fill(T::zero());
    // Descending lags visit each date's terms in increasing source order.
    for (index, &weight) in self.powers.iter().enumerate().rev() {
      let lag = index + 1;
      let dst = &mut out[lag..];
      if let Some(times) = &self.rounded {
        // Rounded endpoints can give different powers for one lag. Reuse only exact matches.
        let times = times.as_slice().unwrap();
        let mut last = (times[lag], weight);
        let mut other = last;
        for (j, (sum, &x)) in dst.iter_mut().zip(z).enumerate() {
          let delta = times[j + lag] - times[j];
          if delta != last.0 {
            if delta != other.0 {
              other = (delta, delta.powf(self.exponent));
            }
            std::mem::swap(&mut last, &mut other);
          }
          *sum += (last.1 * x) * self.dt;
        }
      } else {
        for (sum, &x) in dst.iter_mut().zip(z) {
          *sum += (weight * x) * self.dt;
        }
      }
    }
  }
}
