//! Matrix exponential and inverse for the Wishart step maps.

use ndarray::Array2;
use stochastic_rs_distributions::linalg::try_expm;
use stochastic_rs_distributions::linalg::try_invert_matrix;

use crate::traits::RealExt;

pub(crate) fn expm<T: RealExt>(a: &Array2<T>) -> Array2<T> {
  try_expm(a).unwrap_or_else(|| Array2::from_elem(a.dim(), T::nan()))
}

pub(crate) fn invert_matrix<T: RealExt>(a: &Array2<T>) -> Array2<T> {
  try_invert_matrix(a).expect("singular matrix")
}

#[cfg(test)]
mod tests {
  use ndarray::array;

  use super::*;

  /// The two-state generator `Q = [[-α, α], [β, -β]]` has, with `λ = α + β`, `expm(Q) =
  /// (1/λ) [[β + α e^{-λ}, α (1 − e^{-λ})], [β (1 − e^{-λ}), α + β e^{-λ}]]` (scipy 1.11.4 agrees).
  fn two_state_closed_form(alpha: f64, beta: f64) -> Array2<f64> {
    let lam = alpha + beta;
    let e = (-lam).exp();
    array![
      [(beta + alpha * e) / lam, alpha * (1.0 - e) / lam],
      [beta * (1.0 - e) / lam, (alpha + beta * e) / lam],
    ]
  }

  #[test]
  fn a_nonfinite_matrix_gives_a_nan_exponential() {
    for x in [f64::NAN, f64::INFINITY] {
      assert!(
        expm(&array![[0.0, x], [0.0, 0.0]])
          .iter()
          .all(|v| v.is_nan())
      );
    }
  }

  #[test]
  #[should_panic(expected = "singular matrix")]
  fn a_singular_step_map_cannot_be_inverted() {
    invert_matrix(&array![[0.0_f64]]);
  }

  #[test]
  fn matches_the_two_state_closed_form_below_the_scaling_threshold() {
    let p = expm(&array![[-0.1, 0.1], [0.05, -0.05]]);
    let want = two_state_closed_form(0.1, 0.05);
    for i in 0..2 {
      for j in 0..2 {
        assert!(
          (p[[i, j]] - want[[i, j]]).abs() < 1e-12,
          "expm[{i},{j}] = {}",
          p[[i, j]]
        );
      }
    }
  }

  #[test]
  fn matches_the_two_state_closed_form_through_scaling_and_squaring() {
    let p = expm(&array![[-10.0, 10.0], [5.0, -5.0]]);
    let want = two_state_closed_form(10.0, 5.0);
    for i in 0..2 {
      for j in 0..2 {
        assert!(
          (p[[i, j]] - want[[i, j]]).abs() < 1e-12,
          "expm[{i},{j}] = {}",
          p[[i, j]]
        );
      }
    }
  }

  #[test]
  fn zero_maps_to_the_identity_and_diagonals_exponentiate_pointwise() {
    let z = expm(&Array2::<f64>::zeros((3, 3)));
    let d = expm(&array![[0.3, 0.0, 0.0], [0.0, -1.2, 0.0], [0.0, 0.0, 2.5]]);
    for i in 0..3 {
      for j in 0..3 {
        let want_z = if i == j { 1.0 } else { 0.0 };
        assert!((z[[i, j]] - want_z).abs() < 1e-14);
        let want_d = if i == j {
          [0.3_f64, -1.2, 2.5][i].exp()
        } else {
          0.0
        };
        assert!((d[[i, j]] - want_d).abs() < 1e-12);
      }
    }
  }

  #[test]
  fn inverse_times_matrix_is_the_identity() {
    let a = array![[4.0_f64, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
    let prod = invert_matrix(&a).dot(&a);
    for i in 0..3 {
      for j in 0..3 {
        let want = if i == j { 1.0 } else { 0.0 };
        assert!((prod[[i, j]] - want).abs() < 1e-13);
      }
    }
  }
}
