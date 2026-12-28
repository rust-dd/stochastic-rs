//! Rating migration: a row-stochastic one-period matrix `P` whose last state, default, is
//! absorbing, and a generator `Q` with `P(t) = exp(tQ)`.
//!
//! $$
//! P_{ij}\ge 0,\quad \sum_j P_{ij}=1,\quad P_{n,\cdot}=(0,\dots,0,1),\qquad
//! Q_{ij}\ge 0\ (i\ne j),\quad \sum_j Q_{ij}=0
//! $$
//!
//! Reference: Jarrow, Lando & Turnbull (1997), Rev. Financ. Stud. 10(2), DOI 10.1093/rfs/10.2.481
//! Reference: Israel, Rosenthal & Wei (2001), Math. Finance 11(2), DOI 10.1111/1467-9965.00114
//! Reference: Pfeuffer, dos Reis & Smith (2018), arXiv:1809.09889
//! Reference: Higham (2005), SIAM J. Matrix Anal. Appl. 26(4), DOI 10.1137/04061101X

use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_distributions::linalg::try_expm;

use crate::QuantError;
use crate::traits::RealExt;

fn check_matrix_inputs<T: RealExt>(
  what: &'static str,
  matrix: &Array2<T>,
  tol: T,
) -> Result<(), QuantError> {
  if !tol.is_finite() || tol < T::zero() {
    return Err(QuantError::invalid(
      what,
      format!("tolerance must be finite and non-negative, got {tol:?}"),
    ));
  }
  if matrix.is_empty() {
    return Err(QuantError::invalid(
      what,
      "at least one rating state is required",
    ));
  }
  if let Some(((i, j), value)) = matrix.indexed_iter().find(|(_, x)| !x.is_finite()) {
    return Err(QuantError::invalid(
      what,
      format!("entry ({i},{j}) must be finite, got {value:?}"),
    ));
  }
  Ok(())
}

/// Discrete-time rating transition matrix: row is the starting rating, column the rating at the
/// period's end, and the last index is the absorbing default state.
#[derive(Debug, Clone)]
pub struct TransitionMatrix<T: RealExt> {
  matrix: Array2<T>,
}

impl<T: RealExt> TransitionMatrix<T> {
  /// The last state represents default. Panics unless the transition matrix is square.
  pub fn new(matrix: Array2<T>) -> Self {
    let (rows, cols) = matrix.dim();
    assert!(
      rows == cols,
      "matrix must satisfy `rows == cols`, got rows = {rows}, cols = {cols}"
    );
    Self { matrix }
  }

  /// Number of rating states (including default).
  pub fn states(&self) -> usize {
    self.matrix.nrows()
  }

  /// Index of the absorbing default state.
  pub fn default_state(&self) -> usize {
    self.matrix.nrows() - 1
  }

  /// Underlying matrix.
  pub fn matrix(&self) -> &Array2<T> {
    &self.matrix
  }

  /// The $k$-period transition matrix `P^k`; `power(0)` is the identity.
  pub fn power(&self, k: usize) -> TransitionMatrix<T> {
    if k == 0 {
      let n = self.matrix.nrows();
      let mut id = Array2::<T>::zeros((n, n));
      for i in 0..n {
        id[[i, i]] = T::one();
      }
      return TransitionMatrix::new(id);
    }
    let mut result = self.matrix.clone();
    for _ in 1..k {
      result = result.dot(&self.matrix);
    }
    TransitionMatrix::new(result)
  }

  /// Cumulative default probability over `k` periods from each starting state.
  pub fn default_probabilities(&self, k: usize) -> Array1<T> {
    let powered = self.power(k);
    powered.matrix.column(self.default_state()).to_owned()
  }

  /// Checks row stochasticity for a finite nonempty matrix and finite, non-negative `tol`.
  pub fn check_row_stochastic(&self, tol: T) -> Result<(), QuantError> {
    check_matrix_inputs("transition matrix", &self.matrix, tol)?;
    let invalid = |reason| QuantError::invalid("transition matrix", reason);
    for (i, row) in self.matrix.rows().into_iter().enumerate() {
      let mut s = T::zero();
      for &v in row.iter() {
        if v < T::zero() && v.abs() > tol {
          return Err(invalid(format!("row {i} contains negative entry {v:?}")));
        }
        s += v;
      }
      if (s - T::one()).abs() > tol {
        return Err(invalid(format!("row {i} sums to {s:?}, expected 1")));
      }
    }
    Ok(())
  }
}

/// Continuous-time generator matrix (Q-matrix) for a rating Markov chain.
#[derive(Debug, Clone)]
pub struct GeneratorMatrix<T: RealExt> {
  matrix: Array2<T>,
}

impl<T: RealExt> GeneratorMatrix<T> {
  /// Wraps a continuous-time generator. Panics unless the matrix is square.
  pub fn new(matrix: Array2<T>) -> Self {
    let (rows, cols) = matrix.dim();
    assert!(
      rows == cols,
      "matrix must satisfy `rows == cols`, got rows = {rows}, cols = {cols}"
    );
    Self { matrix }
  }

  /// Number of rating states (including default).
  pub fn states(&self) -> usize {
    self.matrix.nrows()
  }

  /// Index of the absorbing default state.
  pub fn default_state(&self) -> usize {
    self.matrix.nrows() - 1
  }

  /// Underlying generator matrix.
  pub fn matrix(&self) -> &Array2<T> {
    &self.matrix
  }

  /// Transition matrix $P(t)=\exp(tQ)$ for `t` years. Panics on a non-finite matrix norm or
  /// a singular Padé denominator.
  pub fn transition_at(&self, t: T) -> TransitionMatrix<T> {
    let scaled = &self.matrix * t;
    let p = expm(&scaled);
    TransitionMatrix::new(p)
  }

  /// Jarrow–Lando–Turnbull embedding $Q=\log P=\sum_{k\ge 1}(-1)^{k+1}(P-I)^k/k$, convergent for
  /// $\\|P-I\\|<1$; the result may break generator positivity (see [`Self::project_to_generator`]).
  pub fn from_yearly_transition(p: &TransitionMatrix<T>) -> Self {
    let n = p.states();
    let identity = identity_matrix(n);
    let x = p.matrix() - &identity;

    let tolerance = T::from_f64_fast(1e-14);
    let mut result: Array2<T> = Array2::zeros((n, n));
    let mut term = x.clone();
    let mut sign = T::one();

    for k in 1..=200 {
      let k_t = T::from_usize_(k);
      let contribution = &term * (sign / k_t);
      result = &result + &contribution;

      let norm = contribution.iter().fold(T::zero(), |acc, v| acc + v.abs());
      if norm < tolerance && k > 3 {
        break;
      }

      term = term.dot(&x);
      sign = -sign;
    }

    Self::new(result)
  }

  /// The Israel–Rosenthal–Wei diagonal adjustment: negative off-diagonal entries are zeroed and
  /// each row is rescaled to sum to zero.
  pub fn project_to_generator(&self) -> Self {
    let n = self.states();
    let mut m: Array2<T> = self.matrix.clone();

    for i in 0..n {
      let mut off_sum = T::zero();
      let mut neg_mass = T::zero();
      for j in 0..n {
        if i == j {
          continue;
        }
        if m[[i, j]] < T::zero() {
          neg_mass += m[[i, j]];
          m[[i, j]] = T::zero();
        } else {
          off_sum += m[[i, j]];
        }
      }
      if off_sum > T::zero() && neg_mass < T::zero() {
        let scale = (off_sum + neg_mass) / off_sum;
        for j in 0..n {
          if i != j && m[[i, j]] > T::zero() {
            m[[i, j]] = m[[i, j]] * scale;
          }
        }
      }

      let new_off_sum: T = (0..n)
        .filter(|&j| j != i)
        .map(|j| m[[i, j]])
        .fold(T::zero(), |acc, v| acc + v);
      m[[i, i]] = -new_off_sum;
    }

    Self::new(m)
  }

  /// Compute the default probability over a horizon `t` for every starting
  /// state.
  pub fn default_probabilities(&self, t: T) -> Array1<T> {
    let p = self.transition_at(t);
    p.matrix.column(self.default_state()).to_owned()
  }

  /// `Err` unless, within `tol`, the off-diagonal entries are non-negative, the diagonal is
  /// non-positive and every row sums to zero.
  pub fn check_generator(&self, tol: T) -> Result<(), QuantError> {
    check_matrix_inputs("generator matrix", &self.matrix, tol)?;
    let invalid = |reason| QuantError::invalid("generator matrix", reason);
    let n = self.states();
    for i in 0..n {
      let mut s = T::zero();
      for j in 0..n {
        let v = self.matrix[[i, j]];
        if i != j && v < -tol {
          return Err(invalid(format!("off-diagonal ({i},{j}) negative: {v:?}")));
        }
        if i == j && v > tol {
          return Err(invalid(format!("diagonal ({i},{i}) positive: {v:?}")));
        }
        s += v;
      }
      if s.abs() > tol {
        return Err(invalid(format!("row {i} sum {s:?} not zero")));
      }
    }
    Ok(())
  }
}

fn identity_matrix<T: RealExt>(n: usize) -> Array2<T> {
  let mut m = Array2::zeros((n, n));
  for i in 0..n {
    m[[i, i]] = T::one();
  }
  m
}

fn expm<T: RealExt>(a: &Array2<T>) -> Array2<T> {
  try_expm(a).expect("singular matrix or non-finite matrix norm")
}

#[cfg(test)]
mod tests {
  use ndarray::array;

  use super::*;

  #[test]
  fn matrix_checks_reject_nonfinite_entries_and_invalid_tolerances() {
    let p = TransitionMatrix::new(array![[0.8, 0.2], [0.0, 1.0]]);
    let q = GeneratorMatrix::new(array![[-0.2, 0.2], [0.0, 0.0]]);
    assert!(p.check_row_stochastic(0.0).is_ok());
    assert!(q.check_generator(0.0).is_ok());
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01] {
      assert!(p.check_row_stochastic(x).is_err());
      assert!(q.check_generator(x).is_err());
      for ij in [[0, 0], [1, 0]] {
        let mut bad_p = p.clone();
        let mut bad_q = q.clone();
        bad_p.matrix[ij] = x;
        bad_q.matrix[ij] = x;
        assert!(bad_p.check_row_stochastic(1e-12).is_err());
        assert!(bad_q.check_generator(1e-12).is_err());
      }
    }
  }

  #[test]
  #[should_panic(expected = "non-finite matrix norm")]
  fn a_nonfinite_generator_cannot_produce_a_transition_matrix() {
    GeneratorMatrix::new(array![[f64::NAN]]).transition_at(1.0);
  }

  #[test]
  #[should_panic(expected = "matrix must satisfy `rows == cols`, got rows = 1, cols = 2")]
  fn rejects_a_rectangular_transition_matrix() {
    let _ = TransitionMatrix::new(array![[0.8_f64, 0.2]]);
  }

  /// `expm` of `Q = [[-α, α], [β, -β]]` at `α = 0.1`, `β = 0.05` against the closed form
  /// `(1/λ) [[β + α·e^{-λ}, α(1-e^{-λ})], [β(1-e^{-λ}), α + β·e^{-λ}]]`, `λ = α + β`.
  #[test]
  fn expm_of_a_two_state_generator_is_its_closed_form() {
    let q = array![[-0.1, 0.1], [0.05, -0.05]];
    let p = expm(&q);
    let lam = 0.15;
    let e = (-lam_f64(lam)).exp();
    let expected = array![
      [(0.05 + 0.1 * e) / lam, 0.1 * (1.0 - e) / lam],
      [0.05 * (1.0 - e) / lam, (0.1 + 0.05 * e) / lam],
    ];
    for i in 0..2 {
      for j in 0..2 {
        let got = p[[i, j]];
        let want = expected[[i, j]];
        assert!(
          (got - want).abs() < 1e-12,
          "expm[{i},{j}] = {got}, expected {want}"
        );
      }
    }
    // Each row should sum to 1 (stochasticity).
    for i in 0..2 {
      let row_sum: f64 = (0..2).map(|j| p[[i, j]]).sum();
      assert!((row_sum - 1.0).abs() < 1e-12, "row {i} sum = {row_sum}");
    }
  }

  /// Identity check: expm(0) = I.
  #[test]
  fn expm_of_zero_is_identity() {
    let z = Array2::<f64>::zeros((4, 4));
    let p = expm(&z);
    for i in 0..4 {
      for j in 0..4 {
        let want = if i == j { 1.0 } else { 0.0 };
        assert!((p[[i, j]] - want).abs() < 1e-14);
      }
    }
  }

  /// Diagonal check: expm(diag(d)) = diag(exp(d)).
  #[test]
  fn expm_of_diagonal_matches_pointwise_exp() {
    let d = [-1.0_f64, 0.5, 2.0];
    let mut q = Array2::<f64>::zeros((3, 3));
    for i in 0..3 {
      q[[i, i]] = d[i];
    }
    let p = expm(&q);
    for i in 0..3 {
      assert!((p[[i, i]] - d[i].exp()).abs() < 1e-12);
      for j in 0..3 {
        if i != j {
          assert!(p[[i, j]].abs() < 1e-13);
        }
      }
    }
  }

  fn lam_f64(x: f64) -> f64 {
    x
  }
}
