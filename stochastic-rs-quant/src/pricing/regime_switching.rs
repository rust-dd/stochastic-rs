//! Regime-switching diffusion as a [`FourierModelExt`] for any Fourier pricer, `Z_t` a Markov chain
//! with generator `Q`, its chf of `ln(S_T/F_T)` a matrix exponential (`μₖ = −σₖ²/2`).
//!
//! $$
//! d\ln S_t = (r - q - \tfrac12\sigma_{Z_t}^2)\\,dt + \sigma_{Z_t}\\,dW_t
//! $$
//! $$
//! \phi_T(\xi) = \mathbf{e}_{z_0}^\top \exp\\!\bigl(T\bigl(Q + \mathrm{diag}(
//! i\xi\mu_k - \tfrac12\sigma_k^2\xi^2)\bigr)\bigr) \mathbf{1}
//! $$
//!
//! Reference: Kirkby, PROJ, <https://github.com/jkirkby3/PROJ_Option_Pricing_Matlab>

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use ndarray::ArrayView2;
use num_complex::Complex64;

use super::fourier::CosEngine;
use super::fourier::Cumulants;
use super::fourier::FourierModelExt;
use crate::OptionType;
use crate::traits::RealExt;

fn mat_inf_norm(a: &Array2<Complex64>) -> f64 {
  let abs = a.mapv(|z| z.norm());
  f64::max_or_nan_fold(abs.rows().into_iter().map(|row| row.sum())).max_or_nan(0.0)
}

fn matrix_exp_complex(a: &Array2<Complex64>) -> Array2<Complex64> {
  let n = a.nrows();
  assert!(n > 0, "n must satisfy `n > 0`, got n = {n:?}");

  let norm = mat_inf_norm(a);

  let s = if norm > 0.5 {
    (norm * 2.0).log2().ceil() as u32
  } else {
    0
  };

  let scale_factor = Complex64::new(1.0, 0.0) / Complex64::new((2.0_f64).powi(s as i32), 0.0);
  let scaled = a.mapv(|z| z * scale_factor);

  let identity: Array2<Complex64> = Array2::eye(n);
  let mut result = identity.clone();
  let mut term = identity;

  for k in 1..=20 {
    term = term.dot(&scaled);
    let factor = Complex64::new(1.0 / k as f64, 0.0);
    term.mapv_inplace(|z| z * factor);
    result += &term;
  }

  for _ in 0..s {
    result = result.dot(&result);
  }

  result
}

/// Regime-switching diffusion for Fourier pricing: a GBM whose volatility is driven by a
/// continuous-time Markov chain with generator `q_matrix`.
///
/// ```
/// use ndarray::{array, Array2};
/// use stochastic_rs_quant::pricing::regime_switching::RegimeSwitchingModel;
/// use stochastic_rs_quant::pricing::fourier::{FourierModelExt, LewisPricer};
///
/// let model = RegimeSwitchingModel::new(
///     array![[-0.5, 0.5], [1.0, -1.0]],
///     array![0.15, 0.35],
///     0,
/// );
/// let price = LewisPricer::price_call(&model, 100.0, 100.0, 0.05, 0.01, 1.0);
/// assert!(price > 0.0);
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RegimeSwitchingModel {
  pub(crate) q_matrix: Array2<f64>,
  pub(crate) vols: Array1<f64>,
  pub(crate) initial_state: usize,
}

impl FourierModelExt for RegimeSwitchingModel {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let m = self.vols.len();
    let i = Complex64::i();

    let mut a = Array2::<Complex64>::zeros((m, m));
    for row in 0..m {
      for col in 0..m {
        a[[row, col]] = Complex64::new(self.q_matrix[[row, col]] * t, 0.0);
      }
      let sig2 = self.vols[row] * self.vols[row];
      let drift = -0.5 * sig2;
      a[[row, row]] += i * xi * drift * t - 0.5 * sig2 * xi * xi * t;
    }

    let exp_a = matrix_exp_complex(&a);

    let mut chf_val = Complex64::new(0.0, 0.0);
    for col in 0..m {
      chf_val += exp_a[[self.initial_state, col]];
    }
    chf_val
  }

  /// Exact, from `I = ∫₀ᵗ σ²(Z_s) ds`: given `I` the log-return is `N(−I/2, I)`, so its cumulant
  /// function is `K_I((s² − s)/2)` and `c4 = 3κ₂(I) + (3/2)κ₃(I) + κ₄(I)/16`.
  fn cumulants(&self, t: f64) -> Cumulants {
    let [centre, ..] = self.integrated_variance_moments(t, 0.0, 1);
    let [m1, m2, m3, m4] = self.integrated_variance_moments(t, centre, 4);
    let k2 = m2 - m1 * m1;
    let k3 = m3 - 3.0 * m2 * m1 + 2.0 * m1 * m1 * m1;
    let k4 = m4 - 4.0 * m3 * m1 - 3.0 * m2 * m2 + 12.0 * m2 * m1 * m1 - 6.0 * m1.powi(4);
    let mean = centre + m1;
    Cumulants {
      c1: -0.5 * mean,
      c2: mean + 0.25 * k2,
      c4: Some(3.0 * k2 + 1.5 * k3 + k4 / 16.0),
    }
  }
}

impl RegimeSwitchingModel {
  /// Panics on negative or non-finite volatilities, an invalid state index, or a generator
  /// with wrong shape, non-finite rates, negative off-diagonal entries or nonzero row sums.
  pub fn new(q_matrix: Array2<f64>, vols: Array1<f64>, initial_state: usize) -> Self {
    let n = vols.len();
    assert!(
      q_matrix.dim() == (n, n),
      "q_matrix must satisfy `q_matrix.dim() == (n, n)`, got q_matrix.dim() = {:?}, n = {n}",
      q_matrix.dim()
    );
    assert!(
      initial_state < n,
      "initial_state must satisfy `initial_state < n`, got initial_state = {initial_state}, n = {n}"
    );
    for &vol in &vols {
      crate::error::check_nonnegative("vol", vol);
    }
    for (i, row) in q_matrix.rows().into_iter().enumerate() {
      for (j, &rate) in row.iter().enumerate() {
        assert!(
          rate.is_finite() && (i == j || rate >= 0.0),
          "rate must satisfy `rate.is_finite() && (i == j || rate >= 0.0)`, got rate = {rate:?} at ({i}, {j})"
        );
      }
      let sum = row.sum();
      let tolerance = 2.0 * n as f64 * f64::EPSILON * row[i].abs();
      assert!(
        sum.abs() <= tolerance,
        "row sum must satisfy `sum.abs() <= tolerance`, got sum = {sum:?}, tolerance = {tolerance:?} at row {i}"
      );
    }
    Self {
      q_matrix,
      vols,
      initial_state,
    }
  }

  checked_inputs! {
    /// M x M generator matrix for the continuous-time Markov chain.
    /// Each row must sum to zero. Off-diagonal entries are non-negative.
    q_matrix: Array2<f64> => with_q_matrix as Array2<f64>,
    /// Per-regime volatilities (length M).
    vols: Array1<f64> => with_vols as Array1<f64>,
    /// Initial regime index (0-based).
    initial_state: usize => with_initial_state,
  }

  /// `E[(I − c)ᵏ] = k!·B₁,ₖ₊₁1` at the initial state for `k ≤ order`, `B` the first block row of
  /// `exp(A)`, `A` with `tQ` on and `diag(σᵢ²t − c)` above its block diagonal; `c = E[I]` centres.
  /// Reference: Carbonell et al. (2008), J. Comput. Appl. Math. 213, DOI 10.1016/j.cam.2007.01.007
  fn integrated_variance_moments(&self, t: f64, c: f64, order: usize) -> [f64; 4] {
    let (m, blocks) = (self.vols.len(), order + 1);
    let mut block = Array2::<Complex64>::zeros((blocks * m, blocks * m));
    for i in 0..m {
      let above = self.vols[i] * self.vols[i] * t - c;
      for d in 0..blocks {
        for j in 0..m {
          block[[d * m + i, d * m + j]] = Complex64::new(self.q_matrix[[i, j]] * t, 0.0);
        }
        if d < order {
          block[[d * m + i, (d + 1) * m + i]] = Complex64::new(above, 0.0);
        }
      }
    }
    let exp = matrix_exp_complex(&block);
    let row = self.initial_state;
    let mut moments = [0.0; 4];
    let mut factorial = 1.0;
    for k in 1..=order {
      factorial *= k as f64;
      moments[k - 1] = factorial * (0..m).map(|j| exp[[row, k * m + j]].re).sum::<f64>();
    }
    moments
  }
}

/// Fang–Oosterlee COS pricer of a European option under the regime-switching diffusion.
/// Reference: Fang & Oosterlee (2008), SIAM J. Sci. Comput. 31(2), 826–848, DOI 10.1137/080718061
/// Reference: Kirkby, PROJ, <https://github.com/jkirkby3/PROJ_Option_Pricing_Matlab>
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CosPricer {
  pub(crate) n: Option<usize>,
  pub(crate) l: f64,
}

impl Default for CosPricer {
  fn default() -> Self {
    Self { n: None, l: 12.0 }
  }
}

impl CosPricer {
  /// `None` uses adaptive term selection. Panics on fewer than two fixed terms or a nonpositive
  /// or non-finite half-width.
  pub fn new(n: Option<usize>, l: f64) -> Self {
    let grid = match n {
      Some(n) => CosEngine::new(n, l),
      None => CosEngine::adaptive(l),
    };
    Self {
      n: grid.n,
      l: grid.l,
    }
  }

  checked_inputs! {
    /// Cosine terms, as [`CosEngine`]'s: `None`, the default, follows the chf's decay.
    n: Option<usize> => with_n,
    /// Grid half-width parameter (L). Controls the truncation of the density.
    l: f64 => with_l,
  }

  /// Price a European call option under regime-switching diffusion.
  // The query, then the chain's generator, volatilities and starting state.
  #[allow(clippy::too_many_arguments)]
  pub fn price_call(
    &self,
    s: f64,
    k: f64,
    r: f64,
    q_div: f64,
    t: f64,
    q_matrix: ArrayView2<f64>,
    vols: ArrayView1<f64>,
    initial_state: usize,
  ) -> f64 {
    let query = (s, k, r, q_div, t);
    self.price(query, q_matrix, vols, initial_state, OptionType::Call)
  }

  /// Price a European put option under regime-switching diffusion.
  // The query, then the chain's generator, volatilities and starting state.
  #[allow(clippy::too_many_arguments)]
  pub fn price_put(
    &self,
    s: f64,
    k: f64,
    r: f64,
    q_div: f64,
    t: f64,
    q_matrix: ArrayView2<f64>,
    vols: ArrayView1<f64>,
    initial_state: usize,
  ) -> f64 {
    let query = (s, k, r, q_div, t);
    self.price(query, q_matrix, vols, initial_state, OptionType::Put)
  }

  fn price(
    &self,
    (s, k, r, q_div, t): (f64, f64, f64, f64, f64),
    q_matrix: ArrayView2<f64>,
    vols: ArrayView1<f64>,
    initial_state: usize,
    option_type: OptionType,
  ) -> f64 {
    let model = RegimeSwitchingModel {
      q_matrix: q_matrix.to_owned(),
      vols: vols.to_owned(),
      initial_state,
    };
    CosEngine {
      n: self.n,
      l: self.l,
    }
    .price(&model, s, k, r, q_div, t, option_type)
  }
}

#[cfg(test)]
mod tests;
