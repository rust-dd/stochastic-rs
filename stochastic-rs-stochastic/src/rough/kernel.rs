//! The Riemann–Liouville kernel as an exponential sum, by one generalised Gauss–Laguerre rule.
//!
//! $$
//! \Gamma(1/2-H)\\, t^{H-1/2} = \int_0^\infty s^{-(H+1/2)}\\, e^{-ts}\\,ds
//! \approx \sum_{l=1}^{N\'} w_l\\, e^{-x_l t}
//! $$
//!
//! Bilokon–Wong's (2026) `f(s) = e^(s-ts)` at `α = -(H+1/2)`; weights absorb `e^(x_l) / Γ(1/2-H)`.
use std::num::NonZeroUsize;

use gauss_quad::laguerre::GaussLaguerre;
use ndarray::Array1;
use stochastic_rs_distributions::special::gamma;
use stochastic_rs_distributions::special::ln_gamma;

use crate::traits::FloatExt;
use crate::volterra::VolterraKernel;

/// Exponential-sum approximation of the Riemann–Liouville kernel $t^{H-1/2}$.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RlKernel<T: FloatExt> {
  hurst: T,
  nodes: Array1<T>,
  scaled_weights: Array1<T>,
  gamma_h_half: T,
  normalized_weights: Array1<T>,
}

impl<T: FloatExt> RlKernel<T> {
  /// Highest stable quadrature degree: above it (first failure measured in 176–189 for every Hurst
  /// tested) the Laguerre weights turn `NaN` silently, so [`RlKernel::new`] panics instead.
  pub const MAX_STABLE_DEGREE: usize = 175;

  /// Default quadrature degree for a grid of $N$ points: $\lfloor\log N\rfloor + 20$,
  /// matching the empirical choice of the Bilokon–Wong reference implementation.
  #[must_use]
  pub fn default_degree(n: usize) -> usize {
    ((n.max(2) as f64).ln() as usize) + 20
  }

  /// The kernel for Hurst $H$ on `degree` Laguerre nodes; panics unless `0 < hurst < 0.5` and
  /// `1 <= degree <=` [`Self::MAX_STABLE_DEGREE`].
  #[must_use]
  pub fn new(hurst: T, degree: usize) -> Self {
    Self::check_hurst(hurst);
    Self::check_degree(degree);
    Self::quadrature(hurst, degree)
  }

  /// Hurst exponent used to compute the quadrature and both weight scales.
  #[must_use]
  pub fn hurst(&self) -> T {
    self.hurst
  }

  /// Gauss–Laguerre nodes, in the order of the weights.
  #[must_use]
  pub fn nodes(&self) -> &Array1<T> {
    &self.nodes
  }

  /// Weights $w_l = w^{\mathrm{GL}}_l\\, e^{x_l}/\Gamma(1/2-H)$ of [`Self::exp_sum`].
  #[must_use]
  pub fn scaled_weights(&self) -> &Array1<T> {
    &self.scaled_weights
  }

  /// The normalising factor Γ(H + 1/2) for the Volterra kernel.
  #[must_use]
  pub fn gamma_h_half(&self) -> T {
    self.gamma_h_half
  }

  /// The weights of [`VolterraKernel::weights`] for $K(t) = t^{H-1/2}/\Gamma(H+1/2)$.
  /// Each is the corresponding scaled weight divided by Γ(H + 1/2).
  #[must_use]
  pub fn normalized_weights(&self) -> &Array1<T> {
    &self.normalized_weights
  }

  /// Recomputes the quadrature at the same degree. Panics unless `0 < hurst < 0.5`.
  #[must_use]
  pub fn with_hurst(self, hurst: T) -> Self {
    Self::check_hurst(hurst);
    Self::quadrature(hurst, self.degree())
  }

  /// Recomputes the quadrature at the same Hurst exponent. Panics for a zero degree or one
  /// above [`Self::MAX_STABLE_DEGREE`].
  #[must_use]
  pub fn with_degree(self, degree: usize) -> Self {
    Self::check_degree(degree);
    Self::quadrature(self.hurst, degree)
  }

  fn check_hurst(hurst: T) {
    require!(hurst.is_finite(), hurst);
    assert!(
      hurst > T::zero() && hurst < T::from_f64_fast(0.5),
      "hurst must satisfy `hurst > 0.0 && hurst < 0.5`, got hurst = {hurst:?}"
    );
  }

  fn check_degree(degree: usize) {
    assert!(
      degree > 0,
      "degree must satisfy `degree > 0`, got degree = {degree:?}"
    );
    assert!(
      degree <= Self::MAX_STABLE_DEGREE,
      "degree must satisfy `degree <= Self::MAX_STABLE_DEGREE`, got degree = {degree:?}, Self::MAX_STABLE_DEGREE = {:?}",
      Self::MAX_STABLE_DEGREE
    );
  }

  fn quadrature(hurst: T, degree: usize) -> Self {
    let h_f64 = hurst.to_f64().expect("Hurst must be convertible to f64");
    let alpha = -(h_f64 + 0.5);
    let (nodes_f64, weights_f64) = gen_laguerre_nodes_weights(degree, alpha);

    let inv_gamma_half_minus_h = 1.0 / gamma(0.5 - h_f64);
    let inv_gamma_h_half = 1.0 / gamma(h_f64 + 0.5);
    let mut nodes = Array1::<T>::zeros(degree);
    let mut weights = Array1::<T>::zeros(degree);
    let mut normalized_weights = Array1::<T>::zeros(degree);
    for i in 0..degree {
      nodes[i] = T::from_f64_fast(nodes_f64[i]);
      let w = weights_f64[i] * nodes_f64[i].exp() * inv_gamma_half_minus_h;
      weights[i] = T::from_f64_fast(w);
      normalized_weights[i] = T::from_f64_fast(w * inv_gamma_h_half);
    }

    Self {
      hurst,
      nodes,
      scaled_weights: weights,
      gamma_h_half: T::from_f64_fast(gamma(h_f64 + 0.5)),
      normalized_weights,
    }
  }

  /// Number of quadrature nodes $N\'$.
  #[must_use]
  pub fn degree(&self) -> usize {
    self.nodes.len()
  }

  /// The exponential sum $\sum_l w_l e^{-x_l t} \approx t^{H-1/2}$ (unnormalised); the exact
  /// kernel is `VolterraKernel::evaluate`.
  #[must_use]
  pub fn exp_sum(&self, t: T) -> T {
    let mut acc = T::zero();
    for (x, w) in self.nodes.iter().zip(self.scaled_weights.iter()) {
      acc += *w * (-*x * t).exp();
    }
    acc
  }
}

impl<T: FloatExt> VolterraKernel<T> for RlKernel<T> {
  fn nodes(&self) -> &Array1<T> {
    self.nodes()
  }

  fn weights(&self) -> &Array1<T> {
    self.normalized_weights()
  }

  /// Exact $K(t) = t^{H-1/2}/\Gamma(H+1/2)$, computed directly: the ground truth `exp_sum` is
  /// judged against, which the approximation's own error must not enter.
  fn evaluate(&self, t: T) -> T {
    t.powf(self.hurst - T::from_f64_fast(0.5)) / self.gamma_h_half
  }

  /// $\int_0^{dt} K(u)\\,du = \delta t^{H+1/2}/\Gamma(H+3/2)$.
  fn integral_from_zero(&self, dt: T) -> T {
    let h_f64 = self
      .hurst
      .to_f64()
      .expect("Hurst must be convertible to f64");
    dt.powf(self.hurst + T::from_f64_fast(0.5)) / T::from_f64_fast(gamma(h_f64 + 1.5))
  }
}

/// `(L_n, L_n')`: the generalised Laguerre polynomial $L_n^{(\alpha)}(x)$ and its derivative, by
/// the recurrence $(n{+}1)L_{n+1} = (2n{+}1{+}\alpha{-}x)L_n - (n{+}\alpha)L_{n-1}$.
fn laguerre_l_and_dl(n: usize, alpha: f64, x: f64) -> (f64, f64) {
  if n == 0 {
    return (1.0, 0.0);
  }
  let mut lnm1 = 1.0;
  let mut ln = 1.0 + alpha - x;
  for k in 1..n {
    let kf = k as f64;
    let lnp1 = ((2.0 * kf + 1.0 + alpha - x) * ln - (kf + alpha) * lnm1) / (kf + 1.0);
    lnm1 = ln;
    ln = lnp1;
  }
  let nf = n as f64;
  let dln = (nf * ln - (nf + alpha) * lnm1) / x;
  (ln, dln)
}

/// Generalised Gauss–Laguerre nodes (Jacobi-matrix eigenvalues) and weights for $\alpha > -1$;
/// Golub–Welsch weights are unstable for $n \gtrsim 25$ with $\alpha < 0$, so the weights are
/// $$ w_l = \Gamma(n{+}\alpha{+}1) / \bigl\[n!\\, x_l\\, L_n^{(\alpha)\prime}(x_l)^2\bigr\] $$
fn gen_laguerre_nodes_weights(n: usize, alpha: f64) -> (Vec<f64>, Vec<f64>) {
  assert!(alpha > -1.0, "alpha must be > -1");
  let quad = GaussLaguerre::new(
    NonZeroUsize::new(n).expect("n must be positive"),
    alpha.try_into().expect("alpha > -1 checked above"),
  );

  let log_norm = ln_gamma(n as f64 + alpha + 1.0) - ln_gamma(n as f64 + 1.0);
  let norm = log_norm.exp();

  let nodes: Vec<f64> = quad.nodes().copied().collect();
  let weights: Vec<f64> = nodes
    .iter()
    .map(|&x| {
      let (_l, dl) = laguerre_l_and_dl(n, alpha, x);
      norm / (x * dl * dl)
    })
    .collect();
  (nodes, weights)
}

#[cfg(test)]
mod tests {
  use super::RlKernel;
  use super::gamma;
  use super::gen_laguerre_nodes_weights;
  use crate::volterra::VolterraKernel;

  /// Fits the exact kernel independently of the quadrature and of `gamma_h_half`: the ground
  /// truth, not a rescaled `exp_sum`.
  #[test]
  fn volterra_kernel_evaluate_matches_independent_closed_form() {
    let hurst = 0.3_f64;
    let k = RlKernel::<f64>::new(hurst, 40);
    for &t in &[0.05_f64, 0.5, 2.0] {
      let expected = t.powf(hurst - 0.5) / gamma(hurst + 0.5);
      let via_trait = VolterraKernel::evaluate(&k, t);
      let rel = (via_trait - expected).abs() / expected.abs();
      assert!(
        rel < 1e-12,
        "t={t}: via_trait={via_trait} expected={expected} rel={rel}"
      );
    }
  }

  /// `integral_from_zero` against the midpoint rule on the normalised `evaluate`: a missing
  /// `gamma_h_half` is off by `Γ(H+1/2)`. At `hurst = 0.1` 200_000 midpoints err by 1.4e-4, so 2e6.
  #[test]
  fn volterra_kernel_integral_from_zero_matches_quadrature() {
    let dt = 0.01_f64;
    let n = 2_000_000;
    let h = dt / n as f64;
    for hurst in [0.1_f64, 0.3, 0.45] {
      let k = RlKernel::<f64>::new(hurst, 40);
      let mut acc = 0.0;
      for i in 0..n {
        acc += VolterraKernel::evaluate(&k, (i as f64 + 0.5) * h);
      }
      acc *= h;
      let closed = VolterraKernel::integral_from_zero(&k, dt);
      let rel = (acc - closed).abs() / closed.abs().max(1e-300);
      assert!(
        rel < 1e-4,
        "hurst={hurst}: quadrature={acc} closed={closed} rel={rel}"
      );
    }
  }

  /// `weights`/`nodes` reproduce the exact `evaluate` within 5e-3. Degree 150: degree 40 misses
  /// by about 5x at `t = 1e-2`, and degree 200 is past `MAX_STABLE_DEGREE`.
  #[test]
  fn volterra_kernel_exponential_sum_matches_evaluate() {
    let k = RlKernel::<f64>::new(0.3, 150);
    for &t in &[1e-2, 0.1, 0.5, 1.0] {
      let nodes = VolterraKernel::nodes(&k);
      let weights = VolterraKernel::weights(&k);
      let approx: f64 = (0..VolterraKernel::degree(&k))
        .map(|l| weights[l] * (-nodes[l] * t).exp())
        .sum();
      let truth = VolterraKernel::evaluate(&k, t);
      let rel = (approx - truth).abs() / truth.abs();
      assert!(rel < 5e-3, "t={t}: approx={approx} truth={truth} rel={rel}");
    }
  }

  /// The exp-sum should reproduce the power-law kernel to relative precision
  /// that improves with the Hurst exponent and degrades near t → 0.
  #[test]
  fn exp_sum_approximates_power_law() {
    let hurst = 0.1_f64;
    let k = RlKernel::<f64>::new(hurst, 40);
    let exponent = hurst - 0.5;
    for t in [0.2_f64, 1.0, 5.0] {
      let approx = k.exp_sum(t);
      let truth = t.powf(exponent);
      let rel = (approx - truth).abs() / truth;
      assert!(rel < 5e-3, "t={t} approx={approx} truth={truth} rel={rel}");
    }
  }

  #[test]
  fn laguerre_matches_scipy_reference_first_nodes() {
    // Reference values from scipy.special.roots_genlaguerre(20, -0.6)
    let (nodes, weights) = gen_laguerre_nodes_weights(20, -0.6);
    let scipy_first = [
      (0.023547480568583978_f64, 1.0134437918563453_f64),
      (0.25573619389320856, 0.622864701359439),
      (0.7340211023623413, 0.34792337656527667),
      (1.4612387213185818, 0.1575950982469561),
      (2.44197358108164, 0.05648501697792918),
    ];
    for (i, (xs, ws)) in scipy_first.iter().enumerate() {
      let dx = (nodes[i] - xs).abs();
      let dw = (weights[i] - ws).abs() / ws;
      assert!(
        dx < 1e-10,
        "node {i}: got {} vs scipy {xs} (diff {dx})",
        nodes[i]
      );
      assert!(
        dw < 1e-8,
        "weight {i}: got {} vs scipy {ws} (rel {dw})",
        weights[i]
      );
    }
  }

  #[test]
  fn weights_exp_x_stay_bounded_at_high_degree() {
    let (nodes, weights) = gen_laguerre_nodes_weights(40, -0.6);
    let eff_max = nodes
      .iter()
      .zip(weights.iter())
      .map(|(x, w)| w * x.exp())
      .fold(f64::NEG_INFINITY, f64::max);
    assert!(
      eff_max < 10.0,
      "w*exp(x) must be bounded; max={eff_max} indicates Golub-Welsch-style blowup"
    );
  }

  #[test]
  #[should_panic(expected = "hurst must satisfy `hurst > 0.0 && hurst < 0.5`, got hurst = 0.5")]
  fn rejects_h_at_half() {
    let _ = RlKernel::<f64>::new(0.5, 20);
  }

  #[test]
  #[should_panic(expected = "hurst must satisfy `hurst > 0.0 && hurst < 0.5`, got hurst = 0.7")]
  fn rejects_h_above_half() {
    let _ = RlKernel::<f64>::new(0.7, 20);
  }

  /// Degrees above the ceiling give non-finite weights with no panic of their own (see
  /// `MAX_STABLE_DEGREE`), so the caller gets a hard error instead.
  #[test]
  #[should_panic(
    expected = "degree must satisfy `degree <= Self::MAX_STABLE_DEGREE`, got degree = "
  )]
  fn rejects_degree_above_stability_ceiling() {
    let _ = RlKernel::<f64>::new(0.3, RlKernel::<f64>::MAX_STABLE_DEGREE + 1);
  }

  #[test]
  fn degree_default_scales_with_log_n() {
    assert_eq!(RlKernel::<f64>::default_degree(1000), 26);
    assert_eq!(RlKernel::<f64>::default_degree(10_000), 29);
  }

  /// The exp-sum approximation and the exact kernel are two different numbers, under two names.
  #[test]
  fn exp_sum_and_evaluate_are_distinct() {
    let k = RlKernel::<f64>::new(0.1, 40);
    let t = 0.7_f64;
    let exact = VolterraKernel::evaluate(&k, t);
    let rel = (k.exp_sum(t) / k.gamma_h_half / exact - 1.0).abs();
    assert!(rel < 5e-3, "rel={rel}");
    assert_eq!(k.scaled_weights.len(), k.nodes.len());
    assert_eq!(k.evaluate(t), exact);
    assert_ne!(k.evaluate(t), k.exp_sum(t));
  }
}
