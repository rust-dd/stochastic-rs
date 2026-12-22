//! One-factor Gaussian copula tranche `[A, D]`: the conditional pool loss by the
//! Andersen–Sidenius–Basu recursion, Gauss–Hermite over `Y`, and Vasicek's large-pool limit.
//!
//! $$
//! \mathrm{ETL}(t; A, D) = \mathbb E\bigl\[\min(\max(L_t - A, 0), D - A)\bigr\],\qquad
//! p_i(t \mid Y) = \Phi\\!\left(\frac{\Phi^{-1}(p_i(t)) - \sqrt{\rho}\\,Y}{\sqrt{1-\rho}}\right)
//! $$
//!
//! Reference: Andersen, Sidenius & Basu (2003), "All your hedges in one basket", Risk 16(11), 67–72
//! Reference: Laurent & Gregory (2005), Journal of Risk 7(4), 103–122
//! Reference: Vasicek (2002), "Loan portfolio value", Risk 15(12), 160–162
//! Reference: O'Kane (2008), Modelling Single-name and Multi-name Credit Derivatives, Ch. 12, 17–18

use std::num::NonZeroUsize;

use gauss_quad::GaussHermite;
use stochastic_rs_distributions::special::ndtri;
use stochastic_rs_distributions::special::norm_cdf;

use crate::credit::survival_curve::SurvivalCurve;
use crate::curves::DiscountCurve;

/// One name of the reference pool.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PoolName {
  /// Notional weight in the pool (weights sum to one).
  pub weight: f64,
  /// Recovery rate.
  pub recovery: f64,
  /// Probability that this name survives to each date.
  pub survival: SurvivalCurve<f64>,
}

impl PoolName {
  /// Weight is the fraction of pool notional assigned to this name.
  pub const fn new(weight: f64, recovery: f64, survival: SurvivalCurve<f64>) -> Self {
    Self {
      weight,
      recovery,
      survival,
    }
  }
}

/// Tranche `[attachment, detachment]` of the pool, as fractions of the pool
/// notional, with a running spread on the premium dates.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CdoTranche {
  pub(crate) attachment: f64,
  pub(crate) detachment: f64,
  /// Running spread (decimal).
  pub spread: f64,
  pub(crate) payment_times: Vec<f64>,
  /// Accrual fraction of each period.
  pub accrual: f64,
  pub(crate) correlation: f64,
  pub(crate) quadrature_nodes: usize,
  pub(crate) loss_buckets: usize,
}

/// Tranche valuation per unit of pool notional.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TrancheValuation {
  /// Expected tranche loss at each payment time, per unit of pool notional.
  pub expected_loss: Vec<f64>,
  /// Present value of the protection leg.
  pub protection_leg: f64,
  /// Present value of a running spread of one (the tranche's risky annuity).
  pub risky_annuity: f64,
  /// Premium leg at the contract spread.
  pub premium_leg: f64,
  /// Fair running spread `protection / annuity`.
  pub fair_spread: f64,
  /// Upfront the protection buyer pays for the contract spread
  /// (`protection − premium`).
  pub upfront: f64,
}

impl CdoTranche {
  /// Panics unless `0 ≤ attachment < detachment ≤ 1`, correlation is in `[0, 1)` and payment times
  /// are nonempty, positive and strictly increasing.
  pub fn new(
    attachment: f64,
    detachment: f64,
    spread: f64,
    payment_times: Vec<f64>,
    accrual: f64,
    correlation: f64,
  ) -> Self {
    assert!(
      (0.0..1.0).contains(&attachment),
      "attachment must satisfy `(0.0..1.0).contains(&attachment)`, got attachment = {attachment:?}"
    );
    assert!(
      attachment < detachment && detachment <= 1.0,
      "detachment must satisfy `attachment < detachment && detachment <= 1.0`, got \
       attachment = {attachment:?}, detachment = {detachment:?}"
    );
    assert!(
      (0.0..1.0).contains(&correlation),
      "correlation must satisfy `(0.0..1.0).contains(&correlation)`, got correlation = \
       {correlation:?}"
    );
    assert!(
      !payment_times.is_empty(),
      "payment_times must satisfy `!payment_times.is_empty()`, got payment_times.len() = 0"
    );
    for w in payment_times.windows(2) {
      assert!(
        w[0] < w[1],
        "payment_times must satisfy `w[0] < w[1]`, got adjacent times = {w:?}"
      );
    }
    assert!(
      payment_times[0] > 0.0,
      "payment_times must satisfy `payment_times[0] > 0.0`, got payment_times[0] = {:?}",
      payment_times[0]
    );
    Self {
      attachment,
      detachment,
      spread,
      payment_times,
      accrual,
      correlation,
      quadrature_nodes: 40,
      loss_buckets: 400,
    }
  }

  checked_inputs! {
    |p| Self {
      quadrature_nodes: p.quadrature_nodes,
      loss_buckets: p.loss_buckets,
      ..Self::new(p.attachment, p.detachment, p.spread, p.payment_times, p.accrual, p.correlation)
    };
    /// Pool loss fraction at which the tranche starts absorbing losses.
    attachment: f64 => with_attachment,
    /// Pool loss fraction at which the tranche is exhausted.
    detachment: f64 => with_detachment,
    /// Asset correlation `ρ` of the one-factor Gaussian copula.
    correlation: f64 => with_correlation,
    /// Premium payment times in years (increasing, last = maturity).
    payment_times: Vec<f64> => with_payment_times as [f64],
  }

  /// Gauss–Hermite nodes for the factor integral.
  pub fn quadrature_nodes(&self) -> usize {
    self.quadrature_nodes
  }

  /// Loss grid buckets per unit of pool notional (the ASB recursion rounds
  /// each name's loss to the grid).
  pub fn loss_buckets(&self) -> usize {
    self.loss_buckets
  }

  /// Panics unless there are at least two quadrature nodes and at least two loss buckets.
  pub fn with_resolution(mut self, quadrature_nodes: usize, loss_buckets: usize) -> Self {
    assert!(
      quadrature_nodes >= 2 && loss_buckets >= 2,
      "quadrature_nodes must satisfy `quadrature_nodes >= 2 && loss_buckets >= 2`, got quadrature_nodes = {quadrature_nodes:?}, loss_buckets = {loss_buckets:?}"
    );
    self.quadrature_nodes = quadrature_nodes;
    self.loss_buckets = loss_buckets;
    self
  }

  /// Expected tranche loss at `t` per unit of pool notional.
  pub fn expected_tranche_loss(&self, pool: &[PoolName], t: f64) -> f64 {
    let distribution = self.loss_distribution(pool, t);
    let unit = 1.0 / self.loss_buckets as f64;
    distribution
      .iter()
      .enumerate()
      .map(|(k, p)| p * tranche_payoff(k as f64 * unit, self.attachment, self.detachment))
      .sum()
  }

  /// Unconditional loss distribution on the grid `k / loss_buckets`,
  /// `k = 0..=loss_buckets`, at time `t`.
  pub fn loss_distribution(&self, pool: &[PoolName], t: f64) -> Vec<f64> {
    assert!(!pool.is_empty(), "the pool needs at least one name");
    let buckets = self.loss_buckets;
    let default_probabilities: Vec<f64> = pool
      .iter()
      .map(|n| n.survival.default_probability(t))
      .collect();
    // Each name's loss in grid units, split between the two neighbouring
    // grid points with the probabilities that preserve its expected loss.
    let loss_units: Vec<(usize, f64)> = pool
      .iter()
      .map(|n| {
        let units = n.weight * (1.0 - n.recovery) * buckets as f64;
        let whole = units.floor();
        (whole as usize, units - whole)
      })
      .collect();
    let thresholds: Vec<f64> = default_probabilities
      .iter()
      .map(|p| ndtri(p.clamp(1e-300, 1.0 - 1e-16)))
      .collect();
    let quad =
      GaussHermite::new(NonZeroUsize::new(self.quadrature_nodes).expect("non-zero node count"));
    let sqrt_rho = self.correlation.sqrt();
    let sqrt_one_minus = (1.0 - self.correlation).sqrt();
    let mut distribution = vec![0.0; buckets + 1];
    // E[g(Y)] for Y ~ N(0, 1) as (1/√π) Σ w_i g(√2 x_i).
    let mut weights_sum = 0.0;
    let nodes_and_weights = quad.nodes().zip(quad.weights());
    let mut scratch = vec![0.0; buckets + 1];
    for (x, w) in nodes_and_weights {
      let (x, w) = (*x, *w);
      let y = std::f64::consts::SQRT_2 * x;
      let conditional = asb_recursion(
        &thresholds
          .iter()
          .map(|&c| norm_cdf((c - sqrt_rho * y) / sqrt_one_minus))
          .collect::<Vec<f64>>(),
        &loss_units,
        buckets,
      );
      for (acc, p) in scratch.iter_mut().zip(&conditional) {
        *acc += w * p;
      }
      weights_sum += w;
    }
    for (acc, s) in distribution.iter_mut().zip(&scratch) {
      *acc = s / weights_sum;
    }
    distribution
  }

  /// Valuation on `pool` with `discount`; the fair spread is NaN when the risky annuity is not
  /// positive, as once the expected loss has consumed the tranche width.
  pub fn valuation(&self, pool: &[PoolName], discount: &DiscountCurve<f64>) -> TrancheValuation {
    let width = self.detachment - self.attachment;
    let expected_loss: Vec<f64> = self
      .payment_times
      .iter()
      .map(|&t| self.expected_tranche_loss(pool, t))
      .collect();
    let mut protection = 0.0;
    let mut annuity = 0.0;
    let mut prev_loss = 0.0;
    for (&t, &loss) in self.payment_times.iter().zip(&expected_loss) {
      let df = discount.discount_factor(t);
      protection += df * (loss - prev_loss);
      annuity += df * self.accrual * (width - 0.5 * (loss + prev_loss));
      prev_loss = loss;
    }
    let fair_spread = if annuity > 0.0 {
      protection / annuity
    } else {
      f64::NAN
    };
    TrancheValuation {
      expected_loss,
      protection_leg: protection,
      risky_annuity: annuity,
      premium_leg: self.spread * annuity,
      fair_spread,
      upfront: protection - self.spread * annuity,
    }
  }

  /// The protection buyer's net value, `protection − premium`, per unit of pool notional.
  pub fn npv(&self, pool: &[PoolName], discount: &DiscountCurve<f64>) -> f64 {
    self.valuation(pool, discount).upfront
  }

  /// Vasicek's large-homogeneous-pool expected tranche loss at default probability `p`:
  /// `E[min(max(lgd·Φ((Φ⁻¹(p) − √ρ Y)/√(1−ρ)) − A, 0), D − A)]`.
  pub fn large_pool_expected_tranche_loss(&self, p: f64, lgd: f64) -> f64 {
    let quad =
      GaussHermite::new(NonZeroUsize::new(self.quadrature_nodes).expect("non-zero node count"));
    let c = ndtri(p.clamp(1e-300, 1.0 - 1e-16));
    let sqrt_rho = self.correlation.sqrt();
    let sqrt_one_minus = (1.0 - self.correlation).sqrt();
    let mut acc = 0.0;
    let mut weights_sum = 0.0;
    for (x, w) in quad.nodes().zip(quad.weights()) {
      let (x, w) = (*x, *w);
      let y = std::f64::consts::SQRT_2 * x;
      let loss = lgd * norm_cdf((c - sqrt_rho * y) / sqrt_one_minus);
      acc += w * tranche_payoff(loss, self.attachment, self.detachment);
      weights_sum += w;
    }
    acc / weights_sum
  }
}

/// `min(max(loss − A, 0), D − A)`.
fn tranche_payoff(loss: f64, attachment: f64, detachment: f64) -> f64 {
  (loss - attachment).max(0.0).min(detachment - attachment)
}

/// Andersen–Sidenius–Basu pool-loss distribution on `0..=buckets` for independent defaults. A
/// loss of `k + f` units books `k + 1` with probability `f`, so the expected loss is exact.
fn asb_recursion(conditional_pd: &[f64], loss_units: &[(usize, f64)], buckets: usize) -> Vec<f64> {
  let mut dist = vec![0.0; buckets + 1];
  dist[0] = 1.0;
  let mut max_loss = 0usize;
  for (&p, &(units, spread)) in conditional_pd.iter().zip(loss_units) {
    if units == 0 && spread == 0.0 {
      continue;
    }
    let extra = usize::from(spread > 0.0);
    let upper = (max_loss + units + extra).min(buckets);
    let p_low = p * (1.0 - spread);
    let p_high = p * spread;
    for k in (0..=upper).rev() {
      let mut value = dist[k] * (1.0 - p);
      if k >= units {
        value += dist[k - units] * p_low;
      }
      if extra == 1 && k > units {
        value += dist[k - units - 1] * p_high;
      }
      dist[k] = value;
    }
    max_loss = upper;
  }
  dist
}

#[cfg(test)]
mod tests;
