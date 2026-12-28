//! Monte Carlo basket pricer and the average it is struck against.

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_stochastic::mc::McEstimate;

use crate::OptionType;
use crate::QuantError;
use crate::pricing::mc_stats::correlation_factor;
use crate::pricing::mc_stats::off_domain;
use crate::pricing::mc_stats::par_estimate_draws;
use crate::pricing::mc_stats::pathless;
use crate::pricing::rainbow::assert_volatilities;
use crate::traits::RealExt;

/// Which average the basket is struck against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasketAverageType {
  /// $\sum_i w_i S_{i,T}$.
  Arithmetic,
  /// $\prod_i S_{i,T}^{w_i}$.
  Geometric,
}

/// Monte Carlo arithmetic or geometric basket with correlated asset returns.
#[derive(Debug, Clone)]
pub struct McBasketPricer<S: SeedExt = Unseeded> {
  /// Weights — a term of the contract, not a market quote.
  pub weights: Array1<f64>,
  /// Average type — likewise a term of the contract.
  pub avg_type: BasketAverageType,
  /// Annualised Black–Scholes volatility of each asset.
  sigma: Array1<f64>,
  /// Correlation matrix.
  pub rho: Array2<f64>,
  /// Number of MC paths.
  n_paths: usize,
  /// Each call draws from a clone, so a `Deterministic` seed replays.
  pub seed: S,
}

impl McBasketPricer {
  /// Panics unless every `sigma[i]` is finite and `>= 0` and `n_paths >= 1`; `rho`, the weights
  /// and the dimensions are data, which [`try_price`](Self::try_price) reports as an `Err`.
  pub fn new(
    weights: Array1<f64>,
    avg_type: BasketAverageType,
    sigma: Array1<f64>,
    rho: Array2<f64>,
    n_paths: usize,
  ) -> Self {
    assert_volatilities(&sigma);
    assert!(
      n_paths >= 1,
      "n_paths must satisfy `n_paths >= 1`, got n_paths = {n_paths:?}"
    );
    Self {
      weights,
      avg_type,
      sigma,
      rho,
      n_paths,
      seed: Unseeded,
    }
  }
}

impl<S: SeedExt> McBasketPricer<S> {
  /// Selects the random stream used for reproducible simulations.
  pub fn with_seed<S2: SeedExt>(self, seed: S2) -> McBasketPricer<S2> {
    McBasketPricer {
      weights: self.weights,
      avg_type: self.avg_type,
      sigma: self.sigma,
      rho: self.rho,
      n_paths: self.n_paths,
      seed,
    }
  }

  /// Returns an error for inconsistent asset counts or invalid weights or correlation data.
  /// A query outside the pricing domain gives a NaN estimate.
  pub fn try_price(
    &self,
    s: ArrayView1<'_, f64>,
    k: f64,
    r: f64,
    q: ArrayView1<'_, f64>,
    tau: f64,
    option_type: OptionType,
  ) -> Result<McEstimate<f64>, QuantError> {
    let n_assets = s.len();
    let l = correlation_factor(
      self.rho.view(),
      n_assets,
      &[
        ("weights, one per asset", self.weights.len()),
        ("sigma, one per asset", self.sigma.len()),
        ("q, one per asset", q.len()),
      ],
    )?;
    if let Some(i) = self.weights.iter().position(|w| !w.is_finite()) {
      return Err(QuantError::invalid(
        "weights",
        format!("weight {i} must be finite"),
      ));
    }
    let mut positive = s.iter().copied().collect::<Vec<f64>>();
    let mut others = q.iter().copied().chain([r]).collect::<Vec<f64>>();
    // A negative weight lets the arithmetic basket end below zero, so its strike is a spread's.
    let free_strike =
      self.avg_type == BasketAverageType::Arithmetic && self.weights.iter().any(|&w| w < 0.0);
    if free_strike {
      &mut others
    } else {
      &mut positive
    }
    .push(k);
    if off_domain(&positive, &others, tau) {
      return Ok(pathless(f64::NAN));
    }
    let drifts = Array1::from_shape_fn(n_assets, |i| {
      (r - q[i] - 0.5 * self.sigma[i] * self.sigma[i]) * tau
    });
    let vols = self.sigma.mapv(|v| v * tau.sqrt());
    let phi = match option_type {
      OptionType::Call => 1.0,
      OptionType::Put => -1.0,
    };
    let n_paths = self.n_paths;

    let mut normal = SimdNormal::new(0.0, 1.0).seeded(&self.seed.clone());
    let payoff = |z: &[f64]| {
      let prices = (0..n_assets).map(|i| {
        let mut acc = 0.0;
        for j in 0..=i {
          acc += l[[i, j]] * z[j];
        }
        s[i] * (drifts[i] + vols[i] * acc).exp()
      });
      let basket = match self.avg_type {
        BasketAverageType::Arithmetic => prices.enumerate().map(|(i, x)| self.weights[i] * x).sum(),
        BasketAverageType::Geometric => self
          .weights
          .iter()
          .zip(prices)
          .fold(0.0, |sum, (w, x)| sum + w * x.ln())
          .exp(),
      };
      (phi * (basket - k)).max_or_nan(0.0)
    };
    Ok(par_estimate_draws(
      n_paths,
      n_assets,
      32,
      (-r * tau).exp(),
      |out| normal.fill_slice(out),
      payoff,
    ))
  }

  /// Panics on data errors reported by [`Self::try_price`]. An invalid pricing query gives NaN.
  pub fn price_option(
    &self,
    s: ArrayView1<'_, f64>,
    k: f64,
    r: f64,
    q: ArrayView1<'_, f64>,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    self
      .try_price(s, k, r, q, tau, option_type)
      .unwrap_or_else(|err| panic!("{err}"))
  }

  /// Price the basket call at one query point.
  pub fn price_call(
    &self,
    s: ArrayView1<'_, f64>,
    k: f64,
    r: f64,
    q: ArrayView1<'_, f64>,
    tau: f64,
  ) -> McEstimate<f64> {
    self.price_option(s, k, r, q, tau, OptionType::Call)
  }

  /// Price the basket put at one query point.
  pub fn price_put(
    &self,
    s: ArrayView1<'_, f64>,
    k: f64,
    r: f64,
    q: ArrayView1<'_, f64>,
    tau: f64,
  ) -> McEstimate<f64> {
    self.price_option(s, k, r, q, tau, OptionType::Put)
  }
}
