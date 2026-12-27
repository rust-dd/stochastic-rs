//! CGMYSV Monte Carlo pricers: European, American by Longstaff–Schwartz, arithmetic Asian and
//! discretely monitored barrier, as Kim (2021) §4.1–§4.3.
//!
//! Reference: Kim (2021), arXiv:2101.11001, §4

use ndarray::Array1;
use ndarray::Array2;
use ndarray::Axis;
use ndarray::ShapeBuilder;
use ndarray::parallel::prelude::*;
use ndarray::s;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_stochastic::mc::McEstimate;
use stochastic_rs_stochastic::mc::Welford;
use stochastic_rs_stochastic::traits::PathSampler;
use stochastic_rs_stochastic::volatility::svcgmy::Svcgmy;

use super::model::CgmysvParams;
use crate::OptionType;
use crate::pricing::barrier::BarrierType;
use crate::pricing::digital::expired;
use crate::pricing::digital::in_log_domain;
use crate::pricing::digital::vanilla_payoff;
use crate::pricing::exotic::BarrierOption;
use crate::pricing::mc_stats::pathless;
use crate::traits::ProcessExt;

/// Monte Carlo pricer for the CGMYSV model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CgmysvPricer<S: SeedExt = Unseeded> {
  params: CgmysvParams,
  n_paths: usize,
  n_steps: usize,
  n_jumps: usize,
  /// Each call samples from a clone, so a `Deterministic` seed replays.
  pub seed: S,
}

impl CgmysvPricer {
  /// Panics on invalid parameters, zero paths or steps, or if adding the initial time or
  /// arrival to the step or jump count would overflow.
  #[track_caller]
  pub fn new(params: CgmysvParams, n_paths: usize, n_steps: usize, n_jumps: usize) -> Self {
    params.check();
    assert!(
      n_paths > 0,
      "n_paths must satisfy `n_paths > 0`, got n_paths = {n_paths:?}"
    );
    assert!(
      (1..usize::MAX).contains(&n_steps),
      "n_steps must satisfy `(1..usize::MAX).contains(&n_steps)`, got n_steps = {n_steps:?}"
    );
    assert!(
      n_jumps < usize::MAX,
      "n_jumps must satisfy `n_jumps < usize::MAX`, got n_jumps = {n_jumps:?}"
    );
    Self {
      params,
      n_paths,
      n_steps,
      n_jumps,
      seed: Unseeded,
    }
  }
}

impl<S: SeedExt> CgmysvPricer<S> {
  /// Parameters of the CGMY process and its CIR clock.
  pub fn params(&self) -> &CgmysvParams {
    &self.params
  }

  /// Panics if the parameters fail [`CgmysvParams::new`]'s checks.
  #[track_caller]
  pub fn with_params(self, params: CgmysvParams) -> Self {
    CgmysvPricer::new(params, self.n_paths, self.n_steps, self.n_jumps).with_seed(self.seed)
  }

  /// Paths per price estimate.
  pub fn n_paths(&self) -> usize {
    self.n_paths
  }

  /// Panics on zero paths.
  #[track_caller]
  pub fn with_n_paths(self, n_paths: usize) -> Self {
    CgmysvPricer::new(self.params, n_paths, self.n_steps, self.n_jumps).with_seed(self.seed)
  }

  /// Time steps per path, excluding the initial spot.
  pub fn n_steps(&self) -> usize {
    self.n_steps
  }

  /// Panics unless the step count is in `1..usize::MAX`.
  #[track_caller]
  pub fn with_n_steps(self, n_steps: usize) -> Self {
    CgmysvPricer::new(self.params, self.n_paths, n_steps, self.n_jumps).with_seed(self.seed)
  }

  /// Explicit jump terms per path, excluding the normal remainder.
  pub fn n_jumps(&self) -> usize {
    self.n_jumps
  }

  /// Panics at `usize::MAX`, which leaves no room for the initial arrival.
  #[track_caller]
  pub fn with_n_jumps(self, n_jumps: usize) -> Self {
    CgmysvPricer::new(self.params, self.n_paths, self.n_steps, n_jumps).with_seed(self.seed)
  }

  /// Selects the random stream used for reproducible simulations.
  pub fn with_seed<S2: SeedExt>(self, seed: S2) -> CgmysvPricer<S2> {
    CgmysvPricer {
      params: self.params,
      n_paths: self.n_paths,
      n_steps: self.n_steps,
      n_jumps: self.n_jumps,
      seed,
    }
  }

  fn process(&self, tau: f64) -> Svcgmy<f64, S> {
    let p = &self.params;
    let n = self.n_steps + 1;

    Svcgmy::new(
      p.lambda_plus,
      p.lambda_minus,
      p.alpha,
      p.kappa,
      p.eta,
      p.zeta,
      p.rho,
      n,
      self.n_jumps,
      Some(p.rho * p.v0),
      p.v0,
      Some(tau),
      self.seed.clone(),
    )
  }

  fn spot_at(
    &self,
    s: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> impl Fn(&Array1<f64>, usize) -> f64 + Sync {
    let dt = tau / self.n_steps as f64;
    let terms = Array1::from_shape_fn(self.n_steps, |i| {
      let t = (i + 1) as f64 * dt;
      ((r - q) * t, self.params.omega(t))
    });
    move |log, step| {
      let (drift, omega) = terms[step - 1];
      s * (drift + log[step] - omega).exp()
    }
  }

  /// Each exercise date is contiguous across paths. Only one raw path per chunk is live.
  fn generate_price_paths(&self, s: f64, r: f64, q: f64, tau: f64) -> (Array2<f64>, Array2<f64>) {
    let process = self.process(tau);
    let spot = self.spot_at(s, r, q, tau);
    let n = self.n_steps + 1;
    let mut prices = Array2::zeros((self.n_paths, n).f());
    let mut variances = Array2::zeros((self.n_paths, n).f());
    let mut prices_left = prices.view_mut();
    let mut variances_left = variances.view_mut();
    let mut chunks = Vec::new();
    for (sampler, count) in process.chunked_samplers(self.n_paths) {
      let (p, rest) = prices_left.split_at(Axis(0), count);
      prices_left = rest;
      let (v, rest) = variances_left.split_at(Axis(0), count);
      variances_left = rest;
      chunks.push((sampler, p, v));
    }
    chunks
      .into_par_iter()
      .for_each(|(mut sampler, mut p, mut v)| {
        let mut out = std::array::from_fn(|_| Array1::zeros(n));
        for (mut path, mut variance) in p.rows_mut().into_iter().zip(v.rows_mut()) {
          sampler.sample_into(&mut out);
          variance.assign(&out[1]);
          path[0] = s;
          for m in 1..n {
            path[m] = spot(&out[0], m);
          }
        }
      });
    (prices, variances)
  }

  /// Price a European option via Monte Carlo (Section 4.1); its payoff at `tau = 0`, NaN for a
  /// NaN query or, before expiry, a spot or strike that is not positive, as the three below.
  pub fn price_european(
    &self,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    if let Some(expired) = off_paths(s, k, r, q, tau, || vanilla_payoff(option_type, s, k)) {
      return expired;
    }
    let process = self.process(tau);
    let time = self.n_steps as f64 * (tau / self.n_steps as f64);
    let drift = (r - q) * time;
    let omega = self.params.omega(time);
    let chunks = process
      .chunked_samplers(self.n_paths)
      .into_par_iter()
      .map(|(mut sampler, count)| {
        let mut stats = Welford::default();
        let mut out = std::array::from_fn(|_| Array1::zeros(self.n_steps + 1));
        for _ in 0..count {
          sampler.sample_into(&mut out);
          let price = s * (drift + out[0][self.n_steps] - omega).exp();
          stats.push(vanilla_payoff(option_type, price, k));
        }
        stats
      })
      .collect::<Vec<_>>();
    let mut result = Welford::default();
    for chunk in chunks {
      result.merge(&chunk);
    }
    let discount = (-r * tau).exp();
    McEstimate::new(
      discount * result.mean(),
      discount * result.std_err(),
      result.count(),
    )
  }

  #[cfg(test)]
  fn european_on_paths(
    &self,
    s_paths: &Array2<f64>,
    k: f64,
    r: f64,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    let discount = (-r * tau).exp();
    let payoffs: Vec<f64> = (0..self.n_paths)
      .map(|i| {
        let s_t = s_paths[[i, self.n_steps]];
        vanilla_payoff(option_type, s_t, k)
      })
      .collect();

    mc_stats(&payoffs, discount)
  }

  /// An American option by Longstaff–Schwartz (§4.2) on Rachev et al.'s (2011, Ch. 15) basis
  /// $\\{1,\\,S_t,\\,S_t^2,\\,\sigma_t,\\,\sigma_t^2,\\,\sigma_t S_t\\}$.
  pub fn price_american(
    &self,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    if let Some(expired) = off_paths(s, k, r, q, tau, || vanilla_payoff(option_type, s, k)) {
      return expired;
    }
    let (s_paths, v_paths) = self.generate_price_paths(s, r, q, tau);
    self.american_on_paths(&s_paths, &v_paths, k, r, tau, option_type)
  }

  fn american_on_paths(
    &self,
    s_paths: &Array2<f64>,
    v_paths: &Array2<f64>,
    k: f64,
    r: f64,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    let dt = tau / self.n_steps as f64;

    let payoff = |s: f64| vanilla_payoff(option_type, s, k);

    let n = self.n_paths;
    let mut cf = s_paths.column(self.n_steps).mapv(payoff);
    let mut cf_time = Array1::from_elem(n, self.n_steps);
    let discounts = Array1::from_shape_fn(self.n_steps, |m| (-r * dt * m as f64).exp());

    let n_basis = 6;
    let mut itm = Vec::with_capacity(n);
    let mut x = Array2::zeros((n, n_basis));
    let mut y = Array1::zeros(n);
    for step in (1..self.n_steps).rev() {
      itm.clear();
      let spots = s_paths.column(step);
      let variances = v_paths.column(step);
      itm.extend((0..n).filter(|&i| payoff(spots[i]) > 0.0));
      let n_itm = itm.len();
      if n_itm <= n_basis + 1 {
        continue;
      }

      for (row, &idx) in itm.iter().enumerate() {
        y[row] = cf[idx] * discounts[cf_time[idx] - step];
        let s_val = spots[idx];
        let sigma = variances[idx].max(0.0).sqrt();
        x[[row, 0]] = 1.0;
        x[[row, 1]] = s_val;
        x[[row, 2]] = s_val * s_val;
        x[[row, 3]] = sigma;
        x[[row, 4]] = sigma * sigma;
        x[[row, 5]] = sigma * s_val;
      }

      let x_mat = x.slice(s![..n_itm, ..]);
      let Some(beta) = crate::linalg::lstsq_svd(x_mat, y.slice(s![..n_itm]), 1e-10) else {
        continue;
      };

      for (row, &idx) in itm.iter().enumerate() {
        let continuation: f64 = (0..n_basis).map(|j| x_mat[(row, j)] * beta[j]).sum();
        let exercise_val = payoff(spots[idx]);
        if exercise_val > continuation {
          cf[idx] = exercise_val;
          cf_time[idx] = step;
        }
      }
    }

    let disc = (-r * dt).exp();
    for (value, step) in cf.iter_mut().zip(cf_time) {
      *value *= disc.powi(step as i32);
    }
    mc_stats(cf.as_slice().expect("contiguous payoffs"), 1.0)
  }

  /// Price an Asian option (arithmetic average) via Monte Carlo (Section 4.3); at `tau = 0` the
  /// payoff on the spot.
  pub fn price_asian(
    &self,
    s: f64,
    k: f64,
    r: f64,
    q: f64,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    if let Some(expired) = off_paths(s, k, r, q, tau, || vanilla_payoff(option_type, s, k)) {
      return expired;
    }
    let spot = self.spot_at(s, r, q, tau);
    let discount = (-r * tau).exp();
    let payoffs = self.process(tau).sample_map(self.n_paths, |[log, _]| {
      let avg = (1..=self.n_steps).map(|m| spot(log, m)).sum::<f64>() / self.n_steps as f64;
      vanilla_payoff(option_type, avg, k)
    });
    mc_stats(&payoffs, discount)
  }

  /// Monitors the initial spot and every step. A knock-out pays its rebate at the first hit,
  /// a knock-in at expiry if the barrier was never hit.
  pub fn price_barrier(
    &self,
    option: &BarrierOption,
    s: f64,
    r: f64,
    q: f64,
    tau: f64,
  ) -> McEstimate<f64> {
    let BarrierOption {
      strike: k,
      barrier: h,
      rebate,
      barrier_type,
      option_type,
    } = *option;
    if !h.is_finite() || s.is_nan() || k.is_nan() {
      return pathless(f64::NAN);
    }
    let up = matches!(barrier_type, BarrierType::UpAndOut | BarrierType::UpAndIn);
    let knock_in = matches!(barrier_type, BarrierType::DownAndIn | BarrierType::UpAndIn);
    let breached = |x: f64| if up { x >= h } else { x <= h };
    let knocked = breached(s);
    let at_expiry = || {
      if knocked == knock_in {
        vanilla_payoff(option_type, s, k)
      } else {
        rebate
      }
    };
    if let Some(expired) = off_paths(s, k, r, q, tau, at_expiry) {
      return expired;
    }
    if knocked {
      return if knock_in {
        self.price_european(s, k, r, q, tau, option_type)
      } else {
        pathless(rebate)
      };
    }
    if rebate.is_nan() {
      return pathless(f64::NAN);
    }

    let price = self.spot_at(s, r, q, tau);
    let dt = tau / self.n_steps as f64;
    let discount = (-r * tau).exp();
    // Only a nonzero knock-out rebate mixes payment dates. For a common date, keep the
    // original reduction order and discount once after computing the sample statistics.
    let mixed_dates = !knock_in && rebate != 0.0;
    let terminal_discount = if mixed_dates { discount } else { 1.0 };
    let payoffs = self.process(tau).sample_map(self.n_paths, |[log, _]| {
      let mut hit = false;
      for step in 1..=self.n_steps {
        let spot = price(log, step);
        if spot.is_nan() {
          return f64::NAN;
        }
        if breached(spot) {
          if !knock_in {
            return if mixed_dates {
              rebate * (-r * (step as f64 * dt)).exp()
            } else {
              0.0
            };
          }
          hit = true;
          break;
        }
      }
      if knock_in && !hit {
        rebate
      } else {
        terminal_discount * vanilla_payoff(option_type, price(log, self.n_steps), k)
      }
    });
    mc_stats(&payoffs, if mixed_dates { 1.0 } else { discount })
  }
}

fn off_paths(
  s: f64,
  k: f64,
  r: f64,
  q: f64,
  tau: f64,
  payoff: impl FnOnce() -> f64,
) -> Option<McEstimate<f64>> {
  expired(tau, &[r, q], payoff)
    .or_else(|| (!in_log_domain(&[s, k], &[r, q])).then_some(f64::NAN))
    .map(pathless)
}

/// Compute MC price estimate and standard error from discounted payoffs.
fn mc_stats(payoffs: &[f64], discount: f64) -> McEstimate<f64> {
  let n = payoffs.len() as f64;
  let mean = payoffs.iter().sum::<f64>() / n;
  let variance = payoffs.iter().map(|&p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0);
  McEstimate::new(
    discount * mean,
    discount * (variance / n).sqrt(),
    payoffs.len(),
  )
}

#[cfg(test)]
mod tests;
