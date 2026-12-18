//! Autocallable, phoenix and athena notes on one asset: an autocall redeems at par plus the accrued
//! coupon, else the coupon barrier is checked; at maturity, below the knock-in, par is at risk.
//!
//! Reference: Bouzoubaa & Osseiran (2010), "Exotic Options and Hybrids", §11
//! Reference: Kuklinski et al. (2016), arXiv:1608.00280
//! Reference: Cibrario et al. (2025), arXiv:2507.19039
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;
use stochastic_rs_stochastic::mc::McEstimate;

use crate::pricing::exotic::AutocallableNote;
use crate::pricing::exotic::assert_sigma;
use crate::pricing::mc_stats::par_estimate_normals;
use crate::pricing::mc_stats::pathless;

/// Barrier observation style for the knock-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum KnockInStyle {
  /// Knock-in barrier checked only at maturity.
  EuropeanAtMaturity,
  /// Knock-in barrier checked on each observation date.
  Discrete,
  /// Knock-in barrier monitored continuously (approximated by a fine grid).
  Continuous,
}

/// Monte Carlo price of an [`AutocallableNote`] on Gbm paths; continuous knock-in monitoring
/// takes `steps_per_period` steps between observation dates, the other styles one.
#[derive(Debug, Clone, Copy)]
pub struct AutocallablePricer<S: SeedExt = Unseeded> {
  /// Annualised Black–Scholes volatility.
  sigma: f64,
  n_paths: usize,
  steps_per_period: usize,
  /// Each call draws from a clone, so a `Deterministic` seed replays.
  pub seed: S,
}

impl AutocallablePricer {
  /// Panics unless `sigma` is finite and `>= 0`, `n_paths >= 1` and `steps_per_period >= 1`.
  pub fn new(sigma: f64, n_paths: usize, steps_per_period: usize) -> Self {
    assert_sigma(sigma);
    assert!(
      n_paths >= 1,
      "n_paths must satisfy `n_paths >= 1`, got n_paths = {n_paths:?}"
    );
    assert!(
      steps_per_period >= 1,
      "steps_per_period must satisfy `steps_per_period >= 1`, got steps_per_period = \
       {steps_per_period:?}"
    );
    Self {
      sigma,
      n_paths,
      steps_per_period,
      seed: Unseeded,
    }
  }
}

impl<S: SeedExt> AutocallablePricer<S> {
  /// Selects the random stream used for reproducible simulations.
  pub fn with_seed<S2: SeedExt>(self, seed: S2) -> AutocallablePricer<S2> {
    AutocallablePricer {
      sigma: self.sigma,
      n_paths: self.n_paths,
      steps_per_period: self.steps_per_period,
      seed,
    }
  }

  /// Present value at spot `s`, the level the note's barriers are fractions of: NaN for a NaN
  /// query or a spot not positive. Panics on a note with no observation date.
  pub fn price(&self, note: &AutocallableNote, s: f64, r: f64, q: f64) -> McEstimate<f64> {
    let n_obs = note.observation_times.len();
    assert!(
      n_obs > 0,
      "observation_times must satisfy `observation_times.len() > 0`, got observation_times.len() \
       = 0"
    );
    if s.is_nan() || s <= 0.0 || r.is_nan() || q.is_nan() {
      return pathless(f64::NAN);
    }
    let auto_b = note.autocall_barrier * s;
    let coup_b = note.coupon_barrier * s;
    let ki_b = note.knock_in_barrier * s;
    let times = &note.observation_times;
    let style = note.knock_in_style;
    let memory = note.memory;
    let coupon = note.coupon;
    let notional = note.notional;
    let sub_steps = match style {
      KnockInStyle::Continuous => self.steps_per_period,
      _ => 1,
    };
    let mut previous = 0.0;
    let schedule = ndarray::Array1::from_iter(times.iter().map(|&t| {
      let dt = (t - previous) / sub_steps as f64;
      previous = t;
      let drift = (r - q - 0.5 * self.sigma * self.sigma) * dt;
      (drift, self.sigma * dt.sqrt(), (-r * t).exp())
    }));
    let maturity_discount = schedule[n_obs - 1].2;

    par_estimate_normals(self.n_paths, n_obs * sub_steps, 1.0, &self.seed, |path| {
      let mut spot = s;
      let mut pv = 0.0;
      let mut missed = 0.0;
      let mut breached = false;
      for (&(drift, vol, discount), draws) in schedule.iter().zip(path.chunks_exact(sub_steps)) {
        for &z in draws {
          spot *= (drift + vol * z).exp();
          if matches!(style, KnockInStyle::Continuous) && spot <= ki_b {
            breached = true;
          }
        }
        if matches!(style, KnockInStyle::Discrete) && spot <= ki_b {
          breached = true;
        }
        if spot >= auto_b {
          return pv + notional * (1.0 + coupon + missed) * discount;
        }
        if spot >= coup_b {
          pv += notional * (coupon + missed) * discount;
          missed = 0.0;
        } else if memory {
          missed += coupon;
        }
      }
      if matches!(style, KnockInStyle::EuropeanAtMaturity) && spot <= ki_b {
        breached = true;
      }
      let principal = if breached {
        notional * (spot / s)
      } else {
        notional
      };
      pv + principal * maturity_discount
    })
  }
}

#[cfg(test)]
mod tests {
  use ndarray::Array1;
  use ndarray::array;
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  fn quarterly_obs(years: f64, n: usize) -> Array1<f64> {
    let dt = years / n as f64;
    Array1::from_iter((1..=n).map(|i| i as f64 * dt))
  }

  fn note(observation_times: Array1<f64>, autocall_barrier: f64, coupon: f64) -> AutocallableNote {
    AutocallableNote {
      notional: 100.0,
      observation_times,
      autocall_barrier,
      coupon_barrier: 0.7,
      coupon,
      knock_in_barrier: 0.6,
      knock_in_style: KnockInStyle::EuropeanAtMaturity,
      memory: false,
    }
  }

  /// An autocall barrier far below the spot redeems at the first date, `N (1 + c) e^{-r t_1}`.
  #[test]
  fn deep_in_autocall_redeems_first_period() {
    let note = note(array![0.25, 0.5, 0.75, 1.0], 0.5, 0.04);
    let price = AutocallablePricer::new(0.20, 20_000, 4)
      .with_seed(Deterministic::new(42))
      .price(&note, 100.0, 0.03, 0.0)
      .mean;
    let expected = 100.0 * 1.04 * (-0.03_f64 * 0.25).exp();
    let rel = (price - expected).abs() / expected;
    assert!(rel < 0.01, "price={price}, expected={expected}, rel={rel}");
  }

  /// Memory (athena) version is at least as expensive as phoenix
  /// (no-memory).
  #[test]
  fn memory_premium_over_phoenix() {
    let phoenix = AutocallableNote {
      coupon_barrier: 0.75,
      knock_in_barrier: 0.65,
      ..note(quarterly_obs(2.0, 8), 1.0, 0.025)
    };
    let athena = AutocallableNote {
      memory: true,
      ..phoenix.clone()
    };
    let pricer = AutocallablePricer::new(0.30, 30_000, 4).with_seed(Deterministic::new(42));
    let price = |n: &AutocallableNote| pricer.price(n, 100.0, 0.03, 0.01).mean;
    assert!(price(&athena) >= price(&phoenix) - 1e-3);
  }

  /// Continuous knock-in monitoring should give a price below or equal to
  /// the European-at-maturity knock-in (more chances to breach).
  #[test]
  fn continuous_ki_below_european_ki() {
    let euro = AutocallableNote {
      knock_in_barrier: 0.65,
      ..note(quarterly_obs(1.0, 4), 1.05, 0.03)
    };
    let cont = AutocallableNote {
      knock_in_style: KnockInStyle::Continuous,
      ..euro.clone()
    };
    let pricer = AutocallablePricer::new(0.30, 50_000, 8).with_seed(Deterministic::new(42));
    let price = |n: &AutocallableNote| pricer.price(n, 100.0, 0.03, 0.0).mean;
    assert!(price(&cont) <= price(&euro) + 1e-2);
  }

  /// At near-zero volatility, with spot strictly above the autocall barrier,
  /// all paths must redeem at the first observation date.
  #[test]
  fn zero_vol_spot_above_autocall() {
    let note = AutocallableNote {
      coupon_barrier: 0.5,
      knock_in_barrier: 0.4,
      ..note(array![0.5, 1.0], 0.95, 0.05)
    };
    let price = AutocallablePricer::new(1e-6, 5_000, 1)
      .with_seed(Deterministic::new(42))
      .price(&note, 120.0, 0.0, 0.0)
      .mean;
    let expected = 100.0 * 1.05;
    let rel = (price - expected).abs() / expected;
    assert!(rel < 0.005, "price={price}");
  }
}
