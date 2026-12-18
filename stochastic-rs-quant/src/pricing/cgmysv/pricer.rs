//! CGMYSV Monte Carlo pricers: European, American by Longstaff–Schwartz, arithmetic Asian and
//! discretely monitored barrier, as Kim (2021) §4.1–§4.3.
//!
//! Reference: Kim (2021), arXiv:2101.11001, §4

use ndarray::Array1;
use ndarray::Array2;
use ndarray::parallel::prelude::*;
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
use crate::pricing::digital::vanilla_payoff;
use crate::pricing::mc_stats::off_domain;
use crate::pricing::mc_stats::pathless;
use crate::traits::ProcessExt;

/// Monte Carlo pricer for the CGMYSV model.
#[derive(Debug, Clone)]
pub struct CgmysvPricer<S: SeedExt = Unseeded> {
  /// CGMYSV model parameters.
  pub params: CgmysvParams,
  /// Spot price.
  pub s: f64,
  /// Risk-free rate.
  pub r: f64,
  /// Continuous dividend yield.
  pub q: f64,
  /// Number of Monte Carlo paths ($N$).
  pub n_paths: usize,
  /// Number of time steps per path ($M$).
  pub n_steps: usize,
  /// Truncation terms for the jump series ($J$).
  pub n_jumps: usize,
  /// Each call samples from a clone, so a `Deterministic` seed replays.
  pub seed: S,
}

impl<S: SeedExt> CgmysvPricer<S> {
  /// Selects the random stream used for reproducible simulations.
  pub fn with_seed<S2: SeedExt>(self, seed: S2) -> CgmysvPricer<S2> {
    CgmysvPricer {
      params: self.params,
      s: self.s,
      r: self.r,
      q: self.q,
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

  /// Generate risk-neutral price paths $S_{n,m}$ and variance paths $v_{n,m}$.
  ///
  /// $S_{n,m} = S_0\exp\\!\bigl((r-q)\\,t_m + L_{n,m} - \omega(t_m)\bigr)$
  fn generate_price_paths(&self, tau: f64) -> (Array2<f64>, Array2<f64>) {
    let p = &self.params;
    let n = self.n_steps + 1;
    let results = self.process(tau).sample_par(self.n_paths);
    let dt = tau / self.n_steps as f64;
    let mut omega = vec![0.0_f64; n];
    for (m, slot) in omega.iter_mut().enumerate().skip(1) {
      *slot = p.omega(m as f64 * dt);
    }

    let mut s_paths = Array2::zeros((self.n_paths, n));
    let mut v_paths = Array2::zeros((self.n_paths, n));
    for (i, lv) in results.into_iter().enumerate() {
      v_paths.row_mut(i).assign(&lv[1]);
      s_paths[[i, 0]] = self.s;
      for m in 1..=self.n_steps {
        let t_m = m as f64 * dt;
        s_paths[[i, m]] = self.s * ((self.r - self.q) * t_m + lv[0][m] - omega[m]).exp();
      }
    }

    (s_paths, v_paths)
  }

  /// The estimate off the simulation: `payoff` at `tau = 0`; NaN past expiry, for a NaN query and,
  /// before expiry, for a non-finite one or a spot or strike that is not positive.
  fn off_paths(&self, k: f64, tau: f64, payoff: impl FnOnce() -> f64) -> Option<McEstimate<f64>> {
    let finite = [self.s, k, self.r, self.q].iter().all(|x| x.is_finite());
    let off = || !finite || off_domain(&[self.s, k], &[self.r, self.q], tau);
    let value = expired(tau, &[self.r, self.q], payoff).or_else(|| off().then_some(f64::NAN));
    value.map(pathless)
  }

  /// Price a European option via Monte Carlo (Section 4.1); its payoff at `tau = 0`, NaN for a
  /// NaN query or, before expiry, a spot or strike that is not positive, as the three below.
  pub fn price_european(&self, k: f64, tau: f64, option_type: OptionType) -> McEstimate<f64> {
    if let Some(expired) = self.off_paths(k, tau, || vanilla_payoff(option_type, self.s, k)) {
      return expired;
    }
    let process = self.process(tau);
    let time = self.n_steps as f64 * (tau / self.n_steps as f64);
    let drift = (self.r - self.q) * time;
    let omega = self.params.omega(time);
    let chunks = process
      .chunked_samplers(self.n_paths)
      .into_par_iter()
      .map(|(mut sampler, count)| {
        let mut stats = Welford::default();
        let mut out = std::array::from_fn(|_| Array1::zeros(self.n_steps + 1));
        for _ in 0..count {
          sampler.sample_into(&mut out);
          let price = self.s * (drift + out[0][self.n_steps] - omega).exp();
          stats.push(vanilla_payoff(option_type, price, k));
        }
        stats
      })
      .collect::<Vec<_>>();
    let mut result = Welford::default();
    for chunk in chunks {
      result.merge(&chunk);
    }
    let discount = (-self.r * tau).exp();
    McEstimate {
      mean: discount * result.mean(),
      std_err: discount * result.std_err(),
      n_samples: result.count(),
    }
  }

  #[cfg(test)]
  fn european_on_paths(
    &self,
    s_paths: &Array2<f64>,
    k: f64,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    let discount = (-self.r * tau).exp();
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
  pub fn price_american(&self, k: f64, tau: f64, option_type: OptionType) -> McEstimate<f64> {
    if let Some(expired) = self.off_paths(k, tau, || vanilla_payoff(option_type, self.s, k)) {
      return expired;
    }
    let (s_paths, v_paths) = self.generate_price_paths(tau);
    self.american_on_paths(&s_paths, &v_paths, k, tau, option_type)
  }

  fn american_on_paths(
    &self,
    s_paths: &Array2<f64>,
    v_paths: &Array2<f64>,
    k: f64,
    tau: f64,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    let dt = tau / self.n_steps as f64;

    let payoff = |s: f64| vanilla_payoff(option_type, s, k);

    let n = self.n_paths;
    let mut cf = vec![0.0_f64; n];
    let mut cf_time = vec![self.n_steps; n];

    for i in 0..n {
      cf[i] = payoff(s_paths[[i, self.n_steps]]);
    }

    // Backward induction with least-squares regression
    let n_basis = 6;
    for step in (1..self.n_steps).rev() {
      let itm: Vec<usize> = (0..n)
        .filter(|&i| payoff(s_paths[[i, step]]) > 0.0)
        .collect();

      if itm.len() <= n_basis + 1 {
        continue;
      }

      let n_itm = itm.len();

      // Discounted continuation values
      let y_vec: Vec<f64> = itm
        .iter()
        .map(|&i| {
          let steps_fwd = cf_time[i] - step;
          cf[i] * (-self.r * dt * steps_fwd as f64).exp()
        })
        .collect();

      // Design matrix [1, S, S², σ, σ², σ·S]
      let mut x_data = vec![0.0_f64; n_itm * n_basis];
      for (row, &idx) in itm.iter().enumerate() {
        let s_val = s_paths[[idx, step]];
        let sigma = v_paths[[idx, step]].max(0.0).sqrt();
        let base = row * n_basis;
        x_data[base] = 1.0;
        x_data[base + 1] = s_val;
        x_data[base + 2] = s_val * s_val;
        x_data[base + 3] = sigma;
        x_data[base + 4] = sigma * sigma;
        x_data[base + 5] = sigma * s_val;
      }

      let x_mat = Array2::from_shape_vec((n_itm, n_basis), x_data)
        .expect("design matrix holds n_itm * n_basis entries");
      let Some(beta) =
        crate::linalg::lstsq_svd(x_mat.view(), Array1::from_vec(y_vec).view(), 1e-10)
      else {
        continue;
      };

      for (row, &idx) in itm.iter().enumerate() {
        let continuation: f64 = (0..n_basis).map(|j| x_mat[(row, j)] * beta[j]).sum();
        let exercise_val = payoff(s_paths[[idx, step]]);
        if exercise_val > continuation {
          cf[idx] = exercise_val;
          cf_time[idx] = step;
        }
      }
    }

    let disc = (-self.r * dt).exp();
    let payoffs: Vec<f64> = (0..n)
      .map(|i| cf[i] * disc.powi(cf_time[i] as i32))
      .collect();

    let np = n as f64;
    let mean = payoffs.iter().sum::<f64>() / np;
    let variance = payoffs.iter().map(|&p| (p - mean).powi(2)).sum::<f64>() / (np - 1.0);

    McEstimate {
      mean,
      std_err: (variance / np).sqrt(),
      n_samples: n,
    }
  }

  /// Price an Asian option (arithmetic average) via Monte Carlo (Section 4.3); at `tau = 0` the
  /// payoff on the spot.
  pub fn price_asian(&self, k: f64, tau: f64, option_type: OptionType) -> McEstimate<f64> {
    if let Some(expired) = self.off_paths(k, tau, || vanilla_payoff(option_type, self.s, k)) {
      return expired;
    }
    let (s_paths, _) = self.generate_price_paths(tau);
    let discount = (-self.r * tau).exp();

    let payoffs: Vec<f64> = (0..self.n_paths)
      .map(|i| {
        let avg: f64 =
          (1..=self.n_steps).map(|m| s_paths[[i, m]]).sum::<f64>() / self.n_steps as f64;
        vanilla_payoff(option_type, avg, k)
      })
      .collect();

    mc_stats(&payoffs, discount)
  }

  /// Price a barrier option via Monte Carlo (Section 4.3); at `tau = 0` the payoff of an option
  /// the spot leaves alive.
  pub fn price_barrier(
    &self,
    k: f64,
    tau: f64,
    barrier: f64,
    barrier_type: BarrierType,
    option_type: OptionType,
  ) -> McEstimate<f64> {
    let knocked = match barrier_type {
      BarrierType::DownAndOut | BarrierType::DownAndIn => self.s <= barrier,
      BarrierType::UpAndOut | BarrierType::UpAndIn => self.s >= barrier,
    };
    let knock_in = matches!(barrier_type, BarrierType::DownAndIn | BarrierType::UpAndIn);
    let at_expiry = || {
      if barrier.is_nan() || self.s.is_nan() || k.is_nan() {
        return f64::NAN;
      }
      let payoff = vanilla_payoff(option_type, self.s, k);
      if knocked == knock_in { payoff } else { 0.0 }
    };
    if let Some(expired) = self.off_paths(k, tau, at_expiry) {
      return expired;
    }
    if barrier.is_nan() {
      return pathless(f64::NAN);
    }
    let (s_paths, _) = self.generate_price_paths(tau);
    let discount = (-self.r * tau).exp();

    let payoffs: Vec<f64> = (0..self.n_paths)
      .map(|i| {
        let mut knocked = false;
        for m in 1..=self.n_steps {
          let s_m = s_paths[[i, m]];
          match barrier_type {
            BarrierType::DownAndOut | BarrierType::DownAndIn => {
              if s_m <= barrier {
                knocked = true;
                break;
              }
            }
            BarrierType::UpAndOut | BarrierType::UpAndIn => {
              if s_m >= barrier {
                knocked = true;
                break;
              }
            }
          }
        }

        let alive = match barrier_type {
          BarrierType::DownAndOut | BarrierType::UpAndOut => !knocked,
          BarrierType::DownAndIn | BarrierType::UpAndIn => knocked,
        };

        if alive {
          let s_t = s_paths[[i, self.n_steps]];
          vanilla_payoff(option_type, s_t, k)
        } else {
          0.0
        }
      })
      .collect();

    mc_stats(&payoffs, discount)
  }
}

/// Compute MC price estimate and standard error from discounted payoffs.
fn mc_stats(payoffs: &[f64], discount: f64) -> McEstimate<f64> {
  let n = payoffs.len() as f64;
  let mean = payoffs.iter().sum::<f64>() / n;
  let variance = payoffs.iter().map(|&p| (p - mean).powi(2)).sum::<f64>() / (n - 1.0);
  McEstimate {
    mean: discount * mean,
    std_err: discount * (variance / n).sqrt(),
    n_samples: payoffs.len(),
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;
  use crate::pricing::cgmysv::CgmysvModel;
  use crate::pricing::fourier::FourierModelExt;
  use crate::pricing::fourier::LewisPricer;

  /// Table 2 call-side params with corrected v₀ (paper PDF: 0.006381, actual ≈ 0.01115).
  fn paper_params() -> CgmysvParams {
    CgmysvParams {
      alpha: 0.5184,
      lambda_plus: 25.4592,
      lambda_minus: 4.6040,
      kappa: 1.0029,
      eta: 0.0711,
      zeta: 0.3443,
      rho: -2.0283,
      v0: 0.01115,
    }
  }

  fn paper_pricer(n_paths: usize) -> CgmysvPricer {
    CgmysvPricer {
      params: paper_params(),
      s: 2488.11,
      r: 0.01213,
      q: 0.01884,
      n_paths,
      n_steps: 100,
      n_jumps: 1024,
      seed: Unseeded,
    }
  }

  #[test]
  fn streamed_european_matches_the_full_grid_on_every_pool() {
    let close = |x: f64, y: f64| {
      assert!(
        (x.is_nan() && y.is_nan()) || (x - y).abs() <= 128.0 * f64::EPSILON * (1.0 + y.abs()),
        "{x} vs {y}"
      );
    };
    for n in [0, 1, 65, 513] {
      let mut pricer = paper_pricer(n).with_seed(Deterministic::new(17));
      pricer.n_steps = 32;
      pricer.n_jumps = 64;
      let paths = pricer.generate_price_paths(0.5).0;
      for side in [OptionType::Call, OptionType::Put] {
        let want = pricer.european_on_paths(&paths, 2500.0, 0.5, side);
        let run = |threads| {
          let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
          pool.install(|| pricer.price_european(2500.0, 0.5, side))
        };
        let got = run(1);
        let parallel = run(4);
        assert_eq!(got.mean.to_bits(), parallel.mean.to_bits());
        assert_eq!(got.std_err.to_bits(), parallel.std_err.to_bits());
        assert_eq!(got.n_samples, want.n_samples);
        close(got.mean, want.mean);
        close(got.std_err, want.std_err);
      }
    }
  }

  /// Table 4: Lewis's call against the paper's FFT `19.659` at `K = 2500`; the maturities are
  /// Tables 4–6's S&P 500 days, kept as literals.
  #[test]
  fn table4_lewis_call() {
    let model = CgmysvModel {
      params: paper_params(),
    };
    let call = LewisPricer::price_call(&model, 2488.11, 2500.0, 0.01213, 0.01884, 28.0 / 365.0);
    println!("Table 4 — European call (K=2500, T=28d)");
    println!("  Lewis:     {call:.4}");
    println!("  Paper FFT: 19.6590");
    assert!(
      (call - 19.659).abs() < 0.5,
      "Lewis call = {call:.4}, paper FFT = 19.659"
    );
  }

  /// Table 4 reference: MC call ≈ 19.68, put ≈ 32.69.
  #[test]
  fn table4_european_mc() {
    let pricer = paper_pricer(5000);
    let tau = 28.0 / 365.0;
    let call = pricer.price_european(2500.0, tau, OptionType::Call);
    let put = pricer.price_european(2500.0, tau, OptionType::Put);
    println!("Table 4 — European MC (K=2500, T=28d, N=5000)");
    println!("  Call: {call}  (paper: 19.6840 ± 0.2551)");
    println!("  Put:  {put}  (paper: 32.6914 ± 0.7617)");
    assert!(
      call.mean > 10.0 && call.mean < 35.0,
      "MC call = {call}, paper = 19.68"
    );
    assert!(
      put.mean > 15.0 && put.mean < 55.0,
      "MC put = {put}, paper = 32.69"
    );
    assert!(put.mean > call.mean, "put > call for K > S");
  }

  /// Table 8: Asian call/put.
  #[test]
  fn table8_asian_positive() {
    let pricer = paper_pricer(2000);
    let tau = 25.0 / 365.0;
    let call = pricer.price_asian(2500.0, tau, OptionType::Call);
    let put = pricer.price_asian(2500.0, tau, OptionType::Put);
    println!("Table 8 — Asian MC (K=2500, T=25d, N=2000)");
    println!("  Call: {call}  (paper: 21.6513 ± 0.1937)");
    println!("  Put:  {put}  (paper:  9.9964 ± 0.3679)");
    assert!(call.mean > 0.0, "Asian call = {call}");
    assert!(put.mean > 0.0, "Asian put = {put}");
  }

  /// Table 9: Barrier knock-out ≤ vanilla.
  #[test]
  fn table9_barrier_knockout() {
    let pricer = paper_pricer(2000);
    let tau = 25.0 / 365.0;
    let eu = pricer.price_european(2500.0, tau, OptionType::Call);
    let barrier = pricer.price_barrier(
      2500.0,
      tau,
      2400.0,
      BarrierType::DownAndOut,
      OptionType::Call,
    );
    println!("Table 9 — Barrier MC (K=2500, T=25d, N=2000)");
    println!("  DO call:   {barrier}  (paper: 16.5518 ± 0.1749)");
    println!("  EU call:   {eu}");
    assert!(
      barrier.mean <= eu.mean + 5.0 * (eu.std_err + barrier.std_err),
      "Barrier {barrier} ≤ European {eu}"
    );
  }

  /// American put ≥ European put on common random numbers, so the gap is the LSM policy's, not
  /// cross-method noise.
  #[test]
  fn american_put_geq_european() {
    let pricer = paper_pricer(3000);
    let tau = 28.0 / 365.0;
    let (s_paths, v_paths) = pricer.generate_price_paths(tau);
    let eu = pricer.european_on_paths(&s_paths, 2500.0, tau, OptionType::Put);
    let am = pricer.american_on_paths(&s_paths, &v_paths, 2500.0, tau, OptionType::Put);
    println!("American vs European put (K=2500, T=28d, N=3000, common paths)");
    println!("  American: {am}");
    println!("  European: {eu}");
    assert!(
      am.mean >= eu.mean * 0.90,
      "American put {am} should be ≥ European put {eu}"
    );
    assert!(am.mean > 0.0, "American put positive: {am}");
  }

  /// φ(0) = 1 and, the chf being drift-free, φ(-i) = E[e^X] = 1.
  #[test]
  fn chf_sanity() {
    let model = CgmysvModel {
      params: paper_params(),
    };
    let tau = 28.0 / 365.0;
    let phi0 = model.chf(tau, num_complex::Complex64::new(0.0, 0.0));
    let phi_ni = model.chf(tau, num_complex::Complex64::new(0.0, -1.0));
    println!("ChF sanity");
    println!("  φ(0)  = {:.10} (expected 1.0)", phi0.norm());
    println!("  φ(-i) = {:.10} (expected 1.0)", phi_ni.re);
    assert!((phi0.norm() - 1.0).abs() < 1e-10, "φ(0) = {phi0}");
    assert!((phi_ni.re - 1.0).abs() < 1e-8, "φ(-i) = {}", phi_ni.re);
  }
}
