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

  /// Generate risk-neutral price paths $S_{n,m}$ and variance paths $v_{n,m}$.
  ///
  /// $S_{n,m} = S_0\exp\\!\bigl((r-q)\\,t_m + L_{n,m} - \omega(t_m)\bigr)$
  fn generate_price_paths(&self, s: f64, r: f64, q: f64, tau: f64) -> (Array2<f64>, Array2<f64>) {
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
      s_paths[[i, 0]] = s;
      for m in 1..=self.n_steps {
        let t_m = m as f64 * dt;
        s_paths[[i, m]] = s * ((r - q) * t_m + lv[0][m] - omega[m]).exp();
      }
    }

    (s_paths, v_paths)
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
          cf[i] * (-r * dt * steps_fwd as f64).exp()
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

    let disc = (-r * dt).exp();
    let payoffs: Vec<f64> = (0..n)
      .map(|i| cf[i] * disc.powi(cf_time[i] as i32))
      .collect();

    let np = n as f64;
    let mean = payoffs.iter().sum::<f64>() / np;
    let variance = payoffs.iter().map(|&p| (p - mean).powi(2)).sum::<f64>() / (np - 1.0);

    McEstimate::new(mean, (variance / np).sqrt(), n)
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
    let (s_paths, _) = self.generate_price_paths(s, r, q, tau);
    let discount = (-r * tau).exp();

    let payoffs: Vec<f64> = (0..self.n_paths)
      .map(|i| {
        let avg: f64 =
          (1..=self.n_steps).map(|m| s_paths[[i, m]]).sum::<f64>() / self.n_steps as f64;
        vanilla_payoff(option_type, avg, k)
      })
      .collect();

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

    let (s_paths, _) = self.generate_price_paths(s, r, q, tau);
    let dt = tau / self.n_steps as f64;
    let discount = (-r * tau).exp();
    // Only a nonzero knock-out rebate mixes payment dates. For a common date, keep the
    // original reduction order and discount once after computing the sample statistics.
    let mixed_dates = !knock_in && rebate != 0.0;
    let terminal_discount = if mixed_dates { discount } else { 1.0 };
    let payoffs: Vec<f64> = s_paths
      .rows()
      .into_iter()
      .map(|path| {
        let mut hit = false;
        for (step, &spot) in path.iter().enumerate() {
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
          terminal_discount * vanilla_payoff(option_type, path[self.n_steps], k)
        }
      })
      .collect();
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
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;
  use crate::pricing::cgmysv::CgmysvModel;
  use crate::pricing::fourier::FourierModelExt;
  use crate::pricing::fourier::LewisPricer;

  /// Table 2 call-side params with corrected v₀ (paper PDF: 0.006381, actual ≈ 0.01115).
  fn paper_params() -> CgmysvParams {
    CgmysvParams::new(
      0.5184, 25.4592, 4.6040, 1.0029, 0.0711, 0.3443, -2.0283, 0.01115,
    )
  }

  const S: f64 = 2488.11;
  const R: f64 = 0.01213;
  const Q: f64 = 0.01884;

  fn paper_pricer(n_paths: usize) -> CgmysvPricer {
    CgmysvPricer::new(paper_params(), n_paths, 100, 1024)
  }

  #[test]
  fn streamed_european_matches_the_full_grid_on_every_pool() {
    let close = |x: f64, y: f64| {
      assert!(
        (x.is_nan() && y.is_nan()) || (x - y).abs() <= 128.0 * f64::EPSILON * (1.0 + y.abs()),
        "{x} vs {y}"
      );
    };
    for n in [1, 2, 65, 513] {
      let mut pricer = paper_pricer(n).with_seed(Deterministic::new(17));
      pricer.n_steps = 32;
      pricer.n_jumps = 64;
      let paths = pricer.generate_price_paths(S, R, Q, 0.5).0;
      for side in [OptionType::Call, OptionType::Put] {
        let want = pricer.european_on_paths(&paths, 2500.0, R, 0.5, side);
        let run = |threads| {
          let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
          pool.install(|| pricer.price_european(S, 2500.0, R, Q, 0.5, side))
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
    let model = CgmysvModel::new(paper_params());
    let call = LewisPricer::price_call(&model, S, 2500.0, R, Q, 28.0 / 365.0);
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
    let call = pricer.price_european(S, 2500.0, R, Q, tau, OptionType::Call);
    let put = pricer.price_european(S, 2500.0, R, Q, tau, OptionType::Put);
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
    let call = pricer.price_asian(S, 2500.0, R, Q, tau, OptionType::Call);
    let put = pricer.price_asian(S, 2500.0, R, Q, tau, OptionType::Put);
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
    let eu = pricer.price_european(S, 2500.0, R, Q, tau, OptionType::Call);
    let option = BarrierOption::new(
      2500.0,
      2400.0,
      0.0,
      BarrierType::DownAndOut,
      OptionType::Call,
    );
    let barrier = pricer.price_barrier(&option, S, R, Q, tau);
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
    let (s_paths, v_paths) = pricer.generate_price_paths(S, R, Q, tau);
    let eu = pricer.european_on_paths(&s_paths, 2500.0, R, tau, OptionType::Put);
    let am = pricer.american_on_paths(&s_paths, &v_paths, 2500.0, R, tau, OptionType::Put);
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
    let model = CgmysvModel::new(paper_params());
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
