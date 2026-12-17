//! Compile-time variance-discretisation schemes for [`Heston`](super::Heston): [`Euler`], under
//! the model's `VarianceBoundary`, and [`AndersenQe`], Andersen 2008's Quadratic-Exponential.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::normal::SimdNormal;

use super::Heston;
use super::HestonSampler;
use crate::device::Cpu;
use crate::traits::FloatExt;
use crate::traits::process::TerminalBatch;
use crate::traits::process::TerminalSampler;
use crate::traits::process::batched_terminals;
use crate::traits::process::gather_steps;
use crate::traits::process::terminal_chunks;
use crate::traits::process::terminal_estimate;
use crate::traits::process::terminal_tail;
use crate::volatility::HestonPow;

mod sealed {
  use super::*;

  #[diagnostic::on_unimplemented(
    message = "`{Self}` cannot implement the sealed trait `HestonScheme`",
    note = "the variance schemes are `Euler` and `AndersenQe`"
  )]
  pub trait Sealed {
    fn fill_paths<T: FloatExt, S: SeedExt, B>(
      model: &Heston<T, Self, S, B>,
      seed: &S,
      out: &mut [Array1<T>; 2],
    ) where
      Self: HestonScheme + Sized;
  }
}

impl HestonScheme for Euler {}

impl HestonScheme for AndersenQe {}

/// Compile-time selector of the variance discretisation [`Heston`](super::Heston) runs: a
/// zero-sized marker per scheme, monomorphised on its own; sealed to [`Euler`] and [`AndersenQe`].
pub trait HestonScheme: sealed::Sealed + Send + Sync + 'static {
  /// `[stock path, variance path]` under this scheme, drawing from `seed`: the basis the calling
  /// [`HestonSampler`](super::HestonSampler) owns, never `model.seed`, so chunks do not race on it.
  fn simulate<T: FloatExt, S: SeedExt, B>(model: &Heston<T, Self, S, B>, seed: &S) -> [Array1<T>; 2]
  where
    Self: Sized,
  {
    let mut out = std::array::from_fn(|_| Array1::zeros(model.n));
    Self::fill_paths(model, seed, &mut out);
    out
  }
}

/// Euler–Maruyama, the default scheme: the model's `boundary` picks full truncation, absorption
/// or reflection for a variance that leaves the half-line.
#[derive(Debug, Clone, Copy)]
#[expect(clippy::exhaustive_structs, reason = "public unit marker")]
pub struct Euler;

/// Andersen's Quadratic-Exponential scheme, for the square-root variance only: lower bias than
/// Euler at large vol-of-vol or a violated Feller condition, at about the same cost per step.
/// Reference: Andersen (2008), 11(3), 1-42, §3.2 (QE), §4.2 eq. 33, DOI 10.21314/JCF.2008.189
#[derive(Debug, Clone, Copy)]
#[expect(clippy::exhaustive_structs, reason = "public unit marker")]
pub struct AndersenQe;

fn variance_exponent<T: FloatExt>(pow: HestonPow) -> T {
  match pow {
    HestonPow::Sqrt => T::from_f64_fast(0.5),
    HestonPow::ThreeHalves => T::from_f64_fast(1.5),
  }
}

impl sealed::Sealed for Euler {
  fn fill_paths<T: FloatExt, S: SeedExt, B>(
    model: &Heston<T, Euler, S, B>,
    seed: &S,
    [s, v]: &mut [Array1<T>; 2],
  ) {
    let dt = model.cgns.dt();
    let s = s.as_slice_mut().expect("contiguous spot");
    let v = v.as_slice_mut().expect("contiguous variance");
    // Each increment is consumed before its slot receives the state at the next time point.
    model.cgns.fill_increments(seed, &mut s[1..], &mut v[1..]);

    s[0] = model.s0;
    v[0] = model.v0.max(T::zero());

    let mut carried = v[0];
    for i in 1..model.n {
      let v_prev = model.boundary.observed(carried);
      s[i] = s[i - 1] + model.mu * s[i - 1] * dt + s[i - 1] * v_prev.sqrt() * s[i];

      carried = match model.pow {
        HestonPow::Sqrt => {
          model
            .boundary
            .square_root_step(carried, model.kappa, model.theta, model.sigma, dt, v[i])
        }
        HestonPow::ThreeHalves => {
          let dv = model.kappa * (model.theta - v_prev) * dt
            + model.sigma * v_prev.powf(T::from_f64_fast(1.5)) * v[i];
          model.boundary.carried(carried + dv)
        }
      };
      v[i] = model.boundary.observed(carried);
    }
  }
}

/// The step keeps the variance non-negative by construction, so it does not read `boundary`.
impl sealed::Sealed for AndersenQe {
  /// Andersen (2008) QE step: `V = a(b+Z_V)²` (eq. 23/27/28) when `ψ ≤ ψ_c`, else `V = Ψ⁻¹(U)`
  /// (eq. 24-26/29/30), then the asset (eq. 33); the `K` constants carry the correlation.
  fn fill_paths<T: FloatExt, S: SeedExt, B>(
    model: &Heston<T, AndersenQe, S, B>,
    seed: &S,
    [s, v]: &mut [Array1<T>; 2],
  ) {
    s[0] = model.s0;
    v[0] = model.v0.max(T::zero());
    qe_from_seed(model, seed, |i, log_s, variance| {
      s[i] = log_s.exp();
      v[i] = variance;
    });
  }
}

fn qe_from_seed<T: FloatExt, S: SeedExt, B>(
  model: &Heston<T, AndersenQe, S, B>,
  seed: &S,
  observe: impl FnMut(usize, T, T),
) -> T {
  model.assert_qe_parameters();
  let mut normal = SimdNormal::<T>::new(T::zero(), T::one()).seeded(seed);
  let mut urng = seed.derive().rng();
  qe_log_path(
    model,
    || normal.sample(),
    || T::sample_uniform_simd(&mut urng),
    observe,
  )
}

pub(super) fn qe_log_path<T: FloatExt, S: SeedExt, B>(
  model: &Heston<T, AndersenQe, S, B>,
  mut normal: impl FnMut() -> T,
  mut uniform: impl FnMut() -> T,
  mut observe: impl FnMut(usize, T, T),
) -> T {
  let n = model.n;
  let dt = model.t.unwrap_or(T::one()) / T::from_usize_(n - 1);

  let kappa = model.kappa;
  let theta = model.theta;
  let eps = model.sigma; // vol-of-vol ε
  let rho = model.rho;
  let mu = model.mu;

  let one = T::one();
  let two = T::from_f64_fast(2.0);
  let half = T::from_f64_fast(0.5);
  let psi_c = T::from_f64_fast(1.5);

  // Time-independent constants, hoisted out of the path loop (Andersen §3 fn. 5). The central
  // discretisation of ∫V du uses γ₁ = γ₂ = ½ (eq. 33), so K₃ = K₄ = ½Δ(1−ρ²).
  let e_kd = (-kappa * dt).exp(); // e^{−κΔ}
  let krho_eps = kappa * rho / eps;
  let k0 = -rho * kappa * theta * dt / eps;
  let k1 = half * dt * (krho_eps - half) - rho / eps;
  let k2 = half * dt * (krho_eps - half) + rho / eps;
  let k34 = half * dt * (one - rho * rho);

  let s0 = model.s0;
  let v0 = model.v0.max(T::zero());

  let mut log_s = s0.ln();
  let mut v_prev = v0;
  for i in 1..n {
    // Conditional moments of V_i given V_{i−1} (eq. 17, 18).
    let m = theta + (v_prev - theta) * e_kd;
    let s2 = v_prev * eps * eps * e_kd / kappa * (one - e_kd)
      + theta * eps * eps / (two * kappa) * (one - e_kd) * (one - e_kd);
    let psi = if m == T::zero() {
      T::zero()
    } else {
      s2 / (m * m)
    };

    let v_next = if psi == T::zero() {
      // At the absorbing state the exponential branch consumes a uniform. A deterministic
      // positive variance instead uses the quadratic branch's normal.
      if m == T::zero() {
        uniform();
      } else {
        normal();
      }
      m
    } else if psi <= psi_c {
      // Quadratic branch (eq. 27, 28, 23).
      let inv = two / psi; // 2ψ⁻¹
      let b2 = inv - one + (inv * (inv - one)).sqrt();
      let a = m / (one + b2);
      let b = b2.sqrt();
      let zv = normal();
      a * (b + zv) * (b + zv)
    } else {
      // Exponential branch (eq. 29, 30, 25): mass p at 0 + exponential tail.
      let p = (psi - one) / (psi + one);
      let beta = (one - p) / m; // = 2 / (m(ψ+1))
      let u = uniform();
      if u <= p {
        T::zero()
      } else {
        ((one - p) / (one - u)).ln() / beta
      }
    };

    // Asset (eq. 33). The real drift μΔ is added on top of the QE
    // correlation/Itô constants; Z is independent of V_next.
    let z = normal();
    let vol = (k34 * (v_prev + v_next)).max(T::zero()).sqrt();
    log_s = log_s + mu * dt + k0 + k1 * v_prev + k2 * v_next + vol * z;

    observe(i, log_s, v_next);
    v_prev = v_next;
  }
  log_s
}

impl<T: FloatExt, S: SeedExt> Heston<T, AndersenQe, S> {
  /// Terminal QE spots in `sample_map` order. Branch-dependent draws stay local to each path.
  pub fn sample_terminal_spot(&self, m: usize) -> Array1<T> {
    terminal_chunks(self, m)
  }

  /// Mean and standard error of a payoff on the terminal QE spot.
  pub fn estimate_terminal_spot(
    &self,
    m: usize,
    payoff: impl Fn(T) -> T + Sync,
  ) -> crate::mc::McEstimate<T> {
    terminal_estimate(self, m, payoff)
  }
}

impl<T: FloatExt, S: SeedExt> TerminalSampler<T> for HestonSampler<'_, T, AndersenQe, S, Cpu> {
  fn visit_terminals(&mut self, len: usize, mut emit: impl FnMut(T)) {
    for _ in 0..len {
      let log_s = qe_from_seed(self.model, &self.seed, |_, _, _| {});
      emit(log_s.exp());
    }
  }
}

impl<T: FloatExt, S: SeedExt> Heston<T, Euler, S> {
  /// Terminal Euler spot prices of `m` paths in `sample_map` order. Variance stays internal.
  pub fn sample_terminal_spot(&self, m: usize) -> Array1<T> {
    batched_terminals(self, m, |path| path[0][self.n - 1])
  }

  /// Mean and standard error of a payoff on the terminal Euler spot.
  pub fn estimate_terminal_spot(
    &self,
    m: usize,
    payoff: impl Fn(T) -> T + Sync,
  ) -> crate::mc::McEstimate<T> {
    terminal_estimate(self, m, payoff)
  }
}

impl<T: FloatExt, S: SeedExt> TerminalSampler<T> for HestonSampler<'_, T, Euler, S, Cpu> {
  fn visit_terminals(&mut self, len: usize, mut emit: impl FnMut(T)) {
    let model = self.model;
    let batch = TerminalBatch::new(len);
    if batch.groups > 0 {
      let steps = model.n - 1;
      let mut spot = batch.draws(steps);
      let mut variance = batch.draws(steps);
      let ds = spot.as_slice_mut().unwrap();
      let dv = variance.as_slice_mut().unwrap();
      let dt = T::splat(model.cgns.dt());
      let mu = T::splat(model.mu);
      let kappa = T::splat(model.kappa);
      let theta = T::splat(model.theta);
      let sigma = T::splat(model.sigma);
      let exponent = variance_exponent::<T>(model.pow);
      for _ in 0..batch.groups {
        for (a, b) in ds.chunks_exact_mut(steps).zip(dv.chunks_exact_mut(steps)) {
          model.cgns.fill_increments(&self.seed, a, b);
        }
        let mut s = T::splat(model.s0);
        let mut carried = T::splat(model.v0.max(T::zero()));
        for (zs, zv) in gather_steps::<T>(ds, steps).zip(gather_steps::<T>(dv, steps)) {
          let v = model.boundary.observed_simd::<T>(carried);
          let vol = T::simd_sqrt(v);
          s = s + mu * s * dt + s * vol * zs;
          // Scalar Euler uses powf for the variance. Its rounding can differ from sqrt.
          let diffusion = T::simd_from_array(T::simd_to_array(v).map(|x| x.powf(exponent)));
          let change = kappa * (theta - v) * dt + sigma * diffusion * zv;
          carried = model.boundary.carried_simd::<T>(carried + change);
        }
        T::simd_to_array(s).into_iter().for_each(&mut emit);
      }
    }
    terminal_tail(self, batch.tail, emit, |path| path[0][model.n - 1]);
  }
}
