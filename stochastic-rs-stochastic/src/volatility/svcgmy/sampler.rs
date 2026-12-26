//! Kim's Algorithm 1 on the host: the exact CIR step, the `J` series terms in their cells, and
//! per step the normal that stands in for the terms past `Γ_J` at that step's variance.

use ndarray::Array1;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::exp::SimdExp;
use stochastic_rs_distributions::non_central_chi_squared::SimdNonCentralChiSquared;
use stochastic_rs_distributions::normal::SimdNormal;
use stochastic_rs_distributions::uniform::SimdUniform;

use super::clock_constant;
use super::remainder::StepRemainder;
use crate::params::Horizon;
use crate::process::poisson::Poisson;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// Reusable [`Svcgmy`](super::Svcgmy) sampling state: the parameters, the folded constants and
/// the seed source. The five draw sources are rebuilt per fill, in a pinned order.
#[doc(hidden)]
#[derive(Debug)]
pub struct SvcgmySampler<T: FloatExt, S: SeedExt> {
  pub(super) lambda_plus: T,
  pub(super) lambda_minus: T,
  pub(super) alpha: T,
  pub(super) kappa: T,
  pub(super) eta: T,
  pub(super) zeta: T,
  pub(super) rho: T,
  pub(super) n: usize,
  pub(super) j: usize,
  pub(super) x0: T,
  pub(super) v0: T,
  pub(super) t: Option<T>,
  pub(super) c_norm: T,
  pub(super) remainder: StepRemainder,
  pub(super) seed: S,
}

impl<T: FloatExt, S: SeedExt> SvcgmySampler<T, S> {
  fn fill_paths(&mut self, x: &mut [T], v: &mut [T]) {
    if self.n == 0 {
      return;
    }
    let t_max = self.t.unwrap_or(T::one());
    let dt = t_max / T::from_usize_(self.n - 1);

    let mut y = Array1::<T>::zeros(self.n);

    x[0] = self.x0;
    v[0] = self.v0;
    // y = L - rho * v  =>  L = y + rho * v
    y[0] = x[0] - self.rho * v[0];

    let f2 = T::from_usize_(2);
    let c_norm = self.c_norm;

    let exp_kdt = (-self.kappa * dt).exp();
    let c = clock_constant(self.kappa, self.zeta, dt);
    let df = T::from_usize_(4) * self.kappa * self.eta / self.zeta.powi(2);

    let mut nchi2 = SimdNonCentralChiSquared::<T>::new(df).seeded(&self.seed);
    for i in 1..self.n {
      let ncp = f2 * c * v[i - 1] * exp_kdt;
      v[i] = nchi2.sample_ncp(ncp) / (f2 * c);
    }

    let n_terms = self.j;
    let size = n_terms + 1; // index 0 is reserved (Γ0=0)

    let mut uniform = SimdUniform::<T>::new(T::zero(), T::one()).seeded(&self.seed);
    let mut exp = SimdExp::<T>::new(T::one()).seeded(&self.seed);

    let mut u = Array1::<T>::zeros(size);
    uniform.fill_slice(u.as_slice_mut().unwrap());
    let e = Array1::from_shape_fn(size, |_| exp.sample());
    let mut tau_raw = Array1::<T>::zeros(size);
    uniform.fill_slice(tau_raw.as_slice_mut().unwrap());
    let tau = tau_raw * t_max;

    // Γ_0=0, Γ_j = Γ_{j-1} + E'_j, from the Poisson generator's arrival times. The seed is
    // derived so that Γ_j is reproducible and differs path to path; it is this chunk's own basis.
    let arrivals = Poisson::new(T::one(), Horizon::Events(n_terms), self.seed.derive()).sample();
    let last_arrival = arrivals[n_terms].to_f64().unwrap();
    let mut normal = SimdNormal::<T>::new(T::zero(), dt.sqrt()).seeded(&self.seed);

    // c(τ_j) = C * v_{k-1} where (k-1)dt < τ_j <= k dt
    let mut c_tau = Array1::<T>::zeros(size);
    for j in 1..size {
      let tau_j = tau[j];
      let k = ((tau_j / dt).ceil()).min(T::from_usize_(self.n - 1));
      let v_km1 = if k == T::zero() {
        v[0]
      } else {
        v[k.to_usize().unwrap() - 1]
      };
      c_tau[j] = c_norm * v_km1;
    }

    for i in 1..self.n {
      let mut jump_component = T::zero();

      let t_1 = T::from_usize_(i - 1) * dt;
      let t = T::from_usize_(i) * dt;

      for j in 1..=n_terms {
        if tau[j] > t_1 && tau[j] <= t {
          let v_j = if uniform.sample() < T::from_f64_fast(0.5) {
            self.lambda_plus
          } else {
            -self.lambda_minus
          };

          // min term: ((α Γ_j)/(2 c(τ_j) T))^{-1/α}  ∧  E_j U_j^{1/α} / |V_j|
          let num = self.alpha * arrivals[j];
          let den = f2 * c_tau[j] * t_max;
          let term1 = (num / den).powf(-T::one() / self.alpha);

          let term2 = e[j] * u[j].powf(T::one() / self.alpha) / v_j.abs();
          let min_term = term1.min(term2);

          jump_component += min_term * (v_j / v_j.abs());
        }
      }

      // Kim's `b_m` and the terms past `Γ_J`, at this step's scale `C v`.
      let (drift, variance) = self
        .remainder
        .rates(v[i - 1].to_f64().unwrap(), last_arrival);
      let (drift, spread) = (T::from_f64_fast(drift), T::from_f64_fast(variance.sqrt()));

      y[i] = y[i - 1] + jump_component + drift * dt + spread * normal.sample();
    }

    // L̂ = Y + ρ v (Kim 2021, eq. (9))
    for i in 1..self.n {
      x[i] = y[i] + self.rho * v[i];
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for SvcgmySampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for SvcgmySampler<T, S> {
  type Output = [Array1<T>; 2];

  fn sample_into(&mut self, out: &mut [Array1<T>; 2]) {
    let [x, v] = out;
    self.fill_paths(
      x.as_slice_mut().expect("Svcgmy output must be contiguous"),
      v.as_slice_mut().expect("Svcgmy output must be contiguous"),
    );
  }

  fn sample(&mut self) -> [Array1<T>; 2] {
    let mut x = Array1::<T>::zeros(self.n);
    let mut v = Array1::<T>::zeros(self.n);
    self.fill_paths(
      x.as_slice_mut().expect("contiguous"),
      v.as_slice_mut().expect("contiguous"),
    );
    [x, v]
  }
}
