//! Explicit, implicit and Crank–Nicolson finite differences on the Black–Scholes PDE.
//!
//! $$
//! \partial_t V+\tfrac12\sigma^2S^2\partial_{SS}V+(r-q)S\partial_SV-rV=0
//! $$

use ndarray::Array1;
use ndarray::s;

use crate::OptionStyle;
use crate::OptionType;
use crate::pricing::digital::expired;
use crate::pricing::digital::not_positive;
use crate::pricing::digital::vanilla_payoff;
use crate::traits::ModelPricer;
use crate::traits::VanillaEuropeanCall;

/// Time discretization for the option pricing PDE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum FiniteDifferenceMethod {
  /// Advances from known values at the current time level.
  Explicit,
  /// Solves for all spatial nodes at the next time level.
  Implicit,
  /// Averages the spatial operator across adjacent time levels.
  #[default]
  CrankNicolson,
}

/// Black–Scholes PDE solver on a uniform grid, `s_max = 3 max(s, k)` and `dt = tau / t_n`, which
/// each query rebuilds, so nothing a spot or maturity sets is cached.
///
/// ```
/// use stochastic_rs_quant::pricing::finite_difference::FiniteDifferencePricer;
/// use stochastic_rs_quant::traits::ModelPricer;
/// use stochastic_rs_quant::OptionStyle;
/// use stochastic_rs_quant::pricing::finite_difference::FiniteDifferenceMethod;
///
/// let model = FiniteDifferencePricer::new(
///     0.25, 500, 100, OptionStyle::American, FiniteDifferenceMethod::CrankNicolson);
/// let american = model.price_put(100.0, 105.0, 0.05, 0.02, 0.75);
/// let european = FiniteDifferencePricer::new(
///     0.25, 500, 100, OptionStyle::European, FiniteDifferenceMethod::CrankNicolson)
///     .price_put(100.0, 105.0, 0.05, 0.02, 0.75);
/// assert!(american >= european);
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FiniteDifferencePricer {
  sigma: f64,
  t_n: usize,
  s_n: usize,
  /// European or American exercise.
  pub option_style: OptionStyle,
  /// Pricing method
  pub method: FiniteDifferenceMethod,
}

impl FiniteDifferencePricer {
  /// Panics unless `sigma` is finite and `>= 0`, `t_n >= 1` and `s_n >= 2`: the implicit schemes
  /// need an interior spot node beside the two boundaries.
  pub fn new(
    sigma: f64,
    t_n: usize,
    s_n: usize,
    option_style: OptionStyle,
    method: FiniteDifferenceMethod,
  ) -> Self {
    assert!(
      sigma.is_finite() && sigma >= 0.0,
      "sigma must satisfy `sigma.is_finite() && sigma >= 0.0`, got sigma = {sigma:?}"
    );
    assert!(t_n >= 1, "t_n must satisfy `t_n >= 1`, got t_n = {t_n:?}");
    assert!(s_n >= 2, "s_n must satisfy `s_n >= 2`, got s_n = {s_n:?}");
    Self {
      sigma,
      t_n,
      s_n,
      option_style,
      method,
    }
  }

  checked_inputs! {
    |p| Self::new(p.sigma, p.t_n, p.s_n, p.option_style, p.method);
    /// Volatility
    sigma: f64 => with_sigma,
    /// Time steps
    t_n: usize => with_t_n,
    /// Price steps
    s_n: usize => with_s_n,
  }

  /// Solve the PDE for one option direction at one query point: the payoff at `s` itself at
  /// `tau = 0`; NaN past expiry, for a NaN query or, before expiry, a spot or strike not positive.
  pub fn price(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, option_type: OptionType) -> f64 {
    if s.is_nan() || k.is_nan() {
      return f64::NAN;
    }
    if let Some(value) = expired(tau, &[r, q], || vanilla_payoff(option_type, s, k)) {
      return value;
    }
    if r.is_nan() || q.is_nan() || not_positive(&[s, k]) {
      return f64::NAN;
    }
    let solve = FdSolve {
      model: self,
      s,
      k,
      r,
      q,
      tau,
      option_type,
    };
    match self.method {
      FiniteDifferenceMethod::Explicit => solve.explicit(),
      FiniteDifferenceMethod::Implicit | FiniteDifferenceMethod::CrankNicolson => solve.implicit(),
    }
  }
}

impl ModelPricer for FiniteDifferencePricer {
  fn price_call(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 {
    self.price(s, k, r, q, tau, OptionType::Call)
  }

  /// The put by its own PDE solve, not parity, which is wrong at [`OptionStyle::American`] and, at
  /// European, reflects the call's discretisation error (`fd_price_put_overrides_vanilla_parity`).
  fn price_put(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 {
    self.price(s, k, r, q, tau, OptionType::Put)
  }
}

/// A European vanilla call at [`OptionStyle::European`] only, the exercise style being a field.
impl VanillaEuropeanCall for FiniteDifferencePricer {
  /// `Se^{(r−q)τ}` at [`OptionStyle::European`]; NaN at American, whose prices would invert to
  /// finite vols within 0.008 of `sigma` (`american_finite_difference_surface_is_all_nan`).
  fn vanilla_call_forward(&self, s: f64, r: f64, q: f64, tau: f64) -> f64 {
    match self.option_style {
      OptionStyle::European => s * ((r - q) * tau).exp(),
      OptionStyle::American => f64::NAN,
    }
  }
}

/// One PDE solve, the model with its query, so the schemes and their helpers read `self.k` and
/// `self.r` instead of threading six arguments through each.
struct FdSolve<'a> {
  model: &'a FiniteDifferencePricer,
  s: f64,
  k: f64,
  r: f64,
  q: f64,
  tau: f64,
  option_type: OptionType,
}

impl FdSolve<'_> {
  fn explicit(&self) -> f64 {
    let (dt, ds, s_values, time_steps) = self.calculate_grid();
    let s_n = self.model.s_n;
    let mut option_values = Array1::<f64>::zeros(s_n + 1);

    for (i, &s_i) in s_values.iter().enumerate() {
      option_values[i] = self.payoff(s_i);
    }

    let mut new_option_values = Array1::zeros(s_n + 1);
    for step in 0..time_steps {
      let elapsed = (step + 1) as f64 * dt;

      for i in 1..s_n {
        let s_i = s_values[i];

        let delta = (option_values[i + 1] - option_values[i - 1]) / (2.0 * ds);
        let gamma =
          (option_values[i + 1] - 2.0 * option_values[i] + option_values[i - 1]) / (ds.powi(2));

        new_option_values[i] = option_values[i]
          + dt
            * (0.5 * self.model.sigma.powi(2) * s_i.powi(2) * gamma + self.drift() * s_i * delta
              - self.r * option_values[i]);

        if let OptionStyle::American = self.model.option_style {
          let intrinsic_value = self.payoff(s_i);
          new_option_values[i] = new_option_values[i].max(intrinsic_value);
        }
      }

      new_option_values[0] = self.boundary_condition(s_values[0], elapsed);
      new_option_values[s_n] = self.boundary_condition(s_values[s_n], elapsed);

      std::mem::swap(&mut option_values, &mut new_option_values);
    }

    self.interpolate(&s_values, &option_values, self.s)
  }

  fn implicit(&self) -> f64 {
    let (dt, ds, s_values, time_steps) = self.calculate_grid();
    let s_n = self.model.s_n;

    let n = s_n - 1;
    let crank = self.model.method == FiniteDifferenceMethod::CrankNicolson;
    let (side, center) = if crank {
      (0.25 * dt, 0.5 * dt)
    } else {
      (0.5 * dt, dt)
    };
    let mut lower = Array1::zeros(n);
    let mut diagonal = Array1::zeros(n);
    let mut upper = Array1::zeros(n);
    let mut past = crank.then(|| Array1::from_elem(n, [0.0; 3]));
    for j in 0..n {
      let spot = s_values[j + 1];
      let diffusion = self.model.sigma.powi(2) * spot.powi(2) / ds.powi(2);
      let drift = self.drift() * spot / ds;
      lower[j] = -side * (diffusion - drift);
      diagonal[j] = 1.0 + center * (diffusion + self.r);
      upper[j] = -side * (diffusion + drift);
      if let Some(weights) = &mut past {
        weights[j] = [-lower[j], 1.0 - center * (diffusion + self.r), -upper[j]];
      }
    }

    let left = lower[0];
    let right = upper[n - 1];
    let system = Tridiagonal::factor(lower, diagonal, upper);
    let mut rhs = Array1::zeros(n);
    let mut values = s_values.mapv(|s| self.payoff(s));
    for step in 0..time_steps {
      let elapsed = (step + 1) as f64 * dt;
      let low = self.boundary_condition(0.0, elapsed);
      let high = self.boundary_condition(s_values[s_n], elapsed);
      if let Some(weights) = &past {
        for j in 0..n {
          let [a, b, c] = weights[j];
          rhs[j] = a * values[j] + b * values[j + 1] + c * values[j + 2];
        }
      } else {
        rhs.assign(&values.slice(s![1..s_n]));
      }
      rhs[0] -= left * low;
      rhs[n - 1] -= right * high;
      system.solve(&mut rhs);
      if self.model.option_style == OptionStyle::American {
        for j in 0..n {
          rhs[j] = rhs[j].max(self.payoff(s_values[j + 1]));
        }
      }
      values.slice_mut(s![1..s_n]).assign(&rhs);
      values[0] = low;
      values[s_n] = high;
    }
    self.interpolate(&s_values, &values, self.s)
  }

  /// Risk-neutral drift of the underlying, `r - q`.
  fn drift(&self) -> f64 {
    self.r - self.q
  }

  fn calculate_grid(&self) -> (f64, f64, Array1<f64>, usize) {
    let dt = self.tau / self.model.t_n as f64;
    let s_max = self.s.max(self.k) * 3.0;
    let ds = s_max / self.model.s_n as f64;
    let s_values = Array1::linspace(0.0, s_max, self.model.s_n + 1);
    let time_steps = self.model.t_n;
    (dt, ds, s_values, time_steps)
  }

  fn payoff(&self, s: f64) -> f64 {
    match self.option_type {
      OptionType::Call => (s - self.k).max(0.0),
      OptionType::Put => (self.k - s).max(0.0),
    }
  }

  fn boundary_condition(&self, s: f64, elapsed: f64) -> f64 {
    let european = match self.option_type {
      OptionType::Call => {
        if s == 0.0 {
          0.0
        } else {
          (s * (-self.q * elapsed).exp() - self.k * (-self.r * elapsed).exp()).max(0.0)
        }
      }
      OptionType::Put => {
        if s == 0.0 {
          self.k * (-self.r * elapsed).exp()
        } else {
          0.0
        }
      }
    };
    match self.model.option_style {
      OptionStyle::European => european,
      OptionStyle::American => european.max(self.payoff(s)),
    }
  }

  fn interpolate(&self, s_values: &Array1<f64>, option_values: &Array1<f64>, s: f64) -> f64 {
    for i in 0..s_values.len() - 1 {
      if s_values[i] <= s && s <= s_values[i + 1] {
        let weight = (s - s_values[i]) / (s_values[i + 1] - s_values[i]);
        return option_values[i] * (1.0 - weight) + option_values[i + 1] * weight;
      }
    }
    0.0
  }
}

struct Tridiagonal {
  lower: Array1<f64>,
  pivot: Array1<f64>,
  upper: Array1<f64>,
}

impl Tridiagonal {
  // Retain the pivots themselves so each right-hand side uses the original divisions.
  fn factor(lower: Array1<f64>, mut pivot: Array1<f64>, mut upper: Array1<f64>) -> Self {
    upper[0] /= pivot[0];
    for i in 1..pivot.len() {
      pivot[i] -= lower[i] * upper[i - 1];
      upper[i] /= pivot[i];
    }
    Self {
      lower,
      pivot,
      upper,
    }
  }

  fn solve(&self, rhs: &mut Array1<f64>) {
    rhs[0] /= self.pivot[0];
    for i in 1..rhs.len() {
      rhs[i] = (rhs[i] - self.lower[i] * rhs[i - 1]) / self.pivot[i];
    }
    for i in (0..rhs.len() - 1).rev() {
      let correction = self.upper[i] * rhs[i + 1];
      rhs[i] -= correction;
    }
  }
}

#[cfg(test)]
mod tests;
