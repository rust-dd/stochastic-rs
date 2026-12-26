//! Integrated Ornstein–Uhlenbeck loadings and moments shared by short-rate bond models.

/// `B(z, t, t + τ) = (1 − e^{−zτ})/z`.
pub(crate) fn loading(z: f64, tau: f64) -> f64 {
  if z * tau == 0.0 {
    return tau;
  }
  -(-z * tau).exp_m1() / z
}

/// `∫₀¹ s² f(us) f(vs) ds`, `f(x) = (1 − e^{−x})/x`, as QuantLib's `G2::V` evaluates it: the closed
/// form `(1 − f(u) − f(v) + f(u + v))/(uv)` cancels to `O(uv)`, so small arguments take series.
pub(crate) fn variance_kernel(u: f64, v: f64) -> f64 {
  let (u, v) = if u < v { (v, u) } else { (u, v) };
  if u + v <= 2.0 {
    // Σ_{k≥2} (−1)^k P_k/(k + 1)!, P_k = ((u + v)^k − u^k − v^k)/(uv).
    let s = u + v;
    let (mut p, mut u_power, mut v_power) = (2.0, u, v);
    let (mut factorial, mut sign, mut sum) = (6.0, 1.0, 0.0_f64);
    for k in 2..60 {
      let term = sign * p / factorial;
      sum += term;
      if term.abs() < 0.01 * f64::EPSILON * sum.abs() {
        break;
      }
      p = s * p + u_power + v_power;
      u_power *= u;
      v_power *= v;
      factorial *= (k + 2) as f64;
      sign = -sign;
    }
    return sum;
  }
  let f = |x: f64| -(-x).exp_m1() / x;
  if v >= 0.5 {
    return (1.0 - f(u) - f(v) + f(u + v)) / (u * v);
  }
  if v == 0.0 {
    return (0.5 - mean_kernel(u, 0.0)) / u;
  }
  // `1 − f(v) = v·ω(v)`, `ω(v) = Σ_{k≥0} (−v)^k/(k + 2)!`.
  let (mut omega, mut term) = (0.0_f64, 0.5);
  for k in 2..40 {
    omega += term;
    term *= -v / (k + 1) as f64;
    if term.abs() < 0.01 * f64::EPSILON * omega.abs() {
      break;
    }
  }
  let difference = (u * (-u).exp() * (-v).exp_m1() - v * (-u).exp_m1()) / (u * (u + v));
  (v * omega - difference) / (u * v)
}

/// `(f(u) − f(u + v))/v = ∫₀¹ e^{−us} s f(vs) ds`, `f(x) = (1 − e^{−x})/x`: the `ρ` term of the
/// forward means, whose closed form cancels to `O(u + v)`, so `u + v ≤ 2` takes its series.
pub(crate) fn mean_kernel(u: f64, v: f64) -> f64 {
  let s = u + v;
  if s <= 2.0 {
    // Σ_{k≥1} (−1)^{k+1} Q_k/(k + 1)!, Q_k = ((u + v)^k − u^k)/v.
    let (mut q, mut u_power) = (1.0, u);
    let (mut factorial, mut sign, mut sum) = (2.0, 1.0, 0.0_f64);
    for k in 1..60 {
      let term = sign * q / factorial;
      sum += term;
      if term.abs() < 0.01 * f64::EPSILON * sum.abs() {
        break;
      }
      q = s * q + u_power;
      u_power *= u;
      factorial *= (k + 2) as f64;
      sign = -sign;
    }
    return sum;
  }
  if v == 0.0 {
    return (1.0 - (1.0 + u) * (-u).exp()) / (u * u);
  }
  if u == 0.0 {
    return (1.0 - loading(v, 1.0)) / v;
  }
  (u * (-u).exp() * (-v).exp_m1() - v * (-u).exp_m1()) / (u * v * s)
}

/// τ − B, including the small-speed limit where subtraction loses the drift contribution.
pub(super) fn integrated_drift(speed: f64, tau: f64, b: f64) -> f64 {
  let x = speed * tau;
  if x.abs() < 0.125 {
    tau * (x * mean_kernel(0.0, x))
  } else {
    tau - b
  }
}
