//! The particle MLE's first-order reading: whether a step of the simplex's first size along a
//! coordinate gains more than the first-order check's bar on filter streams the search did not use.
//!
//! $$
//! g_{d,s}=\hat\ell_s(\hat\theta+d)-\hat\ell_s(\hat\theta),\qquad
//! t_d=\frac{\bar g_d}{\operatorname{sd}(g_d)/\sqrt S}>t_{S-1}\bigl(1-\tfrac{\alpha}{6}\bigr)
//! $$
//!
//! Reference: Student (1908), Biometrika 6(1), 1-25, DOI: 10.1093/biomet/6.1.1
//! Reference: Dunn (1961), JASA 56(293), 52-64, DOI: 10.1080/01621459.1961.10482090

/// Streams a reading pairs its two points on.
pub(super) const STREAMS: u64 = 32;

/// `t₃₁(1 − 1/600)`: one-sided 1 % over the six signed steps by Bonferroni.
const CRITICAL: f64 = 3.180_018_102_033;

/// The mean and the deviation over the streams of a signed step's gain.
pub(super) struct Gain {
  pub(super) mean: f64,
  pub(super) deviation: f64,
}

impl Gain {
  /// Whether the mean gain clears `bar`, the sum's own rounding at the least, and is above its
  /// standard error by the critical value.
  pub(super) fn ascends(&self, bar: f64) -> bool {
    self.mean > bar && self.mean * (STREAMS as f64).sqrt() > CRITICAL * self.deviation
  }
}

/// The streams of a reading: fixed by the fit's `seed`, none of them the fit's own.
fn stream(seed: u64, k: u64) -> u64 {
  seed.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The gain of each signed `step` along a coordinate from `at`, `cost(stream, point)` being
/// `no_value` where it has none: a step without a value is left out, `None` if `at` has none.
pub(super) fn gains(
  cost: &dyn Fn(u64, &[f64]) -> f64,
  at: &[f64],
  step: f64,
  seed: u64,
  no_value: f64,
) -> Option<Vec<Gain>> {
  let on = |point: &[f64]| {
    let costs = (1..=STREAMS).map(|k| cost(stream(seed, k), point));
    let costs = costs.collect::<Vec<_>>();
    costs.iter().all(|c| *c < no_value).then_some(costs)
  };
  let here = on(at)?;
  let signed = (0..at.len()).flat_map(|axis| [(axis, step), (axis, -step)]);
  let gain = |(axis, by): (usize, f64)| {
    let mut beside = at.to_vec();
    beside[axis] += by;
    let there = on(&beside)?;
    let gains = here.iter().zip(&there).map(|(here, there)| here - there);
    let gains = gains.collect::<Vec<_>>();
    let mean = gains.iter().sum::<f64>() / STREAMS as f64;
    let squares = gains.iter().map(|g| (g - mean).powi(2)).sum::<f64>();
    Some(Gain {
      mean,
      deviation: (squares / (STREAMS - 1) as f64).sqrt(),
    })
  };
  Some(signed.filter_map(gain).collect())
}

/// Whether no signed step gains above `bar` at the level; a point without a value is not read
/// stationary.
pub(super) fn stationary(
  cost: &dyn Fn(u64, &[f64]) -> f64,
  at: &[f64],
  step: f64,
  seed: u64,
  no_value: f64,
  bar: f64,
) -> bool {
  let steps = gains(cost, at, step, seed, no_value);
  steps.is_some_and(|steps| !steps.iter().any(|step| step.ascends(bar)))
}
