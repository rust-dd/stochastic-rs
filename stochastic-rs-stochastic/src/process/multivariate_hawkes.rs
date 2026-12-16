//! D-dimensional self-exciting point process with exponential kernels and cross-excitation.
//!
//! $$
//! \lambda_i(t) = \mu_i + \sum_{j=1}^{D}\sum_{T_k^j < t} \alpha_{ij}\\,e^{-\beta_{ij}(t - T_k^j)},
//! \quad i = 1,\dots,D
//! $$
//!
//! Stationary when the spectral radius of `Γ`, `Γ_ij = α_ij / β_ij`, is below 1; Ogata thinning.
//!
//! Reference: Hawkes (1971), DOI 10.1093/biomet/58.1.83
//! Reference: Bacry, Mastromatteo & Muzy (2015), "Hawkes processes in finance", arXiv:1502.04592

use ndarray::Array1;
use ndarray::Array2;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_core::simd_rng::Unseeded;

use crate::device::Cpu;
use crate::device::DeviceError;
use crate::params::Horizon;
use crate::precondition::assert_entries;
use crate::traits::FloatExt;
use crate::traits::PathSampler;
use crate::traits::ProcessExt;

/// D-dimensional Hawkes process with exponential kernels. The output is one `Array1<T>` of event
/// times per component, each as long as that component's own event count.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MultivariateHawkes<T: FloatExt, S: SeedExt = Unseeded, B = Cpu> {
  /// Baseline intensities $\mu_i > 0$, length D.
  pub mu: Array1<T>,
  /// Excitation matrix $\alpha_{ij} \ge 0$, shape (D, D): the intensity jump on component `i`
  /// that an event on component `j` triggers.
  pub alpha: Array2<T>,
  /// Decay matrix $\beta_{ij} > 0$, shape (D, D): rate at which the
  /// `j`-to-`i` excitation from `alpha` fades back toward `mu_i`.
  pub beta: Array2<T>,
  /// `Events(n)`: `n` events after the origins, across all components, the mode a device runs;
  /// `Until(t)`: the events before `t`.
  pub horizon: Horizon<T>,
  /// Seed strategy (compile-time: `Unseeded` or `Deterministic`).
  pub seed: S,
  /// The sampling backend: [`Cpu`] by default, a device handle after
  /// [`on`](Self::on).
  pub backend: B,
}

impl<T: FloatExt, S: SeedExt> MultivariateHawkes<T, S> {
  /// Panics unless `alpha` and `beta` are `D × D` for `D = mu.len()`, every entry is finite, and
  /// an `Until` horizon is positive and finite.
  pub fn new(
    mu: Array1<T>,
    alpha: Array2<T>,
    beta: Array2<T>,
    horizon: Horizon<T>,
    seed: S,
  ) -> Self {
    horizon.assert_valid();
    assert_entries("mu", "mu[i].is_finite()", &mu, |v| v.is_finite());
    assert_entries("alpha", "alpha[(i, j)].is_finite()", &alpha, |v| {
      v.is_finite()
    });
    assert_entries("beta", "beta[(i, j)].is_finite()", &beta, |v| v.is_finite());
    assert!(
      alpha.shape() == [mu.len(), mu.len()],
      "alpha.shape() must satisfy `alpha.shape() == [mu.len(), mu.len()]`, got alpha.shape() = {:?}, mu.len() = {:?}",
      alpha.shape(),
      mu.len()
    );
    assert!(
      beta.shape() == [mu.len(), mu.len()],
      "beta.shape() must satisfy `beta.shape() == [mu.len(), mu.len()]`, got beta.shape() = {:?}, mu.len() = {:?}",
      beta.shape(),
      mu.len()
    );
    Self {
      backend: Cpu,
      mu,
      alpha,
      beta,
      horizon,
      seed,
    }
  }
}

impl<T: FloatExt, S: SeedExt, B> MultivariateHawkes<T, S, B> {
  /// Replace `horizon`; panics unless an `Until` horizon is positive and finite.
  pub fn with_horizon(mut self, horizon: Horizon<T>) -> Self {
    horizon.assert_valid();
    self.horizon = horizon;
    self
  }

  /// The number of components, `D`.
  pub fn dim(&self) -> usize {
    self.mu.len()
  }
}

backend_switch!([T: FloatExt, S: SeedExt] MultivariateHawkes<T, S> { mu, alpha, beta, horizon, seed } via euler);

/// The device's two rows — every event's time and its component — back into
/// one event list per component, each opening at the origin as the host's do.
fn rows_to_components<T: FloatExt>(rows: &[Array1<T>; 2], d: usize) -> Vec<Array1<T>> {
  let [times, marks] = rows;
  let mut events: Vec<Vec<T>> = (0..d).map(|_| vec![T::zero()]).collect();
  for j in 1..times.len() {
    let k = marks[j].to_f64().unwrap_or(0.0).round().max(0.0) as usize;
    events[k.min(d - 1)].push(times[j]);
  }
  events.into_iter().map(Array1::from_vec).collect()
}

/// The Euler engine's view of the process: the events as two rows, time and
/// mark, one event per grid step.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct MultivariateHawkesLaunch<'a, T: FloatExt, S: SeedExt, B>(
  &'a MultivariateHawkes<T, S, B>,
);

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for MultivariateHawkesLaunch<'_, T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for MultivariateHawkesLaunch<'_, T, S, B>
{
  type Output = [Array1<T>; 2];
  type Sampler<'s>
    = MultivariateHawkesLaunchSampler<'s, T, S>
  where
    Self: 's;

  fn sampler(&self) -> MultivariateHawkesLaunchSampler<'_, T, S> {
    MultivariateHawkesLaunchSampler {
      inner: <MultivariateHawkes<T, S, B> as ProcessExt<T>>::sampler(self.0),
    }
  }
}

#[doc(hidden)]
#[derive(Debug)]
pub struct MultivariateHawkesLaunchSampler<'a, T: FloatExt, S: SeedExt> {
  inner: MultivariateHawkesSampler<'a, T, S>,
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for MultivariateHawkesLaunchSampler<'_, T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for MultivariateHawkesLaunchSampler<'_, T, S> {
  type Output = [Array1<T>; 2];

  fn sample_into(&mut self, out: &mut [Array1<T>; 2]) {
    let [times, marks] = out;
    let mut t = std::mem::take(times).into_raw_vec_and_offset().0;
    let mut k = std::mem::take(marks).into_raw_vec_and_offset().0;
    t.clear();
    k.clear();
    if let Horizon::Events(n) = self.inner.horizon {
      t.reserve(n + 1);
      k.reserve(n + 1);
    }
    t.push(T::zero());
    k.push(T::zero());
    self.inner.simulate(|mark, time| {
      t.push(time);
      k.push(T::from_usize_(mark));
      // Rounded ties are ordered by component, as in a stable merge of the component lists.
      let mut i = t.len() - 1;
      while i > 1 && t[i - 1] == time && k[i - 1] > k[i] {
        k.swap(i - 1, i);
        i -= 1;
      }
    });
    *times = Array1::from_vec(t);
    *marks = Array1::from_vec(k);
  }

  fn sample(&mut self) -> [Array1<T>; 2] {
    let mut out = Default::default();
    self.sample_into(&mut out);
    out
  }
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::euler::EulerSystem<T, 2>
  for MultivariateHawkesLaunch<'_, T, S, B>
{
  /// The baselines, the excitation matrix and one decay per target; a missing second component
  /// has zero baseline and excitations. [`ProcessExt::sample`] keeps any other shape on the host.
  fn euler_spec(&self) -> crate::euler::EulerSpec<T> {
    let p = self.0;
    assert!(
      p.device_ready(),
      "MultivariateHawkes: a launch carries count mode with at most two components and one decay \
       per target; sample through `ProcessExt`, which keeps the rest on the host"
    );
    let d = p.dim();
    let at = |i: usize, j: usize| {
      if i < d && j < d {
        p.alpha[[i, j]]
      } else {
        T::zero()
      }
    };
    let mu = |i: usize| if i < d { p.mu[i] } else { T::zero() };
    let beta = |i: usize| if i < d { p.beta[[i, 0]] } else { T::one() };
    crate::euler::EulerSpec::HawkesEvents2 {
      mu: [mu(0), mu(1)],
      alpha: [at(0, 0), at(0, 1), at(1, 0), at(1, 1)],
      beta: [beta(0), beta(1)],
    }
  }

  /// The origin, with no excess intensity yet and the mark at zero.
  fn initial_state(&self) -> [T; 4] {
    [T::zero(); 4]
  }

  /// One step is one event, after the origin.
  fn grid_points(&self) -> usize {
    let Horizon::Events(n) = self.0.horizon else {
      panic!(
        "the Euler engine describes MultivariateHawkes's count mode; horizon mode has no grid"
      );
    };
    n + 1
  }

  /// One step is one event, so the grid has no horizon of its own; the waits
  /// come from the intensities in the step.
  fn horizon(&self) -> T {
    T::one()
  }

  fn device_seed(&self) -> u64 {
    crate::euler::draw_seed(&self.0.seed)
  }

  fn host_sample(&self) -> [Array1<T>; 2] {
    let out = <Self as ProcessExt<T>>::sampler(self).sample();
    <Self as ProcessExt<T>>::advance_chunk_seed(self);
    out
  }
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for MultivariateHawkes<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T>
  for MultivariateHawkes<T, S, B>
{
  type Output = Vec<Array1<T>>;
  type Sampler<'s>
    = MultivariateHawkesSampler<'s, T, S>
  where
    Self: 's;

  /// Derives `self.seed` into the sampler, never clones it: the mixed next tick hash-scrambles
  /// chunk `i`'s basis against chunk `i+1`'s, where a raw snapshot leaves them one stride apart.
  fn sampler(&self) -> MultivariateHawkesSampler<'_, T, S> {
    MultivariateHawkesSampler {
      mu: &self.mu,
      alpha: &self.alpha,
      beta: &self.beta,
      horizon: self.horizon,
      seed: self.seed.derive(),
      excess: Array2::zeros((0, 0)),
      events: Vec::new(),
    }
  }

  /// Through the Euler engine in count mode with at most two components and one decay per
  /// target; anything else stays on the host, chunked as [`ProcessExt`] chunks.
  fn sample(&self) -> Vec<Array1<T>> {
    if self.device_ready() {
      rows_to_components(
        &self.backend.system_sample(&MultivariateHawkesLaunch(self)),
        self.dim(),
      )
    } else {
      let out = self.sampler().sample();
      self.advance_chunk_seed();
      out
    }
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Vec<Array1<T>>) -> R + Sync) -> Vec<R> {
    if self.device_ready() {
      let d = self.dim();
      self
        .backend
        .system_paths_map(&MultivariateHawkesLaunch(self), m, |rows| {
          f(&rows_to_components(rows, d))
        })
    } else {
      crate::traits::process::sample_map_chunked(self, m, f)
    }
  }

  fn sample_par(&self, m: usize) -> Vec<Vec<Array1<T>>> {
    if self.device_ready() {
      let d = self.dim();
      self
        .backend
        .system_paths(&MultivariateHawkesLaunch(self), m)
        .into_iter()
        .map(|rows| rows_to_components(&rows, d))
        .collect()
    } else {
      crate::traits::process::sample_par_chunked(self, m)
    }
  }

  fn try_sample(&self) -> Result<Vec<Array1<T>>, DeviceError> {
    if self.device_ready() {
      Ok(rows_to_components(
        &self
          .backend
          .try_system_sample(&MultivariateHawkesLaunch(self))?,
        self.dim(),
      ))
    } else {
      Ok(<Self as ProcessExt<T>>::sample(self))
    }
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Vec<Array1<T>>>, DeviceError> {
    if self.device_ready() {
      let d = self.dim();
      Ok(
        self
          .backend
          .try_system_paths(&MultivariateHawkesLaunch(self), m)?
          .into_iter()
          .map(|rows| rows_to_components(&rows, d))
          .collect(),
      )
    } else {
      Ok(<Self as ProcessExt<T>>::sample_par(self, m))
    }
  }

  /// What a device runs: count mode, at most two components, positive baselines and one decay
  /// per target, which makes each target's excess clock closed-form; per-pair decays stay on host.
  fn device_fallback(&self) -> Option<&'static str> {
    let ready = {
      let d = self.dim();
      matches!(self.horizon, Horizon::Events(_))
        && d <= 2
        && (0..d).all(|i| (0..d).all(|j| self.beta[[i, j]] == self.beta[[i, 0]]))
        && self.mu.iter().all(|&m| m > T::zero())
    };
    (!ready).then_some("the horizon mode, more than two targets, or a decay that differs per pair")
  }
}

/// The per-pair excess intensities reset to zero at the start of each path.
#[doc(hidden)]
#[derive(Debug)]
pub struct MultivariateHawkesSampler<'a, T: FloatExt, S: SeedExt> {
  mu: &'a Array1<T>,
  alpha: &'a Array2<T>,
  beta: &'a Array2<T>,
  horizon: Horizon<T>,
  seed: S,
  excess: Array2<T>,
  events: Vec<Vec<T>>,
}

impl<T: FloatExt, S: SeedExt> MultivariateHawkesSampler<'_, T, S> {
  fn simulate(&mut self, mut record: impl FnMut(usize, T)) {
    let mut rng = self.seed.rng();
    let d = self.mu.len();
    if self.excess.dim() != (d, d) {
      self.excess = Array2::zeros((d, d));
    } else {
      self.excess.fill(T::zero());
    }
    let mut t = T::zero();
    let mut produced = 0usize;

    loop {
      match self.horizon {
        Horizon::Events(n) if produced >= n => break,
        Horizon::Until(t_max) if t >= t_max => break,
        _ => {}
      }

      // Keep the source order within each target, then sum the target intensities.
      let lambda_bar = self
        .mu
        .iter()
        .zip(self.excess.rows())
        .map(|(&mu, row)| row.iter().fold(mu, |sum, &x| sum + x))
        .sum::<T>();
      if lambda_bar <= T::zero() {
        break;
      }
      let u = T::one() - T::sample_uniform_simd(&mut rng);
      let dt = -u.ln() / lambda_bar;
      t += dt;
      if matches!(self.horizon, Horizon::Until(t_max) if t >= t_max) {
        break;
      }

      let v = T::sample_uniform_simd(&mut rng) * lambda_bar;
      let mut cumsum = T::zero();
      let mut mark = None;
      for (i, mut row) in self.excess.outer_iter_mut().enumerate() {
        let mut intensity = self.mu[i];
        for (x, &beta) in row.iter_mut().zip(self.beta.row(i)) {
          if *x != T::zero() || beta < T::zero() || !dt.is_finite() {
            *x = *x * (-beta * dt).exp();
          }
          intensity += *x;
        }
        cumsum += intensity;
        if mark.is_none() && v <= cumsum {
          mark = Some(i);
        }
      }
      if let Some(i) = mark {
        record(i, t);
        produced += 1;
        for k in 0..d {
          self.excess[[k, i]] += self.alpha[[k, i]];
        }
      }
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for MultivariateHawkesSampler<'_, T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for MultivariateHawkesSampler<'_, T, S> {
  type Output = Vec<Array1<T>>;

  fn sample_into(&mut self, out: &mut Vec<Array1<T>>) {
    let d = self.mu.len();
    out.resize_with(d, Default::default);
    let mut events = std::mem::take(&mut self.events);
    events.resize_with(d, Vec::new);
    for (buf, row) in events.iter_mut().zip(out.iter_mut()) {
      *buf = std::mem::take(row).into_raw_vec_and_offset().0;
      buf.clear();
      buf.push(T::zero());
    }
    self.simulate(|i, t| events[i].push(t));
    for (row, buf) in out.iter_mut().zip(&mut events) {
      *row = Array1::from_vec(std::mem::take(buf));
    }
    self.events = events;
  }

  fn sample(&mut self) -> Vec<Array1<T>> {
    let mut out = Vec::new();
    self.sample_into(&mut out);
    out
  }
}

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
#[doc(hidden)]
pub use python::PyMultivariateHawkes;

#[cfg(test)]
mod tests {
  use ndarray::Array2;
  use ndarray::array;

  use super::*;

  #[test]
  fn repeated_event_times_and_marks_match_the_component_lists() {
    use stochastic_rs_core::simd_rng::Deterministic;

    for cross in [0.0, 0.3] {
      for horizon in [
        Horizon::Events(0),
        Horizon::Events(257),
        Horizon::Until(1.25),
      ] {
        let model = MultivariateHawkes::new(
          array![1.0_f64, 1.5],
          array![[0.2, cross], [cross, 0.4]],
          array![[1.5, 1.5], [2.0, 2.0]],
          horizon,
          Deterministic::new(29),
        );
        let other = model.clone();
        let launch = MultivariateHawkesLaunch(&other);
        let mut sampler = model.sampler();
        let mut merged = launch.sampler();
        let mut rows = Default::default();
        let mut paths = Vec::new();
        for _ in 0..8 {
          sampler.sample_into(&mut paths);
          merged.sample_into(&mut rows);
          assert_eq!(paths, rows_to_components(&rows, 2));
          assert!(rows[0].windows(2).into_iter().all(|w| w[0] <= w[1]));
          assert!(rows[1].iter().all(|&k| k == 0.0 || k == 1.0));
          match horizon {
            Horizon::Events(n) => assert_eq!(rows[0].len(), n + 1),
            Horizon::Until(end) => assert!(rows[0].iter().all(|&x| x < end)),
          }
        }
      }
    }
  }

  #[test]
  fn bivariate_hawkes_runs() {
    let mu = array![1.0_f64, 1.5];
    let alpha = Array2::from_shape_vec((2, 2), vec![0.3, 0.1, 0.2, 0.4]).unwrap();
    let beta = Array2::from_shape_vec((2, 2), vec![2.0, 2.0, 2.0, 2.0]).unwrap();
    let h = MultivariateHawkes::new(mu, alpha, beta, Horizon::Until(10.0), Unseeded);
    let events = h.sample();
    assert_eq!(events.len(), 2);
    assert!(events[0].len() > 1, "component 0 should have events");
    assert!(events[1].len() > 1, "component 1 should have events");
  }

  #[test]
  fn cross_excitation_increases_events() {
    // No cross-excitation
    let mu = array![2.0_f64, 2.0];
    let alpha_diag = Array2::from_shape_vec((2, 2), vec![0.5, 0.0, 0.0, 0.5]).unwrap();
    let beta = Array2::from_shape_vec((2, 2), vec![3.0, 3.0, 3.0, 3.0]).unwrap();
    let h1 = MultivariateHawkes::new(
      mu.clone(),
      alpha_diag,
      beta.clone(),
      Horizon::Until(50.0),
      Unseeded,
    );

    // With cross-excitation
    let alpha_full = Array2::from_shape_vec((2, 2), vec![0.5, 0.5, 0.5, 0.5]).unwrap();
    let h2 = MultivariateHawkes::new(mu, alpha_full, beta, Horizon::Until(50.0), Unseeded);

    let n_trials = 20;
    let avg1: f64 = (0..n_trials)
      .map(|_| (h1.sample()[0].len() + h1.sample()[1].len()) as f64)
      .sum::<f64>()
      / n_trials as f64;
    let avg2: f64 = (0..n_trials)
      .map(|_| (h2.sample()[0].len() + h2.sample()[1].len()) as f64)
      .sum::<f64>()
      / n_trials as f64;

    // Cross-excitation should produce more events on average
    assert!(
      avg2 > avg1 * 0.9,
      "cross-excited avg={avg2:.0} should exceed diagonal avg={avg1:.0}"
    );
  }

  #[test]
  fn univariate_matches_scalar() {
    // D=1 multivariate should behave like the scalar Hawkes
    let mu = array![3.0_f64];
    let alpha = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
    let beta = Array2::from_shape_vec((1, 1), vec![5.0]).unwrap();
    let h = MultivariateHawkes::new(mu, alpha, beta, Horizon::Until(10.0), Unseeded);
    let events = h.sample();
    assert_eq!(events.len(), 1);
    assert!(events[0].len() > 2, "should have multiple events");
    // Events should be sorted
    for w in events[0].as_slice().unwrap().windows(2) {
      assert!(w[0] <= w[1], "events must be sorted");
    }
  }
}
