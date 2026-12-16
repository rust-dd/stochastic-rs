//! Brownian motion from a Sobol sequence by bridge bisection: the first coordinate sets `W_T`, the
//! next the midpoint given both ends, so the leading dimensions carry the coarse features (§3.1).
//!
//! $$
//! W_{t_j} = \frac{(t_r - t_j)\\,W_{t_l} + (t_j - t_l)\\,W_{t_r}}{t_r - t_l} +
//!   \sqrt{\frac{(t_j - t_l)(t_r - t_j)}{t_r - t_l}}\\;\Phi^{-1}(u_k),
//! $$
//!
//! Reference: Caflisch, Morokoff & Owen (1997), JCF 1(1), 27-46, DOI 10.21314/JCF.1997.005
//! Reference: Glasserman (2003), Springer, §3.1, DOI 10.1007/978-0-387-21617-1

use ndarray::Array2;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::qmc::MAX_DIMENSIONS;
use stochastic_rs_distributions::qmc::SobolSeq;
use stochastic_rs_distributions::special::ndtri;

use crate::traits::FloatExt;

/// Bisection order of the bridge as `(target, left, right)`, the neighbours already filled
/// (`None` is the origin at time zero); the first entry is the endpoint.
fn bridge_schedule(steps: usize) -> Vec<(usize, Option<usize>, usize)> {
  let mut schedule = Vec::with_capacity(steps);
  schedule.push((steps - 1, None, steps - 1));
  let mut queue = std::collections::VecDeque::new();
  // Half-open bracket (left_time_index, right_step_index): left is a time
  // index where `None` stands for t = 0, right a filled step.
  queue.push_back((None, steps - 1));
  while let Some((left, right)) = queue.pop_front() {
    let left_time = left.map_or(0, |l| l + 1);
    let right_time = right + 1;
    if right_time - left_time < 2 {
      continue;
    }
    let mid_time = (left_time + right_time) / 2;
    let mid = mid_time - 1;
    schedule.push((mid, left, right));
    queue.push_back((left, mid));
    queue.push_back((Some(mid), right));
  }
  schedule
}

fn assert_steps(steps: usize) {
  assert!(
    steps > 0 && steps <= MAX_DIMENSIONS,
    "steps must satisfy `0 < steps <= {MAX_DIMENSIONS}`, got steps = {steps}"
  );
}

/// Sobol-driven Brownian paths on an equispaced grid $t_i = iT/m$,
/// $i = 1, \ldots, m$, built by Brownian-bridge bisection.
#[derive(Debug, Clone)]
pub struct BrownianBridgeQmc {
  steps: usize,
  horizon: f64,
  sequence: SobolSeq,
  schedule: Vec<(usize, Option<usize>, usize)>,
}

impl BrownianBridgeQmc {
  /// Unscrambled Sobol driver for `steps` time steps up to `horizon`; panics unless
  /// `0 < steps <= MAX_DIMENSIONS` (one Sobol dimension per step) and `horizon > 0`.
  pub fn new(steps: usize, horizon: f64) -> Self {
    assert_steps(steps);
    Self::with_sequence(steps, horizon, SobolSeq::new(steps))
  }

  /// Owen-scrambled Sobol driver seeded from `seed`, for randomised-QMC replications; panics unless
  /// `0 < steps <= MAX_DIMENSIONS` (one Sobol dimension per step) and `horizon > 0`.
  pub fn scrambled<S: SeedExt>(steps: usize, horizon: f64, seed: &S) -> Self {
    assert_steps(steps);
    Self::with_sequence(steps, horizon, SobolSeq::scrambled(steps, seed))
  }

  fn with_sequence(steps: usize, horizon: f64, sequence: SobolSeq) -> Self {
    assert!(
      horizon > 0.0,
      "horizon must satisfy `horizon > 0.0`, got horizon = {horizon:?}"
    );
    assert!(
      sequence.n_dims() == steps,
      "sequence.n_dims() must satisfy `sequence.n_dims() == steps`, got sequence.n_dims() = {:?}, steps = {steps:?}",
      sequence.n_dims()
    );
    Self {
      steps,
      horizon,
      sequence,
      schedule: bridge_schedule(steps),
    }
  }

  /// Number of time steps.
  pub fn steps(&self) -> usize {
    self.steps
  }

  /// Horizon $T$.
  pub fn horizon(&self) -> f64 {
    self.horizon
  }

  /// One path from a row of uniforms (`steps` coordinates) into `out`
  /// (`steps` Brownian levels, $W_{t_1}, \ldots, W_{t_m}$).
  pub fn path_from_uniforms(&self, uniforms: &[f64], out: &mut [f64]) {
    assert_eq!(uniforms.len(), self.steps);
    assert_eq!(out.len(), self.steps);
    let dt = self.horizon / self.steps as f64;
    for (k, &(target, left, right)) in self.schedule.iter().enumerate() {
      let z = ndtri(uniforms[k].clamp(1e-300, 1.0 - 1e-16));
      let t_j = (target + 1) as f64 * dt;
      let (t_l, w_l) = match left {
        None => (0.0, 0.0),
        Some(l) => ((l + 1) as f64 * dt, out[l]),
      };
      if k == 0 {
        out[target] = (t_j - t_l).sqrt() * z;
        continue;
      }
      let t_r = (right + 1) as f64 * dt;
      let w_r = out[right];
      let mean = ((t_r - t_j) * w_l + (t_j - t_l) * w_r) / (t_r - t_l);
      let var = (t_j - t_l) * (t_r - t_j) / (t_r - t_l);
      out[target] = mean + var.sqrt() * z;
    }
  }

  /// `n_paths` Brownian paths as an `(n_paths, steps)` array of levels
  /// $W_{t_1}, \ldots, W_{t_m}$.
  pub fn paths<T: FloatExt>(&self, n_paths: usize) -> Array2<T> {
    let mut out = Array2::<T>::zeros((n_paths, self.steps));
    if n_paths == 0 {
      return out;
    }

    // Keep at most 32 KiB of uniforms, or one complete path for wider bridges.
    let rows = n_paths.min((4096 / self.steps).max(1));
    let mut uniforms = vec![0.0; rows * self.steps];
    let mut row = vec![0.0; self.steps];
    let levels = out.as_slice_mut().expect("contiguous output");
    for (i, chunk) in levels.chunks_mut(uniforms.len()).enumerate() {
      let u = &mut uniforms[..chunk.len()];
      self.sequence.fill_from(i * rows, u);
      for (point, path) in u
        .chunks_exact(self.steps)
        .zip(chunk.chunks_exact_mut(self.steps))
      {
        self.path_from_uniforms(point, &mut row);
        for (dst, &x) in path.iter_mut().zip(&row) {
          *dst = T::from_f64_fast(x);
        }
      }
    }
    out
  }

  /// `n_paths` paths of Brownian increments $\Delta W_i = W_{t_i} - W_{t_{i-1}}$.
  pub fn increments<T: FloatExt>(&self, n_paths: usize) -> Array2<T> {
    let mut levels = self.paths::<T>(n_paths);
    for i in 0..n_paths {
      for j in (1..self.steps).rev() {
        let prev = levels[[i, j - 1]];
        levels[[i, j]] -= prev;
      }
    }
    levels
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  #[test]
  fn chunked_bridges_match_whole_point_sets() {
    for (steps, count) in [(7, 0), (1, 4097), (17, 487), (64, 129), (4097, 3)] {
      for bridge in [
        BrownianBridgeQmc::new(steps, 1.5),
        BrownianBridgeQmc::scrambled(steps, 1.5, &Deterministic::new(31)),
      ] {
        let points = bridge.sequence.sample::<f64>(count);
        let double = bridge.paths::<f64>(count);
        let single = bridge.paths::<f32>(count);
        assert_eq!(double.dim(), (count, steps));
        let mut path = vec![0.0; steps];
        for (i, point) in points.rows().into_iter().enumerate() {
          bridge.path_from_uniforms(point.as_slice().unwrap(), &mut path);
          for (j, &x) in path.iter().enumerate() {
            assert_eq!(double[[i, j]].to_bits(), x.to_bits());
            assert_eq!(single[[i, j]].to_bits(), (x as f32).to_bits());
          }
        }
      }
    }
  }

  #[test]
  fn schedule_fills_the_endpoint_first_then_bisects() {
    let s = bridge_schedule(8);
    assert_eq!(s.len(), 8);
    assert_eq!(s[0], (7, None, 7));
    assert_eq!(s[1], (3, None, 7));
    assert!(s[2..4].contains(&(1, None, 3)) && s[2..4].contains(&(5, Some(3), 7)));
    let mut targets: Vec<usize> = s.iter().map(|e| e.0).collect();
    targets.sort_unstable();
    assert_eq!(targets, (0..8).collect::<Vec<_>>());
    assert_eq!(bridge_schedule(1), vec![(0, None, 0)]);
    let odd = bridge_schedule(5);
    let mut t: Vec<usize> = odd.iter().map(|e| e.0).collect();
    t.sort_unstable();
    assert_eq!(t, vec![0, 1, 2, 3, 4]);
  }

  /// With 2^12 scrambled Sobol paths the sample covariance of the bridge
  /// levels reproduces $\mathrm{Cov}(W_s, W_t) = \min(s, t)$.
  #[test]
  fn bridge_levels_have_brownian_covariance() {
    let steps = 8;
    let horizon = 2.0;
    let qmc = BrownianBridgeQmc::scrambled(steps, horizon, &Deterministic::new(3));
    let n = 4096;
    let w: Array2<f64> = qmc.paths(n);
    let dt = horizon / steps as f64;
    for a in 0..steps {
      let mean_a: f64 = w.column(a).sum() / n as f64;
      assert!(mean_a.abs() < 0.03, "mean at step {a}: {mean_a}");
      for b in a..steps {
        let cov: f64 = (0..n).map(|i| w[[i, a]] * w[[i, b]]).sum::<f64>() / n as f64;
        let want = (a + 1) as f64 * dt;
        assert!((cov - want).abs() < 0.04, "cov({a},{b}) = {cov} vs {want}");
      }
    }
  }

  /// The endpoint is the first Sobol coordinate through Φ⁻¹, and the
  /// increments telescope back to the levels.
  #[test]
  fn endpoint_and_increments_are_consistent() {
    let qmc = BrownianBridgeQmc::new(4, 1.0);
    let u: Array2<f64> = SobolSeq::new(4).sample(5);
    let w: Array2<f64> = qmc.paths(5);
    let dw: Array2<f64> = qmc.increments(5);
    for i in 0..5 {
      assert!((w[[i, 3]] - ndtri(u[[i, 0]])).abs() < 1e-12);
      let mut level = 0.0;
      for j in 0..4 {
        level += dw[[i, j]];
        assert!((level - w[[i, j]]).abs() < 1e-12);
      }
    }
  }

  #[test]
  #[should_panic(expected = "steps must satisfy `0 < steps <= 21201`, got steps = 0")]
  fn rejects_zero_steps() {
    let _ = BrownianBridgeQmc::new(0, 1.0);
  }

  #[test]
  #[should_panic(expected = "steps must satisfy `0 < steps <= 21201`, got steps = 21202")]
  fn rejects_more_steps_than_sobol_dimensions() {
    let _ = BrownianBridgeQmc::new(MAX_DIMENSIONS + 1, 1.0);
  }

  #[test]
  #[should_panic(expected = "steps must satisfy `0 < steps <= 21201`, got steps = 0")]
  fn scrambled_rejects_zero_steps() {
    let _ = BrownianBridgeQmc::scrambled(0, 1.0, &Deterministic::new(1));
  }

  #[test]
  #[should_panic(expected = "steps must satisfy `0 < steps <= 21201`, got steps = 21202")]
  fn scrambled_rejects_more_steps_than_sobol_dimensions() {
    let _ = BrownianBridgeQmc::scrambled(MAX_DIMENSIONS + 1, 1.0, &Deterministic::new(1));
  }

  #[test]
  fn accepts_one_step_per_sobol_dimension() {
    let plain = BrownianBridgeQmc::new(MAX_DIMENSIONS, 1.0);
    let scrambled = BrownianBridgeQmc::scrambled(MAX_DIMENSIONS, 1.0, &Deterministic::new(1));
    assert_eq!(
      (plain.steps(), scrambled.steps()),
      (MAX_DIMENSIONS, MAX_DIMENSIONS)
    );
  }

  fn bits(path: ndarray::ArrayView1<'_, f64>) -> Vec<String> {
    path
      .iter()
      .map(|x| format!("{:016x}", x.to_bits()))
      .collect()
  }

  /// Golden bits of a plain path: the bridge schedule, `ndtri` and the Sobol order together fix
  /// every QMC estimate.
  #[test]
  fn a_plain_path_is_pinned_bit_for_bit() {
    let w = BrownianBridgeQmc::new(8, 1.0).paths::<f64>(4);
    assert_eq!(
      bits(w.row(3)),
      [
        "bfba5da976cdfda7",
        "bfa7e44c6bc5fbdc",
        "bfde1864b525a47e",
        "bfd464965bdc7eb0",
        "bfc8f3eed63c1116",
        "3fb68bcace3ab3c8",
        "3fc60e05d8a83912",
        "bfd464965bdc7eb0",
      ]
    );
  }

  /// Golden bits of a scrambled path: the scramble stream joins the schedule, `ndtri` and the
  /// Sobol order.
  #[test]
  fn a_scrambled_path_is_pinned_bit_for_bit() {
    let w = BrownianBridgeQmc::scrambled(8, 1.0, &Deterministic::new(11)).paths::<f64>(1);
    assert_eq!(
      bits(w.row(0)),
      [
        "3fbb0ef2f7909514",
        "bfc84ca6b6e4b94a",
        "3fc2f1dac650985e",
        "3fd3ca3331f4436a",
        "bf9e9b0ece13c389",
        "bfd8445419bef1c8",
        "bfd22861b1761574",
        "bfb6aaf00e4fd3d4",
      ]
    );
  }
}

#[cfg(feature = "python")]
/// Sample BrownianBridgeQmc paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "BrownianBridgeQmc", module = "stochastic_rs", dict)]
pub struct PyBrownianBridgeQmc {
  inner: BrownianBridgeQmc,
  dtype: stochastic_rs_core::python::Dtype,
}

#[cfg(feature = "python")]
#[pyo3::prelude::pymethods]
impl PyBrownianBridgeQmc {
  /// Sobol-driven Brownian paths on `steps` equispaced steps to `horizon`, by Brownian-bridge
  /// bisection; a `seed` switches on the Owen-type scramble of the sequence.
  #[new]
  #[pyo3(signature = (steps, horizon, seed=None, dtype=None))]
  fn new(
    steps: usize,
    horizon: f64,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      let inner = match seed {
        Some(s) => BrownianBridgeQmc::scrambled(
          steps,
          horizon,
          &stochastic_rs_core::simd_rng::Deterministic::new(s),
        ),
        None => BrownianBridgeQmc::new(steps, horizon),
      };
      Self {
        inner,
        dtype: dtype.unwrap_or_default(),
      }
    })
  }

  /// `(n_paths, steps)` array of Brownian levels `W_{t_1} … W_{t_m}`.
  fn paths(&self, py: pyo3::Python<'_>, n_paths: usize) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
    use stochastic_rs_core::python::Dtype;
    match self.dtype {
      Dtype::F32 => crate::python_paths::one(py, || self.inner.paths::<f32>(n_paths)),
      Dtype::F64 => crate::python_paths::one(py, || self.inner.paths::<f64>(n_paths)),
    }
  }

  /// `(n_paths, steps)` array of Brownian increments.
  fn increments(
    &self,
    py: pyo3::Python<'_>,
    n_paths: usize,
  ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
    use stochastic_rs_core::python::Dtype;
    match self.dtype {
      Dtype::F32 => crate::python_paths::one(py, || self.inner.increments::<f32>(n_paths)),
      Dtype::F64 => crate::python_paths::one(py, || self.inner.increments::<f64>(n_paths)),
    }
  }

  #[getter]
  fn steps(&self) -> usize {
    self.inner.steps()
  }

  #[getter]
  fn horizon(&self) -> f64 {
    self.inner.horizon()
  }
}
