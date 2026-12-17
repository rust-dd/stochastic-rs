use std::sync::Arc;

use ndarray::ShapeBuilder;
use ndarray::linalg::general_mat_mul;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
#[cfg(all(accelerate_backend, target_arch = "aarch64"))]
use stochastic_rs_distributions::linalg::sme;
use stochastic_rs_distributions::normal::SimdNormal;

use super::*;
use crate::traits::process::chunk_count;
use crate::traits::process::chunk_lens;

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Lmm<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Lmm<T, S, B> {
  type Output = Array2<T>;
  type Sampler<'s>
    = LmmSampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> LmmSampler<T, S> {
    LmmSampler::new(Arc::new(LmmGrid::new(self)), self.seed.derive())
  }

  fn chunked_samplers(&self, m: usize) -> Vec<(LmmSampler<T, S>, usize)> {
    if m == 0 {
      return Vec::new();
    }
    let grid = Arc::new(LmmGrid::new(self));
    chunk_lens(m, chunk_count(m))
      .map(|len| (LmmSampler::new(Arc::clone(&grid), self.seed.derive()), len))
      .collect()
  }

  /// Through the Euler engine when the curve fits a launch's four slots; a wider one stays on
  /// the host, chunked as [`ProcessExt`] chunks.
  fn sample(&self) -> Array2<T> {
    if self.device_ready() {
      rows_to_matrix(self.backend.system_sample(&LmmLaunch(self)), self.l0.len())
    } else {
      let out = self.sampler().sample();
      self.advance_chunk_seed();
      out
    }
  }

  fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Array2<T>) -> R + Sync) -> Vec<R> {
    if self.device_ready() {
      let rows = self.l0.len();
      self.backend.system_paths_map(&LmmLaunch(self), m, |slots| {
        f(&rows_to_matrix(slots.clone(), rows))
      })
    } else {
      crate::traits::process::sample_map_chunked(self, m, f)
    }
  }

  fn sample_par(&self, m: usize) -> Vec<Array2<T>> {
    if self.device_ready() {
      let rows = self.l0.len();
      self
        .backend
        .system_paths(&LmmLaunch(self), m)
        .into_iter()
        .map(|slots| rows_to_matrix(slots, rows))
        .collect()
    } else {
      crate::traits::process::sample_par_chunked(self, m)
    }
  }

  fn try_sample(&self) -> Result<Array2<T>, crate::device::DeviceError> {
    if self.device_ready() {
      let slots = self.backend.try_system_sample(&LmmLaunch(self))?;
      Ok(rows_to_matrix(slots, self.l0.len()))
    } else {
      Ok(<Self as ProcessExt<T>>::sample(self))
    }
  }

  fn try_sample_par(&self, m: usize) -> Result<Vec<Array2<T>>, crate::device::DeviceError> {
    if self.device_ready() {
      let rows = self.l0.len();
      Ok(
        self
          .backend
          .try_system_paths(&LmmLaunch(self), m)?
          .into_iter()
          .map(|slots| rows_to_matrix(slots, rows))
          .collect(),
      )
    } else {
      Ok(<Self as ProcessExt<T>>::sample_par(self, m))
    }
  }

  /// What a device runs here: at most as many forwards as a
  /// launch has state slots and shocks. A wider curve samples on the host.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.l0.len() <= crate::euler::CORRELATED_STREAMS))
      .then_some("more forwards than a launch has state slots and shocks")
  }
}

#[cfg(all(accelerate_backend, target_arch = "aarch64"))]
fn use_tiles(m: usize, steps: usize) -> bool {
  (m >= 128 && steps >= 64) || (m >= 64 && steps >= 256)
}

fn correlate<T: FloatExt>(chol: &Array2<T>, eps: &Array2<T>, path: &mut Array2<T>) {
  let mut out = path.slice_mut(s![.., 1..]);
  #[cfg(all(accelerate_backend, target_arch = "aarch64"))]
  if use_tiles(eps.nrows(), eps.ncols()) && sme::try_product(chol, eps, out.view_mut()) {
    return;
  }
  general_mat_mul(T::one(), chol, eps, T::zero(), &mut out);
}

/// The drift weights are fixed across all paths and time steps of one sampling call.
#[derive(Debug)]
struct LmmGrid<T: FloatExt> {
  tenor: Array1<T>,
  delta: Array1<T>,
  l0: Array1<T>,
  sigma: Array1<T>,
  correlated: Option<(Array2<T>, Array2<T>)>,
  n: usize,
  dt: T,
}

impl<T: FloatExt> LmmGrid<T> {
  fn new<S: SeedExt, B>(model: &Lmm<T, S, B>) -> Self {
    model.validate_lmm_inputs();
    let m = model.l0.len();
    let t_max = model.tenor[m];
    let horizon = model.horizon();
    if model.n > 1 {
      assert!(
        horizon > T::zero() && horizon <= t_max,
        "horizon must satisfy `horizon > T::zero() && horizon <= t_max`, got horizon = {horizon:?}, t_max = {t_max:?}"
      );
    }
    let delta = Array1::from_shape_fn(m, |j| model.tenor[j + 1] - model.tenor[j]);
    let correlated = model.chol.as_ref().map(|chol| {
      // Keep row-wise sums for short curves and skip whole rows when volatility is zero.
      let by_factor = m >= 32 && model.sigma.iter().all(|&sigma| sigma > T::zero());
      let mut weights = Array2::zeros((m, m).set_f(by_factor));
      for i in 0..m {
        for j in 0..=i {
          let mut rho = T::zero();
          for p in 0..=j {
            rho += chol[(i, p)] * chol[(j, p)];
          }
          weights[(i, j)] = delta[j] * rho * model.sigma[j];
        }
      }
      #[cfg(all(accelerate_backend, target_arch = "aarch64"))]
      {
        let steps = model.n.saturating_sub(1);
        if use_tiles(m, steps) && sme::supports::<T>(m, steps) {
          let factor = chol.t().as_standard_layout().into_owned().reversed_axes();
          return (factor, weights);
        }
      }
      (chol.clone(), weights)
    });
    Self {
      tenor: model.tenor.clone(),
      delta,
      l0: model.l0.clone(),
      sigma: model.sigma.clone(),
      correlated,
      n: model.n,
      dt: model.dt(),
    }
  }
}

#[doc(hidden)]
#[derive(Debug)]
pub struct LmmSampler<T: FloatExt, S: SeedExt> {
  grid: Arc<LmmGrid<T>>,
  seed: S,
  rates: Array1<T>,
  sums: Option<Array1<T>>,
  eps: Option<Array2<T>>,
}

impl<T: FloatExt, S: SeedExt> LmmSampler<T, S> {
  fn new(grid: Arc<LmmGrid<T>>, seed: S) -> Self {
    Self {
      rates: grid.l0.clone(),
      sums: grid.correlated.as_ref().and_then(|(_, weights)| {
        (!weights.is_standard_layout()).then(|| Array1::zeros(grid.l0.len()))
      }),
      grid,
      seed,
      eps: None,
    }
  }

  fn fill_matrix(&mut self, path: &mut Array2<T>) {
    let grid = &*self.grid;
    if grid.n == 0 {
      return;
    }
    path.column_mut(0).assign(&grid.l0);
    if grid.n == 1 {
      return;
    }

    let m = grid.l0.len();
    let dt = grid.dt;
    let sqrt_dt = dt.sqrt();
    let half = T::from_f64_fast(0.5);
    // Only chunks that have started on a worker need a full matrix of innovations.
    let eps = self
      .eps
      .get_or_insert_with(|| Array2::zeros((m, grid.n - 1)));
    SimdNormal::<T>::new(T::zero(), T::one())
      .seeded(&self.seed)
      .fill_slice(eps.as_slice_mut().expect("contiguous innovations"));
    if let Some((chol, _)) = &grid.correlated {
      correlate(chol, eps, path);
    }

    let rates = &mut self.rates;
    rates.assign(&grid.l0);
    let mut t = T::zero();
    let mut eta = 0;
    for k in 0..grid.n - 1 {
      while eta < m && grid.tenor[eta] <= t {
        eta += 1;
      }
      if let Some((_, weights)) = &grid.correlated {
        if let Some(sums) = &mut self.sums {
          // A column updates independent rates. Each sum still visits j in ascending order.
          let sums = sums.as_slice_mut().expect("contiguous scratch");
          let columns = weights.as_slice_memory_order().expect("contiguous columns");
          sums[eta..].fill(T::zero());
          for j in eta..m {
            let old = rates[j];
            let denom = T::one() + grid.delta[j] * old;
            let column = &columns[j * m + j..(j + 1) * m];
            for (sum, &w) in sums[j..].iter_mut().zip(column) {
              *sum += w * old / denom;
            }
          }
        }
        // Descending order keeps all j <= i at the old step for the row-wise fallback.
        for i in (eta..m).rev() {
          let sigma = grid.sigma[i];
          if sigma > T::zero() {
            let sum = if let Some(sums) = &self.sums {
              sums[i]
            } else {
              let mut sum = T::zero();
              for j in eta..=i {
                sum += weights[(i, j)] * rates[j] / (T::one() + grid.delta[j] * rates[j]);
              }
              sum
            };
            let drift = sum * sigma;
            let log_inc = (drift - half * sigma * sigma) * dt + sigma * sqrt_dt * path[(i, k + 1)];
            rates[i] = rates[i] * log_inc.exp();
          }
        }
      } else {
        for i in eta..m {
          let sigma = grid.sigma[i];
          if sigma > T::zero() {
            let denom = T::one() + grid.delta[i] * rates[i];
            let drift = sigma * sigma * grid.delta[i] * rates[i] / denom;
            let log_inc = (drift - half * sigma * sigma) * dt + sigma * sqrt_dt * eps[(i, k)];
            rates[i] = rates[i] * log_inc.exp();
          }
        }
      }
      for i in 0..m {
        path[(i, k + 1)] = rates[i];
      }
      t += dt;
    }
  }
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for LmmSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for LmmSampler<T, S> {
  type Output = Array2<T>;

  fn sample_into(&mut self, out: &mut Array2<T>) {
    self.fill_matrix(out);
  }

  fn sample(&mut self) -> Array2<T> {
    let mut path = Array2::<T>::zeros((self.grid.l0.len(), self.grid.n));
    self.fill_matrix(&mut path);
    path
  }
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;

  use super::*;

  fn compare<T: FloatExt>(m: usize, steps: usize, zero: bool) {
    let f = T::from_f64_fast;
    let mut model = Lmm::new(
      Array1::from_shape_fn(m + 1, |i| f(i as f64 * 0.25)),
      Array1::from_shape_fn(m, |i| f(0.02 + 0.001 * (i % 13) as f64)),
      Array1::from_shape_fn(m, |i| {
        if zero && i % 4 != 0 {
          T::zero()
        } else {
          f(0.20)
        }
      }),
      steps + 1,
      Some(f(3.75)),
      Deterministic::new(73),
    );
    let rho = Array2::from_shape_fn((m, m), |(i, j)| f((-0.72_f64).powi(i.abs_diff(j) as i32)));
    model = model.with_correlation(rho);
    let mut grid = LmmGrid::new(&model);
    let (chol, weights) = grid.correlated.as_mut().unwrap();
    *chol = chol.as_standard_layout().into_owned();
    *weights = weights.as_standard_layout().into_owned();
    let mut reference = LmmSampler::new(Arc::new(grid), model.seed.clone().derive());
    let mut actual = model.sampler();
    assert!(reference.sums.is_none());
    assert_eq!(actual.sums.is_some(), m >= 32 && !zero);
    for column_major in [false, true, false] {
      let mut out = Array2::from_elem((m, steps + 1).set_f(column_major), T::nan());
      actual.sample_into(&mut out);
      let expected = reference.sample();
      for (&x, &y) in out.iter().zip(&expected) {
        assert_eq!(x.to_f64().unwrap().to_bits(), y.to_f64().unwrap().to_bits());
      }
      assert_eq!(actual.seed.current(), reference.seed.current());
    }
  }

  #[test]
  fn dense_and_sparse_curves_match_the_ordered_row_sums() {
    for (m, steps, zero) in [
      (31, 17, false),
      (32, 63, false),
      (65, 17, false),
      (128, 64, true),
      (128, 64, false),
      (256, 64, false),
      (272, 64, false),
    ] {
      compare::<f32>(m, steps, zero);
      compare::<f64>(m, steps, zero);
    }
  }
}
