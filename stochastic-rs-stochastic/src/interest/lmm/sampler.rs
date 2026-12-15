use std::sync::Arc;

use ndarray::linalg::general_mat_mul;
use stochastic_rs_distributions::DistributionSampler;
use stochastic_rs_distributions::SimdDistribution;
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
      let mut weights = Array2::zeros((m, m));
      for i in 0..m {
        for j in 0..=i {
          let mut rho = T::zero();
          for p in 0..=j {
            rho += chol[(i, p)] * chol[(j, p)];
          }
          weights[(i, j)] = delta[j] * rho * model.sigma[j];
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
  eps: Option<Array2<T>>,
}

impl<T: FloatExt, S: SeedExt> LmmSampler<T, S> {
  fn new(grid: Arc<LmmGrid<T>>, seed: S) -> Self {
    Self {
      rates: grid.l0.clone(),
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
      general_mat_mul(
        T::one(),
        chol,
        eps,
        T::zero(),
        &mut path.slice_mut(s![.., 1..]),
      );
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
        // The drift for i only reads j <= i. Descending order keeps those rates at the old step.
        for i in (eta..m).rev() {
          let sigma = grid.sigma[i];
          if sigma > T::zero() {
            let mut sum = T::zero();
            for j in eta..=i {
              sum += weights[(i, j)] * rates[j] / (T::one() + grid.delta[j] * rates[j]);
            }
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
