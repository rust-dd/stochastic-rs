//! Euler, Milstein and stochastic Runge–Kutta steps with one increment per time step.

use std::borrow::Cow;

use ndarray::Array1;
use ndarray::Array2;
use ndarray::Array3;
use ndarray::ArrayViewMut2;
use ndarray::s;

use super::NoiseModel;
use super::Sde;
use super::SdeMethod;
use crate::device::FgnBackend;
use crate::traits::FloatExt;

impl<T: FloatExt, F, G, B: FgnBackend<T>> Sde<T, F, G, B>
where
  F: Fn(&Array1<T>, T) -> Array1<T>,
  G: Fn(&Array1<T>, T) -> Array2<T>,
{
  pub(super) fn integrate(
    &self,
    x0: &Array1<T>,
    t0: T,
    dt: T,
    steps: usize,
    n_paths: usize,
    method: &SdeMethod,
    mut fill: impl FnMut(ArrayViewMut2<'_, T>),
  ) -> Array3<T> {
    let dim = x0.len();
    let mut out = Array3::zeros((n_paths, steps + 1, dim));
    let mut x = x0.clone();
    let mut stage = match method {
      SdeMethod::SRK2 | SdeMethod::SRK4 => x0.clone(),
      _ => Array1::zeros(0),
    };
    for mut path in out.outer_iter_mut() {
      x.assign(x0);
      let mut time = t0;
      path.row_mut(0).assign(&x);
      // The unconsumed output rows double as increment storage, even for an entire fGn path.
      let mut rows = path.slice_mut(s![1.., ..]);
      fill(rows.view_mut());
      for mut output in rows.outer_iter_mut() {
        let d_w = output.as_slice().unwrap();
        match method {
          SdeMethod::Euler | SdeMethod::Milstein => {
            let drift = (self.drift)(&x, time);
            let diffusion = (self.diffusion)(&x, time);
            let correction = matches!(method, SdeMethod::Milstein)
              .then(|| self.milstein_correction(&x, time, d_w, dt));
            for row in 0..dim {
              let mut incr = drift[row] * dt;
              for col in 0..dim {
                incr += diffusion[[row, col]] * d_w[col];
              }
              if let Some(c) = &correction {
                incr += c[row];
              }
              x[row] += incr;
            }
          }
          SdeMethod::SRK2 => self.srk2(&mut x, &mut stage, time, dt, d_w),
          SdeMethod::SRK4 => self.srk4(&mut x, &mut stage, time, dt, d_w),
        }
        time += dt;
        output.assign(&x);
      }
    }
    out
  }

  // An Itô integrand cannot depend on the Brownian increment it multiplies.
  fn stage_diffusion<'a>(
    &self,
    start: &'a Array2<T>,
    stage: &Array1<T>,
    t: T,
  ) -> Cow<'a, Array2<T>> {
    match self.noise {
      NoiseModel::Gaussian => Cow::Borrowed(start),
      NoiseModel::Fractional => Cow::Owned((self.diffusion)(stage, t)),
    }
  }

  fn srk2(&self, x: &mut Array1<T>, stage: &mut Array1<T>, time: T, dt: T, d_w: &[T]) {
    let dim = x.len();
    let half = T::from_f64_fast(0.5);
    let half_dt = half * dt;
    let mu1 = (self.drift)(x, time);
    let sig1 = (self.diffusion)(x, time);
    for i_dim in 0..dim {
      let mut incr = mu1[i_dim] * half_dt;
      for j_dim in 0..dim {
        incr += sig1[[i_dim, j_dim]] * (half * d_w[j_dim]);
      }
      stage[i_dim] = x[i_dim] + incr;
    }
    let mu2 = (self.drift)(stage, time + half_dt);
    let sig2 = self.stage_diffusion(&sig1, stage, time + half_dt);
    for i_dim in 0..dim {
      let mut incr = mu2[i_dim] * dt;
      for j_dim in 0..dim {
        incr += sig2[[i_dim, j_dim]] * d_w[j_dim];
      }
      x[i_dim] += incr;
    }
  }

  fn srk4(&self, x: &mut Array1<T>, stage: &mut Array1<T>, time: T, dt: T, d_w: &[T]) {
    let dim = x.len();
    let half = T::from_f64_fast(0.5);
    let half_dt = half * dt;
    let two = T::from_f64_fast(2.0);
    let six = T::from_f64_fast(6.0);
    let k1_mu = (self.drift)(x, time);
    let k1_sig = (self.diffusion)(x, time);
    for i_dim in 0..dim {
      let mut incr = k1_mu[i_dim] * half_dt;
      for j_dim in 0..dim {
        incr += k1_sig[[i_dim, j_dim]] * (d_w[j_dim] * half);
      }
      stage[i_dim] = x[i_dim] + incr;
    }
    let k2_mu = (self.drift)(stage, time + half_dt);
    let k2_sig = self.stage_diffusion(&k1_sig, stage, time + half_dt);
    for i_dim in 0..dim {
      let mut incr = k2_mu[i_dim] * half_dt;
      for j_dim in 0..dim {
        incr += k2_sig[[i_dim, j_dim]] * (d_w[j_dim] * half);
      }
      stage[i_dim] = x[i_dim] + incr;
    }
    let k3_mu = (self.drift)(stage, time + half_dt);
    let k3_sig = self.stage_diffusion(&k1_sig, stage, time + half_dt);
    for i_dim in 0..dim {
      let mut incr = k3_mu[i_dim] * dt;
      for j_dim in 0..dim {
        incr += k3_sig[[i_dim, j_dim]] * d_w[j_dim];
      }
      stage[i_dim] = x[i_dim] + incr;
    }
    let k4_mu = (self.drift)(stage, time + dt);
    let k4_sig = self.stage_diffusion(&k1_sig, stage, time + dt);
    for i_dim in 0..dim {
      let drift_avg = (k1_mu[i_dim] + two * k2_mu[i_dim] + two * k3_mu[i_dim] + k4_mu[i_dim]) / six;
      let mut incr = drift_avg * dt;
      for j_dim in 0..dim {
        let diff_ij = if matches!(self.noise, NoiseModel::Gaussian) {
          k1_sig[[i_dim, j_dim]]
        } else {
          (k1_sig[[i_dim, j_dim]]
            + two * k2_sig[[i_dim, j_dim]]
            + two * k3_sig[[i_dim, j_dim]]
            + k4_sig[[i_dim, j_dim]])
            / six
        };
        incr += diff_ij * d_w[j_dim];
      }
      x[i_dim] += incr;
    }
  }
}
