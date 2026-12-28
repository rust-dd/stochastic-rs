//! Scratch shared by all grid steps and paths of one exact Wishart sampler.

use ndarray::Axis;
use ndarray::linalg::general_mat_mul;

use super::*;
use crate::linalg::factor_in_place;

#[derive(Debug)]
pub(super) struct Workspace<T> {
  x: Array2<T>,
  product: Array2<T>,
  block: Array2<T>,
  perm: Vec<usize>,
  off: Array1<T>,
}

impl<T: FloatExt> Workspace<T> {
  pub(super) fn new(d: usize) -> Self {
    Self {
      x: Array2::zeros((d, d)),
      product: Array2::zeros(if (2..=4).contains(&d) { (0, 0) } else { (d, d) }),
      block: Array2::zeros((d - 1, d - 1)),
      perm: vec![0; d - 1],
      off: Array1::zeros(d - 1),
    }
  }

  /// Algorithm 3 keeps the three congruences separate to preserve the rounding of seeded paths.
  pub(super) fn fill_path<S: SeedExt>(&mut self, p: &Wishart<T, S>, out: &mut Array3<T>) {
    let d = p.dim();
    assert_eq!(out.dim(), (p.n, d, d), "output must be n × d × d");
    self.x.assign(&p.x0);
    out.index_axis_mut(Axis(0), 0).assign(&self.x);
    if p.n == 1 {
      return;
    }
    let dt = p.dt();
    let mut draws = StepDraws::new(p.alpha, d, &p.seed);
    for mut dst in out.axis_iter_mut(Axis(0)).skip(1) {
      self.congruence(&p.step.m);
      self.congruence(&p.step.theta_inv);
      symmetrise(&mut self.x);
      for k in 0..p.step.rank {
        if k != 0 {
          swap_symmetric(&mut self.x, 0, k);
        }
        self.coordinate_step(dt, &mut draws);
        if k != 0 {
          swap_symmetric(&mut self.x, 0, k);
        }
      }
      self.congruence(&p.step.theta);
      symmetrise(&mut self.x);
      dst.assign(&self.x);
    }
  }

  /// Algorithm 1 changes only the first row and column. The pivot order and rank can change
  /// at every call, so only the storage of the factorisation survives the step.
  fn coordinate_step<S: SeedExt>(&mut self, dt: T, draws: &mut StepDraws<T, S>) {
    let z = &mut self.x;
    self.block.assign(&z.slice(s![1.., 1..]));
    let r = factor_in_place(&mut self.block, &mut self.perm);
    let off = &mut self.off.as_slice_mut().expect("contiguous scratch")[..r];
    for (u, &i) in off.iter_mut().zip(&self.perm) {
      *u = z[(0, 1 + i)];
    }
    solve_lower(self.block.slice(s![..r, ..r]), off);
    let mut u11 = z[(0, 0)];
    for &u in off.iter() {
      u11 -= u * u;
    }
    if u11 < T::zero() {
      u11 = T::zero();
    }
    let mut z00 = draws.squared_bessel(r, u11, dt);
    let sqrt_dt = dt.sqrt();
    for u in off.iter_mut() {
      *u += sqrt_dt * draws.normal.sample();
      z00 += *u * *u;
    }
    z[(0, 0)] = z00;
    for (i, &original) in self.perm.iter().enumerate() {
      let mut val = T::zero();
      for (l, &u) in off.iter().enumerate() {
        val += self.block[(i, l)] * u;
      }
      z[(0, 1 + original)] = val;
      z[(1 + original, 0)] = val;
    }
  }

  /// X ← B X Bᵀ. The state and step maps are reused for every point on the grid.
  fn congruence(&mut self, b: &Array2<T>) {
    match self.x.nrows() {
      2 => small::<T, 2>(b, &mut self.x),
      3 => small::<T, 3>(b, &mut self.x),
      4 => small::<T, 4>(b, &mut self.x),
      _ => {
        general_mat_mul(T::one(), b, &self.x, T::zero(), &mut self.product);
        general_mat_mul(T::one(), &self.product, &b.t(), T::zero(), &mut self.x);
      }
    }
  }
}

/// Both inner products run in increasing index order. Const dimensions let LLVM keep the
/// intermediate on the stack and unroll the sums without packing tiny matrices for GEMM.
#[inline]
fn small<T: FloatExt, const D: usize>(b: &Array2<T>, x: &mut Array2<T>) {
  let mut tmp = [[T::zero(); D]; D];
  for i in 0..D {
    for j in 0..D {
      let mut v = T::zero();
      for k in 0..D {
        v = b[(i, k)].mul_add(x[(k, j)], v);
      }
      tmp[i][j] = v;
    }
  }
  for i in 0..D {
    for j in 0..D {
      let mut v = T::zero();
      for k in 0..D {
        v = tmp[i][k].mul_add(b[(j, k)], v);
      }
      x[(i, j)] = v;
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn compare<T: FloatExt>() {
    let f = T::from_f64_fast;
    for d in 1..=6 {
      let mut work = Workspace::<T>::new(d);
      let b =
        Array2::from_shape_fn((d, d), |(i, j)| f((3 * i + j) as f64 / 11.0 - 0.25)).reversed_axes();
      for diagonal in [0.0, 0.5, 1.0] {
        let x = Array2::from_shape_fn((d, d), |(i, j)| if i == j { f(diagonal) } else { f(0.03) });
        let expected = b.dot(&x).dot(&b.t());
        work.x.assign(&x);
        work.congruence(&b);
        for (&a, &b) in work.x.iter().zip(&expected) {
          let scale = T::one() + b.abs();
          assert!(
            (a - b).abs() <= f(32.0) * T::machine_epsilon() * scale,
            "d={d}: {a:?} vs {b:?}"
          );
        }
      }
    }
  }

  #[test]
  fn small_and_general_products_match_ndarray() {
    compare::<f32>();
    compare::<f64>();
  }
}
