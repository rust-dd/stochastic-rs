//! Empirical copula on the pseudo-observations `U_i = rank_i/(n+1)`, a tie group taking its mean
//! rank: asymptotically that of Deheuvels (1979).
//!
//! $$
//! C_n(u,v)=\frac{1}{n}\sum_{i=1}^n \mathbf 1\\{U_i\le u,\\,V_i\le v\\}
//! $$
//!
//! Reference: Genest et al. (2009), §2.2, §3.1 eq. (1), DOI 10.1016/j.insmatheco.2007.10.005.
//! Reference: Deheuvels (1979), 65, 274–292, DOI 10.3406/barb.1979.58521.

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use ndarray::ArrayView2;
use ndarray::Axis;
use ndarray::stack;
use stochastic_rs_core::simd_rng::SeedExt;
use stochastic_rs_distributions::RealExt;
use stochastic_rs_distributions::Seeded;
use stochastic_rs_distributions::SimdDistribution;
use stochastic_rs_distributions::uniform::SimdUniform;

use crate::bivariate::conditional::check_raw_marginals;
use crate::bivariate::conditional::check_unit;
use crate::bivariate::conditional::inside;
use crate::error::CopulaError;
use crate::gof::pseudo_observations;

/// Empirical copula of two series, on their pseudo-observations.
#[derive(Clone, Debug)]
pub struct EmpiricalCopula2D {
  pseudo: Array2<f64>,
}

impl EmpiricalCopula2D {
  /// The empirical copula of `x` and `y`: `DimensionMismatch` for unequal lengths,
  /// `InsufficientData` for empty series, `MarginalOutOfRange` for a NaN entry.
  pub fn new(x: ArrayView1<f64>, y: ArrayView1<f64>) -> Result<Self, CopulaError> {
    if x.len() != y.len() {
      return Err(CopulaError::DimensionMismatch {
        expected: x.len(),
        got: y.len(),
      });
    }
    if x.is_empty() {
      return Err(CopulaError::InsufficientData { needed: 1, got: 0 });
    }
    check_raw_marginals(x, y)?;
    Ok(Self {
      pseudo: pseudo_observations(stack![Axis(1), x, y].view()),
    })
  }

  /// The pseudo-observations `(n, 2)`, `rank/(n+1)` per column.
  pub fn rank_data(&self) -> ArrayView2<'_, f64> {
    self.pseudo.view()
  }

  /// `C_n(u, v) = n^{-1} Σ 1{U_i ≤ u, V_i ≤ v}` at every row of `x`: `DimensionMismatch` unless two
  /// columns, then `MarginalOutOfRange` off `[0, 1]` or at NaN, as every copula's batch methods.
  pub fn cdf(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
    if x.ncols() != 2 {
      return Err(CopulaError::DimensionMismatch {
        expected: 2,
        got: x.ncols(),
      });
    }
    check_unit(x)?;
    let data = self
      .pseudo
      .as_slice()
      .expect("contiguous pseudo-observations")
      .as_chunks::<2>()
      .0;
    Ok(Self::cdf_pairs(data, x))
  }

  pub(crate) fn cdf_pairs(data: &[[f64; 2]], x: ArrayView2<f64>) -> Array1<f64> {
    let n = data.len();
    // Small batches are cheaper to scan than to sort and index.
    if n < 128 || x.nrows() < 256 {
      return Array1::from_iter(x.rows().into_iter().map(|q| {
        let (u, v) = (q[0], q[1]);
        let count = data
          .iter()
          .map(|p| usize::from((p[0] <= u) & (p[1] <= v)))
          .sum::<usize>();
        count as f64 / n as f64
      }));
    }
    Self::sweep_cdf(data, x)
  }

  // Sweep in ascending u. The Fenwick tree counts v ranks among points already to the left.
  fn sweep_cdf(data: &[[f64; 2]], x: ArrayView2<f64>) -> Array1<f64> {
    let mut points = data.to_vec();
    points.sort_unstable_by(|a, b| a[0].nan_last(&b[0]));
    let mut levels = data.iter().map(|p| p[1]).collect::<Vec<_>>();
    levels.sort_unstable_by(RealExt::nan_last);
    levels.dedup();
    let mut order = (0..x.nrows()).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| x[(i, 0)].nan_last(&x[(j, 0)]));

    let mut tree = vec![0usize; levels.len() + 1];
    let mut result = Array1::zeros(x.nrows());
    let mut next = 0;
    for i in order {
      while next < points.len() && points[next][0] <= x[(i, 0)] {
        let mut j = 1 + levels.partition_point(|&v| v < points[next][1]);
        while j < tree.len() {
          tree[j] += 1;
          j += j & j.wrapping_neg();
        }
        next += 1;
      }
      // Include ties on both axes, including queries exactly on a mean rank.
      let mut j = levels.partition_point(|&v| v <= x[(i, 1)]);
      let mut count = 0;
      while j > 0 {
        count += tree[j];
        j &= j - 1;
      }
      result[i] = count as f64 / data.len() as f64;
    }
    result
  }

  /// Bootstrap of `n` observed pairs with replacement, drawn from `seed`.
  pub fn sample<S: SeedExt>(&self, n: usize, seed: &S) -> Array2<f64> {
    self.sample_with_uniform(SimdUniform::<f64>::new(0.0, 1.0).seeded(seed), n)
  }

  fn sample_with_uniform(&self, mut ud: Seeded<SimdUniform<f64>>, n: usize) -> Array2<f64> {
    let n_rows = self.pseudo.nrows();
    let mut out = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
      let idx = ((ud.sample() * n_rows as f64) as usize).min(n_rows - 1);
      out[[i, 0]] = inside(self.pseudo[[idx, 0]]);
      out[[i, 1]] = inside(self.pseudo[[idx, 1]]);
    }
    out
  }
}

#[cfg(test)]
mod tests {
  use ndarray::array;
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_core::simd_rng::Unseeded;

  use super::*;

  #[test]
  fn batch_cdf_matches_closed_rectangle_counts_on_strided_queries() {
    for n in [1, 32, 257, 1024] {
      let x = Array1::from_shape_fn(n, |i| ((i * 13 + 19) % 47) as f64);
      let y = Array1::from_shape_fn(n, |i| ((i * 71 + 1) % 101) as f64);
      let model = EmpiricalCopula2D::new(x.view(), y.view()).unwrap();
      let data = model.rank_data();
      let mut queries = Array2::from_shape_fn((2, 519), |(j, i)| {
        let rank = data[((i * 97 + j) % n, j)];
        match (i + j) % 7 {
          0 => 0.0,
          1 => 1.0,
          2 => rank.next_down(),
          3 => rank.next_up(),
          _ => rank,
        }
      });
      queries.swap_axes(0, 1);
      let q = queries.slice(ndarray::s![..;-1, ..]);
      let want = Array1::from_iter(q.rows().into_iter().map(|row| {
        let count = data
          .rows()
          .into_iter()
          .filter(|r| r[0] <= row[0] && r[1] <= row[1])
          .count();
        count as f64 / n as f64
      }));
      assert_eq!(model.cdf(q).unwrap(), want);
      assert!(model.cdf(q.slice(ndarray::s![..0, ..])).unwrap().is_empty());
    }
  }

  /// Pseudo-observations `k/(n+1)` (`gof::pseudo_observations`), the empirical copula on them, and
  /// a seeded bootstrap.
  #[test]
  fn empirical_copula_ranks_cdf_and_bootstrap() {
    let x = Array1::from_vec(vec![3.0, 1.0, 2.0, 4.0]);
    let y = Array1::from_vec(vec![10.0, 30.0, 20.0, 40.0]);
    let ec = EmpiricalCopula2D::new(x.view(), y.view()).unwrap();
    assert_eq!(ec.rank_data().row(0).to_vec(), vec![0.6, 0.2]);
    assert_eq!(
      ec.rank_data(),
      pseudo_observations(stack![Axis(1), x, y].view()).view()
    );
    let c = ec
      .cdf(array![[0.5, 0.5], [1.0, 1.0], [0.1, 0.9]].view())
      .unwrap();
    assert_eq!(c.to_vec(), vec![0.25, 1.0, 0.0]);
    let a = ec.sample(17, &Deterministic::new(42));
    assert_eq!(a.dim(), (17, 2));
    assert_eq!(a, ec.sample(17, &Deterministic::new(42)));
    assert_ne!(a, ec.sample(17, &Deterministic::new(7)));
    assert!(a.iter().all(|v| (0.2..=0.8).contains(v)));
    assert_eq!(ec.sample(5, &Unseeded).nrows(), 5);
  }

  /// The cdf is a step function of the pseudo-observations on the closed square; a value off it or
  /// NaN is refused.
  #[test]
  fn the_cdf_is_defined_on_the_square_and_refuses_off_it() {
    let ec = EmpiricalCopula2D::new(
      array![3.0, 1.0, 2.0, 4.0].view(),
      array![10.0, 30.0, 20.0, 40.0].view(),
    )
    .unwrap();
    let c = ec
      .cdf(array![[0.4, 0.4], [0.0, 1.0], [1.0, 1.0]].view())
      .unwrap();
    assert_eq!(c.to_vec(), [0.25, 0.0, 1.0]);
    for row in [[-1.0, 0.5], [0.5, 9.0], [f64::NAN, 0.5], [0.5, f64::NAN]] {
      assert!(matches!(
        ec.cdf(array![row].view()),
        Err(CopulaError::MarginalOutOfRange { row: 0, column, value })
          if value.to_bits() == row[column].to_bits()
      ));
    }
  }

  /// The empirical copula is a function of the data set: the same tied pairs in two row orders give
  /// the same cdf.
  #[test]
  fn the_cdf_does_not_depend_on_the_row_order_of_tied_data() {
    let x = array![1.0, 1.0, 2.0, 3.0];
    let a = EmpiricalCopula2D::new(x.view(), array![1.0, 2.0, 2.0, 3.0].view()).unwrap();
    let b = EmpiricalCopula2D::new(x.view(), array![2.0, 1.0, 2.0, 3.0].view()).unwrap();
    let q = array![[0.25, 0.25], [0.3, 0.2], [0.3, 0.5], [0.6, 0.5], [1.0, 1.0]];
    assert_eq!(a.cdf(q.view()), b.cdf(q.view()));
    assert_eq!(
      a.cdf(q.view()).unwrap().to_vec(),
      vec![0.0, 0.25, 0.5, 0.75, 1.0]
    );
  }

  /// Data errors are answered, not panicked on: unequal lengths, empty series, a NaN entry.
  #[test]
  fn data_errors_are_answered() {
    let mismatch = CopulaError::DimensionMismatch {
      expected: 2,
      got: 1,
    };
    assert_eq!(
      EmpiricalCopula2D::new(array![1.0, 2.0].view(), array![1.0].view()).err(),
      Some(mismatch)
    );
    let empty = Array1::<f64>::zeros(0);
    let short = CopulaError::InsufficientData { needed: 1, got: 0 };
    assert_eq!(
      EmpiricalCopula2D::new(empty.view(), empty.view()).err(),
      Some(short)
    );
    let nan = EmpiricalCopula2D::new(
      array![1.0, f64::NAN, 3.0].view(),
      array![1.0, 2.0, 3.0].view(),
    );
    assert!(matches!(
      nan,
      Err(CopulaError::MarginalOutOfRange { row: 1, column: 0, value }) if value.is_nan()
    ));
  }

  #[test]
  fn the_cdf_takes_pairs() {
    let ec = EmpiricalCopula2D::new(array![1.0, 2.0].view(), array![2.0, 1.0].view()).unwrap();
    let want = Err(CopulaError::DimensionMismatch {
      expected: 2,
      got: 1,
    });
    assert_eq!(ec.cdf(array![[0.5], [0.7]].view()), want);
    assert_eq!(
      ec.cdf(array![[0.5, 0.5, 0.5]].view()),
      Err(CopulaError::DimensionMismatch {
        expected: 2,
        got: 3
      })
    );
  }
}
