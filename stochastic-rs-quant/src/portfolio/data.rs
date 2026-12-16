//! Helpers for return preprocessing and correlation/covariance construction.
//!
//! $$
//! \Sigma_{ij} = \sigma_i \sigma_j \rho_{ij}
//! $$

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use ndarray::ArrayView2;

use crate::QuantError;

/// Log returns of consecutive closes, one per pair so each keeps its date; NaN for a pair with a
/// close that is not finite and positive.
pub fn log_returns_series(closes: &[f64]) -> Array1<f64> {
  let usable = |close: f64| close.is_finite() && close > 0.0;
  Array1::from_iter(closes.windows(2).map(|pair| {
    if usable(pair[0]) && usable(pair[1]) {
      (pair[1] / pair[0]).ln()
    } else {
      f64::NAN
    }
  }))
}

/// One row per asset holding the last `min_i len(returns_i)` observations of each series. The
/// series must end on the same date; [`align_return_series_by_index`] aligns by explicit offsets.
pub fn align_return_series(all_returns: &[Vec<f64>]) -> Array2<f64> {
  let n_assets = all_returns.len();
  let min_len = all_returns.iter().map(|r| r.len()).min().unwrap_or(0);
  let mut out = Array2::<f64>::zeros((n_assets, min_len));
  for (i, r) in all_returns.iter().enumerate() {
    let start = r.len().saturating_sub(min_len);
    for (j, &v) in r[start..].iter().enumerate() {
      out[(i, j)] = v;
    }
  }
  out
}

/// The `(n_assets, length)` matrix of `all_returns[i][start_indices[i]..][..length]`; the caller
/// picks offsets that cover the same dates. `Err` when a window runs past its series.
pub fn align_return_series_by_index(
  all_returns: &[Vec<f64>],
  start_indices: &[usize],
  length: usize,
) -> Result<Array2<f64>, QuantError> {
  let n_assets = all_returns.len();
  if start_indices.len() != n_assets {
    return Err(QuantError::DimensionMismatch {
      what: "start_indices, one per asset",
      expected: n_assets,
      got: start_indices.len(),
    });
  }
  let mut out = Array2::<f64>::zeros((n_assets, length));
  for (i, r) in all_returns.iter().enumerate() {
    let start = start_indices[i];
    let end = start + length;
    if end > r.len() {
      return Err(QuantError::invalid(
        "return window",
        format!(
          "asset {i}: [{start}, {end}) exceeds the series length {}",
          r.len()
        ),
      ));
    }
    for (j, &v) in r[start..end].iter().enumerate() {
      out[(i, j)] = v;
    }
  }
  Ok(out)
}

struct Series<'a> {
  values: ArrayView1<'a, f64>,
  mean: f64,
  ss: f64,
}

impl<'a> Series<'a> {
  fn new(values: ArrayView1<'a, f64>) -> Self {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let ss = values
      .iter()
      .fold(0.0, |acc, &x| acc + (x - mean) * (x - mean));
    Self { values, mean, ss }
  }

  // Parallelize across pairs so each covariance still adds observations in time order.
  fn correlate<const N: usize>(&self, others: &[Self; N]) -> [f64; N] {
    let mut cov = [0.0; N];
    let mut add = |v: f64, values: [f64; N]| {
      let dx = v - self.mean;
      for j in 0..N {
        cov[j] += dx * (values[j] - others[j].mean);
      }
    };
    if let Some(x) = self.values.as_slice() {
      let rows = others
        .each_ref()
        .map(|y| y.values.as_slice().expect("equal row strides"));
      for (i, &v) in x.iter().enumerate() {
        add(v, std::array::from_fn(|j| rows[j][i]));
      }
    } else {
      for (i, &v) in self.values.iter().enumerate() {
        add(v, std::array::from_fn(|j| others[j].values[i]));
      }
    }
    std::array::from_fn(|j| correlation(cov[j], self.ss, others[j].ss))
  }
}

fn correlation(cov: f64, sx: f64, sy: f64) -> f64 {
  let denom = (sx * sy).sqrt();
  if denom < 1e-15 {
    0.0
  } else {
    (cov / denom).clamp(-1.0, 1.0)
  }
}

/// Pearson correlation with one row per asset and one column per aligned time observation.
pub fn correlation_matrix(aligned_returns: ArrayView2<f64>) -> Array2<f64> {
  let (n, t) = aligned_returns.dim();
  let mut corr = Array2::<f64>::eye(n);
  if n < 2 || t < 2 {
    return corr;
  }
  if n <= 3 {
    for i in 0..n - 1 {
      let x = aligned_returns.row(i);
      let mx = x.iter().sum::<f64>() / t as f64;
      for j in i + 1..n {
        let y = aligned_returns.row(j);
        let my = y.iter().sum::<f64>() / t as f64;
        let (mut cov, mut sx, mut sy) = (0.0, 0.0, 0.0);
        for k in 0..t {
          let (dx, dy) = (x[k] - mx, y[k] - my);
          cov += dx * dy;
          sx += dx * dx;
          sy += dy * dy;
        }
        let r = correlation(cov, sx, sy);
        corr[[i, j]] = r;
        corr[[j, i]] = r;
      }
    }
    return corr;
  }

  let rows = aligned_returns
    .outer_iter()
    .map(Series::new)
    .collect::<Vec<_>>();
  for (i, x) in rows.iter().enumerate() {
    let (blocks, tail) = rows[i + 1..].as_chunks::<4>();
    let mut j = i + 1;
    let mut store = |r| {
      corr[[i, j]] = r;
      corr[[j, i]] = r;
      j += 1;
    };
    for block in blocks {
      for r in x.correlate(block) {
        store(r);
      }
    }
    for y in tail {
      store(x.correlate(std::array::from_ref(y))[0]);
    }
  }
  corr
}

/// Build covariance matrix from per-asset volatilities and a correlation matrix.
pub fn covariance_matrix(sigmas: &[f64], corr: ArrayView2<f64>) -> Array2<f64> {
  let n = sigmas.len();
  let mut cov = Array2::<f64>::zeros((n, n));

  for i in 0..n {
    for j in 0..n {
      let c_ij = if i < corr.nrows() && j < corr.ncols() {
        corr[(i, j)]
      } else if i == j {
        1.0
      } else {
        0.0
      };
      cov[(i, j)] = sigmas[i] * sigmas[j] * c_ij;
    }
  }

  cov
}

// Each entry divides by two diagonal entries, read by index.
#[allow(clippy::needless_range_loop)]
pub(crate) fn corr_from_cov(cov: ArrayView2<f64>) -> Array2<f64> {
  let n = cov.nrows();
  let mut corr = Array2::<f64>::zeros((n, n));

  for i in 0..n {
    let vi = if i < cov.nrows() && i < cov.ncols() {
      cov[(i, i)].max(0.0)
    } else {
      0.0
    };
    let si = vi.sqrt();

    for j in 0..n {
      let vj = if j < cov.nrows() && j < cov.ncols() {
        cov[(j, j)].max(0.0)
      } else {
        0.0
      };
      let sj = vj.sqrt();
      let cij = if i < cov.nrows() && j < cov.ncols() {
        cov[(i, j)]
      } else {
        0.0
      };

      let denom = si * sj;
      corr[(i, j)] = if i == j {
        1.0
      } else if denom > 1e-15 {
        (cij / denom).clamp(-1.0, 1.0)
      } else {
        0.0
      };
    }
  }

  corr
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn correlation_matches_pairwise_order_for_strides_constants_and_short_series() {
    use ndarray::s;

    let x = Array2::from_shape_fn((7, 37), |(i, j)| match i {
      1 => 2.0,
      3 => (j % 9) as f64 * 1e-20,
      4 if j == 6 => f64::NAN,
      _ => ((i * 13 + j * 7) % 17) as f64 / 3.0 - 4.0,
    });
    for rows in [
      x.view(),
      x.t(),
      x.slice(s![..;-1, ..;-2]),
      x.slice(s![1..3, ..;-1]),
      x.slice(s![..3, ..;2]),
      x.slice(s![.., ..1]),
      x.slice(s![.., ..0]),
    ] {
      let corr = correlation_matrix(rows);
      for (i, a) in rows.outer_iter().enumerate() {
        assert_eq!(corr[[i, i]], 1.0);
        for j in i + 1..rows.nrows() {
          let b = rows.row(j);
          let n = a.len() as f64;
          let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
          let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
          for (&x, &y) in a.iter().zip(b) {
            let (dx, dy) = (x - ma, y - mb);
            xy += dx * dy;
            xx += dx * dx;
            yy += dy * dy;
          }
          let denom = (xx * yy).sqrt();
          let r = if n < 2.0 || denom < 1e-15 {
            0.0
          } else {
            (xy / denom).clamp(-1.0, 1.0)
          };
          if r.is_nan() {
            assert!(corr[[i, j]].is_nan());
          } else {
            assert_eq!(corr[[i, j]].to_bits(), r.to_bits());
          }
          assert_eq!(corr[[j, i]].to_bits(), corr[[i, j]].to_bits());
        }
      }
    }
  }

  #[test]
  fn covariance_matrix_handles_missing_corr_entries() {
    let sigmas = vec![0.2, 0.3];
    let corr = ndarray::array![[1.0]];
    let cov = covariance_matrix(&sigmas, corr.view());

    assert_eq!(cov.shape(), &[2, 2]);
    assert!((cov[(0, 0)] - 0.04).abs() < 1e-12);
    assert!((cov[(1, 1)] - 0.09).abs() < 1e-12);
    assert!(cov[(0, 1)].abs() < 1e-12);
  }
}
