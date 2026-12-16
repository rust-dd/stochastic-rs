//! Fama–MacBeth two-pass regression: time-series betas per asset, a cross-sectional regression
//! per date, then the mean premium `γ̄` with error `√(Var(γ_t)/T)`.
//!
//! $$
//! R_{i,t} = a_i + \beta_i^\top F_t + \varepsilon_{i,t},\qquad
//! R_{i,t} = \gamma_{0,t} + \gamma_t^\top \beta_i + \eta_{i,t}
//! $$
//!
//! Reference: Fama & MacBeth (1973), J. Political Economy 81(3), 607–636, DOI 10.1086/260061

use faer::linalg::solvers::ColPivQr;
use faer::linalg::solvers::SolveLstsqCore;
use faer_ext::IntoFaer;
use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView2;

use crate::QuantError;

/// Result of a Fama-MacBeth two-pass regression.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FamaMacBethResult {
  /// Mean cross-sectional risk-premium estimate, including the intercept term
  /// ($\bar\gamma_0, \bar\gamma_1, \dots$).
  pub gamma: Array1<f64>,
  /// Time-series-based standard errors $\sqrt{\widehat{\mathrm{Var}}(\gamma_t)/T}$.
  pub std_errors: Array1<f64>,
  /// $t$-statistics $\bar\gamma_k / SE_k$.
  pub t_statistics: Array1<f64>,
  /// Per-period risk-premium series $\gamma_t$ (rows = time, cols = factors+1).
  pub gamma_series: Array2<f64>,
  /// First-pass time-series betas (rows = assets, cols = factors+1).
  pub betas: Array2<f64>,
}

// Reuse the pivoted QR but keep one response per solve to preserve the reduction order.
fn fit_columns(design: ArrayView2<f64>, responses: ArrayView2<f64>) -> Array2<f64> {
  let qr = ColPivQr::new(design.into_faer());
  let mut rhs = faer::Mat::zeros(design.nrows(), 1);
  let mut coefficients = Array2::zeros((responses.ncols(), design.ncols()));
  for (mut row, response) in coefficients.rows_mut().into_iter().zip(responses.columns()) {
    for (i, &v) in response.iter().enumerate() {
      rhs[(i, 0)] = v;
    }
    qr.solve_lstsq_in_place_with_conj(faer::Conj::No, rhs.as_mut());
    for (j, v) in row.iter_mut().enumerate() {
      *v = rhs[(j, 0)];
    }
  }
  coefficients
}

/// Fama-MacBeth risk premia from `returns[t, i]` (asset `i`) and `factors[t, k]` (factor `k`) at
/// time `t`; panics where [`try_fama_macbeth`] errs.
pub fn fama_macbeth(returns: ArrayView2<f64>, factors: ArrayView2<f64>) -> FamaMacBethResult {
  try_fama_macbeth(returns, factors).unwrap_or_else(|e| panic!("{e}"))
}

/// [`fama_macbeth`] with `DimensionMismatch` when `returns` and `factors` differ in rows and
/// `InsufficientData` below `k + 2` observations.
pub fn try_fama_macbeth(
  returns: ArrayView2<f64>,
  factors: ArrayView2<f64>,
) -> Result<FamaMacBethResult, QuantError> {
  let t = returns.nrows();
  let (tt, k) = factors.dim();
  if t != tt {
    return Err(QuantError::DimensionMismatch {
      what: "factor rows, one per return row",
      expected: t,
      got: tt,
    });
  }
  if t < k + 2 {
    return Err(QuantError::InsufficientData {
      what: "observations in a Fama-MacBeth regression",
      needed: k + 2,
      got: t,
    });
  }
  let mut design_ts = Array2::ones((t, k + 1));
  design_ts.slice_mut(ndarray::s![.., 1..]).assign(&factors);
  let betas = fit_columns(design_ts.view(), returns);
  let mut design_xs = betas.clone();
  design_xs.column_mut(0).fill(1.0);
  let gamma_series = fit_columns(design_xs.view(), returns.t());
  let mut gamma_mean = Array1::<f64>::zeros(k + 1);
  for j in 0..(k + 1) {
    gamma_mean[j] = gamma_series.column(j).iter().sum::<f64>() / t as f64;
  }
  let mut std_errors = Array1::<f64>::zeros(k + 1);
  for j in 0..(k + 1) {
    let m = gamma_mean[j];
    let var = gamma_series
      .column(j)
      .iter()
      .map(|v| (v - m).powi(2))
      .sum::<f64>()
      / (t as f64 - 1.0);
    std_errors[j] = (var / t as f64).sqrt();
  }
  let mut t_stats = Array1::<f64>::zeros(k + 1);
  for j in 0..(k + 1) {
    t_stats[j] = if std_errors[j] > 0.0 {
      gamma_mean[j] / std_errors[j]
    } else {
      0.0
    };
  }
  Ok(FamaMacBethResult {
    gamma: gamma_mean,
    std_errors,
    t_statistics: t_stats,
    gamma_series,
    betas,
  })
}

#[cfg(test)]
mod tests {
  use stochastic_rs_core::simd_rng::Deterministic;
  use stochastic_rs_distributions::DistributionSampler;
  use stochastic_rs_distributions::SimdDistribution;
  use stochastic_rs_distributions::normal::SimdNormal;

  use super::*;

  #[test]
  fn both_passes_match_individual_qr_solves_on_strided_returns() {
    use ndarray::s;
    use stochastic_rs_distributions::linalg::lstsq;

    let data = Array2::from_shape_fn((65, 23), |(i, j)| {
      ((i * 31 + j * 7 + i * j) % 113) as f64 / 13.0
    });
    let returns = data.slice(s![..;-1, 5..;2]);
    let factors = data.slice(s![..;-1, ..3]);
    let fit = fama_macbeth(returns, factors);
    let design = Array2::from_shape_fn(
      (65, 4),
      |(i, j)| {
        if j == 0 { 1.0 } else { factors[[i, j - 1]] }
      },
    );
    let mut cross = Array2::ones((returns.ncols(), 4));
    for (i, y) in returns.columns().into_iter().enumerate() {
      let beta = lstsq(design.view(), y);
      assert_eq!(fit.betas.row(i).mapv(f64::to_bits), beta.mapv(f64::to_bits));
      cross.slice_mut(s![i, 1..]).assign(&beta.slice(s![1..]));
    }
    let mut series = Array2::zeros((65, 4));
    for (i, y) in returns.rows().into_iter().enumerate() {
      series.row_mut(i).assign(&lstsq(cross.view(), y));
    }
    assert_eq!(
      fit.gamma_series.mapv(f64::to_bits),
      series.mapv(f64::to_bits)
    );
    for (j, column) in series.columns().into_iter().enumerate() {
      let mean = column.iter().sum::<f64>() / 65.0;
      let se = (column.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / 64.0 / 65.0).sqrt();
      assert_eq!(fit.gamma[j].to_bits(), mean.to_bits());
      assert_eq!(fit.std_errors[j].to_bits(), se.to_bits());
      assert_eq!(fit.t_statistics[j].to_bits(), (mean / se).to_bits());
    }
  }

  #[test]
  fn fama_macbeth_recovers_factor_premium() {
    let t = 600usize;
    let n = 30usize;
    let k = 1usize;
    let true_premium = 0.005_f64;
    let true_intercept = 0.001_f64;
    let mut factor_dist = SimdNormal::<f64>::new(0.0, 0.02).seeded(&Deterministic::new(1));
    let mut factors_buf = vec![0.0_f64; t];
    factor_dist.fill_slice(&mut factors_buf);
    let factors = Array2::from_shape_vec((t, k), factors_buf.clone()).unwrap();
    let mut beta_dist = SimdNormal::<f64>::new(1.0, 0.3).seeded(&Deterministic::new(2));
    let mut betas_buf = vec![0.0_f64; n];
    beta_dist.fill_slice(&mut betas_buf);
    let mut resid_dist = SimdNormal::<f64>::new(0.0, 0.005).seeded(&Deterministic::new(3));
    let mut resid_buf = vec![0.0_f64; t * n];
    resid_dist.fill_slice(&mut resid_buf);
    let mut returns = Array2::<f64>::zeros((t, n));
    for time in 0..t {
      for asset in 0..n {
        let f = factors_buf[time];
        let beta_i = betas_buf[asset];
        let resid = resid_buf[time * n + asset];
        returns[[time, asset]] = true_intercept + beta_i * (true_premium + f) + resid;
      }
    }
    let res = fama_macbeth(returns.view(), factors.view());
    assert!((res.gamma[1] - true_premium).abs() < 0.002);
    assert!(res.t_statistics[1].abs() > 1.5);
    assert!(res.std_errors.iter().all(|&v| v.is_finite()));
  }

  #[test]
  fn fama_macbeth_betas_match_first_pass_ols_dimensions() {
    let mut dist = SimdNormal::<f64>::new(0.0, 0.01).seeded(&Deterministic::new(5));
    let mut buf = vec![0.0_f64; 120 * 5];
    dist.fill_slice(&mut buf);
    let returns = Array2::from_shape_vec((120, 5), buf).unwrap();
    let mut fbuf = vec![0.0_f64; 120 * 2];
    dist.fill_slice(&mut fbuf);
    let factors = Array2::from_shape_vec((120, 2), fbuf).unwrap();
    let res = fama_macbeth(returns.view(), factors.view());
    assert_eq!(res.betas.dim(), (5, 3));
    assert_eq!(res.gamma.len(), 3);
    assert_eq!(res.gamma_series.dim(), (120, 3));
  }
}
