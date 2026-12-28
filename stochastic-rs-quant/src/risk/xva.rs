//! Valuation adjustments (CVA, DVA, FVA) on a simulated or analytic exposure profile:
//!
//! $$
//! \mathrm{CVA} = \mathrm{LGD}\sum_i D(t_i)\\,\mathrm{EPE}(t_i)\\,\bigl\[S(t_{i-1}) - S(t_i)\bigr\],\qquad
//! \mathrm{FVA} = \sum_i D(t_i)\\,\bigl\[\mathrm{EPE}(t_i) - \mathrm{ENE}(t_i)\bigr\]\\,s_f\\,\Delta t_i
//! $$
//!
//! EPE, ENE and PFE of an [`ExposureProfile`] against the curves by the end-point rectangle rule.
//! Reference: Gregory (2015), The xVA Challenge, 3rd ed., Wiley, Ch. 7, 14, 15
//! Reference: Green (2016), XVA: Credit, Funding and Capital Valuation Adjustments, Wiley, Ch. 3, 9

pub mod irs;

use ndarray::ArrayView2;

use crate::QuantError;
use crate::credit::survival_curve::SurvivalCurve;
use crate::curves::DiscountCurve;
use crate::traits::RealExt;

/// Exposure profile on a date grid.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ExposureProfile {
  /// Exposure dates in years, increasing and positive.
  pub times: Vec<f64>,
  /// Expected positive exposure `E[max(V, 0)]` per date.
  pub epe: Vec<f64>,
  /// Expected negative exposure `E[max(−V, 0)]` per date.
  pub ene: Vec<f64>,
  /// Potential future exposure: the `quantile` of `max(V, 0)` per date.
  pub pfe: Vec<f64>,
  /// Quantile level of `pfe`.
  pub quantile: f64,
}

impl ExposureProfile {
  /// The profile of `mtm` (paths × `times`), PFE at `quantile` (0.95, say); panics on invalid
  /// dimensions, dates, quantile or non-finite MtM (see [`Self::try_from_mtm`]).
  pub fn from_mtm(mtm: ArrayView2<f64>, times: Vec<f64>, quantile: f64) -> Self {
    Self::try_from_mtm(mtm, times, quantile).unwrap_or_else(|e| panic!("{e}"))
  }

  /// Reduces finite mark-to-market values to an exposure profile.
  pub fn try_from_mtm(
    mtm: ArrayView2<f64>,
    times: Vec<f64>,
    quantile: f64,
  ) -> Result<Self, QuantError> {
    if mtm.ncols() != times.len() {
      return Err(QuantError::DimensionMismatch {
        what: "MtM columns, one per exposure date",
        expected: times.len(),
        got: mtm.ncols(),
      });
    }
    if mtm.nrows() == 0 {
      return Err(QuantError::InsufficientData {
        what: "MtM paths in the exposure profile",
        needed: 1,
        got: 0,
      });
    }
    if !(0.0..=1.0).contains(&quantile) {
      return Err(QuantError::invalid(
        "quantile",
        format!("must lie in [0, 1], got {quantile}"),
      ));
    }
    if times.is_empty() {
      return Err(QuantError::InsufficientData {
        what: "dates in the exposure profile",
        needed: 1,
        got: 0,
      });
    }
    if let Some((i, t)) = times
      .iter()
      .enumerate()
      .find(|(_, t)| !(t.is_finite() && **t > 0.0))
    {
      return Err(QuantError::invalid(
        "exposure dates",
        format!("date {i} must be finite and positive, got {t}"),
      ));
    }
    if let Some(i) = times.windows(2).position(|w| w[0] >= w[1]) {
      return Err(QuantError::invalid(
        "exposure dates",
        format!(
          "must be strictly increasing, got date {i} = {} before {}",
          times[i],
          times[i + 1]
        ),
      ));
    }
    if let Some(((path, date), v)) = mtm.indexed_iter().find(|(_, v)| !v.is_finite()) {
      return Err(QuantError::invalid(
        "MtM matrix",
        format!("MtM values must be finite, got {v} at path {path}, date {date}"),
      ));
    }
    let paths = mtm.nrows() as f64;
    let mut epe = Vec::with_capacity(times.len());
    let mut ene = Vec::with_capacity(times.len());
    let mut pfe = Vec::with_capacity(times.len());
    let rank = ((mtm.nrows() - 1) as f64 * quantile).round() as usize;
    let mut positive = Vec::with_capacity(mtm.nrows());
    for col in mtm.columns() {
      positive.clear();
      let mut pos = 0.0;
      let mut neg = 0.0;
      for &v in col {
        let exposure = v.max(0.0);
        positive.push(exposure);
        pos += exposure;
        neg += (-v).max(0.0);
      }
      epe.push(pos / paths);
      ene.push(neg / paths);
      let (_, selected, _) = positive.select_nth_unstable_by(rank, RealExt::nan_last);
      pfe.push(*selected);
    }
    Ok(Self {
      times,
      epe,
      ene,
      pfe,
      quantile,
    })
  }

  /// Profile from precomputed (analytic, say) expected exposures; `quantile` is `NaN` and `pfe`
  /// copies `epe`, as an expectation has no PFE level.
  /// Panics unless both exposure vectors have one entry per date.
  pub fn from_expected(times: Vec<f64>, epe: Vec<f64>, ene: Vec<f64>) -> Self {
    assert!(
      times.len() == epe.len(),
      "epe must satisfy `times.len() == epe.len()`, got times.len() = {}, epe.len() = {}",
      times.len(),
      epe.len()
    );
    assert!(
      times.len() == ene.len(),
      "ene must satisfy `times.len() == ene.len()`, got times.len() = {}, ene.len() = {}",
      times.len(),
      ene.len()
    );
    let pfe = epe.clone();
    Self {
      times,
      epe,
      ene,
      pfe,
      quantile: f64::NAN,
    }
  }

  /// Peak expected positive exposure.
  pub fn peak_epe(&self) -> f64 {
    f64::max_or_nan_fold(self.epe.iter().copied()).max_or_nan(0.0)
  }

  /// Time-averaged expected positive exposure (the "expected exposure"
  /// used for CVA-style capital charges), trapezoidal in time from `0`.
  pub fn average_epe(&self) -> f64 {
    let mut acc = 0.0;
    let mut prev_t = 0.0;
    let mut prev_e = 0.0;
    for (&t, &e) in self.times.iter().zip(&self.epe) {
      acc += 0.5 * (prev_e + e) * (t - prev_t);
      prev_t = t;
      prev_e = e;
    }
    acc / prev_t
  }
}

/// Sums `exposure(t_i) · D(t_i) · [S(t_{i−1}) − S(t_i)] · weight(t_{i−1})` over
/// the grid.
fn credit_integral(
  profile: &ExposureProfile,
  exposure: &[f64],
  survival: &SurvivalCurve<f64>,
  discount: &DiscountCurve<f64>,
  weight: impl Fn(f64) -> f64,
) -> f64 {
  let mut prev_t = 0.0;
  let mut acc = 0.0;
  for (&t, &e) in profile.times.iter().zip(exposure) {
    let dpd = survival.survival_probability(prev_t) - survival.survival_probability(t);
    acc += discount.discount_factor(t) * e * dpd * weight(prev_t);
    prev_t = t;
  }
  acc
}

/// Unilateral CVA: `LGD Σ D(t_i) EPE(t_i) [S_C(t_{i−1}) − S_C(t_i)]`.
pub fn cva(
  profile: &ExposureProfile,
  counterparty: &SurvivalCurve<f64>,
  discount: &DiscountCurve<f64>,
  lgd: f64,
) -> f64 {
  lgd * credit_integral(profile, &profile.epe, counterparty, discount, |_| 1.0)
}

/// Unilateral DVA: `LGD_B Σ D(t_i) ENE(t_i) [S_B(t_{i−1}) − S_B(t_i)]` with the
/// bank's own survival curve.
pub fn dva(
  profile: &ExposureProfile,
  own: &SurvivalCurve<f64>,
  discount: &DiscountCurve<f64>,
  lgd_own: f64,
) -> f64 {
  lgd_own * credit_integral(profile, &profile.ene, own, discount, |_| 1.0)
}

/// Bilateral CVA: the counterparty's default in each period weighted by the
/// bank's survival to the start of the period.
pub fn bilateral_cva(
  profile: &ExposureProfile,
  counterparty: &SurvivalCurve<f64>,
  own: &SurvivalCurve<f64>,
  discount: &DiscountCurve<f64>,
  lgd: f64,
) -> f64 {
  lgd
    * credit_integral(profile, &profile.epe, counterparty, discount, |t| {
      own.survival_probability(t)
    })
}

/// Bilateral DVA: the bank's default weighted by the counterparty's survival
/// to the start of the period.
pub fn bilateral_dva(
  profile: &ExposureProfile,
  own: &SurvivalCurve<f64>,
  counterparty: &SurvivalCurve<f64>,
  discount: &DiscountCurve<f64>,
  lgd_own: f64,
) -> f64 {
  lgd_own
    * credit_integral(profile, &profile.ene, own, discount, |t| {
      counterparty.survival_probability(t)
    })
}

fn funding_integral(
  profile: &ExposureProfile,
  exposure: &[f64],
  discount: &DiscountCurve<f64>,
  spread: f64,
) -> f64 {
  let mut prev_t = 0.0;
  let mut acc = 0.0;
  for (&t, &e) in profile.times.iter().zip(exposure) {
    acc += discount.discount_factor(t) * e * spread * (t - prev_t);
    prev_t = t;
  }
  acc
}

/// Funding cost adjustment: `Σ D(t_i) EPE(t_i) s_f Δt_i` for a funding
/// spread `s_f` paid on the uncollateralised positive exposure.
pub fn fca(profile: &ExposureProfile, discount: &DiscountCurve<f64>, funding_spread: f64) -> f64 {
  funding_integral(profile, &profile.epe, discount, funding_spread)
}

/// Funding benefit adjustment: `Σ D(t_i) ENE(t_i) s_f Δt_i`.
pub fn fba(profile: &ExposureProfile, discount: &DiscountCurve<f64>, funding_spread: f64) -> f64 {
  funding_integral(profile, &profile.ene, discount, funding_spread)
}

/// Symmetric FVA, `FCA − FBA`.
pub fn fva(profile: &ExposureProfile, discount: &DiscountCurve<f64>, funding_spread: f64) -> f64 {
  fca(profile, discount, funding_spread) - fba(profile, discount, funding_spread)
}

#[cfg(test)]
mod tests;
