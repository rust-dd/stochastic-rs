//! Untranched credit index (CDX, iTraxx): single-name CDS on one running coupon, valued name by
//! name and aggregated by notional weight; the upfront follows the ISDA flat-hazard convention.
//!
//! $$
//! \mathrm{PV}\_{\text{prot}} = \sum\_i w\_i\\,\mathrm{PV}^{(i)}\_{\text{prot}},\qquad
//! \mathrm{RPV01} = \sum\_i w\_i\\,\mathrm{RPV01}^{(i)},\qquad
//! s^\star = \frac{\mathrm{PV}\_{\text{prot}}}{\mathrm{RPV01}}
//! $$
//!
//! Reference: O'Kane (2008), "Modelling Single-name and Multi-name Credit Derivatives", Ch. 10–11
//! Reference: ISDA (2009), "The ISDA CDS Standard Model", <https://www.cdsmodel.com>

use jiff::civil::Date;
use ndarray::Array1;

use crate::calendar::DayCountConvention;
use crate::calendar::Frequency;
use crate::cashflows::CurveProvider;
use crate::credit::cds::CdsPosition;
use crate::credit::cds::CreditDefaultSwap;
use crate::credit::survival_curve::HazardInterpolation;
use crate::credit::survival_curve::SurvivalCurve;

/// One constituent of the index.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexName {
  /// Notional weight (the weights sum to one).
  pub weight: f64,
  /// Recovery rate of the name.
  pub recovery: f64,
  /// Survival curve of the name.
  pub survival: SurvivalCurve<f64>,
}

impl IndexName {
  /// Weight is the fraction of index notional assigned to this name.
  pub const fn new(weight: f64, recovery: f64, survival: SurvivalCurve<f64>) -> Self {
    Self {
      weight,
      recovery,
      survival,
    }
  }
}

/// Index valuation from the protection buyer's side.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct IndexValuation {
  /// Present value of the contingent credit protection payments.
  pub protection_leg_npv: f64,
  /// Present value of the periodic credit premium payments.
  pub premium_leg_npv: f64,
  /// Present value of a running premium of one on the surviving notional.
  pub risky_annuity: f64,
  /// Index fair spread.
  pub fair_spread: f64,
  /// Buyer's net value `protection − premium`.
  pub net_npv: f64,
}

/// Untranched CDS index on a running coupon.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CdsIndex {
  pub(crate) names: Vec<IndexName>,
  /// Running coupon (decimal).
  pub coupon: f64,
  /// Principal used to scale the cash flows.
  pub notional: f64,
  pub(crate) effective_date: Date,
  pub(crate) maturity_date: Date,
  /// Interval between consecutive scheduled payments.
  pub frequency: Frequency,
  /// Convention converting coupon periods into accrual fractions.
  pub day_count: DayCountConvention,
}

impl CdsIndex {
  /// Quarterly Actual/360 index. Panics unless names are nonempty, weights sum to one within
  /// `1e-8` and protection starts before maturity.
  pub fn new(
    names: Vec<IndexName>,
    coupon: f64,
    notional: f64,
    effective_date: Date,
    maturity_date: Date,
  ) -> Self {
    assert!(
      !names.is_empty(),
      "names must satisfy `!names.is_empty()`, got names.len() = 0"
    );
    let total: f64 = names.iter().map(|n| n.weight).sum();
    assert!(
      (total - 1.0).abs() < 1e-8,
      "weights must satisfy `(total - 1.0).abs() < 1e-8`, got total = {total:?}"
    );
    assert!(
      effective_date < maturity_date,
      "effective_date must satisfy `effective_date < maturity_date`, got effective_date = \
       {effective_date:?}, maturity_date = {maturity_date:?}"
    );
    Self {
      names,
      coupon,
      notional,
      effective_date,
      maturity_date,
      frequency: Frequency::Quarterly,
      day_count: DayCountConvention::Actual360,
    }
  }

  checked_inputs! {
    |p| Self {
      frequency: p.frequency,
      day_count: p.day_count,
      ..Self::new(p.names, p.coupon, p.notional, p.effective_date, p.maturity_date)
    };
    /// Constituents and their weights in the credit index.
    names: Vec<IndexName> => with_names as [IndexName],
    /// First day of credit protection.
    effective_date: Date => with_effective_date,
    /// Date on which the final protection period ends.
    maturity_date: Date => with_maturity_date,
  }

  /// Equally weighted index of names sharing one recovery rate.
  pub fn homogeneous(
    survivals: Vec<SurvivalCurve<f64>>,
    recovery: f64,
    coupon: f64,
    notional: f64,
    effective_date: Date,
    maturity_date: Date,
  ) -> Self {
    let weight = 1.0 / survivals.len() as f64;
    Self::new(
      survivals
        .into_iter()
        .map(|survival| IndexName {
          weight,
          recovery,
          survival,
        })
        .collect(),
      coupon,
      notional,
      effective_date,
      maturity_date,
    )
  }

  fn single_name(&self, spread: f64, recovery: f64) -> CreditDefaultSwap<f64> {
    CreditDefaultSwap::vanilla(
      CdsPosition::Buyer,
      1.0,
      spread,
      recovery,
      self.effective_date,
      self.maturity_date,
      self.frequency,
      self.day_count,
    )
  }

  /// Name-by-name valuation aggregated by weight, from the buyer's side.
  ///
  /// The fair spread is NaN when the weighted risky annuity is not positive.
  pub fn valuation(
    &self,
    valuation_date: Date,
    discount: &(impl CurveProvider<f64> + ?Sized),
  ) -> IndexValuation {
    let (mut protection, mut premium, mut annuity) = (0.0, 0.0, 0.0);
    for name in &self.names {
      let cds = self.single_name(self.coupon, name.recovery);
      let v = cds.valuation(
        valuation_date,
        DayCountConvention::Actual365Fixed,
        discount,
        &name.survival,
      );
      protection += name.weight * v.protection_leg_npv;
      premium += name.weight * v.premium_leg_npv;
      annuity += name.weight * v.risky_annuity;
    }
    let scale = self.notional;
    IndexValuation {
      protection_leg_npv: scale * protection,
      premium_leg_npv: scale * premium,
      risky_annuity: scale * annuity,
      fair_spread: if annuity > 0.0 {
        protection / annuity
      } else {
        f64::NAN
      },
      net_npv: scale * (protection - premium),
    }
  }

  /// The buyer's net value, `protection − premium`.
  pub fn npv(&self, valuation_date: Date, discount: &(impl CurveProvider<f64> + ?Sized)) -> f64 {
    self.valuation(valuation_date, discount).net_npv
  }

  /// Index fair spread.
  pub fn fair_spread(
    &self,
    valuation_date: Date,
    discount: &(impl CurveProvider<f64> + ?Sized),
  ) -> f64 {
    self.valuation(valuation_date, discount).fair_spread
  }

  /// ISDA upfront the protection buyer pays at `quoted_spread`: the coupon shortfall
  /// `quoted − coupon` on the risky annuity of the flat hazard that zeroes a CDS at the quote.
  pub fn isda_upfront(
    &self,
    valuation_date: Date,
    discount: &(impl CurveProvider<f64> + ?Sized),
    quoted_spread: f64,
    recovery: f64,
  ) -> f64 {
    let hazard = self.flat_hazard_for(valuation_date, discount, quoted_spread, recovery);
    let survival = flat_survival(hazard);
    let cds = self.single_name(self.coupon, recovery);
    let v = cds.valuation(
      valuation_date,
      DayCountConvention::Actual365Fixed,
      discount,
      &survival,
    );
    self.notional * v.net_npv
  }

  /// Flat hazard rate reproducing `quoted_spread` as the fair spread of a
  /// single running CDS with `recovery`, by bisection.
  pub fn flat_hazard_for(
    &self,
    valuation_date: Date,
    discount: &(impl CurveProvider<f64> + ?Sized),
    quoted_spread: f64,
    recovery: f64,
  ) -> f64 {
    assert!(
      quoted_spread > 0.0 && recovery < 1.0,
      "quoted spread must be positive and recovery below one"
    );
    let cds = self.single_name(quoted_spread, recovery);
    let fair_minus_quote = |h: f64| {
      cds
        .valuation(
          valuation_date,
          DayCountConvention::Actual365Fixed,
          discount,
          &flat_survival(h),
        )
        .fair_spread
        - quoted_spread
    };
    let (mut lo, mut hi) = (1e-10_f64, 1.0_f64);
    while fair_minus_quote(hi) < 0.0 && hi < 1e4 {
      hi *= 2.0;
    }
    for _ in 0..200 {
      let mid = 0.5 * (lo + hi);
      if fair_minus_quote(mid) > 0.0 {
        hi = mid;
      } else {
        lo = mid;
      }
      if (hi - lo) <= 1e-14 * hi {
        break;
      }
    }
    0.5 * (lo + hi)
  }
}

/// Flat hazard through fifty years. Panics on invalid hazards or unrepresentable survival.
pub fn flat_survival(hazard: f64) -> SurvivalCurve<f64> {
  SurvivalCurve::from_hazard_rates(
    Array1::from_vec(vec![1.0, 5.0, 10.0, 30.0, 50.0]).view(),
    Array1::from_vec(vec![hazard; 5]).view(),
    HazardInterpolation::PiecewiseConstantHazard,
  )
}

#[cfg(test)]
mod tests;
