use crate::traits::RealExt;

/// Dirty / clean bond price decomposition.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BondPrice<T: RealExt> {
  /// Present value including accrued interest.
  pub dirty_price: T,
  /// Accrued interest at settlement / valuation.
  pub accrued_interest: T,
  /// Present value net of accrued interest.
  pub clean_price: T,
}

/// Fixed-rate bond analytics; the yield, both durations and the convexity are `NaN` when no
/// yield reproduces `dirty_price`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct BondAnalytics<T: RealExt> {
  /// Dirty price including accrued interest.
  pub dirty_price: T,
  /// Clean price excluding accrued interest.
  pub clean_price: T,
  /// Accrued interest at settlement / valuation.
  pub accrued_interest: T,
  /// Yield-to-maturity under the supplied compounding convention.
  pub yield_to_maturity: T,
  /// Macaulay duration in years.
  pub macaulay_duration: T,
  /// Price sensitivity `−(1/P) ∂P/∂y` under the supplied compounding.
  pub modified_duration: T,
  /// `(1/P) ∂²P/∂y²` under the supplied compounding.
  pub convexity: T,
}
