//! `HypothesisTest`, the result trait the stats tests and the copula goodness of fit share.

/// A test result: its statistic, and the rejection at the alpha the test was run with — `None` when
/// the result carries no rejection rule (informational statistics, a bootstrap p-value alone).
pub trait HypothesisTest {
  /// Observed test statistic before conversion to a tail probability.
  fn statistic(&self) -> f64;

  /// `Some(true)` when the null hypothesis is rejected.
  fn null_rejected(&self) -> Option<bool>;
}
