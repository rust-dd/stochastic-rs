use super::AndrewsPlobergerConfig;
use super::AndrewsPlobergerStatistic;
use crate::input::assert_alpha;

impl AndrewsPlobergerConfig {
  /// Selects how to aggregate Wald statistics over candidate break dates.
  #[must_use]
  pub fn with_statistic(mut self, statistic: AndrewsPlobergerStatistic) -> Self {
    self.statistic = statistic;
    self
  }

  /// Trims this fraction at either end of the sample. Panics unless `0 < pi0 < 0.5`.
  #[must_use]
  pub fn with_pi0(mut self, pi0: f64) -> Self {
    assert_pi0(pi0);
    self.pi0 = pi0;
    self
  }

  /// Sets the significance level. Panics unless `0 < alpha < 1`.
  #[must_use]
  pub fn with_alpha(mut self, alpha: f64) -> Self {
    assert_alpha(alpha);
    self.alpha = alpha;
    self
  }
}

pub(super) fn assert_pi0(pi0: f64) {
  assert!(
    pi0 > 0.0 && pi0 < 0.5,
    "pi0 must satisfy `0.0 < pi0 < 0.5`, got pi0 = {:?}",
    pi0
  );
}
