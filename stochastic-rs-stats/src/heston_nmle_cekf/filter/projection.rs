//! Explicit inequality-constrained variance-state projection.

/// Policy for finite posterior variance means outside the positive state set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum HestonCekfPositiveStatePolicy {
  /// Returns a typed error when the posterior variance reaches the floor.
  #[default]
  Strict,
  /// Projects the posterior mean onto `[floor, +∞)`, `argmin_v (v - raw)² / P` over `v >= floor`;
  /// the CEKF covariance bound stays, as an active inequality is not a zero-uncertainty equality.
  /// Reference: Gupta & Hauser, Eq. 64, <https://arxiv.org/abs/0709.2791>
  Project {
    /// Minimum variance admitted by the projection.
    floor: f64,
  },
}

/// One posterior variance-mean projection in variance units.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfVarianceProjection {
  /// Unconstrained estimate before projection.
  pub raw_variance: f64,
  /// Variance after enforcing the selected state constraint.
  pub projected_variance: f64,
}

impl HestonCekfVarianceProjection {
  /// Absolute projection displacement in variance units.
  pub fn absolute_correction(self) -> f64 {
    (self.projected_variance - self.raw_variance).abs()
  }
}

/// Projection aligned with its zero-based observation index.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfIndexedVarianceProjection {
  /// Position of the observation that triggered the correction.
  pub observation_index: usize,
  /// Unconstrained estimate before projection.
  pub raw_variance: f64,
  /// Variance after enforcing the selected state constraint.
  pub projected_variance: f64,
}

/// Aggregate audit trail for a fixed or online filter pass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct HestonCekfProjectionDiagnostics {
  /// Number of updates examined for projection.
  pub total_steps: usize,
  /// Number of updates for which the variance was projected.
  pub projected_steps: usize,
  /// Largest absolute change introduced by a variance projection.
  pub max_abs_projection_correction: f64,
  /// Most recent observation at which the correction was applied.
  pub last_projection: Option<HestonCekfIndexedVarianceProjection>,
}

impl HestonCekfProjectionDiagnostics {
  /// Fraction of filter steps whose posterior state mean was projected.
  pub fn projected_fraction(self) -> f64 {
    if self.total_steps == 0 {
      0.0
    } else {
      self.projected_steps as f64 / self.total_steps as f64
    }
  }

  pub(crate) fn record_step(
    &mut self,
    observation_index: usize,
    projection: Option<HestonCekfVarianceProjection>,
  ) {
    self.total_steps += 1;
    let Some(projection) = projection else {
      return;
    };
    self.projected_steps += 1;
    self.max_abs_projection_correction = self
      .max_abs_projection_correction
      .max(projection.absolute_correction());
    self.last_projection = Some(HestonCekfIndexedVarianceProjection {
      observation_index,
      raw_variance: projection.raw_variance,
      projected_variance: projection.projected_variance,
    });
  }
}
