//! Changes to the exact Wishart transition maps defined in the parent module.
use ndarray::Array2;
use stochastic_rs_core::simd_rng::SeedExt;

use super::StepMaps;
use super::Wishart;
use crate::precondition::check_n;
use crate::precondition::check_t;
use crate::traits::FloatExt;

impl<T: FloatExt, S: SeedExt, B> Wishart<T, S, B> {
  parameter_getters! {
    /// Degree α ≥ d − 1.
    alpha: T,

    /// Drift matrix `b` (`d × d`).
    b: &Array2<T>,

    /// Volatility matrix `a` (`d × d`); only `aᵀa` enters the law.
    a: &Array2<T>,

    /// Initial positive semidefinite matrix.
    x0: &Array2<T>,

    /// Number of grid points including the initial one.
    n: usize,

    /// Horizon of the path; `None` is a unit horizon.
    t: Option<T>,

    /// [`Unseeded`](stochastic_rs_core::simd_rng::Unseeded) or a
    /// [`Deterministic` seed](stochastic_rs_core::simd_rng::Deterministic).
    seed: &S,
  }

  fn rebuild_step(&mut self) {
    self.step = StepMaps::new(&self.a, &self.b, self.dt());
  }

  /// Replace all matrices together to change dimension. The checks of [`Self::new`] apply
  /// to the new matrices and to the existing degree at the new dimension.
  #[must_use]
  pub fn with_matrices(self, b: Array2<T>, a: Array2<T>, x0: Array2<T>) -> Self
  where
    B: crate::euler::EulerBackend<T>,
  {
    Wishart::new(self.alpha, b, a, x0, self.n, self.t, self.seed).with_backend(self.backend)
  }

  /// Sets the degree. Panics unless finite and at least `d − 1`.
  #[must_use]
  pub fn with_alpha(mut self, alpha: T) -> Self {
    Self::check_alpha(alpha);
    let d = self.dim();
    Self::check_degree(alpha, d);
    self.alpha = alpha;
    self
  }

  /// Recomputes the step maps. Panics unless the drift is finite and `d × d`.
  #[must_use]
  pub fn with_b(mut self, b: Array2<T>) -> Self {
    Self::check_b(&b);
    Self::check_dimensions(&b, &self.a, &self.x0);
    self.b = b;
    self.rebuild_step();
    self
  }

  /// Recomputes the step maps. Panics unless the volatility is finite and `d × d`.
  #[must_use]
  pub fn with_a(mut self, a: Array2<T>) -> Self {
    Self::check_a(&a);
    Self::check_dimensions(&self.b, &a, &self.x0);
    self.a = a;
    self.rebuild_step();
    self
  }

  /// Panics unless the initial matrix is finite, symmetric, positive semidefinite and `d × d`.
  #[must_use]
  pub fn with_x0(mut self, x0: Array2<T>) -> Self {
    Self::check_x0(&x0);
    Self::check_dimensions(&self.b, &self.a, &x0);
    Self::check_initial_matrix(&x0);
    self.x0 = x0;
    self
  }

  /// Sets the number of grid points. Panics unless `n >= 2`.
  #[must_use]
  pub fn with_points(mut self, n: usize) -> Self {
    check_n(n);
    self.n = n;
    self.rebuild_step();
    self
  }

  /// Sets the horizon. Panics if a supplied value is nonpositive or non-finite.
  #[must_use]
  pub fn with_horizon(mut self, t: Option<T>) -> Self {
    check_t(t);
    self.t = t;
    self.rebuild_step();
    self
  }

  /// Replaces the sampling seed.
  #[must_use]
  pub fn with_seed(mut self, seed: S) -> Self {
    self.seed = seed;
    self
  }
}
