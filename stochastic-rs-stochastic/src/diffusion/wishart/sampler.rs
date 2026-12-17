use super::*;

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> crate::traits::Sealed
  for Wishart<T, S, B>
{
}

impl<T: FloatExt, S: SeedExt, B: crate::euler::EulerBackend<T>> ProcessExt<T> for Wishart<T, S, B> {
  type Output = Array3<T>;
  type Sampler<'s>
    = WishartSampler<T, S>
  where
    Self: 's;

  fn sampler(&self) -> WishartSampler<T, S> {
    WishartSampler {
      work: workspace::Workspace::new(self.dim()),
      process: Wishart {
        backend: Cpu,
        alpha: self.alpha,
        b: self.b.clone(),
        a: self.a.clone(),
        x0: self.x0.clone(),
        n: self.n,
        t: self.t,
        seed: self.seed.derive(),
        step: self.step.clone(),
      },
    }
  }

  projected_sampling!(WishartLaunch, |_p, slots| slots_to_matrices(slots));

  /// What a device runs: `d = 2`, a noise of rank one or two, and a degree of at least three,
  /// which keeps the path inside the cone and the squared Bessel draw at the kernels' χ² degree.
  fn device_fallback(&self) -> Option<&'static str> {
    (!(self.dim() == 2 && self.step.rank >= 1 && self.alpha >= T::from_usize_(3)))
      .then_some("a Wishart outside the two-dimensional cone the kernel steps")
  }
}

/// Reusable [`Wishart`] sampling state with a derived seed, so parallel
/// chunks draw independent paths.
#[doc(hidden)]
#[derive(Debug)]
pub struct WishartSampler<T: FloatExt, S: SeedExt> {
  process: Wishart<T, S>,
  work: workspace::Workspace<T>,
}

impl<T: FloatExt, S: SeedExt> crate::traits::Sealed for WishartSampler<T, S> {}

impl<T: FloatExt, S: SeedExt> PathSampler<T> for WishartSampler<T, S> {
  type Output = Array3<T>;

  fn sample_into(&mut self, out: &mut Array3<T>) {
    // The derived seed travels by reference: every constructor call advances
    // it, so consecutive paths of one chunk are independent.
    self.work.fill_path(&self.process, out);
  }

  fn sample(&mut self) -> Array3<T> {
    let d = self.process.dim();
    let mut out = Array3::<T>::zeros((self.process.n, d, d));
    self.sample_into(&mut out);
    out
  }
}
