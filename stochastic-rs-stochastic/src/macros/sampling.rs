//! Shared sampling routes for explicit backends and models with a host fallback.
//! Models keep their eligibility check and the conversion from kernel slots to their own output.

/// Panicking and fallible calls must make the same routing and seed decisions.
macro_rules! sample_from_try {
  () => {
    fn sample(&self) -> Self::Output {
      <Self as $crate::traits::ProcessExt<T>>::try_sample(self)
        .unwrap_or_else($crate::device::device_panic)
    }

    sample_from_try!(batch);
  };
  (batch) => {
    fn sample_par(&self, m: usize) -> Vec<Self::Output> {
      <Self as $crate::traits::ProcessExt<T>>::try_sample_par(self, m)
        .unwrap_or_else($crate::device::device_panic)
    }
  };
}

/// A scalar fractional sampler fills an existing path and can fail during the FFT setup.
macro_rules! fractional_path_sampler {
  ($model:ident) => {
    fn sample_into(&mut self, out: &mut Self::Output) {
      self
        .try_sample_into(out)
        .unwrap_or_else($crate::device::device_panic)
    }

    fn try_sample_into(
      &mut self,
      out: &mut Self::Output,
    ) -> Result<(), $crate::device::DeviceError> {
      self.try_fill_path(out.as_slice_mut().expect("contiguous path"))
    }

    fn sample(&mut self) -> Self::Output {
      self
        .try_sample()
        .unwrap_or_else($crate::device::device_panic)
    }

    fn try_sample(&mut self) -> Result<Self::Output, $crate::device::DeviceError> {
      let mut path = ndarray::Array1::zeros(self.$model.n);
      self.try_sample_into(&mut path)?;
      Ok(path)
    }
  };
}

macro_rules! routed_sampling {
  (scalar $mode:ident) => {
    routed_sampling!(@one $mode, $crate::euler::EulerBackend, try_sample);
    routed_sampling!(@scalar_batch $mode);
  };
  // Fractional models implement a single draw via their own fGn sampler.
  (fractional_batch) => {
    sample_from_try!(batch);
    routed_sampling!(@scalar_batch direct);
  };
  ($kind:ident) => {
    routed_sampling!($kind checked);
  };
  (@scalar_batch $mode:ident) => {
    routed_sampling!(@batch $mode, $crate::euler::EulerBackend, try_euler_paths, try_euler_paths_map);

    fn try_sample_map_view<R: Send>(&self, m: usize, f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync)
      -> Result<Vec<R>, $crate::device::DeviceError> {
      if routed_sampling!(@ready self, $mode) {
        $crate::euler::EulerBackend::try_euler_paths_map_view(self.backend(), self, m, f)
      } else {
        $crate::traits::process::try_sample_map_chunked(self, m, |path| f(path.view()))
      }
    }
  };
  (system $mode:ident) => {
    routed_sampling!(@one $mode, $crate::euler::EulerBackend, try_system_sample);
    routed_sampling!(@batch $mode, $crate::euler::EulerBackend, try_system_paths, try_system_paths_map);
  };
  (sheet checked) => {
    routed_sampling!(@one checked, $crate::device::SheetBackend, try_sheet);
    routed_sampling!(@batch checked, $crate::device::SheetBackend, try_sheets, try_sheets_map);
  };
  (@ready $model:ident, direct) => { true };
  (@ready $model:ident, checked) => { $model.device_ready() };
  (@one $mode:ident, $backend:path, $one:ident) => {
    sample_from_try!();

    fn try_sample(&self) -> Result<Self::Output, $crate::device::DeviceError> {
      if routed_sampling!(@ready self, $mode) {
        use $backend as Route;
        Route::$one(self.backend(), self)
      } else {
        Ok($crate::traits::process::sample_host(self))
      }
    }
  };
  (@batch $mode:ident, $backend:path, $many:ident, $map:ident) => {
    fn try_sample_par(&self, m: usize) -> Result<Vec<Self::Output>, $crate::device::DeviceError> {
      if routed_sampling!(@ready self, $mode) {
        use $backend as Route;
        Route::$many(self.backend(), self, m)
      } else {
        Ok($crate::traits::process::sample_par_chunked(self, m))
      }
    }

    fn try_sample_map<R: Send>(&self, m: usize, f: impl Fn(&Self::Output) -> R + Sync)
      -> Result<Vec<R>, $crate::device::DeviceError> {
      if routed_sampling!(@ready self, $mode) {
        use $backend as Route;
        Route::$map(self.backend(), self, m, f)
      } else {
        $crate::traits::process::try_sample_map_chunked(self, m, f)
      }
    }
  };
}

/// A kernel with fixed-size slots projected to a matrix or a variable number of components.
/// The map path borrows its slots directly, including when a worker reuses the same arrays.
macro_rules! projected_sampling {
  ($launch:ident, |$model:ident, $slots:ident| $project:expr) => {
    sample_from_try!();

    fn try_sample(&self) -> Result<Self::Output, $crate::device::DeviceError> {
      if !self.device_ready() {
        return Ok($crate::traits::process::sample_host(self));
      }
      let $model = self;
      let $slots = &self.backend().try_system_sample(&$launch(self))?;
      Ok($project)
    }

    fn try_sample_par(&self, m: usize) -> Result<Vec<Self::Output>, $crate::device::DeviceError> {
      if !self.device_ready() {
        return Ok($crate::traits::process::sample_par_chunked(self, m));
      }
      let $model = self;
      let paths = self.backend().try_system_paths(&$launch(self), m)?;
      Ok(
        paths
          .into_iter()
          .map(|rows| {
            let $slots = &rows;
            $project
          })
          .collect(),
      )
    }

    fn try_sample_map<R: Send>(
      &self,
      m: usize,
      f: impl Fn(&Self::Output) -> R + Sync,
    ) -> Result<Vec<R>, $crate::device::DeviceError> {
      if !self.device_ready() {
        return $crate::traits::process::try_sample_map_chunked(self, m, f);
      }
      let $model = self;
      self
        .backend()
        .try_system_paths_map(&$launch(self), m, |$slots| f(&$project))
    }
  };
}
