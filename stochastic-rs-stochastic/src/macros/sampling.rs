//! Backend routing for processes with a configuration-dependent host fallback.
//! Models keep their eligibility check and the conversion from kernel slots to their own output.

/// Panicking and fallible calls must make the same routing and seed decisions.
macro_rules! sample_from_try {
  () => {
    fn sample(&self) -> Self::Output {
      <Self as $crate::traits::ProcessExt<T>>::try_sample(self)
        .unwrap_or_else($crate::device::device_panic)
    }

    fn sample_par(&self, m: usize) -> Vec<Self::Output> {
      <Self as $crate::traits::ProcessExt<T>>::try_sample_par(self, m)
        .unwrap_or_else($crate::device::device_panic)
    }
  };
}

macro_rules! routed_sampling {
  (scalar) => {
    routed_sampling!(@paths $crate::euler::EulerBackend, try_sample, try_euler_paths, try_euler_paths_map);

    fn sample_map_view<R: Send>(&self, m: usize, f: impl Fn(ndarray::ArrayView1<T>) -> R + Sync) -> Vec<R> {
      if self.device_ready() {
        $crate::euler::EulerBackend::euler_paths_map_view(self.backend(), self, m, f)
      } else {
        $crate::traits::process::sample_map_chunked(self, m, |path| f(path.view()))
      }
    }
  };
  (system) => {
    routed_sampling!(@paths $crate::euler::EulerBackend, try_system_sample, try_system_paths, try_system_paths_map);
  };
  (sheet) => {
    routed_sampling!(@paths $crate::device::SheetBackend, try_sheet, try_sheets, try_sheets_map);
  };
  (@paths $backend:path, $one:ident, $many:ident, $map:ident) => {
    sample_from_try!();

    fn try_sample(&self) -> Result<Self::Output, $crate::device::DeviceError> {
      if self.device_ready() {
        use $backend as Route;
        Route::$one(self.backend(), self)
      } else {
        Ok($crate::traits::process::sample_host(self))
      }
    }

    fn try_sample_par(&self, m: usize) -> Result<Vec<Self::Output>, $crate::device::DeviceError> {
      if self.device_ready() {
        use $backend as Route;
        Route::$many(self.backend(), self, m)
      } else {
        Ok($crate::traits::process::sample_par_chunked(self, m))
      }
    }

    fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Self::Output) -> R + Sync) -> Vec<R> {
      if self.device_ready() {
        use $backend as Route;
        Route::$map(self.backend(), self, m, f).unwrap_or_else($crate::device::device_panic)
      } else {
        $crate::traits::process::sample_map_chunked(self, m, f)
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

    fn sample_map<R: Send>(&self, m: usize, f: impl Fn(&Self::Output) -> R + Sync) -> Vec<R> {
      if !self.device_ready() {
        return $crate::traits::process::sample_map_chunked(self, m, f);
      }
      let $model = self;
      self
        .backend()
        .system_paths_map(&$launch(self), m, |$slots| f(&$project))
    }
  };
}
