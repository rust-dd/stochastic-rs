/// The same Python boundary for handwritten and generated constructors.
#[cfg(feature = "python")]
macro_rules! py_process_methods {
  (PyFVasicek, array1, $dispatch:ident, $methods:tt) => {
    py_process_methods!(PyFVasicek, $dispatch, |p| Some(&[p.n()][..]), $methods);
  };
  (PyFgn, array1, $dispatch:ident, $methods:tt) => {
    py_process_methods!(PyFgn, $dispatch, |p| Some(&[p.n()][..]), $methods);
  };
  ($name:ident, array1, $dispatch:ident, $methods:tt) => {
    py_process_methods!($name, $dispatch, |p| Some(&[p.n][..]), $methods);
  };
  ($name:ident, pair, $dispatch:ident, $methods:tt) => {
    py_process_methods!($name, $dispatch, |p| Some(&[2, p.n][..]), $methods);
  };
  ($name:ident, triple, $dispatch:ident, $methods:tt) => {
    py_process_methods!($name, $dispatch, |p| Some(&[3,p.n][..]), $methods);
  };
  ($name:ident, sheet, $dispatch:ident, $methods:tt) => {
    py_process_methods!($name, $dispatch, |p| Some(&[p.rows(), p.cols()][..]), $methods);
  };
  ($name:ident, events, $dispatch:ident, $methods:tt) => {
    py_process_methods!($name, $dispatch, |p| $crate::python_paths::events(p.horizon).as_ref().map(std::slice::from_ref), $methods);
  };
  ($name:ident, $dispatch:ident, |$p:ident| $shape:expr, {
    callbacks: [$($field:ident $(.$child:ident)*),+ $(,)?],
    $($methods:tt)*
  }) => {
    py_process_methods!($name, $dispatch, |$p| $shape, {
      fn __traverse__(&self, visit: pyo3::class::gc::PyVisit<'_>) -> Result<(), pyo3::class::gc::PyTraverseError> {
        use $crate::python_gc::PythonCallback;
        // Visit the stored slots directly. Device dispatch would clone the callback
        // and attach to Python, which is forbidden while traversing the object graph.
        py_dispatch!(self, |model| {
          $(visit.call(model.$field$(.$child)*.python_callback())?;)+
          Ok(())
        })
      }
      $($methods)*
    });
  };
  ($name:ident, $dispatch:ident, |$p:ident| $shape:expr, { $($methods:tt)* }) => {
    #[pyo3::prelude::pymethods]
    impl $name {
      $($methods)*

      /// The reason this configuration needs host sampling, if any.
      fn device_fallback(&self) -> pyo3::PyResult<Option<&'static str>> {
        use $crate::traits::ProcessExt;
        stochastic_rs_distributions::python::runtime_error_on_panic(|| {
          $dispatch!(self, |p| p.device_fallback())
        })
      }

      /// Whether this configuration can run on a device kernel.
      fn device_ready(&self) -> pyo3::PyResult<bool> {
        Ok(self.device_fallback()?.is_none())
      }

      /// Draw one path, returning a tuple of arrays for coupled components.
      fn sample(&self, py: pyo3::Python<'_>) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
        use $crate::traits::ProcessExt;
        stochastic_rs_distributions::python::runtime_error_on_panic(|| {
          $dispatch!(self, |p| $crate::python_paths::one(py, || p.sample()))
        })?
      }

      /// Draw m paths as a NumPy array with the batch axis first, or a list for ragged events.
      fn sample_par(&self, py: pyo3::Python<'_>, m: usize) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
        use $crate::traits::ProcessExt;
        stochastic_rs_distributions::python::runtime_error_on_panic(|| {
          $dispatch!(self, |$p| $crate::python_paths::many(py, m, $shape, || $p.sample_par(m)))
        })?
      }
    }
  };
}
