//! One set of Python methods for floating-point and discrete laws.

#[cfg(feature = "python")]
macro_rules! py_law {
  ($class:ident, $name:literal, { $($constructor:tt)* },
    moments: ($($moment:ident),*), queries: ($($query:ident($x:ident) => $scalar:ident),*)
  ) => {
    #[doc(hidden)]
    #[doc = concat!($name, " probability law with sampling and distribution queries.")]
    #[pyo3::prelude::pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $class {
      inner: Box<dyn $crate::python::law::Sampler>,
    }

    #[pyo3::prelude::pymethods]
    impl $class {
      $($constructor)*

      /// Draw n values from this stream.
      fn sample(&self, py: pyo3::Python<'_>, n: usize) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
        self.inner.draw(py, None, n)
      }

      /// Draw an array of shape (m, n).
      fn sample_par(&self, py: pyo3::Python<'_>, m: usize, n: usize) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
        self.inner.draw(py, Some(m), n)
      }

      $(
        #[doc = concat!("Return the ", stringify!($moment), " or raise NotImplementedError if unavailable.")]
        fn $moment(&self, py: pyo3::Python<'_>) -> pyo3::PyResult<f64> {
          $crate::python::law::moment(py, self.inner.law(), stringify!($moment), |d| d.$moment())
        }
      )*
      $(
        #[doc = concat!("Evaluate ", stringify!($query), " on a scalar or an array of any shape.")]
        fn $query(&self, py: pyo3::Python<'_>, $x: $crate::python::law::Query<'_>) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
          $crate::python::law::evaluate(py, self.inner.law(), $x, stringify!($query), |d, v| d.$query(v), $crate::python::law::$scalar)
        }
      )*
    }
  };
  ($class:ident, $name:literal, $constructor:tt) => {
    py_law!($class, $name, $constructor,
      moments: (mean, median, mode, variance, skewness, kurtosis, entropy),
      queries: (pdf(x) => real, cdf(x) => real, quantile(p) => real,
        moment_generating_function(t) => real, characteristic_function(t) => complex)
    );
  };
}

#[cfg(feature = "python")]
macro_rules! py_distribution {
  ($py_name:ident, $name:literal, $inner:ident,
    sig: ($($sig:tt)*),
    params: ($($param:ident : $pty:ty),* $(,)?)
  ) => {
    py_law!($py_name, $name, {
      #[new]
      #[pyo3(signature = ($($sig)*))]
      fn new($($param: $pty,)* seed: Option<u64>, dtype: Option<stochastic_rs_core::python::Dtype>) -> pyo3::PyResult<Self> {
        use stochastic_rs_core::python::{Dtype, IntoF32, IntoF64};
        use $crate::python::law::sampler;
        $crate::python::value_error_on_panic(|| {
          let inner = match dtype.unwrap_or_default() {
            Dtype::F32 => sampler($inner::<f32>::new($(IntoF32::into_f32($param),)*), seed),
            Dtype::F64 => sampler($inner::<f64>::new($(IntoF64::into_f64($param),)*), seed),
          };
          Self { inner }
        })
      }
    });
  };
}

#[cfg(not(feature = "python"))]
macro_rules! py_distribution {
  ($($tt:tt)*) => {};
}

#[cfg(feature = "python")]
macro_rules! py_distribution_int {
  ($py_name:ident, $name:literal, $inner:ident,
    sig: ($($sig:tt)*),
    params: ($($param:ident : $pty:ty),* $(,)?)
  ) => {
    py_law!($py_name, $name, {
      #[new]
      #[pyo3(signature = ($($sig)*))]
      fn new($($param: $pty,)* seed: Option<u64>) -> pyo3::PyResult<Self> {
        $crate::python::value_error_on_panic(|| Self {
          inner: $crate::python::law::sampler($inner::<i64>::new($($param,)*), seed),
        })
      }
    });
  };
}

#[cfg(not(feature = "python"))]
macro_rules! py_distribution_int {
  ($($tt:tt)*) => {};
}
