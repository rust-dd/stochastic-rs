//! Python classes for all bivariate families.

use super::*;
use crate::bivariate::amh::Amh;
use crate::bivariate::bb1::Bb1;
use crate::bivariate::bb7::Bb7;
use crate::bivariate::clayton::Clayton;
use crate::bivariate::fgm::Fgm;
use crate::bivariate::frank::Frank;
use crate::bivariate::galambos::Galambos;
use crate::bivariate::gaussian::GaussianCopula;
use crate::bivariate::gumbel::Gumbel;
use crate::bivariate::husler_reiss::HuslerReiss;
use crate::bivariate::independence::Independence;
use crate::bivariate::joe::Joe;
use crate::bivariate::marshall_olkin::MarshallOlkin;
use crate::bivariate::plackett::Plackett;
use crate::bivariate::t_copula::TCopula;
use crate::traits::BivariateExt;

macro_rules! bivariate {
  ($class:ident, $model:ident, $name:literal, { $($specific:tt)* }) => {
    #[doc = concat!($name, " bivariate copula for fitting, density evaluation and sampling.")]
    #[pyclass(name = $name, module = "stochastic_rs", dict)]
    pub struct $class {
      inner: $model,
      pending_tau: Option<f64>,
    }

    #[pymethods]
    impl $class {
      $($specific)*

      fn theta(&self) -> Option<f64> {
        self.inner.theta()
      }

      fn tau(&self) -> Option<f64> {
        self.pending_tau.or_else(|| self.inner.tau())
      }

      fn set_theta(&mut self, theta: f64) -> PyResult<()> {
        self.inner.validate_theta(theta).map_err(err_to_py)?;
        self.inner.set_theta(theta);
        self.pending_tau = None;
        Ok(())
      }

      fn set_tau(&mut self, tau: f64) -> PyResult<()> {
        self.inner.theta_from_tau(tau).map_err(err_to_py)?;
        self.pending_tau = Some(tau);
        Ok(())
      }

      /// Set the dependence parameter from the last supplied Kendall tau.
      fn compute_theta(&mut self, py: Python<'_>) -> PyResult<f64> {
        let tau = self.tau().ok_or_else(|| PyValueError::new_err("set tau first"))?;
        let theta = compute(py, || self.inner.theta_from_tau(tau))?;
        self.inner.set_theta(theta);
        Ok(theta)
      }

      fn fit(&mut self, py: Python<'_>, x: Matrix<'_>) -> PyResult<()> {
        let data = x.as_array().to_owned();
        compute(py, || self.inner.fit(data.view()))?;
        self.pending_tau = None;
        Ok(())
      }

      fn pdf<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Vector<'py>> {
        evaluate(py, x, |x| self.inner.pdf(x))
      }

      fn log_pdf<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Vector<'py>> {
        evaluate(py, x, |x| self.inner.log_pdf(x))
      }

      fn cdf<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Vector<'py>> {
        evaluate(py, x, |x| self.inner.cdf(x))
      }

      /// Return (v, P(U <= u | V = v)) for each (u, v) pair.
      fn rosenblatt<'py>(&self, py: Python<'py>, x: Matrix<'py>) -> PyResult<Samples<'py>> {
        let data = x.as_array().to_owned();
        Ok(compute(py, || crate::gof::rosenblatt(&self.inner, data.view()))?.into_pyarray(py))
      }

      fn tail_dependence(&self) -> PyResult<(f64, f64)> {
        let t = self.inner.tail_dependence().map_err(err_to_py)?;
        Ok((t.lower, t.upper))
      }

      #[pyo3(signature = (n, seed=None))]
      fn sample<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> PyResult<Samples<'py>> {
        let arr = compute(py, || match seed {
          Some(s) => self.inner.sample(n, &Deterministic::new(s)),
          None => self.inner.sample(n, &Unseeded),
        })?;
        Ok(arr.into_pyarray(py))
      }

    }
  };
}

macro_rules! one_parameter {
  ($class:ident, $model:ident, $name:literal, $theta:ident) => {
    bivariate!($class, $model, $name, {
      #[new]
      #[pyo3(signature = ($theta=None, tau=None))]
      fn new(py: Python<'_>, $theta: Option<f64>, tau: Option<f64>) -> PyResult<Self> {
        let inner = compute(py, || {
          let mut law = $model::default();
          if let Some(t) = $theta {
            law.validate_theta(t)?;
            law.set_theta(t);
          } else if let Some(t) = tau {
            law.set_theta(law.theta_from_tau(t)?);
          }
          Ok(law)
        })?;
        Ok(Self {
          inner,
          pending_tau: tau,
        })
      }
    });
  };
}

one_parameter!(PyAmh, Amh, "Amh", theta);
one_parameter!(PyClayton, Clayton, "Clayton", theta);
one_parameter!(PyFgm, Fgm, "Fgm", theta);
one_parameter!(PyFrank, Frank, "Frank", theta);
one_parameter!(PyGalambos, Galambos, "Galambos", theta);
one_parameter!(PyGaussianCopula, GaussianCopula, "GaussianCopula", rho);
one_parameter!(PyGumbel, Gumbel, "Gumbel", theta);
one_parameter!(PyHuslerReiss, HuslerReiss, "HuslerReiss", lambda_);
one_parameter!(PyIndependence, Independence, "Independence", theta);
one_parameter!(PyJoe, Joe, "Joe", theta);
one_parameter!(PyPlackett, Plackett, "Plackett", theta);

macro_rules! bb {
  ($class:ident, $model:ident, $name:literal) => {
    bivariate!($class, $model, $name, {
      #[new]
      #[pyo3(signature = (theta=None, delta=None, tau=None))]
      fn new(
        py: Python<'_>,
        theta: Option<f64>,
        delta: Option<f64>,
        tau: Option<f64>,
      ) -> PyResult<Self> {
        let delta = delta.unwrap_or_else(|| $model::default().delta());
        let inner = compute(py, || match (theta, tau) {
          (Some(t), _) => $model::try_new(t, delta),
          (_, Some(k)) => $model::from_tau(k, delta),
          _ => {
            $model::check_delta(delta)?;
            let mut law = $model::default();
            law.set_delta(delta);
            Ok(law)
          }
        })?;
        Ok(Self {
          inner,
          pending_tau: tau,
        })
      }

      fn delta(&self) -> f64 {
        self.inner.delta()
      }

      fn set_delta(&mut self, delta: f64) -> PyResult<()> {
        $model::check_delta(delta).map_err(err_to_py)?;
        self.inner.set_delta(delta);
        self.pending_tau = None;
        Ok(())
      }
    });
  };
}

bb!(PyBb1, Bb1, "Bb1");
bb!(PyBb7, Bb7, "Bb7");

bivariate!(PyTCopula, TCopula, "TCopula", {
  #[new]
  #[pyo3(signature = (rho=None, nu=4.0, tau=None))]
  fn new(py: Python<'_>, rho: Option<f64>, nu: f64, tau: Option<f64>) -> PyResult<Self> {
    let inner = compute(py, || match (rho, tau) {
      (Some(r), _) => TCopula::try_new(r, nu),
      (_, Some(k)) => TCopula::from_tau(k, nu),
      _ => {
        let mut law = TCopula::default();
        law.set_nu(nu);
        Ok(law)
      }
    })?;
    Ok(Self {
      inner,
      pending_tau: tau,
    })
  }

  fn nu(&self) -> f64 {
    self.inner.nu()
  }
});

bivariate!(PyMarshallOlkin, MarshallOlkin, "MarshallOlkin", {
  #[new]
  #[pyo3(signature = (alpha=None, beta=None, tau=None))]
  fn new(alpha: Option<f64>, beta: Option<f64>, tau: Option<f64>) -> PyResult<Self> {
    let inner = match (alpha, beta, tau) {
      (Some(a), Some(b), _) => MarshallOlkin::try_new(a, b).map_err(err_to_py)?,
      (None, None, Some(t)) => MarshallOlkin::from_tau(t).map_err(err_to_py)?,
      (None, None, None) => MarshallOlkin::default(),
      _ => return Err(PyValueError::new_err("give both alpha and beta")),
    };
    Ok(Self {
      inner,
      pending_tau: tau,
    })
  }

  fn alpha(&self) -> Option<f64> {
    self.inner.alpha()
  }
  fn beta(&self) -> Option<f64> {
    self.inner.beta()
  }
});
