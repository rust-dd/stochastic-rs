use super::*;

/// Sample Ctrw paths at the requested precision, optionally with a deterministic seed.
#[doc(hidden)]
#[pyo3::prelude::pyclass(name = "Ctrw", module = "stochastic_rs", dict)]
pub struct PyCtrw {
  inner_f32: Option<Ctrw<f32>>,
  inner_f64: Option<Ctrw<f64>>,
  seeded_f32: Option<Ctrw<f32, stochastic_rs_core::simd_rng::Deterministic>>,
  seeded_f64: Option<Ctrw<f64, stochastic_rs_core::simd_rng::Deterministic>>,
}

py_process_methods!(PyCtrw, array1, py_dispatch, {
  #[new]
  #[pyo3(signature = (
    waiting_law,
    waiting_p1,
    waiting_p2=None,
    jump_law="normal",
    jump_p1=0.0,
    jump_p2=None,
    n=1000,
    x0=None,
    t=None,
    seed=None, dtype=None
  ))]
  fn new(
    waiting_law: &str,
    waiting_p1: f64,
    waiting_p2: Option<f64>,
    jump_law: &str,
    jump_p1: f64,
    jump_p2: Option<f64>,
    n: usize,
    x0: Option<f64>,
    t: Option<f64>,
    seed: Option<u64>,
    dtype: Option<stochastic_rs_core::python::Dtype>,
  ) -> pyo3::PyResult<Self> {
    stochastic_rs_distributions::python::value_error_on_panic(|| {
      py_build!(dtype, seed, |F, src| {
        let waiting_p1 = waiting_p1 as F;
        let waiting_p2 = waiting_p2.map(|x| x as F);
        let jump_p1 = jump_p1 as F;
        let jump_p2 = jump_p2.map(|x| x as F);
        let waiting = match waiting_law.to_ascii_lowercase().as_str() {
          "exp" | "exponential" => CtrwWaitingLaw::Exponential { rate: waiting_p1 },
          "gamma" => CtrwWaitingLaw::Gamma {
            shape: waiting_p1,
            rate: waiting_p2.unwrap_or(1.0),
          },
          "ig" | "inverse_gaussian" | "inversegaussian" => CtrwWaitingLaw::InverseGaussian {
            mu: waiting_p1,
            lambda: waiting_p2.unwrap_or(1.0),
          },
          "stable" | "positive_stable" | "positivestable" => CtrwWaitingLaw::PositiveStable {
            alpha: waiting_p1,
            scale: waiting_p2.unwrap_or(1.0),
          },
          _ => panic!(
            "Ctrw: invalid waiting_law '{}' — expected one of 'exponential' | 'gamma' | 'inverse_gaussian' | 'inversegaussian' | 'ig' | 'stable' | 'positive_stable' | 'positivestable'",
            waiting_law
          ),
        };

        let jumps = match jump_law.to_ascii_lowercase().as_str() {
          "normal" => CtrwJumpLaw::Normal {
            mean: jump_p1,
            std: jump_p2.unwrap_or(1.0),
          },
          "stable" | "symmetric_stable" | "symmetricstable" => CtrwJumpLaw::SymmetricStable {
            alpha: jump_p1,
            scale: jump_p2.unwrap_or(1.0),
          },
          "rademacher" => CtrwJumpLaw::Rademacher {
            scale: jump_p1.abs(),
          },
          _ => panic!(
            "Ctrw: invalid jump_law '{}' — expected one of 'normal' | 'symmetric_stable' | 'symmetricstable' | 'stable' | 'rademacher'",
            jump_law
          ),
        };

        Ctrw::new(
          waiting,
          jumps,
          n,
          x0.map(|x| x as F),
          t.map(|x| x as F),
          src,
        )
      })
    })
  }
});
