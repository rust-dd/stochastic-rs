//! Tree structure, input order and evaluation shared by the C- and D-vines.
//! Reference: Aas et al. (2009), Algorithms 1–4, DOI 10.1016/j.insmatheco.2007.02.001.

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView2;
use rand::Rng;
use rand::RngExt;
use stochastic_rs_core::simd_rng::SeedExt;

use super::MultivariateFamily;
use super::check_cube;
use super::cvine::CVine;
use super::dvine::DVine;
use super::dvine::PairCopula;
use super::dvine::pair_copula::check_parameters;
use super::fit::SelectionCriterion;
use super::fit::fit_cvine;
use super::fit::fit_dvine;
use super::on_open_cube;
use super::rosenblatt;
use super::rosenblatt::Rosenblatt;
use super::vine_order::VineOrder;
use crate::bivariate::BivariateFamily;
use crate::bivariate::conditional::inside;
use crate::error::CopulaError;
use crate::traits::MultivariateExt;

#[derive(Debug, Clone)]
pub(super) struct Vine {
  order: VineOrder,
  pairs: Vec<Vec<PairCopula>>,
}

impl Vine {
  fn new(shape: &str, dim: usize, pairs: Vec<Vec<PairCopula>>) -> Result<Self, CopulaError> {
    if dim < 2 {
      return Err(CopulaError::InvalidStructure(format!(
        "a {shape}-vine needs dim >= 2, got {dim}"
      )));
    }
    if pairs.len() != dim - 1 {
      return Err(CopulaError::InvalidStructure(format!(
        "expected {} trees for dim {dim}, got {}",
        dim - 1,
        pairs.len()
      )));
    }
    for (m, tree) in pairs.iter().enumerate() {
      let expected = dim - 1 - m;
      if tree.len() != expected {
        return Err(CopulaError::InvalidStructure(format!(
          "tree T_{} should have {expected} edges, got {}",
          m + 1,
          tree.len()
        )));
      }
    }
    check_parameters(&pairs)?;
    Ok(Self {
      order: VineOrder::identity(dim),
      pairs,
    })
  }
}

fn sample(vine: &impl Rosenblatt, order: &VineOrder, n: usize, rng: &mut impl Rng) -> Array2<f64> {
  let d = order.as_slice().len();
  let mut out = Array2::<f64>::zeros((n, d));
  let mut w = vec![0.0_f64; d + 1];
  let mut v = vine.workspace();
  for mut x in out.rows_mut() {
    for wi in &mut w[1..] {
      *wi = rng.random::<f64>();
    }
    vine.walk(&mut v, |i, _| Some(w[i]));
    for i in 1..=d {
      x[i - 1] = inside(v[i][1]);
    }
  }
  order.to_data(out)
}

macro_rules! impl_vine {
  ($name:ident, $shape:literal, $fit:ident) => {
    impl $name {
      /// Returns `InvalidStructure` for fewer than two marginals or a malformed tree.
      /// Once all `dim − 1` trees have the right shape, a bad pair gives `InvalidParameter`.
      pub fn new(dim: usize, pair_copulas: Vec<Vec<PairCopula>>) -> Result<Self, CopulaError> {
        Vine::new($shape, dim, pair_copulas).map(Self)
      }

      /// Panics unless `order` is a permutation of the input columns `0..dim`.
      pub fn with_order(mut self, order: Vec<usize>) -> Self {
        self.0.order = VineOrder::new(order, self.dim());
        self
      }

      /// Data column of each vine variable.
      pub fn order(&self) -> &[usize] {
        self.0.order.as_slice()
      }

      /// The product copula on at least two marginals.
      pub fn independence(dim: usize) -> Result<Self, CopulaError> {
        let pairs = (0..dim.saturating_sub(1))
          .map(|m| vec![PairCopula::Independence; dim - 1 - m])
          .collect();
        Self::new(dim, pairs)
      }

      /// Number of marginals.
      pub fn dim(&self) -> usize {
        self.order().len()
      }

      /// Conditional probabilities in vine order for observations in data order.
      #[cfg(feature = "python")]
      pub(crate) fn rosenblatt(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>, CopulaError> {
        self.check_input(x)?;
        crate::bivariate::conditional::check_open(x)?;
        let mut rows = self.0.order.to_vine(x);
        let mut workspace = self.workspace();
        for mut row in rows.rows_mut() {
          self.walk(&mut workspace, |i, v| {
            let p = self.conditional_cdf(i, row[i - 1], v);
            row[i - 1] = p;
            (i < row.len()).then_some(p)
          });
        }
        Ok(rows)
      }

      /// Tree `m` contains `dim − 1 − m` pairs.
      pub fn pair_copulas(&self) -> &[Vec<PairCopula>] {
        &self.0.pairs
      }
    }

    impl MultivariateExt for $name {
      fn family(&self) -> MultivariateFamily {
        MultivariateFamily::$name
      }

      fn sample<S: SeedExt>(&self, n: usize, seed: &S) -> Result<Array2<f64>, CopulaError> {
        Ok(sample(self, &self.0.order, n, &mut seed.rng()))
      }

      /// Dißmann et al. (2013) over `BivariateFamily::VINE_CANDIDATES` by AIC.
      fn fit(&mut self, x: ArrayView2<f64>) -> Result<(), CopulaError> {
        let (vine, _) = $fit(x, BivariateFamily::VINE_CANDIDATES, SelectionCriterion::Aic)?;
        *self = vine;
        Ok(())
      }

      fn check_fit(&self) -> Result<(), CopulaError> {
        // Construction validates all pairs and exposes only immutable trees.
        Ok(())
      }

      fn check_input(&self, x: ArrayView2<f64>) -> Result<(), CopulaError> {
        check_cube(x, self.dim())
      }

      fn pdf(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
        Ok(self.log_pdf(x)?.mapv_into(f64::exp))
      }

      fn log_pdf(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
        self.check_input(x)?;
        let rows = self.0.order.to_vine(x);
        Ok(on_open_cube(x, self.log_density_rows(rows.view())))
      }

      /// Genz's separation of variables through the sampler's Rosenblatt map over 4096 Sobol points.
      fn cdf(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, CopulaError> {
        self.check_input(x)?;
        Ok(rosenblatt::cdf(self, self.0.order.to_vine(x).view()))
      }
    }
  };
}

impl_vine!(CVine, "C", fit_cvine);
impl_vine!(DVine, "D", fit_dvine);
