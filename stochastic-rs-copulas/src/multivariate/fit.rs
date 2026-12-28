//! Dißmann et al. (2013), Algorithm 3.1: per tree a path (D-vine) or star (C-vine) of largest
//! Σ|τ̂|, each edge's family by AIC or BIC over ML fits, its h-functions the next tree's data.
//!
//! Reference: Dißmann et al. (2013), 59, 52–69, DOI 10.1016/j.csda.2012.08.010.
//! Reference: Aas et al. (2009), 44(2), 182–198, DOI 10.1016/j.insmatheco.2007.02.001.
//! Reference: Held, M. & Karp, R. M. (1962), J. SIAM 10(1), 196–210, DOI 10.1137/0110015.

use ndarray::Array1;
use ndarray::Array2;
use ndarray::ArrayView1;
use ndarray::ArrayView2;

use super::cvine::CVine;
use super::dvine::DVine;
use super::dvine::PairCopula;
use super::rvine::RVine;
use crate::bivariate::BivariateFamily;
use crate::bivariate::bb1::Bb1;
use crate::bivariate::bb7::Bb7;
use crate::bivariate::clayton::Clayton;
use crate::bivariate::conditional::check_open;
use crate::bivariate::conditional::check_unit;
use crate::bivariate::frank::Frank;
use crate::bivariate::gaussian::GaussianCopula;
use crate::bivariate::t_copula::TCopula;
use crate::correlation::check_defined;
use crate::correlation::kendall_tau;
use crate::correlation::kendall_tau_b;
use crate::correlation::undefined_columns;
use crate::correlation::undefined_tau_b;
use crate::error::CopulaError;
use crate::optim::SQRT_MACHEPS;
use crate::optim::localmin;
use crate::student_t::Law;
use crate::student_t::TDensity;
use crate::traits::BivariateExt;

/// Information criterion used to pick the family of each edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SelectionCriterion {
  /// Akaike information criterion with a linear penalty per parameter.
  #[default]
  Aic,
  /// Bayesian information criterion with a sample-size-dependent penalty.
  Bic,
}

/// Vine structure to fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum VineStructure {
  /// Drawable vine with dependence organized along a chain.
  #[default]
  DVine,
  /// Canonical vine with a central conditioning variable at each level.
  CVine,
}

#[derive(Clone, Debug)]
pub(crate) struct FitSummary {
  pub(crate) families: Vec<Vec<BivariateFamily>>,
  pub(crate) log_likelihood: f64,
  pub(crate) parameter_count: usize,
  pub(crate) aic: f64,
  pub(crate) bic: f64,
}

impl FitSummary {
  fn new(
    families: Vec<Vec<BivariateFamily>>,
    log_likelihood: f64,
    parameter_count: usize,
    n: f64,
  ) -> Self {
    Self {
      families,
      log_likelihood,
      parameter_count,
      aic: -2.0 * log_likelihood + 2.0 * parameter_count as f64,
      bic: -2.0 * log_likelihood + parameter_count as f64 * n.ln(),
    }
  }
}

/// A fitted vine with its score sheet; the variable order lives on the vine (`vine.order()`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct VineFit {
  /// Fitted sequence of conditional pair copulas.
  pub vine: RVine,
  /// Families chosen per tree and edge.
  pub families: Vec<Vec<BivariateFamily>>,
  /// Sum of fitted log densities over the observations.
  pub log_likelihood: f64,
  /// Number of fitted degrees of freedom entering the information criteria.
  pub parameter_count: usize,
  /// Akaike criterion including the penalty for fitted parameters.
  pub aic: f64,
  /// Bayesian criterion penalizing complexity by the sample size.
  pub bic: f64,
}

/// Kendall's τ-b of two pseudo-observation columns.
fn tau_of(u: &[f64], v: &[f64]) -> f64 {
  kendall_tau_b(ArrayView1::from(u), ArrayView1::from(v)).expect("check_vine_data checked n >= 10")
}

fn log_likelihood(pair: &PairCopula, u: &[f64], v: &[f64]) -> f64 {
  u.iter().zip(v).map(|(&a, &b)| pair.log_pdf(a, b)).sum()
}

/// Maximum-likelihood `family` on `(u, v)`; `None` for a non-candidate family, a Kendall start that
/// cannot represent the dependence (Clayton at negative τ), no finite likelihood, or ν̂ > 30 (t).
fn estimate(family: BivariateFamily, u: &[f64], v: &[f64], tau: f64) -> Option<(PairCopula, f64)> {
  let pair = match family {
    BivariateFamily::Independence => return Some((PairCopula::Independence, 0.0)),
    BivariateFamily::Gaussian => {
      return maximise::<GaussianCopula>(tau, u, v, |rho| PairCopula::Gaussian { rho });
    }
    BivariateFamily::TCopula => student_t(u, v)?,
    BivariateFamily::Clayton => {
      if tau <= 0.02 {
        return None;
      }
      return maximise::<Clayton>(tau, u, v, |theta| PairCopula::Clayton { theta });
    }
    BivariateFamily::Frank => {
      if tau.abs() < 1e-3 {
        return None;
      }
      return maximise::<Frank>(tau, u, v, |theta| PairCopula::Frank { theta });
    }
    BivariateFamily::Bb1 | BivariateFamily::Bb7 => {
      if tau < 0.05 {
        return None;
      }
      let (u, v) = (ArrayView1::from(u), ArrayView1::from(v));
      if family == BivariateFamily::Bb1 {
        let mut c = Bb1::default();
        c.fit_parameters(u, v).ok()?;
        PairCopula::Bb1 {
          theta: c.theta()?,
          delta: c.delta(),
        }
      } else {
        let mut c = Bb7::default();
        c.fit_parameters(u, v).ok()?;
        PairCopula::Bb7 {
          theta: c.theta()?,
          delta: c.delta(),
        }
      }
    }
    BivariateFamily::Amh
    | BivariateFamily::Fgm
    | BivariateFamily::Galambos
    | BivariateFamily::Gumbel
    | BivariateFamily::HuslerReiss
    | BivariateFamily::Joe
    | BivariateFamily::MarshallOlkin
    | BivariateFamily::Plackett => return None,
  };
  // The Student profile uses rounded quantiles. Its final score needs the full tail calculation.
  let ll = log_likelihood(&pair, u, v);
  Some((pair, ll))
}

/// The τ the family reaches inside its θ bounds: `localmin` never evaluates the ends, and a τ past
/// what `theta_from_tau` resolves scores `+∞`.
fn tau_range(copula: &impl BivariateExt) -> (f64, f64) {
  let (lo, hi) = copula.theta_bounds();
  let reach = |theta: f64| {
    if theta.is_finite() {
      copula.tau_from_theta(theta)
    } else {
      theta.signum()
    }
  };
  (reach(lo), reach(hi))
}

/// The minimised `−ll`, `+∞` where the likelihood is not finite, which `localmin` then steps away
/// from.
fn objective(ll: f64) -> f64 {
  if ll.is_finite() { -ll } else { f64::INFINITY }
}

/// The likelihood maximised by `localmin` over the family's τ range at θ = `theta_from_tau(τ)`,
/// kept where it beats the Kendall start `tau`; `None` when the start has no finite likelihood.
fn maximise<C: BivariateExt + Default>(
  tau: f64,
  u: &[f64],
  v: &[f64],
  pair: impl Fn(f64) -> PairCopula,
) -> Option<(PairCopula, f64)> {
  let copula = C::default();
  let at = |t: f64| copula.theta_from_tau(t).ok().map(&pair);
  let nll = |t: f64| at(t).map_or(f64::INFINITY, |p| objective(log_likelihood(&p, u, v)));
  let start = nll(tau);
  if !start.is_finite() {
    return None;
  }
  let (lo, hi) = tau_range(&copula);
  let optimum = localmin(lo, hi, SQRT_MACHEPS, SQRT_MACHEPS, &nll);
  let (t, cost) = if optimum.1 <= start {
    optimum
  } else {
    (tau, start)
  };
  Some((at(t)?, -cost))
}

/// Student t by maximum likelihood, ν by `localmin` on `(2, 50)` profiled over ρ; `None` past ν̂ =
/// 30, where Dißmann et al. (2013, §3.2) take the Gaussian instead.
fn student_t(u: &[f64], v: &[f64]) -> Option<PairCopula> {
  let copula = TCopula::default();
  let (lo, hi) = tau_range(&copula);
  let mut scores = Array1::from_elem(u.len(), (0.0, 0.0));
  let mut profile = |nu: f64| {
    let law = Law::new(nu);
    for (point, (&a, &b)) in scores.iter_mut().zip(u.iter().zip(v)) {
      *point = (law.quantile(a).value, law.quantile(b).value);
    }
    let nll = |t: f64| match copula.theta_from_tau(t) {
      Ok(rho) => {
        let density = TDensity::new(rho, nu);
        objective(scores.iter().map(|&(a, b)| density.ln_c(a, b)).sum())
      }
      Err(_) => f64::INFINITY,
    };
    localmin(lo, hi, SQRT_MACHEPS, SQRT_MACHEPS, nll)
  };
  // `localmin` returns the latest of its least values, which `inner` keeps the same way.
  let mut inner = (f64::NAN, f64::INFINITY);
  let (nu, value) = localmin(2.0, 50.0, 1e-3, 1e-3, |nu| {
    let (tau, value) = profile(nu);
    if value <= inner.1 {
      inner = (tau, value);
    }
    value
  });
  if nu > 30.0 || !value.is_finite() {
    return None;
  }
  Some(PairCopula::StudentT {
    rho: copula.theta_from_tau(inner.0).ok()?,
    nu,
  })
}

/// The criterion's best family on the pair, `None` if none fits; independence competes by its
/// score, without the optional Genest–Favre pre-test of Dißmann et al. (2013, §3.2).
fn select_pair(
  u: &[f64],
  v: &[f64],
  tau: f64,
  families: &[BivariateFamily],
  criterion: SelectionCriterion,
) -> Option<(PairCopula, BivariateFamily, f64, usize)> {
  let tau = tau.clamp(-0.99, 0.99);
  let penalty = match criterion {
    SelectionCriterion::Aic => 2.0,
    SelectionCriterion::Bic => (u.len() as f64).ln(),
  };
  let mut best: Option<(PairCopula, BivariateFamily, f64, usize, f64)> = None;
  for (i, &family) in families.iter().enumerate() {
    if families[..i].contains(&family) {
      continue;
    }
    let Some((pair, ll)) = estimate(family, u, v, tau) else {
      continue;
    };
    if !ll.is_finite() {
      continue;
    }
    let k = family.parameter_count();
    let score = -2.0 * ll + penalty * k as f64;
    if best.as_ref().is_none_or(|b| score < b.4) {
      best = Some((pair, family, ll, k, score));
    }
  }
  best.map(|(pair, family, ll, k, _)| (pair, family, ll, k))
}

/// `Unsupported` naming the data columns of the edge `a`–`b` given `given` that no family in
/// `families` represents.
fn unrepresented(a: usize, b: usize, given: &[usize], families: &[BivariateFamily]) -> CopulaError {
  let mut given = given.to_vec();
  given.sort_unstable();
  let given = if given.is_empty() {
    String::new()
  } else {
    format!(" given columns {given:?}")
  };
  CopulaError::Unsupported(format!(
    "no candidate family represents the edge between columns {} and {}{given}: {families:?}",
    a.min(b),
    a.max(b)
  ))
}

/// Maximum-weight D-vine path by Held–Karp up to eight variables, then by greedy extension.
fn dvine_order(tau: ArrayView2<f64>) -> Vec<usize> {
  if tau.nrows() <= 8 {
    heaviest_path(tau)
  } else {
    greedy_path(tau)
  }
}

/// Held–Karp: `weight[mask][j]` is the heaviest path through the columns in `mask` ending at `j`;
/// returned from its smaller end.
fn heaviest_path(tau: ArrayView2<f64>) -> Vec<usize> {
  let d = tau.nrows();
  let full = (1_usize << d) - 1;
  let mut weight = vec![f64::NEG_INFINITY; (full + 1) * d];
  let mut previous = vec![usize::MAX; (full + 1) * d];
  for j in 0..d {
    weight[(1 << j) * d + j] = 0.0;
  }
  for mask in 1..=full {
    for j in (0..d).filter(|&j| mask & (1 << j) != 0) {
      let w = weight[mask * d + j];
      for k in (0..d).filter(|&k| mask & (1 << k) == 0) {
        let (next, through) = ((mask | (1 << k)) * d + k, w + tau[(j, k)].abs());
        if through > weight[next] {
          weight[next] = through;
          previous[next] = j;
        }
      }
    }
  }
  let mut end = (0..d)
    .max_by(|&a, &b| weight[full * d + a].total_cmp(&weight[full * d + b]))
    .expect("d >= 1");
  let (mut path, mut mask) = (Vec::with_capacity(d), full);
  loop {
    path.push(end);
    let before = previous[mask * d + end];
    if before == usize::MAX {
      break;
    }
    mask &= !(1 << end);
    end = before;
  }
  if path[0] > path[d - 1] {
    path.reverse();
  }
  path
}

/// Extend the stronger end of the current path, starting from the strongest pair.
fn greedy_path(tau: ArrayView2<f64>) -> Vec<usize> {
  let d = tau.nrows();
  let mut best = (0, 1, 0.0_f64);
  for i in 0..d {
    for j in (i + 1)..d {
      if tau[(i, j)].abs() >= best.2 {
        best = (i, j, tau[(i, j)].abs());
      }
    }
  }
  let mut path = vec![best.0, best.1];
  let mut used = vec![false; d];
  used[best.0] = true;
  used[best.1] = true;
  while path.len() < d {
    let (head, tail) = (path[0], *path.last().expect("non-empty"));
    let mut candidate = (0usize, false, -1.0_f64);
    for k in 0..d {
      if used[k] {
        continue;
      }
      if tau[(head, k)].abs() > candidate.2 {
        candidate = (k, true, tau[(head, k)].abs());
      }
      if tau[(tail, k)].abs() > candidate.2 {
        candidate = (k, false, tau[(tail, k)].abs());
      }
    }
    used[candidate.0] = true;
    if candidate.1 {
      path.insert(0, candidate.0);
    } else {
      path.push(candidate.0);
    }
  }
  path
}

/// Keep each marginal contiguous for the pair likelihoods and the τ-b matrix.
fn check_vine_data(
  u: ArrayView2<f64>,
  families: &[BivariateFamily],
) -> Result<(Array2<f64>, Array2<f64>), CopulaError> {
  let d = u.ncols();
  if d < 2 {
    return Err(CopulaError::InvalidStructure(format!(
      "a vine needs dim >= 2, got {d}"
    )));
  }
  if u.nrows() < 10 {
    return Err(CopulaError::InsufficientData {
      needed: 10,
      got: u.nrows(),
    });
  }
  check_unit(u)?;
  check_open(u)?;
  if let Some(family) = families
    .iter()
    .find(|f| !BivariateFamily::VINE_CANDIDATES.contains(f))
  {
    return Err(CopulaError::Unsupported(format!(
      "the vine fitter cannot estimate {family:?}; the candidates are BivariateFamily::VINE_CANDIDATES"
    )));
  }
  let columns = u.t().as_standard_layout().into_owned();
  let tau = kendall_tau(columns.t())?;
  check_defined(tau.view())?;
  Ok((columns, tau))
}

/// Fits `structure` to `u`: `MarginalOutOfRange` off `[0, 1]`/NaN, `MarginalOnBoundary` at 0/1,
/// `Unsupported` off `VINE_CANDIDATES` or an unfit edge, `InvalidStructure` on a constant column.
pub fn fit_vine(
  u: ArrayView2<f64>,
  structure: VineStructure,
  families: &[BivariateFamily],
  criterion: SelectionCriterion,
) -> Result<VineFit, CopulaError> {
  let (vine, summary) = match structure {
    VineStructure::DVine => fit_dvine(u, families, criterion).map(|(v, s)| (RVine::D(v), s))?,
    VineStructure::CVine => fit_cvine(u, families, criterion).map(|(v, s)| (RVine::C(v), s))?,
  };
  Ok(VineFit {
    vine,
    families: summary.families,
    log_likelihood: summary.log_likelihood,
    parameter_count: summary.parameter_count,
    aic: summary.aic,
    bic: summary.bic,
  })
}

pub(crate) fn fit_dvine(
  u: ArrayView2<f64>,
  families: &[BivariateFamily],
  criterion: SelectionCriterion,
) -> Result<(DVine, FitSummary), CopulaError> {
  let (mut left, tau) = check_vine_data(u, families)?;
  let (n, d) = u.dim();
  let order = dvine_order(tau.view());
  // Only interior endpoints need a second direction. Tree zero reads both ends from the data.
  let mut right = Array2::<f64>::zeros((d - 2, n));
  let mut trees = Vec::with_capacity(d - 1);
  let mut chosen = Vec::with_capacity(d - 1);
  let (mut ll_total, mut k_total) = (0.0, 0usize);
  for m in 0..d - 1 {
    let edges = d - 1 - m;
    let mut tree = Vec::with_capacity(edges);
    let mut tree_families = Vec::with_capacity(edges);
    for i in 0..edges {
      let j = i + m + 1;
      let (a, b) = (order[i], order[j]);
      let x = left.row(a).to_slice().unwrap();
      let y = if m == 0 {
        left.row(b)
      } else {
        right.row(j - 2)
      };
      let y = y.to_slice().unwrap();
      let start = if m == 0 { tau[(a, b)] } else { tau_of(x, y) };
      let (pair, family, ll, k) = select_pair(x, y, start, families, criterion)
        .ok_or_else(|| unrepresented(a, b, &order[i + 1..j], families))?;
      ll_total += ll;
      k_total += k;
      tree.push(pair);
      tree_families.push(family);
      // Traverse left to right so the next edge still sees its original left endpoint.
      for t in 0..n {
        let x = left[(a, t)];
        let y = if m == 0 {
          left[(b, t)]
        } else {
          right[(j - 2, t)]
        };
        if i + 1 < edges {
          left[(a, t)] = pair.partial_derivative(x, y);
        }
        if i > 0 {
          right[(j - 2, t)] = pair.partial_derivative(y, x);
        }
      }
    }
    trees.push(tree);
    chosen.push(tree_families);
  }
  let vine = DVine::new(d, trees)?.with_order(order);
  Ok((vine, FitSummary::new(chosen, ll_total, k_total, n as f64)))
}

/// The variable with the largest total |τ| to the others.
fn strongest(tau: ArrayView2<f64>) -> usize {
  let k = tau.nrows();
  let strength = |i: usize| {
    (0..k)
      .filter(|&j| j != i)
      .map(|j| tau[(i, j)].abs())
      .sum::<f64>()
  };
  (0..k)
    .max_by(|&a, &b| strength(a).total_cmp(&strength(b)))
    .expect("non-empty")
}

/// Keep the original column numbers for a degenerate conditional margin.
fn conditional_tau(
  values: &Array2<f64>,
  active: &[usize],
  given: &[usize],
) -> Result<Array2<f64>, CopulaError> {
  let mut tau = Array2::eye(active.len());
  for i in 0..active.len() {
    for j in i + 1..active.len() {
      let t = kendall_tau_b(values.row(active[i]), values.row(active[j]))?;
      tau[(i, j)] = t;
      tau[(j, i)] = t;
    }
  }
  if let Some(culprits) = undefined_columns(tau.view()) {
    let columns = culprits.iter().map(|&c| active[c]).collect::<Vec<_>>();
    return Err(undefined_tau_b(
      &columns,
      &format!(" given columns {given:?}"),
    ));
  }
  Ok(tau)
}

pub(crate) fn fit_cvine(
  u: ArrayView2<f64>,
  families: &[BivariateFamily],
  criterion: SelectionCriterion,
) -> Result<(CVine, FitSummary), CopulaError> {
  let (mut values, mut tau) = check_vine_data(u, families)?;
  let (n, d) = u.dim();
  let mut active = (0..d).collect::<Vec<_>>();
  let mut order = Vec::with_capacity(d);
  let mut tree_entries = Vec::with_capacity(d - 1);
  let (mut ll_total, mut k_total) = (0.0, 0usize);
  while active.len() > 1 {
    let root = strongest(tau.view());
    let current = active[root];
    let mut entries = Vec::with_capacity(active.len() - 1);
    for (i, &j) in active.iter().enumerate() {
      if i == root {
        continue;
      }
      let (x, mut y) = values.multi_slice_mut((ndarray::s![current, ..], ndarray::s![j, ..]));
      let (a, b) = (x.as_slice().unwrap(), y.as_slice().unwrap());
      let (pair, family, ll, k) = select_pair(a, b, tau[(root, i)], families, criterion)
        .ok_or_else(|| unrepresented(current, j, &order, families))?;
      ll_total += ll;
      k_total += k;
      if active.len() > 2 {
        y.zip_mut_with(&x, |a, &b| *a = pair.partial_derivative(*a, b));
      }
      entries.push((j, pair, family));
    }
    tree_entries.push(entries);
    order.push(active.remove(root));
    if active.len() > 1 {
      tau = conditional_tau(&values, &active, &order)?;
    }
  }
  order.push(active[0]);
  // CVine stores a tree's edges in the final variable order.
  let mut position = vec![0usize; d];
  for (k, &j) in order.iter().enumerate() {
    position[j] = k;
  }
  let mut trees: Vec<Vec<PairCopula>> = Vec::with_capacity(d - 1);
  let mut chosen: Vec<Vec<BivariateFamily>> = Vec::with_capacity(d - 1);
  for mut entries in tree_entries {
    entries.sort_by_key(|(j, ..)| position[*j]);
    trees.push(entries.iter().map(|(_, pair, _)| *pair).collect());
    chosen.push(entries.iter().map(|(.., family)| *family).collect());
  }
  let vine = CVine::new(d, trees)?.with_order(order);
  Ok((vine, FitSummary::new(chosen, ll_total, k_total, n as f64)))
}

#[cfg(test)]
mod tests;
