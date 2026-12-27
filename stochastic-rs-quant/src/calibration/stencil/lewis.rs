//! Lewis quadrature at a finite-difference point, sharing frequencies within one expiry.
//! Reference: Lewis (2001), SSRN 282110, DOI 10.2139/ssrn.282110

use std::cell::RefCell;
use std::collections::HashMap;

use ndarray::Array1;
use ndarray::Array2;
use ndarray::Axis;
use ndarray::parallel::prelude::*;
use num_complex::Complex64;

use crate::OptionQuote;
use crate::OptionType;
use crate::calibration::clip_negative;
use crate::pricing::cf_quadrature::Rule;
use crate::pricing::cf_quadrature::Walk;
use crate::pricing::fourier::Cumulants;
use crate::pricing::fourier::FourierModelExt;
use crate::pricing::fourier::LewisPricer;

pub(crate) struct LewisRules<'a> {
  quotes: &'a [OptionQuote],
  order: Vec<usize>,
  rules: Vec<Vec<Rule>>,
  s: f64,
  r: f64,
  q: f64,
}

impl<'a> LewisRules<'a> {
  pub(crate) fn new(
    quotes: &'a [OptionQuote],
    s: f64,
    r: f64,
    q: f64,
    record: impl Fn(&OptionQuote, &mut Walk<'_, Rule>) -> f64,
  ) -> Self {
    let rules = quotes
      .iter()
      .map(|quote| {
        let mut rules = Vec::new();
        record(quote, &mut Walk::Record(&mut rules));
        rules
      })
      .collect();
    let mut order = (0..quotes.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&i| quotes[i].tau.to_bits());
    Self {
      quotes,
      order,
      rules,
      s,
      r,
      q,
    }
  }

  /// A column keeps its own stencil, so a one-sided bump never shares a model with another.
  pub(crate) fn jacobian(
    &self,
    width: usize,
    column: impl Fn(usize) -> Array1<f64> + Sync,
  ) -> Array2<f64> {
    let mut jacobian = Array2::zeros((self.quotes.len(), width));
    jacobian
      .axis_iter_mut(Axis(1))
      .into_par_iter()
      .enumerate()
      .for_each(|(j, mut out)| {
        out.assign(&column(j));
      });
    jacobian
  }

  pub(crate) fn replay(
    &self,
    model: &dyn FourierModelExt,
    residual: impl Fn(usize, f64) -> f64,
  ) -> Array1<f64> {
    let mut out = Array1::zeros(self.quotes.len());
    let mut expiry = Expiry {
      model,
      values: RefCell::default(),
      shared: false,
    };
    let tau = |i: usize| self.quotes[i].tau;
    for group in self
      .order
      .chunk_by(|&i, &j| tau(i).to_bits() == tau(j).to_bits())
    {
      expiry.values.get_mut().clear();
      expiry.shared = group.len() > 1;
      for &i in group {
        let quote = &self.quotes[i];
        let (k, t) = (quote.strike, quote.tau);
        let mut walk = Walk::Replay(self.rules[i].iter());
        let call = LewisPricer::price_call_walk(&expiry, self.s, k, self.r, self.q, t, &mut walk);
        let price = match quote.option_type {
          OptionType::Call => call,
          OptionType::Put => {
            clip_negative(call - self.s * (-self.q * t).exp() + k * (-self.r * t).exp())
          }
        };
        out[i] = residual(i, price);
      }
    }
    out
  }
}

struct Expiry<'a> {
  model: &'a dyn FourierModelExt,
  values: RefCell<HashMap<u64, Complex64>>,
  shared: bool,
}

impl FourierModelExt for Expiry<'_> {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let at = || self.model.chf(t, xi);
    if !self.shared || xi.im != -0.5 {
      return at();
    }
    let mut values = self.values.borrow_mut();
    // Bound a long oscillatory tail even if every strike visits different frequencies.
    if values.len() >= 4096 {
      return values.get(&xi.re.to_bits()).copied().unwrap_or_else(at);
    }
    *values.entry(xi.re.to_bits()).or_insert_with(at)
  }

  fn cumulants(&self, t: f64) -> Cumulants {
    self.model.cumulants(t)
  }
}

#[cfg(test)]
mod tests {
  use std::cell::Cell;

  use super::*;
  use crate::pricing::fourier::BsmFourier;

  struct Counted {
    model: BsmFourier,
    calls: Cell<usize>,
  }

  impl FourierModelExt for Counted {
    fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
      self.calls.set(self.calls.get() + 1);
      self.model.chf(t, xi)
    }

    fn cumulants(&self, t: f64) -> Cumulants {
      self.model.cumulants(t)
    }
  }

  #[test]
  fn interleaved_expiries_share_exact_frequencies_only_within_a_bump() {
    let (s, r, q) = (100.0, 0.03, 0.01);
    let quotes = [
      OptionQuote::new(95.0, 0.5, 1.0, OptionType::Call),
      OptionQuote::new(110.0, 1.0, 2.0, OptionType::Put),
      OptionQuote::new(95.0, 0.5, 3.0, OptionType::Put),
      OptionQuote::new(95.0, 0.5_f64.next_up(), 4.0, OptionType::Call),
      OptionQuote::new(100.0, 1.0, 5.0, OptionType::Call),
    ];
    let at = BsmFourier::new(0.2);
    let rules = LewisRules::new(&quotes, s, r, q, |quote, walk| {
      LewisPricer::price_call_walk(&at, s, quote.strike, r, q, quote.tau, walk)
    });
    for sigma in [0.19, 0.21, 0.19] {
      let model = Counted {
        model: BsmFourier::new(sigma),
        calls: Cell::new(0),
      };
      let got = rules.replay(&model, |i, p| p - quotes[i].price);
      let cached = model.calls.replace(0);
      for (i, quote) in quotes.iter().enumerate() {
        let (k, t) = (quote.strike, quote.tau);
        let mut walk = Walk::Replay(rules.rules[i].iter());
        let call = LewisPricer::price_call_walk(&model, s, k, r, q, t, &mut walk);
        let price = match quote.option_type {
          OptionType::Call => call,
          OptionType::Put => clip_negative(call - s * (-q * t).exp() + k * (-r * t).exp()),
        };
        assert_eq!(got[i].to_bits(), (price - quote.price).to_bits());
      }
      assert!(cached < model.calls.get());
    }
  }
}
