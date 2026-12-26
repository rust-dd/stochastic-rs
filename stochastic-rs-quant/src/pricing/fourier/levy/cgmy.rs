//! The CGMY model, its exponent continuous through the poles of `Γ(−Y)` at `Y = 0` and `Y = 1`.

use num_complex::Complex64;
use stochastic_rs_distributions::special::expm1_over;
use stochastic_rs_distributions::special::gamma;

use crate::error::check_positive;
use crate::pricing::fourier::Cumulants;
use crate::pricing::fourier::FourierModelExt;
use crate::pricing::fourier::expm1_over_complex;

/// Within this of `Y = 0` or `Y = 1` the bracket is of order the distance and Theorem 1 loses the
/// digits `Γ(−Y)` multiplies back; an mpmath scan finds both forms within 1e-11 at the edge.
const POLE_BAND: f64 = 0.1;

/// CGMY model for Fourier pricing, continuous through `Y = 0` (variance gamma) and `Y = 1`, the
/// poles of `Γ(−Y)`; its chf and cumulants are NaN at `Y ≥ 2`, where (7) is no Lévy density.
///
/// $$
/// \psi(\xi)=C\Gamma(-Y)\bigl\[(M-i\xi)^Y-M^Y+(G+i\xi)^Y-G^Y\bigr\],\quad
/// \psi\big|_{Y=0}=-C\ln\bigl\[(1-\tfrac{i\xi}{M})(1+\tfrac{i\xi}{G})\bigr\],
/// $$
///
/// $$
/// \psi\big|_{Y=1}=C\bigl\[(M-i\xi)\ln(M-i\xi)-M\ln M+(G+i\xi)\ln(G+i\xi)-G\ln G\bigr\]
/// $$
///
/// Reference: Carr et al. (2002), J. Bus. 75(2), Thm. 1 and eqs. (7)–(10), DOI 10.1086/338705
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CgmyFourier {
  pub(crate) c: f64,
  pub(crate) g: f64,
  pub(crate) m: f64,
  pub(crate) y: f64,
}

/// Theorem 1's bracket, or beside `Y = 0` and `Y = 1` the same sums of `(w^Y − 1)/Y` and
/// `(w^Y − w)/(Y − 1)` through `expm1(z)/z`, which `−CΓ(1 − Y)` and `CΓ(2 − Y)/Y` multiply.
#[derive(Clone, Copy)]
enum Form {
  Power,
  BesideZero,
  BesideOne,
}

impl CgmyFourier {
  /// Panics unless all inputs are finite, C and G are positive, Y < 2 and M > 1
  /// (M = 1 is also allowed for Y > 0).
  pub fn new(c: f64, g: f64, m: f64, y: f64) -> Self {
    check_positive("c", c);
    check_positive("g", g);
    assert!(
      y.is_finite() && y < 2.0,
      "y must satisfy `y.is_finite() && y < 2.0`, got y = {y:?}"
    );
    assert!(
      m.is_finite() && (m > 1.0 || (m == 1.0 && y > 0.0)),
      "m must satisfy `m.is_finite() && (m > 1.0 || (m == 1.0 && y > 0.0))`, got m = {m:?}, y = {y:?}"
    );
    Self { c, g, m, y }
  }

  checked_inputs! {
    /// Overall intensity scale of the Lévy density.
    c: f64 => with_c,
    /// Tempering rate of the negative-jump tail.
    g: f64 => with_g,
    /// Tempering rate of the positive-jump tail.
    m: f64 => with_m,
    /// Activity exponent controlling small jumps.
    y: f64 => with_y,
  }

  fn form(&self) -> Form {
    if self.y.abs() < POLE_BAND {
      Form::BesideZero
    } else if (self.y - 1.0).abs() < POLE_BAND {
      Form::BesideOne
    } else {
      Form::Power
    }
  }

  fn scale(&self, form: Form) -> f64 {
    let y = self.y;
    if y >= 2.0 {
      return f64::NAN;
    }
    self.c
      * match form {
        Form::Power => gamma(-y),
        Form::BesideZero => -gamma(1.0 - y),
        Form::BesideOne => gamma(2.0 - y) / y,
      }
  }

  fn term(&self, form: Form, w: Complex64) -> Complex64 {
    if w == Complex64::new(0.0, 0.0) {
      return Complex64::from(self.real_term(form, 0.0));
    }
    match form {
      Form::Power => w.powf(self.y),
      Form::BesideZero => {
        let ln = w.ln();
        ln * expm1_over_complex(self.y * ln)
      }
      Form::BesideOne => {
        let ln = w.ln();
        w * ln * expm1_over_complex((self.y - 1.0) * ln)
      }
    }
  }

  fn real_term(&self, form: Form, x: f64) -> f64 {
    match form {
      Form::Power => x.powf(self.y),
      Form::BesideZero => pow_m1_over(x, self.y),
      // `(x^Y − x)/(Y − 1)` is 0 at `x = 0`, where `x ln x` is `0·∞`.
      Form::BesideOne if x == 0.0 => 0.0,
      Form::BesideOne => x * x.ln() * expm1_over((self.y - 1.0) * x.ln()),
    }
  }

  /// `ψ(ξ)`; each side's two terms are differenced first, which keeps a small `ξ`'s digits.
  fn exponent(&self, form: Form, scale: f64, xi: Complex64) -> Complex64 {
    let i = Complex64::i();
    let rise = self.term(form, self.m - i * xi) - self.real_term(form, self.m);
    let fall = self.term(form, self.g + i * xi) - self.real_term(form, self.g);
    scale * (rise + fall)
  }

  /// Martingale drift `ω = −ψ(−i)`, which sets `E[e^{X_t}] = 1`.
  fn compensator(&self, form: Form, scale: f64) -> f64 {
    let rise = self.real_term(form, self.m - 1.0) - self.real_term(form, self.m);
    let fall = self.real_term(form, self.g + 1.0) - self.real_term(form, self.g);
    -scale * (rise + fall)
  }

  /// `E[X₁] = CΓ(1 − Y)(M^{Y−1} − G^{Y−1})`, `C ln(G/M)` at `Y = 1`; beside it, the difference
  /// over `Y − 1` through `expm1(z)/z`, times `−CΓ(2 − Y)`.
  fn jump_mean(&self, form: Form) -> f64 {
    let (c, y) = (self.c, self.y);
    if matches!(form, Form::BesideOne) {
      -c * gamma(2.0 - y) * (pow_m1_over(self.m, y - 1.0) - pow_m1_over(self.g, y - 1.0))
    } else {
      c * gamma(1.0 - y) * (self.m.powf(y - 1.0) - self.g.powf(y - 1.0))
    }
  }
}

/// `(x^z − 1)/z` as `ln x·expm1(z ln x)/(z ln x)`, which at `x = 0` is `∞·0`: there its limit.
fn pow_m1_over(x: f64, z: f64) -> f64 {
  if x == 0.0 {
    return (x.powf(z) - 1.0) / z;
  }
  x.ln() * expm1_over(z * x.ln())
}

impl FourierModelExt for CgmyFourier {
  fn chf(&self, t: f64, xi: Complex64) -> Complex64 {
    let form = self.form();
    let scale = self.scale(form);
    let omega = self.compensator(form, scale);
    let i = Complex64::i();
    (i * xi * omega * t + self.exponent(form, scale, xi) * t).exp()
  }

  fn cumulants(&self, t: f64) -> Cumulants {
    let (c, y) = (self.c, self.y);
    if y >= 2.0 {
      return Cumulants {
        c1: f64::NAN,
        c2: f64::NAN,
        c4: Some(f64::NAN),
      };
    }
    let form = self.form();
    let omega = self.compensator(form, self.scale(form));
    Cumulants {
      c1: (self.jump_mean(form) + omega) * t,
      c2: c * gamma(2.0 - y) * (self.m.powf(y - 2.0) + self.g.powf(y - 2.0)) * t,
      c4: Some(c * gamma(4.0 - y) * (self.m.powf(y - 4.0) + self.g.powf(y - 4.0)) * t),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::pricing::fourier::VarianceGammaFourier;
  use crate::traits::ModelPricer;

  fn cgmy(c: f64, y: f64) -> CgmyFourier {
    CgmyFourier {
      c,
      g: 5.0,
      m: 10.0,
      y,
    }
  }

  /// mpmath's 40-digit `chf(1, 1)`: the variance gamma limit at `Y = 0` (`C = 1`), the `Y = 1`
  /// limit (`C = 0.3`), Theorem 1 beside them and at the bands' edges.
  #[test]
  fn cgmy_chf_is_its_closed_form_at_and_around_y_zero_and_one() {
    let failures = [
      (1.0, 0.0, 0.9755038735406497, -0.020260095215477447),
      (1.0, 1e-9, 0.9755038735078743, -0.020260095244618255),
      (1.0, -1e-9, 0.975503873573425, -0.02026009518633664),
      (1.0, 1e-7, 0.975503870263111, -0.020260098129558483),
      (1.0, -1e-7, 0.9755038768181877, -0.020260092301396956),
      (1.0, 0.1, 0.9718952666036593, -0.023467482933650682),
      (1.0, -0.1, 0.9784968609368105, -0.017599259345038934),
      (0.3, 1.0, 0.955357104216641, -0.040366309789480144),
      (0.3, 0.999999999, 0.9553571043246998, -0.04036630969249953),
      (0.3, 1.000000001, 0.9553571041085822, -0.04036630988646076),
      (0.3, 0.9999999, 0.955357115022522, -0.040366300091420136),
      (0.3, 1.0000001, 0.9553570934107566, -0.04036631948754303),
      (0.3, 0.999, 0.9554649939686529, -0.040269472599604714),
      (0.3, 1.001, 0.9552488758829416, -0.0404634341593979),
      (0.3, 0.9, 0.9646638904204468, -0.03195352170040752),
      (0.3, 1.1, 0.9426147982310477, -0.05168312619356501),
    ]
    .into_iter()
    .filter_map(|(c, y, re, im)| {
      let got = cgmy(c, y).chf(1.0, Complex64::new(1.0, 0.0));
      let off = (got - Complex64::new(re, im)).norm();
      let held = off < 1e-13;
      (!held).then(|| format!("Y = {y}: {got} is {off:e} off"))
    })
    .collect::<Vec<_>>();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
  }

  /// `c1 = t(ω + E[X₁])`, the law's mean, by mpmath's closed forms at 40 digits.
  #[test]
  fn cgmy_c1_is_the_mean_of_its_law_through_the_poles() {
    let failures = [
      (1.0, 0.0, -0.023038958863871674),
      (1.0, 1e-9, -0.02303895889579453),
      (1.0, -1e-9, -0.02303895883194882),
      (1.0, 1e-7, -0.023038962056157374),
      (1.0, -1e-7, -0.02303895567158658),
      (1.0, 0.1, -0.026559068972498153),
      (1.0, -0.1, -0.02012794415925404),
      (0.3, 1.0, -0.043705409952987315),
      (0.3, 0.999999999, -0.043705409845458745),
      (0.3, 1.000000001, -0.04370541006051589),
      (0.3, 0.9999999, -0.043705399200131806),
      (0.3, 1.0000001, -0.04370542070584624),
      (0.3, 0.999, -0.043598051197766455),
      (0.3, 1.001, -0.0438131087800522),
      (0.3, 0.9, -0.03445668988506707),
      (0.3, 1.1, -0.056405910179466494),
      (0.1, 1.999999999, -99999991.47117215),
    ]
    .into_iter()
    .filter_map(|(c, y, want)| {
      let got = cgmy(c, y).cumulants(1.0).c1;
      let held = (got - want).abs() < 1e-12 * want.abs();
      (!held).then(|| format!("Y = {y}: c1 = {got}, mpmath {want}"))
    })
    .collect::<Vec<_>>();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
  }

  /// At `Y = 0` CGMY is variance gamma with `C = 1/ν`, `G = 1/η₋` and `M = 1/η₊`, where
  /// `η₊ − η₋ = θν` and `η₊η₋ = σ²ν/2`: Carr et al. (2002), eqs. (8)–(10).
  #[test]
  fn cgmy_at_y_zero_is_variance_gamma() {
    let vg = VarianceGammaFourier {
      sigma: 0.2,
      theta: -0.1,
      nu: 1.0,
    };
    for xi in [(1.0, 0.0), (5.0, -0.5), (30.0, 0.0)].map(|(re, im)| Complex64::new(re, im)) {
      let (got, want) = (cgmy(1.0, 0.0).chf(1.0, xi), vg.chf(1.0, xi));
      assert!((got - want).norm() < 1e-14, "chf({xi}): {got} vs {want}");
    }
    let got = cgmy(1.0, 0.0).price_call(100.0, 90.0, 0.03, 0.01, 1.0);
    let want = vg.price_call(100.0, 90.0, 0.03, 0.01, 1.0);
    assert!((got - want).abs() < 1e-12, "call {got} vs {want}");
  }

  /// At `M = 1` the compensator's `M − 1` is zero, and at `G = 0` a term of the exponent and of
  /// the mean: inside the bands each takes Theorem 1's value there, mpmath's at 40 digits.
  #[test]
  fn cgmy_holds_its_terms_at_a_zero_argument_beside_the_poles() {
    let failures = [
      (
        0.3,
        5.0,
        1.0,
        0.95,
        -0.3326556624513027,
        [0.7992108160619774, -0.3108081877676748],
      ),
      (
        0.3,
        5.0,
        1.0,
        1.05,
        -0.3262990581230094,
        [0.7882908155758402, -0.29972743262869195],
      ),
      (
        1.0,
        5.0,
        1.0,
        0.05,
        -19.61644370910457,
        [0.3914186219568815, -0.5731136074353361],
      ),
      (
        0.3,
        0.0,
        10.0,
        1.05,
        -5.911956814094089,
        [0.6185085256236682, -0.022681775426544846],
      ),
    ]
    .into_iter()
    .filter_map(|(c, g, m, y, c1, [re, im])| {
      let model = CgmyFourier { c, g, m, y };
      let got = (
        model.cumulants(1.0).c1,
        model.chf(1.0, Complex64::new(1.0, 0.0)),
      );
      let held =
        (got.0 - c1).abs() < 1e-12 * c1.abs() && (got.1 - Complex64::new(re, im)).norm() < 1e-13;
      (!held).then(|| {
        format!(
          "(G, M, Y) = ({g}, {m}, {y}): c1 {}, chf {} vs {c1}, {re} {im}i",
          got.0, got.1
        )
      })
    })
    .collect::<Vec<_>>();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
  }

  /// Beside `Y = 2` the exponent is of order `1e8`, read over `t = 1e-9` against mpmath; from
  /// `Y = 2` on (7) is no Lévy density, and the chf and the cumulants are NaN.
  #[test]
  fn cgmy_holds_its_exponent_beside_y_two_and_is_nan_from_two_on() {
    let got = cgmy(0.1, 1.999999999).chf(1e-9, Complex64::new(1.0, 0.0));
    let want = Complex64::new(0.9003170082932909, -0.09033300404260598);
    assert!((got - want).norm() < 1e-12, "{got} vs {want}");
    for y in [2.0, 2.5, f64::NAN] {
      let c = cgmy(0.1, y).cumulants(1.0);
      let chf = cgmy(0.1, y).chf(1.0, Complex64::new(1.0, 0.0));
      let nan = c.c1.is_nan() && c.c2.is_nan() && c.c4.is_some_and(f64::is_nan);
      assert!(nan && chf.is_nan(), "Y = {y}: {c:?}, chf {chf}");
    }
  }
}
