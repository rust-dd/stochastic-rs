use super::*;

impl<T: FloatExt> VolatilitySpec<T> {
  pub(super) fn encode(&self) -> (u32, [T; PARAM_SLOTS]) {
    use families::Family;
    match *self {
      Self::Sabr {
        beta,
        rho,
        nu,
        half_nu_sq,
      } => (Family::Sabr.code(), pad([beta, rho, nu, half_nu_sq])),
      Self::Bergomi {
        r,
        nu,
        half_nu_sq,
        v0_sq,
        rho,
      } => (Family::Bergomi.code(), pad([r, nu, half_nu_sq, v0_sq, rho])),
      Self::Garch { omega, alpha, beta } => (Family::Garch.code(), pad([omega, alpha, beta])),
      Self::ThresholdGarch {
        omega,
        alpha,
        gamma,
        beta,
      } => (
        Family::ThresholdGarch.code(),
        pad([omega, alpha, gamma, beta]),
      ),
      Self::ExponentialGarch {
        omega,
        alpha,
        gamma,
        beta,
        e_abs_z,
      } => (
        Family::ExponentialGarch.code(),
        pad([omega, alpha, gamma, beta, e_abs_z]),
      ),
      Self::DynamicSabr => (Family::DynamicSabr.code(), pad([])),
      Self::WuZhang {
        boundary,
        alpha,
        beta,
        nu,
        lambda,
      } => (
        Family::WuZhang.code(),
        pad([alpha, beta, nu, lambda, boundary.device_code()]),
      ),
      Self::GaussianPolynomialVolatility { coefficients } => (
        Family::GaussianPolynomialVolatility.code(),
        pad(coefficients),
      ),
      Self::RoughBergomiMemory {
        r,
        a,
        v0sq,
        residual_sd,
        rho,
      } => (
        Family::RoughBergomiMemory.code(),
        pad([r, a, v0sq, residual_sd, rho]),
      ),
      Self::StochasticVolatilityCgmy {
        rate0,
        inv_alpha,
        lambda_plus,
        lambda_minus,
        bcoef,
        twoc,
        ek,
        rho,
        gcut,
        cnorm,
        gamma2,
        kappa1,
      } => (
        Family::StochasticVolatilityCgmy.code(),
        pad([
          rate0,
          inv_alpha,
          lambda_plus,
          lambda_minus,
          bcoef,
          twoc,
          ek,
          rho,
          gcut,
          cnorm,
          gamma2,
          kappa1,
        ]),
      ),
      Self::WishartTwo {
        m,
        theta,
        theta_inv,
        two,
      } => {
        let mut values = [T::zero(); 13];
        values[..4].copy_from_slice(&m);
        values[4..8].copy_from_slice(&theta);
        values[8..12].copy_from_slice(&theta_inv);
        values[12] = two;
        (Family::WishartTwo.code(), pad(values))
      }
    }
  }
}
