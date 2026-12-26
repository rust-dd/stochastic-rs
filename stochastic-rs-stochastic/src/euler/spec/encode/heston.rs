use super::*;

impl<T: FloatExt> HestonSpec<T> {
  pub(super) fn encode(&self) -> (u32, [T; PARAM_SLOTS]) {
    use families::Family;
    match *self {
      Self::Heston {
        mu,
        kappa,
        theta,
        sigma,
        rho,
        pow_v,
      } => (
        Family::Heston.code(),
        pad([mu, kappa, theta, sigma, rho, pow_v]),
      ),
      Self::HestonReflected {
        mu,
        kappa,
        theta,
        sigma,
        rho,
        pow_v,
      } => (
        Family::HestonReflected.code(),
        pad([mu, kappa, theta, sigma, rho, pow_v]),
      ),
      Self::LogHeston {
        drift,
        kappa,
        theta,
        xi,
        rho,
      } => (
        Family::LogHeston.code(),
        pad([drift, kappa, theta, xi, rho]),
      ),
      Self::LogHestonReflected {
        drift,
        kappa,
        theta,
        xi,
        rho,
      } => (
        Family::LogHestonReflected.code(),
        pad([drift, kappa, theta, xi, rho]),
      ),
      Self::DoubleHeston {
        mu,
        kappa1,
        theta1,
        sigma1,
        rho1,
        kappa2,
        theta2,
        sigma2,
        rho2,
      } => (
        Family::DoubleHeston.code(),
        pad([
          mu, kappa1, theta1, sigma1, rho1, kappa2, theta2, sigma2, rho2,
        ]),
      ),
      Self::DoubleHestonReflected {
        mu,
        kappa1,
        theta1,
        sigma1,
        rho1,
        kappa2,
        theta2,
        sigma2,
        rho2,
      } => (
        Family::DoubleHestonReflected.code(),
        pad([
          mu, kappa1, theta1, sigma1, rho1, kappa2, theta2, sigma2, rho2,
        ]),
      ),
      Self::StochasticCorrelationHeston {
        boundary,
        kappa_r,
        mu_r,
        sigma_r,
        kappa_v,
        mu_v,
        sigma_v,
        r,
        rho2,
      } => (
        Family::StochasticCorrelationHeston.code(),
        pad([
          kappa_r,
          mu_r,
          sigma_r,
          kappa_v,
          mu_v,
          sigma_v,
          r,
          rho2,
          boundary.device_code(),
        ]),
      ),
      Self::TwoAssetHeston {
        mu1,
        mu2,
        kappa1,
        theta1,
        sigma1,
        kappa2,
        theta2,
        sigma2,
        l11,
        l21,
        l22,
        l31,
        l32,
        l33,
        l41,
        l42,
        l43,
        l44,
      } => (
        Family::TwoAssetHeston.code(),
        pad([
          mu1, mu2, kappa1, theta1, sigma1, kappa2, theta2, sigma2, l11, l21, l22, l31, l32, l33,
          l41, l42, l43, l44,
        ]),
      ),
      Self::TwoAssetHestonReflected {
        mu1,
        mu2,
        kappa1,
        theta1,
        sigma1,
        kappa2,
        theta2,
        sigma2,
        l11,
        l21,
        l22,
        l31,
        l32,
        l33,
        l41,
        l42,
        l43,
        l44,
      } => (
        Family::TwoAssetHestonReflected.code(),
        pad([
          mu1, mu2, kappa1, theta1, sigma1, kappa2, theta2, sigma2, l11, l21, l22, l31, l32, l33,
          l41, l42, l43, l44,
        ]),
      ),
      Self::BatesJump {
        drift_c,
        alpha,
        beta,
        sigma,
        rho,
      } => (
        Family::BatesJump.code(),
        pad([drift_c, alpha, beta, sigma, rho]),
      ),
      Self::BatesJumpReflected {
        drift_c,
        alpha,
        beta,
        sigma,
        rho,
      } => (
        Family::BatesJumpReflected.code(),
        pad([drift_c, alpha, beta, sigma, rho]),
      ),
      Self::AndersenQe {
        theta,
        e_kd,
        c1,
        c2,
        k0,
        k1,
        k2,
        k34,
        mu,
      } => (
        Family::AndersenQe.code(),
        pad([theta, e_kd, c1, c2, k0, k1, k2, k34, mu]),
      ),
      Self::KouJumpHeston {
        drift_c,
        kappa,
        theta,
        sigma_v,
        rho,
      } => (
        Family::KouJumpHeston.code(),
        pad([drift_c, kappa, theta, sigma_v, rho]),
      ),
      Self::KouJumpHestonReflected {
        drift_c,
        kappa,
        theta,
        sigma_v,
        rho,
      } => (
        Family::KouJumpHestonReflected.code(),
        pad([drift_c, kappa, theta, sigma_v, rho]),
      ),
      Self::LiftedHeston { mu, kappa, nu, rho } => {
        (Family::LiftedHeston.code(), pad([mu, kappa, nu, rho]))
      }
      Self::RiemannLiouvilleHeston {
        mu,
        kappa,
        theta,
        nu,
        rho,
        cell_mean,
        correlation,
        bridge,
      } => (
        Family::RiemannLiouvilleHeston.code(),
        pad([mu, kappa, theta, nu, rho, cell_mean, correlation, bridge]),
      ),
      Self::Bates1996 {
        drift_c,
        alpha,
        beta,
        sigma,
        rho,
      } => (
        Family::Bates1996.code(),
        pad([drift_c, alpha, beta, sigma, rho]),
      ),
      Self::Bates1996Reflected {
        drift_c,
        alpha,
        beta,
        sigma,
        rho,
      } => (
        Family::Bates1996Reflected.code(),
        pad([drift_c, alpha, beta, sigma, rho]),
      ),
      Self::RoughHestonMemory {
        mu,
        theta,
        ek,
        nu,
        c1,
        c2,
        inv_g,
        rho,
      } => (
        Family::RoughHestonMemory.code(),
        pad([mu, theta, ek, nu, c1, c2, inv_g, rho]),
      ),
      Self::FractionalBatesMemory {
        mu_c,
        theta,
        ek,
        xi,
        inv_g,
        rho,
      } => (
        Family::FractionalBatesMemory.code(),
        pad([mu_c, theta, ek, xi, inv_g, rho]),
      ),
      Self::HestonSlv {
        boundary,
        mu,
        kappa,
        theta,
        sigma,
        rho,
      } => (
        Family::HestonSlv.code(),
        pad([mu, kappa, theta, sigma, rho, boundary.device_code()]),
      ),
      Self::HestonFullTruncation(p) => (Family::HestonFullTruncation.code(), pad(p)),
      Self::LogHestonFullTruncation(p) => (Family::LogHestonFullTruncation.code(), pad(p)),
      Self::DoubleHestonFullTruncation(p) => (Family::DoubleHestonFullTruncation.code(), pad(p)),
      Self::TwoAssetHestonFullTruncation(p) => {
        (Family::TwoAssetHestonFullTruncation.code(), pad(p))
      }
      Self::BatesJumpFullTruncation(p) => (Family::BatesJumpFullTruncation.code(), pad(p)),
      Self::Bates1996FullTruncation(p) => (Family::Bates1996FullTruncation.code(), pad(p)),
      Self::KouJumpHestonFullTruncation(p) => (Family::KouJumpHestonFullTruncation.code(), pad(p)),
      Self::HestonHullWhite2F {
        boundary,
        kappa,
        theta,
        sigma,
        a,
        b,
        sigma1,
        sigma2,
        l,
        s0,
      } => {
        let mut values = [T::zero(); 19];
        values[..7].copy_from_slice(&[kappa, theta, sigma, a, b, sigma1, sigma2]);
        values[7..17].copy_from_slice(&l);
        values[17] = s0;
        values[18] = boundary.device_code();
        (Family::HestonHullWhite2F.code(), pad(values))
      }
      Self::HestonHullWhite2FQe {
        theta,
        e_kd,
        c1,
        c2,
        k0,
        k1,
        k2,
        a,
        b,
        sigma1,
        sigma2,
        l,
        s0,
      } => {
        let mut values = [T::zero(); 18];
        values[..11].copy_from_slice(&[theta, e_kd, c1, c2, k0, k1, k2, a, b, sigma1, sigma2]);
        values[11..17].copy_from_slice(&l);
        values[17] = s0;
        (Family::HestonHullWhite2FQe.code(), pad(values))
      }
    }
  }
}
