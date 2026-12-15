use stochastic_rs_core::simd_rng::Deterministic;

use super::*;

fn check_paths<T: FloatExt>() {
  let f = T::from_f64_fast;
  for (steps, horizon) in [(1, 1.0), (64, 1.0), (252, 1.0), (257, 0.7), (1024, 1.0)] {
    let n = steps + 1;
    let m = Fheston::new(
      f(0.12),
      f(0.2),
      f(0.04),
      f(2.0),
      f(0.3),
      Some(f(0.9)),
      Some(f(1.2)),
      Some(f(horizon)),
      n,
      Deterministic::new(73),
    )
    .with_mu(f(0.05))
    .with_s0(f(100.0))
    .with_rho(f(-0.65));
    let seed = m.seed.clone().derive();
    let cgns = Cgns::new(m.rho, steps, m.t, Unseeded);
    let mut sampler = m.sampler();
    let mut paths = std::array::from_fn(|_| Array1::from_elem(n, T::nan()));
    let dt = m.dt();
    let half = f(0.5);
    let g = f(gamma(m.hurst.to_f64().unwrap() - 0.5));
    for _ in 0..3 {
      sampler.sample_into(&mut paths);
      let [vol, price] = cgns.sample_impl(&seed);
      let mut mean = m.v0.powi(2);
      let mut local = mean;
      let mut variance = mean;
      let mut spot = m.s0;
      let mut z = Array1::<T>::zeros(n);
      let [s, v] = &paths;
      assert_eq!((s[0], v[0]), (spot, variance));
      for i in 1..n {
        mean = m.theta + (mean - m.theta) * (-m.kappa * dt).exp();
        z[i] = z[i - 1] * (-m.kappa * dt).exp() + local.max(T::zero()).sqrt() * vol[i - 1];
        local = mean + m.nu * z[i];
        // Scalar reference uses the original rounded endpoints and increasing source order.
        let integral = (0..i)
          .map(|j| {
            let lag = dt * T::from_usize_(i) - T::from_usize_(j) * dt;
            (lag.powf(m.hurst - half) * z[j]) * dt
          })
          .sum::<T>();
        let vi = variance.max(T::zero());
        spot = spot * ((m.mu - half * vi) * dt + vi.sqrt() * price[i - 1]).exp();
        variance = mean + m.c1.unwrap() * m.nu * z[i] + m.c2.unwrap() * m.nu * integral / g;
        assert_eq!(
          v[i].to_f64().unwrap().to_bits(),
          variance.to_f64().unwrap().to_bits(),
          "variance at {i}/{steps}"
        );
        assert_eq!(
          s[i].to_f64().unwrap().to_bits(),
          spot.to_f64().unwrap().to_bits(),
          "spot at {i}/{steps}"
        );
      }
    }
  }
}

#[test]
fn exact_and_rounded_grids_replay_scalar_prices_and_variances() {
  check_paths::<f32>();
  check_paths::<f64>();
}
