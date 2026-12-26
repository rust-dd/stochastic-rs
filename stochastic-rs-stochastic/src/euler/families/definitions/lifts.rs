macro_rules! euler_lifts {
  ($emit:ident; ($params:ident, $dt:ident, $ct:ident, $ct1:ident, $ct2:ident, $ct3:ident, $ct4:ident, $ct5:ident, $ct6:ident, $ct7:ident, $nj:ident, $js:ident, $gm:ident, $gm2:ident, $u:ident, $u2:ident, $u3:ident, $u4:ident, $lv:ident, $cv:ident, $sj:ident, $gj:ident, $ej:ident, $uj:ident, $uv:ident, $iv:ident, $tv:ident, $pv:ident, $pv2:ident); $($previous:tt)*) => {
    euler_memory! {
      $emit;
      ($params, $dt, $ct, $ct1, $ct2, $ct3, $ct4, $ct5, $ct6, $ct7, $nj, $js, $gm, $gm2, $u, $u2, $u3, $u4, $lv, $cv, $sj, $gj, $ej, $uj, $uv, $iv, $tv, $pv, $pv2);
      $($previous)*
  /// Riemann-Liouville fBm under its kernel's Markov lift: no drift, unit diffusion, and the
  /// state is the lifted value `lv`. Serves any rough kernel the host supplies in `lift_spec()`.
  94 => RiemannLiouville { }
    state (x)
    noise (dz)
    step { $lv }
    report { x }
    lift { drift (lit(0.0)) diffusion (lit(1.0)) shock (dz) },

  /// A mean-reverting process driven by Riemann-Liouville fBm: the lifted fBm rides in the second
  /// slot and the state takes its increment, `x + kappa (mu - x) dt + nu (B_{i} - B_{i-1})`.
  95 => RiemannLiouvilleOu { kappa, mu, nu }
    state (x, b)
    noise (dz)
    step {
      x + kappa * (mu - x) * $dt + nu * ($lv - b),
      $lv
    }
    report { x, b }
    lift { drift (lit(0.0)) diffusion (lit(1.0)) shock (dz) },

  /// Black-Scholes under Riemann-Liouville fBm in closed form,
  /// `s0 exp(r t - sigma^2 t^{2H} / 2 + sigma B_t)`: the deterministic part is the curve `ct`.
  96 => RiemannLiouvilleBlackScholes { s0, sigma }
    state (s, b)
    noise (dz)
    step {
      s0 * exp($ct + sigma * $lv),
      $lv
    }
    report { s, b }
    lift { drift (lit(0.0)) diffusion (lit(1.0)) shock (dz) },

  /// Rough Heston with a hybrid lift and Andersen's QE draw. The third slot carries the
  /// corrected increment. The exponential branch replaces the cell normal by an independent draw.
  97 => RiemannLiouvilleHeston { mu, kappa, theta, nu, rho, cell_mean, correlation, bridge }
    state (s, v, previous)
    noise (ds, dq, db)
    step {
      bind root = sqrt(positive(v));
      bind dv = rho * ds + sqrt(positive(negate(rho * rho - lit(1.0)))) * dq;
      bind drift = kappa * (theta - v) * $dt;
      bind mean = positive($lv + cell_mean * drift);
      bind z = (correlation * dv + bridge * db) / sqrt($dt);
      bind sd = pick(less(lit(0.0), mean), nu * root * cell_mean * sqrt($dt) / correlation, lit(0.0));
      bind ratio = sd / pick(less(lit(0.0), mean), mean, lit(1.0));
      bind psi = ratio * ratio;
      bind quadratic = leq(psi, lit(1.5));
      bind r = pick(quadratic, ratio, lit(0.0));
      bind a = r * lit(0.5) / (sqrt(negate(r * r * lit(0.5) - lit(1.0))) + lit(1.0));
      bind b = sqrt(negate(a * a * lit(2.0) - lit(1.0)));
      bind delta = a * (z * z - lit(1.0)) + (b - lit(1.0)) * z;
      bind mass = recip(psi + lit(1.0)) * lit(2.0);
      bind threshold = max(mass, $u);
      bind tail = pick(less($u, mass), positive(mean * ln(threshold / $u) / threshold), lit(0.0));
      bind change = pick(quadratic, delta, (tail - mean) / pick(quadratic, lit(1.0), sd) - z);
      bind adjustment = sqrt($dt) * correlation * change;
      s + mu * s * $dt + s * root * (ds + rho * adjustment),
      pick(quadratic, positive(mean + sd * (z + delta)), tail),
      drift + nu * root * (dv + adjustment)
    }
    report { s, v }
    lift { drift (previous) diffusion (lit(0.0)) shock (lit(0.0)) },

  /// A diffusion with additive compound-Poisson jumps, `x + drift dt + sigma dW + J`. Merton, Kou
  /// and the Lévy diffusion step it, differing in the per-step drift (compensated or `gamma dt`).
  98 => AdditiveJumpDiffusion { drift_dt, sigma }
    state (x)
    noise (dw)
    step { x + drift_dt + sigma * dw + $js }
    report { x },

  /// Bates (1996) by Euler in the spot: the drift arrives compensated, the jump multiplies the
  /// spot by `1 + js` under the product law `∏ (1 + y_j) − 1`, and the variance is absorbed.
  99 => Bates1996 { drift_c, alpha, beta, sigma, rho }
    state (s, v)
    noise (dw, dq)
    step {
      bind vp = positive(v);
      bind sv = sqrt(vp);
      bind dv = rho * dw + sqrt(negate(rho * rho - lit(1.0))) * dq;
      s + drift_c * s * $dt + s * sv * dw + s * $js,
      positive(vp + (alpha - beta * vp) * $dt + sigma * sv * dv)
    }
    report { s, v },

  /// [`Bates1996`](Family::Bates1996) with the variance reflected at zero.
  100 => Bates1996Reflected { drift_c, alpha, beta, sigma, rho }
    state (s, v)
    noise (dw, dq)
    step {
      bind vp = abs(v);
      bind sv = sqrt(vp);
      bind dv = rho * dw + sqrt(negate(rho * rho - lit(1.0))) * dq;
      s + drift_c * s * $dt + s * sv * dw + s * $js,
      abs(vp + (alpha - beta * vp) * $dt + sigma * sv * dv)
    }
    report { s, v },

  /// An event-indexed compound Poisson path, one arrival per step: the first slot advances by an
  /// exponential wait, the third takes the arrival's size `js`, the second accumulates it.
  101 => CompoundPoissonEvents { lambda }
    state (t, c, j)
    noise (dz)
    step {
      t + negate(ln($u)) * recip(lambda),
      c + $js,
      $js
    }
    report { t, c, j },

  /// A fractional Ornstein-Uhlenbeck process with compound-Poisson jumps: the fractional
  /// increments come from the device's embedding and the jump sum from the step's own draw.
  102 => JumpFractionalOu { theta, mu, sigma }
    state (x)
    noise (dz)
    step { x + theta * (mu - x) * $dt + sigma * dz + $js }
    report { x },

  /// A square-root Volterra process under its kernel's Markov lift, reported truncated at zero.
  /// Unlike the host's truncation, which lets a NaN through, `positive` maps it to zero.
  103 => VolterraSquareRoot { kappa, theta, nu }
    state (v)
    noise (dz)
    step { $lv }
    report { positive(v) }
    lift {
      drift (kappa * (theta - positive(v)))
      diffusion (nu * sqrt(positive(v)))
      shock (dz)
    },

  /// A polynomial of a Gaussian Volterra process: the state is the lifted Gaussian, and the
  /// report evaluates up to eight coefficients in rising order by Horner's rule.
  104 => GaussianPolynomialVolatility { c0, c1, c2, c3, c4, c5, c6, c7 }
    state (x)
    noise (dz)
    step { $lv }
    report { c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * (c6 + x * c7)))))) }
    lift { drift (lit(0.0)) diffusion (lit(1.0)) shock (dz) },
    }
  };
}
