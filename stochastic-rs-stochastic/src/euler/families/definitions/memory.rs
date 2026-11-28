macro_rules! euler_memory {
  ($emit:ident; ($params:ident, $dt:ident, $ct:ident, $ct1:ident, $ct2:ident, $ct3:ident, $ct4:ident, $ct5:ident, $ct6:ident, $ct7:ident, $nj:ident, $js:ident, $gm:ident, $gm2:ident, $u:ident, $u2:ident, $u3:ident, $u4:ident, $lv:ident, $cv:ident, $sj:ident, $gj:ident, $ej:ident, $uj:ident, $uv:ident, $iv:ident, $tv:ident, $pv:ident, $pv2:ident); $($previous:tt)*) => {
    euler_multifactor! {
      $emit;
      ($params, $dt, $ct, $ct1, $ct2, $ct3, $ct4, $ct5, $ct6, $ct7, $nj, $js, $gm, $gm2, $u, $u2, $u3, $u4, $lv, $cv, $sj, $gj, $ej, $uj, $uv, $iv, $tv, $pv, $pv2);
      $($previous)*
  /// Rough Heston in the two-term rational approximation of its kernel; the history block
  /// convolves the pushed `z` with the weights in `ct`. Reports `y + c1 ν z + c2 ν ∫ / Γ(H − 1/2)`.
  105 => RoughHestonMemory { mu, theta, ek, nu, c1, c2, inv_g, rho }
    state (s, v, y, z)
    noise (dw, dq)
    step {
      bind vp = positive(v);
      bind st = positive(y + nu * z);
      bind dsp = rho * dw + sqrt(negate(rho * rho - lit(1.0))) * dq;
      bind y1 = theta + (y - theta) * ek;
      bind z1 = z * ek + sqrt(st) * dw;
      s * exp((mu - vp / lit(2.0)) * $dt + sqrt(vp) * dsp),
      y1 + c1 * nu * z1 + c2 * nu * $cv * inv_g,
      y1,
      z1
    }
    report { s, v }
    history { push (z) weights ($ct) },

  /// The fractional Bates model: [`RoughHestonMemory`](Family::RoughHestonMemory) with unit
  /// calibration coefficients, `xi` for the vol-of-vol, a compensated drift and normal jumps `js`.
  106 => FractionalBatesMemory { mu_c, theta, ek, xi, inv_g, rho }
    state (s, v, y, z)
    noise (dw, dq)
    step {
      bind vp = positive(v);
      bind st = positive(y + xi * z);
      bind dsp = rho * dw + sqrt(negate(rho * rho - lit(1.0))) * dq;
      bind y1 = theta + (y - theta) * ek;
      bind z1 = z * ek + sqrt(st) * dw;
      s * exp((mu_c - vp / lit(2.0)) * $dt + sqrt(vp) * dsp + $js),
      y1 + xi * z1 + xi * $cv * inv_g,
      y1,
      z1
    }
    report { s, v }
    history { push (z) weights ($ct) },

  /// Rough Bergomi under the hybrid scheme: the history block's convolution plus a residual
  /// (`de / √dt`) drive `v0² exp(ν √(2H) X − ½ ν² t^{2H})`, the exponent's last term being `ct1`.
  107 => RoughBergomiMemory { r, a, v0sq, residual_sd, rho }
    state (s, v, x)
    noise (dw, dq, de)
    step {
      bind xv = $cv + residual_sd * (de / sqrt($dt));
      s + r * s * $dt + sqrt(v) * s * dw,
      v0sq * exp(a * xv - $ct1),
      xv
    }
    report { s, v }
    history { push (rho * dw + sqrt(negate(rho * rho - lit(1.0))) * dq) weights ($ct) },

  /// Linear fractional stable motion: α-stable Chambers–Mallows–Stuck innovations from the step's
  /// two uniforms, averaged under the weights `dt^d ((k+1)^d − k^d)` the host tabulates as `ct`.
  108 => LinearFractionalStable { alpha, inv_alpha, tail_exp, b, scale_s, pi, half_pi }
    state (x)
    noise (dz)
    step { x + $cv }
    report { x }
    history {
      push (
        bind va = pi * ($u - lit(0.5));
        bind w = negate(ln($u2));
        bind phi = alpha * (va + b);
        bind cs = max(sin(va + half_pi), lit(1e-20));
        bind ratio = max(sin(va - phi + half_pi) / w, lit(1e-30));
        scale_s * sin(phi) / pow(cs, inv_alpha) * pow(ratio, tail_exp)
      )
      weights ($ct)
    },

  /// A moving-average filter of white noise: the pushed innovations `σ z` convolved with the
  /// impulse response the host tabulates, so any ARMA recursion is exact. The first point is drawn.
  109 => MovingAverageFilter { sigma }
    state (x)
    noise (dz)
    step { $cv }
    report { x }
    history { push (sigma * dz / sqrt($dt)) weights ($ct) },

  /// A tempered-stable process by its shot-noise series (Rosiński 2007): each term is sized
  /// `min((Γ_j rate)^{-1/α}, e_scale E^{e_pow} U^{1/α} / λ_side)`; `rem_sd dz`: the dropped terms.
  110 => TemperedStableSeries { b_t, rate, inv_alpha, e_scale, e_pow, w_plus, lambda_plus, lambda_minus, rem_sd }
    state (x)
    noise (dz)
    step { x + b_t * $dt + rem_sd * dz + $sj }
    report { x }
    series {
      size (
        bind up = less($uv, w_plus);
        bind side = pick(up, lambda_plus, lambda_minus);
        bind cap = pow($gj * rate, negate(inv_alpha));
        bind draw = e_scale * pow($ej, e_pow) * pow($uj, inv_alpha) / side;
        bind mag = min(cap, draw);
        pick(up, mag, negate(mag))
      )
    },

  /// A Gaussian Volterra process by the reference quadrature, `X_i = Σ_{k<i} K((i − k) dt) ΔW_k`:
  /// the pushed value is the increment and the weights in `ct` are `K((m + 1) dt)` by lag.
  111 => VolterraReference { }
    state (x)
    noise (dz)
    step { $cv }
    report { x }
    history { push (dz) weights ($ct) },

  /// A Hawkes process, one event per step, by the exact recursion of Dassios and Zhao (2013): the
  /// wait is the smaller of `Exp(mu)` and `−ln(d) / beta`, `d = 1 + beta ln(u) / s`, when `d > 0`.
  112 => HawkesEvents { mu, alpha, beta }
    state (t, s)
    noise (dz)
    step {
      bind se = max(s, lit(1.0e-12));
      bind d = beta * ln($u) / se + lit(1.0);
      bind pos = less(negate(d), lit(0.0));
      bind s1 = pick(pos, negate(ln(max(d, lit(1.0e-30)))) / beta, lit(1.0e30));
      bind s2 = negate(ln($u2)) / mu;
      bind st = min(s1, s2);
      t + st,
      s * exp(negate(beta * st)) + alpha
    }
    report { t },

  /// Up to four forward LIBOR rates under the spot measure, by log-Euler with the drift frozen at
  /// the step's start. `ct` is `η`, the resets passed: `n < η` stays, a live `n` sums `j = η..=n`.
  113 => LiborMarket4 { s0, s1, s2, s3, d0, d1, d2, d3, l00, l10, l11, l20, l21, l22, l30, l31, l32, l33 }
    state (f0, f1, f2, f3)
    noise (z0, z1, z2, z3)
    step {
      bind a0 = leq($ct, lit(0.0));
      bind a1 = leq($ct, lit(1.0));
      bind a2 = leq($ct, lit(2.0));
      bind a3 = leq($ct, lit(3.0));
      bind g0 = a0 * d0 * s0 * f0 / (d0 * f0 + lit(1.0));
      bind g1 = a1 * d1 * s1 * f1 / (d1 * f1 + lit(1.0));
      bind g2 = a2 * d2 * s2 * f2 / (d2 * f2 + lit(1.0));
      bind g3 = a3 * d3 * s3 * f3 / (d3 * f3 + lit(1.0));
      bind r00 = l00 * l00;
      bind r10 = l10 * l00;
      bind r11 = l10 * l10 + l11 * l11;
      bind r20 = l20 * l00;
      bind r21 = l20 * l10 + l21 * l11;
      bind r22 = l20 * l20 + l21 * l21 + l22 * l22;
      bind r30 = l30 * l00;
      bind r31 = l30 * l10 + l31 * l11;
      bind r32 = l30 * l20 + l31 * l21 + l32 * l22;
      bind r33 = l30 * l30 + l31 * l31 + l32 * l32 + l33 * l33;
      bind m0 = s0 * (r00 * g0);
      bind m1 = s1 * (r10 * g0 + r11 * g1);
      bind m2 = s2 * (r20 * g0 + r21 * g1 + r22 * g2);
      bind m3 = s3 * (r30 * g0 + r31 * g1 + r32 * g2 + r33 * g3);
      bind w0 = l00 * z0;
      bind w1 = l10 * z0 + l11 * z1;
      bind w2 = l20 * z0 + l21 * z1 + l22 * z2;
      bind w3 = l30 * z0 + l31 * z1 + l32 * z2 + l33 * z3;
      pick(leq($ct, lit(0.0)), f0 * exp((m0 - s0 * s0 / lit(2.0)) * $dt + s0 * w0), f0),
      pick(leq($ct, lit(1.0)), f1 * exp((m1 - s1 * s1 / lit(2.0)) * $dt + s1 * w1), f1),
      pick(leq($ct, lit(2.0)), f2 * exp((m2 - s2 * s2 / lit(2.0)) * $dt + s2 * w2), f2),
      pick(leq($ct, lit(3.0)), f3 * exp((m3 - s3 * s3 / lit(2.0)) * $dt + s3 * w3), f3)
    }
    report { f0, f1, f2, f3 },

  /// The inverse α-stable subordinator `E(t) = inf{u : D(u) > t}`: a table of Kanter–CMS increments
  /// of `D` in `u`, summed as logarithms as the subordinator is, inverted at each step's time.
  114 => InverseStableSubordinator { alpha, c, inv_alpha, one_minus_alpha, tail_exp, pi }
    state (x)
    noise (dz)
    step { $iv }
    report { x }
    table {
      increment (
        bind uu = $uj * pi;
        bind w = negate(ln($uv));
        bind lsin = ln(c * $tv) - ln(max(sin(uu), lit(1e-20)));
        bind ltail = ln(max(sin(one_minus_alpha * uu), lit(1e-20))) - ln(w);
        bind lg = inv_alpha * lsin + tail_exp * ltail;
        sin(alpha * uu) * exp(lg)
      )
    },

  /// CGMY under a CIR variance (Kim 2021): each term sized in its step, none past the arrival
  /// `gcut`; the rest enter by their drift and variance at `v`, a series to `x = 1`, a fraction on.
  115 => StochasticVolatilityCgmy { rate0, inv_alpha, lambda_plus, lambda_minus, bcoef, twoc, ek, rho, gcut, cnorm, gamma2, kappa1 }
    state (y, v)
    noise (dz, dq)
    step {
      bind zn = dz / sqrt($dt);
      bind root = zn + sqrt(twoc * v * ek);
      bind al = recip(inv_alpha);
      bind a1 = al + lit(1.0);
      bind a2 = al + lit(2.0);
      bind da = negate(al - lit(1.0));
      bind sc = gcut * rate0 / max(v, lit(1.0e-12));
      bind ls = ln(max(sc, lit(1.0e-30)));
      bind rk2 = recip(negate(al - lit(2.0)));
      bind rk3 = recip(negate(al - lit(3.0)));
      bind rk4 = recip(negate(al - lit(4.0)));
      bind rk5 = recip(negate(al - lit(5.0)));
      bind rk6 = recip(negate(al - lit(6.0)));
      bind rk7 = recip(negate(al - lit(7.0)));
      bind rk8 = recip(negate(al - lit(8.0)));
      bind rk9 = recip(negate(al - lit(9.0)));
      bind rk10 = recip(negate(al - lit(10.0)));
      bind rk11 = recip(negate(al - lit(11.0)));
      bind rk12 = recip(negate(al - lit(12.0)));
      bind av0 = rk2;
      bind av1 = rk3 - recip(a2) * lit(0.6666666666666666);
      bind av2 = (rk4 - recip(a2) * lit(0.5) - al * rk2 / a2) * lit(0.5);
      bind av3 = (rk5 - recip(a2) * lit(0.4) - al * rk3 / a2) * lit(0.16666666666666666);
      bind av4 = (rk6 - recip(a2) * lit(0.3333333333333333) - al * rk4 / a2) * lit(0.041666666666666664);
      bind av5 = (rk7 - recip(a2) * lit(0.2857142857142857) - al * rk5 / a2) * lit(0.008333333333333333);
      bind av6 = (rk8 - recip(a2) * lit(0.25) - al * rk6 / a2) * lit(0.001388888888888889);
      bind av7 = (rk9 - recip(a2) * lit(0.2222222222222222) - al * rk7 / a2) * lit(0.0001984126984126984);
      bind av8 = (rk10 - recip(a2) * lit(0.2) - al * rk8 / a2) * lit(2.48015873015873e-05);
      bind av9 = (rk11 - recip(a2) * lit(0.18181818181818182) - al * rk9 / a2) * lit(2.7557319223985893e-06);
      bind av10 = (rk12 - recip(a2) * lit(0.16666666666666666) - al * rk10 / a2) * lit(2.755731922398589e-07);
      bind am1 = rk2 - recip(a1) * lit(0.5);
      bind am2 = (rk3 - recip(a1) * lit(0.3333333333333333) - al * rk2 / a1) * lit(0.5);
      bind am3 = (rk4 - recip(a1) * lit(0.25) - al * rk3 / a1) * lit(0.16666666666666666);
      bind am4 = (rk5 - recip(a1) * lit(0.2) - al * rk4 / a1) * lit(0.041666666666666664);
      bind am5 = (rk6 - recip(a1) * lit(0.16666666666666666) - al * rk5 / a1) * lit(0.008333333333333333);
      bind am6 = (rk7 - recip(a1) * lit(0.14285714285714285) - al * rk6 / a1) * lit(0.001388888888888889);
      bind am7 = (rk8 - recip(a1) * lit(0.125) - al * rk7 / a1) * lit(0.0001984126984126984);
      bind am8 = (rk9 - recip(a1) * lit(0.1111111111111111) - al * rk8 / a1) * lit(2.48015873015873e-05);
      bind am9 = (rk10 - recip(a1) * lit(0.1) - al * rk9 / a1) * lit(2.7557319223985893e-06);
      bind am10 = (rk11 - recip(a1) * lit(0.09090909090909091) - al * rk10 / a1) * lit(2.755731922398589e-07);
      bind lx_p = min(max(ln(lambda_plus) - inv_alpha * ls, lit(-69.0)), lit(41.0));
      bind x_p = exp(lx_p);
      bind z_p = da * lx_p;
      bind nz_p = less(abs(z_p), lit(0.05));
      bind h_p = pick(nz_p, (((z_p * lit(0.008333333333333333) + lit(0.041666666666666664)) * z_p + lit(0.16666666666666666)) * z_p + lit(0.5)) * z_p + lit(1.0), (exp(z_p) - lit(1.0)) / pick(nz_p, lit(1.0), z_p));
      bind e_p = lx_p * h_p;
      bind b_p = al * e_p + kappa1;
      bind xs_p = min(x_p, lit(1.0));
      bind xl_p = max(x_p, lit(1.0));
      bind ys_p = negate(xs_p);
      bind sv_p = (((((((((av10 * ys_p + av9) * ys_p + av8) * ys_p + av7) * ys_p + av6) * ys_p + av5) * ys_p + av4) * ys_p + av3) * ys_p + av2) * ys_p + av1) * ys_p + av0;
      bind sm_p = ((((((((am10 * ys_p + am9) * ys_p + am8) * ys_p + am7) * ys_p + am6) * ys_p + am5) * ys_p + am4) * ys_p + am3) * ys_p + am2) * ys_p + am1;
      bind d_p = pow(xs_p, negate(al - lit(2.0)));
      bind f_p = recip(xl_p + a1 - a1 / (xl_p + a1 + lit(2.0) - (a1 + lit(1.0)) * lit(2.0) / (xl_p + a1 + lit(4.0) - (a1 + lit(2.0)) * lit(3.0) / (xl_p + a1 + lit(6.0) - (a1 + lit(3.0)) * lit(4.0) / (xl_p + a1 + lit(8.0) - (a1 + lit(4.0)) * lit(5.0) / (xl_p + a1 + lit(10.0) - (a1 + lit(5.0)) * lit(6.0) / (xl_p + a1 + lit(12.0) - (a1 + lit(6.0)) * lit(7.0) / (xl_p + a1 + lit(14.0) - (a1 + lit(7.0)) * lit(8.0) / (xl_p + a1 + lit(16.0) - (a1 + lit(8.0)) * lit(9.0) / (xl_p + a1 + lit(18.0) - (a1 + lit(9.0)) * lit(10.0) / (xl_p + a1 + lit(20.0) - (a1 + lit(10.0)) * lit(11.0) / (xl_p + a1 + lit(22.0) - (a1 + lit(11.0)) * lit(12.0) / (xl_p + a1 + lit(24.0) - (a1 + lit(12.0)) * lit(13.0) / (xl_p + a1 + lit(26.0) - (a1 + lit(13.0)) * lit(14.0) / (xl_p + a1 + lit(28.0) - (a1 + lit(14.0)) * lit(15.0) / (xl_p + a1 + lit(30.0) - (a1 + lit(15.0)) * lit(16.0) / (xl_p + a1 + lit(32.0) - (a1 + lit(16.0)) * lit(17.0) / (xl_p + a1 + lit(34.0) - (a1 + lit(17.0)) * lit(18.0) / (xl_p + a1 + lit(36.0) - (a1 + lit(18.0)) * lit(19.0) / (xl_p + a1 + lit(38.0) - (a1 + lit(19.0)) * lit(20.0) / (xl_p + a1 + lit(40.0))))))))))))))))))))));
      bind q_p = sc * pow(lambda_plus, negate(al));
      bind g_p = q_p * exp(negate(xl_p));
      bind in_p = leq(x_p, lit(1.0));
      bind fv_p = pick(in_p, d_p * sv_p + xs_p * xs_p * b_p / a2, gamma2 - q_p * lit(2.0) / a2 + g_p * ((al * f_p - lit(1.0)) * da - xl_p + (xl_p + lit(1.0)) * lit(2.0) / a2 + al * xl_p * xl_p * f_p / a2));
      bind ps_p = q_p / a1 + g_p * (negate(al * f_p - lit(1.0)) - recip(a1) - al * xl_p * f_p / a1);
      bind fm_p = pick(in_p, d_p * sm_p - xs_p * b_p / a1, e_p + kappa1 + lit(1.0) + ps_p);
      bind lx_m = min(max(ln(lambda_minus) - inv_alpha * ls, lit(-69.0)), lit(41.0));
      bind x_m = exp(lx_m);
      bind z_m = da * lx_m;
      bind nz_m = less(abs(z_m), lit(0.05));
      bind h_m = pick(nz_m, (((z_m * lit(0.008333333333333333) + lit(0.041666666666666664)) * z_m + lit(0.16666666666666666)) * z_m + lit(0.5)) * z_m + lit(1.0), (exp(z_m) - lit(1.0)) / pick(nz_m, lit(1.0), z_m));
      bind e_m = lx_m * h_m;
      bind b_m = al * e_m + kappa1;
      bind xs_m = min(x_m, lit(1.0));
      bind xl_m = max(x_m, lit(1.0));
      bind ys_m = negate(xs_m);
      bind sv_m = (((((((((av10 * ys_m + av9) * ys_m + av8) * ys_m + av7) * ys_m + av6) * ys_m + av5) * ys_m + av4) * ys_m + av3) * ys_m + av2) * ys_m + av1) * ys_m + av0;
      bind sm_m = ((((((((am10 * ys_m + am9) * ys_m + am8) * ys_m + am7) * ys_m + am6) * ys_m + am5) * ys_m + am4) * ys_m + am3) * ys_m + am2) * ys_m + am1;
      bind d_m = pow(xs_m, negate(al - lit(2.0)));
      bind f_m = recip(xl_m + a1 - a1 / (xl_m + a1 + lit(2.0) - (a1 + lit(1.0)) * lit(2.0) / (xl_m + a1 + lit(4.0) - (a1 + lit(2.0)) * lit(3.0) / (xl_m + a1 + lit(6.0) - (a1 + lit(3.0)) * lit(4.0) / (xl_m + a1 + lit(8.0) - (a1 + lit(4.0)) * lit(5.0) / (xl_m + a1 + lit(10.0) - (a1 + lit(5.0)) * lit(6.0) / (xl_m + a1 + lit(12.0) - (a1 + lit(6.0)) * lit(7.0) / (xl_m + a1 + lit(14.0) - (a1 + lit(7.0)) * lit(8.0) / (xl_m + a1 + lit(16.0) - (a1 + lit(8.0)) * lit(9.0) / (xl_m + a1 + lit(18.0) - (a1 + lit(9.0)) * lit(10.0) / (xl_m + a1 + lit(20.0) - (a1 + lit(10.0)) * lit(11.0) / (xl_m + a1 + lit(22.0) - (a1 + lit(11.0)) * lit(12.0) / (xl_m + a1 + lit(24.0) - (a1 + lit(12.0)) * lit(13.0) / (xl_m + a1 + lit(26.0) - (a1 + lit(13.0)) * lit(14.0) / (xl_m + a1 + lit(28.0) - (a1 + lit(14.0)) * lit(15.0) / (xl_m + a1 + lit(30.0) - (a1 + lit(15.0)) * lit(16.0) / (xl_m + a1 + lit(32.0) - (a1 + lit(16.0)) * lit(17.0) / (xl_m + a1 + lit(34.0) - (a1 + lit(17.0)) * lit(18.0) / (xl_m + a1 + lit(36.0) - (a1 + lit(18.0)) * lit(19.0) / (xl_m + a1 + lit(38.0) - (a1 + lit(19.0)) * lit(20.0) / (xl_m + a1 + lit(40.0))))))))))))))))))))));
      bind q_m = sc * pow(lambda_minus, negate(al));
      bind g_m = q_m * exp(negate(xl_m));
      bind in_m = leq(x_m, lit(1.0));
      bind fv_m = pick(in_m, d_m * sv_m + xs_m * xs_m * b_m / a2, gamma2 - q_m * lit(2.0) / a2 + g_m * ((al * f_m - lit(1.0)) * da - xl_m + (xl_m + lit(1.0)) * lit(2.0) / a2 + al * xl_m * xl_m * f_m / a2));
      bind ps_m = q_m / a1 + g_m * (negate(al * f_m - lit(1.0)) - recip(a1) - al * xl_m * f_m / a1);
      bind fm_m = pick(in_m, d_m * sm_m - xs_m * b_m / a1, e_m + kappa1 + lit(1.0) + ps_m);
      bind both = negate(in_p - lit(1.0)) * negate(in_m - lit(1.0));
      bind w_p = cnorm * pow(lambda_plus, al - lit(2.0));
      bind w_m = cnorm * pow(lambda_minus, al - lit(2.0));
      bind rvar = v * (w_p * fv_p + w_m * fv_m);
      bind mu_in = bcoef * v - v * (w_p * lambda_plus * fm_p - w_m * lambda_minus * fm_m);
      bind mu_out = negate(v * (w_p * lambda_plus * ps_p - w_m * lambda_minus * ps_m));
      y + pick(both, mu_out, mu_in) * $dt + sqrt(max(rvar, lit(0.0))) * dq + $sj,
      (root * root + $gm) / twoc
    }
    report { y + rho * v, v }
    series {
      live size (
        bind up = less($uv, lit(0.5));
        bind side = pick(up, lambda_plus, lambda_minus);
        bind cap = pow($gj * rate0 / max(v, lit(1.0e-12)), negate(inv_alpha));
        bind draw = $ej * pow($uj, inv_alpha) / side;
        bind mag = min(cap, draw);
        pick(leq($gj, gcut), pick(up, mag, negate(mag)), lit(0.0))
      )
    },
    }
  };
}
