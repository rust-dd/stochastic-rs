---
name: greeks-pattern
description: How to expose first- and second-order Greeks in stochastic-rs — an inherent greeks(s, k, r, q, tau, option_type) aggregator on a pricer, or the no-argument GreeksExt trait for the two Monte Carlo Malliavin estimators. Invoke when adding a pricer that needs delta/gamma/vega/theta/rho/vanna/charm/volga/veta, or when an MC estimator is missing the single-pass `greeks()` override.
---

# Greeks pattern — stochastic-rs

First- and second-order Greeks reach callers one of two ways, and which
one applies depends on whether the type carries its own market data. The
`GreeksExt` trait in `stochastic-rs-quant::traits` serves the two types
that do. **Five** pricers instead expose query-taking inherent
accessors plus a `greeks(s, k, r, q, tau, option_type)` aggregate —
`BsmPricer`, `HestonPricer`, `Merton1976Pricer`, `CashOrNothingPricer`,
`AssetOrNothingPricer`. Most `ModelPricer`s expose **no** Greeks at all
(`GapPricer` and `SuperSharePricer`, both in `pricing/digital.rs`,
are the in-tree examples); implementing `ModelPricer` does not oblige
you to add them. Section 1 shows both surfaces.

`GreeksExt`'s accessors return `Option<McEstimate<f64>>` (the Monte Carlo
estimate and its standard error) and default to `None`, **not**
to a finite difference — a pricer that does not override `vega` reports
`None` (NaN in the `greeks()` aggregate) so a consumer can distinguish "not
exposed" from a real zero.

A third, unrelated `greeks()` exists and is easy to confuse with these
two: `PricingResult::greeks(&self) -> Option<Greeks>`
(`traits/instrument.rs`), part of the QuantLib-style engine surface.
It reports what an engine happened to compute, and is not a way to
*implement* Greeks on a pricer.

The single-pass `greeks()` aggregator is the load-bearing part for MC
pricers: calling each Greek separately means N re-pricings, each on
fresh paths under the default `Unseeded` seed. Overriding
`greeks()` to share a single set of MC paths across all Greeks is
**mandatory** for MC pricers; otherwise users get visibly inconsistent
delta/gamma/vega from re-runs.

## 1. The trait surface

```rust
// stochastic-rs-quant/src/traits/pricing.rs

// `Default` is `Greeks::nan()` by hand: a derived all-zeros default is the
// plausible-looking sentinel section 8 forbids.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Greeks {
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta: f64,
    pub rho: f64,
    pub vanna: f64,
    pub charm: f64,
    pub volga: f64,
    pub veta: f64,
}

// Only `delta` is required; the rest default to `None`, never a finite difference,
// so "not exposed" stays distinguishable from a real zero.
pub trait GreeksExt {
    fn delta(&self) -> Option<McEstimate<f64>>;
    fn gamma(&self) -> Option<McEstimate<f64>> { None }
    fn vega(&self)  -> Option<McEstimate<f64>> { None }
    fn theta(&self) -> Option<McEstimate<f64>> { None }
    fn rho(&self)   -> Option<McEstimate<f64>> { None }
    fn vanna(&self) -> Option<McEstimate<f64>> { None }
    fn charm(&self) -> Option<McEstimate<f64>> { None }
    fn volga(&self) -> Option<McEstimate<f64>> { None }
    fn veta(&self)  -> Option<McEstimate<f64>> { None }

    // Both MC estimators override it to share one simulation; Heston's vega is a bump (section 4).
    fn greeks(&self) -> Greeks { /* every accessor's mean, NaN where one is None */ }
}
```

**Which shape to use is decided by whether the type carries its own
market data**, and since 3.0 most pricers do not:

- A type that **bundles** its query — the two Monte Carlo Malliavin
  estimators `GbmMalliavinGreeks` / `HestonMalliavinGreeks` — can answer
  `delta(&self)` with no arguments, so it implements `GreeksExt`. These
  two are the only implementors. The analytic pricers, digitals included,
  deliberately do not and cannot: they hold model state only.
- A **`ModelPricer`** holds model parameters only, so `delta(&self)` has
  no spot to differentiate against. It exposes **inherent, query-taking**
  accessors plus an aggregate instead, and does *not* implement
  `GreeksExt`:

```rust
impl BsmPricer {
    pub fn delta(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, ot: OptionType) -> f64 { ... }
    pub fn gamma(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 { ... }

    /// Every Greek at one query point.
    pub fn greeks(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, ot: OptionType) -> Greeks { ... }
}
```

The struct literals in this guide are internal to `stochastic-rs-quant`.
External implementations use `Greeks::new(delta, gamma, vega, theta, rho, vanna, charm, volga, veta)`,
or start with `Greeks::nan()` and assign the sensitivities they provide.
Iterate with `for (name, value) in greeks.components()`.

## 2. Which Greek when

| Greek  | Definition                                       | Bump variable |
|--------|--------------------------------------------------|---------------|
| delta  | $\partial V / \partial S$                        | spot S        |
| gamma  | $\partial^2 V / \partial S^2$                    | spot S        |
| vega   | $\partial V / \partial \sigma$                   | vol σ         |
| theta  | $-\partial V / \partial T$                       | maturity T    |
| rho    | $\partial V / \partial r$                        | rate r        |
| vanna  | $\partial^2 V / (\partial S \partial \sigma)$    | spot + vol    |
| charm  | $\partial \Delta / \partial T = -\partial^2 V/(\partial S \partial T)$ | spot + T |
| volga  | $\partial^2 V / \partial \sigma^2$               | vol σ         |
| veta   | $\partial \mathcal{V} / \partial T = -\partial^2 V/(\partial \sigma \partial T)$ | vol + T |

The Greeks struct is a flat `f64` bundle by design. `BsmPricer`, `HestonPricer`
and `Merton1976Pricer` fill all nine; `CashOrNothingPricer` fills delta, gamma and
vega and `AssetOrNothingPricer` delta alone, the rest NaN in the aggregate.

## 3. `None` and NaN — when you don't compute a Greek

If a pricer cannot compute a particular Greek (e.g. a fixed-strike
basket pricer that has no σ parameter to bump), a `GreeksExt` accessor
keeps its `None` default and a `Greeks` field is `f64::NAN` — never 0.0.
Convention:

```rust
// no `vega` override: `GreeksExt::vega` answers `None`; the aggregate keeps vega NaN
Greeks { delta, gamma, ..Greeks::nan() }  // basket has no σ; consumers detect via .is_nan()
```

**Do not return 0.0 for "not applicable" cases.** Zero is a valid
sensitivity value and silently masks bugs (a basket reporting 0 vega
looks like a vol-immunised portfolio, which is misleading).

## 4. Single-pass MC override (mandatory for MC pricers)

The default `greeks()` aggregator calls each Greek method
sequentially. For an analytic pricer that re-uses the same closed-form
inputs, this is fine. For a Monte Carlo pricer, each call simulates
again from a clone of the estimator's seed: under the default
`Unseeded` that is fresh entropy per call, and the resulting deltas /
gammas / vegas don't share control variates. The user observes
"delta-from-greeks() ≠ delta-direct()" within numerical noise.

The mandated pattern: override `greeks()` so **one** simulation feeds
every returned Greek. Both in-tree implementors do this with **Malliavin
weights**; the one exception is `HestonMalliavinGreeks`'s vega, `vega_v0`, a
central bump of `v0` on common random numbers. There is no bump-and-reprice API in
this crate. Do not reach for `with_spot_bump(...)`, `with_vol_bump(...)`,
`with_bump_sizes(...)`, `price_from_paths(...)` or `simulate_with_seed(...)`:
none of them exist anywhere in the repo.

`GbmMalliavinGreeks` (`pricing/malliavin_greeks/gbm.rs`) is the shape to
copy. Its `greeks()` is a one-line delegation to an inherent
`all_greeks()` that simulates once and accumulates four Malliavin
weights over the same paths:

```rust
pub fn all_greeks(&self) -> Greeks {
    let (s_t, w_t) = self.simulate();          // ONE simulation
    let discount = (-self.r * self.tau).exp();
    let (m, t) = (self.n_paths as f64, self.tau);
    let (mut sum_delta, mut sum_gamma, mut sum_vega, mut sum_rho) = (0.0, 0.0, 0.0, 0.0);

    for i in 0..self.n_paths {
        let disc_payoff = discount * (s_t[i] - self.k).max(0.0);
        let w = w_t[i];                        // the Brownian increment
        sum_delta += disc_payoff * (w / (self.s * self.sigma * t));
        sum_gamma += disc_payoff
            * ((w * w - self.sigma * t * w - t)
               / (self.s * self.s * self.sigma * self.sigma * t * t));
        sum_vega  += disc_payoff * ((w * w - t) / (self.sigma * t) - w);
        sum_rho   += disc_payoff * (w / self.sigma - t);
    }

    Greeks {
        delta: sum_delta / m,
        gamma: sum_gamma / m,
        vega:  sum_vega / m,
        rho:   sum_rho / m,
        // No Malliavin weight exists for these, so they stay NaN.
        theta: f64::NAN,
        vanna: f64::NAN, charm: f64::NAN, volga: f64::NAN, veta: f64::NAN,
    }
}

impl GreeksExt for GbmMalliavinGreeks {
    fn greeks(&self) -> Greeks { self.all_greeks() }
}
```

`HestonMalliavinGreeks` (`pricing/malliavin_greeks/heston.rs`) does the
same with two helpers instead of one accumulator loop:

```rust
fn greeks(&self) -> Greeks {
    let (delta, gamma) = self.delta_gamma_single_pass();
    let vega = self.vega_v0().mean;
    Greeks { delta, gamma, vega,
             theta: f64::NAN, rho: f64::NAN,
             vanna: f64::NAN, charm: f64::NAN, volga: f64::NAN, veta: f64::NAN }
}
```

The point of the override is stated in `all_greeks`'s own doc comment:
calling `delta()`, `gamma()`, `vega()`, `rho()` individually runs four
simulations, and under `Unseeded` four different sets of paths, so the
four are mutually inconsistent; a `Deterministic` seed
(`with_seed(Deterministic::new(..))`) replays the same paths in each,
at four times the cost. Sharing one simulation is the whole reason the
override exists.

If you do write a bump-and-reprice estimator, common random numbers
(Glasserman 2003 §7.1) is the right technique — but you would be adding
the bumping API, not using an existing one. See
`add-mc-variance-reduction` §6.

## 5. Analytic-pricer minimal impl

An analytic pricer holds model parameters only, so it does **not**
implement `GreeksExt` — there is no spot on the struct to differentiate
against. It exposes query-taking inherent methods, and every Greek it does
not implement is simply absent rather than defaulting to anything. A pricer
that knows three of them:

```rust
impl XyzPricer {
    pub fn delta(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, ot: OptionType) -> f64 {
        if tau == 0.0 {
            return f64::NAN;
        }
        let (d1, _) = self.d1_d2(s, k, r, q, tau);
        match ot {
            OptionType::Call => norm_cdf(d1),
            OptionType::Put  => norm_cdf(d1) - 1.0,
        }
    }

    pub fn gamma(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 {
        if tau == 0.0 {
            return f64::NAN;
        }
        let (d1, _) = self.d1_d2(s, k, r, q, tau);
        norm_pdf(d1) / (s * self.sigma * tau.sqrt())
    }

    pub fn vega(&self, s: f64, k: f64, r: f64, q: f64, tau: f64) -> f64 {
        if tau == 0.0 {
            return f64::NAN;
        }
        let (d1, _) = self.d1_d2(s, k, r, q, tau);
        s * norm_pdf(d1) * tau.sqrt()
    }

    /// Every Greek at one query point; all NaN at `tau = 0`, as in the five in-tree pricers.
    pub fn greeks(&self, s: f64, k: f64, r: f64, q: f64, tau: f64, ot: OptionType) -> Greeks {
        if tau == 0.0 {
            return Greeks::nan();
        }
        Greeks {
            delta: self.delta(s, k, r, q, tau, ot),
            gamma: self.gamma(s, k, r, q, tau),
            vega:  self.vega(s, k, r, q, tau),
            ..Greeks::nan()
        }
    }
}
```

Provide `greeks()` whenever you provide the accessors: without it every caller
hand-writes the nine-field literal, and a mis-mapped field (volga vs veta) has
nowhere to be caught.

Note `..Greeks::nan()`, not `..Default::default()` — they are the same
thing (`Default for Greeks` returns `nan()`), but spelling it `nan()` says
the intent. **Never fill an unimplemented Greek with `0.0`**: a zero is a
legitimate value for several Greeks, so a consumer cannot tell it from
"not exposed", which is the whole reason the members default to `NaN`.

Reference: `BsmPricer` in `pricing/bsm/greeks.rs`.

## 6. Bump-size conventions

**There is no default finite-difference machinery in this crate**, and
no `with_bump_sizes(...)` builder: `GreeksExt`'s accessors default to
`None`. A Greek is analytic, a Malliavin weight, a central difference a
pricer writes for itself (`HestonPricer`'s price differences, the
τ-derivatives of `Merton1976Pricer`, `HestonMalliavinGreeks::vega_v0`), or
absent.

If you are *adding* a bump-and-reprice estimator, these are reasonable
starting bump sizes — as guidance for new code, not as a description of
an existing default:

| Parameter | Suggested bump | Rationale |
|-----------|----------------|-----------|
| spot S    | `S * 1e-4`     | relative bump; absolute bump fails for large S |
| vol σ     | `1e-4`         | absolute (vols are O(1)); relative would be too small for low vol |
| rate r    | `1e-5`         | absolute (rates are O(0.01–0.10)) |
| maturity T| `1.0 / 365.0`  | one calendar day |

Expose them however the pricer's own builder style suggests. If you find
yourself needing ad-hoc bumps in calibration,
that's a hint to switch to analytic Greeks.

## 7. Testing

A new pricer's inherent `greeks(...)` aggregator must ship at least:

1. **Sign tests:** call delta is positive, put delta is negative,
   gamma is positive for both, vega is positive.
2. **Put-call parity for delta:** `Δ_call - Δ_put = e^{-qT}`.
3. **Bumped-NPV consistency:** `(price(S+h) - price(S-h)) / (2h)` agrees
   with `delta()` to the bump precision.
4. **Single-pass consistency (MC only):** `greeks().delta == delta().mean`
   within MC tolerance, sourced from the same seed.

Reference: `pricing/bsm/tests.rs`. The MC tests live next to each
Malliavin-Greeks estimator (`pricing/malliavin_greeks/tests.rs`).

## 8. Anti-patterns

- **Do not** return `0.0` for "not applicable" Greeks: a `GreeksExt`
  accessor answers `None`, a `Greeks` field holds `f64::NAN`.
- **Do not** override an individual Greek but leave `greeks()` at the
  default in an MC pricer. The user-facing Greeks then have asymmetric
  precision across components (the override Greek is single-pass, the
  rest re-sample).
- **Do not** finite-difference the price by re-running an MC pricer
  with a different RNG state per Greek. Share one seed: build the pricer
  `with_seed(Deterministic::new(..))`, so every run draws from a clone
  of it, the common random numbers the Malliavin–Thalmaier engine's bump
  pairs use.
- **Do not** invent new Greek field names. `Greeks` is a fixed flat
  struct; if you need an extra Greek (e.g. zomma = `∂Γ/∂σ`), extend the
  struct in one PR rather than smuggling it through a `HashMap`-style
  side channel.

## 9. Reference impls

- `pricing/bsm/greeks.rs` — analytic, inherent aggregator.
- `pricing/heston/greeks.rs` — central differences of the semi-closed price, the
  σ-Greeks chained from the analytic `∂P/∂v0`; fills all nine fields.
- `pricing/merton_jump/greeks.rs` — Poisson sums of Black–Scholes Greeks, theta,
  charm and veta by τ-differences; fills all nine fields.
- `pricing/digital.rs` — the cash-or-nothing and asset-or-nothing
  aggregators.
- `pricing/malliavin_greeks/gbm.rs` — Malliavin-weighted single-pass
  `GreeksExt`.
- `pricing/malliavin_greeks/heston.rs` — the second `GreeksExt` impl.

## Related SKILLs

- `add-mc-variance-reduction` — explains the Common Random Numbers
  requirement that the single-pass `greeks()` override depends on.
- `calibration-pattern` — calibration results convert to pricers through `to_model()`; only
  `BsmPricer`, `HestonPricer`, `Merton1976Pricer` and the two digitals carry `greeks`.
- `release-checklist` — `website/content/docs/migration.mdx` should note any new Greek
  added to the public surface.
