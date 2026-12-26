//! Bonds, deposits, FRAs, swaps (vanilla, basis, cross-currency, total-return), caps, floors and
//! swaptions valued off the curves; `EuropeanOption` and `DigitalOption` feed the engine harness.
//!
//! $$
//! V=\sum\_{i=1}^{n} D(t\_i)\\,C\_i,\qquad
//! S^\star=\frac{\mathrm{PV}\_{\mathrm{float}}}{\sum\_{i=1}^{n} D(t\_i)\\,\alpha\_i\\,N\_i}
//! $$
//!
//! Reference: Pallavicini & Tarenghi (2010), arXiv:1006.4767
//! Reference: Ivanovski, Stojanovski & Ivanovska (2012), arXiv:1206.6998

pub mod bond;
pub mod equity;
pub mod fra;
pub mod money_market;
pub mod option;
pub mod swap;

pub use bond::AmortizingFixedRateBond;
pub use bond::BondAnalytics;
pub use bond::BondPrice;
pub use bond::FixedRateBond;
pub use bond::FloatingRateBond;
pub use bond::InflationLinkedBond;
pub use bond::ZeroCouponBond;
pub use equity::DigitalKind;
pub use equity::DigitalOption;
pub use equity::EuropeanOption;
pub use fra::ForwardRateAgreement;
pub use fra::FraPosition;
pub use fra::FraValuation;
pub use money_market::Deposit;
pub use money_market::DepositValuation;
pub use option::BachelierVolatility;
pub use option::BermudanDates;
pub use option::BermudanSwaption;
pub use option::BermudanSwaptionValuation;
pub use option::BermudanTree;
pub use option::BlackVolatility;
pub use option::Cap;
pub use option::CapFloorValuation;
pub use option::CmsCaplet;
pub use option::CmsFloorlet;
pub use option::CmsValuation;
pub use option::Collar;
pub use option::CollarValuation;
pub use option::EuropeanSwaption;
pub use option::ExerciseSchedule;
pub use option::Floor;
pub use option::InterestRateOptionKind;
pub use option::JamshidianHullWhiteSwaption;
pub use option::JamshidianValuation;
pub use option::SabrVolatility;
pub use option::ShiftedSabrVolatility;
pub use option::SwaptionDirection;
pub use option::SwaptionValuation;
pub use option::TreeCouponSchedule;
pub use option::VolatilityModel;
pub use option::VolatilityQuoteKind;
pub use swap::BasisSwap;
pub use swap::BasisSwapValuation;
pub use swap::CrossCurrencyBasisSwap;
pub use swap::CrossCurrencyBasisSwapValuation;
pub use swap::CrossCurrencySwapDirection;
pub use swap::CurrencyLeg;
pub use swap::SwapValuation;
pub use swap::TotalReturnSwap;
pub use swap::TrsDirection;
pub use swap::TrsPeriod;
pub use swap::TrsValuation;
pub use swap::VanillaInterestRateSwap;
