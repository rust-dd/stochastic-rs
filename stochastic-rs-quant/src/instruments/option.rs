//! Caps, floors, collars and swaptions under Black-76, Bachelier and SABR vols, and Bermudan
//! swaptions on the Hull–White trinomial lattice.
//!
//! $$
//! \mathrm{Caplet}=N\\,\alpha\\,P(t,t_p)\\,\[F\Phi(d_1)-K\Phi(d_2)\],\quad
//! V_{\mathrm{swpn}}=A\\,\[s\Phi(d_1)-K\Phi(d_2)\]
//! $$
//!
//! Reference: Hagan et al. (2002), "Managing Smile Risk", Wilmott Mag., 84–108
//! Reference: Brigo & Mercurio (2006), "Interest Rate Models", 2nd ed., §1.5, §6.7, §13
//! Reference: Hull (2021), "Options, Futures, and Other Derivatives", 11th ed., §29

pub mod bermudan;
pub mod cap;
pub mod caplet;
pub mod cms;
pub mod jamshidian;
pub mod swaption;
pub mod types;
pub mod volatility;

pub use bermudan::BermudanDates;
pub use bermudan::BermudanSwaption;
pub use bermudan::BermudanTree;
pub use cap::Cap;
pub use cap::Collar;
pub use cap::Floor;
pub use caplet::bachelier_forward_caplet;
pub use caplet::bachelier_forward_floorlet;
pub use caplet::black_forward_caplet;
pub use caplet::black_forward_floorlet;
pub use caplet::caplet_price;
pub use cms::CmsCaplet;
pub use cms::CmsFloorlet;
pub use cms::CmsValuation;
pub use cms::hagan_linear_tsr_convexity_adjustment;
pub use jamshidian::JamshidianHullWhiteSwaption;
pub use jamshidian::JamshidianValuation;
pub use jamshidian::price_jamshidian_hull_white;
pub use swaption::EuropeanSwaption;
pub use types::BermudanSwaptionValuation;
pub use types::CapFloorValuation;
pub use types::CollarValuation;
pub use types::ExerciseSchedule;
pub use types::InterestRateOptionKind;
pub use types::SwaptionDirection;
pub use types::SwaptionValuation;
pub use types::TreeCouponSchedule;
pub use types::VolatilityQuoteKind;
pub use volatility::BachelierVolatility;
pub use volatility::BlackVolatility;
pub use volatility::SabrVolatility;
pub use volatility::ShiftedSabrVolatility;
pub use volatility::VolatilityModel;
