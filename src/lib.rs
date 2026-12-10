#![doc = include_str!("../README.md")]

use num_complex::Complex;
use std::error::Error;
use std::fmt::{Display, Formatter};

mod butter;
mod cheby1;
mod cheby2;
mod elliptic;
mod filter_zpk;
mod mla;
mod zpk;

pub use butter::ButterworthFilter;
pub use cheby1::Chebyshev1Filter;
pub use cheby2::Chebyshev2Filter;
pub use elliptic::EllipticFilter;

#[derive(Debug, Copy, Clone)]
pub struct SosFilter<T> {
    pub b: [T; 3],
    pub a: [T; 3],
}

impl<T> SosFilter<T> {
    pub fn new(b: [T; 3], a: [T; 3]) -> Self {
        Self { b, a }
    }
}

impl<T: Copy> From<[T; 6]> for SosFilter<T> {
    fn from(row: [T; 6]) -> Self {
        Self {
            b: [row[0], row[1], row[2]],
            a: [row[3], row[4], row[5]],
        }
    }
}

impl SosFilter<f64> {
    pub fn to_f32(&self) -> SosFilter<f32> {
        SosFilter::<f32>::new(
            self.b
                .iter()
                .map(|&x| x as f32)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
            self.a
                .iter()
                .map(|&x| x as f32)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
        )
    }
}

/// Transfer function coefficients `(b, a)`.
///
/// For high-order filters prefer [`Vec<SosFilter>`] (via [`.sos()`][ButterworthFilter::sos])
/// which is numerically more stable.
#[derive(Debug, Clone, PartialEq)]
pub struct BaFilter {
    /// Numerator polynomial coefficients, highest power first.
    pub b: Vec<f64>,
    /// Denominator polynomial coefficients, highest power first. `a[0]` is always 1.
    pub a: Vec<f64>,
}

/// Zeros, poles, and gain.
#[derive(Debug, Clone)]
pub struct ZpkFilter {
    /// Zeros of the transfer function.
    pub z: Vec<Complex<f64>>,
    /// Poles of the transfer function.
    pub p: Vec<Complex<f64>>,
    /// System gain.
    pub k: f64,
}

#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub enum ImpliirError {
    /// Filter order must be ≥ 1.
    InvalidOrder,
    /// Cutoff frequency must be strictly inside (0, Nyquist).
    InvalidFrequency,
    /// Bandpass requires two frequencies with 0 < low < high < Nyquist.
    InvalidBandFrequencies,
    InvalidRipple,
    InvalidAttenuation,
    /// Elliptic ripple and attenuation the analog prototype cannot be computed for in `f64`, for
    /// example an attenuation so high next to the ripple that their ratio underflows.
    InvalidRpRsCombination,
    /// The designed filter has a pole closer to the unit circle than `f64` can resolve: less than
    /// `4 * f64::EPSILON` from it, where the rounding of the pole changes how fast it decays by
    /// more than about 6%, or puts it on the circle (a section that never decays). Happens with
    /// a high order together with a low elliptic attenuation, a huge Chebyshev ripple, or a
    /// cutoff extremely close to 0 or to Nyquist.
    PolesTooCloseToUnitCircle,
}

impl Error for ImpliirError {}

impl Display for ImpliirError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            ImpliirError::InvalidOrder => f.write_str("Invalid order"),
            ImpliirError::InvalidFrequency => f.write_str("Invalid frequency"),
            ImpliirError::InvalidBandFrequencies => f.write_str("Invalid band frequencies"),
            ImpliirError::InvalidRipple => f.write_str("Invalid ripple"),
            ImpliirError::InvalidAttenuation => f.write_str("Invalid attenuation"),
            ImpliirError::InvalidRpRsCombination => f.write_str("Invalid rp/rs combination"),
            ImpliirError::PolesTooCloseToUnitCircle => {
                f.write_str("Poles closer to the unit circle than f64 can resolve")
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum FilterType {
    Lowpass,
    Highpass,
    Bandpass,
}
