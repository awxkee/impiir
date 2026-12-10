/*
 * // Copyright (c) Radzivon Bartoshyk 3/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::zpk::{bilinear_zpk, lp2bp_zpk, lp2hp_zpk, lp2lp_zpk};
use crate::{FilterType, ImpliirError, ZpkFilter};
use num_complex::Complex64;
use pxfm::f_tanpi;

/// Checks the sample rate and the band edges and returns the pre-warped analog frequencies
/// `4 * tan(pi * f / fs)` (the bilinear transform below runs at a sample rate of 2).
///
/// The comparisons are written so that NaN fails them.
pub(crate) fn warped_frequencies(
    ftype: FilterType,
    freqs: [f64; 2],
    fs: f64,
) -> Result<[f64; 2], ImpliirError> {
    let nyquist = fs / 2.0;
    match ftype {
        FilterType::Lowpass | FilterType::Highpass => {
            let f = freqs[0];
            if !(fs.is_finite() && f > 0.0 && f < nyquist) {
                return Err(ImpliirError::InvalidFrequency);
            }
            let wn = f / nyquist; // normalize to 0..1
            Ok([4.0 * f_tanpi(wn * 0.5), 0.0])
        }
        FilterType::Bandpass => {
            let (lo, hi) = (freqs[0], freqs[1]);
            if !(fs.is_finite() && lo > 0.0 && lo < hi && hi < nyquist) {
                return Err(ImpliirError::InvalidBandFrequencies);
            }
            let wn_lo = lo / nyquist;
            let wn_hi = hi / nyquist;
            Ok([4.0 * f_tanpi(wn_lo * 0.5), 4.0 * f_tanpi(wn_hi * 0.5)])
        }
    }
}

/// Turns an analog low-pass prototype into the digital filter that was asked for.
pub(crate) fn transform(prototype: ZpkFilter, ftype: FilterType, warped: [f64; 2]) -> ZpkFilter {
    let ZpkFilter { z, p, k } = prototype;
    let (z, p, k) = match ftype {
        FilterType::Lowpass => lp2lp_zpk(z, p, k, warped[0]),
        FilterType::Highpass => lp2hp_zpk(z, p, k, warped[0]),
        FilterType::Bandpass => {
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            lp2bp_zpk(z, p, k, wo, bw)
        }
    };
    let (z, p, k) = bilinear_zpk(z, p, k, 2.0);
    ZpkFilter { z, p, k }
}

pub(crate) fn filter_zpk(
    order: usize,
    rp: f64,
    ftype: FilterType,
    freqs: [f64; 2],
    fs: f64,
    filter: fn(usize, f64) -> ZpkFilter,
) -> Result<ZpkFilter, ImpliirError> {
    if order == 0 {
        return Err(ImpliirError::InvalidOrder);
    }
    let warped = warped_frequencies(ftype, freqs, fs)?;
    check_poles(transform(filter(order, rp), ftype, warped))
}

/// Rejects a digital design with a pole closer to the unit circle than `f64` can resolve.
///
/// Next to 1, doubles are 1.1e-16 apart, so the distance of a pole to the circle, which sets how
/// fast it decays, is lost when it is that small: the pole rounds onto the circle (a section that
/// never decays) or to one of the last doubles below 1 (a pole that decays orders of magnitude
/// faster than designed). A distance of at least 4 epsilon is held to within about 6%. Written
/// so that NaN fails.
pub(crate) fn check_poles(designed: ZpkFilter) -> Result<ZpkFilter, ImpliirError> {
    let too_close = |p: &Complex64| {
        let distance = 1.0 - p.norm();
        distance.is_nan() || distance < 4.0 * f64::EPSILON
    };
    if designed.p.iter().any(too_close) {
        return Err(ImpliirError::PolesTooCloseToUnitCircle);
    }
    Ok(designed)
}
