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

use crate::filter_zpk::{check_poles, transform, warped_frequencies};
use crate::mla::{cdiv, cmul};
use crate::zpk::{zpk2sos, zpk2tf};
use crate::{BaFilter, FilterType, ImpliirError, SosFilter, ZpkFilter};
use num_complex::Complex64;
use pxfm::{
    f_asin, f_asinh, f_atan, f_cathetus, f_cosh, f_exp, f_exp10, f_exp10m1, f_hypot, f_rsqrt,
    f_sin, f_sincos, f_tanh,
};
use std::f64::consts::PI;

/// Builder for an elliptic (Cauer) IIR filter, matching `scipy.signal.ellip`.
///
/// Elliptic filters have equiripple in both the passband and stopband,
/// giving the sharpest possible rolloff for a given filter order and ripple
/// specification — at the cost of nonlinear phase response.
///
/// - `rp` — maximum passband ripple in dB (> 0)
/// - `rs` — minimum stopband attenuation in dB (> `rp`)
///
/// Three output formats are available:
/// - [`.sos()`][EllipticFilter::sos] — second-order sections (recommended)
/// - [`.ba()`][EllipticFilter::ba]   — transfer function `(b, a)` coefficients
/// - [`.zpk()`][EllipticFilter::zpk] — zeros, poles, gain
#[derive(Clone)]
pub struct EllipticFilter {
    order: usize,
    /// Maximum passband ripple in dB.
    rp: f64,
    /// Minimum stopband attenuation in dB.
    rs: f64,
    filter_type: FilterType,
    freqs: [f64; 2],
    /// Sample rate in Hz; defaults to 2.0 (normalised frequencies).
    fs: f64,
}

impl EllipticFilter {
    /// Create a new builder.
    ///
    /// - `order` — filter order (≥ 1)
    /// - `rp`    — maximum passband ripple in dB (> 0)
    /// - `rs`    — minimum stopband attenuation in dB (> rp)
    pub fn new(order: usize, rp: f64, rs: f64) -> Self {
        Self {
            order,
            rp,
            rs,
            filter_type: FilterType::Lowpass,
            freqs: [0.0; 2],
            fs: 2.0,
        }
    }

    pub fn lowpass(mut self, cutoff: f64) -> Self {
        self.filter_type = FilterType::Lowpass;
        self.freqs[0] = cutoff;
        self
    }

    pub fn highpass(mut self, cutoff: f64) -> Self {
        self.filter_type = FilterType::Highpass;
        self.freqs[0] = cutoff;
        self
    }

    pub fn bandpass(mut self, low: f64, high: f64) -> Self {
        self.filter_type = FilterType::Bandpass;
        self.freqs[0] = low;
        self.freqs[1] = high;
        self
    }

    /// Set the sample rate in Hz (default: `2.0`).
    pub fn sample_rate(mut self, fs: f64) -> Self {
        self.fs = fs;
        self
    }

    /// Design the filter and return second-order sections.
    pub fn sos(self) -> Result<Vec<SosFilter<f64>>, ImpliirError> {
        let zpk = elliptic_zpk(
            self.order,
            self.rp,
            self.rs,
            self.filter_type,
            self.freqs,
            self.fs,
        )?;
        Ok(zpk2sos(zpk))
    }

    /// Design the filter and return transfer function coefficients `(b, a)`.
    ///
    /// For orders above ~4 prefer [`.sos()`][EllipticFilter::sos].
    pub fn ba(self) -> Result<BaFilter, ImpliirError> {
        let zpk = elliptic_zpk(
            self.order,
            self.rp,
            self.rs,
            self.filter_type,
            self.freqs,
            self.fs,
        )?;
        Ok(zpk2tf(&zpk))
    }

    /// Design the filter and return zeros, poles, and gain.
    pub fn zpk(self) -> Result<ZpkFilter, ImpliirError> {
        elliptic_zpk(
            self.order,
            self.rp,
            self.rs,
            self.filter_type,
            self.freqs,
            self.fs,
        )
    }
}

// ─── pipeline ────────────────────────────────────────────────────────────────

fn elliptic_zpk(
    order: usize,
    rp: f64,
    rs: f64,
    ftype: FilterType,
    freqs: [f64; 2],
    fs: f64,
) -> Result<ZpkFilter, ImpliirError> {
    if order == 0 {
        return Err(ImpliirError::InvalidOrder);
    }
    // Written so that NaN fails. As for Chebyshev I, eps^2 = 10^(rp/10) - 1 must be large enough
    // that the passband gain 1 + eps^2 is not 1 in f64 (a ripple below about 5e-16 dB).
    let eps_sq = f_exp10m1(0.1 * rp);
    if !(rp > 0.0 && eps_sq.is_finite() && 1.0 + eps_sq > 1.0) {
        return Err(ImpliirError::InvalidRipple);
    }
    if !(rs > rp && rs.is_finite()) {
        return Err(ImpliirError::InvalidAttenuation);
    }
    let warped = warped_frequencies(ftype, freqs, fs)?;

    let (z, p, k) = ellipap(order, rp, rs)?;
    // Ripple and attenuation the prototype cannot be computed for, such as a ripple so small
    // that `10^(rp/10) - 1` underflows.
    if !(k.is_finite() && z.iter().chain(p.iter()).all(|c| c.is_finite())) {
        return Err(ImpliirError::InvalidRpRsCombination);
    }

    // A low attenuation with a high order puts poles extremely close to the unit circle (rp = 3,
    // rs = 5, order 16, cutoff 0.9: 1e-20 from it). SciPy returns a different filter there that
    // misses the requested ripple and attenuation; impiir reports it.
    check_poles(transform(ZpkFilter { z, p, k }, ftype, warped))
}

/// Analog elliptic lowpass prototype.
///
/// Returns `(zeros, poles, gain)` for an Nth-order elliptic filter with
/// `rp` dB passband ripple and `rs` dB stopband attenuation.
///
/// Uses the AGM (arithmetic-geometric mean) method for complete elliptic
/// integrals and the Landen ascending transformation for Jacobi elliptic
/// functions.
fn ellipap(
    order: usize,
    rp: f64,
    rs: f64,
) -> Result<(Vec<Complex64>, Vec<Complex64>, f64), ImpliirError> {
    // order=1: closed form
    if order == 1 {
        let p = -f_rsqrt(f_exp10m1(0.1 * rp));
        return Ok((vec![], vec![Complex64::new(p, 0.0)], -p));
    }

    let eps_sq = f_exp10m1(0.1 * rp);
    let ck1_sq = eps_sq / f_exp10m1(0.1 * rs);
    if ck1_sq == 0.0 {
        return Err(ImpliirError::InvalidRpRsCombination);
    }

    let n = order as f64;
    // m and its complement 1 - m, each to full relative precision: m is close to 1 for low
    // attenuation and high order, where 1 - m cannot be recovered from m.
    let (m, mc) = ellipdeg(order, ck1_sq);
    // K(m) = K(1 - mc)
    let capk = ellipkm1(mc);

    // scipy: j = arange(1 - N%2, N, 2)
    // Same j array is used for BOTH zeros and poles — one ellipj call per entry.
    // For even N: j = [1, 3, ..., N-1]
    // For odd  N: j = [0, 2, ..., N-1]  (j=0 gives sn=0, filtered out for zeros)
    let j_vals: Vec<f64> = {
        let start = 1 - (order % 2); // 0 for odd, 1 for even
        (start..order).step_by(2).map(|v| v as f64).collect()
    };

    // Evaluate ellipj once per j value; reuse (s, c, d) for both zeros and poles.
    let scj: Vec<(f64, f64, f64)> = j_vals
        .iter()
        .map(|&jv| {
            let (s, c, d, _) = ellipj(jv * capk / n, m, mc);
            (s, c, d)
        })
        .collect();

    // Zeros: z = i / (sqrt(m) * sn(j*K/N, m)), compress sn≈0 (happens at j=0)
    let zeros: Vec<Complex64> = scj
        .iter()
        .filter(|(s, _, _)| s.abs() > f64::EPSILON)
        .flat_map(|(s, _, _)| {
            let z = Complex64::new(0.0, 1.0 / (m.sqrt() * s));
            [z, z.conj()]
        })
        .collect();

    // v0: shift parameter that optimally places the poles
    let k1 = ellipk(ck1_sq);
    let r = arc_jac_sc1(f_rsqrt(eps_sq), ck1_sq);
    let v0 = capk * r / (n * k1);
    // The parameter is 1 - m, whose complement is m.
    let (sv, cv, dv, _) = ellipj(v0, mc, m);

    // Poles: p = -(c*d*sv*cv + i*s*dv) / (1 - (d*sv)^2)
    // Uses the same (s, c, d) from scj — NOT a separate j_pole range.
    let mut poles: Vec<Complex64> = scj
        .iter()
        .map(|(s, c, d)| {
            let num = Complex64::new(c * d * sv * cv, s * dv);
            let den = 1.0 - (d * sv).powi(2);
            -num / den
        })
        .collect();

    // Duplicate conjugates.
    // For odd order: the j=0 entry gives a real pole; only conjugate the complex ones.
    // For even order: all entries are complex; conjugate all.
    if order % 2 == 1 {
        let norm_sq: f64 = poles.iter().map(|p| p.norm_sqr()).sum::<f64>().sqrt();
        let threshold = f64::EPSILON * norm_sq;
        let extra: Vec<Complex64> = poles
            .iter()
            .filter(|p| p.im.abs() > threshold)
            .map(|p| p.conj())
            .collect();
        poles.extend(extra);
    } else {
        let extra: Vec<Complex64> = poles.iter().map(|p| p.conj()).collect();
        poles.extend(extra);
    }

    // Gain
    let prod_neg_p: Complex64 = poles
        .iter()
        .fold(Complex64::from(1.0), |acc, &p| cmul(acc, -p));
    let prod_neg_z: Complex64 = zeros
        .iter()
        .fold(Complex64::from(1.0), |acc, &z| cmul(acc, -z));
    let mut k = cdiv(prod_neg_p, prod_neg_z).re;
    if order.is_multiple_of(2) {
        // sqrt(1 + eps^2) = 10^(rp / 20), exactly
        k /= f_exp10(0.05 * rp);
    }

    Ok((zeros, poles, k))
}

/// Complete elliptic integral of the first kind K(m) via AGM.
///
/// `m` is the parameter (not the modulus k); K(m) = K(k²).
/// Valid for `m` in `[0, 1)`.
fn ellipk(m: f64) -> f64 {
    if m == 0.0 {
        return PI / 2.0;
    }
    if m >= 1.0 {
        return f64::INFINITY;
    }
    let mut a = 1.0_f64;
    let mut b = (1.0 - m).sqrt();
    for _ in 0..100 {
        let a_new = (a + b) / 2.0;
        let b_new = (a * b).sqrt();
        // Stop when converged or when floats no longer change (stall detection)
        if (a_new - b_new).abs() < 1e-16 * a_new || a_new == a || b_new == b {
            return PI / (2.0 * a_new);
        }
        a = a_new;
        b = b_new;
    }
    PI / (2.0 * a)
}

/// `K(1 - p)`, the complete elliptic integral of the first kind around `m = 1`, like SciPy's
/// `ellipkm1`.
///
/// `p` is the stopband-to-passband ratio and gets as small as 1e-15 for 150 dB of attenuation.
/// `ellipk(1.0 - p)` would lose its digits in the subtraction (and is infinite once
/// `1.0 - p == 1.0`); here the AGM starts from `sqrt(p)` directly.
fn ellipkm1(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::INFINITY;
    }
    let mut a = 1.0_f64;
    let mut b = p.sqrt();
    for _ in 0..100 {
        let a_new = (a + b) / 2.0;
        let b_new = (a * b).sqrt();
        if (a_new - b_new).abs() < 1e-16 * a_new || a_new == a || b_new == b {
            return PI / (2.0 * a_new);
        }
        a = a_new;
        b = b_new;
    }
    PI / (2.0 * a)
}

/// Jacobi elliptic functions `(sn, cn, dn, phi)` for real `u` and parameter `m`.
///
/// Uses the AGM descending Landen transformation.
///
/// `mc` is the complementary parameter `1 - m`, passed in by the caller who knows it best.
fn ellipj(u: f64, m: f64, mc: f64) -> (f64, f64, f64, f64) {
    if m == 0.0 {
        let (us, uc) = f_sincos(u);
        return (us, uc, 1.0, u);
    }
    if mc == 0.0 {
        let t = f_tanh(u);
        let s = 1.0 / f_cosh(u);
        return (t, s, s, u);
    }

    // Build AGM sequence
    let mut a_seq = vec![1.0_f64];
    let mut b_seq = vec![mc.sqrt()];
    let mut c_seq = vec![m.sqrt()];
    while c_seq.last().unwrap().abs() > 1e-16 * a_seq.last().unwrap() {
        let a_last = *a_seq.last().unwrap();
        let b_last = *b_seq.last().unwrap();
        a_seq.push((a_last + b_last) / 2.0);
        b_seq.push((a_last * b_last).sqrt());
        c_seq.push((a_last - b_last) / 2.0);
        if a_seq.len() > 100 {
            break;
        }
    }

    let n = a_seq.len() - 1;
    let mut phi = (2_f64.powi(n as i32)) * a_seq[n] * u;
    for i in (1..=n).rev() {
        let sin_phi = (c_seq[i] / a_seq[i] * f_sin(phi)).clamp(-1.0, 1.0);
        phi = (f_asin(sin_phi) + phi) / 2.0;
    }

    let (sn, cn) = f_sincos(phi);
    // dn^2 = 1 - m sn^2 = cn^2 + mc sn^2, a sum of squares without cancellation
    let dn = f_hypot(cn, mc.sqrt() * sn);
    (sn, cn, dn, phi)
}

/// Solve the degree equation `N * K(m) / K'(m) = K1(m1) / K1'(m1)` for `m`
/// using nome-based iteration (Orfanidis Eq. 49).
///
/// Returns `(m, 1 - m)`, each to full relative precision.
fn ellipdeg(order: usize, m1: f64) -> (f64, f64) {
    let k1 = ellipk(m1);
    let k1p = ellipkm1(m1);
    // ln of the nome q = q1^(1/N), with q1 = exp(-pi K1'/K1)
    let ln_q = -PI * k1p / (k1 * order as f64);
    if ln_q <= -PI {
        // q <= exp(-pi): the series in q converges quickly and m is at most 1/2.
        let m = nome_to_parameter(f_exp(ln_q));
        (m, 1.0 - m)
    } else {
        // q close to 1 (low attenuation, high order), where the series in q converges slowly and
        // m is so close to 1 that 1 - m cannot be had from it. Jacobi's imaginary transformation
        // swaps the roles: the complementary nome q' = exp(pi^2 / ln q) is small and gives 1 - m
        // directly, by the same series.
        let mc = nome_to_parameter(f_exp(PI * PI / ln_q));
        (1.0 - mc, mc)
    }
}

/// The parameter `m` of nome `q`: `m = 16 q (sum q^(i(i+1)) / (1 + 2 sum q^(i^2)))^4`.
fn nome_to_parameter(q: f64) -> f64 {
    // SciPy sums this many terms (`_ELLIPDEG_MMAX`). With q at most exp(-pi), the last terms
    // are below 1e-60; SciPy also uses the series for larger q, where seven terms are not
    // enough (order 8 with rp = 3, rs = 5 had 3.7 dB of ripple with five).
    const MMAX: usize = 7;
    let q_pow = |e: usize| q.powi(e as i32);

    let num: f64 = (0..=MMAX).map(|i| q_pow(i * (i + 1))).sum();
    let den: f64 = 1.0 + 2.0 * (1..=MMAX + 1).map(|i| q_pow(i * i)).sum::<f64>();

    16.0 * q * (num / den).powi(4)
}

/// Real inverse Jacobi sc with complementary modulus: solves `w = sc(z, 1 - m)` for real `z`.
///
/// `sc(z, 1 - m) = -i sn(i z, m)`, so `z` is the imaginary part of the inverse sn of `i w`, which
/// the ascending Landen transformation gives (Orfanidis Eq. 56, SciPy's `_arc_jac_sn`). For a
/// purely imaginary argument every step of that transformation stays purely imaginary, so it
/// runs here on the imaginary part in real arithmetic:
///
/// - `sqrt(1 - k^2 w^2)` becomes `hypot(1, k W)`,
/// - the final `asin(i W)` becomes `i asinh(W)`.
///
/// The complex form loses digits for large `W` (a small passband ripple makes `W = 1 / eps`
/// large): complex `asin` evaluates `ln(-W + sqrt(1 + W^2))`, which cancels. With 1e-8 dB of
/// ripple the result was off by 5e-9.
fn arc_jac_sc1(w: f64, m: f64) -> f64 {
    let k = m.sqrt();
    if k.is_nan() || k > 1.0 {
        return f64::NAN;
    }
    if k == 1.0 {
        // sn^-1(x, 1) = atanh(x), and atanh(i W) = i atan(W)
        return f_atan(w);
    }

    // Landen sequence of moduli
    let mut ks = vec![k];
    for _ in 0..20 {
        let k_last = *ks.last().unwrap();
        // k' = sqrt(1 - k^2), and (1 - k') / (1 + k') = (k / (1 + k'))^2 without the
        // cancellation in 1 - k' for small k (large attenuation)
        let kp = f_cathetus(1.0, k_last);
        let t = k_last / (1.0 + kp);
        let k_next = t * t;
        ks.push(k_next);
        if k_next.abs() < 1e-16 {
            break;
        }
    }

    let k_prod: f64 = ks[1..].iter().map(|&ki| 1.0 + ki).product();
    let cap_k = k_prod * PI / 2.0;

    // Ascending iteration on the imaginary part
    let mut wn = w;
    for (&kn, &knext) in ks[..ks.len() - 1].iter().zip(ks[1..].iter()) {
        wn = 2.0 * wn / ((1.0 + knext) * (1.0 + f_hypot(1.0, kn * wn)));
    }

    cap_k * (2.0 / PI) * f_asinh(wn)
}

// ─── tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod elliptic_tests {
    use super::*;
    use crate::SosFilter;
    use crate::zpk::zpk2tf;

    const ATOL: f64 = 1e-7;

    fn assert_sos_close(got: &[SosFilter<f64>], expected: &[[f64; 6]], label: &str) {
        assert_eq!(
            got.len(),
            expected.len(),
            "{label}: got {} sections, expected {}",
            got.len(),
            expected.len()
        );
        for (i, (s, e)) in got.iter().zip(expected).enumerate() {
            for (j, (&g, &ex)) in s.b.iter().chain(s.a.iter()).zip(e).enumerate() {
                let err = (g - ex).abs();
                assert!(
                    err <= ATOL + ATOL * ex.abs(),
                    "{label} section {i} coeff {j}: got {g:.10e}, expected {ex:.10e}, err={err:.3e}"
                );
            }
        }
    }

    fn assert_vec_close(got: &[f64], expected: &[f64], label: &str) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            let err = (g - e).abs();
            assert!(
                err <= ATOL + ATOL * e.abs(),
                "{label}[{i}]: got {g:.10e}, expected {e:.10e}, err={err:.3e}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Reproduce in Python:
    //   from scipy.signal import ellip
    //   sos = ellip(N, rp, rs, freq, btype='...', fs=fs, output='sos')
    //   b, a = ellip(N, rp, rs, freq, btype='...', fs=fs, output='ba')
    //   z, p, k = ellip(N, rp, rs, freq, btype='...', fs=fs, output='zpk')
    // -----------------------------------------------------------------------

    /// ellip(2, 1.0, 40.0, 100.0, btype='low', fs=1000.0)
    #[test]
    fn test_lowpass_order2() {
        let f = EllipticFilter::new(2, 1.0, 40.0)
            .lowpass(100.0)
            .sample_rate(1000.0);
        let sos = f.clone().sos().unwrap();
        let ba = f.clone().ba().unwrap();
        let zpk = f.zpk().unwrap();
        let expected_sos = [[
            7.76415285226175339e-02,
            1.28102389780719333e-01,
            7.76415285226175200e-02,
            1.00000000000000000e+00,
            -1.20005151271612331e+00,
            5.18015213735451896e-01,
        ]];
        let expected_b = vec![
            7.76415285226175339e-02,
            1.28102389780719333e-01,
            7.76415285226175200e-02,
        ];
        let expected_a = vec![
            1.00000000000000000e+00,
            -1.20005151271612331e+00,
            5.18015213735451896e-01,
        ];
        assert_sos_close(&sos, &expected_sos, "ellip lowpass n=2 sos");
        assert_vec_close(&ba.b, &expected_b, "ellip lowpass n=2 b");
        assert_vec_close(&ba.a, &expected_a, "ellip lowpass n=2 a");
        assert_eq!(zpk.z.len(), 2);
        assert_eq!(zpk.p.len(), 2);
        assert!(
            (zpk.k - 7.76415285226175339e-02_f64).abs() < 1e-7,
            "gain {}",
            zpk.k
        );
    }

    /// ellip(3, 3.0, 60.0, 200.0, btype='high', fs=1000.0)
    #[test]
    fn test_highpass_order3() {
        let f = EllipticFilter::new(3, 3.0, 60.0)
            .highpass(200.0)
            .sample_rate(1000.0);
        let sos = f.clone().sos().unwrap();
        let ba = f.clone().ba().unwrap();
        let zpk = f.zpk().unwrap();
        let expected_sos = [
            [
                1.61016948254104786e-01,
                -3.06624681795000464e-01,
                1.61016948254104786e-01,
                1.00000000000000000e+00,
                4.10289446033275829e-01,
                0.00000000000000000e+00,
            ],
            [
                1.00000000000000000e+00,
                -1.00000000000000000e+00,
                0.00000000000000000e+00,
                1.00000000000000000e+00,
                -3.99768661152529736e-01,
                7.32323342541485234e-01,
            ],
        ];
        let expected_b = vec![
            1.61016948254104786e-01,
            -4.67641630049105306e-01,
            4.67641630049105306e-01,
            -1.61016948254104786e-01,
        ];
        let expected_a = vec![
            1.00000000000000000e+00,
            1.05207848807460924e-02,
            5.68302480015749456e-01,
            3.00464538528582903e-01,
        ];
        assert_sos_close(&sos, &expected_sos, "ellip highpass n=3 sos");
        assert_vec_close(&ba.b, &expected_b, "ellip highpass n=3 b");
        assert_vec_close(&ba.a, &expected_a, "ellip highpass n=3 a");
        assert_eq!(zpk.z.len(), 3);
        assert_eq!(zpk.p.len(), 3);
        assert!(
            (zpk.k - 1.61016948254104786e-01_f64).abs() < 1e-7,
            "gain {}",
            zpk.k
        );
    }

    /// ellip(4, 0.5, 80.0, [100.0, 300.0], btype='band', fs=1000.0)
    #[test]
    fn test_bandpass_order4() {
        let f = EllipticFilter::new(4, 0.5, 80.0)
            .bandpass(100.0, 300.0)
            .sample_rate(1000.0);
        let sos = f.clone().sos().unwrap();
        let ba = f.clone().ba().unwrap();
        let zpk = f.zpk().unwrap();
        let expected_sos = [
            [
                3.38877107791935375e-02,
                6.69392465351462823e-02,
                3.38877107791935445e-02,
                1.00000000000000000e+00,
                -8.34433384262342759e-02,
                5.20221206762832677e-01,
            ],
            [
                1.00000000000000000e+00,
                -1.99504055026488092e+00,
                1.00000000000000022e+00,
                1.00000000000000000e+00,
                -1.02078622222406690e+00,
                6.07500461344596232e-01,
            ],
            [
                1.00000000000000000e+00,
                1.86594297631455741e+00,
                1.00000000000000022e+00,
                1.00000000000000000e+00,
                5.84987724857857105e-01,
                8.19389347428538972e-01,
            ],
            [
                1.00000000000000000e+00,
                -1.97244993943867031e+00,
                1.00000000000000000e+00,
                1.00000000000000000e+00,
                -1.53405601755750132e+00,
                8.85137193302973913e-01,
            ],
        ];
        let expected_b = vec![
            3.38877107791935375e-02,
            -4.27738778731329324e-03,
            -1.22647521321135267e-01,
            3.85043718511953294e-03,
            1.78444680721969950e-01,
            3.85043718511953901e-03,
            -1.22647521321135294e-01,
            -4.27738778731331752e-03,
            3.38877107791935583e-02,
        ];
        let expected_a = vec![
            1.00000000000000000e+00,
            -2.05329785334994552e+00,
            3.06801134340021342e+00,
            -3.36329434563726304e+00,
            3.38860408701129945e+00,
            -2.46689876581910017e+00,
            1.56476989132644384e+00,
            -6.55521079070339296e-01,
            2.29211059128408584e-01,
        ];
        assert_sos_close(&sos, &expected_sos, "ellip bandpass n=4 sos");
        assert_vec_close(&ba.b, &expected_b, "ellip bandpass n=4 b");
        assert_vec_close(&ba.a, &expected_a, "ellip bandpass n=4 a");
        assert_eq!(zpk.z.len(), 8);
        assert_eq!(zpk.p.len(), 8);
        assert!(
            (zpk.k - 3.38877107791935375e-02_f64).abs() < 1e-7,
            "gain {}",
            zpk.k
        );
    }

    /// ellip(2, 1.0, 40.0, 0.1, btype='low', fs=2.0) — normalised
    #[test]
    fn test_normalised_lp_order2() {
        let f = EllipticFilter::new(2, 1.0, 40.0)
            .lowpass(0.1)
            .sample_rate(2.0);
        let sos = f.clone().sos().unwrap();
        let ba = f.clone().ba().unwrap();
        let zpk = f.zpk().unwrap();
        let expected_sos = [[
            2.89617809426324056e-02,
            2.46089541426474274e-02,
            2.89617809426324126e-02,
            1.00000000000000000e+00,
            -1.61942888409922547e+00,
            7.12031890162515668e-01,
        ]];
        let expected_b = vec![
            2.89617809426324056e-02,
            2.46089541426474274e-02,
            2.89617809426324126e-02,
        ];
        let expected_a = vec![
            1.00000000000000000e+00,
            -1.61942888409922547e+00,
            7.12031890162515668e-01,
        ];
        assert_sos_close(&sos, &expected_sos, "ellip normalised lowpass n=2 sos");
        assert_vec_close(&ba.b, &expected_b, "ellip normalised lowpass n=2 b");
        assert_vec_close(&ba.a, &expected_a, "ellip normalised lowpass n=2 a");
        assert_eq!(zpk.z.len(), 2);
        assert_eq!(zpk.p.len(), 2);
        assert!(
            (zpk.k - 2.89617809426324056e-02_f64).abs() < 1e-7,
            "gain {}",
            zpk.k
        );
    }

    /// ellip(3, 0.5, 60.0, 0.2, btype='low', fs=2.0) — normalised, odd order
    #[test]
    fn test_normalised_lp_order3() {
        let f = EllipticFilter::new(3, 0.5, 60.0)
            .lowpass(0.2)
            .sample_rate(2.0);
        let sos = f.clone().sos().unwrap();
        let ba = f.clone().ba().unwrap();
        let zpk = f.zpk().unwrap();
        let expected_sos = [
            [
                1.90435342703293466e-02,
                2.42938495504018415e-02,
                1.90435342703293431e-02,
                1.00000000000000000e+00,
                -6.58662344673364819e-01,
                0.00000000000000000e+00,
            ],
            [
                1.00000000000000000e+00,
                1.00000000000000000e+00,
                0.00000000000000000e+00,
                1.00000000000000000e+00,
                -1.33124084937645559e+00,
                6.96749413214023172e-01,
            ],
        ];
        let expected_b = vec![
            1.90435342703293466e-02,
            4.33373838207311846e-02,
            4.33373838207311846e-02,
            1.90435342703293431e-02,
        ];
        let expected_a = vec![
            1.00000000000000000e+00,
            -1.98990319404982041e+00,
            1.57358763238928123e+00,
            -4.58922602157339599e-01,
        ];
        assert_sos_close(&sos, &expected_sos, "ellip normalised lowpass n=3 sos");
        assert_vec_close(&ba.b, &expected_b, "ellip normalised lowpass n=3 b");
        assert_vec_close(&ba.a, &expected_a, "ellip normalised lowpass n=3 a");
        assert_eq!(zpk.z.len(), 3);
        assert_eq!(zpk.p.len(), 3);
        assert!(
            (zpk.k - 1.90435342703293466e-02_f64).abs() < 1e-7,
            "gain {}",
            zpk.k
        );
    }

    // ── ZPK round-trip ───────────────────────────────────────────────────────

    #[test]
    fn test_zpk_ba_roundtrip() {
        let ba = EllipticFilter::new(3, 3.0, 60.0)
            .highpass(200.0)
            .sample_rate(1000.0)
            .ba()
            .unwrap();
        let zpk = EllipticFilter::new(3, 3.0, 60.0)
            .highpass(200.0)
            .sample_rate(1000.0)
            .zpk()
            .unwrap();
        let ba_rt = zpk2tf(&zpk);
        assert_vec_close(&ba_rt.b, &ba.b, "elliptic roundtrip b");
        assert_vec_close(&ba_rt.a, &ba.a, "elliptic roundtrip a");
    }

    /// Elliptic filters have finite zeros (unlike Butterworth/Chebyshev I)
    #[test]
    fn test_has_finite_zeros() {
        let zpk = EllipticFilter::new(4, 1.0, 40.0)
            .lowpass(100.0)
            .sample_rate(1000.0)
            .zpk()
            .unwrap();
        // Order-4 lowpass: 4 zeros, none should be exactly at -1
        assert_eq!(zpk.z.len(), 4);
        let all_at_minus_one = zpk
            .z
            .iter()
            .all(|z| (z.re + 1.0).abs() < 1e-6 && z.im.abs() < 1e-6);
        assert!(
            !all_at_minus_one,
            "elliptic zeros should not all be at z=-1"
        );
    }

    #[test]
    fn test_normalised_bp_order4() {
        let f = EllipticFilter::new(4, 1.0, 60.0)
            .bandpass(0.1, 0.4)
            .sample_rate(2.0);
        let sos = f.clone().sos().unwrap();
        let ba = f.clone().ba().unwrap();
        let zpk = f.zpk().unwrap();
        let expected_sos = [
            [
                1.55353890977011216e-02,
                2.65019241865987881e-02,
                1.55353890977011251e-02,
                1.00000000000000000e+00,
                -1.01185898156845511e+00,
                6.47165935354563904e-01,
            ],
            [
                1.00000000000000000e+00,
                -1.99580104102376810e+00,
                1.00000000000000022e+00,
                1.00000000000000000e+00,
                -1.59659496996155026e+00,
                7.83953319520538261e-01,
            ],
            [
                1.00000000000000000e+00,
                8.52472860716617653e-01,
                1.00000000000000022e+00,
                1.00000000000000000e+00,
                -5.83328423553997721e-01,
                8.54731655081845787e-01,
            ],
            [
                1.00000000000000000e+00,
                -1.97880462190522444e+00,
                1.00000000000000022e+00,
                1.00000000000000000e+00,
                -1.85341401934793981e+00,
                9.49992632344384691e-01,
            ],
        ];
        let expected_b = vec![
            1.55353890977011216e-02,
            -2.20016237104663920e-02,
            -1.18847337351259859e-02,
            1.16676467497352720e-03,
            3.43830230901177175e-02,
            1.16676467497353067e-03,
            -1.18847337351259963e-02,
            -2.20016237104664059e-02,
            1.55353890977011355e-02,
        ];
        let expected_a = vec![
            1.00000000000000000e+00,
            -5.04519639443194290e+00,
            1.22886520347314949e+01,
            -1.89164062199133589e+01,
            2.01400507241080255e+01,
            -1.51401312837241537e+01,
            7.84367027018817176e+00,
            -2.56798417291641590e+00,
            4.11960786240429810e-01,
        ];
        assert_sos_close(&sos, &expected_sos, "ellip normalised bandpass n=4 sos");
        assert_vec_close(&ba.b, &expected_b, "ellip normalised bandpass n=4 b");
        assert_vec_close(&ba.a, &expected_a, "ellip normalised bandpass n=4 a");
        assert_eq!(zpk.z.len(), 8);
        assert_eq!(zpk.p.len(), 8);
        assert!(
            (zpk.k - 1.55353890977011216e-02_f64).abs() < 1e-7,
            "gain {}",
            zpk.k
        );
    }

    /// Like `assert_sos_close` with a tolerance of its own, for designs at the edge of what the
    /// method resolves (SciPy and this crate then agree to about 1e-6).
    fn assert_sos_close_tol(got: &[SosFilter<f64>], expected: &[[f64; 6]], tol: f64, label: &str) {
        assert_eq!(got.len(), expected.len(), "{label}: number of sections");
        for (i, (s, e)) in got.iter().zip(expected).enumerate() {
            for (j, (&g, &ex)) in s.b.iter().chain(s.a.iter()).zip(e).enumerate() {
                let err = (g - ex).abs();
                assert!(
                    err <= tol + tol * ex.abs(),
                    "{label} section {i} coeff {j}: got {g:.10e}, expected {ex:.10e}, err={err:.3e}"
                );
            }
        }
    }

    // Low attenuation with a high order puts the nome of the degree equation close to 1, where
    // its series converges slowly: five terms were far off, SciPy's seven are still off by up to
    // 6e-4, and impiir now uses the complementary nome (exact, see the `_is_exact` tests below).
    // These tests keep impiir within that distance of SciPy. High attenuation needs K(1 - m1) for
    // a tiny m1.

    // scipy.signal.ellip, output="sos"; see the test name for the arguments
    #[test]
    fn test_scipy_order16_rp1_rs10() {
        let sos = EllipticFilter::new(16, 1.0, 10.0)
            .lowpass(0.1)
            .sos()
            .unwrap();
        let expected = [
            [
                0.2925156078090545,
                -0.5202161256163009,
                0.29251560780905445,
                1.0,
                -1.7186475268237116,
                0.7950800832614547,
            ],
            [
                1.0,
                -1.8985562798036455,
                1.0000000000000002,
                1.0,
                -1.8922339148542013,
                0.9889656206844617,
            ],
            [
                1.0,
                -1.9019600097450133,
                1.0000000000000004,
                1.0,
                -1.9016772267876931,
                0.9995132311857906,
            ],
            [
                1.0,
                -1.9021063429781258,
                0.9999999999999999,
                1.0,
                -1.902093959948949,
                0.9999786970201155,
            ],
            [
                1.0,
                -1.9021127399312534,
                0.9999999999999998,
                1.0,
                -1.9021121981733238,
                0.9999990680179495,
            ],
            [
                1.0,
                -1.9021130197772107,
                1.0,
                1.0,
                -1.902112996076235,
                0.9999999592274295,
            ],
            [
                1.0,
                -1.9021130320199084,
                1.0,
                1.0,
                -1.9021130309832295,
                0.9999999982164215,
            ],
            [
                1.0,
                -1.9021130325544815,
                1.0,
                1.0,
                -1.902113032513629,
                0.999999999925379,
            ],
        ];
        // SciPy's own error here is about 6e-4
        assert_sos_close_tol(&sos, &expected, 1e-3, "order16_rp1_rs10");
    }

    // scipy.signal.ellip, output="sos"; see the test name for the arguments
    #[test]
    fn test_scipy_order8_rp3_rs5() {
        let sos = EllipticFilter::new(8, 3.0, 5.0).lowpass(0.1).sos().unwrap();
        let expected = [
            [
                0.5498895016036611,
                -1.0347969137068347,
                0.5498895016036611,
                1.0,
                -1.8521934926108237,
                0.9440376535932993,
            ],
            [
                1.0,
                -1.9020698517195347,
                0.9999999999999998,
                1.0,
                -1.9019906390446593,
                0.9998627906281035,
            ],
            [
                1.0,
                -1.9021129316468375,
                1.0000000000000004,
                1.0,
                -1.9021127464214873,
                0.9999996792157541,
            ],
            [
                1.0,
                -1.9021130323310242,
                1.0,
                1.0,
                -1.9021130319003514,
                0.9999999992518671,
            ],
        ];
        // SciPy's own error here is about 4e-5
        assert_sos_close_tol(&sos, &expected, 1e-4, "order8_rp3_rs5");
    }

    /// The exact design, computed with 60 digits. SciPy's coefficients for these arguments are off by
    /// about 6e-4 (1.0001 dB of ripple, -10.0056 dB in the stopband): it sums seven terms of a
    /// nome series that converges slowly here. impiir uses the complementary nome instead.
    #[test]
    fn test_order16_rp1_rs10_is_exact() {
        let z = EllipticFilter::new(16, 1.0, 10.0)
            .lowpass(0.1)
            .zpk()
            .unwrap();
        let tol = 1e-12;
        let k = 0.29270362228595983;
        assert!((z.k - k).abs() <= tol * k.abs(), "gain {}", z.k);
        assert_roots_close(
            &z.p,
            &[
                (0.85932466511838779, -0.23804526697891208),
                (0.85932466511838779, 0.23804526697891208),
                (0.94612116944313914, -0.30631840303355714),
                (0.94612116944313914, 0.30631840303355714),
                (0.95083895164303406, -0.30890019067171957),
                (0.95083895164303406, 0.30890019067171957),
                (0.95104700132819228, -0.30901189022868893),
                (0.95104700132819228, 0.30901189022868893),
                (0.95105610030695170, -0.30901677125047662),
                (0.95105610030695170, 0.30901677125047662),
                (0.95105649810403525, -0.30901698463536833),
                (0.95105649810403525, 0.30901698463536833),
                (0.95105651549507183, -0.30901699396416257),
                (0.95105651549507183, 0.30901699396416257),
                (0.95105651625700647, -0.30901699437222327),
                (0.95105651625700647, 0.30901699437222327),
            ],
            tol,
            "poles",
        );
        assert_roots_close(
            &z.z,
            &[
                (0.88924234546688762, -0.45743639014462819),
                (0.88924234546688762, 0.45743639014462819),
                (0.94928000473467424, -0.31443198407753759),
                (0.94928000473467424, 0.31443198407753759),
                (0.95098013634287347, -0.30925196892063562),
                (0.95098013634287347, 0.30925196892063562),
                (0.95105317952684959, -0.30902726370317231),
                (0.95105317952684959, 0.30902726370317231),
                (0.95105637041757628, -0.30901744333960491),
                (0.95105637041757628, 0.30901744333960491),
                (0.95105650991278932, -0.30901701401784412),
                (0.95105650991278932, 0.30901701401784412),
                (0.95105651601123095, -0.30901699524877139),
                (0.95105651601123095, 0.30901699524877139),
                (0.95105651627733493, -0.30901699442978757),
                (0.95105651627733493, 0.30901699442978757),
            ],
            tol,
            "zeros",
        );
    }

    /// The exact design, computed with 60 digits. SciPy's coefficients for these arguments are off by
    /// about 4e-5 (3.00015 dB of ripple, -5.0003 dB in the stopband): it sums seven terms of a
    /// nome series that converges slowly here. impiir uses the complementary nome instead.
    #[test]
    fn test_order8_rp3_rs5_is_exact() {
        let z = EllipticFilter::new(8, 3.0, 5.0).lowpass(0.1).zpk().unwrap();
        let tol = 1e-12;
        let k = 0.54991192981437018;
        assert!((z.k - k).abs() <= tol * k.abs(), "gain {}", z.k);
        assert_roots_close(
            &z.p,
            &[
                (0.92609877079195038, -0.29391219836741889),
                (0.92609877079195038, 0.29391219836741889),
                (0.95099534008816340, -0.30898333711859445),
                (0.95099534008816340, 0.30898333711859445),
                (0.95105637329381866, -0.30901691575967547),
                (0.95105637329381866, 0.30901691575967547),
                (0.95105651595046181, -0.30901699422631723),
                (0.95105651595046181, 0.30901699422631723),
            ],
            tol,
            "poles",
        );
        assert_roots_close(
            &z.z,
            &[
                (0.94091486151342997, -0.33864320956304867),
                (0.94091486151342997, 0.33864320956304867),
                (0.95103493378061227, -0.30908341063361267),
                (0.95103493378061227, 0.30908341063361267),
                (0.95105646585427313, -0.30901714961597164),
                (0.95105646585427313, 0.30901714961597164),
                (0.95105651616562447, -0.30901699477359701),
                (0.95105651616562447, 0.30901699477359701),
            ],
            tol,
            "zeros",
        );
    }

    // scipy.signal.ellip, output="sos"; see the test name for the arguments
    #[test]
    fn test_scipy_order6_rp01_rs140() {
        let sos = EllipticFilter::new(6, 0.1, 140.0)
            .lowpass(0.1)
            .sos()
            .unwrap();
        let expected = [
            [
                7.423575411802428e-06,
                1.2990176484510582e-05,
                7.423575411802426e-06,
                1.0,
                -1.7379272060641244,
                0.7613661335772226,
            ],
            [
                1.0,
                0.675176583783562,
                1.0000000000000002,
                1.0,
                -1.759978352721124,
                0.8229592646397426,
            ],
            [
                1.0,
                0.08427283945294636,
                1.0,
                1.0,
                -1.8263432045501315,
                0.9327055434391128,
            ],
        ];
        assert_sos_close_tol(&sos, &expected, 1e-5, "order6_rp01_rs140");
    }

    // scipy.signal.ellip, output="sos"; see the test name for the arguments
    #[test]
    fn test_scipy_order4_rp01_rs150() {
        let sos = EllipticFilter::new(4, 0.1, 150.0)
            .lowpass(0.1)
            .sos()
            .unwrap();
        let expected = [
            [
                0.000387457940335248,
                0.0007699038843272831,
                0.00038745794033524794,
                1.0,
                -1.6168119466948805,
                0.6681614243979885,
            ],
            [
                1.0,
                1.925779333574963,
                0.9999999999999999,
                1.0,
                -1.730761399800722,
                0.8502338226819599,
            ],
        ];
        assert_sos_close_tol(&sos, &expected, 1e-5, "order4_rp01_rs150");
    }

    // scipy.signal.ellip, output="sos"; see the test name for the arguments
    #[test]
    fn test_scipy_order5_rp1_rs200_highpass() {
        let sos = EllipticFilter::new(5, 1.0, 200.0)
            .highpass(0.3)
            .sos()
            .unwrap();
        let expected = [
            [
                0.12382047598306184,
                -0.24760980092372695,
                0.12382047598306183,
                1.0,
                0.27529008057799637,
                0.0,
            ],
            [1.0, -1.0, 0.0, 1.0, -0.36604013725852846, 0.485460822891184],
            [
                1.0,
                -1.9993415450229024,
                0.9999999999999999,
                1.0,
                -1.0883777481971082,
                0.8638882680615885,
            ],
        ];
        assert_sos_close_tol(&sos, &expected, 1e-5, "order5_rp1_rs200_highpass");
    }

    #[test]
    fn test_ellipkm1_matches_ellipk_and_stays_accurate() {
        // where the subtraction is harmless the two must agree
        for p in [0.9, 0.5, 0.1, 1e-3] {
            let (a, b) = (ellipkm1(p), ellipk(1.0 - p));
            assert!((a - b).abs() < 1e-13 * b, "p={p}: {a} vs {b}");
        }
        // K(1 - p) -> ln(4 / sqrt(p)) as p -> 0
        for p in [1e-12f64, 1e-20, 1e-30] {
            let expected = (4.0 / p.sqrt()).ln();
            let got = ellipkm1(p);
            assert!(
                (got - expected).abs() < 1e-9 * expected,
                "p={p}: {got} vs {expected}"
            );
        }
    }

    #[test]
    fn test_invalid_ripple_and_attenuation() {
        let f = |rp, rs| EllipticFilter::new(4, rp, rs).lowpass(0.1).sos();
        assert_eq!(f(0.0, 40.0).unwrap_err(), ImpliirError::InvalidRipple);
        assert_eq!(f(-1.0, 40.0).unwrap_err(), ImpliirError::InvalidRipple);
        assert_eq!(f(f64::NAN, 40.0).unwrap_err(), ImpliirError::InvalidRipple);
        assert_eq!(
            f(f64::INFINITY, 40.0).unwrap_err(),
            ImpliirError::InvalidRipple
        );
        assert_eq!(f(1.0, 1.0).unwrap_err(), ImpliirError::InvalidAttenuation);
        assert_eq!(
            f(1.0, f64::NAN).unwrap_err(),
            ImpliirError::InvalidAttenuation
        );
        assert_eq!(
            f(1.0, f64::INFINITY).unwrap_err(),
            ImpliirError::InvalidAttenuation
        );
        // too small a ripple for f64 (1 + eps^2 == 1), as for Chebyshev I: an error, not NaN
        // coefficients, at any order
        for order in [1, 3, 4] {
            for rp in [1e-17, 1e-300] {
                assert_eq!(
                    EllipticFilter::new(order, rp, 40.0)
                        .lowpass(0.1)
                        .sos()
                        .unwrap_err(),
                    ImpliirError::InvalidRipple,
                    "order {order}, rp {rp}"
                );
            }
        }
        // the smallest ripples f64 can hold still design
        assert!(f(1e-15, 40.0).is_ok());
    }

    #[test]
    fn test_very_high_attenuation_gives_finite_stable_sections() {
        for rs in [150.0, 200.0, 250.0, 300.0] {
            for order in 2..=10 {
                let sos = EllipticFilter::new(order, 0.1, rs)
                    .lowpass(0.2)
                    .sos()
                    .unwrap();
                for s in &sos {
                    assert!(s.b.iter().chain(s.a.iter()).all(|v| v.is_finite()));
                    // poles inside the unit circle: |a2| < 1 and |a1| < 1 + a2
                    assert!(
                        s.a[2].abs() < 1.0 && s.a[1].abs() < 1.0 + s.a[2],
                        "rs={rs} n={order}"
                    );
                }
            }
        }
    }

    /// Compares zeros or poles with a reference, as sets: each reference root must have a
    /// computed root within `tol` relative to its size.
    fn assert_roots_close(got: &[Complex64], expected: &[(f64, f64)], tol: f64, label: &str) {
        assert_eq!(got.len(), expected.len(), "{label}: count");
        let mut left: Vec<Complex64> = got.to_vec();
        for &(re, im) in expected {
            let e = Complex64::new(re, im);
            let (i, d) = left
                .iter()
                .enumerate()
                .map(|(i, g)| (i, (g - e).norm()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(d <= tol * e.norm(), "{label}: {e} is off by {d:e}");
            left.remove(i);
        }
    }

    /// A ripple of 1e-8 dB: the inverse Jacobi function took `asin` of a large imaginary
    /// number in complex arithmetic and lost digits, which put the poles off by about 1e-8.
    /// Reference computed with 60 digits.
    #[test]
    fn test_tiny_ripple_is_accurate() {
        let z = EllipticFilter::new(4, 1e-8, 40.0)
            .lowpass(0.2)
            .zpk()
            .unwrap();
        let tol = 1e-12;
        assert!(
            (z.k - 0.366_184_258_385_768_64).abs() <= tol * 0.37,
            "gain {}",
            z.k
        );
        assert_roots_close(
            &z.p,
            &[
                (-0.529_114_864_657_592, -0.564_429_381_042_001),
                (-0.529_114_864_657_592, 0.564_429_381_042_001),
                (-0.435_255_385_283_587_3, -0.186_745_447_860_302_14),
                (-0.435_255_385_283_587_3, 0.186_745_447_860_302_14),
            ],
            tol,
            "poles",
        );
        assert_roots_close(
            &z.z,
            &[
                (-0.984_748_539_509_142_6, -0.173_983_659_964_407_86),
                (-0.984_748_539_509_142_6, 0.173_983_659_964_407_86),
                (-0.914_425_353_267_785_3, -0.404_754_584_039_620_2),
                (-0.914_425_353_267_785_3, 0.404_754_584_039_620_2),
            ],
            tol,
            "zeros",
        );
    }

    /// A band-pass from 1e-6 to 0.99 of Nyquist: the transform's quadratic has one root far
    /// larger than the other, and taking both from `(t ± sqrt(t^2 - 4 wo^2)) / 2` lost the small
    /// one (1e-13). Reference computed with 60 digits.
    #[test]
    fn test_very_wide_bandpass_is_accurate() {
        let z = EllipticFilter::new(2, 0.5, 60.0)
            .bandpass(1e-6, 0.99)
            .zpk()
            .unwrap();
        let tol = 1e-14;
        let k = 0.93018086292250631;
        assert!((z.k - k).abs() <= tol * k.abs(), "gain {}", z.k);
        assert_roots_close(
            &z.p,
            &[
                (-0.98513852521856137, -0.020503441991957842),
                (-0.98513852521856137, 0.020503441991957842),
                (0.99999852433986824, -0.0000020807621567738948),
                (0.99999852433986824, 0.0000020807621567738948),
            ],
            tol,
            "poles",
        );
        assert_roots_close(
            &z.z,
            &[
                (-0.99999965530702389, -0.00083029261914603064),
                (-0.99999965530702389, 0.00083029261914603064),
                (0.99999999999999655, -0.000000083022447227891642),
                (0.99999999999999655, 0.000000083022447227891642),
            ],
            tol,
            "zeros",
        );
    }

    /// Order 14 and up with rp = 3, rs = 5: the exact design has poles within 1e-16 of the unit
    /// rp = 3, rs = 5 at high orders: the exact design has poles closer to the unit circle than
    /// f64 can resolve. That depends on the cutoff, and at 0.9 the poles of orders 16 to 20 used
    /// to round to the last double below 1 and pass. Order 12 at 0.5 (6.6e-15 from the circle)
    /// is still representable.
    #[test]
    fn test_poles_on_the_unit_circle_are_an_error() {
        for (order, cutoff) in [
            (13, 0.1),
            (13, 0.5),
            (14, 0.5),
            (13, 0.9),
            (16, 0.9),
            (20, 0.9),
        ] {
            assert_eq!(
                EllipticFilter::new(order, 3.0, 5.0)
                    .lowpass(cutoff)
                    .sos()
                    .err(),
                Some(ImpliirError::PolesTooCloseToUnitCircle),
                "order {order}, cutoff {cutoff}"
            );
        }
        let z = EllipticFilter::new(12, 3.0, 5.0)
            .lowpass(0.5)
            .zpk()
            .unwrap();
        assert!(z.p.iter().all(|p| 1.0 - p.norm() >= 4.0 * f64::EPSILON));
        let closest = z.p.iter().map(|p| 1.0 - p.norm()).fold(1.0, f64::min);
        // exact: 6.61e-15
        assert!((closest - 6.61e-15).abs() < 0.06 * 6.61e-15, "{closest:e}");
    }
}
