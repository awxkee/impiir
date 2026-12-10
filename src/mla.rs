/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
//! Multiply-add and division for `f64` and `Complex64`, fused where the target has a fused
//! multiply-add instruction.
//!
//! A fused `a * b + c` rounds once instead of twice, and is one instruction instead of two. A
//! complex product then takes two multiplies and two fused multiply-adds instead of four
//! multiplies and two adds, a complex multiply-add folds the addition in as well, and a complex
//! division fuses the three sums of products it is made of.
//!
//! One difference to keep in mind: where the exact result has a zero part that is the difference
//! of two equal nonzero products (`a * conj(a)`, or `a / b` with `a` a real multiple of `b`), the
//! fused form returns the rounding error of one product (at most about `1e-16` of the result's
//! size) instead of an exact zero. Callers here take `.re` of such results or compare with a
//! tolerance.
//!
//! Where the instruction is not known to exist at compile time (x86 without the `fma` target
//! feature), `f64::mul_add` would be a slow software routine, so the plain operations are used
//! and the results are those of `num_complex`.

use num_complex::Complex64;

/// True where a fused multiply-add is one instruction known at compile time: always on
/// aarch64, and on x86 when the crate is built with the `fma` target feature.
const STATIC_FMA: bool = cfg!(any(
    target_arch = "aarch64",
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    )
));

/// `a * b + c`, fused where that is a single instruction.
#[inline(always)]
pub(crate) fn fmla(a: f64, b: f64, c: f64) -> f64 {
    if STATIC_FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `a * b`.
#[inline(always)]
pub(crate) fn cmul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        fmla(a.re, b.re, -(a.im * b.im)),
        fmla(a.re, b.im, a.im * b.re),
    )
}

/// `a * b + c`.
#[inline(always)]
pub(crate) fn cmul_add(a: Complex64, b: Complex64, c: Complex64) -> Complex64 {
    if !STATIC_FMA {
        // the order of operations of `num_complex`, so the result does not change
        return a * b + c;
    }
    Complex64::new(
        fmla(a.re, b.re, fmla(-a.im, b.im, c.re)),
        fmla(a.re, b.im, fmla(a.im, b.re, c.im)),
    )
}

/// `c - a * b`.
#[inline(always)]
pub(crate) fn cmul_sub(a: Complex64, b: Complex64, c: Complex64) -> Complex64 {
    if !STATIC_FMA {
        return c - a * b;
    }
    Complex64::new(
        fmla(-a.re, b.re, fmla(a.im, b.im, c.re)),
        fmla(-a.re, b.im, fmla(-a.im, b.re, c.im)),
    )
}

/// `a / b`, as `a conj(b) / |b|^2` (the formula of `num_complex`), with the products fused.
///
/// Like `num_complex`, it does not rescale: `|b|^2` overflows above about 1e154 and underflows
/// below about 1e-154, far outside the values of a filter design.
#[inline(always)]
pub(crate) fn cdiv(a: Complex64, b: Complex64) -> Complex64 {
    if !STATIC_FMA {
        return a / b;
    }
    let norm_sqr = fmla(b.re, b.re, b.im * b.im);
    Complex64::new(
        fmla(a.re, b.re, a.im * b.im) / norm_sqr,
        fmla(a.im, b.re, -(a.re * b.im)) / norm_sqr,
    )
}

/// `x / b` for a real `x`: `x conj(b) / |b|^2`, with `|b|^2` fused.
#[inline(always)]
pub(crate) fn rdiv(x: f64, b: Complex64) -> Complex64 {
    if !STATIC_FMA {
        return x / b;
    }
    let norm_sqr = fmla(b.re, b.re, b.im * b.im);
    // the same expressions as `num_complex`, so the signs of zeros are the same as well
    Complex64::new(x * b.re / norm_sqr, 0.0 - x * b.im / norm_sqr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values() -> Vec<Complex64> {
        let parts = [0.0, -0.0, 1.0, -2.5, 3.0e-3, 7.25e5, -1.0 / 3.0];
        let mut v = Vec::new();
        for &re in &parts {
            for &im in &parts {
                v.push(Complex64::new(re, im));
            }
        }
        v
    }

    /// Within a few roundings of the exact result, which for these inputs the plain
    /// operations also are; equal to them where no FMA is used.
    #[test]
    fn agrees_with_plain_complex_arithmetic() {
        let vs = values();
        for &a in &vs {
            for &b in &vs {
                for &c in &vs[..10] {
                    let cases = [
                        (cmul(a, b), a * b),
                        (cmul_add(a, b, c), a * b + c),
                        (cmul_sub(a, b, c), c - a * b),
                    ];
                    for (got, want) in cases {
                        let scale = (a.norm() * b.norm() + c.norm()).max(f64::MIN_POSITIVE);
                        assert!(
                            (got - want).norm() <= 4.0 * f64::EPSILON * scale,
                            "{a} {b} {c}: {got} vs {want}"
                        );
                        if !STATIC_FMA {
                            assert_eq!(got, want);
                        }
                    }
                }
            }
        }
    }

    /// Within a few roundings of `num_complex`'s division, and equal to it where no FMA is used.
    /// Where `a` or `b` is real, no cross products cancel and the signs of zeros agree too.
    #[test]
    fn division_agrees_with_plain_complex_arithmetic() {
        let vs = values();
        for &a in &vs {
            for &b in vs.iter().filter(|b| b.norm() != 0.0) {
                let x = a.re;
                for (got, want, scale) in [
                    (cdiv(a, b), a / b, a.norm() / b.norm()),
                    (rdiv(x, b), x / b, x.abs() / b.norm()),
                ] {
                    assert!(
                        (got - want).norm() <= 8.0 * f64::EPSILON * scale,
                        "{a} / {b}: {got} vs {want}"
                    );
                    if !STATIC_FMA {
                        assert_eq!(got, want);
                    }
                    if a.im != 0.0 && b.im != 0.0 {
                        continue;
                    }
                    assert_eq!(
                        (got.re.is_sign_negative(), got.im.is_sign_negative()),
                        (want.re.is_sign_negative(), want.im.is_sign_negative()),
                        "{a} / {b}: signs of {got} vs {want}"
                    );
                }
            }
        }
    }

    /// `x^2 - y^2` for x close to y: the fused form keeps the digits the plain one loses.
    #[test]
    fn fused_product_keeps_the_cancelling_digits() {
        let x = 1.0 + f64::EPSILON;
        let a = Complex64::new(x, 1.0);
        let got = cmul(a, a).re; // x^2 - 1 = 2 eps + eps^2
        let exact = 2.0 * f64::EPSILON + f64::EPSILON * f64::EPSILON;
        if STATIC_FMA {
            assert_eq!(got, exact);
        } else {
            assert_eq!(got, 2.0 * f64::EPSILON);
        }
    }
}
