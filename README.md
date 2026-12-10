# impiir

Digital filter design for Rust.

## Features

- **Filter design** — digital IIR filter generation matching `scipy.signal`:
    - **Butterworth** — maximally flat passband, no ripple
    - **Chebyshev Type I** — equiripple passband, sharper rolloff than Butterworth
    - **Chebyshev Type II** — flat passband, equiripple stopband
    - **Elliptic (Cauer)** — equiripple passband and stopband, the sharpest rolloff for a given order
- Low-pass, high-pass and band-pass
- Output as second-order sections (`.sos()`), transfer function (`.ba()`) or zeros, poles and gain (`.zpk()`)

### Design a filter

```rust
use impiir::{ButterworthFilter, EllipticFilter};

// 4th-order Butterworth low-pass at 100 Hz for a signal sampled at 1000 Hz
let sos = ButterworthFilter::new(4)
    .lowpass(100.0)
    .sample_rate(1000.0)
    .sos()
    .unwrap();
assert_eq!(sos.len(), 2);

// Without `sample_rate` frequencies are fractions of the Nyquist frequency, as in SciPy:
// a 0.1 dB ripple, 60 dB attenuation elliptic band-pass
let ba = EllipticFilter::new(3, 0.1, 60.0).bandpass(0.2, 0.4).ba().unwrap();
assert_eq!(ba.a.len(), 7);
```

### SOS vs BA

Always prefer SOS output (`.sos()`) over BA (`.ba()`) for orders above 4. The second-order section representation avoids the numerical precision issues that accumulate when multiplying high-order polynomial coefficients together.

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](https://github.com/awxkee/impiir/blob/master/LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](https://github.com/awxkee/impiir/blob/master/LICENSE-APACHE.md))

at your option.
