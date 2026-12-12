//! Small DSP building blocks shared by every module: filters, delay lines,
//! smoothing, noise, conversions.

use std::f32::consts::PI;

#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    10f32.powf(db * 0.05)
}

#[inline]
pub fn lin_to_db(x: f32) -> f32 {
    20.0 * x.max(1e-9).log10()
}

#[inline]
pub fn semi_to_ratio(semitones: f32) -> f32 {
    2f32.powf(semitones / 12.0)
}

#[inline]
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2f32.powf((midi - 69.0) / 12.0)
}

#[inline]
pub fn hz_to_midi(hz: f32) -> f32 {
    69.0 + 12.0 * (hz.max(1e-3) / 440.0).log2()
}

/// One-pole smoothing coefficient for a time constant in milliseconds.
#[inline]
pub fn tc_coeff(ms: f32, fs: f32) -> f32 {
    if ms <= 0.0 { 0.0 } else { (-1.0 / (ms * 0.001 * fs)).exp() }
}

/// Replace NaN / inf by zero and clamp wild values.
#[inline]
pub fn sanitize(x: f32) -> f32 {
    if x.is_finite() { x.clamp(-16.0, 16.0) } else { 0.0 }
}

/// Smooth saturation, ~linear for small input, asymptote at +-1.
#[inline]
pub fn soft_clip(x: f32) -> f32 {
    let x = x.clamp(-3.0, 3.0);
    x * (27.0 + x * x) / (27.0 + 9.0 * x * x)
}

/// Cheap, deterministic white noise generator in [-1, 1].
#[derive(Clone)]
pub struct Noise(u32);

impl Noise {
    pub fn new(seed: u32) -> Self {
        Self(seed.max(1))
    }
    #[inline]
    pub fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// Catmull-Rom cubic interpolation between y1 and y2 (t in 0..1).
#[inline]
pub fn cubic(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + y1
}

/// Second-order IIR section (RBJ cookbook), transposed direct form II. The state is
/// f64 so low-frequency / high-Q filters stay accurate.
#[derive(Clone, Copy, Debug, Default)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    pub fn identity() -> Self {
        Self { b0: 1.0, ..Default::default() }
    }

    fn from_coeffs(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0, z1: 0.0, z2: 0.0 }
    }

    fn setup(f: f32, fs: f32) -> (f64, f64) {
        let f = (f as f64).clamp(10.0, fs as f64 * 0.49);
        let w0 = 2.0 * std::f64::consts::PI * f / fs as f64;
        (w0.sin(), w0.cos())
    }

    pub fn lowpass(f: f32, q: f32, fs: f32) -> Self {
        let (s, c) = Self::setup(f, fs);
        let alpha = s / (2.0 * q as f64);
        Self::from_coeffs((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    pub fn highpass(f: f32, q: f32, fs: f32) -> Self {
        let (s, c) = Self::setup(f, fs);
        let alpha = s / (2.0 * q as f64);
        Self::from_coeffs((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Band-pass with constant 0 dB peak gain.
    pub fn bandpass(f: f32, q: f32, fs: f32) -> Self {
        let (s, c) = Self::setup(f, fs);
        let alpha = s / (2.0 * q as f64);
        Self::from_coeffs(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    pub fn peaking(f: f32, q: f32, gain_db: f32, fs: f32) -> Self {
        let (s, c) = Self::setup(f, fs);
        let a = 10f64.powf(gain_db as f64 / 40.0);
        let alpha = s / (2.0 * q as f64);
        Self::from_coeffs(
            1.0 + alpha * a,
            -2.0 * c,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * c,
            1.0 - alpha / a,
        )
    }

    pub fn low_shelf(f: f32, gain_db: f32, fs: f32) -> Self {
        let (s, c) = Self::setup(f, fs);
        let a = 10f64.powf(gain_db as f64 / 40.0);
        let alpha = s / 2.0 * std::f64::consts::SQRT_2;
        let t = 2.0 * a.sqrt() * alpha;
        Self::from_coeffs(
            a * ((a + 1.0) - (a - 1.0) * c + t),
            2.0 * a * ((a - 1.0) - (a + 1.0) * c),
            a * ((a + 1.0) - (a - 1.0) * c - t),
            (a + 1.0) + (a - 1.0) * c + t,
            -2.0 * ((a - 1.0) + (a + 1.0) * c),
            (a + 1.0) + (a - 1.0) * c - t,
        )
    }

    pub fn high_shelf(f: f32, gain_db: f32, fs: f32) -> Self {
        let (s, c) = Self::setup(f, fs);
        let a = 10f64.powf(gain_db as f64 / 40.0);
        let alpha = s / 2.0 * std::f64::consts::SQRT_2;
        let t = 2.0 * a.sqrt() * alpha;
        Self::from_coeffs(
            a * ((a + 1.0) + (a - 1.0) * c + t),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - t),
            (a + 1.0) - (a - 1.0) * c + t,
            2.0 * ((a - 1.0) - (a + 1.0) * c),
            (a + 1.0) - (a - 1.0) * c - t,
        )
    }

    /// Replace coefficients but keep the filter memory (click-free retuning).
    pub fn set_coeffs_from(&mut self, other: &Biquad) {
        self.b0 = other.b0;
        self.b1 = other.b1;
        self.b2 = other.b2;
        self.a1 = other.a1;
        self.a2 = other.a2;
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let x = x as f64;
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if !y.is_finite() {
            self.z1 = 0.0;
            self.z2 = 0.0;
            return 0.0;
        }
        y as f32
    }
}

/// Fractional delay line with linear interpolation.
#[derive(Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    w: usize,
    mask: usize,
}

impl DelayLine {
    pub fn new(max_samples: usize) -> Self {
        let n = (max_samples + 4).next_power_of_two();
        Self { buf: vec![0.0; n], w: 0, mask: n - 1 }
    }

    #[inline]
    pub fn push(&mut self, x: f32) {
        self.buf[self.w] = x;
        self.w = (self.w + 1) & self.mask;
    }

    /// Read `d` samples back (d >= 1; the newest pushed sample is at distance 1).
    #[inline]
    pub fn read(&self, d: f32) -> f32 {
        let d = d.clamp(1.0, (self.buf.len() - 4) as f32);
        let di = d.floor() as usize;
        let t = d - di as f32;
        let a = self.buf[self.w.wrapping_sub(di) & self.mask];
        let b = self.buf[self.w.wrapping_sub(di + 1) & self.mask];
        a + (b - a) * t
    }

    pub fn clear(&mut self) {
        self.buf.fill(0.0);
    }
}

/// Sine LFO.
#[derive(Clone, Copy, Default)]
pub struct Lfo {
    pub phase: f32,
}

impl Lfo {
    #[inline]
    pub fn next(&mut self, hz: f32, fs: f32) -> f32 {
        self.phase += hz / fs;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        (self.phase * 2.0 * PI).sin()
    }
}

/// One-pole parameter smoother used for click-free gain changes.
#[derive(Clone, Copy)]
pub struct Smooth {
    cur: f32,
}

impl Smooth {
    pub fn new(v: f32) -> Self {
        Self { cur: v }
    }
    #[inline]
    pub fn step(&mut self, target: f32, coef: f32) -> f32 {
        self.cur = target + (self.cur - target) * coef;
        self.cur
    }
    pub fn value(&self) -> f32 {
        self.cur
    }
    pub fn set(&mut self, v: f32) {
        self.cur = v;
    }
}

/// Peak meter helper.
#[derive(Clone, Copy, Default)]
pub struct PeakHold {
    pub value: f32,
}

impl PeakHold {
    #[inline]
    pub fn feed(&mut self, x: f32) {
        let a = x.abs();
        if a > self.value {
            self.value = a;
        }
    }
    pub fn take(&mut self) -> f32 {
        std::mem::take(&mut self.value)
    }
}
