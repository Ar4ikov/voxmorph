#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]
#![allow(dead_code)]
use rustfft::{FftPlanner, num_complex::Complex};
use voxmorph::dsp::util::Biquad;

pub const FS: f32 = 48_000.0;

/// Voiced-speech-like test signal: pulse train through formant resonators.
pub fn voice(f0: f32, secs: f32, formants: &[(f32, f32)]) -> Vec<f32> {
    let n = (FS * secs) as usize;
    let mut filters: Vec<Biquad> = formants.iter().map(|&(f, q)| Biquad::bandpass(f, q, FS)).collect();
    let mut out = vec![0.0f32; n];
    let mut phase = 0.0f32;
    for o in out.iter_mut() {
        phase += f0 / FS;
        let mut x = 0.0;
        if phase >= 1.0 {
            phase -= 1.0;
            x = 1.0;
        }
        let mut y = 0.0;
        for f in filters.iter_mut() {
            y += f.process(x);
        }
        *o = y;
    }
    let peak = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    for o in out.iter_mut() {
        *o *= 0.5 / peak;
    }
    out
}

pub fn default_voice(secs: f32) -> Vec<f32> {
    voice(130.0, secs, &[(700.0, 8.0), (1200.0, 10.0), (2600.0, 12.0)])
}

pub fn saw(f: f32, secs: f32) -> Vec<f32> {
    (0..(FS * secs) as usize)
        .map(|i| {
            let t = i as f32 / FS;
            let mut v = 0.0;
            for k in 1..=24 {
                v += (2.0 * std::f32::consts::PI * f * k as f32 * t).sin() / k as f32;
            }
            0.3 * v
        })
        .collect()
}

pub fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// Strongest FFT bin in [lo, hi] Hz over the last 2^16 samples.
pub fn spectrum_peak(x: &[f32], lo: f32, hi: f32) -> f32 {
    let n = 1 << 16;
    let seg = &x[x.len().saturating_sub(n)..];
    let mut buf: Vec<Complex<f32>> = (0..n)
        .map(|i| {
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos();
            Complex::new(seg.get(i).copied().unwrap_or(0.0) * w, 0.0)
        })
        .collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    let (mut best, mut bf) = (0.0, 0.0);
    for k in 1..n / 2 {
        let f = k as f32 * FS / n as f32;
        if f < lo || f > hi {
            continue;
        }
        let m = buf[k].norm();
        if m > best {
            best = m;
            bf = f;
        }
    }
    bf
}

/// Magnitude of the spectrum near `f` (+-3 bins), last 2^16 samples.
pub fn band_energy(x: &[f32], lo: f32, hi: f32) -> f32 {
    let n = 1 << 16;
    let seg = &x[x.len().saturating_sub(n)..];
    let mut buf: Vec<Complex<f32>> = (0..n)
        .map(|i| {
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos();
            Complex::new(seg.get(i).copied().unwrap_or(0.0) * w, 0.0)
        })
        .collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    let mut e = 0.0;
    for k in 1..n / 2 {
        let f = k as f32 * FS / n as f32;
        if f >= lo && f <= hi {
            e += buf[k].norm_sqr();
        }
    }
    e
}

pub fn median_f0(x: &[f32]) -> f32 {
    let mut v: Vec<f32> = voxmorph::dsp::pitch::contour(&x[x.len() / 2..])
        .into_iter()
        .map(|c| c.1)
        .filter(|f| *f > 0.0)
        .collect();
    assert!(!v.is_empty(), "no voiced frames detected");
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Deterministic noise in [-amp, amp].
pub fn noise(n: usize, amp: f32, mut seed: u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f32 / u32::MAX as f32 - 0.5) * 2.0 * amp
        })
        .collect()
}
