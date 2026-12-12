//! Monophonic pitch tracker (YIN) running on a 4x decimated copy of the signal.

use super::util::Biquad;

/// Engine sample rate used by every DSP module.
pub const FS: f32 = 48_000.0;
/// Analysis hop in input samples (one estimate every `HOP` samples).
pub const HOP: usize = 128;
const DEC: usize = 4;
const FS_DEC: f32 = FS / DEC as f32;
/// YIN integration window (decimated samples).
const W: usize = 192;
/// Lowest / highest detectable fundamental.
pub const MIN_F0: f32 = 65.0;
pub const MAX_F0: f32 = 800.0;
const TAU_MIN: usize = (FS_DEC / MAX_F0) as usize; // 15
const TAU_MAX: usize = (FS_DEC / MIN_F0) as usize + 1; // 185
const WIN: usize = W + TAU_MAX + 2;
/// Distance (input samples) between the newest input sample and the centre of the
/// analysis window an estimate describes.
pub const LAG: usize = (WIN * DEC) / 2;
const THRESHOLD: f32 = 0.18;
/// Window rms below this (linear) is treated as silence.
const SILENCE_RMS: f32 = 0.0012;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Estimate {
    /// Fundamental in Hz, 0.0 when unvoiced.
    pub f0: f32,
    /// 0..1 periodicity confidence.
    pub confidence: f32,
}

#[derive(Clone)]
pub struct PitchTracker {
    hp: Biquad,
    lp1: Biquad,
    lp2: Biquad,
    ring: Vec<f32>,
    wpos: usize,
    dec_phase: usize,
    since: usize,
    scratch: Vec<f32>,
    cmnd: Vec<f32>,
    primed: usize,
}

impl Default for PitchTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchTracker {
    pub fn new() -> Self {
        Self {
            hp: Biquad::highpass(60.0, 0.707, FS),
            lp1: Biquad::lowpass(1800.0, 0.54, FS),
            lp2: Biquad::lowpass(1800.0, 1.31, FS),
            ring: vec![0.0; WIN.next_power_of_two()],
            wpos: 0,
            dec_phase: 0,
            since: 0,
            scratch: vec![0.0; WIN],
            cmnd: vec![0.0; TAU_MAX + 2],
            primed: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feed one input sample. Returns an estimate every `HOP` samples.
    #[inline]
    pub fn push(&mut self, x: f32) -> Option<Estimate> {
        let y = self.lp2.process(self.lp1.process(self.hp.process(x)));
        if self.dec_phase == 0 {
            let mask = self.ring.len() - 1;
            self.ring[self.wpos & mask] = y;
            self.wpos = self.wpos.wrapping_add(1);
            self.primed = (self.primed + 1).min(WIN + 1);
        }
        self.dec_phase = (self.dec_phase + 1) % DEC;
        self.since += 1;
        if self.since >= HOP {
            self.since = 0;
            if self.primed >= WIN {
                return Some(self.estimate());
            }
            return Some(Estimate::default());
        }
        None
    }

    fn estimate(&mut self) -> Estimate {
        let mask = self.ring.len() - 1;
        let start = self.wpos.wrapping_sub(WIN);
        for i in 0..WIN {
            self.scratch[i] = self.ring[start.wrapping_add(i) & mask];
        }
        let x = &self.scratch;

        let mut energy = 0.0f32;
        for &v in &x[..W] {
            energy += v * v;
        }
        let rms = (energy / W as f32).sqrt();
        if rms < SILENCE_RMS {
            return Estimate::default();
        }

        // difference function + cumulative mean normalisation
        let mut running = 0.0f32;
        self.cmnd[0] = 1.0;
        for tau in 1..=TAU_MAX {
            let mut d = 0.0f32;
            let a = &x[..W];
            let b = &x[tau..tau + W];
            for j in 0..W {
                let diff = a[j] - b[j];
                d += diff * diff;
            }
            running += d;
            self.cmnd[tau] = if running > 1e-12 { d * tau as f32 / running } else { 1.0 };
        }

        // first dip under threshold, then descend to the local minimum
        let mut found = 0usize;
        let mut tau = TAU_MIN.max(2);
        while tau < TAU_MAX {
            if self.cmnd[tau] < THRESHOLD {
                while tau + 1 < TAU_MAX && self.cmnd[tau + 1] < self.cmnd[tau] {
                    tau += 1;
                }
                found = tau;
                break;
            }
            tau += 1;
        }
        if found == 0 {
            return Estimate::default();
        }

        // parabolic interpolation around the minimum
        let (a, b, c) = (self.cmnd[found - 1], self.cmnd[found], self.cmnd[found + 1]);
        let denom = a - 2.0 * b + c;
        let shift = if denom.abs() > 1e-9 { 0.5 * (a - c) / denom } else { 0.0 };
        let tau_f = found as f32 + shift.clamp(-1.0, 1.0);
        let f0 = FS_DEC / tau_f;
        if !(MIN_F0 * 0.95..=MAX_F0 * 1.05).contains(&f0) {
            return Estimate::default();
        }
        Estimate { f0, confidence: (1.0 - b).clamp(0.0, 1.0) }
    }
}

/// Run the tracker over a whole buffer. Returns `(centre_sample, f0)` per estimate,
/// with `f0 == 0` for unvoiced frames. Used for "melody from track" and tests.
pub fn contour(samples: &[f32]) -> Vec<(usize, f32)> {
    let mut t = PitchTracker::new();
    let mut out = Vec::with_capacity(samples.len() / HOP + 1);
    for (i, &s) in samples.iter().enumerate() {
        if let Some(e) = t.push(s) {
            let end = i + 1;
            out.push((end.saturating_sub(LAG), e.f0));
        }
    }
    out
}
