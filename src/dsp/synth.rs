//! Carrier synthesiser: polyphonic band-limited oscillators for chords / keys and a
//! gliding lead voice for melodies.

use super::pitch::FS;
use super::util::{Noise, midi_to_hz, tc_coeff};
use crate::params::{SynthSettings, Wave};

const VOICES: usize = 3;
const AMP: f32 = 0.22;

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let t = t / dt;
        t + t - t * t - 1.0
    } else if t > 1.0 - dt {
        let t = (t - 1.0) / dt;
        t * t + t + t + 1.0
    } else {
        0.0
    }
}

#[inline]
fn osc(wave: Wave, phase: f32, dt: f32) -> f32 {
    match wave {
        Wave::Saw => 2.0 * phase - 1.0 - poly_blep(phase, dt),
        Wave::Square => {
            let mut v = if phase < 0.5 { 1.0 } else { -1.0 };
            v += poly_blep(phase, dt);
            let p2 = (phase + 0.5).fract();
            v -= poly_blep(p2, dt);
            v * 0.8
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    gain: f32,
    phase: [f32; VOICES],
}

/// Set of held MIDI notes (0..127).
pub type NoteSet = u128;

pub struct Synth {
    slots: [Slot; 128],
    lead_phase: [f32; VOICES],
    lead_hz: f32,
    lead_gain: f32,
    noise: Noise,
}

impl Default for Synth {
    fn default() -> Self {
        Self::new()
    }
}

/// Stereo placement of unison voice `v` of `n`.
fn pan_gains(v: usize, n: usize, width: f32) -> (f32, f32) {
    if n <= 1 {
        return (1.0, 1.0);
    }
    let pos = match v {
        0 => 0.0,
        1 => -1.0,
        _ => 1.0,
    } * width;
    let l = (1.0 - pos.max(0.0)).clamp(0.0, 1.0);
    let r = (1.0 + pos.min(0.0)).clamp(0.0, 1.0);
    (l, r)
}

impl Synth {
    pub fn new() -> Self {
        Self {
            slots: [Slot::default(); 128],
            lead_phase: [0.0; VOICES],
            lead_hz: 220.0,
            lead_gain: 0.0,
            noise: Noise::new(0xBEEF),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Fill `out_l/out_r` with the carrier. `notes` are polyphonic (chords, keys, drone),
    /// `lead` is an optional melody voice `(hz)`; `breath` adds noise 0..1.
    pub fn render(
        &mut self,
        notes: NoteSet,
        lead: Option<f32>,
        p: &SynthSettings,
        breath: f32,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = out_l.len();
        out_l.fill(0.0);
        out_r.fill(0.0);
        let unison = (p.unison as usize).clamp(1, VOICES);
        let det = [0.0f32, p.detune_cents, -p.detune_cents];
        let up = tc_coeff(3.0, FS);
        let down = tc_coeff(25.0, FS);
        let norm = AMP / (unison as f32).sqrt();

        for note in 0..128usize {
            let want = (notes >> note) & 1 == 1;
            let slot = &mut self.slots[note];
            if !want && slot.gain < 1e-4 {
                slot.gain = 0.0;
                continue;
            }
            let base = midi_to_hz(note as f32);
            for v in 0..unison {
                let hz = base * 2f32.powf(det[v] / 1200.0);
                let dt = (hz / FS).min(0.45);
                let (gl, gr) = pan_gains(v, unison, p.width);
                let mut g = slot.gain;
                let mut ph = slot.phase[v];
                for i in 0..n {
                    let coef = if want { up } else { down };
                    let target = if want { 1.0 } else { 0.0 };
                    g = target + (g - target) * coef;
                    let s = osc(p.wave, ph, dt) * g * norm;
                    out_l[i] += s * gl;
                    out_r[i] += s * gr;
                    ph += dt;
                    if ph >= 1.0 {
                        ph -= 1.0;
                    }
                }
                slot.phase[v] = ph;
                if v == unison - 1 {
                    slot.gain = g;
                }
            }
        }

        // lead voice (melody)
        let glide = tc_coeff(p.glide_ms, FS);
        if let Some(target_hz) = lead {
            if self.lead_gain < 1e-3 {
                self.lead_hz = target_hz; // no glide out of silence
            }
        }
        let mut hz = self.lead_hz;
        let mut g = self.lead_gain;
        let want = lead.is_some();
        let target_hz = lead.unwrap_or(hz);
        let mut phases = self.lead_phase;
        for i in 0..n {
            hz = target_hz + (hz - target_hz) * glide;
            let target = if want { 1.0 } else { 0.0 };
            let coef = if want { tc_coeff(6.0, FS) } else { tc_coeff(30.0, FS) };
            g = target + (g - target) * coef;
            if g < 1e-5 {
                continue;
            }
            for v in 0..unison {
                let f = hz * 2f32.powf(det[v] / 1200.0);
                let dt = (f / FS).min(0.45);
                let s = osc(p.wave, phases[v], dt) * g * norm * 1.4;
                let (gl, gr) = pan_gains(v, unison, p.width);
                out_l[i] += s * gl;
                out_r[i] += s * gr;
                phases[v] += dt;
                if phases[v] >= 1.0 {
                    phases[v] -= 1.0;
                }
            }
        }
        self.lead_phase = phases;
        self.lead_hz = hz;
        self.lead_gain = g;

        if breath > 0.0 {
            for i in 0..n {
                let nz = self.noise.next() * 0.12 * breath;
                out_l[i] += nz;
                out_r[i] += nz;
            }
        }
    }
}

/// Expand every held note into its chord. Notes are clamped to 0..127.
pub fn expand_chord(held: NoteSet, intervals: &[u8], octave: i32) -> NoteSet {
    let mut out = 0u128;
    for note in 0..128i32 {
        if (held >> note) & 1 == 1 {
            for &iv in intervals {
                let n = note + iv as i32 + octave * 12;
                if (0..128).contains(&n) {
                    out |= 1u128 << n;
                }
            }
        }
    }
    out
}

pub fn noise_block(noise: &mut Noise, out_l: &mut [f32], out_r: &mut [f32], level: f32) {
    for (l, r) in out_l.iter_mut().zip(out_r.iter_mut()) {
        *l = noise.next() * level;
        *r = noise.next() * level;
    }
}
