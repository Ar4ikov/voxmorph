//! Effect chain: noise gate, EQ, drive, bit-crusher, ring modulator, band-limiter
//! (telephone / radio), compressor, chorus, echo and reverb.

use super::pitch::FS;
use super::util::{Biquad, DelayLine, Lfo, Smooth, db_to_lin, sanitize, soft_clip, tc_coeff};
use crate::params::{FxSettings, GateSettings};

// ------------------------------------------------------------------ gate

pub struct NoiseGate {
    env: f32,
    gain: Smooth,
    hold: u32,
}

impl Default for NoiseGate {
    fn default() -> Self {
        Self::new()
    }
}

impl NoiseGate {
    pub fn new() -> Self {
        Self { env: 0.0, gain: Smooth::new(1.0), hold: 0 }
    }

    pub fn process(&mut self, buf: &mut [f32], p: &GateSettings) {
        if !p.enabled {
            self.gain.set(1.0);
            return;
        }
        let thr = db_to_lin(p.threshold_db);
        let att = tc_coeff(1.0, FS);
        let rel = tc_coeff(p.release_ms.max(5.0), FS);
        let g_open = tc_coeff(2.0, FS);
        let g_close = tc_coeff(30.0, FS);
        let hold_samples = (0.05 * FS) as u32;
        for x in buf.iter_mut() {
            let a = x.abs();
            let c = if a > self.env { att } else { rel };
            self.env = a + (self.env - a) * c;
            let open = self.env > thr;
            if open {
                self.hold = hold_samples;
            } else if self.hold > 0 {
                self.hold -= 1;
            }
            let target = if open || self.hold > 0 { 1.0 } else { 0.0 };
            let coef = if target > self.gain.value() { g_open } else { g_close };
            *x *= self.gain.step(target, coef);
        }
    }
}

// ------------------------------------------------------------------ reverb

const COMB_TUNING: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_TUNING: [usize; 4] = [556, 441, 341, 225];
const STEREO_SPREAD: usize = 23;

#[derive(Clone)]
struct Comb {
    buf: Vec<f32>,
    idx: usize,
    store: f32,
}
impl Comb {
    fn new(n: usize) -> Self {
        Self { buf: vec![0.0; n], idx: 0, store: 0.0 }
    }
    #[inline]
    fn process(&mut self, x: f32, feedback: f32, damp: f32) -> f32 {
        let out = self.buf[self.idx];
        self.store = out * (1.0 - damp) + self.store * damp;
        self.buf[self.idx] = x + self.store * feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

#[derive(Clone)]
struct Allpass {
    buf: Vec<f32>,
    idx: usize,
}
impl Allpass {
    fn new(n: usize) -> Self {
        Self { buf: vec![0.0; n], idx: 0 }
    }
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let b = self.buf[self.idx];
        let out = b - x;
        self.buf[self.idx] = x + b * 0.5;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

pub struct Reverb {
    combs: [Vec<Comb>; 2],
    allpass: [Vec<Allpass>; 2],
}

impl Default for Reverb {
    fn default() -> Self {
        Self::new()
    }
}

impl Reverb {
    pub fn new() -> Self {
        let scale = FS / 44_100.0;
        let mk = |spread: usize| -> (Vec<Comb>, Vec<Allpass>) {
            (
                COMB_TUNING.iter().map(|&n| Comb::new(((n + spread) as f32 * scale) as usize)).collect(),
                ALLPASS_TUNING
                    .iter()
                    .map(|&n| Allpass::new(((n + spread) as f32 * scale) as usize))
                    .collect(),
            )
        };
        let (c0, a0) = mk(0);
        let (c1, a1) = mk(STEREO_SPREAD);
        Self { combs: [c0, c1], allpass: [a0, a1] }
    }

    /// Returns the wet signal (stereo) for a mono input sample.
    #[inline]
    pub fn process(&mut self, x: f32, size: f32, damp: f32) -> (f32, f32) {
        let feedback = 0.7 + 0.28 * size.clamp(0.0, 1.0);
        let damp = damp.clamp(0.0, 0.95) * 0.6;
        let input = x * 0.015;
        let mut out = [0.0f32; 2];
        for ch in 0..2 {
            let mut acc = 0.0;
            for c in self.combs[ch].iter_mut() {
                acc += c.process(input, feedback, damp);
            }
            for a in self.allpass[ch].iter_mut() {
                acc = a.process(acc);
            }
            out[ch] = acc;
        }
        (out[0] * 3.0, out[1] * 3.0)
    }
}

// ------------------------------------------------------------------ chain

pub struct FxChain {
    eq_low: Biquad,
    eq_mid: Biquad,
    eq_high: Biquad,
    eq_key: (f32, f32, f32, f32),
    drive_lp: Biquad,
    crush_hold: f32,
    crush_count: f32,
    ring_phase: f32,
    band_hp: [Biquad; 2],
    band_lp: [Biquad; 2],
    band_key: (f32, f32),
    comp_env: f32,
    chorus: DelayLine,
    chorus_lfo: [Lfo; 3],
    echo: [DelayLine; 2],
    echo_lp: [f32; 2],
    reverb: Reverb,
    comp_gain: Smooth,
    tails_live: bool,
}

impl Default for FxChain {
    fn default() -> Self {
        Self::new()
    }
}

impl FxChain {
    pub fn new() -> Self {
        Self {
            eq_low: Biquad::identity(),
            eq_mid: Biquad::identity(),
            eq_high: Biquad::identity(),
            eq_key: (f32::NAN, 0.0, 0.0, 0.0),
            drive_lp: Biquad::lowpass(8000.0, 0.707, FS),
            crush_hold: 0.0,
            crush_count: 0.0,
            ring_phase: 0.0,
            band_hp: [Biquad::identity(); 2],
            band_lp: [Biquad::identity(); 2],
            band_key: (f32::NAN, 0.0),
            comp_env: 0.0,
            chorus: DelayLine::new(4096),
            chorus_lfo: [Lfo { phase: 0.0 }, Lfo { phase: 0.33 }, Lfo { phase: 0.66 }],
            echo: [DelayLine::new(FS as usize * 2), DelayLine::new(FS as usize * 2)],
            echo_lp: [0.0; 2],
            reverb: Reverb::new(),
            comp_gain: Smooth::new(1.0),
            tails_live: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn update_coeffs(&mut self, p: &FxSettings) {
        let key = (p.bass_db, p.mid_db, p.mid_hz, p.treble_db);
        if self.eq_key != key {
            self.eq_key = key;
            self.eq_low.set_coeffs_from(&Biquad::low_shelf(160.0, p.bass_db, FS));
            self.eq_mid.set_coeffs_from(&Biquad::peaking(p.mid_hz.clamp(150.0, 8000.0), 0.9, p.mid_db, FS));
            self.eq_high.set_coeffs_from(&Biquad::high_shelf(5000.0, p.treble_db, FS));
        }
        let bkey = (p.band_low, p.band_high);
        if self.band_key != bkey {
            self.band_key = bkey;
            let lo = p.band_low.clamp(40.0, 8000.0);
            let hi = p.band_high.clamp(lo * 1.2, FS * 0.45);
            for s in 0..2 {
                self.band_hp[s].set_coeffs_from(&Biquad::highpass(lo, 0.707, FS));
                self.band_lp[s].set_coeffs_from(&Biquad::lowpass(hi, 0.707, FS));
            }
        }
    }

    /// Mono in-place stage (EQ, band, drive, crush, ring, compressor).
    pub fn process_mono(&mut self, buf: &mut [f32], p: &FxSettings) {
        self.update_coeffs(p);
        let comp_att = tc_coeff(5.0, FS);
        let comp_rel = tc_coeff(90.0, FS);
        let comp_smooth = tc_coeff(2.0, FS);
        let makeup = db_to_lin(p.comp_makeup_db);
        let bits = p.crush_bits.clamp(2.0, 16.0);
        let levels = 2f32.powf(bits - 1.0);
        let down = p.crush_down.clamp(1.0, 64.0);
        let pre = 1.0 + p.drive.clamp(0.0, 1.0) * 24.0;
        let drive_comp = 1.0 / soft_clip(pre * 0.5).max(0.2);
        if p.drive_on {
            self.drive_lp.set_coeffs_from(&Biquad::lowpass(
                9000.0 - 6000.0 * p.drive.clamp(0.0, 1.0),
                0.707,
                FS,
            ));
        }
        for x in buf.iter_mut() {
            let mut v = *x;
            if p.eq_on {
                v = self.eq_high.process(self.eq_mid.process(self.eq_low.process(v)));
            }
            if p.band_on {
                let a = self.band_hp[0].process(v);
                let b = self.band_hp[1].process(a);
                let c = self.band_lp[0].process(b);
                v = self.band_lp[1].process(c);
            }
            if p.drive_on {
                let wet = self.drive_lp.process(soft_clip(v * pre) * 0.5 * drive_comp);
                v = v * (1.0 - p.drive_mix) + wet * p.drive_mix;
            }
            if p.crush_on {
                self.crush_count += 1.0;
                if self.crush_count >= down {
                    self.crush_count -= down;
                    self.crush_hold = (v * levels).round() / levels;
                }
                v = self.crush_hold;
            }
            if p.ring_on {
                self.ring_phase += p.ring_hz.clamp(1.0, 4000.0) / FS;
                if self.ring_phase >= 1.0 {
                    self.ring_phase -= 1.0;
                }
                let m = (self.ring_phase * std::f32::consts::TAU).sin();
                v = v * (1.0 - p.ring_mix) + v * m * p.ring_mix * 1.4;
            }
            if p.comp_on {
                let a = v.abs();
                let c = if a > self.comp_env { comp_att } else { comp_rel };
                self.comp_env = a + (self.comp_env - a) * c;
                let env_db = 20.0 * self.comp_env.max(1e-6).log10();
                let over = env_db - p.comp_threshold_db;
                let gr_db = if over > 0.0 { over * (1.0 - 1.0 / p.comp_ratio.max(1.0)) } else { 0.0 };
                let target = db_to_lin(-gr_db);
                let g = self.comp_gain.step(target, comp_smooth);
                v *= g * makeup;
            }
            *x = sanitize(v);
        }
    }

    /// Stereo stage (chorus, echo, reverb). Inputs and outputs may not alias.
    fn clear_tails(&mut self) {
        for d in self.echo.iter_mut() {
            d.clear();
        }
        self.echo_lp = [0.0; 2];
        self.reverb = Reverb::new();
    }

    pub fn process_stereo(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        p: &FxSettings,
    ) {
        // stale tails must not replay when an effect is re-enabled
        if !p.echo_on && !p.reverb_on {
            if self.tails_live {
                self.clear_tails();
                self.tails_live = false;
            }
        } else {
            self.tails_live = true;
        }
        let echo_samples = (p.echo_ms.clamp(20.0, 1500.0) * 0.001 * FS).round();
        let echo_lp = 1.0 - 0.55;
        for k in 0..in_l.len() {
            let (dry_l, dry_r) = (in_l[k], in_r[k]);
            let dry = 0.5 * (dry_l + dry_r);
            let (mut l, mut r) = (dry_l, dry_r);

            if p.chorus_on {
                self.chorus.push(dry);
                let depth = p.chorus_depth.clamp(0.0, 1.0) * 0.008 * FS;
                let base = 0.016 * FS;
                let mut wl = 0.0;
                let mut wr = 0.0;
                for (i, lfo) in self.chorus_lfo.iter_mut().enumerate() {
                    let m = lfo.next(p.chorus_rate.clamp(0.05, 8.0) * (1.0 + 0.13 * i as f32), FS);
                    let s = self.chorus.read(base + depth * m + i as f32 * 0.003 * FS);
                    if i == 1 {
                        wl += s * 0.5;
                        wr += s * 0.5;
                    } else if i == 0 {
                        wl += s;
                    } else {
                        wr += s;
                    }
                }
                let mix = p.chorus_mix.clamp(0.0, 1.0);
                l = dry_l * (1.0 - mix * 0.5) + wl * mix * 0.7;
                r = dry_r * (1.0 - mix * 0.5) + wr * mix * 0.7;
            }

            if p.echo_on {
                let dl = self.echo[0].read(echo_samples);
                let dr = self.echo[1].read(echo_samples);
                // ping-pong: left tap feeds right line and vice versa
                self.echo_lp[0] = dl * echo_lp + self.echo_lp[0] * (1.0 - echo_lp);
                self.echo_lp[1] = dr * echo_lp + self.echo_lp[1] * (1.0 - echo_lp);
                let fb = p.echo_feedback.clamp(0.0, 0.92);
                self.echo[0].push(sanitize(l * 0.5 + self.echo_lp[1] * fb));
                self.echo[1].push(sanitize(r * 0.5 + self.echo_lp[0] * fb));
                let mix = p.echo_mix.clamp(0.0, 1.0);
                l += dl * mix;
                r += dr * mix;
            }

            if p.reverb_on {
                let (wl, wr) = self.reverb.process((l + r) * 0.5, p.reverb_size, p.reverb_damp);
                let mix = p.reverb_mix.clamp(0.0, 1.0);
                l = l * (1.0 - mix * 0.4) + wl * mix;
                r = r * (1.0 - mix * 0.4) + wr * mix;
            }
            out_l[k] = sanitize(l);
            out_r[k] = sanitize(r);
        }
    }
}
