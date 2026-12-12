//! Streaming TD-PSOLA pitch / formant shifter.
//!
//! * pitch and formants are controlled independently,
//! * the target pitch can be a ratio, a fixed frequency (robot / vocaloid) or a
//!   scale quantiser (auto-tune),
//! * unvoiced sounds pass through untouched (only formants are affected),
//! * fixed latency of [`LATENCY`] samples.

use super::pitch::{Estimate, FS, LAG, MAX_F0, MIN_F0, PitchTracker};
use super::util::{cubic, hz_to_midi, midi_to_hz};

/// Fixed processing delay in samples (~42 ms at 48 kHz).
pub const LATENCY: usize = 2048;
const HIST: usize = 1 << 15;
const OLA: usize = 1 << 14;
const NMARKS: usize = 256;
const NEST: usize = 64;
const GUARD: i64 = 1100;
const MAX_HALF: i64 = 1000;
/// Period used for analysis marks in unvoiced regions (samples).
const UNVOICED_PERIOD: f64 = 288.0;
const WSUM_FLOOR: f32 = 0.15;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PitchMap {
    /// Multiply the detected pitch (1.0 leaves it unchanged).
    Ratio(f32),
    /// Force a fixed frequency in Hz (robot voice, vocaloid melody).
    Fixed(f32),
    /// Snap to the nearest note of a scale. `mask` bit *i* allows the pitch class
    /// `(root + i) % 12`; `strength` 0..1 blends from natural to fully snapped.
    Scale { mask: u16, root: u8, strength: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct ShiftCtrl {
    pub map: PitchMap,
    /// Extra pitch multiplier applied after `map` (transpose, vibrato).
    pub post_ratio: f32,
    /// Formant scale factor (1.0 = unchanged, >1 = brighter/smaller head).
    pub formant: f32,
    /// Retune smoothing time constant in ms (0 = instant, hard auto-tune).
    pub retune_ms: f32,
}

impl Default for ShiftCtrl {
    fn default() -> Self {
        Self { map: PitchMap::Ratio(1.0), post_ratio: 1.0, formant: 1.0, retune_ms: 0.0 }
    }
}

impl ShiftCtrl {
    fn is_identity(&self) -> bool {
        matches!(self.map, PitchMap::Ratio(r) if (r * self.post_ratio - 1.0).abs() < 1e-4)
            && (self.formant - 1.0).abs() < 1e-4
    }
}

#[derive(Clone, Copy, Default)]
struct Mark {
    pos: i64,
    period: f32,
    f0: f32,
    voiced: bool,
}

#[derive(Clone, Copy, Default)]
struct Est {
    center: i64,
    e: Estimate,
}

pub struct PitchShifter {
    hist: Vec<f32>,
    n_in: i64,
    tracker: PitchTracker,
    ests: [Est; NEST],
    n_ests: usize,
    marks: [Mark; NMARKS],
    n_marks: usize,
    a_next: f64,
    ola: Vec<f32>,
    wsum: Vec<f32>,
    synth_next: f64,
    synth_started: bool,
    emit: i64,
    ratio_smooth: f32,
    was_voiced: bool,
    bypass: f32,
    last_f0: f32,
}

impl Default for PitchShifter {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn quantise(midi: f32, mask: u16, root: u8) -> f32 {
    let base = midi.round() as i32;
    let mut best = midi;
    let mut best_d = f32::MAX;
    for off in 0..=7i32 {
        for cand in [base - off, base + off] {
            let pc = (cand - root as i32).rem_euclid(12) as u16;
            if mask & (1 << pc) != 0 {
                let d = (cand as f32 - midi).abs();
                if d < best_d {
                    best_d = d;
                    best = cand as f32;
                }
            }
        }
        if best_d < f32::MAX && (off as f32) > best_d + 1.0 {
            break;
        }
    }
    best
}

impl PitchShifter {
    pub fn new() -> Self {
        Self {
            hist: vec![0.0; HIST],
            n_in: 0,
            tracker: PitchTracker::new(),
            ests: [Est::default(); NEST],
            n_ests: 0,
            marks: [Mark::default(); NMARKS],
            n_marks: 0,
            a_next: -1.0,
            ola: vec![0.0; OLA],
            wsum: vec![0.0; OLA],
            synth_next: 0.0,
            synth_started: false,
            emit: -(LATENCY as i64),
            ratio_smooth: 1.0,
            was_voiced: false,
            bypass: 1.0,
            last_f0: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Latest detected fundamental (Hz) or 0 when unvoiced.
    pub fn f0(&self) -> f32 {
        self.last_f0
    }

    #[inline]
    fn h(&self, i: i64) -> f32 {
        self.hist[(i & (HIST as i64 - 1)) as usize]
    }

    fn read_frac(&self, pos: f64) -> f32 {
        let i = pos.floor();
        let t = (pos - i) as f32;
        let i = i as i64;
        cubic(self.h(i - 1), self.h(i), self.h(i + 1), self.h(i + 2), t)
    }

    fn push_est(&mut self, center: i64, e: Estimate) {
        self.ests[self.n_ests % NEST] = Est { center, e };
        self.n_ests += 1;
    }

    fn nearest_est(&self, pos: i64) -> Option<Est> {
        let n = self.n_ests.min(NEST);
        let mut best: Option<Est> = None;
        let mut best_d = i64::MAX;
        for k in 0..n {
            let e = self.ests[(self.n_ests - 1 - k) % NEST];
            let d = (e.center - pos).abs();
            if d < best_d {
                best_d = d;
                best = Some(e);
            }
        }
        best
    }

    fn mark(&self, back: usize) -> Mark {
        self.marks[(self.n_marks - 1 - back) % NMARKS]
    }

    fn nearest_mark(&self, ts: i64) -> Option<Mark> {
        let n = self.n_marks.min(NMARKS);
        if n == 0 {
            return None;
        }
        let mut best = self.mark(0);
        let mut best_d = (best.pos - ts).abs();
        for k in 1..n {
            let m = self.mark(k);
            let d = (m.pos - ts).abs();
            if d < best_d {
                best = m;
                best_d = d;
            }
            if m.pos < ts - 2 * MAX_HALF {
                break;
            }
        }
        Some(best)
    }

    fn target_ratio(ctrl: &ShiftCtrl, f0: f32) -> f32 {
        let base = match ctrl.map {
            PitchMap::Ratio(r) => r,
            PitchMap::Fixed(hz) => hz / f0,
            PitchMap::Scale { mask, root, strength } => {
                let m = hz_to_midi(f0);
                let q = quantise(m, mask, root);
                let target = m + (q - m) * strength.clamp(0.0, 1.0);
                midi_to_hz(target) / f0
            }
        };
        (base * ctrl.post_ratio).clamp(0.25, 4.0)
    }

    /// Process `input`; `out` receives the shifted signal, `dry` the input delayed by
    /// [`LATENCY`] (handy for mixing the original voice back in).
    pub fn process(&mut self, input: &[f32], out: &mut [f32], dry: &mut [f32], ctrl: &ShiftCtrl) {
        debug_assert!(input.len() == out.len() && input.len() == dry.len());
        let len = input.len();
        let emit_start = self.emit;

        // 1. analysis
        for &x in input {
            self.hist[(self.n_in & (HIST as i64 - 1)) as usize] = x;
            self.n_in += 1;
            if let Some(e) = self.tracker.push(x) {
                let center = self.n_in - LAG as i64;
                self.last_f0 = e.f0;
                self.push_est(center, e);
            }
        }
        self.make_marks();

        // 2. synthesis
        let emit_end = emit_start + len as i64;
        self.synthesise(emit_end, ctrl);

        // 3. emission
        let identity = ctrl.is_identity();
        for k in 0..len {
            let s = emit_start + k as i64;
            let idx = (s & (OLA as i64 - 1)) as usize;
            let w = self.wsum[idx];
            let wet = if s >= 0 { self.ola[idx] / w.max(WSUM_FLOOR) } else { 0.0 };
            self.ola[idx] = 0.0;
            self.wsum[idx] = 0.0;
            let dry_s = if s >= 0 { self.h(s) } else { 0.0 };
            let target = if identity { 1.0 } else { 0.0 };
            self.bypass += (target - self.bypass) * 0.004;
            out[k] = dry_s * self.bypass + wet * (1.0 - self.bypass);
            dry[k] = dry_s;
        }
        self.emit = emit_end;
    }

    fn make_marks(&mut self) {
        if self.n_ests == 0 {
            return;
        }
        let latest = self.ests[(self.n_ests - 1) % NEST].center;
        if self.a_next < 0.0 {
            self.a_next = latest.max(0) as f64;
        }
        while self.a_next <= latest as f64 {
            let pos = self.a_next.round() as i64;
            let (period, f0, voiced) = match self.nearest_est(pos) {
                Some(Est { e, .. }) if e.f0 > 0.0 => {
                    let p = (FS / e.f0.clamp(MIN_F0, MAX_F0)) as f64;
                    (p, e.f0, true)
                }
                _ => (UNVOICED_PERIOD, 0.0, false),
            };
            self.marks[self.n_marks % NMARKS] = Mark { pos, period: period as f32, f0, voiced };
            self.n_marks += 1;
            self.a_next += period;
        }
    }

    fn synthesise(&mut self, emit_end: i64, ctrl: &ShiftCtrl) {
        if self.n_marks == 0 {
            return;
        }
        if !self.synth_started {
            self.synth_next = self.mark(self.n_marks.min(NMARKS) - 1).pos as f64;
            self.synth_started = true;
        }
        let mut guard_iter = 0;
        while self.synth_next < (emit_end + GUARD) as f64 && guard_iter < 4096 {
            guard_iter += 1;
            let ts = self.synth_next;
            let Some(m) = self.nearest_mark(ts.round() as i64) else { break };

            let (ratio, formant) = if m.voiced && m.f0 > 0.0 {
                let target = Self::target_ratio(ctrl, m.f0);
                let alpha = if ctrl.retune_ms <= 0.0 || !self.was_voiced {
                    1.0
                } else {
                    let t_ms = m.period / target / FS * 1000.0;
                    1.0 - (-t_ms / ctrl.retune_ms).exp()
                };
                self.ratio_smooth += (target - self.ratio_smooth) * alpha;
                self.was_voiced = true;
                (self.ratio_smooth, ctrl.formant)
            } else {
                self.was_voiced = false;
                self.ratio_smooth = 1.0;
                (1.0, ctrl.formant)
            };
            let formant = formant.clamp(0.5, 2.0);

            let t_out = (m.period / ratio).max(16.0) as f64;
            let half_src = m.period as f64;
            let half = ((half_src / formant as f64).round() as i64).clamp(8, MAX_HALF);
            let step = half_src / half as f64;
            let ts_i = ts.round() as i64;
            for j in -half..=half {
                let s = ts_i + j;
                if s < self.emit {
                    continue;
                }
                let src = m.pos as f64 + j as f64 * step;
                if src >= (self.n_in - 3) as f64 || src < (self.n_in - HIST as i64 + 4) as f64 {
                    continue;
                }
                let x = self.read_frac(src);
                let w = 0.5 * (1.0 + (std::f32::consts::PI * j as f32 / (half + 1) as f32).cos());
                let idx = (s & (OLA as i64 - 1)) as usize;
                self.ola[idx] += w * x;
                self.wsum[idx] += w;
            }
            self.synth_next += t_out;
        }
        if guard_iter >= 4096 {
            // should never happen; resynchronise instead of spinning
            self.synth_next = emit_end as f64;
        }
    }
}
