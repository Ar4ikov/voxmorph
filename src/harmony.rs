//! Offline harmony analysis of a music track: global key plus a time-line of
//! major/minor triads.
//!
//! The result drives the vocoder synth carrier (play the track's chords) and
//! auto-tune (snap to the track's key).
//!
//! Pipeline: 4x decimation to 12 kHz -> centred STFT (8192 samples, 0.1 s hop)
//! -> log-compressed, whitened semitone spectrum (55 Hz .. 2.1 kHz) -> chroma
//! -> Krumhansl-Schmuckler key estimate -> 24 triad templates (with harmonic
//! overtones) + "no chord" -> Viterbi smoothing with a switching penalty and a
//! small bias toward chords diatonic to the key -> minimum-duration cleanup.

use rustfft::{FftPlanner, num_complex::Complex};

/// A chord occupying `[start, start + dur)` seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChordSpan {
    pub start: f32,
    pub dur: f32,
    /// Pitch class of the root, 0 = C.
    pub root: u8,
    pub minor: bool,
}

/// Harmony of a whole track.
#[derive(Clone, Debug, Default)]
pub struct Harmony {
    /// Pitch class of the tonic, 0 = C.
    pub key: u8,
    pub minor: bool,
    /// Chords sorted by start time, non-overlapping. Gaps mean "no chord".
    pub chords: Vec<ChordSpan>,
    /// Track length in seconds.
    pub length: f32,
}

const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

impl Harmony {
    /// Chord sounding at time `t` (seconds), if any.
    pub fn chord_at(&self, t: f32) -> Option<ChordSpan> {
        let i = self.chords.partition_point(|c| c.start <= t);
        if i == 0 {
            return None;
        }
        let c = self.chords[i - 1];
        (t < c.start + c.dur).then_some(c)
    }

    /// Key as text, e.g. `"A minor"`.
    pub fn key_name(&self) -> String {
        format!("{} {}", NOTE_NAMES[(self.key % 12) as usize], if self.minor { "minor" } else { "major" })
    }

    /// Chord as text, e.g. `"Am"`, `"F"`.
    pub fn chord_name(c: &ChordSpan) -> String {
        format!("{}{}", NOTE_NAMES[(c.root % 12) as usize], if c.minor { "m" } else { "" })
    }

    /// MIDI notes for a chord (C4 = 60): bass root in octave 3, then the
    /// root-position triad in octave 4.
    pub fn chord_notes(c: &ChordSpan) -> [u8; 4] {
        let r = c.root % 12;
        let third = if c.minor { 3 } else { 4 };
        [48 + r, 60 + r, 60 + r + third, 60 + r + 7]
    }
}

const IN_RATE: f32 = 48_000.0;
const DECIM: usize = 4;
const RATE: f32 = IN_RATE / DECIM as f32;
const FRAME: usize = 8192;
const HOP: usize = 1200; // 0.1 s at 12 kHz
const HOP_S: f32 = HOP as f32 / RATE;
const MIDI_LO: usize = 33; // A1, 55 Hz
const MIDI_HI: usize = 96; // C7, ~2093 Hz
const NSEMI: usize = MIDI_HI - MIDI_LO + 1;
const N_STATES: usize = 25; // 24 triads + no-chord
const NO_CHORD: usize = 24;
const SWITCH_PENALTY: f32 = 0.6;
const DIATONIC_BIAS: f32 = 0.03;
const NO_CHORD_SCORE: f32 = 0.3;
const MIN_DUR: f32 = 0.4; // seconds
const SILENCE_RMS: f32 = 1e-4;

/// Analyse mono samples at 48 kHz.
pub fn analyze(mono: &[f32]) -> Harmony {
    let length = mono.len() as f32 / IN_RATE;
    let mut out = Harmony { length, ..Default::default() };
    if mono.len() < DECIM * 64 {
        return out;
    }
    let x = decimate(mono);
    let (chroma, silent) = chromagram(&x);
    if silent.iter().all(|&s| s) {
        return out;
    }

    // ---- key ----
    let mut sum = [0.0f32; 12];
    for (c, &s) in chroma.iter().zip(&silent) {
        if !s {
            for k in 0..12 {
                sum[k] += c[k];
            }
        }
    }
    let (key, minor) = estimate_key(&sum);
    out.key = key;
    out.minor = minor;

    // ---- chords ----
    let templates = chord_templates();
    let diatonic = diatonic_set(key, minor);
    let n = chroma.len();
    let mut emis = vec![[0.0f32; N_STATES]; n];
    for i in 0..n {
        if silent[i] {
            emis[i][NO_CHORD] = 1.0;
            continue;
        }
        for s in 0..24 {
            let t = &templates[s];
            let mut d = 0.0;
            for k in 0..12 {
                d += t[k] * chroma[i][k];
            }
            emis[i][s] = d + if diatonic[s] { DIATONIC_BIAS } else { 0.0 };
        }
        emis[i][NO_CHORD] = NO_CHORD_SCORE;
    }
    let path = viterbi(&emis);

    // segments [state, first frame, end frame)
    let mut segs: Vec<(usize, usize, usize)> = Vec::new();
    for (i, &s) in path.iter().enumerate() {
        match segs.last_mut() {
            Some(last) if last.0 == s => last.2 = i + 1,
            _ => segs.push((s, i, i + 1)),
        }
    }
    // span edges in seconds: frame i is centred at i * HOP_S
    let edge = |f: usize| -> f32 {
        if f == 0 {
            0.0
        } else if f >= n {
            length
        } else {
            ((f as f32 - 0.5) * HOP_S).min(length)
        }
    };
    let dur = |s: &(usize, usize, usize)| edge(s.2) - edge(s.1);
    // absorb too-short segments into the longer neighbour
    loop {
        let short = segs
            .iter()
            .enumerate()
            .filter(|(_, s)| dur(s) < MIN_DUR - 1e-3)
            .min_by(|a, b| dur(a.1).total_cmp(&dur(b.1)))
            .map(|(i, _)| i);
        let Some(i) = short else { break };
        if segs.len() == 1 {
            break;
        }
        let left = (i > 0).then(|| dur(&segs[i - 1]));
        let right = (i + 1 < segs.len()).then(|| dur(&segs[i + 1]));
        let into_left = match (left, right) {
            (Some(l), Some(r)) => l >= r,
            (Some(_), None) => true,
            _ => false,
        };
        if into_left {
            segs[i - 1].2 = segs[i].2;
        } else {
            segs[i + 1].1 = segs[i].1;
        }
        segs.remove(i);
        // merge equal neighbours
        let mut merged: Vec<(usize, usize, usize)> = Vec::with_capacity(segs.len());
        for s in segs.drain(..) {
            match merged.last_mut() {
                Some(last) if last.0 == s.0 => last.2 = s.2,
                _ => merged.push(s),
            }
        }
        segs = merged;
    }

    for &(s, a, b) in &segs {
        if s == NO_CHORD {
            continue;
        }
        let (start, end) = (edge(a), edge(b));
        if end > start {
            out.chords.push(ChordSpan { start, dur: end - start, root: (s % 12) as u8, minor: s >= 12 });
        }
    }
    out
}

/// Windowed-sinc low-pass (cut-off ~4.5 kHz) and 4x down-sampling.
fn decimate(x: &[f32]) -> Vec<f32> {
    const TAPS: usize = 31;
    let fc = 4500.0 / IN_RATE;
    let mid = (TAPS / 2) as f32;
    let mut h = [0.0f32; TAPS];
    let mut norm = 0.0;
    for (i, hi) in h.iter_mut().enumerate() {
        let t = i as f32 - mid;
        let sinc = if t == 0.0 {
            2.0 * fc
        } else {
            (2.0 * std::f32::consts::PI * fc * t).sin() / (std::f32::consts::PI * t)
        };
        let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (TAPS - 1) as f32).cos();
        *hi = sinc * w;
        norm += *hi;
    }
    for hi in &mut h {
        *hi /= norm;
    }
    let n_out = x.len() / DECIM;
    let mut y = Vec::with_capacity(n_out);
    let half = TAPS / 2;
    for o in 0..n_out {
        let c = o * DECIM;
        let mut acc = 0.0f32;
        if c >= half && c + half < x.len() {
            let seg = &x[c - half..c - half + TAPS];
            for (a, b) in seg.iter().zip(&h) {
                acc += a * b;
            }
        } else {
            for (k, hk) in h.iter().enumerate() {
                let idx = c as isize + k as isize - half as isize;
                if idx >= 0 && (idx as usize) < x.len() {
                    acc += x[idx as usize] * hk;
                }
            }
        }
        y.push(if acc.is_finite() { acc } else { 0.0 });
    }
    y
}

/// Centred STFT -> per-frame L2-normalised chroma, plus a silence flag.
fn chromagram(x: &[f32]) -> (Vec<[f32; 12]>, Vec<bool>) {
    let n_frames = x.len() / HOP + 1;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FRAME);
    let mut scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let mut buf = vec![Complex::new(0.0f32, 0.0); FRAME];
    let window: Vec<f32> = (0..FRAME)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / FRAME as f32).cos())
        .collect();

    // bin -> (semitone index, weight), triangular over +-1 semitone
    let mut map: Vec<(usize, usize, f32)> = Vec::new(); // (bin, semi, weight)
    let bin_hz = RATE / FRAME as f32;
    let k_lo = ((55.0 * 2f32.powf(-1.0 / 12.0)) / bin_hz).floor().max(1.0) as usize;
    let k_hi = ((2093.0 * 2f32.powf(1.0 / 12.0)) / bin_hz).ceil() as usize;
    for k in k_lo..=k_hi.min(FRAME / 2) {
        let f = k as f32 * bin_hz;
        let p = 69.0 + 12.0 * (f / 440.0).log2() - MIDI_LO as f32;
        let base = p.floor();
        let frac = p - base;
        for (m, w) in [(base, 1.0 - frac), (base + 1.0, frac)] {
            if m >= 0.0 && (m as usize) < NSEMI && w > 0.0 {
                map.push((k, m as usize, w));
            }
        }
    }

    let half = FRAME / 2;
    let mut rms = vec![0.0f32; n_frames];
    let mut chroma = vec![[0.0f32; 12]; n_frames];
    let mut mags = vec![0.0f32; FRAME / 2 + 1];
    for (fi, r) in rms.iter_mut().enumerate() {
        let centre = fi * HOP;
        let mut e = 0.0f32;
        for i in 0..FRAME {
            let idx = centre as isize + i as isize - half as isize;
            let v = if idx >= 0 && (idx as usize) < x.len() { x[idx as usize] } else { 0.0 };
            e += v * v;
            buf[i] = Complex::new(v * window[i], 0.0);
        }
        *r = (e / FRAME as f32).sqrt();
        if *r < SILENCE_RMS {
            continue;
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        for k in k_lo..=k_hi.min(FRAME / 2) {
            mags[k] = buf[k].norm();
        }
        let mut semi = [0.0f32; NSEMI];
        for &(k, m, w) in &map {
            semi[m] += w * mags[k];
        }
        let mx = semi.iter().cloned().fold(0.0f32, f32::max);
        if mx <= 1e-12 || !mx.is_finite() {
            *r = 0.0;
            continue;
        }
        // log compression
        for s in &mut semi {
            *s = (1.0 + 100.0 * *s / mx).ln();
        }
        // whitening: subtract local mean over +-6 semitones
        let mut white = [0.0f32; NSEMI];
        for m in 0..NSEMI {
            let a = m.saturating_sub(6);
            let b = (m + 6).min(NSEMI - 1);
            let mean = semi[a..=b].iter().sum::<f32>() / (b - a + 1) as f32;
            white[m] = (semi[m] - mean).max(0.0);
        }
        let c = &mut chroma[fi];
        for m in 0..NSEMI {
            c[(m + MIDI_LO) % 12] += white[m];
        }
        let norm = c.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-9 {
            for v in c.iter_mut() {
                *v /= norm;
            }
        } else {
            *r = 0.0;
        }
    }
    // relative silence gate: 60 dB below the loudest frame
    let loud = rms.iter().cloned().fold(0.0f32, f32::max);
    let gate = (loud * 1e-3).max(SILENCE_RMS);
    let silent = rms.iter().map(|&r| r < gate).collect();
    (chroma, silent)
}

fn estimate_key(chroma: &[f32; 12]) -> (u8, bool) {
    const MAJOR: [f32; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
    const MINOR: [f32; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
    let mut best = (f32::NEG_INFINITY, 0u8, false);
    for (profile, minor) in [(&MAJOR, false), (&MINOR, true)] {
        for key in 0..12 {
            let r = pearson(chroma, |k| profile[(k + 12 - key) % 12]);
            if r > best.0 {
                best = (r, key as u8, minor);
            }
        }
    }
    (best.1, best.2)
}

fn pearson(a: &[f32; 12], b: impl Fn(usize) -> f32) -> f32 {
    let ma = a.iter().sum::<f32>() / 12.0;
    let mb = (0..12).map(&b).sum::<f32>() / 12.0;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for k in 0..12 {
        let x = a[k] - ma;
        let y = b(k) - mb;
        num += x * y;
        da += x * x;
        db += y * y;
    }
    num / (da * db).sqrt().max(1e-12)
}

/// Unit-norm templates: states 0..12 major, 12..24 minor (root = state % 12).
/// Each chord tone carries a little of its 3rd and 5th harmonics.
fn chord_templates() -> [[f32; 12]; 24] {
    let mut t = [[0.0f32; 12]; 24];
    for s in 0..24 {
        let root = s % 12;
        let third = if s >= 12 { 3 } else { 4 };
        for (iv, amp) in [(0usize, 1.0f32), (third, 0.9), (7, 0.9)] {
            let pc = root + iv;
            t[s][pc % 12] += amp;
            t[s][(pc + 7) % 12] += 0.15 * amp; // 3rd harmonic
            t[s][(pc + 4) % 12] += 0.05 * amp; // 5th harmonic
        }
        let n = t[s].iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut t[s] {
            *v /= n;
        }
    }
    t
}

/// Which of the 24 triads are diatonic (minor keys include the major V).
fn diatonic_set(key: u8, minor: bool) -> [bool; 24] {
    let k = key as usize;
    let mut d = [false; 24];
    let (majors, minors): (&[usize], &[usize]) =
        if minor { (&[3, 7, 8, 10], &[0, 5, 7]) } else { (&[0, 5, 7], &[2, 4, 9]) };
    for &m in majors {
        d[(k + m) % 12] = true;
    }
    for &m in minors {
        d[12 + (k + m) % 12] = true;
    }
    d
}

fn viterbi(emis: &[[f32; N_STATES]]) -> Vec<usize> {
    let n = emis.len();
    if n == 0 {
        return Vec::new();
    }
    let mut score = emis[0];
    let mut back = vec![[0u8; N_STATES]; n];
    for i in 1..n {
        let (best_s, best_v) = score
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |acc, (s, &v)| if v > acc.1 { (s, v) } else { acc });
        let mut next = [0.0f32; N_STATES];
        for s in 0..N_STATES {
            let stay = score[s];
            let switch = best_v - SWITCH_PENALTY;
            if stay >= switch {
                next[s] = stay + emis[i][s];
                back[i][s] = s as u8;
            } else {
                next[s] = switch + emis[i][s];
                back[i][s] = best_s as u8;
            }
        }
        score = next;
    }
    let mut s = score
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |acc, (s, &v)| if v > acc.1 { (s, v) } else { acc })
        .0;
    let mut path = vec![0usize; n];
    for i in (0..n).rev() {
        path[i] = s;
        s = back[i][s] as usize;
    }
    path
}
