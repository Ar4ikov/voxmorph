//! The real-time engine: owns every DSP module and turns microphone blocks into stereo
//! output blocks. It is device-agnostic, so it is used by the live audio runtime and by the
//! offline renderer alike. `process` never allocates or locks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use arc_swap::{ArcSwap, ArcSwapOption};

use crate::ENGINE_RATE;
use crate::audio_file::Clip;
use crate::dsp::effects::{FxChain, NoiseGate};
use crate::dsp::pitch::FS;
use crate::dsp::psola::{LATENCY, PitchMap, PitchShifter, ShiftCtrl};
use crate::dsp::synth::{NoteSet, Synth, expand_chord, noise_block};
use crate::dsp::util::{Noise, Smooth, db_to_lin, midi_to_hz, sanitize, semi_to_ratio, tc_coeff};
use crate::dsp::vocoder::ChannelVocoder;
use crate::harmony::Harmony;
use crate::melody::Melody;
use crate::params::{Carrier, Mode, Settings};

/// Frames processed per internal block (2.7 ms at 48 kHz).
pub const BLOCK: usize = 128;

/// Values the engine publishes for the UI (all lock-free).
pub struct Meters {
    in_peak: AtomicU32,
    out_peak: AtomicU32,
    f0: AtomicU32,
    target: AtomicU32,
    cpu: AtomicU32,
    pub xruns: AtomicU32,
    pub clips: AtomicU32,
}

#[inline]
fn bits(x: f32) -> u32 {
    x.to_bits()
}

impl Meters {
    fn new() -> Self {
        Self {
            in_peak: AtomicU32::new(0),
            out_peak: AtomicU32::new(0),
            f0: AtomicU32::new(0),
            target: AtomicU32::new(bits(-1.0)),
            cpu: AtomicU32::new(0),
            xruns: AtomicU32::new(0),
            clips: AtomicU32::new(0),
        }
    }
    /// Peak since the last call (linear 0..).
    pub fn take_in_peak(&self) -> f32 {
        f32::from_bits(self.in_peak.swap(0, Ordering::Relaxed))
    }
    pub fn take_out_peak(&self) -> f32 {
        f32::from_bits(self.out_peak.swap(0, Ordering::Relaxed))
    }
    /// Detected input pitch in Hz (0 = unvoiced).
    pub fn f0(&self) -> f32 {
        f32::from_bits(self.f0.load(Ordering::Relaxed))
    }
    /// Target MIDI note of the vocaloid / auto-tune stage (negative = none).
    pub fn target_midi(&self) -> f32 {
        f32::from_bits(self.target.load(Ordering::Relaxed))
    }
    /// DSP load 0..1 (fraction of the real-time budget).
    pub fn cpu(&self) -> f32 {
        f32::from_bits(self.cpu.load(Ordering::Relaxed))
    }
}

/// State shared between the UI / IO threads and the engine.
pub struct Shared {
    pub settings: ArcSwap<Settings>,
    pub track: ArcSwapOption<Clip>,
    pub melody: ArcSwapOption<Melody>,
    /// Key and chords of the loaded track (filled by background analysis).
    pub harmony: ArcSwapOption<Harmony>,
    keys: [AtomicU64; 2],
    pub playing: AtomicBool,
    /// Replace the output with a steady 440 Hz tone (to check that other apps hear VoxMorph).
    pub test_tone: AtomicBool,
    seek: AtomicI64,
    position: AtomicU64,
    pub meters: Meters,
    /// AI voice: active model (hot-swappable), latency and inference statistics.
    pub ai: Arc<crate::ai::AiShared>,
}

impl Shared {
    pub fn new(settings: Settings) -> Arc<Self> {
        Arc::new(Self {
            settings: ArcSwap::from_pointee(settings),
            track: ArcSwapOption::empty(),
            melody: ArcSwapOption::empty(),
            harmony: ArcSwapOption::empty(),
            keys: [AtomicU64::new(0), AtomicU64::new(0)],
            playing: AtomicBool::new(false),
            test_tone: AtomicBool::new(false),
            seek: AtomicI64::new(-1),
            position: AtomicU64::new(0),
            meters: Meters::new(),
            ai: Arc::new(crate::ai::AiShared::new()),
        })
    }

    pub fn set_settings(&self, s: Settings) {
        self.settings.store(Arc::new(s));
    }

    pub fn settings(&self) -> Settings {
        **self.settings.load()
    }

    pub fn set_key(&self, note: u8, on: bool) {
        if note > 127 {
            return;
        }
        let (w, b) = ((note / 64) as usize, note % 64);
        if on {
            self.keys[w].fetch_or(1 << b, Ordering::Relaxed);
        } else {
            self.keys[w].fetch_and(!(1 << b), Ordering::Relaxed);
        }
    }

    pub fn release_all_keys(&self) {
        self.keys[0].store(0, Ordering::Relaxed);
        self.keys[1].store(0, Ordering::Relaxed);
    }

    pub fn held_notes(&self) -> NoteSet {
        self.keys[0].load(Ordering::Relaxed) as u128 | ((self.keys[1].load(Ordering::Relaxed) as u128) << 64)
    }

    /// Request a transport jump (in seconds).
    pub fn seek_seconds(&self, secs: f32) {
        self.seek.store((secs.max(0.0) * ENGINE_RATE as f32) as i64, Ordering::Relaxed);
    }

    pub fn position_seconds(&self) -> f32 {
        self.position.load(Ordering::Relaxed) as f32 / ENGINE_RATE as f32
    }

    /// Length (s) the transport loops over: the track, or else the melody.
    pub fn transport_length(&self) -> f32 {
        if let Some(t) = self.track.load().as_ref() {
            return t.seconds();
        }
        self.melody.load().as_ref().map(|m| m.length).unwrap_or(0.0)
    }
}

pub struct Engine {
    shared: Arc<Shared>,
    gate: NoiseGate,
    shifter: PitchShifter,
    vocoder: ChannelVocoder,
    synth: Synth,
    fx: [FxChain; 2],
    ai: crate::ai::AiStage,
    noise: Noise,
    pos: u64,
    in_gain: Smooth,
    out_gain: Smooth,
    voice_gain: Smooth,
    synth_gain: Smooth,
    synth_tail: u32,
    // vocaloid state
    singer_midi: f32,
    note_id: i64,
    note_age_ms: f32,
    vib_phase: f32,
    // scratch
    x: [f32; BLOCK],
    wet: [f32; BLOCK],
    dry: [f32; BLOCK],
    car: [[f32; BLOCK]; 2],
    voc: [[f32; BLOCK]; 2],
    mix: [[f32; BLOCK]; 2],
    fxo: [[f32; BLOCK]; 2],
    cpu: f32,
    tone_phase: f32,
}

fn highest_note(set: NoteSet) -> Option<u8> {
    (set != 0).then(|| (127 - set.leading_zeros()) as u8)
}

impl Engine {
    pub fn new(shared: Arc<Shared>) -> Self {
        let ai = crate::ai::AiStage::new(shared.ai.clone());
        Self {
            shared,
            gate: NoiseGate::new(),
            shifter: PitchShifter::new(),
            vocoder: ChannelVocoder::new(),
            synth: Synth::new(),
            fx: [FxChain::new(), FxChain::new()],
            ai,
            noise: Noise::new(0x1234_5678),
            pos: 0,
            in_gain: Smooth::new(1.0),
            out_gain: Smooth::new(1.0),
            voice_gain: Smooth::new(1.0),
            synth_gain: Smooth::new(0.0),
            synth_tail: 0,
            singer_midi: f32::NAN,
            note_id: -1,
            note_age_ms: 0.0,
            vib_phase: 0.0,
            x: [0.0; BLOCK],
            wet: [0.0; BLOCK],
            dry: [0.0; BLOCK],
            car: [[0.0; BLOCK]; 2],
            voc: [[0.0; BLOCK]; 2],
            mix: [[0.0; BLOCK]; 2],
            fxo: [[0.0; BLOCK]; 2],
            cpu: 0.0,
            tone_phase: 0.0,
        }
    }

    pub fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    /// Processing delay of the current mode in samples.
    pub fn latency_samples(settings: &Settings) -> usize {
        match settings.mode {
            Mode::Voice | Mode::Vocaloid => LATENCY,
            Mode::Vocoder => 0,
            // depends on the loaded model: use `latency_for`
            Mode::Ai => 0,
        }
    }

    /// Processing delay of the current mode in samples, including the loaded AI model
    /// (model block + worker buffering + the network's own delay) in AI mode.
    pub fn latency_for(settings: &Settings, shared: &Shared) -> usize {
        match settings.mode {
            Mode::Ai => shared.ai.latency_samples(),
            _ => Self::latency_samples(settings),
        }
    }

    pub fn reset(&mut self) {
        let shared = self.shared.clone();
        *self = Engine::new(shared);
    }

    /// Process any number of frames (chunked internally).
    pub fn process(&mut self, input: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        debug_assert!(input.len() == out_l.len() && input.len() == out_r.len());
        // the AI stage needs the device's burst size to size its real-time margin
        self.ai.note_callback(input.len());
        let mut i = 0;
        while i < input.len() {
            let n = (input.len() - i).min(BLOCK);
            self.process_block(&input[i..i + n], &mut out_l[i..i + n], &mut out_r[i..i + n]);
            i += n;
        }
    }

    fn process_block(&mut self, input: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let started = Instant::now();
        let n = input.len();
        let s: Settings = self.shared.settings();
        let track = self.shared.track.load();
        let melody = self.shared.melody.load();
        let dt_ms = n as f32 / FS * 1000.0;

        // ---- transport
        let seek = self.shared.seek.swap(-1, Ordering::Relaxed);
        if seek >= 0 {
            self.pos = seek as u64;
        }
        let mut playing = self.shared.playing.load(Ordering::Relaxed);
        let track_len = track.as_ref().map(|t| t.frames.len()).unwrap_or(0);
        let loop_len = if track_len > 0 {
            track_len
        } else {
            melody.as_ref().map(|m| (m.length * FS) as usize).unwrap_or(0)
        };
        if loop_len > 0 && self.pos as usize >= loop_len {
            self.pos = if s.loop_track { self.pos % loop_len as u64 } else { 0 };
            if !s.loop_track {
                self.shared.playing.store(false, Ordering::Relaxed);
                playing = false;
            }
        }
        let t_secs = self.pos as f32 / FS;

        // ---- input stage
        let in_target = db_to_lin(s.input_gain_db);
        let gcoef = tc_coeff(10.0, FS);
        let mut peak_in = 0.0f32;
        for k in 0..n {
            let g = self.in_gain.step(in_target, gcoef);
            let v = sanitize(input[k]) * g;
            peak_in = peak_in.max(v.abs());
            self.x[k] = v;
        }
        self.gate.process(&mut self.x[..n], &s.gate);

        let keys = self.shared.held_notes();
        let mut target_report = -1.0f32;

        if s.mode != Mode::Ai {
            self.ai.deactivate();
        }
        match s.mode {
            Mode::Ai => {
                // neural voice conversion runs on a worker thread (crate::ai); this only moves
                // samples through lock-free rings
                let (m0, m1) = self.mix.split_at_mut(1);
                if self.ai.process(&self.x[..n], &mut m0[0][..n], &s.ai) {
                    self.shared.meters.xruns.fetch_add(1, Ordering::Relaxed);
                }
                m1[0][..n].copy_from_slice(&m0[0][..n]);
            }
            Mode::Voice => {
                let v = &s.voice;
                let (map, key_note) = if v.robot {
                    (PitchMap::Fixed(v.robot_hz.clamp(40.0, 800.0)), None)
                } else if v.autotune {
                    (
                        PitchMap::Scale { mask: v.scale.mask(), root: v.key % 12, strength: v.strength },
                        Some(v.key),
                    )
                } else {
                    (PitchMap::Ratio(1.0), None)
                };
                let _ = key_note;
                let ctrl = ShiftCtrl {
                    map,
                    // tiny offsets are inaudible but would keep PSOLA running: treat them as 0
                    post_ratio: semi_to_ratio(if v.pitch.abs() < 0.1 { 0.0 } else { v.pitch }),
                    formant: semi_to_ratio(if v.formant.abs() < 0.1 { 0.0 } else { v.formant }),
                    retune_ms: if v.autotune && !v.robot { v.speed_ms } else { 0.0 },
                };
                self.shifter.process(&self.x[..n], &mut self.wet[..n], &mut self.dry[..n], &ctrl);
                if v.robot {
                    target_report = crate::dsp::util::hz_to_midi(v.robot_hz);
                }
                for k in 0..n {
                    let y = self.wet[k] * (1.0 - 0.5 * v.original_mix) + self.dry[k] * v.original_mix;
                    self.mix[0][k] = y;
                    self.mix[1][k] = y;
                }
            }
            Mode::Vocoder => {
                let v = &s.vocoder;
                match v.carrier {
                    Carrier::Synth => {
                        let melody_active = playing && melody.as_ref().is_some_and(|m| !m.is_empty());
                        let lead = if melody_active && keys == 0 {
                            melody
                                .as_ref()
                                .and_then(|m| m.note_at(t_secs))
                                .map(|(_, n)| midi_to_hz(n + 12.0 * v.synth.octave as f32))
                        } else {
                            None
                        };
                        let base: NoteSet = if keys != 0 {
                            keys
                        } else if v.synth.drone && !melody_active {
                            1u128 << v.synth.root.min(127)
                        } else {
                            0
                        };
                        let notes = expand_chord(base, v.synth.chord.intervals(), v.synth.octave);
                        let (c0, c1) = self.car.split_at_mut(1);
                        self.synth.render(notes, lead, &v.synth, 0.0, &mut c0[0][..n], &mut c1[0][..n]);
                    }
                    Carrier::TrackChords => {
                        // the synth plays whatever chord the track is on right now
                        let harmony = self.shared.harmony.load();
                        let mut notes: NoteSet = 0;
                        if keys != 0 {
                            notes = expand_chord(keys, v.synth.chord.intervals(), v.synth.octave);
                        } else if playing {
                            if let Some(c) = harmony.as_ref().and_then(|h| h.chord_at(t_secs)) {
                                for n in Harmony::chord_notes(&c) {
                                    let n = n as i32 + 12 * v.synth.octave;
                                    if (0..128).contains(&n) {
                                        notes |= 1u128 << n;
                                    }
                                }
                            }
                        }
                        let (c0, c1) = self.car.split_at_mut(1);
                        self.synth.render(notes, None, &v.synth, 0.0, &mut c0[0][..n], &mut c1[0][..n]);
                    }
                    Carrier::Track => {
                        fill_from_track(&mut self.car, track.as_deref(), self.pos, playing, s.loop_track, n);
                    }
                    Carrier::Noise => {
                        let (c0, c1) = self.car.split_at_mut(1);
                        noise_block(&mut self.noise, &mut c0[0][..n], &mut c1[0][..n], 0.35);
                    }
                }
                let (v0, v1) = self.voc.split_at_mut(1);
                self.vocoder.process(
                    &self.x[..n],
                    &self.car[0][..n],
                    &self.car[1][..n],
                    &mut v0[0][..n],
                    &mut v1[0][..n],
                    v,
                );
                for k in 0..n {
                    self.mix[0][k] = self.voc[0][k] + self.x[k] * v.voice_mix;
                    self.mix[1][k] = self.voc[1][k] + self.x[k] * v.voice_mix;
                }
            }
            Mode::Vocaloid => {
                let v = &s.vocaloid;
                // --- which note should be sung?
                let (target, id): (Option<f32>, i64) = if let Some(k) = highest_note(keys) {
                    (Some(k as f32), 1_000_000 + k as i64)
                } else if playing {
                    match melody.as_ref().and_then(|m| m.note_at(t_secs)) {
                        Some((idx, midi)) => {
                            let laps = if loop_len > 0 { self.pos / loop_len as u64 } else { 0 };
                            (Some(midi), idx as i64 + laps as i64 * 100_000)
                        }
                        None => (None, -1),
                    }
                } else {
                    (None, -1)
                };
                if id != self.note_id {
                    self.note_age_ms = 0.0;
                    self.note_id = id;
                } else {
                    self.note_age_ms += dt_ms;
                }
                let resting = target.is_none() && playing && melody.as_ref().is_some_and(|m| !m.is_empty()); // melody rest: stay silent
                let singing = target.is_some();

                // vibrato
                self.vib_phase += v.vibrato_rate.clamp(0.1, 12.0) * n as f32 / FS;
                self.vib_phase -= self.vib_phase.floor();
                let env = ((self.note_age_ms - v.vibrato_delay_ms) / 250.0).clamp(0.0, 1.0);
                let vib_cents = v.vibrato_cents * env * (self.vib_phase * std::f32::consts::TAU).sin();

                // follow the singer's octave
                let f0 = self.shifter.f0();
                if f0 > 0.0 {
                    let m = crate::dsp::util::hz_to_midi(f0);
                    self.singer_midi = if self.singer_midi.is_nan() {
                        m
                    } else {
                        self.singer_midi + (m - self.singer_midi) * 0.08
                    };
                }

                let mut ctrl = ShiftCtrl {
                    map: PitchMap::Ratio(1.0),
                    post_ratio: 1.0,
                    formant: semi_to_ratio(v.formant),
                    retune_ms: v.retune_ms,
                };
                let mut lead_hz = None;
                if let Some(note) = target {
                    let base = note + v.transpose;
                    let mut voice_note = base;
                    if v.follow_octave && !self.singer_midi.is_nan() {
                        voice_note += 12.0 * ((self.singer_midi - base) / 12.0).round();
                    }
                    ctrl.map =
                        PitchMap::Fixed(midi_to_hz(voice_note + vib_cents / 100.0).clamp(50.0, 1100.0));
                    lead_hz =
                        Some(midi_to_hz(base + vib_cents / 100.0 + 12.0 * s.vocoder.synth.octave as f32));
                    target_report = voice_note;
                }

                self.shifter.process(&self.x[..n], &mut self.wet[..n], &mut self.dry[..n], &ctrl);
                let voice_target = if resting { 0.0 } else { v.voice_level };
                let vcoef = tc_coeff(8.0, FS);
                for k in 0..n {
                    let g = self.voice_gain.step(voice_target, vcoef);
                    let y = self.wet[k] * g;
                    self.mix[0][k] = y;
                    self.mix[1][k] = y;
                }

                if v.synth_level > 0.001 {
                    self.synth_tail = 60;
                } else {
                    self.synth_tail = self.synth_tail.saturating_sub(1);
                }
                if self.synth_tail > 0 {
                    let (c0, c1) = self.car.split_at_mut(1);
                    self.synth.render(
                        0,
                        if singing { lead_hz } else { None },
                        &s.vocoder.synth,
                        0.03,
                        &mut c0[0][..n],
                        &mut c1[0][..n],
                    );
                    let (v0, v1) = self.voc.split_at_mut(1);
                    self.vocoder.process(
                        &self.dry[..n],
                        &self.car[0][..n],
                        &self.car[1][..n],
                        &mut v0[0][..n],
                        &mut v1[0][..n],
                        &s.vocoder,
                    );
                    for k in 0..n {
                        let g = self.synth_gain.step(v.synth_level, vcoef);
                        self.mix[0][k] += self.voc[0][k] * g;
                        self.mix[1][k] += self.voc[1][k] * g;
                    }
                }
            }
        }

        // ---- effects
        let (m0, m1) = self.mix.split_at_mut(1);
        self.fx[0].process_mono(&mut m0[0][..n], &s.fx);
        self.fx[1].process_mono(&mut m1[0][..n], &s.fx);
        {
            let (f0b, f1b) = self.fxo.split_at_mut(1);
            self.fx[0].process_stereo(
                &self.mix[0][..n],
                &self.mix[1][..n],
                &mut f0b[0][..n],
                &mut f1b[0][..n],
                &s.fx,
            );
        }

        // ---- backing track + master
        let out_target = db_to_lin(s.output_gain_db);
        let track_gain = s.track_level;
        let mut peak_out = 0.0f32;
        let mut clipped = false;
        for k in 0..n {
            let g = self.out_gain.step(out_target, gcoef);
            let mut l = self.fxo[0][k];
            let mut r = self.fxo[1][k];
            if track_gain > 0.0 && playing {
                if let Some(t) = track.as_ref() {
                    let idx = self.pos as usize + k;
                    let idx = if s.loop_track && !t.frames.is_empty() { idx % t.frames.len() } else { idx };
                    if let Some(f) = t.frames.get(idx) {
                        l += f[0] * track_gain;
                        r += f[1] * track_gain;
                    }
                }
            }
            l = limit(sanitize(l * g));
            r = limit(sanitize(r * g));
            clipped |= l.abs() >= 0.999 || r.abs() >= 0.999;
            peak_out = peak_out.max(l.abs()).max(r.abs());
            out_l[k] = l;
            out_r[k] = r;
        }
        if self.shared.test_tone.load(Ordering::Relaxed) {
            for k in 0..n {
                self.tone_phase += 440.0 / FS;
                if self.tone_phase >= 1.0 {
                    self.tone_phase -= 1.0;
                }
                let v = 0.25 * (self.tone_phase * std::f32::consts::TAU).sin();
                out_l[k] = v;
                out_r[k] = v;
            }
            peak_out = 0.25;
        }
        if clipped {
            self.shared.meters.clips.fetch_add(1, Ordering::Relaxed);
        }

        if playing {
            self.pos += n as u64;
        }
        self.shared.position.store(self.pos, Ordering::Relaxed);

        // ---- meters
        let m = &self.shared.meters;
        m.in_peak.fetch_max(bits(peak_in), Ordering::Relaxed);
        m.out_peak.fetch_max(bits(peak_out), Ordering::Relaxed);
        m.f0.store(bits(self.shifter.f0()), Ordering::Relaxed);
        m.target.store(bits(target_report), Ordering::Relaxed);
        let load = started.elapsed().as_secs_f32() / (n as f32 / FS);
        self.cpu += (load - self.cpu) * 0.05;
        m.cpu.store(bits(self.cpu), Ordering::Relaxed);
    }
}

/// Soft limiter: transparent below 0.8, smooth knee up to +-1.
#[inline]
fn limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.8 { x } else { x.signum() * (0.8 + 0.2 * ((a - 0.8) / 0.2).tanh()) }
}

fn fill_from_track(
    car: &mut [[f32; BLOCK]; 2],
    track: Option<&Clip>,
    pos: u64,
    playing: bool,
    looping: bool,
    n: usize,
) {
    car[0][..n].fill(0.0);
    car[1][..n].fill(0.0);
    let Some(t) = track else { return };
    if !playing || t.frames.is_empty() {
        return;
    }
    for k in 0..n {
        let idx = pos as usize + k;
        let idx = if looping { idx % t.frames.len() } else { idx };
        if let Some(f) = t.frames.get(idx) {
            car[0][k] = f[0];
            car[1][k] = f[1];
        }
    }
}

// ------------------------------------------------------------------- offline

/// Everything needed to render a voice recording through the engine.
pub struct OfflineJob {
    pub voice: Clip,
    pub settings: Settings,
    pub track: Option<Arc<Clip>>,
    pub melody: Option<Arc<Melody>>,
    pub tail_seconds: f32,
}

/// Render a whole file. `progress` receives 0..1. The output is time-aligned with the input.
pub fn render_offline(job: &OfflineJob, mut progress: impl FnMut(f32)) -> Vec<[f32; 2]> {
    let shared = Shared::new(job.settings);
    shared.track.store(job.track.clone());
    shared.melody.store(job.melody.clone());
    shared.playing.store(true, Ordering::Relaxed);
    if job.settings.mode == Mode::Ai {
        // the model chosen in the app; deterministic offline streaming
        shared.ai.set_model(crate::ai::export_model());
        shared.ai.set_offline(true);
    }
    let delay = Engine::latency_for(&job.settings, &shared);
    let mut engine = Engine::new(shared);

    let mut voice = job.voice.mono();
    let tail = (job.tail_seconds.max(0.0) * FS) as usize;
    voice.extend(std::iter::repeat_n(0.0, delay + tail));
    let total = voice.len();
    let mut out = Vec::with_capacity(total.saturating_sub(delay));
    let mut l = vec![0.0f32; BLOCK * 64];
    let mut r = vec![0.0f32; BLOCK * 64];
    let mut done = 0usize;
    for chunk in voice.chunks(BLOCK * 64) {
        let n = chunk.len();
        engine.process(chunk, &mut l[..n], &mut r[..n]);
        for k in 0..n {
            out.push([l[k], r[k]]);
        }
        done += n;
        progress(done as f32 / total as f32);
    }
    out.drain(..delay.min(out.len()));
    out
}
