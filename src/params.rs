//! All user-facing parameters. Plain data so it can be shared lock-free with the audio
//! thread (`ArcSwap<Settings>`) and stored as JSON presets.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Mode {
    /// Classic voice changer: pitch, formants, auto-tune, robot, effects.
    #[default]
    Voice,
    /// Your voice shapes a carrier (any track, synth or noise).
    Vocoder,
    /// Your voice is retuned to a melody (MIDI, keyboard, track) like a singing synth.
    Vocaloid,
    /// Neural voice conversion with a loaded `.vxm` model.
    Ai,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Voice, Mode::Vocoder, Mode::Vocaloid, Mode::Ai];
    pub fn label(self) -> &'static str {
        match self {
            Mode::Voice => "Voice changer",
            Mode::Vocoder => "Vocoder",
            Mode::Vocaloid => "Vocaloid",
            Mode::Ai => "AI voice",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Scale {
    #[default]
    Chromatic,
    Major,
    Minor,
    HarmonicMinor,
    PentatonicMajor,
    PentatonicMinor,
    Blues,
    Dorian,
}

impl Scale {
    pub const ALL: [Scale; 8] = [
        Scale::Chromatic,
        Scale::Major,
        Scale::Minor,
        Scale::HarmonicMinor,
        Scale::PentatonicMajor,
        Scale::PentatonicMinor,
        Scale::Blues,
        Scale::Dorian,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Scale::Chromatic => "Chromatic",
            Scale::Major => "Major",
            Scale::Minor => "Minor",
            Scale::HarmonicMinor => "Harmonic minor",
            Scale::PentatonicMajor => "Pentatonic major",
            Scale::PentatonicMinor => "Pentatonic minor",
            Scale::Blues => "Blues",
            Scale::Dorian => "Dorian",
        }
    }
    fn intervals(self) -> &'static [u8] {
        match self {
            Scale::Chromatic => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            Scale::Major => &[0, 2, 4, 5, 7, 9, 11],
            Scale::Minor => &[0, 2, 3, 5, 7, 8, 10],
            Scale::HarmonicMinor => &[0, 2, 3, 5, 7, 8, 11],
            Scale::PentatonicMajor => &[0, 2, 4, 7, 9],
            Scale::PentatonicMinor => &[0, 3, 5, 7, 10],
            Scale::Blues => &[0, 3, 5, 6, 7, 10],
            Scale::Dorian => &[0, 2, 3, 5, 7, 9, 10],
        }
    }
    /// Bit *i* set = the pitch class `root + i` is allowed.
    pub fn mask(self) -> u16 {
        self.intervals().iter().fold(0u16, |m, &i| m | (1 << i))
    }
}

pub const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

pub fn note_name(midi: i32) -> String {
    let m = midi.rem_euclid(12) as usize;
    format!("{}{}", NOTE_NAMES[m], midi.div_euclid(12) - 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Carrier {
    /// Built-in synthesiser (keys / melody / drone chord).
    #[default]
    Synth,
    /// Built-in synth automatically playing the chords detected in the loaded track,
    /// in sync with it - the voice "sings" in the song's harmony.
    TrackChords,
    /// The loaded audio track itself (any mp3 / wav / flac / ogg / m4a ...).
    Track,
    /// White noise - whispering / ghost voices.
    Noise,
}

impl Carrier {
    pub const ALL: [Carrier; 4] = [Carrier::TrackChords, Carrier::Track, Carrier::Synth, Carrier::Noise];
    pub fn label(self) -> &'static str {
        match self {
            Carrier::Synth => "Synth",
            Carrier::TrackChords => "Track chords (auto)",
            Carrier::Track => "Raw track",
            Carrier::Noise => "Noise (whisper)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Wave {
    #[default]
    Saw,
    Square,
}

impl Wave {
    pub const ALL: [Wave; 2] = [Wave::Saw, Wave::Square];
    pub fn label(self) -> &'static str {
        match self {
            Wave::Saw => "Saw",
            Wave::Square => "Square",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Chord {
    Single,
    Octave,
    Fifth,
    #[default]
    Power,
    Major,
    Minor,
    Sus4,
    Major7,
    Minor7,
}

impl Chord {
    pub const ALL: [Chord; 9] = [
        Chord::Single,
        Chord::Octave,
        Chord::Fifth,
        Chord::Power,
        Chord::Major,
        Chord::Minor,
        Chord::Sus4,
        Chord::Major7,
        Chord::Minor7,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Chord::Single => "Single note",
            Chord::Octave => "Octave",
            Chord::Fifth => "Fifth",
            Chord::Power => "Power chord",
            Chord::Major => "Major",
            Chord::Minor => "Minor",
            Chord::Sus4 => "Sus4",
            Chord::Major7 => "Major 7",
            Chord::Minor7 => "Minor 7",
        }
    }
    pub fn intervals(self) -> &'static [u8] {
        match self {
            Chord::Single => &[0],
            Chord::Octave => &[0, 12],
            Chord::Fifth => &[0, 7],
            Chord::Power => &[0, 7, 12],
            Chord::Major => &[0, 4, 7],
            Chord::Minor => &[0, 3, 7],
            Chord::Sus4 => &[0, 5, 7],
            Chord::Major7 => &[0, 4, 7, 11],
            Chord::Minor7 => &[0, 3, 7, 10],
        }
    }
}

// ---------------------------------------------------------------- sections

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GateSettings {
    pub enabled: bool,
    pub threshold_db: f32,
    pub release_ms: f32,
}
impl Default for GateSettings {
    fn default() -> Self {
        Self { enabled: false, threshold_db: -50.0, release_ms: 150.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceSettings {
    /// Pitch shift in semitones (-12..12).
    pub pitch: f32,
    /// Formant shift in semitones (-12..12). Positive = smaller head / brighter.
    pub formant: f32,
    /// Original (untouched, delay-matched) voice mixed in, 0..1.
    pub original_mix: f32,
    pub autotune: bool,
    /// Pitch class of the scale root, 0 = C.
    pub key: u8,
    pub scale: Scale,
    /// 0..1: how much the pitch is pulled to the scale.
    pub strength: f32,
    /// Retune speed in ms (0 = hard T-Pain style, larger = natural).
    pub speed_ms: f32,
    /// Monotone robot voice at `robot_hz`.
    pub robot: bool,
    pub robot_hz: f32,
}
impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            pitch: 0.0,
            formant: 0.0,
            original_mix: 0.0,
            autotune: false,
            key: 0,
            scale: Scale::Chromatic,
            strength: 1.0,
            speed_ms: 20.0,
            robot: false,
            robot_hz: 110.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SynthSettings {
    pub wave: Wave,
    /// Unison voices per note, 1..3.
    pub unison: u32,
    pub detune_cents: f32,
    /// Stereo width 0..1.
    pub width: f32,
    pub chord: Chord,
    /// Drone root (MIDI note) used when no key is held and no melody plays.
    pub root: u8,
    pub drone: bool,
    /// Octave shift applied to played / melody notes (-2..2).
    pub octave: i32,
    /// Glide (portamento) in ms for the lead voice.
    pub glide_ms: f32,
}
impl Default for SynthSettings {
    fn default() -> Self {
        Self {
            wave: Wave::Saw,
            unison: 2,
            detune_cents: 12.0,
            width: 0.6,
            chord: Chord::Power,
            root: 48,
            drone: true,
            octave: 0,
            glide_ms: 25.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VocoderSettings {
    pub carrier: Carrier,
    /// Number of analysis bands (8..48).
    pub bands: u32,
    pub freq_low: f32,
    pub freq_high: f32,
    /// Filter width scale (1.0 = adjacent bands cross at -3 dB).
    pub bandwidth: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    /// Formant shift in semitones.
    pub formant: f32,
    /// Direct high-frequency pass for consonants ("s", "t").
    pub sibilance: f32,
    /// 0..1: equalise the carrier spectrum so any track becomes intelligible.
    pub flatten: f32,
    pub level_db: f32,
    /// Original voice mixed in, 0..1.
    pub voice_mix: f32,
    pub synth: SynthSettings,
}
impl Default for VocoderSettings {
    fn default() -> Self {
        Self {
            carrier: Carrier::Synth,
            bands: 28,
            freq_low: 90.0,
            freq_high: 9000.0,
            bandwidth: 1.3,
            attack_ms: 3.0,
            release_ms: 35.0,
            formant: 0.0,
            sibilance: 0.6,
            flatten: 0.85,
            level_db: 0.0,
            voice_mix: 0.0,
            synth: SynthSettings::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VocaloidSettings {
    /// Level of your own voice retuned to the melody (PSOLA).
    pub voice_level: f32,
    /// Level of the synthetic vocoded "choir" singing the melody.
    pub synth_level: f32,
    /// Transpose melody in semitones.
    pub transpose: f32,
    /// Keep the melody in the octave you sing in (natural).
    pub follow_octave: bool,
    /// Retune smoothing in ms (0 = instant, robotic).
    pub retune_ms: f32,
    pub formant: f32,
    pub vibrato_cents: f32,
    pub vibrato_rate: f32,
    pub vibrato_delay_ms: f32,
}
impl Default for VocaloidSettings {
    fn default() -> Self {
        Self {
            voice_level: 1.0,
            synth_level: 0.0,
            transpose: 0.0,
            follow_octave: true,
            retune_ms: 0.0,
            formant: 0.0,
            vibrato_cents: 0.0,
            vibrato_rate: 5.5,
            vibrato_delay_ms: 250.0,
        }
    }
}

/// Settings of the neural (AI) voice conversion mode. The model file itself is chosen in
/// the AI tab and remembered in the app config (it is not part of presets).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiSettings {
    /// Pitch shift in semitones fed to models that accept an f0 / pitch input.
    pub pitch: f32,
    /// 0 = original voice, 1 = fully converted.
    pub mix: f32,
    /// Output level of the converted voice in dB.
    pub level_db: f32,
}
impl Default for AiSettings {
    fn default() -> Self {
        Self { pitch: 0.0, mix: 1.0, level_db: 0.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FxSettings {
    pub eq_on: bool,
    pub bass_db: f32,
    pub mid_db: f32,
    pub mid_hz: f32,
    pub treble_db: f32,

    pub drive_on: bool,
    pub drive: f32,
    pub drive_mix: f32,

    pub crush_on: bool,
    pub crush_bits: f32,
    pub crush_down: f32,

    pub ring_on: bool,
    pub ring_hz: f32,
    pub ring_mix: f32,

    pub band_on: bool,
    pub band_low: f32,
    pub band_high: f32,

    pub comp_on: bool,
    pub comp_threshold_db: f32,
    pub comp_ratio: f32,
    pub comp_makeup_db: f32,

    pub chorus_on: bool,
    pub chorus_depth: f32,
    pub chorus_rate: f32,
    pub chorus_mix: f32,

    pub echo_on: bool,
    pub echo_ms: f32,
    pub echo_feedback: f32,
    pub echo_mix: f32,

    pub reverb_on: bool,
    pub reverb_size: f32,
    pub reverb_damp: f32,
    pub reverb_mix: f32,
}
impl Default for FxSettings {
    fn default() -> Self {
        Self {
            eq_on: false,
            bass_db: 0.0,
            mid_db: 0.0,
            mid_hz: 1200.0,
            treble_db: 0.0,
            drive_on: false,
            drive: 0.3,
            drive_mix: 1.0,
            crush_on: false,
            crush_bits: 8.0,
            crush_down: 4.0,
            ring_on: false,
            ring_hz: 60.0,
            ring_mix: 0.5,
            band_on: false,
            band_low: 400.0,
            band_high: 3400.0,
            comp_on: false,
            comp_threshold_db: -20.0,
            comp_ratio: 3.0,
            comp_makeup_db: 3.0,
            chorus_on: false,
            chorus_depth: 0.5,
            chorus_rate: 0.8,
            chorus_mix: 0.4,
            echo_on: false,
            echo_ms: 280.0,
            echo_feedback: 0.35,
            echo_mix: 0.3,
            reverb_on: false,
            reverb_size: 0.6,
            reverb_damp: 0.4,
            reverb_mix: 0.25,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub mode: Mode,
    pub input_gain_db: f32,
    pub output_gain_db: f32,
    /// Level of the loaded track heard in the output (karaoke / backing).
    pub track_level: f32,
    pub loop_track: bool,
    pub gate: GateSettings,
    pub voice: VoiceSettings,
    pub vocoder: VocoderSettings,
    pub vocaloid: VocaloidSettings,
    pub ai: AiSettings,
    pub fx: FxSettings,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Voice,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            track_level: 0.0,
            loop_track: true,
            gate: GateSettings::default(),
            voice: VoiceSettings::default(),
            vocoder: VocoderSettings::default(),
            vocaloid: VocaloidSettings::default(),
            ai: AiSettings::default(),
            fx: FxSettings::default(),
        }
    }
}
