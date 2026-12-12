//! Built-in voice presets and user preset storage.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::params::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    pub category: String,
    pub description: String,
    pub settings: Settings,
}

fn p(category: &str, name: &str, description: &str, f: impl FnOnce(&mut Settings)) -> Preset {
    let mut s = Settings::default();
    f(&mut s);
    Preset { name: name.into(), category: category.into(), description: description.into(), settings: s }
}

pub const CAT_VOICE: &str = "Voices";
pub const CAT_FX: &str = "Effects";
pub const CAT_TUNE: &str = "Auto-Tune";
pub const CAT_VOCODER: &str = "Vocoder";
pub const CAT_VOCALOID: &str = "Vocaloid";

pub fn builtin() -> Vec<Preset> {
    use crate::params::Carrier;
    vec![
        // ------------------------------------------------------------ voices
        p(CAT_VOICE, "Natural", "Your own voice, no processing.", |_| {}),
        p(CAT_VOICE, "Deep Man", "Lower, warmer, bigger.", |s| {
            s.voice.pitch = -4.0;
            s.voice.formant = -2.5;
            s.fx.eq_on = true;
            s.fx.bass_db = 4.0;
        }),
        p(CAT_VOICE, "Giant", "Slow and huge.", |s| {
            s.voice.pitch = -7.0;
            s.voice.formant = -6.0;
            s.fx.eq_on = true;
            s.fx.bass_db = 6.0;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.2;
        }),
        p(CAT_VOICE, "Woman", "Natural higher voice.", |s| {
            s.voice.pitch = 4.0;
            s.voice.formant = 2.5;
        }),
        p(CAT_VOICE, "Girl / Anime", "Bright and cute.", |s| {
            s.voice.pitch = 7.0;
            s.voice.formant = 4.0;
            s.fx.eq_on = true;
            s.fx.treble_db = 2.5;
        }),
        p(CAT_VOICE, "Child", "Small voice.", |s| {
            s.voice.pitch = 8.0;
            s.voice.formant = 5.0;
        }),
        p(CAT_VOICE, "Chipmunk", "Helium squeak.", |s| {
            s.voice.pitch = 12.0;
            s.voice.formant = 7.0;
        }),
        p(CAT_VOICE, "Grandpa", "Old, worn and raspy.", |s| {
            s.voice.pitch = -2.0;
            s.voice.formant = -1.0;
            s.fx.band_on = true;
            s.fx.band_low = 180.0;
            s.fx.band_high = 5200.0;
            s.fx.chorus_on = true;
            s.fx.chorus_depth = 0.25;
            s.fx.chorus_mix = 0.25;
            s.fx.chorus_rate = 3.0;
        }),
        p(CAT_VOICE, "Demon", "Dark and growling.", |s| {
            s.voice.pitch = -8.0;
            s.voice.formant = -5.0;
            s.voice.original_mix = 0.25;
            s.fx.drive_on = true;
            s.fx.drive = 0.5;
            s.fx.drive_mix = 0.7;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.25;
        }),
        p(CAT_VOICE, "Alien", "Strange and warbly.", |s| {
            s.voice.pitch = 3.0;
            s.voice.formant = 6.0;
            s.fx.ring_on = true;
            s.fx.ring_hz = 38.0;
            s.fx.ring_mix = 0.35;
            s.fx.chorus_on = true;
            s.fx.chorus_depth = 0.7;
            s.fx.chorus_rate = 2.2;
            s.fx.reverb_on = true;
        }),
        p(CAT_VOICE, "Robot", "Monotone android.", |s| {
            s.voice.robot = true;
            s.voice.robot_hz = 120.0;
            s.fx.chorus_on = true;
            s.fx.chorus_mix = 0.25;
        }),
        p(CAT_VOICE, "Dalek", "Ring-modulated exterminator.", |s| {
            s.voice.robot = true;
            s.voice.robot_hz = 95.0;
            s.fx.ring_on = true;
            s.fx.ring_hz = 28.0;
            s.fx.ring_mix = 0.9;
            s.fx.band_on = true;
            s.fx.band_low = 300.0;
            s.fx.band_high = 4200.0;
        }),
        // ------------------------------------------------------------ effects
        p(CAT_FX, "Megaphone", "Loud-hailer.", |s| {
            s.fx.band_on = true;
            s.fx.band_low = 500.0;
            s.fx.band_high = 3600.0;
            s.fx.drive_on = true;
            s.fx.drive = 0.55;
            s.fx.comp_on = true;
        }),
        p(CAT_FX, "Telephone", "Old phone line.", |s| {
            s.fx.band_on = true;
            s.fx.band_low = 380.0;
            s.fx.band_high = 3000.0;
            s.fx.crush_on = true;
            s.fx.crush_bits = 11.0;
            s.fx.crush_down = 2.0;
        }),
        p(CAT_FX, "Walkie-talkie", "Squelchy radio.", |s| {
            s.fx.band_on = true;
            s.fx.band_low = 300.0;
            s.fx.band_high = 3400.0;
            s.fx.drive_on = true;
            s.fx.drive = 0.35;
            s.fx.comp_on = true;
            s.fx.comp_ratio = 6.0;
            s.fx.crush_on = true;
            s.fx.crush_bits = 10.0;
            s.fx.crush_down = 3.0;
        }),
        p(CAT_FX, "8-bit", "Retro console.", |s| {
            s.fx.crush_on = true;
            s.fx.crush_bits = 5.0;
            s.fx.crush_down = 7.0;
        }),
        p(CAT_FX, "Cave", "Big wet space.", |s| {
            s.fx.reverb_on = true;
            s.fx.reverb_size = 0.95;
            s.fx.reverb_mix = 0.55;
            s.fx.echo_on = true;
            s.fx.echo_ms = 380.0;
            s.fx.echo_mix = 0.25;
        }),
        p(CAT_FX, "Stadium", "Echoing arena.", |s| {
            s.fx.echo_on = true;
            s.fx.echo_ms = 460.0;
            s.fx.echo_feedback = 0.5;
            s.fx.echo_mix = 0.4;
            s.fx.reverb_on = true;
            s.fx.reverb_size = 0.85;
            s.fx.reverb_mix = 0.3;
        }),
        p(CAT_FX, "Choir", "Many of you.", |s| {
            s.voice.original_mix = 0.3;
            s.fx.chorus_on = true;
            s.fx.chorus_depth = 0.85;
            s.fx.chorus_mix = 0.7;
            s.fx.reverb_on = true;
            s.fx.reverb_size = 0.8;
            s.fx.reverb_mix = 0.35;
        }),
        p(CAT_FX, "Studio Voice", "Clean broadcast polish.", |s| {
            s.gate.enabled = true;
            s.fx.eq_on = true;
            s.fx.bass_db = 2.0;
            s.fx.mid_db = 1.5;
            s.fx.mid_hz = 3000.0;
            s.fx.treble_db = 2.0;
            s.fx.comp_on = true;
            s.fx.comp_threshold_db = -22.0;
            s.fx.comp_ratio = 3.5;
        }),
        // ------------------------------------------------------------ auto-tune
        p(CAT_TUNE, "Auto-Tune Pop", "Hard T-Pain style snapping.", |s| {
            s.voice.autotune = true;
            s.voice.speed_ms = 0.0;
            s.voice.strength = 1.0;
            s.voice.scale = Scale::Major;
            s.fx.chorus_on = true;
            s.fx.chorus_mix = 0.2;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.15;
        }),
        p(CAT_TUNE, "Soft Tune", "Gentle pitch correction.", |s| {
            s.voice.autotune = true;
            s.voice.speed_ms = 70.0;
            s.voice.strength = 0.75;
            s.voice.scale = Scale::Major;
        }),
        p(CAT_TUNE, "Pentatonic Locked", "Can't sing a wrong note.", |s| {
            s.voice.autotune = true;
            s.voice.speed_ms = 10.0;
            s.voice.scale = Scale::PentatonicMinor;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.2;
        }),
        // ------------------------------------------------------------ vocoder
        p(CAT_VOCODER, "Classic Robot Vocoder", "Talking synth. Hold keys to play it.", |s| {
            s.mode = Mode::Vocoder;
            s.vocoder.carrier = Carrier::Synth;
            s.vocoder.synth.chord = Chord::Power;
            s.vocoder.synth.root = 45;
            s.vocoder.sibilance = 0.7;
        }),
        p(CAT_VOCODER, "Choir Vocoder", "Voices of a synthetic choir.", |s| {
            s.mode = Mode::Vocoder;
            s.vocoder.carrier = Carrier::Synth;
            s.vocoder.synth.chord = Chord::Major7;
            s.vocoder.synth.root = 48;
            s.vocoder.synth.unison = 3;
            s.vocoder.synth.width = 1.0;
            s.vocoder.release_ms = 60.0;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.35;
        }),
        p(CAT_VOCODER, "Pop Vocoder", "Wide minor-chord vocoder lead.", |s| {
            s.mode = Mode::Vocoder;
            s.vocoder.carrier = Carrier::Synth;
            s.vocoder.synth.chord = Chord::Minor7;
            s.vocoder.synth.root = 45;
            s.vocoder.synth.unison = 3;
            s.vocoder.synth.detune_cents = 18.0;
            s.fx.comp_on = true;
            s.fx.chorus_on = true;
            s.fx.chorus_mix = 0.3;
        }),
        p(
            CAT_VOCODER,
            "Track Vocoder",
            "Load any song: a synth plays its chords in sync and your voice sings them over the track.",
            |s| {
                s.mode = Mode::Vocoder;
                s.vocoder.carrier = Carrier::TrackChords;
                s.vocoder.synth.unison = 3;
                s.vocoder.synth.width = 0.9;
                s.vocoder.bands = 32;
                s.vocoder.sibilance = 0.8;
                s.track_level = 0.6;
            },
        ),
        p(CAT_VOCODER, "Whisper", "Ghostly whispered speech.", |s| {
            s.mode = Mode::Vocoder;
            s.vocoder.carrier = Carrier::Noise;
            s.vocoder.bands = 32;
            s.vocoder.flatten = 0.5;
            s.vocoder.sibilance = 1.0;
            s.vocoder.release_ms = 20.0;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.2;
        }),
        p(CAT_VOCODER, "Alien Vocoder", "Square-wave aliens, formants shifted up.", |s| {
            s.mode = Mode::Vocoder;
            s.vocoder.carrier = Carrier::Synth;
            s.vocoder.synth.wave = Wave::Square;
            s.vocoder.synth.chord = Chord::Fifth;
            s.vocoder.synth.root = 52;
            s.vocoder.formant = 5.0;
            s.fx.ring_on = true;
            s.fx.ring_mix = 0.25;
        }),
        // ------------------------------------------------------------ vocaloid
        p(
            CAT_VOCALOID,
            "Vocaloid - Hard Tune",
            "Your voice snapped to the melody, robotic idol style.",
            |s| {
                s.mode = Mode::Vocaloid;
                s.vocaloid.retune_ms = 0.0;
                s.vocaloid.formant = 2.0;
                s.vocaloid.vibrato_cents = 20.0;
                s.fx.reverb_on = true;
                s.fx.reverb_mix = 0.2;
            },
        ),
        p(CAT_VOCALOID, "Vocaloid - Soft", "Smoother glides between notes.", |s| {
            s.mode = Mode::Vocaloid;
            s.vocaloid.retune_ms = 45.0;
            s.vocaloid.formant = 1.0;
            s.vocaloid.vibrato_cents = 35.0;
        }),
        p(CAT_VOCALOID, "Vocaloid - Synth Singer", "Pure synthetic singer driven by your words.", |s| {
            s.mode = Mode::Vocaloid;
            s.vocaloid.voice_level = 0.0;
            s.vocaloid.synth_level = 1.1;
            s.vocaloid.vibrato_cents = 30.0;
            s.vocoder.synth.unison = 3;
            s.vocoder.synth.glide_ms = 40.0;
            s.vocoder.flatten = 0.9;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.2;
        }),
        p(CAT_VOCALOID, "Vocaloid - Duet", "Your retuned voice plus a synth double.", |s| {
            s.mode = Mode::Vocaloid;
            s.vocaloid.voice_level = 0.85;
            s.vocaloid.synth_level = 0.6;
            s.vocaloid.formant = 2.0;
            s.vocaloid.vibrato_cents = 25.0;
            s.vocoder.synth.unison = 2;
            s.fx.chorus_on = true;
            s.fx.chorus_mix = 0.25;
            s.fx.reverb_on = true;
            s.fx.reverb_mix = 0.25;
        }),
    ]
}

// ------------------------------------------------------------ user storage

pub fn user_dir() -> Option<PathBuf> {
    directories::ProjectDirs::from("com", "Ar4ikov", "VoxMorph").map(|d| d.config_dir().join("presets"))
}

pub fn config_file() -> Option<PathBuf> {
    directories::ProjectDirs::from("com", "Ar4ikov", "VoxMorph").map(|d| d.config_dir().join("config.json"))
}

fn sanitize_file_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let s = s.trim().to_owned();
    let s = if s.is_empty() { "preset".to_string() } else { s };
    // Windows file names are case-insensitive and `/` or `:` collapse to `_`: add a short hash
    // of the exact name so "A/B" vs "A_B" and "Test" vs "test" never collide.
    let hash = name.chars().fold(0xcbf29ce4u32, |h, c| (h ^ c as u32).wrapping_mul(0x0100_0193));
    format!("{s}-{:04x}", hash & 0xffff)
}

/// Write via a temporary file + rename so a crash can never leave truncated JSON behind.
fn write_atomic(path: &Path, data: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data)?;
    std::fs::rename(&tmp, path)
}

pub fn save_user_preset(preset: &Preset) -> Result<PathBuf, String> {
    let dir = user_dir().ok_or("no config directory")?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{}.json", sanitize_file_name(&preset.name)));
    let json = serde_json::to_string_pretty(preset).map_err(|e| e.to_string())?;
    write_atomic(&path, &json).map_err(|e| e.to_string())?;
    Ok(path)
}

pub fn load_user_presets() -> Vec<Preset> {
    let Some(dir) = user_dir() else { return Vec::new() };
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<Preset> = rd
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .filter_map(|t| serde_json::from_str::<Preset>(&t).ok())
        .map(|mut p| {
            p.category = "My presets".into();
            p
        })
        .collect();
    v.sort_by_key(|p| p.name.to_lowercase());
    v
}

pub fn delete_user_preset(name: &str) -> Result<(), String> {
    let dir = user_dir().ok_or("no config directory")?;
    let path = dir.join(format!("{}.json", sanitize_file_name(name)));
    std::fs::remove_file(path).map_err(|e| e.to_string())
}

pub fn export_preset(path: &Path, preset: &Preset) -> Result<(), String> {
    let json = serde_json::to_string_pretty(preset).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())
}

pub fn import_preset(path: &Path) -> Result<Preset, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| format!("not a VoxMorph preset: {e}"))
}

// ------------------------------------------------------------ app config

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub input_id: Option<String>,
    pub output_id: Option<String>,
    pub monitor_id: Option<String>,
    pub monitor_on: bool,
    pub input_channel: u16,
    pub settings: Settings,
    pub preset: String,
    pub melody_text: String,
    pub last_dir: Option<PathBuf>,
    /// Last loaded AI voice model (.vxm).
    pub ai_model: Option<PathBuf>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            input_id: None,
            output_id: None,
            monitor_id: None,
            monitor_on: false,
            input_channel: 0,
            settings: Settings::default(),
            preset: "Natural".into(),
            melody_text: "bpm=100 C4 D4 E4 G4:2 R E4 D4 C4:3".into(),
            last_dir: None,
            ai_model: None,
        }
    }
}

impl AppConfig {
    pub fn load() -> Self {
        config_file()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Some(path) = config_file() {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            if let Ok(json) = serde_json::to_string_pretty(self) {
                let _ = write_atomic(&path, &json);
            }
        }
    }
}
