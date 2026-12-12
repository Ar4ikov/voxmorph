//! Audio file decoding (mp3 / wav / flac / ogg / m4a / aac / aiff ...), resampling and
//! WAV writing.

use std::path::Path;

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::formats::TrackType;
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::ENGINE_RATE;

/// Decoded stereo audio at the engine sample rate.
#[derive(Clone, Debug, Default)]
pub struct Clip {
    pub name: String,
    pub frames: Vec<[f32; 2]>,
}

impl Clip {
    pub fn seconds(&self) -> f32 {
        self.frames.len() as f32 / ENGINE_RATE as f32
    }

    pub fn mono(&self) -> Vec<f32> {
        self.frames.iter().map(|f| 0.5 * (f[0] + f[1])).collect()
    }

    pub fn from_mono(name: &str, samples: &[f32]) -> Self {
        Self { name: name.to_owned(), frames: samples.iter().map(|&s| [s, s]).collect() }
    }

    /// Downsampled min/max envelope for drawing a waveform.
    pub fn peaks(&self, bins: usize) -> Vec<f32> {
        if self.frames.is_empty() || bins == 0 {
            return Vec::new();
        }
        let per = (self.frames.len() as f32 / bins as f32).max(1.0);
        (0..bins)
            .map(|b| {
                let a = (b as f32 * per) as usize;
                let z = (((b + 1) as f32 * per) as usize).min(self.frames.len());
                self.frames[a.min(z)..z].iter().fold(0.0f32, |m, f| m.max(f[0].abs()).max(f[1].abs()))
            })
            .collect()
    }
}

/// Refuse absurdly long inputs instead of exhausting memory (about 40 min at 48 kHz).
const MAX_FRAMES: usize = 48_000 * 60 * 40;

/// Decode any supported file to a [`Clip`] at the engine rate.
pub fn load_clip(path: &Path) -> Result<Clip, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("cannot open file: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("unsupported or damaged file: {e}"))?;
    let track = format.default_track(TrackType::Audio).ok_or("the file has no audio track")?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|c| c.audio())
        .ok_or("the file has no audio codec parameters")?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| format!("unsupported codec: {e}"))?;

    let mut rate = params.sample_rate.unwrap_or(0);
    let mut frames: Vec<[f32; 2]> = Vec::new();
    let mut tmp: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::ResetRequired) => break,
            Err(SymError::IoError(_)) => break,
            Err(e) => {
                if frames.is_empty() {
                    return Err(format!("decode error: {e}"));
                }
                break;
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        if frames.len() > MAX_FRAMES {
            return Err("the file is too long (limit about 40 minutes)".into());
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = decoded.spec();
                rate = spec.rate();
                let ch = spec.channels().count().max(1);
                tmp.clear();
                decoded.copy_to_vec_interleaved::<f32>(&mut tmp);
                if ch == 1 {
                    frames.extend(tmp.iter().map(|&s| [s, s]));
                } else {
                    frames.extend(tmp.chunks_exact(ch).map(|c| {
                        if ch == 2 {
                            [c[0], c[1]]
                        } else {
                            // fold surround down: front L/R plus a bit of the rest
                            let rest: f32 = c[2..].iter().sum::<f32>() / (ch - 2) as f32 * 0.5;
                            [c[0] + rest, c[1] + rest]
                        }
                    }));
                }
            }
            Err(SymError::DecodeError(_)) | Err(SymError::IoError(_)) => continue,
            Err(e) => {
                if frames.is_empty() {
                    return Err(format!("decode error: {e}"));
                }
                break;
            }
        }
    }
    if frames.is_empty() {
        return Err("the file contains no decodable audio".into());
    }
    if !(8_000..=384_000).contains(&rate) {
        return Err("unknown sample rate".into());
    }
    let frames = if rate == ENGINE_RATE { frames } else { resample(&frames, rate, ENGINE_RATE) };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "track".into());
    Ok(Clip { name, frames })
}

/// High quality windowed-sinc resampler (offline use).
pub fn resample(input: &[[f32; 2]], from: u32, to: u32) -> Vec<[f32; 2]> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    const HALF: isize = 16;
    let ratio = from as f64 / to as f64;
    let cutoff = (to as f64 / from as f64).min(1.0);
    let out_len = (input.len() as f64 / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    let n = input.len() as isize;
    for j in 0..out_len {
        let center = j as f64 * ratio;
        let ci = center.floor() as isize;
        let mut acc = [0.0f64; 2];
        let mut wsum = 0.0f64;
        for k in (ci - HALF + 1)..=(ci + HALF) {
            let d = k as f64 - center;
            let x = d * cutoff;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            let wpos = d / HALF as f64;
            if wpos.abs() >= 1.0 {
                continue;
            }
            // Blackman window
            let w = 0.42
                + 0.5 * (std::f64::consts::PI * wpos).cos()
                + 0.08 * (2.0 * std::f64::consts::PI * wpos).cos();
            let c = sinc * w * cutoff;
            wsum += c;
            if k >= 0 && k < n {
                acc[0] += input[k as usize][0] as f64 * c;
                acc[1] += input[k as usize][1] as f64 * c;
            }
        }
        let norm = if wsum.abs() > 1e-9 { 1.0 / wsum } else { 1.0 };
        out.push([(acc[0] * norm) as f32, (acc[1] * norm) as f32]);
    }
    out
}

/// Write stereo 16-bit PCM WAV.
pub fn save_wav(path: &Path, frames: &[[f32; 2]], rate: u32) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| format!("cannot create file: {e}"))?;
    for f in frames {
        for s in f {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            w.write_sample(v).map_err(|e| format!("write error: {e}"))?;
        }
    }
    w.finalize().map_err(|e| format!("write error: {e}"))
}
