#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]
mod common;
use std::sync::Arc;
use std::time::Instant;

use common::*;
use voxmorph::audio_file::Clip;
use voxmorph::engine::{OfflineJob, render_offline};
use voxmorph::melody::Melody;
use voxmorph::params::*;
use voxmorph::presets::builtin;

fn track(secs: f32) -> Clip {
    // dense musical-ish material: two saws + noise
    let a = saw(196.0, secs);
    let b = saw(247.0, secs);
    let n = noise(a.len(), 0.05, 7);
    Clip::from_mono(
        "test",
        &a.iter().zip(&b).zip(&n).map(|((x, y), z)| 0.5 * (x + y) + z).collect::<Vec<_>>(),
    )
}

fn job(settings: Settings, voice: Vec<f32>) -> OfflineJob {
    OfflineJob {
        voice: Clip::from_mono("voice", &voice),
        settings,
        track: Some(Arc::new(track(3.0))),
        melody: Some(Arc::new(Melody::parse_text("bpm=120 C4 E4 G4 C5:2 R G4 E4 C4:2").unwrap())),
        tail_seconds: 0.5,
    }
}

#[test]
fn every_preset_is_finite_audible_and_never_clips() {
    let voice = default_voice(3.0);
    for preset in builtin() {
        let out = render_offline(&job(preset.settings, voice.clone()), |_| {});
        let flat: Vec<f32> = out.iter().flat_map(|f| f.iter().copied()).collect();
        assert!(flat.iter().all(|v| v.is_finite()), "{}: NaN/inf", preset.name);
        let peak = flat.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak <= 1.0, "{}: clipped, peak {peak}", preset.name);
        let level = rms(&flat);
        assert!(level > 0.004, "{}: silent output (rms {level})", preset.name);
        assert!(level < 0.7, "{}: absurdly loud (rms {level})", preset.name);
    }
}

#[test]
fn presets_run_in_realtime_with_big_margin() {
    let voice = default_voice(4.0);
    for preset in builtin() {
        let start = Instant::now();
        let _ = render_offline(&job(preset.settings, voice.clone()), |_| {});
        let took = start.elapsed().as_secs_f32();
        let realtime = 4.5;
        assert!(took < realtime * 0.30, "{} too slow: {took:.2}s for {realtime}s of audio", preset.name);
    }
}

#[test]
fn voice_mode_keeps_input_output_time_aligned() {
    // an impulse-like click must come out at the same position (latency is compensated)
    let mut v = vec![0.0f32; 48_000];
    for i in 0..40 {
        v[20_000 + i] = (1.0 - i as f32 / 40.0) * 0.5;
    }
    let s = Settings::default();
    let out = render_offline(
        &OfflineJob {
            voice: Clip::from_mono("v", &v),
            settings: s,
            track: None,
            melody: None,
            tail_seconds: 0.1,
        },
        |_| {},
    );
    let (idx, _) = out.iter().enumerate().max_by(|a, b| a.1[0].abs().total_cmp(&b.1[0].abs())).unwrap();
    assert!((idx as i64 - 20_000).abs() < 8, "click moved to {idx}");
}

#[test]
fn vocoder_follows_carrier_pitch_and_modulator_envelope() {
    // modulator: voice for 1 s, silence for 1 s, voice for 1 s
    let mut m = default_voice(3.0);
    for v in m[48_000..96_000].iter_mut() {
        *v = 0.0;
    }
    let mut s = Settings::default();
    s.mode = Mode::Vocoder;
    s.vocoder.synth.drone = true;
    s.vocoder.synth.chord = Chord::Single;
    s.vocoder.synth.unison = 1;
    s.vocoder.synth.root = 45; // A2 = 110 Hz
    let out = render_offline(
        &OfflineJob {
            voice: Clip::from_mono("m", &m),
            settings: s,
            track: None,
            melody: None,
            tail_seconds: 0.0,
        },
        |_| {},
    );
    let l: Vec<f32> = out.iter().map(|f| f[0]).collect();
    let loud = rms(&l[10_000..40_000]);
    let quiet = rms(&l[56_000..90_000]);
    assert!(loud > 0.02, "vocoder output silent: {loud}");
    assert!(quiet < loud * 0.08, "output should be silent when the voice is: {quiet} vs {loud}");
    // pitch of the output follows the carrier (110 Hz), not the voice (130 Hz)
    let seg = &l[100_000..144_000];
    let f = median_f0(&[seg, seg].concat());
    assert!((f - 110.0).abs() < 4.0, "vocoder pitch {f}");
}

#[test]
fn vocoder_with_track_carrier_is_audible_and_tracks_voice() {
    let mut m = default_voice(3.0);
    for v in m[48_000..96_000].iter_mut() {
        *v = 0.0;
    }
    let mut s = Settings::default();
    s.mode = Mode::Vocoder;
    s.vocoder.carrier = Carrier::Track;
    let out = render_offline(&job(s, m), |_| {});
    let l: Vec<f32> = out.iter().map(|f| f[0]).collect();
    let loud = rms(&l[10_000..40_000]);
    let quiet = rms(&l[56_000..90_000]);
    assert!(loud > 0.02, "track vocoder silent: {loud}");
    assert!(quiet < loud * 0.1, "gap not silent: {quiet} vs {loud}");
}

#[test]
fn vocoder_keeps_roughly_the_modulator_level() {
    let m = noise(48_000 * 2, 0.3, 3);
    let mut s = Settings::default();
    s.mode = Mode::Vocoder;
    s.vocoder.carrier = Carrier::Noise;
    s.vocoder.sibilance = 0.0;
    let out = render_offline(
        &OfflineJob {
            voice: Clip::from_mono("m", &m),
            settings: s,
            track: None,
            melody: None,
            tail_seconds: 0.0,
        },
        |_| {},
    );
    let l: Vec<f32> = out.iter().map(|f| f[0]).collect();
    let ratio = rms(&l[30_000..]) / rms(&m[30_000..]);
    assert!(ratio > 0.25 && ratio < 4.0, "level ratio {ratio}");
}

#[test]
fn vocaloid_retunes_to_the_melody_note() {
    // singer at ~200 Hz, melody holds A3 (220 Hz) for the whole clip
    let v = voice(200.0, 3.0, &[(700.0, 8.0), (1200.0, 10.0), (2600.0, 12.0)]);
    let mut s = Settings::default();
    s.mode = Mode::Vocaloid;
    s.vocaloid.retune_ms = 0.0;
    let melody = Melody::parse_text("bpm=60 A3:4").unwrap();
    let out = render_offline(
        &OfflineJob {
            voice: Clip::from_mono("v", &v),
            settings: s,
            track: None,
            melody: Some(Arc::new(melody)),
            tail_seconds: 0.0,
        },
        |_| {},
    );
    let l: Vec<f32> = out.iter().map(|f| f[0]).collect();
    let f = median_f0(&l);
    assert!((f - 220.0).abs() < 5.0, "vocaloid pitch {f}");
}

#[test]
fn vocaloid_follow_octave_off_goes_to_the_exact_octave() {
    let v = voice(140.0, 3.0, &[(700.0, 8.0), (1200.0, 10.0)]);
    let mut s = Settings::default();
    s.mode = Mode::Vocaloid;
    s.vocaloid.follow_octave = false;
    s.vocaloid.retune_ms = 0.0;
    let melody = Melody::parse_text("bpm=60 A4:4").unwrap();
    let out = render_offline(
        &OfflineJob {
            voice: Clip::from_mono("v", &v),
            settings: s,
            track: None,
            melody: Some(Arc::new(melody)),
            tail_seconds: 0.0,
        },
        |_| {},
    );
    let l: Vec<f32> = out.iter().map(|f| f[0]).collect();
    let f = median_f0(&l);
    assert!((f - 440.0).abs() < 8.0, "vocaloid pitch {f}");
}

#[test]
fn vocaloid_synth_singer_sings_the_melody_pitch() {
    let v = default_voice(3.0);
    let mut s = Settings::default();
    s.mode = Mode::Vocaloid;
    s.vocaloid.voice_level = 0.0;
    s.vocaloid.synth_level = 1.0;
    s.vocoder.synth.unison = 1;
    let melody = Melody::parse_text("bpm=60 A3:4").unwrap();
    let out = render_offline(
        &OfflineJob {
            voice: Clip::from_mono("v", &v),
            settings: s,
            track: None,
            melody: Some(Arc::new(melody)),
            tail_seconds: 0.0,
        },
        |_| {},
    );
    let l: Vec<f32> = out.iter().map(|f| f[0]).collect();
    assert!(rms(&l[20_000..]) > 0.02, "synth singer silent");
    let f = median_f0(&l);
    assert!((f - 220.0).abs() < 5.0, "synth singer pitch {f}");
}

#[test]
fn live_keys_drive_the_vocoder_synth() {
    use std::sync::atomic::Ordering;
    use voxmorph::engine::{Engine, Shared};
    let mut s = Settings::default();
    s.mode = Mode::Vocoder;
    s.vocoder.synth.drone = false;
    s.vocoder.sibilance = 0.0;
    s.vocoder.synth.chord = Chord::Single;
    s.vocoder.synth.unison = 1;
    let shared = Shared::new(s);
    let mut e = Engine::new(shared.clone());
    let v = default_voice(2.0);
    let mut l = vec![0.0; v.len()];
    let mut r = vec![0.0; v.len()];
    // no key: silent
    e.process(&v[..48_000], &mut l[..48_000], &mut r[..48_000]);
    assert!(rms(&l[10_000..48_000]) < 0.002, "should be silent without keys");
    shared.set_key(57, true); // A3 = 220 Hz
    assert_eq!(shared.held_notes().count_ones(), 1);
    e.process(&v[48_000..], &mut l[48_000..], &mut r[48_000..]);
    let f = median_f0(&l[48_000..]);
    assert!((f - 220.0).abs() < 4.0, "key pitch {f}");
    shared.set_key(57, false);
    assert_eq!(shared.held_notes(), 0);
    let _ = shared.playing.load(Ordering::Relaxed);
}

#[test]
fn melody_text_and_audio_extraction() {
    let m = Melody::parse_text("bpm=120 C4 D4:2 R E4 F#3:0.5 Bb2").unwrap();
    let midis: Vec<f32> = m.notes.iter().map(|n| n.midi).collect();
    assert_eq!(midis, vec![60.0, 62.0, 64.0, 54.0, 46.0]);
    assert!((m.notes[1].start - 0.5).abs() < 1e-4);
    assert_eq!(m.note_at(0.1).map(|n| n.1), Some(60.0));
    assert_eq!(m.note_at(1.6), None); // inside the rest
    assert!(Melody::parse_text("C4 H9").is_err());
    assert!(Melody::parse_text("").is_err());

    // pitch-track a signal made of A3 then E4
    let mut sig = saw(220.0, 1.0);
    sig.extend(saw(329.63, 1.0));
    let extracted = Melody::from_audio("x", &sig);
    let midis: Vec<f32> = extracted.notes.iter().map(|n| n.midi).collect();
    assert!(midis.contains(&57.0) && midis.contains(&64.0), "extracted {midis:?}");
}

#[test]
fn midi_import_roundtrip() {
    use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};
    let ticks = 480u16;
    let mut melody_track =
        vec![TrackEvent { delta: 0.into(), kind: TrackEventKind::Meta(MetaMessage::Tempo(500_000.into())) }];
    for (key, _) in [(60u8, 0), (62, 1), (64, 2)] {
        melody_track.push(TrackEvent {
            delta: 0.into(),
            kind: TrackEventKind::Midi {
                channel: 0.into(),
                message: MidiMessage::NoteOn { key: key.into(), vel: 90.into() },
            },
        });
        melody_track.push(TrackEvent {
            delta: (ticks as u32).into(),
            kind: TrackEventKind::Midi {
                channel: 0.into(),
                message: MidiMessage::NoteOff { key: key.into(), vel: 0.into() },
            },
        });
    }
    melody_track.push(TrackEvent { delta: 0.into(), kind: TrackEventKind::Meta(MetaMessage::EndOfTrack) });
    let smf = Smf {
        header: Header::new(Format::SingleTrack, Timing::Metrical(ticks.into())),
        tracks: vec![melody_track],
    };
    let mut bytes = Vec::new();
    smf.write_std(&mut bytes).unwrap();
    let m = Melody::from_midi_bytes("t", &bytes).unwrap();
    assert_eq!(m.notes.len(), 3);
    assert!((m.notes[1].start - 0.5).abs() < 1e-3, "tempo map: {:?}", m.notes);
    assert_eq!(m.notes[2].midi, 64.0);
    assert!(Melody::from_midi_bytes("t", b"garbage").is_err());
}

#[test]
fn settings_json_is_forward_compatible() {
    let s = Settings::default();
    let json = serde_json::to_string(&s).unwrap();
    let back: Settings = serde_json::from_str(&json).unwrap();
    assert_eq!(s, back);
    // unknown / missing fields must not break loading old presets
    let partial: Settings =
        serde_json::from_str(r#"{"mode":"Vocoder","voice":{"pitch":3.0},"future_field":1}"#).unwrap();
    assert_eq!(partial.mode, Mode::Vocoder);
    assert_eq!(partial.voice.pitch, 3.0);
    assert_eq!(partial.fx, FxSettings::default());
}

#[test]
fn wav_roundtrip_and_resample() {
    use voxmorph::audio_file::{load_clip, resample, save_wav};
    let dir = std::env::temp_dir().join("voxmorph_test_wav");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.wav");
    let sine: Vec<[f32; 2]> = (0..44_100)
        .map(|i| {
            let v = 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44_100.0).sin();
            [v, -v]
        })
        .collect();
    save_wav(&path, &sine, 44_100).unwrap();
    let clip = load_clip(&path).unwrap();
    // 44.1k -> 48k : one second stays one second
    assert!((clip.frames.len() as i64 - 48_000).abs() < 4, "len {}", clip.frames.len());
    let mono = clip.mono();
    assert!(rms(&mono) < 0.01, "L and -R should cancel in the mono mix");
    let l: Vec<f32> = clip.frames.iter().map(|f| f[0]).collect();
    let f = spectrum_peak(&l, 100.0, 5000.0);
    assert!((f - 1000.0).abs() < 3.0, "resampled tone at {f}");
    assert!((rms(&l[2000..40_000]) - 0.5 / 2f32.sqrt()).abs() < 0.01);
    let r = resample(&sine, 44_100, 22_050);
    assert!((r.len() as i64 - 22_050).abs() < 3);
    assert!(load_clip(&dir.join("missing.wav")).is_err());
    std::fs::write(dir.join("bad.mp3"), b"not audio at all").unwrap();
    assert!(load_clip(&dir.join("bad.mp3")).is_err());
}
