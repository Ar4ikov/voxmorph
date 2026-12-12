//! Melodies: text notation, MIDI files and pitch-tracked audio.

use std::path::Path;

use crate::ENGINE_RATE;
use crate::dsp::pitch::{HOP, contour};
use crate::dsp::util::hz_to_midi;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    pub start: f32,
    pub dur: f32,
    pub midi: f32,
}

/// Monophonic note sequence, times in seconds.
#[derive(Clone, Debug, Default)]
pub struct Melody {
    pub name: String,
    pub notes: Vec<Note>,
    /// Total length in seconds (used for looping).
    pub length: f32,
}

impl Melody {
    pub fn new(name: &str, mut notes: Vec<Note>) -> Self {
        notes.retain(|n| n.start.is_finite() && n.dur.is_finite() && n.midi.is_finite() && n.dur > 0.0);
        notes.sort_by(|a, b| a.start.total_cmp(&b.start));
        let length = notes.iter().map(|n| n.start + n.dur).fold(0.0, f32::max);
        Self { name: name.to_owned(), notes, length }
    }

    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
    }

    /// Note sounding at time `t` as `(index, midi)`.
    pub fn note_at(&self, t: f32) -> Option<(usize, f32)> {
        if self.notes.is_empty() || t < 0.0 {
            return None;
        }
        let i = self.notes.partition_point(|n| n.start <= t);
        if i == 0 {
            return None;
        }
        let n = &self.notes[i - 1];
        (t < n.start + n.dur).then_some((i - 1, n.midi))
    }

    /// Parse `bpm=120 C4 D4:2 R E4 G#3:0.5`. Durations are in beats, `R`/`-` is a rest.
    pub fn parse_text(text: &str) -> Result<Melody, String> {
        let mut bpm = 100.0f32;
        let mut t = 0.0f32;
        let mut notes = Vec::new();
        for raw in text.split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == '|') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some(v) = tok.to_ascii_lowercase().strip_prefix("bpm=") {
                let b = v
                    .parse::<f32>()
                    .ok()
                    .filter(|b| b.is_finite())
                    .ok_or_else(|| format!("bad tempo '{tok}'"))?;
                bpm = b.clamp(20.0, 400.0);
                continue;
            }
            let (name, dur) = match tok.split_once(':').or_else(|| tok.split_once('/')) {
                Some((n, d)) => {
                    let beats = d
                        .parse::<f32>()
                        .ok()
                        .filter(|b| b.is_finite() && *b > 0.0)
                        .ok_or_else(|| format!("bad duration in '{tok}'"))?;
                    (n, beats.clamp(0.0625, 64.0))
                }
                None => (tok, 1.0),
            };
            let secs = dur * 60.0 / bpm;
            if name.eq_ignore_ascii_case("r") || name == "-" || name == "_" {
                t += secs;
                continue;
            }
            let midi = parse_note(name).ok_or_else(|| format!("unknown note '{name}'"))?;
            notes.push(Note { start: t, dur: secs * 0.97, midi });
            t += secs;
        }
        if notes.is_empty() {
            return Err("no notes found - example: C4 D4 E4:2 R G4".into());
        }
        let mut m = Melody::new("Typed melody", notes);
        m.length = m.length.max(t);
        Ok(m)
    }

    /// Track the pitch of an audio signal (48 kHz mono) and turn it into notes.
    pub fn from_audio(name: &str, mono: &[f32]) -> Melody {
        let c = contour(mono);
        let sec = |sample: usize| sample as f32 / ENGINE_RATE as f32;
        let hop = HOP as f32 / ENGINE_RATE as f32;
        // median-filter (5 frames) the quantised pitch
        let q: Vec<Option<i32>> =
            c.iter().map(|&(_, f)| (f > 0.0).then(|| hz_to_midi(f).round() as i32)).collect();
        let mut smooth: Vec<Option<i32>> = vec![None; q.len()];
        for i in 0..q.len() {
            let lo = i.saturating_sub(2);
            let hi = (i + 3).min(q.len());
            let mut v: Vec<i32> = q[lo..hi].iter().flatten().copied().collect();
            if q[i].is_some() && v.len() >= 3 {
                v.sort_unstable();
                smooth[i] = Some(v[v.len() / 2]);
            }
        }
        let mut notes: Vec<Note> = Vec::new();
        let mut cur: Option<(i32, usize, usize)> = None; // pitch, first frame, last frame
        let mut gap = 0usize;
        let flush = |cur: &mut Option<(i32, usize, usize)>, notes: &mut Vec<Note>| {
            if let Some((p, a, z)) = cur.take() {
                let start = sec(c[a].0);
                let end = sec(c[z].0) + hop;
                if end - start >= 0.06 {
                    notes.push(Note { start, dur: end - start, midi: p as f32 });
                }
            }
        };
        for (i, s) in smooth.iter().enumerate() {
            match (*s, cur) {
                (Some(p), Some((cp, a, _))) if p == cp => {
                    cur = Some((cp, a, i));
                    gap = 0;
                }
                (Some(p), _) => {
                    flush(&mut cur, &mut notes);
                    cur = Some((p, i, i));
                    gap = 0;
                }
                (None, Some(_)) => {
                    gap += 1;
                    if gap > 4 {
                        flush(&mut cur, &mut notes);
                    }
                }
                (None, None) => {}
            }
        }
        flush(&mut cur, &mut notes);
        let mut m = Melody::new(name, notes);
        m.length = m.length.max(mono.len() as f32 / ENGINE_RATE as f32);
        m
    }

    /// Import a Standard MIDI File. Picks the most melody-like track automatically.
    pub fn from_midi(path: &Path) -> Result<Melody, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read file: {e}"))?;
        let name =
            path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "MIDI".into());
        Self::from_midi_bytes(&name, &bytes)
    }

    pub fn from_midi_bytes(name: &str, bytes: &[u8]) -> Result<Melody, String> {
        use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
        let smf = Smf::parse(bytes).map_err(|e| format!("not a valid MIDI file: {e}"))?;
        let tpb = match smf.header.timing {
            Timing::Metrical(t) => t.as_int() as f64,
            Timing::Timecode(fps, sub) => fps.as_f32() as f64 * sub as f64,
        };
        let fixed_timecode = matches!(smf.header.timing, Timing::Timecode(..));

        // tempo map
        let mut tempos: Vec<(u64, f64)> = vec![(0, 500_000.0)];
        for track in &smf.tracks {
            let mut tick = 0u64;
            for ev in track {
                tick += ev.delta.as_int() as u64;
                if let TrackEventKind::Meta(MetaMessage::Tempo(t)) = ev.kind {
                    tempos.push((tick, t.as_int() as f64));
                }
            }
        }
        tempos.sort_by_key(|t| t.0);
        let to_secs = |tick: u64| -> f64 {
            if fixed_timecode {
                return tick as f64 / tpb;
            }
            let mut secs = 0.0;
            let mut last_tick = 0u64;
            let mut us = tempos[0].1;
            for &(tt, t) in tempos.iter().skip(1) {
                if tt >= tick {
                    break;
                }
                secs += (tt - last_tick) as f64 / tpb * us / 1e6;
                last_tick = tt;
                us = t;
            }
            secs + (tick - last_tick) as f64 / tpb * us / 1e6
        };

        let mut candidates: Vec<Vec<Note>> = Vec::new();
        for track in &smf.tracks {
            let mut tick = 0u64;
            let mut open: std::collections::HashMap<(u8, u8), u64> = Default::default();
            let mut per_channel: std::collections::HashMap<u8, Vec<Note>> = Default::default();
            for ev in track {
                tick += ev.delta.as_int() as u64;
                if let TrackEventKind::Midi { channel, message } = ev.kind {
                    let ch = channel.as_int();
                    if ch == 9 {
                        continue; // drums
                    }
                    match message {
                        MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                            open.insert((ch, key.as_int()), tick);
                        }
                        MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                            if let Some(start) = open.remove(&(ch, key.as_int())) {
                                let (s, e) = (to_secs(start), to_secs(tick));
                                if e > s {
                                    per_channel.entry(ch).or_default().push(Note {
                                        start: s as f32,
                                        dur: (e - s) as f32,
                                        midi: key.as_int() as f32,
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            candidates.extend(per_channel.into_values());
        }
        candidates.retain(|c| !c.is_empty());
        if candidates.is_empty() {
            return Err("the MIDI file has no notes".into());
        }
        // choose the most melody-like channel: many notes, mostly monophonic, fairly high
        let score = |notes: &Vec<Note>| -> f32 {
            let mut sorted = notes.clone();
            sorted.sort_by(|a, b| a.start.total_cmp(&b.start));
            let overlaps = sorted.windows(2).filter(|w| w[1].start < w[0].start + w[0].dur - 0.02).count();
            let mono = 1.0 - overlaps as f32 / sorted.len().max(1) as f32;
            let mean = sorted.iter().map(|n| n.midi).sum::<f32>() / sorted.len() as f32;
            sorted.len() as f32 * mono * mono * (0.5 + (mean / 127.0))
        };
        let best = candidates
            .into_iter()
            .max_by(|a, b| score(a).total_cmp(&score(b)))
            .ok_or("the MIDI file has no notes")?;
        Ok(Melody::new(name, monophonic(best)))
    }
}

/// Reduce to a single voice: at overlaps the higher note wins, earlier notes are cut.
fn monophonic(mut notes: Vec<Note>) -> Vec<Note> {
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(b.midi.total_cmp(&a.midi)));
    let mut out: Vec<Note> = Vec::with_capacity(notes.len());
    for n in notes {
        if let Some(last) = out.last_mut() {
            if n.start < last.start + last.dur {
                if (n.start - last.start).abs() < 0.01 {
                    continue; // same onset: keep the higher one (sorted first)
                }
                last.dur = n.start - last.start;
            }
        }
        if n.dur > 0.01 {
            out.push(n);
        }
    }
    out
}

/// "C4", "f#3", "Bb2" -> MIDI number.
pub fn parse_note(s: &str) -> Option<f32> {
    let mut chars = s.chars().peekable();
    let base = match chars.next()?.to_ascii_uppercase() {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return None,
    };
    let mut semi = base;
    while let Some(&c) = chars.peek() {
        match c {
            '#' | '+' => semi += 1,
            'b' | '-' => semi -= 1,
            _ => break,
        }
        chars.next();
    }
    let rest: String = chars.collect();
    let octave: i32 = if rest.is_empty() { 4 } else { rest.parse().ok()? };
    let midi = (octave + 1) * 12 + semi;
    (0..=127).contains(&midi).then_some(midi as f32)
}
