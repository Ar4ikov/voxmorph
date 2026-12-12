use std::f32::consts::TAU;
use voxmorph::harmony::{ChordSpan, Harmony, analyze};

const SR: f32 = 48_000.0;

fn midi_hz(m: f32) -> f32 {
    440.0 * 2f32.powf((m - 69.0) / 12.0)
}

/// Additive-harmonic triad: bass root (octave 3) + triad (octave 4),
/// each note with 6 harmonics at 1/k amplitude.
fn render(prog: &[(u8, bool)], secs_each: f32) -> Vec<f32> {
    let per = (secs_each * SR) as usize;
    let mut out = vec![0.0f32; per * prog.len()];
    for (ci, &(root, minor)) in prog.iter().enumerate() {
        let r = root as f32;
        let third = if minor { 3.0 } else { 4.0 };
        let notes = [48.0 + r, 60.0 + r, 60.0 + r + third, 60.0 + r + 7.0];
        for &n in &notes {
            let f0 = midi_hz(n);
            for k in 1..=6 {
                let f = f0 * k as f32;
                let a = 0.05 / k as f32;
                let w = TAU * f / SR;
                for (i, s) in out[ci * per..(ci + 1) * per].iter_mut().enumerate() {
                    *s += a * (w * i as f32).sin();
                }
            }
        }
    }
    out
}

fn check_progression(h: &Harmony, prog: &[(u8, bool)], secs_each: f32) {
    let names: Vec<String> = h.chords.iter().map(Harmony::chord_name).collect();
    println!("key {} chords {:?} {:?}", h.key_name(), names, h.chords);
    assert_eq!(h.chords.len(), prog.len(), "chords: {names:?}");
    for (i, (c, &(root, minor))) in h.chords.iter().zip(prog).enumerate() {
        assert_eq!((c.root, c.minor), (root, minor), "chord {i}: {names:?}");
        let start = i as f32 * secs_each;
        let end = start + secs_each;
        assert!((c.start - start).abs() <= 0.3, "chord {i} start {}", c.start);
        assert!((c.start + c.dur - end).abs() <= 0.3, "chord {i} end {}", c.start + c.dur);
    }
}

#[test]
fn major_progression() {
    // C - Am - F - G
    let prog = [(0, false), (9, true), (5, false), (7, false)];
    let h = analyze(&render(&prog, 2.0));
    println!("key {}", h.key_name());
    assert!((h.key == 0 && !h.minor) || (h.key == 9 && h.minor), "key {}", h.key_name());
    assert!((h.length - 8.0).abs() < 1e-3);
    check_progression(&h, &prog, 2.0);
    assert_eq!(h.chord_at(1.0).map(|c| Harmony::chord_name(&c)), Some("C".into()));
    assert_eq!(h.chord_at(3.0).map(|c| Harmony::chord_name(&c)), Some("Am".into()));
    assert_eq!(h.chord_at(5.0).map(|c| Harmony::chord_name(&c)), Some("F".into()));
    assert_eq!(h.chord_at(7.0).map(|c| Harmony::chord_name(&c)), Some("G".into()));
    assert_eq!(h.chord_at(-1.0), None);
    assert_eq!(h.chord_at(9.0), None);
}

#[test]
fn minor_progression() {
    // Am - Dm - E - Am
    let prog = [(9, true), (2, true), (4, false), (9, true)];
    let h = analyze(&render(&prog, 2.0));
    assert_eq!((h.key, h.minor), (9, true), "key {}", h.key_name());
    assert_eq!(h.key_name(), "A minor");
    // the trailing Am merges with nothing (E in between), so 4 spans
    check_progression(&h, &prog, 2.0);
}

#[test]
fn silence_and_empty() {
    let h = analyze(&[]);
    assert!(h.chords.is_empty());
    let h = analyze(&vec![0.0; 48_000 * 5]);
    assert!(h.chords.is_empty());
    assert!(h.chord_at(1.0).is_none());
    let h = analyze(&[0.1; 10]);
    assert!(h.chords.is_empty());
}

#[test]
fn noise_does_not_panic() {
    let mut s = 0x1234_5678u32;
    let x: Vec<f32> = (0..48_000 * 6)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 0.5
        })
        .collect();
    let h = analyze(&x);
    for w in h.chords.windows(2) {
        assert!(w[0].start + w[0].dur <= w[1].start + 1e-4);
    }
    for c in &h.chords {
        assert!(c.dur >= 0.39 && c.root < 12, "{c:?}");
    }
    // non-finite input must not panic either
    let mut y = x.clone();
    y[1000] = f32::NAN;
    y[2000] = f32::INFINITY;
    let _ = analyze(&y);
}

#[test]
fn names_and_notes() {
    let am = ChordSpan { start: 0.0, dur: 1.0, root: 9, minor: true };
    let f = ChordSpan { start: 0.0, dur: 1.0, root: 5, minor: false };
    assert_eq!(Harmony::chord_name(&am), "Am");
    assert_eq!(Harmony::chord_name(&f), "F");
    assert_eq!(Harmony::chord_notes(&am), [57, 69, 72, 76]);
    assert_eq!(Harmony::chord_notes(&f), [53, 65, 69, 72]);
    let h = Harmony { key: 9, minor: true, ..Default::default() };
    assert_eq!(h.key_name(), "A minor");
}

#[test]
fn performance_four_minutes() {
    if cfg!(debug_assertions) {
        return;
    }
    let prog = [(0, false), (9, true), (5, false), (7, false)];
    let block = render(&prog, 2.0); // 8 s
    let x: Vec<f32> = block.iter().cycle().take(48_000 * 240).copied().collect();
    let t = std::time::Instant::now();
    let h = analyze(&x);
    let el = t.elapsed().as_secs_f32();
    println!("240 s analysed in {el:.3} s, {} chords", h.chords.len());
    assert!(el < 1.5, "took {el} s");
    assert!(h.chords.len() >= 100);
}
