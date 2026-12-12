#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]
use voxmorph::dsp::psola::{PitchMap, PitchShifter, ShiftCtrl};

mod common;
use common::*;

fn run(input: &[f32], ctrl: &ShiftCtrl) -> Vec<f32> {
    let mut s = PitchShifter::new();
    let mut out = vec![0.0; input.len()];
    let mut dry = vec![0.0; 128];
    for (ci, co) in input.chunks(128).zip(out.chunks_mut(128)) {
        let n = ci.len();
        s.process(ci, co, &mut dry[..n], ctrl);
    }
    out
}

#[test]
fn saw_octave_up_is_440() {
    let x = saw(220.0, 3.0);
    let y = run(&x, &ShiftCtrl { map: PitchMap::Ratio(2.0), ..Default::default() });
    let f = spectrum_peak(&y, 100.0, 1500.0);
    assert!((f - 440.0).abs() < 6.0, "peak at {f}");
}

#[test]
fn saw_octave_down_is_110() {
    // For strong downward shifts the 2nd harmonic dominates an FFT peak pick, so judge by the
    // periodicity (YIN) of the result instead.
    let x = saw(220.0, 3.0);
    let y = run(&x, &ShiftCtrl { map: PitchMap::Ratio(0.5), ..Default::default() });
    let f = median_f0(&y);
    assert!((f - 110.0).abs() < 4.0, "periodicity at {f}");
}

#[test]
fn voice_pitch_shift_ratios() {
    let formants = [(700.0, 8.0), (1200.0, 10.0), (2600.0, 12.0)];
    let x = voice(120.0, 3.0, &formants);
    for &semi in &[-7.0f32, -3.0, 3.0, 5.0, 8.0] {
        let r = 2f32.powf(semi / 12.0);
        let y = run(&x, &ShiftCtrl { map: PitchMap::Ratio(r), ..Default::default() });
        let f = median_f0(&y);
        let err_cents = 1200.0 * (f / (120.0 * r)).log2();
        assert!(err_cents.abs() < 40.0, "semi {semi}: got {f} Hz expected {} ({err_cents} cents)", 120.0 * r);
        assert!(y.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn fixed_pitch_robot() {
    let formants = [(700.0, 8.0), (1200.0, 10.0), (2600.0, 12.0)];
    let x = voice(140.0, 3.0, &formants);
    let y = run(&x, &ShiftCtrl { map: PitchMap::Fixed(200.0), ..Default::default() });
    let f = median_f0(&y);
    assert!((f - 200.0).abs() < 4.0, "got {f}");
}

#[test]
fn scale_snap_to_a() {
    // 235 Hz is between A#3 (233.1) and ... snap to chromatic A major mask => nearest allowed
    let formants = [(700.0, 8.0), (1200.0, 10.0)];
    let x = voice(250.0, 3.0, &formants);
    // allow only A (pitch class 9 relative to C root): mask bit 9
    let y = run(
        &x,
        &ShiftCtrl { map: PitchMap::Scale { mask: 1 << 9, root: 0, strength: 1.0 }, ..Default::default() },
    );
    let f = median_f0(&y);
    // nearest A to 250 Hz is A3=220 (3.0 st away) vs A4=440
    assert!((f - 220.0).abs() < 5.0, "got {f}");
}

#[test]
fn formant_shift_moves_spectral_peak() {
    let formants = [(1000.0, 8.0)];
    let x = voice(120.0, 3.0, &formants);
    let y0 = run(&x, &ShiftCtrl::default());
    let y1 = run(&x, &ShiftCtrl { formant: 1.4, ..Default::default() });
    let p0 = spectrum_peak(&y0, 300.0, 3000.0);
    let p1 = spectrum_peak(&y1, 300.0, 3000.0);
    assert!((p0 - 1000.0).abs() < 200.0, "baseline peak {p0}");
    assert!(p1 > p0 * 1.2, "formant did not move: {p0} -> {p1}");
}

#[test]
fn silence_and_noise_are_stable() {
    let x = vec![0.0f32; 48_000];
    let y = run(&x, &ShiftCtrl { map: PitchMap::Ratio(1.5), ..Default::default() });
    assert!(y.iter().all(|v| v.abs() < 1e-6));
    let mut seed = 1u32;
    let n: Vec<f32> = (0..48_000 * 2)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f32 / u32::MAX as f32 - 0.5) * 0.5
        })
        .collect();
    let y = run(&n, &ShiftCtrl { map: PitchMap::Ratio(1.5), formant: 0.8, ..Default::default() });
    assert!(y.iter().all(|v| v.is_finite() && v.abs() < 2.0));
}
