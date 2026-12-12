#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]
use std::collections::VecDeque;
use std::sync::Arc;
use voxmorph::engine::Shared;
use voxmorph::io::*;
use voxmorph::params::Settings;
use voxmorph::resample::Resampler;

struct Q<const N: usize>(VecDeque<[f32; N]>);
impl<const N: usize> FrameSource<N> for Q<N> {
    fn available(&self) -> usize {
        self.0.len()
    }
    fn pop(&mut self) -> [f32; N] {
        self.0.pop_front().unwrap_or([0.0; N])
    }
}

/// Simulate producer at `src_nominal*(1+ppm)` in 10 ms bursts and a 48k consumer in 128 blocks.
fn sim(src_nominal: f64, ppm: f64, secs: f64, target_secs: f64) -> (usize, usize, usize, f64) {
    let target = (src_nominal * target_secs) as usize;
    let mut ad = AdaptiveSource::<1>::new(src_nominal, 48000.0, target);
    let mut q = Q::<1>(VecDeque::new());
    let actual = src_nominal * (1.0 + ppm * 1e-6);
    let burst = (src_nominal / 100.0) as usize;
    let (mut produced, mut t_next) = (0usize, 0.0f64);
    let blocks = (secs * 48000.0 / 128.0) as usize;
    let (mut min, mut max, mut xr, mut sum, mut cnt) = (usize::MAX, 0usize, 0usize, 0.0, 0usize);
    let mut out = [[0.0f32; 1]; 128];
    for b in 0..blocks {
        let now = b as f64 * 128.0 / 48000.0;
        while t_next <= now {
            for _ in 0..burst {
                q.0.push_back([0.1]);
            }
            produced += burst;
            t_next = produced as f64 / actual;
        }
        match ad.read(&mut q, &mut out) {
            ReadStatus::Underrun => xr += 1,
            ReadStatus::Ok => {
                let f = q.available();
                if b > 1000 {
                    min = min.min(f);
                    max = max.max(f);
                    sum += f as f64;
                    cnt += 1;
                }
            }
            ReadStatus::Priming => {}
        }
    }
    (min, max, xr, sum / cnt as f64 / target as f64)
}

#[test]
fn drift_control_bounded_no_xruns() {
    for (rate, ppm) in
        [(44100.0, 200.0), (44100.0, -200.0), (48000.0, 200.0), (48000.0, -200.0), (44100.0, 0.0)]
    {
        let target = (rate * INPUT_TARGET_SECS) as usize;
        // 10 minutes: the dead band lets the fill wander, but it must stay bounded
        let (min, max, xr, rel) = sim(rate, ppm, 600.0, INPUT_TARGET_SECS);
        eprintln!("rate {rate} ppm {ppm}: fill {min}..{max} (target {target}) xruns {xr} mean {rel:.2}");
        assert_eq!(xr, 0, "xruns at {rate} {ppm}");
        assert!(min * 2 > target && max < target * 2 + 600, "fill {min}..{max} target {target}");
        assert!((rel - 1.0).abs() < 0.5, "mean fill {rel}");
    }
}

#[test]
fn priming_underrun_and_overrun() {
    let mut ad = AdaptiveSource::<1>::new(48000.0, 48000.0, 1000);
    let mut q = Q::<1>((0..500).map(|_| [0.5]).collect());
    let mut out = [[1.0f32; 1]; 128];
    assert_eq!(ad.read(&mut q, &mut out), ReadStatus::Priming);
    assert!(out.iter().all(|f| f[0] == 0.0));
    assert_eq!(q.available(), 500);
    q.0.extend((0..600).map(|_| [0.5]));
    assert_eq!(ad.read(&mut q, &mut out), ReadStatus::Ok);
    // drain -> underrun, re-prime
    q.0.truncate(10);
    assert_eq!(ad.read(&mut q, &mut out), ReadStatus::Underrun);
    assert!(!ad.is_primed());
    // overrun: dropped to target
    q.0.extend((0..9000).map(|_| [0.5]));
    assert_eq!(ad.read(&mut q, &mut out), ReadStatus::Ok);
    assert!(q.available() <= 1000);
}

#[test]
fn resampler_ratio_behaviour() {
    for ratio in [0.5f64, 44100.0 / 48000.0, 1.0, 1.5, 48000.0 / 44100.0] {
        let mut rs = Resampler::<1>::new();
        let mut consumed = 0usize;
        let n = 10_000;
        let mut last = 0.0;
        for _ in 0..n {
            last = rs.next(ratio, &mut || {
                consumed += 1;
                [1.0]
            })[0];
        }
        assert!((consumed as f64 - n as f64 * ratio).abs() < 3.0, "ratio {ratio}: {consumed}");
        assert!((last - 1.0).abs() < 1e-4, "DC preserved");
    }
}

#[test]
fn mono_mixing() {
    assert_eq!(mix_to_mono(&[0.2, 0.4, 0.6], 1), 0.4);
    assert!((mix_to_mono(&[0.2, 0.4, 0.6], u16::MAX) - 0.4).abs() < 1e-6);
    assert_eq!(mix_to_mono(&[0.2, 0.4], 7), 0.4); // clamped to last
    assert_eq!(mix_to_mono(&[], 0), 0.0);
    assert!((mix_to_mono_t(&[16384i16, 0], u16::MAX) - 0.25).abs() < 1e-3);
    let mut o = [9.0f32; 4];
    spread_stereo(0.3, -0.1, &mut o);
    assert_eq!(o, [0.3, -0.1, 0.0, 0.0]);
    let mut m = [0.0f32; 1];
    spread_stereo(0.4, 0.2, &mut m);
    assert!((m[0] - 0.3).abs() < 1e-6);
}

#[test]
fn sample_format_conversion() {
    let mut i = [0i16; 3];
    write_stereo_frame(1.0, -1.0, &mut i);
    assert_eq!(i[0], i16::MAX);
    assert!(i[1] <= -i16::MAX);
    assert_eq!(i[2], 0);
    let mut u = [0u16; 2];
    write_stereo_frame(0.0, 5.0, &mut u); // clamped
    assert!((u[0] as i32 - 32768).abs() <= 1);
    assert_eq!(u[1], u16::MAX);
    let mut u8s = [0u8; 3];
    write_stereo_frame(0.0, 0.0, &mut u8s);
    assert_eq!(u8s[2], 128);
    let mut f = [0.0f64; 2];
    write_stereo_frame(0.5, -0.5, &mut f);
    assert_eq!(f, [0.5, -0.5]);
}

#[test]
fn virtual_cable_detection() {
    assert!(is_virtual_cable("CABLE Input (VB-Audio Virtual Cable)"));
    assert!(is_virtual_cable("BlackHole 2ch"));
    assert!(!is_virtual_cable("Speakers (Realtek(R) Audio)"));
}

#[test]
fn listing_does_not_panic() {
    let i = list_inputs();
    let o = list_outputs();
    eprintln!("{} inputs, {} outputs", i.len(), o.len());
    assert!(i.iter().filter(|d| d.is_default).count() <= 1);
}

#[test]
#[ignore]
fn loopback_smoke() {
    let mut s = Settings::default();
    s.output_gain_db = -80.0;
    let shared = Shared::new(s);
    let run = match start(&IoConfig { input_channel: u16::MAX, ..Default::default() }, Arc::clone(&shared)) {
        Ok(r) => r,
        Err(e) => panic!("start failed: {e}"),
    };
    eprintln!("summary: {}", run.summary);
    std::thread::sleep(std::time::Duration::from_secs(2));
    let x = shared.meters.xruns.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("xruns: {x}, failed: {}", run.has_failed());
    assert!(!run.has_failed());
    assert!(x <= 5, "too many xruns: {x}");
}
