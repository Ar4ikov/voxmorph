//! Wall-clock (real-time paced) tests of the AI stage. They live in their own test binary so
//! they never share the CPU with the rest of the suite (cargo runs test binaries one after
//! another), and they take a lock so they do not overlap each other either.
#![allow(clippy::field_reassign_with_default)]

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use voxmorph::ai::VcModel;
use voxmorph::engine::{Engine, Shared};
use voxmorph::params::{Mode, Settings};

static PACED: Mutex<()> = Mutex::new(());

fn gain() -> Arc<VcModel> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/gain.vxm");
    VcModel::load_with(&p, voxmorph::ai::Provider::Cpu).unwrap()
}

fn sine(f: f32, n: usize, amp: f32) -> Vec<f32> {
    (0..n).map(|i| amp * (i as f32 * f / 48_000.0 * std::f32::consts::TAU).sin()).collect()
}

fn ai_shared(model: Option<Arc<VcModel>>, tweak: impl FnOnce(&mut Settings)) -> Arc<Shared> {
    let mut s = Settings::default();
    s.mode = Mode::Ai;
    tweak(&mut s);
    let shared = Shared::new(s);
    shared.ai.set_offline(true);
    shared.ai.set_model(model);
    shared
}

/// Wall-clock tests are meaningless on shared CI runners (10-15 ms scheduler jitter on
/// Windows/macOS VMs): they run locally and are skipped when `CI` is set.
fn on_shared_ci() -> bool {
    if std::env::var_os("CI").is_some() {
        eprintln!("skipped: wall-clock timing test on a shared CI runner");
        return true;
    }
    false
}

fn paced(chunk: usize) -> (u32, usize) {
    let _only_me = PACED.lock().unwrap_or_else(|e| e.into_inner());
    let shared = ai_shared(Some(gain()), |s| {
        s.ai.pitch = 5.0;
        s.ai.mix = 0.5;
    });
    shared.ai.set_offline(false);
    let mut e = Engine::new(shared.clone());
    let x = sine(300.0, 96_000, 0.5);
    let mut y = vec![0.0f32; x.len()];
    let mut r = vec![0.0f32; x.len()];
    let t0 = Instant::now();
    let period = chunk as f64 / 48_000.0;
    for (i, c) in x.chunks(chunk).enumerate() {
        let due = t0 + std::time::Duration::from_secs_f64(period * i as f64);
        while Instant::now() < due {
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
        let o = i * chunk;
        e.process(c, &mut y[o..o + c.len()], &mut r[o..o + c.len()]);
    }
    let lat = Engine::latency_for(&shared.settings(), &shared);
    let mut s = 0.0;
    for t in 72_000..x.len() {
        s += (y[t] - x[t - lat]).powi(2);
    }
    let err = (s / 24_000.0f32).sqrt();
    assert!(
        err < 0.03,
        "{chunk}-frame callbacks: output not aligned to the reported latency {lat} (err {err})"
    );
    (shared.meters.xruns.load(Ordering::Relaxed), lat)
}

#[test]
fn realtime_mode_streams_without_dropouts() {
    if on_shared_ci() {
        return;
    }
    let (xr, lat) = paced(480);
    assert!(xr <= 1, "{xr} dropouts with 10 ms callbacks (latency {lat})");
}

#[test]
fn realtime_margin_adapts_to_big_device_buffers() {
    if on_shared_ci() {
        return;
    }
    // 2048-frame (43 ms) callbacks are bigger than the default margin: the engine reports the
    // burst size, the margin grows before the stream starts, so there are no settling dropouts
    let (xr, lat) = paced(2048);
    assert!(xr <= 1, "{xr} dropouts with 2048-frame callbacks (latency {lat})");
    assert!(lat > gain().meta.pipeline().total(true), "latency must have grown: {lat}");
}
