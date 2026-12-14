//! AI voice runtime: `.vxm` loading / validation, streaming inference and the engine path.
//! Test models live in tests/data (regenerate with tests/data/make_vxm.py).
#![cfg(feature = "ai")]
#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use voxmorph::ai::{VcModel, read_meta};
use voxmorph::engine::{Engine, Shared};
use voxmorph::params::{Mode, Settings};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn passthrough() -> Arc<VcModel> {
    VcModel::load_with(&data("passthrough.vxm"), voxmorph::ai::Provider::Cpu).expect("load passthrough.vxm")
}

fn gain() -> Arc<VcModel> {
    VcModel::load_with(&data("gain.vxm"), voxmorph::ai::Provider::Cpu).expect("load gain.vxm")
}

/// Copy a .vxm, letting `edit` change (Some) or drop (None) each entry.
fn rewrite(src: &Path, name: &str, edit: impl Fn(&str, Vec<u8>) -> Option<Vec<u8>>) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("voxmorph-ai-tests-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dst = dir.join(name);
    let mut z = zip::ZipArchive::new(std::fs::File::open(src).unwrap()).unwrap();
    let mut w = zip::ZipWriter::new(std::fs::File::create(&dst).unwrap());
    for i in 0..z.len() {
        let mut e = z.by_index(i).unwrap();
        let entry = e.name().unwrap().to_string();
        let mut bytes = Vec::new();
        e.read_to_end(&mut bytes).unwrap();
        if let Some(b) = edit(&entry, bytes) {
            w.start_file(entry, zip::write::SimpleFileOptions::default()).unwrap();
            w.write_all(&b).unwrap();
        }
    }
    w.finish().unwrap();
    dst
}

fn edit_meta(src: &Path, name: &str, f: impl Fn(&mut serde_json::Value)) -> PathBuf {
    rewrite(src, name, |entry, b| {
        if entry != "meta.json" {
            return Some(b);
        }
        let mut v: serde_json::Value = serde_json::from_slice(&b).unwrap();
        f(&mut v);
        Some(serde_json::to_vec(&v).unwrap())
    })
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

/// Push `x` through an engine in irregular chunk sizes, return the left channel.
fn render(engine: &mut Engine, x: &[f32]) -> Vec<f32> {
    let sizes = [128usize, 37, 300, 128, 1, 500, 64];
    let mut out = vec![0.0f32; x.len()];
    let mut r = vec![0.0f32; x.len()];
    let (mut i, mut k) = (0, 0);
    while i < x.len() {
        let n = sizes[k % sizes.len()].min(x.len() - i);
        engine.process(&x[i..i + n], &mut out[i..i + n], &mut r[i..i + n]);
        i += n;
        k += 1;
    }
    if engine.shared().settings().mode == Mode::Ai {
        assert_eq!(out, r, "AI voice must be mono (identical channels)");
    }
    out
}

// ------------------------------------------------------------------- files

#[test]
fn reads_and_validates_meta() {
    let m = read_meta(&data("passthrough.vxm")).unwrap();
    assert_eq!(m.format, "voxmorph-vc");
    assert_eq!((m.sample_rate, m.block, m.latency_samples), (48_000, 256, 0));
    assert_eq!(m.states.len(), 1);
    assert_eq!(m.states[0].shape, vec![1, 4]);
    let g = read_meta(&data("gain.vxm")).unwrap();
    assert!(g.pitch_input && g.states.is_empty());
    assert_eq!((g.sample_rate, g.block), (16_000, 160));
}

#[test]
fn loads_models_on_cpu() {
    let m = passthrough();
    assert_eq!(m.provider, "CPU");
    assert_eq!(m.display_name(), "Passthrough (test)");
    assert!(m.license_text.as_deref().unwrap_or("").contains("CC0"));
}

#[test]
fn rejects_broken_models() {
    let src = data("passthrough.vxm");

    let p = edit_meta(&src, "format.vxm", |v| v["format"] = "something-else".into());
    let e = VcModel::load(&p).unwrap_err();
    assert!(e.contains("not a VoxMorph voice model"), "{e}");
    assert!(read_meta(&p).is_err());

    let p = edit_meta(&src, "version.vxm", |v| v["version"] = 7.into());
    assert!(VcModel::load(&p).unwrap_err().contains("version 7"));

    let p = edit_meta(&src, "rate.vxm", |v| v["sample_rate"] = 0.into());
    assert!(VcModel::load(&p).unwrap_err().contains("sample_rate"));

    // meta.json promises a state tensor the graph does not have
    let p = edit_meta(&src, "tensor.vxm", |v| v["states"][0]["input"] = "state_in_9".into());
    let e = VcModel::load(&p).unwrap_err();
    assert!(e.contains("no input \"state_in_9\""), "{e}");

    // wrong state shape
    let p = edit_meta(&src, "shape.vxm", |v| v["states"][0]["shape"] = serde_json::json!([1, 5]));
    let e = VcModel::load(&p).unwrap_err();
    assert!(e.contains("shape"), "{e}");

    // wrong block size
    let p = edit_meta(&src, "block.vxm", |v| v["block"] = 512.into());
    assert!(VcModel::load(&p).unwrap_err().contains("\"audio\""));

    // the graph has a pitch input meta.json does not mention
    let p = edit_meta(&data("gain.vxm"), "pitch.vxm", |v| v["pitch_input"] = false.into());
    let e = VcModel::load(&p).unwrap_err();
    assert!(e.contains("pitch_input"), "{e}");

    let p = rewrite(&src, "noonnx.vxm", |entry, b| (entry != "model.onnx").then_some(b));
    assert!(read_meta(&p).unwrap_err().contains("model.onnx is missing"));
    assert!(VcModel::load(&p).is_err());

    let p = rewrite(&src, "nometa.vxm", |entry, b| (entry != "meta.json").then_some(b));
    assert!(read_meta(&p).unwrap_err().contains("meta.json is missing"));

    let p = rewrite(&src, "garbage.vxm", |entry, b| {
        Some(if entry == "model.onnx" { b"definitely not onnx".to_vec() } else { b })
    });
    assert!(VcModel::load(&p).is_err());

    assert!(read_meta(&data("does-not-exist.vxm")).is_err());
    assert!(read_meta(&data("make_vxm.py")).unwrap_err().contains("zip"));
}

// ------------------------------------------------------------------- streaming

#[test]
fn streaming_runner_carries_state() {
    let m = passthrough();
    let mut r = m.runner().unwrap();
    r.record_states(true);
    assert_eq!(r.state(0).unwrap(), vec![0.0; 4]);
    let x = sine(300.0, 256 * 5, 0.5);
    let mut y = vec![0.0f32; 256];
    for (k, blk) in x.chunks(256).enumerate() {
        r.process(blk, 0.0, &mut y).unwrap();
        assert_eq!(y, blk, "passthrough must return its input");
        assert_eq!(r.state(0).unwrap(), vec![(k + 1) as f32; 4], "state must advance once per block");
    }
    r.reset();
    assert_eq!(r.state(0).unwrap(), vec![0.0; 4]);
    // after a reset the device-resident state really restarts from zero (both ping-pong sides)
    for k in 0..3 {
        r.process(&x[..256], 0.0, &mut y).unwrap();
        assert_eq!(r.state(0).unwrap(), vec![(k + 1) as f32; 4], "state after reset, block {k}");
    }
    assert!(r.process(&x[..100], 0.0, &mut y).is_err(), "wrong block size must be rejected");
}

#[test]
fn pitch_input_is_fed() {
    let m = gain();
    let mut r = m.runner().unwrap();
    let x = vec![0.5f32; 160];
    let mut y = vec![0.0f32; 160];
    r.process(&x, 0.0, &mut y).unwrap();
    assert!(y.iter().all(|&v| (v - 0.25).abs() < 1e-6), "gain 0.5 at pitch 0: {}", y[0]);
    r.process(&x, 5.0, &mut y).unwrap();
    assert!(y.iter().all(|&v| (v - 0.5).abs() < 1e-6), "gain 1.0 at pitch +5: {}", y[0]);
}

#[test]
fn inference_is_fast_on_cpu() {
    for m in [passthrough(), gain()] {
        let mut r = m.runner().unwrap();
        let b = m.meta.block;
        let x = sine(200.0, b, 0.3);
        let mut y = vec![0.0f32; b];
        for _ in 0..20 {
            r.process(&x, 0.0, &mut y).unwrap();
        }
        let n = 2000;
        let t0 = Instant::now();
        for _ in 0..n {
            r.process(&x, 0.0, &mut y).unwrap();
        }
        let per = t0.elapsed().as_secs_f64() / n as f64;
        let budget = m.meta.block_seconds() as f64;
        println!(
            "{}: {:.1} us per block ({:.2}% of real time)",
            m.meta.name,
            per * 1e6,
            100.0 * per / budget
        );
        assert!(per < budget * 0.5, "{}: {:.1} us per block", m.meta.name, per * 1e6);
    }
}

// ------------------------------------------------------------------- engine

#[test]
fn engine_output_is_input_delayed_by_reported_latency() {
    let shared = ai_shared(Some(passthrough()), |_| {});
    let lat = Engine::latency_for(&shared.settings(), &shared);
    assert_eq!(lat, 256, "48 kHz model: one block, no resampling");
    let mut e = Engine::new(shared.clone());
    let x = sine(220.0, 48_000, 0.5);
    let y = render(&mut e, &x);
    for t in 0..x.len() {
        let want = if t >= lat { x[t - lat] } else { 0.0 };
        assert!((y[t] - want).abs() < 1e-6, "sample {t}: {} vs {want}", y[t]);
    }
    assert_eq!(shared.meters.xruns.load(Ordering::Relaxed), 0);
    assert!(shared.ai.stats.blocks() >= 180);
    assert!(shared.ai.error().is_none());
}

#[test]
fn resampled_model_keeps_reported_latency_and_mix_is_aligned() {
    // 16 kHz model, pitch +5 => gain 1.0 (wet == input, through two resamplers)
    let shared = ai_shared(Some(gain()), |s| s.ai.pitch = 5.0);
    let lat = Engine::latency_for(&shared.settings(), &shared);
    let p = gain().meta.pipeline();
    assert_eq!(lat, p.total(false));
    let mut e = Engine::new(shared.clone());
    let x = sine(330.0, 48_000, 0.5);
    let y = render(&mut e, &x);
    assert_eq!(shared.meters.xruns.load(Ordering::Relaxed), 0, "offline mode never underruns");
    // best alignment of the wet signal must be the reported latency
    let err = |lag: usize| -> f32 {
        let mut s = 0.0;
        for t in 6000..x.len() {
            s += (y[t] - x[t - lag]).powi(2);
        }
        (s / (x.len() - 6000) as f32).sqrt()
    };
    let best = (lat - 6..=lat + 6).min_by(|&a, &b| err(a).total_cmp(&err(b))).unwrap();
    assert!(best.abs_diff(lat) <= 1, "best lag {best}, reported {lat}");
    assert!(err(lat) < 0.03, "wet error {}", err(lat));
    // no silent gaps after priming
    assert!(y[lat + 50..].chunks(480).all(|c| c.iter().any(|v| v.abs() > 0.1)));

    // mix 0 => only the dry voice, delayed by exactly the same latency
    let shared = ai_shared(Some(gain()), |s| s.ai.mix = 0.0);
    let mut e = Engine::new(shared.clone());
    let y = render(&mut e, &x);
    for t in 24_000..x.len() {
        assert!((y[t] - x[t - lat]).abs() < 1e-5, "dry sample {t}");
    }
}

#[test]
fn level_and_pitch_settings_apply() {
    let x = sine(250.0, 24_000, 0.4);
    let peak = |pitch: f32, level: f32| {
        let shared = ai_shared(Some(gain()), |s| {
            s.ai.pitch = pitch;
            s.ai.level_db = level;
        });
        let mut e = Engine::new(shared);
        let y = render(&mut e, &x);
        y[12_000..].iter().fold(0.0f32, |a, v| a.max(v.abs()))
    };
    let base = peak(0.0, 0.0); // gain 0.5
    assert!((base - 0.2).abs() < 0.01, "{base}");
    assert!((peak(5.0, 0.0) - 0.4).abs() < 0.02);
    assert!((peak(0.0, 6.0) / base - 1.995).abs() < 0.03);
}

#[test]
fn no_model_passes_voice_through() {
    let shared = ai_shared(None, |_| {});
    assert_eq!(Engine::latency_for(&shared.settings(), &shared), 0);
    let mut e = Engine::new(shared);
    let x = sine(180.0, 9_600, 0.5);
    let y = render(&mut e, &x);
    for t in 0..x.len() {
        assert!((y[t] - x[t]).abs() < 1e-6, "sample {t}");
    }
}

#[test]
fn model_latency_is_reported() {
    let p = edit_meta(&data("passthrough.vxm"), "latency.vxm", |v| v["latency_samples"] = 48.into());
    let m = VcModel::load(&p).unwrap();
    let shared = ai_shared(Some(m), |_| {});
    assert_eq!(Engine::latency_for(&shared.settings(), &shared), 256 + 48);
    // real time adds the safety margin
    shared.ai.set_offline(false);
    assert_eq!(shared.ai.latency_samples(), 256 + 48 + voxmorph::ai::RT_MARGIN);
}

#[test]
fn models_hot_swap_while_running() {
    let shared = ai_shared(Some(passthrough()), |s| s.ai.pitch = 5.0);
    let mut e = Engine::new(shared.clone());
    let x = sine(300.0, 48_000, 0.5);
    let _ = render(&mut e, &x[..12_000]);

    // swap to the 16 kHz model mid-stream
    shared.ai.set_model(Some(gain()));
    let lat = Engine::latency_for(&shared.settings(), &shared);
    let y = render(&mut e, &x[12_000..36_000]);
    // after re-priming the new model is heard, aligned to its latency
    let mut s = 0.0;
    for t in 4_000..y.len() {
        s += (y[t] - x[12_000 + t - lat]).powi(2);
    }
    assert!((s / (y.len() - 4_000) as f32).sqrt() < 0.03);
    assert!(y[..lat - 20].iter().all(|v| v.abs() < 1e-6), "re-prime must start with silence");

    // back to none: plain voice, no delay
    shared.ai.set_model(None);
    let y = render(&mut e, &x[36_000..]);
    assert!(y.iter().zip(&x[36_000..]).all(|(a, b)| (a - b).abs() < 1e-6));

    // leaving and re-entering AI mode re-primes too
    shared.ai.set_model(Some(passthrough()));
    let mut s = shared.settings();
    s.mode = Mode::Vocoder;
    shared.set_settings(s);
    let _ = render(&mut e, &x[..4_800]);
    s.mode = Mode::Ai;
    shared.set_settings(s);
    let y = render(&mut e, &x[..4_800]);
    for t in 0..y.len() {
        let want = if t >= 256 { x[t - 256] } else { 0.0 };
        assert!((y[t] - want).abs() < 1e-6, "sample {t}");
    }
    assert_eq!(shared.meters.xruns.load(Ordering::Relaxed), 0);
}

/// Simulate a live output callback of `chunk` frames at wall-clock pace (mix 0.5 so the dry
/// path's alignment is checked too). Returns (dropouts, final latency).
#[test]
fn file_export_uses_the_active_model() {
    use voxmorph::audio_file::Clip;
    use voxmorph::engine::{OfflineJob, render_offline};
    voxmorph::ai::set_active_model(Some(passthrough()));
    let x = sine(200.0, 24_000, 0.5);
    let mut s = Settings::default();
    s.mode = Mode::Ai;
    let job = OfflineJob {
        voice: Clip::from_mono("v", &x),
        settings: s,
        track: None,
        melody: None,
        tail_seconds: 0.0,
    };
    let out = render_offline(&job, |_| {});
    voxmorph::ai::set_active_model(None);
    assert_eq!(out.len(), x.len());
    for t in 0..x.len() {
        assert!((out[t][0] - x[t]).abs() < 1e-6, "export must be latency-compensated (sample {t})");
    }
}

/// Identity model at `file`'s rate through the engine: wet == input delayed by the reported
/// latency (within the cubic resamplers' accuracy), no dropouts.
fn check_identity_rate(file: &str, rate: u32) {
    let m = VcModel::load(&data(file)).unwrap();
    assert_eq!(m.meta.sample_rate, rate);
    let shared = ai_shared(Some(m.clone()), |_| {});
    let lat = Engine::latency_for(&shared.settings(), &shared);
    assert_eq!(lat, m.meta.pipeline().total(false));
    let mut e = Engine::new(shared.clone());
    let x = sine(440.0, 48_000, 0.5);
    let y = render(&mut e, &x);
    assert_eq!(shared.meters.xruns.load(Ordering::Relaxed), 0, "{file}: underrun");
    let err = |lag: usize| -> f32 {
        let mut s = 0.0;
        for t in 6000..x.len() {
            s += (y[t] - x[t - lag]).powi(2);
        }
        (s / (x.len() - 6000) as f32).sqrt()
    };
    let best = (lat - 6..=lat + 6).min_by(|&a, &b| err(a).total_cmp(&err(b))).unwrap();
    assert!(best.abs_diff(lat) <= 1, "{file}: best lag {best}, reported {lat}");
    assert!(err(best) < 0.02, "{file}: error {}", err(best));
    // the stream is continuous: no gaps (440 Hz never stays near 0 for 2 ms)
    assert!(y[lat + 50..].chunks(96).all(|c| c.iter().any(|v| v.abs() > 0.1)), "{file}: gap");
}

#[test]
fn resamples_24k_models() {
    check_identity_rate("rate24.vxm", 24_000);
}

#[test]
fn resamples_44k1_models() {
    // non-integer ratio 48000 / 44100
    check_identity_rate("rate44.vxm", 44_100);
}

#[test]
fn reports_precision_and_loads_fp16_weights() {
    let m = VcModel::load(&data("rate24.vxm")).unwrap();
    assert_eq!(m.meta.precision_label(), "fp16");
    assert_eq!(passthrough().meta.precision_label(), "fp32");
    let p = edit_meta(&data("passthrough.vxm"), "prec.vxm", |v| v["precision"] = "fp8".into());
    assert!(read_meta(&p).unwrap_err().contains("precision"));
}

#[test]
fn cpu_provider_and_gpu_fallback() {
    use voxmorph::ai::Provider;
    let m = VcModel::load_with(&data("passthrough.vxm"), Provider::Cpu).unwrap();
    assert_eq!(m.provider, "CPU");
    assert!(m.fallback.is_none());
    // GPU either starts or falls back to CPU with a reason - never fails the load
    let m = VcModel::load_with(&data("passthrough.vxm"), Provider::Gpu).unwrap();
    println!("GPU request -> {} (fallback: {:?})", m.provider, m.fallback);
    assert!(m.provider != "CPU" || m.fallback.is_some(), "CPU fallback must say why");
}

#[test]
fn finds_precision_variants() {
    let dir = std::env::temp_dir().join(format!("voxmorph-ai-variants-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for p in ["fp32", "fp16", "int8"] {
        std::fs::copy(data("passthrough.vxm"), dir.join(format!("voice.{p}.vxm"))).unwrap();
    }
    std::fs::copy(data("passthrough.vxm"), dir.join("other.vxm")).unwrap();
    let v = voxmorph::ai::precision_variants(&dir.join("voice.fp16.vxm"));
    let labels: Vec<&str> = v.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(labels, ["fp32", "fp16", "int8"]);
    assert!(voxmorph::ai::precision_variants(&dir.join("other.vxm")).is_empty());
}

/// Real-model check (not in CI): `VXM=path cargo test --release --test ai real_model -- --ignored --nocapture`
#[test]
#[ignore]
fn real_model() {
    let path = PathBuf::from(std::env::var("VXM").expect("set VXM"));
    for prov in [voxmorph::ai::Provider::Cpu, voxmorph::ai::Provider::Gpu] {
        let m = match VcModel::load_with(&path, prov) {
            Ok(m) => m,
            Err(e) => {
                println!("{prov:?}: {e}");
                continue;
            }
        };
        let mut r = m.runner().unwrap();
        let b = m.meta.block;
        let x: Vec<f32> = (0..b).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect();
        let mut y = vec![0.0f32; b];
        for _ in 0..20 {
            r.process(&x, 0.0, &mut y).unwrap();
        }
        let n = 200;
        let t0 = Instant::now();
        for _ in 0..n {
            r.process(&x, 0.0, &mut y).unwrap();
        }
        let per = t0.elapsed().as_secs_f64() / n as f64;
        println!(
            "{prov:?} ({:?}) {}: {:.2} ms per {} ms block, RTF {:.2}, finite={}",
            m.provider,
            m.meta.precision,
            per * 1e3,
            m.meta.block_seconds() * 1e3,
            per / m.meta.block_seconds() as f64,
            y.iter().all(|v| v.is_finite())
        );
        // end to end through the engine
        let shared = ai_shared(Some(m.clone()), |_| {});
        let mut e = Engine::new(shared.clone());
        let lat = Engine::latency_for(&shared.settings(), &shared);
        let input = sine(140.0, 48_000 * 2, 0.3);
        let out = render(&mut e, &input);
        let rms = (out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32).sqrt();
        println!("  engine latency {:.1} ms, out rms {rms:.3}", lat as f32 / 48.0);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}

/// Real model at wall-clock pace through the engine (not in CI):
/// `VXM=path PROV=gpu|cpu SECS=30 cargo test --release --features directml --test ai real_model_realtime -- --ignored --nocapture`
#[test]
#[ignore]
fn real_model_realtime() {
    let path = PathBuf::from(std::env::var("VXM").expect("set VXM"));
    let prov = if std::env::var("PROV").as_deref() == Ok("gpu") {
        voxmorph::ai::Provider::Gpu
    } else {
        voxmorph::ai::Provider::Cpu
    };
    let secs: usize = std::env::var("SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let m = VcModel::load_with(&path, prov).unwrap();
    let shared = ai_shared(Some(m.clone()), |_| {});
    shared.ai.set_offline(false);
    let mut e = Engine::new(shared.clone());
    let chunk = 480;
    let x = sine(150.0, 48_000 * secs, 0.3);
    let mut y = vec![0.0f32; chunk];
    let mut r = vec![0.0f32; chunk];
    let t0 = Instant::now();
    let period = chunk as f64 / 48_000.0;
    let mut late = 0;
    for (i, c) in x.chunks(chunk).enumerate() {
        let due = t0 + std::time::Duration::from_secs_f64(period * i as f64);
        let now = Instant::now();
        if now > due + std::time::Duration::from_millis(5) {
            late += 1;
        }
        while Instant::now() < due {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        let xr0 = shared.meters.xruns.load(Ordering::Relaxed);
        e.process(c, &mut y[..c.len()], &mut r[..c.len()]);
        let xr1 = shared.meters.xruns.load(Ordering::Relaxed);
        if xr1 != xr0 {
            println!(
                "  dropout at {:.2} s (callback {i}), margin now {:.1} ms, max infer so far {:.2} ms",
                i as f64 * period,
                shared.ai.margin() as f32 / 48.0,
                shared.ai.stats.max_ms()
            );
        }
    }
    let lat = Engine::latency_for(&shared.settings(), &shared);
    println!(
        "{} {}: {secs} s realtime, dropouts {}, final latency {:.1} ms, late callbacks (test loop) {late}",
        m.provider,
        m.meta.precision,
        shared.meters.xruns.load(Ordering::Relaxed),
        lat as f32 / 48.0
    );
}

#[test]
fn initial_margin_follows_measured_speed() {
    use voxmorph::ai::{MAX_MARGIN, RT_MARGIN, initial_margin};
    assert_eq!(initial_margin(0.0), RT_MARGIN, "fast models keep the minimum margin");
    assert_eq!(initial_margin(f32::NAN), RT_MARGIN);
    let m = initial_margin(10.0); // 2 * 10 + 6 = 26 ms
    assert!(m >= 26 * 48 && m.is_multiple_of(128), "{m}");
    assert_eq!(initial_margin(1000.0), MAX_MARGIN);
}
