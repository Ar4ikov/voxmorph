//! Real-hardware diagnostic: VoxMorph -> "CABLE Input", record "CABLE Output", analyse
//! the steadiness of a 440 Hz test tone. Run: cargo test --release --test cable_diag -- --ignored --nocapture
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use voxmorph::engine::Shared;
use voxmorph::io::{IoConfig, list_outputs, start};
use voxmorph::params::Settings;

#[test]
#[ignore]
fn cable_tone_is_steady() {
    let secs: u64 = std::env::var("DIAG_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let want = std::env::var("DIAG_OUT").unwrap_or_else(|_| "cable input".into());
    let out = list_outputs()
        .into_iter()
        .find(|d| d.name.to_lowercase().contains(&want))
        .expect("no CABLE Input device");
    println!("output: {}", out.name);
    let host = cpal::default_host();
    let rec_dev = host
        .input_devices()
        .unwrap()
        .find(|d| d.description().map(|x| x.name().to_lowercase().contains("cable output")).unwrap_or(false))
        .expect("no CABLE Output");
    let rc = rec_dev.default_input_config().unwrap();
    println!("record: {:?}", rc);
    let ch = rc.channels() as usize;
    let rate = rc.sample_rate();
    let buf = Arc::new(Mutex::new(Vec::<f32>::new()));
    let b2 = buf.clone();
    let stream = match rc.sample_format() {
        cpal::SampleFormat::F32 => rec_dev
            .build_input_stream(
                rc.config(),
                move |d: &[f32], _| {
                    let mut b = b2.lock().unwrap();
                    b.extend(d.chunks_exact(ch).map(|f| f[0]));
                },
                |e| eprintln!("rec err {e}"),
                None,
            )
            .unwrap(),
        f => panic!("format {f:?}"),
    };
    let shared = Shared::new(Settings::default());
    shared.test_tone.store(true, Ordering::Relaxed);
    let run = match start(&IoConfig { output_id: Some(out.id.clone()), ..Default::default() }, shared.clone())
    {
        Ok(r) => r,
        Err(e) => panic!("start failed: {e}"),
    };
    println!("{}", run.summary);
    stream.play().unwrap();
    std::thread::sleep(std::time::Duration::from_secs(secs));
    drop(stream);
    let x = buf.lock().unwrap().clone();
    drop(run);
    println!("recorded {} samples at {rate}, xruns {}", x.len(), shared.meters.xruns.load(Ordering::Relaxed));
    // skip first second, analyse 20 ms windows
    let w = rate as usize / 50;
    let mut rms = Vec::new();
    let mut freq = Vec::new();
    for seg in x[rate as usize..].chunks_exact(w) {
        rms.push((seg.iter().map(|v| v * v).sum::<f32>() / w as f32).sqrt());
        let zc = seg.windows(2).filter(|p| p[0] < 0.0 && p[1] >= 0.0).count();
        freq.push(zc as f32 * 50.0);
    }
    let mean = rms.iter().sum::<f32>() / rms.len() as f32;
    let min = rms.iter().cloned().fold(f32::MAX, f32::min);
    let max = rms.iter().cloned().fold(0.0, f32::max);
    let dips = rms.iter().filter(|r| **r < mean * 0.7).count();
    println!("rms mean {mean:.4} min {min:.4} max {max:.4} dips(<70%) {dips} of {}", rms.len());
    let fmin = freq.iter().cloned().fold(f32::MAX, f32::min);
    let fmax = freq.iter().cloned().fold(0.0, f32::max);
    println!("freq per 20ms: min {fmin} max {fmax}");
    // print a coarse envelope (1 value per second)
    let per = 50;
    let env: Vec<String> =
        rms.chunks(per).map(|c| format!("{:.3}", c.iter().sum::<f32>() / c.len() as f32)).collect();
    println!("envelope/s: {}", env.join(" "));
    let mins: Vec<String> =
        rms.chunks(per).map(|c| format!("{:.3}", c.iter().cloned().fold(f32::MAX, f32::min))).collect();
    println!("min/s:      {}", mins.join(" "));
}
