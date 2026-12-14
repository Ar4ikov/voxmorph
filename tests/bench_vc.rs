//! Ignored benchmark / reference dump for a real .vxm:
//! VXM=model.vxm WAV=source.wav OUT=out.f32 PROV=cpu|gpu cargo test --release --test bench_vc -- --ignored --nocapture
use std::time::Instant;
use voxmorph::ai::{Provider, VcModel};

#[test]
#[ignore]
fn bench_vc() {
    let vxm = std::env::var("VXM").unwrap();
    let prov = match std::env::var("PROV").as_deref() {
        Ok("gpu") => Provider::Gpu,
        _ => Provider::Cpu,
    };
    let m = VcModel::load_with(std::path::Path::new(&vxm), prov).unwrap();
    let mut r = m.runner().unwrap();
    let b = m.meta.block;
    let mut x: Vec<f32> = match std::env::var("WAV") {
        Ok(p) => {
            let mut rd = hound::WavReader::open(p).unwrap();
            assert_eq!(
                rd.spec().sample_rate as usize,
                m.meta.sample_rate as usize,
                "wav must be at model rate"
            );
            match rd.spec().sample_format {
                hound::SampleFormat::Float => rd.samples::<f32>().map(|s| s.unwrap()).collect(),
                _ => rd.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect(),
            }
        }
        Err(_) => (0..b * 500).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect(),
    };
    x.truncate(x.len() / b * b);
    let mut y = vec![0.0f32; x.len()];
    let mut times = vec![];
    for (i, o) in x.chunks(b).zip(y.chunks_mut(b)) {
        let t = Instant::now();
        r.process(i, -3.0, o).unwrap();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let skip = 20.min(times.len() / 2);
    let warm = &mut times[skip..];
    warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = warm.len();
    let mean = warm.iter().sum::<f64>() / n as f64;
    let blk = b as f64 / m.meta.sample_rate as f64 * 1e3;
    println!(
        "{} {} {}: mean {:.2} ms, p50 {:.2}, p99 {:.2}, max {:.2} per {:.0} ms block (RTF {:.2}, p99 {:.2})",
        m.provider,
        m.meta.precision,
        vxm.rsplit(['/', '\\']).next().unwrap(),
        mean,
        warm[n / 2],
        warm[n * 99 / 100],
        warm[n - 1],
        blk,
        mean / blk,
        warm[n * 99 / 100] / blk
    );
    if let Ok(out) = std::env::var("OUT") {
        let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes).unwrap();
    }
}
