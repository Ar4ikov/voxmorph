//! Synthetic training run for demos, screenshots and tests (`examples/fake_training.rs`).
//!
//! Produces a deterministic, realistic-looking `metrics.jsonl`: warm-up + cosine learning
//! rate, decaying reconstruction losses, a noisy adversarial loss, periodic validation,
//! checkpoints and `.vxm` exports.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::json;

/// Step interval between logged training losses.
pub const LOG_EVERY: u64 = 25;
pub const VAL_EVERY: u64 = 500;
pub const CKPT_EVERY: u64 = 2000;
pub const EXPORT_EVERY: u64 = 4000;

/// Generator state: call [`Synth::next_lines`] repeatedly.
pub struct Synth {
    pub total: u64,
    pub step: u64,
    pub t: f64,
    rng: u64,
    started: bool,
    finished: bool,
}

impl Synth {
    pub fn new(total: u64, t0: f64, seed: u64) -> Self {
        Self { total, step: 0, t: t0, rng: seed | 1, started: false, finished: false }
    }

    fn noise(&mut self) -> f64 {
        // xorshift64*, mapped to roughly N(0, 1) by summing uniforms
        let mut s = 0.0;
        for _ in 0..4 {
            self.rng ^= self.rng >> 12;
            self.rng ^= self.rng << 25;
            self.rng ^= self.rng >> 27;
            let u = (self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
            s += u;
        }
        (s - 2.0) * 1.7
    }

    pub fn lr(&self, step: u64) -> f64 {
        let (peak, warm) = (3e-4, 500.0);
        let s = step as f64;
        if s < warm {
            peak * s / warm
        } else {
            let p = ((s - warm) / (self.total as f64 - warm).max(1.0)).min(1.0);
            1e-6 + (peak - 1e-6) * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())
        }
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Path (relative to the run) of the export written at `step`.
    pub fn export_path(step: u64) -> String {
        format!("export/voice_step{step}.vxm")
    }

    /// Lines for the next logging interval (empty once `done` was emitted).
    pub fn next_lines(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        if !self.started {
            self.started = true;
            out.push(
                json!({"t": self.t, "step": 0, "event": "start", "config": {
                    "steps": self.total, "batch": 16, "lr": 3e-4, "warmup": 500,
                    "dataset": "datasets/my_voice", "sample_rate": 16000, "block": 256,
                    "architecture": "llvc-like"
                }})
                .to_string(),
            );
            return out;
        }
        self.step = (self.step + LOG_EVERY).min(self.total);
        self.t += LOG_EVERY as f64 / (4.0 + 0.25 * self.noise()).max(1.0);
        let s = self.step as f64;
        let mel = 0.34 + 1.25 * (-s / 2600.0).exp() + 0.035 * self.noise();
        let adv =
            2.05 + 0.35 * (-s / 1500.0).exp() - 0.25 * (1.0 - (-s / 5000.0).exp()) + 0.12 * self.noise();
        let fm = 0.22 + 0.5 * (-s / 3500.0).exp() + 0.02 * self.noise();
        let spk = 0.12 + 0.55 * (-s / 3000.0).exp() + 0.02 * self.noise();
        let total = mel + 0.1 * adv + fm + spk;
        let epoch = self.step / 900;
        out.push(
            json!({"t": round(self.t), "step": self.step, "epoch": epoch, "lr": self.lr(self.step),
                "loss": {"total": round(total), "mel": round(mel), "adv": round(adv), "fm": round(fm), "spk": round(spk)}})
            .to_string(),
        );
        if self.step.is_multiple_of(VAL_EVERY) {
            self.t += 14.0;
            let over = ((s - 9000.0) / 60000.0).max(0.0);
            let vmel = 0.43 + 1.1 * (-s / 2900.0).exp() + over + 0.012 * self.noise();
            let cer = 0.07 + 0.38 * (-s / 3200.0).exp() + 0.006 * self.noise();
            let sim = 0.89 - 0.52 * (-s / 2500.0).exp() + 0.006 * self.noise();
            out.push(
                json!({"t": round(self.t), "step": self.step, "epoch": epoch,
                    "val": {"mel": round(vmel), "cer": round(cer), "spk_sim": round(sim)}})
                .to_string(),
            );
        }
        if self.step.is_multiple_of(CKPT_EVERY) {
            self.t += 2.0;
            out.push(
                json!({"t": round(self.t), "step": self.step, "event": "checkpoint",
                    "path": format!("ckpt/step_{}.pt", self.step)})
                .to_string(),
            );
        }
        if self.step.is_multiple_of(EXPORT_EVERY) || self.step == self.total {
            self.t += 6.0;
            out.push(
                json!({"t": round(self.t), "step": self.step, "event": "export", "path": Self::export_path(self.step)})
                    .to_string(),
            );
        }
        if self.step >= self.total {
            self.finished = true;
            out.push(json!({"t": round(self.t + 1.0), "step": self.step, "event": "done"}).to_string());
        }
        out
    }
}

fn round(v: f64) -> f64 {
    (v * 1e5).round() / 1e5
}

/// All lines of a run of `total` steps, stopped after step `upto` (inclusive).
pub fn demo_lines(total: u64, upto: u64, t0: f64) -> Vec<String> {
    let mut g = Synth::new(total, t0, 0x5EED);
    let mut out = g.next_lines();
    while !g.is_finished() && g.step < upto {
        out.extend(g.next_lines());
    }
    out
}

/// Write a fake `.vxm` (zip with `meta.json` and a placeholder `model.onnx`).
pub fn write_fake_vxm(path: &Path, name: &str, steps: u64) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let meta = json!({
        "format": "voxmorph-vc", "version": 1, "name": name,
        "description": "Synthetic demo model (not a real network)", "author": "VoxMorph demo",
        "license": "CC0-1.0", "architecture": "llvc-like", "sample_rate": 16000, "block": 256,
        "latency_samples": 416, "pitch_input": false, "states": [],
        "created": "2026-12-12T00:00:00Z", "training": {"steps": steps, "dataset_minutes": 31.5}
    });
    let f = std::fs::File::create(path)?;
    let mut z = zip::ZipWriter::new(f);
    let opts = zip::write::SimpleFileOptions::default();
    z.start_file("meta.json", opts).map_err(std::io::Error::other)?;
    z.write_all(serde_json::to_string_pretty(&meta).unwrap_or_default().as_bytes())?;
    z.start_file("model.onnx", opts).map_err(std::io::Error::other)?;
    z.finish().map_err(std::io::Error::other)?;
    Ok(())
}

/// Write a complete demo run directory (`metrics.jsonl` + exports) and return the metrics path.
pub fn write_demo_run(dir: &Path, total: u64, upto: u64, t0: f64) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let lines = demo_lines(total, upto, t0);
    let metrics = dir.join("metrics.jsonl");
    let mut f = std::fs::File::create(&metrics)?;
    for l in &lines {
        writeln!(f, "{l}")?;
    }
    let mut step = EXPORT_EVERY;
    while step <= upto.min(total) {
        write_fake_vxm(&dir.join(Synth::export_path(step)), &format!("My voice (step {step})"), step)?;
        step += EXPORT_EVERY;
    }
    Ok(metrics)
}
