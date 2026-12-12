//! Write a synthetic, live-growing training run so the Training Lab can be demoed without a GPU.
//!
//! ```text
//! cargo run --example fake_training -- [run_dir] [--steps 12000] [--speed 40] [--restart]
//! ```
//!
//! Then open `run_dir` in VoxMorph -> AI voice -> Open Training Lab -> "Open run folder...".
//! `--speed` is how many times faster than the simulated real time the lines are written.
//! `--restart` simulates a crash + resume from the last checkpoint halfway through.
//! Lines are sometimes written in two halves to exercise the Lab's partial-line handling.

use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use voxmorph::gui::lab::demo::{CKPT_EVERY, Synth};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = PathBuf::from("runs/fake_run");
    let (mut steps, mut speed, mut restart) = (12000u64, 40.0f64, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" => {
                i += 1;
                steps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(steps);
            }
            "--speed" => {
                i += 1;
                speed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(speed).max(0.01);
            }
            "--restart" => restart = true,
            other => dir = PathBuf::from(other),
        }
        i += 1;
    }
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("metrics.jsonl");
    let mut f = std::fs::File::create(&path)?;
    println!("writing {} ({steps} steps, {speed}x real time) - Ctrl+C to stop", path.display());

    let now =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    let mut g = Synth::new(steps, now, 42);
    let mut restarted = !restart;
    let mut n = 0u64;
    while !g.is_finished() {
        let t_before = g.t;
        let lines = g.next_lines();
        for l in &lines {
            n += 1;
            if n.is_multiple_of(7) {
                // split write: first half, flush, short pause, rest
                let (a, b) = l.split_at(l.len() / 2);
                f.write_all(a.as_bytes())?;
                f.flush()?;
                std::thread::sleep(Duration::from_millis(30));
                f.write_all(b.as_bytes())?;
                f.write_all(b"\n")?;
            } else {
                writeln!(f, "{l}")?;
            }
            f.flush()?;
            if l.contains("\"export\"") {
                let step = g.step;
                let p = dir.join(Synth::export_path(step));
                voxmorph::gui::lab::demo::write_fake_vxm(&p, &format!("Fake voice (step {step})"), step)?;
                println!("exported {}", p.display());
            }
        }
        if !restarted && g.step >= steps / 2 + 300 {
            // Simulate a crash and resume from the last checkpoint: steps go backwards.
            restarted = true;
            let ckpt = (g.step / CKPT_EVERY) * CKPT_EVERY;
            println!("simulated crash at step {}, resuming from {ckpt}", g.step);
            g.step = ckpt;
            g.t += 90.0;
            writeln!(
                f,
                "{{\"t\": {}, \"step\": {ckpt}, \"event\": \"start\", \"config\": {{\"steps\": {steps}}}}}",
                g.t
            )?;
        }
        let dt = (g.t - t_before) / speed;
        std::thread::sleep(Duration::from_secs_f64(dt.clamp(0.0, 5.0)));
    }
    println!("done");
    Ok(())
}
