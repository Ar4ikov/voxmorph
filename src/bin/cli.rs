//! `voxmorph-cli` - list devices / presets and process audio files without the GUI.

use std::path::Path;
use std::sync::Arc;

use voxmorph::audio_file::{load_clip, save_wav};
use voxmorph::engine::{OfflineJob, render_offline};
use voxmorph::melody::Melody;
use voxmorph::presets::{builtin, load_user_presets};

const HELP: &str = "voxmorph-cli - VoxMorph command line

USAGE:
  voxmorph-cli devices
  voxmorph-cli presets
  voxmorph-cli render --voice <in> --out <out.wav> [--preset <name>] [--track <file>]
                      [--midi <file.mid>] [--melody \"C4 D4 E4:2\"] [--tail <seconds>]

Any audio format works for --voice and --track (wav, mp3, flac, ogg, m4a, aac, aiff).
--track is the vocoder carrier / backing track, --midi or --melody drive Vocaloid mode.";

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match run(&args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    };
    std::process::exit(code);
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("devices") => {
            println!("Inputs:");
            for d in voxmorph::io::list_inputs() {
                println!(
                    "  {}{}{}",
                    d.name,
                    if d.is_default { "  (default)" } else { "" },
                    if d.virtual_cable { "  [virtual]" } else { "" }
                );
            }
            println!("Outputs:");
            for d in voxmorph::io::list_outputs() {
                println!(
                    "  {}{}{}",
                    d.name,
                    if d.is_default { "  (default)" } else { "" },
                    if d.virtual_cable { "  [virtual cable]" } else { "" }
                );
            }
            Ok(())
        }
        Some("presets") => {
            let mut all = builtin();
            all.extend(load_user_presets());
            for p in all {
                println!("{:<14} {:<26} {}", p.category, p.name, p.description);
            }
            Ok(())
        }
        Some("render") => render(args),
        _ => {
            println!("{HELP}");
            Ok(())
        }
    }
}

fn render(args: &[String]) -> Result<(), String> {
    let voice_path = arg(args, "--voice").ok_or("--voice <file> is required")?;
    let out_path = arg(args, "--out").ok_or("--out <file.wav> is required")?;
    let mut all = builtin();
    all.extend(load_user_presets());
    let preset_name = arg(args, "--preset").unwrap_or_else(|| "Natural".into());
    let preset = all
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(&preset_name))
        .ok_or_else(|| format!("unknown preset '{preset_name}' (see `voxmorph-cli presets`)"))?;

    let voice = load_clip(Path::new(&voice_path))?;
    let track = arg(args, "--track").map(|p| load_clip(Path::new(&p))).transpose()?.map(Arc::new);
    let melody = if let Some(m) = arg(args, "--midi") {
        Some(Melody::from_midi(Path::new(&m))?)
    } else if let Some(t) = arg(args, "--melody") {
        Some(Melody::parse_text(&t)?)
    } else {
        None
    };
    let mut settings = preset.settings;
    if track.is_some() && settings.track_level == 0.0 && settings.mode != voxmorph::params::Mode::Vocoder {
        settings.track_level = 0.8;
    }
    let tail = arg(args, "--tail").and_then(|t| t.parse().ok()).unwrap_or(1.5);
    println!("Rendering '{}' with preset '{}' ({:?} mode)...", voice.name, preset.name, settings.mode);
    let job = OfflineJob { voice, settings, track, melody: melody.map(Arc::new), tail_seconds: tail };
    let mut last = -1i32;
    let out = render_offline(&job, |p| {
        let pct = (p * 100.0) as i32;
        if pct / 10 != last / 10 {
            last = pct;
            println!("  {pct}%");
        }
    });
    save_wav(Path::new(&out_path), &out, voxmorph::ENGINE_RATE)?;
    println!("Saved {} ({:.1} s)", out_path, out.len() as f32 / voxmorph::ENGINE_RATE as f32);
    Ok(())
}
