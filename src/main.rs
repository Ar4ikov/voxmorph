#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

fn main() {
    install_panic_log();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut shot: Option<String> = None;
    let mut tab = "voice".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--screenshot" if i + 1 < args.len() => {
                shot = Some(args[i + 1].clone());
                i += 1;
            }
            "--tab" if i + 1 < args.len() => {
                tab = args[i + 1].clone();
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    let result = match shot {
        Some(path) => voxmorph::gui::run_screenshot(&path, &tab),
        None => voxmorph::gui::run(),
    };
    if let Err(e) = result {
        let msg = format!(
            "VoxMorph failed to start: {e}

Try updating your graphics driver."
        );
        eprintln!("{msg}");
        rfd::MessageDialog::new()
            .set_title("VoxMorph")
            .set_description(msg)
            .set_level(rfd::MessageLevel::Error)
            .show();
        std::process::exit(1);
    }
}

/// Release builds have no console: keep a crash log next to the config so problems can be reported.
fn install_panic_log() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if let Some(dir) = voxmorph::presets::config_file().and_then(|p| p.parent().map(|d| d.to_path_buf()))
        {
            let _ = std::fs::create_dir_all(&dir);
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let thread = std::thread::current().name().unwrap_or("unnamed").to_owned();
            let entry = format!(
                "--- VoxMorph {} crash at unix time {secs}, thread {thread}\n{info}\n{}\n",
                env!("CARGO_PKG_VERSION"),
                std::backtrace::Backtrace::force_capture()
            );
            // append (keep earlier crashes), cap the file at ~256 KB
            let path = dir.join("crash.log");
            let old = std::fs::read_to_string(&path).unwrap_or_default();
            let mut cut = old.len().saturating_sub(192 * 1024);
            while !old.is_char_boundary(cut) {
                cut += 1;
            }
            let keep = &old[cut..];
            let _ = std::fs::write(&path, format!("{keep}{entry}"));
        }
        default(info);
    }));
}
