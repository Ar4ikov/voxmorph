//! Recently opened runs, stored as `lab_recent.json` in the VoxMorph config directory.

use std::path::{Path, PathBuf};

const MAX: usize = 12;

fn file() -> Option<PathBuf> {
    directories::ProjectDirs::from("com", "Ar4ikov", "VoxMorph")
        .map(|d| d.config_dir().join("lab_recent.json"))
}

pub fn load() -> Vec<PathBuf> {
    file()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|s| serde_json::from_str::<Vec<PathBuf>>(&s).ok())
        .unwrap_or_default()
}

pub fn save(list: &[PathBuf]) {
    let Some(f) = file() else { return };
    if let Some(d) = f.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if let Ok(s) = serde_json::to_string_pretty(list) {
        let _ = std::fs::write(f, s);
    }
}

/// Move `p` to the front of `list` (deduplicated, capped).
pub fn touch(list: &mut Vec<PathBuf>, p: &Path) {
    list.retain(|q| q != p);
    list.insert(0, p.to_path_buf());
    list.truncate(MAX);
}
