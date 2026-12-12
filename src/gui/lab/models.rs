//! `.vxm` models produced by a run (see `docs/vxm-format.md`).

use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;

#[derive(Clone, Debug)]
pub struct ModelEntry {
    pub path: PathBuf,
    /// Step of the `export` event that announced it, if any.
    pub step: Option<f64>,
    pub exists: bool,
    pub size: u64,
    /// Parsed `meta.json`, or why it could not be read.
    pub meta: Result<Value, String>,
}

impl ModelEntry {
    pub fn file_name(&self) -> String {
        self.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    }

    /// `meta.name`, falling back to the file name.
    pub fn title(&self) -> String {
        self.meta
            .as_ref()
            .ok()
            .and_then(|m| m.get("name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| self.file_name())
    }

    /// Short key facts from `meta.json` (sample rate, block, latency, steps).
    pub fn summary(&self) -> String {
        let Ok(m) = &self.meta else { return String::new() };
        let mut parts = Vec::new();
        let sr = m.get("sample_rate").and_then(Value::as_f64);
        if let Some(sr) = sr {
            parts.push(format!("{:.0} kHz", sr / 1000.0));
        }
        if let Some(b) = m.get("block").and_then(Value::as_u64) {
            parts.push(format!("block {b}"));
        }
        if let (Some(l), Some(sr)) = (m.get("latency_samples").and_then(Value::as_f64), sr) {
            if sr > 0.0 {
                parts.push(format!("{:.0} ms latency", l / sr * 1000.0));
            }
        }
        if let Some(s) = m.pointer("/training/steps").and_then(Value::as_u64) {
            parts.push(format!("{s} steps"));
        }
        if let Some(a) = m.get("architecture").and_then(Value::as_str) {
            parts.push(a.to_owned());
        }
        parts.join(" · ")
    }
}

/// Read `meta.json` from a `.vxm` zip.
pub fn read_meta(path: &Path) -> Result<Value, String> {
    let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| format!("not a zip: {e}"))?;
    let entry = z.by_name("meta.json").map_err(|_| "no meta.json inside".to_string())?;
    let mut s = String::new();
    entry.take(1 << 20).read_to_string(&mut s).map_err(|e| e.to_string())?;
    serde_json::from_str(&s).map_err(|e| format!("bad meta.json: {e}"))
}

/// Resolve a path from the log against the run directory.
pub fn resolve(run_dir: &Path, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() { pb } else { run_dir.join(pb) }
}

/// Models of a run: from `export` events (in order) plus any `<run>/export/*.vxm`.
pub fn collect(run_dir: &Path, exports: &[(f64, String)]) -> Vec<ModelEntry> {
    let mut paths: Vec<(PathBuf, Option<f64>)> = Vec::new();
    for (step, p) in exports {
        let pb = resolve(run_dir, p);
        if let Some(e) = paths.iter_mut().find(|(q, _)| *q == pb) {
            e.1 = Some(*step);
        } else {
            paths.push((pb, Some(*step)));
        }
    }
    if let Ok(rd) = std::fs::read_dir(run_dir.join("export")) {
        let mut found: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("vxm")))
            .collect();
        found.sort();
        for p in found {
            if !paths.iter().any(|(q, _)| same_file(q, &p)) {
                paths.push((p, None));
            }
        }
    }
    paths
        .into_iter()
        .map(|(path, step)| {
            let md = std::fs::metadata(&path).ok();
            let exists = md.as_ref().is_some_and(|m| m.is_file());
            let meta = if exists {
                read_meta(&path)
            } else {
                Err("file not found locally (remote run? sync the export folder)".into())
            };
            ModelEntry { size: md.map(|m| m.len()).unwrap_or(0), path, step, exists, meta }
        })
        .collect()
}

fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(x), Ok(y)) if x == y)
}
