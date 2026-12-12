//! Neural (AI) voice conversion: `.vxm` models (see `docs/vxm-format.md`) run with ONNX
//! Runtime on a worker thread, never inside the audio callback.
//!
//! STUB - the real implementation replaces this file. Public API (keep it):

use std::path::Path;

/// Parsed `meta.json` of a `.vxm` model.
#[derive(Clone, Debug, Default, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub struct VcMeta {
    pub format: String,
    pub version: u32,
    pub name: String,
    pub description: String,
    pub author: String,
    pub license: String,
    pub architecture: String,
    pub sample_rate: u32,
    pub block: usize,
    pub latency_samples: usize,
    pub pitch_input: bool,
    pub states: Vec<StateSpec>,
}

#[derive(Clone, Debug, Default, serde::Deserialize, serde::Serialize)]
pub struct StateSpec {
    pub input: String,
    pub output: String,
    pub shape: Vec<usize>,
}

/// Read only the metadata of a `.vxm` file.
pub fn read_meta(_path: &Path) -> Result<VcMeta, String> {
    Err("AI runtime not built yet".into())
}
