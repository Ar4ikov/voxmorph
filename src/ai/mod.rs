//! Neural (AI) voice conversion: `.vxm` models (see `docs/vxm-format.md`) run with ONNX
//! Runtime on a worker thread, never inside the audio callback.
//!
//! * [`read_meta`] / [`VcMeta`] - parse and validate `meta.json` (works without the `ai` feature).
//! * [`VcModel`] - a loaded model (ONNX session), [`StreamRunner`] - block-by-block streaming
//!   inference that carries the recurrent state tensors.
//! * [`AiShared`] - lives in [`crate::engine::Shared`]: the active model (hot-swappable),
//!   latency numbers and live statistics.
//! * [`AiStage`] - owned by the engine: pushes the gated 48 kHz voice into a ring, a worker thread
//!   resamples it to the model rate, runs the network and sends the result back.

mod model;
mod runtime;

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwapOption;

pub use model::{StreamRunner, VcModel};
pub use runtime::AiStage;

use crate::ENGINE_RATE;

/// `meta.json` "format" value.
pub const FORMAT: &str = "voxmorph-vc";
/// Newest `.vxm` version this build understands.
pub const VERSION: u32 = 1;
/// Whether this build can run models (cargo feature `ai`).
pub const AVAILABLE: bool = cfg!(feature = "ai");
/// Error returned when models are loaded in a build without the `ai` feature.
pub const NOT_BUILT: &str = "this VoxMorph build has no AI runtime (compiled without the `ai` feature)";

/// Extra buffering (48 kHz samples) on top of one model block in real-time use: absorbs
/// inference time jitter, thread wake-up and audio callbacks that deliver several blocks at once.
pub const RT_MARGIN: usize = 576;
/// The margin grows by itself when the audio device delivers bigger bursts than that (each
/// underrun adds the shortfall), up to this limit (~85 ms).
pub const MAX_MARGIN: usize = 4096;

/// Starting real-time margin (48 kHz samples) for a model whose slowest warm-up block took
/// `worst_ms`: twice that plus 6 ms covers the spikes seen in practice (GPU drivers, the OS
/// scheduler), never less than [`RT_MARGIN`]. Rare worse spikes still grow it at run time.
pub fn initial_margin(worst_ms: f32) -> usize {
    let ms = if worst_ms.is_finite() { worst_ms.max(0.0) * 2.0 + 6.0 } else { 0.0 };
    let samples = (ms * crate::ENGINE_RATE as f32 / 1000.0).ceil() as usize;
    samples.div_ceil(128).saturating_mul(128).clamp(RT_MARGIN, MAX_MARGIN)
}

/// Weight precisions a `.vxm` may declare (graph I/O is always fp32).
pub const PRECISIONS: [&str; 5] = ["fp32", "fp16", "bf16", "int8", "int4"];

/// Which execution provider to run a model on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Provider {
    /// GPU when this build has a GPU provider and it starts, else CPU.
    #[default]
    Auto,
    Cpu,
    /// DirectML (Windows) or CUDA; falls back to CPU if it cannot start.
    Gpu,
}

impl Provider {
    pub const ALL: [Provider; 3] = [Provider::Auto, Provider::Cpu, Provider::Gpu];
    pub fn label(self) -> &'static str {
        match self {
            Provider::Auto => "Auto",
            Provider::Cpu => "CPU",
            Provider::Gpu => "GPU",
        }
    }
}

/// GPU execution providers compiled into this build (cargo features `directml`, `cuda`).
pub fn gpu_providers() -> Vec<&'static str> {
    let mut v = Vec::new();
    if cfg!(all(feature = "directml", windows)) {
        v.push("DirectML");
    }
    if cfg!(feature = "cuda") {
        v.push("CUDA");
    }
    v
}

/// Other precision variants of the same model next to `path`: `voice.fp16.vxm` lists
/// `voice.fp32.vxm`, `voice.int8.vxm`, ... (sorted, including `path` itself).
pub fn precision_variants(path: &Path) -> Vec<(String, std::path::PathBuf)> {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return Vec::new() };
    let base = match stem.rsplit_once('.') {
        Some((b, p)) if PRECISIONS.contains(&p.to_ascii_lowercase().as_str()) => b,
        _ => stem,
    };
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut out = Vec::new();
    for p in PRECISIONS {
        for cand in
            [dir.join(format!("{base}.{p}.vxm")), dir.join(format!("{base}.{}.vxm", p.to_uppercase()))]
        {
            if cand.is_file() && !out.iter().any(|(_, q): &(String, std::path::PathBuf)| q == &cand) {
                out.push((p.to_string(), cand));
                break;
            }
        }
    }
    // a plain `voice.vxm` next to the variants counts too (its precision comes from meta.json)
    let plain = dir.join(format!("{base}.vxm"));
    if !out.is_empty() && plain.is_file() {
        let label = read_meta(&plain).map(|m| m.precision_label().to_string()).unwrap_or_else(|_| "?".into());
        out.push((label, plain));
    }
    if out.len() < 2 { Vec::new() } else { out }
}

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
    /// fp32 | fp16 | bf16 | int8 | int4 (graph I/O is always fp32).
    pub precision: String,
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

impl StateSpec {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl VcMeta {
    /// Check the fields against the format spec (does not look at the ONNX graph).
    pub fn validate(&self) -> Result<(), String> {
        if self.format != FORMAT {
            return Err(format!(
                "not a VoxMorph voice model (format \"{}\", expected \"{FORMAT}\")",
                self.format
            ));
        }
        if self.version == 0 || self.version > VERSION {
            return Err(format!(
                "model format version {} is not supported (this VoxMorph reads version {VERSION}); update VoxMorph",
                self.version
            ));
        }
        if !(8_000..=192_000).contains(&self.sample_rate) {
            return Err(format!("unsupported sample_rate {} Hz (8000..192000)", self.sample_rate));
        }
        if !(16..=16_384).contains(&self.block) {
            return Err(format!("unsupported block size {} (16..16384 samples)", self.block));
        }
        if !self.precision.is_empty() && !PRECISIONS.contains(&self.precision.as_str()) {
            return Err(format!(
                "unknown precision \"{}\" (expected one of {})",
                self.precision,
                PRECISIONS.join(", ")
            ));
        }
        if self.latency_samples > self.sample_rate as usize {
            return Err(format!("latency_samples {} is more than one second", self.latency_samples));
        }
        let mut names: Vec<&str> = vec!["audio", "pitch_shift", "audio_out"];
        for s in &self.states {
            if s.input.is_empty() || s.output.is_empty() {
                return Err("a state entry has an empty input/output name".into());
            }
            if s.shape.is_empty() || s.shape.contains(&0) || s.len() > 16 << 20 {
                return Err(format!("state \"{}\" has an invalid shape {:?}", s.input, s.shape));
            }
            for n in [s.input.as_str(), s.output.as_str()] {
                if names.contains(&n) {
                    return Err(format!("tensor name \"{n}\" is used twice"));
                }
                names.push(n);
            }
        }
        Ok(())
    }

    /// Weight precision for display ("fp32" when the field is missing).
    pub fn precision_label(&self) -> &str {
        if self.precision.is_empty() { "fp32" } else { &self.precision }
    }

    /// One model block in seconds.
    pub fn block_seconds(&self) -> f32 {
        self.block as f32 / self.sample_rate.max(1) as f32
    }

    /// Streaming / latency numbers of this model inside the engine.
    pub fn pipeline(&self) -> Pipeline {
        Pipeline::new(self)
    }
}

/// How a model sits in the 48 kHz engine. All values are 48 kHz samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pipeline {
    /// One model block.
    pub block: usize,
    /// Silence the engine emits before the first converted sample (offline / deterministic
    /// mode; real-time adds [`RT_MARGIN`]). Always >= `block`, so the worker can produce it.
    pub prime: usize,
    /// Group delay of the two resamplers (0 when the model runs at 48 kHz).
    pub resampler: usize,
    /// The network's own algorithmic delay (`meta.latency_samples`).
    pub model: usize,
}

impl Pipeline {
    pub fn new(meta: &VcMeta) -> Self {
        let sr = meta.sample_rate.max(1) as u64;
        let er = ENGINE_RATE as u64;
        let to48 = |n: usize| ((n as u64 * er + sr / 2) / sr) as usize;
        let block = (meta.block as u64 * er).div_ceil(sr) as usize;
        let model = to48(meta.latency_samples);
        if sr == er {
            return Self { block, prime: block, resampler: 0, model };
        }
        // Cubic resamplers pull their input lazily: each one holds back up to `ceil(ratio)`
        // input frames until the next output is due; leave room for that on both sides.
        let down = er.div_ceil(sr) as usize;
        let prime = block + 2 * down + 4;
        // each cubic resampler delays by 3 of its input frames
        let resampler = 3 + to48(3);
        Self { block, prime, resampler, model }
    }

    /// Total delay of the converted voice in 48 kHz samples.
    /// (with the initial real-time margin; see [`AiShared::latency_samples`] for the live value).
    pub fn total(&self, realtime: bool) -> usize {
        self.prime + if realtime { RT_MARGIN } else { 0 } + self.resampler + self.model
    }
}

// ------------------------------------------------------------------- file

#[cfg_attr(not(feature = "ai"), allow(dead_code))]
pub(crate) struct Archive {
    pub meta: VcMeta,
    pub onnx: Vec<u8>,
    pub license_text: Option<String>,
}

fn open_zip(path: &Path) -> Result<zip::ZipArchive<std::fs::File>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    zip::ZipArchive::new(f).map_err(|e| format!("{} is not a .vxm (zip) file: {e}", path.display()))
}

fn read_entry(
    z: &mut zip::ZipArchive<std::fs::File>,
    name: &str,
    limit: u64,
) -> Result<Option<Vec<u8>>, String> {
    let mut e = match z.by_name(name) {
        Ok(e) => e,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(e) => return Err(format!("cannot read {name}: {e}")),
    };
    if e.size() > limit {
        return Err(format!("{name} is too large ({} bytes)", e.size()));
    }
    let mut v = Vec::with_capacity(e.size() as usize);
    e.read_to_end(&mut v).map_err(|e| format!("cannot read {name}: {e}"))?;
    Ok(Some(v))
}

fn parse_meta(bytes: &[u8]) -> Result<VcMeta, String> {
    let meta: VcMeta = serde_json::from_slice(bytes).map_err(|e| format!("meta.json is invalid: {e}"))?;
    meta.validate()?;
    Ok(meta)
}

/// Read only the metadata of a `.vxm` file (validated; also checks that `model.onnx` exists).
pub fn read_meta(path: &Path) -> Result<VcMeta, String> {
    let mut z = open_zip(path)?;
    let bytes = read_entry(&mut z, "meta.json", 1 << 20)?.ok_or("meta.json is missing")?;
    let meta = parse_meta(&bytes)?;
    if z.index_for_name("model.onnx").is_none() {
        return Err("model.onnx is missing".into());
    }
    Ok(meta)
}

pub(crate) fn read_archive(path: &Path) -> Result<Archive, String> {
    let mut z = open_zip(path)?;
    let bytes = read_entry(&mut z, "meta.json", 1 << 20)?.ok_or("meta.json is missing")?;
    let meta = parse_meta(&bytes)?;
    let onnx = read_entry(&mut z, "model.onnx", 2 << 30)?.ok_or("model.onnx is missing")?;
    let license_text =
        read_entry(&mut z, "LICENSE", 1 << 20)?.map(|b| String::from_utf8_lossy(&b).into_owned());
    Ok(Archive { meta, onnx, license_text })
}

// ------------------------------------------------------------------- shared state

/// Live numbers of the inference worker (for the UI).
#[derive(Default)]
pub struct AiStats {
    /// Smoothed inference time of one block, nanoseconds.
    infer_ns: AtomicU64,
    /// Slowest block since the model was activated, nanoseconds.
    max_ns: AtomicU64,
    blocks: AtomicU64,
    block_ns: AtomicU64,
}

impl AiStats {
    pub(crate) fn reset(&self, block_seconds: f32) {
        self.infer_ns.store(0, Ordering::Relaxed);
        self.max_ns.store(0, Ordering::Relaxed);
        self.blocks.store(0, Ordering::Relaxed);
        self.block_ns.store((block_seconds as f64 * 1e9) as u64, Ordering::Relaxed);
    }
    pub(crate) fn record(&self, ns: u64) {
        let n = self.blocks.fetch_add(1, Ordering::Relaxed);
        let old = self.infer_ns.load(Ordering::Relaxed);
        let new = if n == 0 { ns } else { (old * 15 + ns) / 16 };
        self.infer_ns.store(new, Ordering::Relaxed);
        self.max_ns.fetch_max(ns, Ordering::Relaxed);
    }
    /// Average inference time per block in milliseconds.
    pub fn infer_ms(&self) -> f32 {
        self.infer_ns.load(Ordering::Relaxed) as f32 / 1e6
    }
    pub fn max_ms(&self) -> f32 {
        self.max_ns.load(Ordering::Relaxed) as f32 / 1e6
    }
    pub fn blocks(&self) -> u64 {
        self.blocks.load(Ordering::Relaxed)
    }
    /// Inference time / audio time of a block (must stay well below 1).
    pub fn realtime_factor(&self) -> f32 {
        let b = self.block_ns.load(Ordering::Relaxed);
        if b == 0 { 0.0 } else { self.infer_ns.load(Ordering::Relaxed) as f32 / b as f32 }
    }
}

/// AI state shared between the UI, the engine and the inference worker
/// (`crate::engine::Shared::ai`).
pub struct AiShared {
    model: ArcSwapOption<VcModel>,
    /// Bumped on every model change; the engine re-primes when it changes.
    generation: AtomicU64,
    // numbers of the active model, readable from the audio thread without touching the Arc
    has_model: AtomicBool,
    prime: AtomicUsize,
    extra: AtomicUsize,
    offline: AtomicBool,
    /// Real-time margin; grows after underruns (large device buffers), reset on model change.
    margin: AtomicUsize,
    base_margin: AtomicUsize,
    pub stats: AiStats,
    error: Mutex<Option<String>>,
}

impl Default for AiShared {
    fn default() -> Self {
        Self::new()
    }
}

impl AiShared {
    pub fn new() -> Self {
        Self {
            model: ArcSwapOption::empty(),
            generation: AtomicU64::new(0),
            has_model: AtomicBool::new(false),
            prime: AtomicUsize::new(0),
            extra: AtomicUsize::new(0),
            offline: AtomicBool::new(false),
            margin: AtomicUsize::new(RT_MARGIN),
            base_margin: AtomicUsize::new(RT_MARGIN),
            stats: AiStats::default(),
            error: Mutex::new(None),
        }
    }

    /// Activate a model (or none = pass the voice through). Safe while audio runs: the engine
    /// flushes its buffers and re-primes on the next block.
    pub fn set_model(&self, model: Option<Arc<VcModel>>) {
        match &model {
            Some(m) => {
                let p = m.meta.pipeline();
                self.prime.store(p.prime, Ordering::Relaxed);
                self.extra.store(p.resampler + p.model, Ordering::Relaxed);
                self.stats.reset(m.meta.block_seconds());
                let m0 = initial_margin(m.warm_max_ms());
                self.base_margin.store(m0, Ordering::Relaxed);
                self.margin.store(m0, Ordering::Relaxed);
            }
            None => self.stats.reset(0.0),
        }
        self.has_model.store(model.is_some(), Ordering::Relaxed);
        self.model.store(model);
        self.set_error(None);
        self.generation.fetch_add(1, Ordering::Release);
    }

    pub fn model(&self) -> Option<Arc<VcModel>> {
        self.model.load_full()
    }

    pub fn has_model(&self) -> bool {
        self.has_model.load(Ordering::Relaxed)
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Offline (file rendering / tests): the engine waits for the worker instead of inserting
    /// silence, and no real-time safety margin is added. Output is then bit-exact and
    /// deterministic. Takes effect at the next re-prime.
    pub fn set_offline(&self, on: bool) {
        self.offline.store(on, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// Grow the real-time margin by `extra` samples (after an underrun). Returns the new value.
    pub(crate) fn grow_margin(&self, extra: usize) -> usize {
        let m = (self.margin.load(Ordering::Relaxed) + extra).min(MAX_MARGIN);
        self.margin.store(m, Ordering::Relaxed);
        m
    }

    /// Margin the active model started with (measured speed only, no callback allowance).
    pub(crate) fn base_margin(&self) -> usize {
        self.base_margin.load(Ordering::Relaxed)
    }

    /// Current real-time safety margin in 48 kHz samples.
    pub fn margin(&self) -> usize {
        self.margin.load(Ordering::Relaxed)
    }

    pub fn offline(&self) -> bool {
        self.offline.load(Ordering::Relaxed)
    }

    /// (priming silence, total latency) in 48 kHz samples for the active model.
    pub(crate) fn delays(&self) -> (usize, usize) {
        let margin = if self.offline() { 0 } else { self.margin.load(Ordering::Relaxed) };
        let prime = self.prime.load(Ordering::Relaxed) + margin;
        (prime, prime + self.extra.load(Ordering::Relaxed))
    }

    /// Delay of the converted voice in 48 kHz samples (0 without a model: the voice passes
    /// straight through).
    pub fn latency_samples(&self) -> usize {
        if self.has_model() { self.delays().1 } else { 0 }
    }

    /// Last runtime error of the worker (e.g. inference failed), cleared on model change.
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }

    pub(crate) fn set_error(&self, e: Option<String>) {
        if let Ok(mut g) = self.error.lock() {
            *g = e;
        }
    }
}

static ACTIVE: ArcSwapOption<VcModel> = ArcSwapOption::const_empty();

/// The model the user selected in the app; used by file export (`render_offline`) in AI mode.
pub fn active_model() -> Option<Arc<VcModel>> {
    ACTIVE.load_full()
}

pub fn set_active_model(m: Option<Arc<VcModel>>) {
    ACTIVE.store(m);
}

/// A private instance of the active model for file export, so a full-speed render does not
/// compete with live audio for the same ONNX session (falls back to sharing it).
pub fn export_model() -> Option<Arc<VcModel>> {
    let m = active_model()?;
    Some(VcModel::load_with(&m.path, Provider::Cpu).unwrap_or(m))
}
