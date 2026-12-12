//! A loaded `.vxm` model and its streaming runner.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{Provider, VcMeta};

/// A loaded, validated voice model (ONNX session ready to run).
pub struct VcModel {
    pub meta: VcMeta,
    pub path: PathBuf,
    /// Execution provider the session runs on ("CPU", "DirectML", "CUDA").
    pub provider: String,
    /// Text of the optional `LICENSE` entry.
    pub license_text: Option<String>,
    /// Set when the requested GPU provider could not start and the model fell back to CPU.
    pub fallback: Option<String>,
    #[cfg(feature = "ai")]
    session: std::sync::Mutex<ort::session::Session>,
}

impl std::fmt::Debug for VcModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VcModel").field("meta", &self.meta).field("provider", &self.provider).finish()
    }
}

impl VcModel {
    /// Load a `.vxm`: parse and validate `meta.json`, create the ONNX session and check that
    /// the graph has exactly the inputs / outputs the metadata promises.
    pub fn load(path: &Path) -> Result<Arc<VcModel>, String> {
        Self::load_with(path, Provider::Auto)
    }

    /// Like [`VcModel::load`] on a chosen execution provider. A GPU that fails to start falls
    /// back to CPU (see [`VcModel::fallback`]).
    pub fn load_with(path: &Path, provider: Provider) -> Result<Arc<VcModel>, String> {
        let archive = super::read_archive(path)?;
        Self::build(archive, path, provider)
    }

    #[cfg(not(feature = "ai"))]
    fn build(_a: super::Archive, _path: &Path, _p: Provider) -> Result<Arc<VcModel>, String> {
        Err(super::NOT_BUILT.into())
    }

    #[cfg(feature = "ai")]
    fn build(a: super::Archive, path: &Path, want: Provider) -> Result<Arc<VcModel>, String> {
        let (session, provider, fallback) = ort_impl::create_session(&a.onnx, want)?;
        ort_impl::check_io(&session, &a.meta)?;
        Ok(Arc::new(VcModel {
            meta: a.meta,
            path: path.to_path_buf(),
            provider,
            license_text: a.license_text,
            fallback,
            session: std::sync::Mutex::new(session),
        }))
    }

    /// A fresh streaming runner (zeroed state).
    pub fn runner(self: &Arc<Self>) -> Result<StreamRunner, String> {
        StreamRunner::new(self.clone())
    }

    /// File name without extension, for display when `meta.name` is empty.
    pub fn display_name(&self) -> String {
        if !self.meta.name.trim().is_empty() {
            return self.meta.name.clone();
        }
        self.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into())
    }
}

/// Runs a model block by block, carrying the recurrent state tensors between calls.
pub struct StreamRunner {
    model: Arc<VcModel>,
    #[cfg(feature = "ai")]
    io: ort_impl::Io,
}

impl StreamRunner {
    #[cfg(not(feature = "ai"))]
    fn new(_model: Arc<VcModel>) -> Result<Self, String> {
        Err(super::NOT_BUILT.into())
    }

    #[cfg(feature = "ai")]
    fn new(model: Arc<VcModel>) -> Result<Self, String> {
        let io = ort_impl::Io::new(&model.meta)?;
        Ok(Self { model, io })
    }

    pub fn model(&self) -> &Arc<VcModel> {
        &self.model
    }

    pub fn block(&self) -> usize {
        self.model.meta.block
    }

    /// Zero all state tensors (start of a new stream).
    pub fn reset(&mut self) {
        #[cfg(feature = "ai")]
        self.io.reset();
    }

    /// Current value of state tensor `i` (flattened), e.g. for tests.
    pub fn state(&self, i: usize) -> Option<Vec<f32>> {
        #[cfg(feature = "ai")]
        {
            self.io.state(i)
        }
        #[cfg(not(feature = "ai"))]
        {
            let _ = i;
            None
        }
    }

    /// Convert one block: `input.len() == output.len() == block`. `pitch` (semitones) is fed
    /// to models with `pitch_input`.
    pub fn process(&mut self, input: &[f32], pitch: f32, output: &mut [f32]) -> Result<(), String> {
        let b = self.block();
        if input.len() != b || output.len() != b {
            return Err(format!(
                "block size mismatch: got {} / {}, model wants {b}",
                input.len(),
                output.len()
            ));
        }
        #[cfg(feature = "ai")]
        {
            let mut session = self.model.session.lock().map_err(|_| "model session poisoned".to_string())?;
            self.io.run(&mut session, &self.model.meta, input, pitch, output)
        }
        #[cfg(not(feature = "ai"))]
        {
            let _ = pitch;
            Err(super::NOT_BUILT.into())
        }
    }
}

#[cfg(feature = "ai")]
mod ort_impl {
    use std::borrow::Cow;

    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::{Session, SessionInputValue};
    use ort::value::{Tensor, TensorElementType, ValueType};

    use crate::ai::{Provider, VcMeta};

    fn e(err: impl std::fmt::Display) -> String {
        format!("ONNX Runtime: {err}")
    }

    fn builder() -> Result<ort::session::builder::SessionBuilder, String> {
        // One or two intra-op threads: the networks are small and the audio threads need cores.
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 4) / 2;
        Session::builder()
            .map_err(e)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(e)?
            .with_intra_threads(threads.clamp(1, 2))
            .map_err(e)?
            .with_inter_threads(1)
            .map_err(e)
    }

    /// Session on the requested execution provider, CPU as the fallback. Returns
    /// (session, provider name, why the GPU was not used).
    pub fn create_session(onnx: &[u8], want: Provider) -> Result<(Session, String, Option<String>), String> {
        let mut why: Option<String> = None;
        if want == Provider::Gpu && crate::ai::gpu_providers().is_empty() {
            why = Some("this build has no GPU support (cargo features `directml` / `cuda`)".into());
        }
        #[cfg(all(feature = "directml", windows))]
        if want != Provider::Cpu {
            let gpu = (|| -> Result<Session, String> {
                builder()?
                    .with_memory_pattern(false)
                    .map_err(e)?
                    .with_parallel_execution(false)
                    .map_err(e)?
                    .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
                    .map_err(e)?
                    .commit_from_memory(onnx)
                    .map_err(e)
            })();
            match gpu {
                Ok(s) => return Ok((s, "DirectML".into(), None)),
                Err(err) => why = Some(format!("DirectML could not start: {err}")),
            }
        }
        #[cfg(feature = "cuda")]
        if want != Provider::Cpu {
            let gpu = (|| -> Result<Session, String> {
                builder()?
                    .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                    .map_err(e)?
                    .commit_from_memory(onnx)
                    .map_err(e)
            })();
            match gpu {
                Ok(s) => return Ok((s, "CUDA".into(), None)),
                Err(err) => why = Some(format!("CUDA could not start: {err}")),
            }
        }
        let s =
            builder()?.commit_from_memory(onnx).map_err(|err| format!("cannot load model.onnx: {err}"))?;
        // Auto silently uses CPU when no GPU provider exists; report only real failures
        if want == Provider::Auto && crate::ai::gpu_providers().is_empty() {
            why = None;
        }
        Ok((s, "CPU".into(), why))
    }

    fn check_tensor(vt: &ValueType, name: &str, want: &[usize]) -> Result<(), String> {
        let ValueType::Tensor { ty, shape, .. } = vt else {
            return Err(format!("tensor \"{name}\" is not a tensor"));
        };
        if *ty != TensorElementType::Float32 {
            return Err(format!("tensor \"{name}\" must be float32, the model uses {ty:?}"));
        }
        let dims: &[i64] = shape;
        let ok = dims.len() == want.len() && dims.iter().zip(want).all(|(&d, &w)| d < 0 || d as usize == w);
        if !ok {
            return Err(format!("tensor \"{name}\" has shape {dims:?}, meta.json expects {want:?}"));
        }
        Ok(())
    }

    /// The graph's inputs / outputs must match the streaming contract and `meta.json`.
    pub fn check_io(s: &Session, meta: &VcMeta) -> Result<(), String> {
        let mut want_in: Vec<(&str, Vec<usize>)> = vec![("audio", vec![1, meta.block])];
        if meta.pitch_input {
            want_in.push(("pitch_shift", vec![1]));
        }
        let mut want_out: Vec<(&str, Vec<usize>)> = vec![("audio_out", vec![1, meta.block])];
        for st in &meta.states {
            want_in.push((&st.input, st.shape.clone()));
            want_out.push((&st.output, st.shape.clone()));
        }
        for (name, shape) in &want_in {
            let o = s.inputs().iter().find(|o| o.name() == *name).ok_or_else(|| {
                format!(
                    "model.onnx has no input \"{name}\" (it has: {})",
                    list(s.inputs().iter().map(|o| o.name()))
                )
            })?;
            check_tensor(o.dtype(), name, shape)?;
        }
        for o in s.inputs() {
            if !want_in.iter().any(|(n, _)| *n == o.name()) {
                return Err(format!(
                    "model.onnx has an input \"{}\" that meta.json does not describe{}",
                    o.name(),
                    if o.name() == "pitch_shift" { " (set \"pitch_input\": true)" } else { "" }
                ));
            }
        }
        for (name, shape) in &want_out {
            let o = s.outputs().iter().find(|o| o.name() == *name).ok_or_else(|| {
                format!(
                    "model.onnx has no output \"{name}\" (it has: {})",
                    list(s.outputs().iter().map(|o| o.name()))
                )
            })?;
            check_tensor(o.dtype(), name, shape)?;
        }
        Ok(())
    }

    fn list<'a>(it: impl Iterator<Item = &'a str>) -> String {
        it.collect::<Vec<_>>().join(", ")
    }

    fn tensor(shape: &[usize]) -> Result<Tensor<f32>, String> {
        let n: usize = shape.iter().product();
        let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        Tensor::from_array((dims, vec![0.0f32; n])).map_err(e)
    }

    /// Pre-allocated input tensors (audio, pitch, states), reused for every block.
    pub struct Io {
        audio: Tensor<f32>,
        pitch: Tensor<f32>,
        states: Vec<Tensor<f32>>,
    }

    impl Io {
        pub fn new(meta: &VcMeta) -> Result<Self, String> {
            Ok(Self {
                audio: tensor(&[1, meta.block])?,
                pitch: tensor(&[1])?,
                states: meta.states.iter().map(|s| tensor(&s.shape)).collect::<Result<_, _>>()?,
            })
        }

        pub fn reset(&mut self) {
            for s in &mut self.states {
                s.extract_tensor_mut().1.fill(0.0);
            }
        }

        pub fn state(&self, i: usize) -> Option<Vec<f32>> {
            self.states.get(i).map(|t| t.extract_tensor().1.to_vec())
        }

        pub fn run(
            &mut self,
            session: &mut Session,
            meta: &VcMeta,
            input: &[f32],
            pitch: f32,
            output: &mut [f32],
        ) -> Result<(), String> {
            self.audio.extract_tensor_mut().1.copy_from_slice(input);
            self.pitch.extract_tensor_mut().1[0] = pitch;
            let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(2 + meta.states.len());
            inputs.push(("audio".into(), (&self.audio).into()));
            if meta.pitch_input {
                inputs.push(("pitch_shift".into(), (&self.pitch).into()));
            }
            for (spec, t) in meta.states.iter().zip(&self.states) {
                inputs.push((spec.input.as_str().into(), t.into()));
            }
            let outputs = session.run(inputs).map_err(|err| format!("inference failed: {err}"))?;
            let (_, y) = outputs["audio_out"].try_extract_tensor::<f32>().map_err(e)?;
            if y.len() != output.len() {
                return Err(format!("audio_out has {} samples, expected {}", y.len(), output.len()));
            }
            for (o, &v) in output.iter_mut().zip(y) {
                *o = if v.is_finite() { v } else { 0.0 };
            }
            for (spec, t) in meta.states.iter().zip(&mut self.states) {
                let (_, v) = outputs[spec.output.as_str()].try_extract_tensor::<f32>().map_err(e)?;
                let dst = t.extract_tensor_mut().1;
                if v.len() != dst.len() {
                    return Err(format!("state \"{}\" changed size", spec.output));
                }
                dst.copy_from_slice(v);
            }
            Ok(())
        }
    }
}
