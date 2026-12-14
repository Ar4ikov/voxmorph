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
    /// I/O bindings already warmed up at load time, handed to the first runner
    #[cfg(feature = "ai")]
    warm_io: std::sync::Mutex<Option<ort_impl::Io>>,
    /// Slowest block measured during the load-time warm-up (f32 bits, milliseconds).
    warm_max_ms: std::sync::atomic::AtomicU32,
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
        let model = Arc::new(VcModel {
            meta: a.meta,
            path: path.to_path_buf(),
            provider,
            license_text: a.license_text,
            fallback,
            session: std::sync::Mutex::new(session),
            warm_io: std::sync::Mutex::new(None),
            warm_max_ms: std::sync::atomic::AtomicU32::new(0),
        });
        // Warm-up: the first runs allocate and (on GPU) compile kernels and take many times a
        // block's budget. Do that here, on the loading thread, so the live stream starts with a
        // fast model instead of an underrun that would raise the latency for the whole session.
        {
            let mut r = model.runner()?;
            let b = model.meta.block;
            let x = vec![0.0f32; b];
            let mut y = vec![0.0f32; b];
            for _ in 0..3 {
                r.process(&x, 0.0, &mut y)?;
            }
            // measure this machine's real block time: it sets the real-time safety margin
            let mut worst = 0.0f32;
            for _ in 0..24 {
                let t = std::time::Instant::now();
                r.process(&x, 0.0, &mut y)?;
                worst = worst.max(t.elapsed().as_secs_f32() * 1e3);
            }
            model.warm_max_ms.store(worst.to_bits(), std::sync::atomic::Ordering::Relaxed);
            // keep the warmed bindings for the live runner (the worker thread's)
            r.reset();
            if let Ok(mut w) = model.warm_io.lock() {
                *w = Some(r.io);
            }
        }
        Ok(model)
    }

    /// Slowest block time (ms) measured when the model was loaded on this machine; 0 if unknown.
    pub fn warm_max_ms(&self) -> f32 {
        f32::from_bits(self.warm_max_ms.load(std::sync::atomic::Ordering::Relaxed))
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
        let warm = model.warm_io.lock().ok().and_then(|mut w| w.take());
        let io = match warm {
            Some(io) => io,
            None => ort_impl::Io::new(&model.meta, &model.provider)?,
        };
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

    /// Keep a host copy of the state tensors after every block so [`StreamRunner::state`] can
    /// read them (tests / debugging; costs a copy per block, off by default).
    pub fn record_states(&mut self, on: bool) {
        #[cfg(feature = "ai")]
        {
            self.io.record = on;
        }
        #[cfg(not(feature = "ai"))]
        let _ = on;
    }

    /// Current value of state tensor `i` (flattened), e.g. for tests. Needs
    /// [`StreamRunner::record_states`] for anything but the zero state.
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
    use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::{IoBinding, Session};
    use ort::value::{Tensor, TensorElementType, ValueType};

    use crate::ai::{Provider, VcMeta};

    fn e(err: impl std::fmt::Display) -> String {
        format!("ONNX Runtime: {err}")
    }

    fn builder() -> Result<ort::session::builder::SessionBuilder, String> {
        // One or two intra-op threads: the networks are small and the audio threads need cores.
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 4) / 2;
        let threads = std::env::var("VOXMORPH_AI_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(threads.clamp(1, 2))
            .clamp(1, 16);
        Session::builder()
            .map_err(e)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(e)?
            .with_intra_threads(threads)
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
                    .with_execution_providers([ort::ep::DirectML::default()
                        // the discrete GPU on hybrid laptops; the UI renders on the low-power one
                        .with_performance_preference(
                            ort::ep::directml::PerformancePreference::HighPerformance,
                        )
                        .with_device_filter(ort::ep::directml::DeviceFilter::Gpu)
                        .build()
                        .error_on_failure()])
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

    /// Streaming I/O with two ping-pong [`IoBinding`]s: the recurrent state tensors never
    /// leave the execution device. Run k writes its states into buffer set A and reads set B,
    /// run k+1 the other way round, so nothing is copied or allocated per block except the
    /// audio block itself (a few hundred samples). Before, every block moved all states
    /// (megabytes) host -> device -> host, which dominated the run time on GPU.
    pub struct Io {
        device: &'static str,
        audio: Tensor<f32>,
        pitch: Tensor<f32>,
        /// zero states on the host: the input of the very first run (and after `reset`)
        zeros: Vec<Tensor<f32>>,
        bind: Option<[IoBinding; 2]>,
        /// which binding runs next
        turn: usize,
        /// states must be (re)bound from `zeros`
        fresh: bool,
        /// host copy for [`Io::state`] (tests / debugging only: costs a copy per block)
        last_states: Vec<Vec<f32>>,
        pub record: bool,
    }

    impl Io {
        pub fn new(meta: &VcMeta, provider: &str) -> Result<Self, String> {
            Ok(Self {
                device: match provider {
                    "DirectML" => "dml",
                    "CUDA" => "cuda",
                    _ => "cpu",
                },
                audio: tensor(&[1, meta.block])?,
                pitch: tensor(&[1])?,
                zeros: meta.states.iter().map(|s| tensor(&s.shape)).collect::<Result<_, _>>()?,
                bind: None,
                turn: 0,
                fresh: true,
                last_states: Vec::new(),
                record: false,
            })
        }

        pub fn reset(&mut self) {
            self.fresh = true;
            self.turn = 0;
            self.last_states.clear();
        }

        pub fn state(&self, i: usize) -> Option<Vec<f32>> {
            if self.fresh || self.last_states.is_empty() {
                return self.zeros.get(i).map(|t| t.extract_tensor().1.to_vec());
            }
            self.last_states.get(i).cloned()
        }

        fn device_memory(&self) -> Result<MemoryInfo<'static>, String> {
            let dev = match self.device {
                "dml" => AllocationDevice::DIRECTML,
                "cuda" => AllocationDevice::CUDA,
                _ => AllocationDevice::CPU,
            };
            MemoryInfo::new(dev, 0, AllocatorType::Device, MemoryType::Default).map_err(e)
        }

        fn make_bindings(&self, session: &Session, meta: &VcMeta) -> Result<[IoBinding; 2], String> {
            let mem = self.device_memory()?;
            let mk = || -> Result<IoBinding, String> {
                let mut b = session.create_binding().map_err(e)?;
                // audio_out lands in host memory, preallocated once per binding
                b.bind_output("audio_out", tensor(&[1, meta.block])?).map_err(e)?;
                for st in &meta.states {
                    if self.device == "cpu" {
                        // host: preallocated output tensors, reused every run
                        b.bind_output(st.output.as_str(), tensor(&st.shape)?).map_err(e)?;
                    } else {
                        b.bind_output_to_device(st.output.as_str(), &mem).map_err(e)?;
                    }
                }
                Ok(b)
            };
            Ok([mk()?, mk()?])
        }

        pub fn run(
            &mut self,
            session: &mut Session,
            meta: &VcMeta,
            input: &[f32],
            pitch: f32,
            output: &mut [f32],
        ) -> Result<(), String> {
            if self.bind.is_none() {
                self.bind = Some(self.make_bindings(session, meta)?);
            }
            self.audio.extract_tensor_mut().1.copy_from_slice(input);
            self.pitch.extract_tensor_mut().1[0] = pitch;
            let cur = self.turn;
            let want_states = self.record;
            let [b0, b1] = self.bind.as_mut().expect("bindings");
            let (bind, other) = if cur == 0 { (b0, b1) } else { (b1, b0) };
            bind.bind_input("audio", &self.audio).map_err(e)?;
            if meta.pitch_input {
                bind.bind_input("pitch_shift", &self.pitch).map_err(e)?;
            }
            if self.fresh {
                for (spec, z) in meta.states.iter().zip(&self.zeros) {
                    bind.bind_input(spec.input.as_str(), z).map_err(e)?;
                }
                self.fresh = false;
            }
            let outputs = session.run_binding(bind).map_err(|err| format!("inference failed: {err}"))?;
            {
                let (_, y) = outputs["audio_out"].try_extract_tensor::<f32>().map_err(e)?;
                if y.len() != output.len() {
                    return Err(format!("audio_out has {} samples, expected {}", y.len(), output.len()));
                }
                for (o, &v) in output.iter_mut().zip(y) {
                    *o = if v.is_finite() { v } else { 0.0 };
                }
            }
            // this run's state outputs become the next run's (other binding's) inputs; they stay
            // on the device, only a reference is handed over
            for spec in &meta.states {
                let v =
                    outputs.get(spec.output.as_str()).ok_or_else(|| format!("no output {}", spec.output))?;
                other.bind_input(spec.input.as_str(), v).map_err(e)?;
            }
            if want_states {
                self.last_states = meta
                    .states
                    .iter()
                    .map(|spec| {
                        outputs[spec.output.as_str()]
                            .try_extract_tensor::<f32>()
                            .map(|(_, v)| v.to_vec())
                            .unwrap_or_default()
                    })
                    .collect();
            }
            drop(outputs);
            self.turn ^= 1;
            Ok(())
        }
    }
}
