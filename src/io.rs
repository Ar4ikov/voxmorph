//! Live audio runtime.
//!
//! The output device is the master clock: its callback runs the [`Engine`] at 48 kHz in
//! [`BLOCK`]-sized blocks. The microphone callback only converts to mono and pushes into a
//! lock-free ring; the output callback drains that ring through an adaptive resampler that
//! absorbs the clock drift between the two devices. An optional monitor device (headphones)
//! gets a copy of the engine output through a second ring + adaptive resampler.
//!
//! Nothing in the audio callbacks allocates, locks, prints or panics.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, ErrorKind, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use rtrb::{Consumer, Producer, RingBuffer};

use crate::dsp::util::Biquad;
use crate::engine::{BLOCK, Engine, Shared};
use crate::resample::{DriftControl, Resampler};

/// Sample rate the engine runs at.
pub const ENGINE_RATE: u32 = 48_000;
/// Input ring target fill in seconds (ring capacity is 0.5 s).
pub const INPUT_TARGET_SECS: f64 = 0.040;
/// Monitor ring target fill in seconds.
pub const MONITOR_TARGET_SECS: f64 = 0.060;
const RING_SECS: f64 = 0.5;
const CHUNK: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    /// Stable id, persist it (cpal `DeviceId` string form).
    pub id: String,
    pub name: String,
    /// Looks like a virtual cable (VB-CABLE, VoiceMeeter, BlackHole, null sink...).
    pub virtual_cable: bool,
    pub is_default: bool,
}

/// Case-insensitive heuristic: does this device name look like a virtual audio cable?
pub fn is_virtual_cable(name: &str) -> bool {
    const KEYS: [&str; 12] = [
        "cable",
        "vb-audio",
        "voicemeeter",
        "virtual",
        "blackhole",
        "loopback",
        "vac ",
        "null sink",
        "monitor of",
        "obs",
        "soundflower",
        "vb-cable",
    ];
    let n = name.to_lowercase();
    KEYS.iter().any(|k| n.contains(k))
}

fn list(inputs: bool) -> Vec<DeviceInfo> {
    let host = cpal::default_host();
    let default_id = if inputs { host.default_input_device() } else { host.default_output_device() }
        .and_then(|d| d.id().ok())
        .map(|i| i.to_string());
    let devs = if inputs { host.input_devices() } else { host.output_devices() };
    let Ok(devs) = devs else { return Vec::new() };
    let mut out = Vec::new();
    for d in devs {
        let supported = if inputs { d.supports_input() } else { d.supports_output() };
        if !supported {
            continue;
        }
        let Ok(id) = d.id() else { continue };
        let id = id.to_string();
        let name = d.description().map(|x| x.name().to_string()).unwrap_or_else(|_| id.clone());
        out.push(DeviceInfo {
            virtual_cable: is_virtual_cable(&name),
            is_default: default_id.as_deref() == Some(id.as_str()),
            id,
            name,
        });
    }
    out
}

pub fn list_inputs() -> Vec<DeviceInfo> {
    list(true)
}
pub fn list_outputs() -> Vec<DeviceInfo> {
    list(false)
}

#[derive(Clone, Debug, Default)]
pub struct IoConfig {
    pub input_id: Option<String>,
    pub output_id: Option<String>,
    pub monitor_id: Option<String>,
    /// 0-based mic channel, u16::MAX = mix all channels.
    pub input_channel: u16,
}

pub struct Running {
    /// Human readable one-liner, e.g. "Mic 48000 Hz -> CABLE Input 48000 Hz".
    pub summary: String,
    failed: Arc<AtomicBool>,
    _streams: Vec<Stream>,
}

impl Running {
    /// True once any stream reported a fatal error (device unplugged ...).
    pub fn has_failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------------------
// Pure helpers (unit-tested in tests/io.rs)
// ---------------------------------------------------------------------------------------

/// Convert one interleaved frame of any sample type to a mono f32 sample.
/// `channel` picks one channel (clamped to the last one); `u16::MAX` averages all channels.
#[inline]
pub fn mix_to_mono_t<T: Sample>(frame: &[T], channel: u16) -> f32
where
    f32: FromSample<T>,
{
    if frame.is_empty() {
        return 0.0;
    }
    if channel == u16::MAX {
        let mut s = 0.0;
        for x in frame {
            s += f32::from_sample(*x);
        }
        s / frame.len() as f32
    } else {
        f32::from_sample(frame[(channel as usize).min(frame.len() - 1)])
    }
}

/// f32 version of [`mix_to_mono_t`].
#[inline]
pub fn mix_to_mono(frame: &[f32], channel: u16) -> f32 {
    mix_to_mono_t(frame, channel)
}

/// Write one stereo frame into a device frame of any channel count:
/// ch0 = L, ch1 = R, extra channels silent, mono device = (L + R) / 2.
#[inline]
pub fn spread_stereo(l: f32, r: f32, out: &mut [f32]) {
    match out.len() {
        0 => {}
        1 => out[0] = 0.5 * (l + r),
        _ => {
            out[0] = l;
            out[1] = r;
            for x in &mut out[2..] {
                *x = 0.0;
            }
        }
    }
}

/// Like [`spread_stereo`] but for an arbitrary sample type (values are clamped to +-1).
#[inline]
pub fn write_stereo_frame<T: Sample + FromSample<f32>>(l: f32, r: f32, out: &mut [T]) {
    let c = |x: f32| T::from_sample(x.clamp(-1.0, 1.0));
    match out.len() {
        0 => {}
        1 => out[0] = c(0.5 * (l + r)),
        _ => {
            out[0] = c(l);
            out[1] = c(r);
            for x in &mut out[2..] {
                *x = T::EQUILIBRIUM;
            }
        }
    }
}

/// Source frames consumed per output frame when converting `src_rate` -> `dst_rate`.
pub fn base_ratio(src_rate: f64, dst_rate: f64) -> f64 {
    src_rate / dst_rate
}

/// A source of N-channel frames (ring buffer, or a test double).
pub trait FrameSource<const N: usize> {
    /// Whole frames currently available.
    fn available(&self) -> usize;
    /// Pop one frame; must only be called when `available() > 0` (returns silence otherwise).
    fn pop(&mut self) -> [f32; N];
    /// Discard `n` frames.
    fn skip(&mut self, n: usize) {
        for _ in 0..n {
            let _ = self.pop();
        }
    }
}

/// [`FrameSource`] on an rtrb consumer of interleaved f32.
pub struct RingFrames<const N: usize>(pub Consumer<f32>);

impl<const N: usize> FrameSource<N> for RingFrames<N> {
    #[inline]
    fn available(&self) -> usize {
        self.0.slots() / N
    }
    #[inline]
    fn pop(&mut self) -> [f32; N] {
        let mut f = [0.0; N];
        for x in f.iter_mut() {
            *x = self.0.pop().unwrap_or(0.0);
        }
        f
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadStatus {
    /// Block was filled with real audio.
    Ok,
    /// Still filling up to the target (silence output, not an xrun).
    Priming,
    /// Ran dry: silence output, caller should count an xrun; will re-prime.
    Underrun,
}

/// Reads from a ring through an adaptive resampler: priming, drift control, overrun trim.
pub struct AdaptiveSource<const N: usize> {
    rs: Resampler<N>,
    drift: DriftControl,
    base: f64,
    target: usize,
    primed: bool,
}

impl<const N: usize> AdaptiveSource<N> {
    /// `src_rate`/`dst_rate` in Hz, `target` = desired ring fill in source frames.
    pub fn new(src_rate: f64, dst_rate: f64, target: usize) -> Self {
        Self {
            rs: Resampler::new(),
            drift: DriftControl::new(target as f64, src_rate),
            base: base_ratio(src_rate, dst_rate),
            target,
            primed: false,
        }
    }

    pub fn is_primed(&self) -> bool {
        self.primed
    }

    /// Raise the target fill (source frames) so a large device callback never starves.
    pub fn set_target(&mut self, target: usize) {
        if target != self.target {
            self.target = target;
            self.drift.set_target(target as f64);
        }
    }

    /// Fill `out` (all frames) from `src`. Silence is written unless the status is `Ok`.
    pub fn read<S: FrameSource<N>>(&mut self, src: &mut S, out: &mut [[f32; N]]) -> ReadStatus {
        let mut avail = src.available();
        if !self.primed {
            if avail < self.target {
                out.fill([0.0; N]);
                return ReadStatus::Priming;
            }
            self.rs = Resampler::new();
            self.primed = true;
        }
        if avail > self.target * 3 {
            src.skip(avail - self.target);
            avail = self.target;
        }
        let ratio = self.base * self.drift.correction(avail as f64);
        let need = (out.len() as f64 * ratio).ceil() as usize + 4;
        if avail < need {
            out.fill([0.0; N]);
            self.primed = false;
            return ReadStatus::Underrun;
        }
        for o in out.iter_mut() {
            *o = self.rs.next(ratio, &mut || src.pop());
        }
        ReadStatus::Ok
    }
}

// ---------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------

fn friendly(what: &str, dev: &str, e: &cpal::Error, input: bool) -> String {
    let privacy = if cfg!(target_os = "windows") {
        " Check Windows Settings > Privacy & security > Microphone and allow desktop apps to use the microphone."
    } else if cfg!(target_os = "macos") {
        " Check System Settings > Privacy & Security > Microphone and allow this app."
    } else {
        " Check that your user may access audio devices."
    };
    let why = match e.kind() {
        ErrorKind::PermissionDenied => {
            format!("permission denied.{}", if input { privacy } else { "" })
        }
        ErrorKind::DeviceBusy => "the device is busy (another app may be using it exclusively).".to_string(),
        ErrorKind::DeviceNotAvailable => "the device is not available (unplugged or disabled?).".to_string(),
        ErrorKind::UnsupportedConfig => format!("the device rejected its default format ({e})."),
        _ => format!("{e}"),
    };
    format!("Cannot open {what} \"{dev}\": {why}")
}

fn find_device(host: &cpal::Host, id: &Option<String>, input: bool) -> Result<Device, String> {
    let what = if input { "input" } else { "output" };
    match id {
        Some(s) => {
            let did =
                s.parse().map_err(|_| format!("Invalid {what} device id \"{s}\"; pick the device again."))?;
            host.device_by_id(&did).ok_or_else(|| {
                format!("The selected {what} device is no longer available. Pick another one.")
            })
        }
        None => {
            if input { host.default_input_device() } else { host.default_output_device() }.ok_or_else(|| {
                if input {
                    "No microphone found. Plug one in or enable it in the system sound settings.".to_string()
                } else {
                    "No audio output device found.".to_string()
                }
            })
        }
    }
}

fn dev_name(d: &Device) -> String {
    d.description().map(|x| x.name().to_string()).unwrap_or_else(|_| "unknown device".into())
}

fn err_handler(
    failed: Option<Arc<AtomicBool>>,
    shared: Arc<Shared>,
) -> impl FnMut(cpal::Error) + Send + 'static {
    move |e| match e.kind() {
        ErrorKind::Xrun => {
            shared.meters.xruns.fetch_add(1, Ordering::Relaxed);
        }
        ErrorKind::DeviceChanged | ErrorKind::RealtimeDenied => {}
        _ => {
            if let Some(f) = &failed {
                f.store(true, Ordering::Relaxed);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------------------

struct MasterCore {
    engine: Engine,
    input: AdaptiveSource<1>,
    in_src: RingFrames<1>,
    mon: Option<Producer<f32>>,
    shared: Arc<Shared>,
    in_blk: [[f32; 1]; BLOCK],
    x: [f32; BLOCK],
    l: [f32; BLOCK],
    r: [f32; BLOCK],
    out: [[f32; 2]; BLOCK],
    pos: usize,
    base_target: usize,
    in_rate: f64,
    ring_cap: usize,
}

impl MasterCore {
    /// Called once per device callback with its duration (s): keeps enough input buffered.
    fn set_callback_frames(&mut self, secs: f64) {
        let want = (self.in_rate * secs * 2.0) as usize + 128;
        self.input.set_target(self.base_target.max(want).min(self.ring_cap / 2));
    }

    fn refill(&mut self) {
        if self.input.read(&mut self.in_src, &mut self.in_blk) == ReadStatus::Underrun {
            self.shared.meters.xruns.fetch_add(1, Ordering::Relaxed);
        }
        for i in 0..BLOCK {
            self.x[i] = self.in_blk[i][0];
        }
        self.engine.process(&self.x, &mut self.l, &mut self.r);
        for i in 0..BLOCK {
            self.out[i] = [self.l[i], self.r[i]];
        }
        if let Some(p) = self.mon.as_mut()
            && p.slots() >= BLOCK * 2
        {
            for f in &self.out {
                let _ = p.push(f[0]);
                let _ = p.push(f[1]);
            }
        }
        self.pos = 0;
    }

    #[inline]
    fn next(&mut self) -> [f32; 2] {
        if self.pos >= BLOCK {
            self.refill();
        }
        let f = self.out[self.pos];
        self.pos += 1;
        f
    }
}

fn build_input<T>(
    dev: &Device,
    cfg: StreamConfig,
    mut prod: Producer<f32>,
    channel: u16,
    on_err: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream, cpal::Error>
where
    T: SizedSample + Send + 'static,
    f32: FromSample<T>,
{
    let ch = (cfg.channels as usize).max(1);
    let mut lp = (cfg.sample_rate > 49_000).then(|| {
        let r = cfg.sample_rate as f32;
        [Biquad::lowpass(21_000.0, 0.54, r), Biquad::lowpass(21_000.0, 1.31, r)]
    });
    dev.build_input_stream(
        cfg,
        move |data: &[T], _| {
            for frame in data.chunks_exact(ch) {
                let mut x = mix_to_mono_t(frame, channel);
                if let Some(lp) = lp.as_mut() {
                    let a = lp[0].process(x);
                    x = lp[1].process(a);
                }
                let _ = prod.push(x);
            }
        },
        on_err,
        None,
    )
}

fn build_master<T>(
    dev: &Device,
    cfg: StreamConfig,
    mut core: MasterCore,
    on_err: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream, cpal::Error>
where
    T: SizedSample + FromSample<f32> + Send + 'static,
{
    let ch = (cfg.channels as usize).max(1);
    let ratio = ENGINE_RATE as f64 / cfg.sample_rate as f64;
    let mut rs = Resampler::<2>::new();
    let out_rate = cfg.sample_rate as f64;
    let mut lp = (cfg.sample_rate < 47_000).then(|| {
        let f = cfg.sample_rate as f32 * 0.45;
        [[Biquad::lowpass(f, 0.54, 48_000.0), Biquad::lowpass(f, 1.31, 48_000.0)]; 2]
    });
    dev.build_output_stream(
        cfg,
        move |data: &mut [T], _| {
            core.set_callback_frames((data.len() / ch) as f64 / out_rate);
            for frame in data.chunks_exact_mut(ch) {
                let [l, r] = rs.next(ratio, &mut || {
                    let mut f = core.next();
                    if let Some(lp) = lp.as_mut() {
                        for (c, v) in f.iter_mut().enumerate() {
                            let a = lp[c][0].process(*v);
                            *v = lp[c][1].process(a);
                        }
                    }
                    f
                });
                write_stereo_frame(l, r, frame);
            }
        },
        on_err,
        None,
    )
}

fn build_monitor<T>(
    dev: &Device,
    cfg: StreamConfig,
    mut src: RingFrames<2>,
    target: usize,
    on_err: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream, cpal::Error>
where
    T: SizedSample + FromSample<f32> + Send + 'static,
{
    let ch = (cfg.channels as usize).max(1);
    let mut ad = AdaptiveSource::<2>::new(ENGINE_RATE as f64, cfg.sample_rate as f64, target);
    let rate_dev = cfg.sample_rate as f64;
    let ring_cap = (ENGINE_RATE as f64 * RING_SECS) as usize * 2;
    let mut buf = [[0.0f32; 2]; CHUNK];
    dev.build_output_stream(
        cfg,
        move |data: &mut [T], _| {
            let cb_src = (data.len() / ch) as f64 * ENGINE_RATE as f64 / rate_dev;
            ad.set_target(target.max((cb_src * 2.0) as usize + 128).min(ring_cap / 2));
            for blk in data.chunks_mut(CHUNK * ch) {
                let n = blk.len() / ch;
                let _ = ad.read(&mut src, &mut buf[..n]);
                for (f, b) in blk.chunks_exact_mut(ch).zip(buf.iter()) {
                    write_stereo_frame(b[0], b[1], f);
                }
            }
        },
        on_err,
        None,
    )
}

macro_rules! dispatch {
    ($fmt:expr, $f:ident, $($arg:expr),*) => {
        match $fmt {
            SampleFormat::F32 => $f::<f32>($($arg),*),
            SampleFormat::I16 => $f::<i16>($($arg),*),
            SampleFormat::U16 => $f::<u16>($($arg),*),
            SampleFormat::I32 => $f::<i32>($($arg),*),
            SampleFormat::U32 => $f::<u32>($($arg),*),
            SampleFormat::I8 => $f::<i8>($($arg),*),
            SampleFormat::U8 => $f::<u8>($($arg),*),
            SampleFormat::I64 => $f::<i64>($($arg),*),
            SampleFormat::U64 => $f::<u64>($($arg),*),
            SampleFormat::F64 => $f::<f64>($($arg),*),
            other => return Err(format!("Unsupported sample format {other}; pick a different device or change its format in the system sound settings.")),
        }
    };
}

pub fn start(cfg: &IoConfig, shared: Arc<Shared>) -> Result<Running, String> {
    let host = cpal::default_host();
    let in_dev = find_device(&host, &cfg.input_id, true)?;
    let out_dev = find_device(&host, &cfg.output_id, false)?;
    let in_name = dev_name(&in_dev);
    let out_name = dev_name(&out_dev);

    let in_def = in_dev.default_input_config().map_err(|e| friendly("microphone", &in_name, &e, true))?;
    let out_def = out_dev.default_output_config().map_err(|e| friendly("output", &out_name, &e, false))?;
    let in_fmt = in_def.sample_format();
    let out_fmt = out_def.sample_format();
    let in_cfg: StreamConfig = in_def.into();
    let out_cfg: StreamConfig = out_def.into();
    let in_rate = in_cfg.sample_rate;

    let failed = Arc::new(AtomicBool::new(false));

    // input ring
    let in_cap = (in_rate as f64 * RING_SECS) as usize;
    let (in_prod, in_cons) = RingBuffer::<f32>::new(in_cap);
    let in_target = (in_rate as f64 * INPUT_TARGET_SECS) as usize;

    // monitor (optional)
    let mut notes = String::new();
    let mut mon_stream: Option<Stream> = None;
    let mut mon_prod: Option<Producer<f32>> = None;
    let out_id = out_dev.id().ok().map(|i| i.to_string());
    let want_mon = match (&cfg.monitor_id, &cfg.output_id) {
        (Some(m), _) if Some(m) == out_id.as_ref() => None,
        (Some(m), Some(o)) if m == o => None,
        (Some(m), _) => Some(m.clone()),
        _ => None,
    };
    if let Some(mid) = want_mon {
        let r = (|| -> Result<(Stream, Producer<f32>, String, u32), String> {
            let dev = find_device(&host, &Some(mid), false)?;
            let name = dev_name(&dev);
            let def = dev.default_output_config().map_err(|e| friendly("monitor", &name, &e, false))?;
            let fmt = def.sample_format();
            let mc: StreamConfig = def.into();
            let cap = (ENGINE_RATE as f64 * RING_SECS) as usize * 2;
            let (p, c) = RingBuffer::<f32>::new(cap);
            let target = (ENGINE_RATE as f64 * MONITOR_TARGET_SECS) as usize;
            let eh = err_handler(Some(failed.clone()), shared.clone());
            let rate = mc.sample_rate;
            let s = (|| {
                dispatch!(fmt, build_monitor, &dev, mc, RingFrames::<2>(c), target, eh)
                    .map_err(|e| friendly("monitor", &name, &e, false))
            })()?;
            Ok((s, p, name, rate))
        })();
        match r {
            Ok((s, p, name, rate)) => {
                mon_stream = Some(s);
                mon_prod = Some(p);
                notes = format!(" (monitor: {name} {rate} Hz)");
            }
            Err(e) => notes = format!(" (monitor unavailable: {e})"),
        }
    }

    let core = MasterCore {
        engine: Engine::new(shared.clone()),
        input: AdaptiveSource::new(in_rate as f64, ENGINE_RATE as f64, in_target),
        in_src: RingFrames::<1>(in_cons),
        mon: mon_prod,
        shared: shared.clone(),
        in_blk: [[0.0; 1]; BLOCK],
        x: [0.0; BLOCK],
        l: [0.0; BLOCK],
        r: [0.0; BLOCK],
        out: [[0.0; 2]; BLOCK],
        pos: BLOCK,
        base_target: in_target,
        in_rate: in_rate as f64,
        ring_cap: in_cap,
    };

    let channel = cfg.input_channel;
    let eh_in = err_handler(Some(failed.clone()), shared.clone());
    let in_stream = dispatch!(in_fmt, build_input, &in_dev, in_cfg, in_prod, channel, eh_in)
        .map_err(|e| friendly("microphone", &in_name, &e, true))?;
    let out_rate = out_cfg.sample_rate;
    let eh_out = err_handler(Some(failed.clone()), shared.clone());
    let out_stream = dispatch!(out_fmt, build_master, &out_dev, out_cfg, core, eh_out)
        .map_err(|e| friendly("output", &out_name, &e, false))?;

    in_stream.play().map_err(|e| friendly("microphone", &in_name, &e, true))?;
    if let Some(m) = &mon_stream
        && let Err(e) = m.play()
    {
        notes = format!(" (monitor unavailable: {e})");
    }
    out_stream.play().map_err(|e| friendly("output", &out_name, &e, false))?;

    let mut streams = vec![in_stream, out_stream];
    if let Some(m) = mon_stream {
        streams.push(m);
    }
    Ok(Running {
        summary: format!("{in_name} {in_rate} Hz -> {out_name} {out_rate} Hz{notes}"),
        failed,
        _streams: streams,
    })
}
