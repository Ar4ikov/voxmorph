//! Engine side of the AI voice and its inference worker thread.
//!
//! ```text
//! audio callback (48 kHz)            worker thread
//!   gated voice --> [in ring] -->  resample 48k -> model rate, run blocks,
//!                                  resample back -> [out ring] --> wet voice
//! ```
//! The audio callback never allocates, locks or runs inference. A reset handshake
//! (`reset_req` / `reset_ack`) flushes both rings on model swaps and when the AI mode is
//! (re)entered, so the delay is always exactly the reported latency.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread::Thread;
use std::time::{Duration, Instant};

use rtrb::{Consumer, Producer, RingBuffer};

use super::{AiShared, StreamRunner};
use crate::ENGINE_RATE;
use crate::dsp::util::{Smooth, db_to_lin, tc_coeff};
use crate::params::AiSettings;
use crate::resample::Resampler;

const RING: usize = 1 << 15;
/// Longest dry delay (latency compensation of the original voice in the mix).
const DRY_MAX: usize = 1 << 16;
/// Offline mode gives up waiting for the worker after this long (worker died / hung).
const OFFLINE_TIMEOUT: Duration = Duration::from_secs(10);

/// Atomics shared by the engine stage and its worker.
struct Link {
    reset_req: AtomicU64,
    reset_ack: AtomicU64,
    /// Samples the engine pushed since the last reset.
    fed: AtomicU64,
    /// Samples the worker fully handled since the last reset (their output is in the out ring).
    consumed: AtomicU64,
    pitch: AtomicU32,
    stop: AtomicBool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Not in AI mode / no model: next active block starts a reset.
    Off,
    Resetting,
    Running,
}

/// The engine-owned half of the AI runtime. `process` is real-time safe.
/// Callback size the base margin already covers (10 ms, the common WASAPI / CoreAudio period).
const ENGINE_BLOCK_HINT: usize = 480;

pub struct AiStage {
    ai: Arc<AiShared>,
    link: Arc<Link>,
    worker: Thread,
    to_worker: Producer<f32>,
    from_worker: Consumer<f32>,
    state: State,
    generation: u64,
    offline: bool,
    fed: u64,
    silence: usize,
    prime: usize,
    delay: usize,
    dry: Box<[f32]>,
    dry_pos: usize,
    wet_gain: Smooth,
    mix: Smooth,
    starving: bool,
    /// largest audio callback seen (frames); 0 until the first one
    max_callback: usize,
    /// model generation `max_callback` was applied to
    cb_generation: u64,
}

impl Drop for AiStage {
    fn drop(&mut self) {
        // never join: the worker may be inside an inference call; it exits on its own
        self.link.stop.store(true, Ordering::Release);
        self.worker.unpark();
    }
}

impl AiStage {
    pub fn new(ai: Arc<AiShared>) -> Self {
        let (to_worker, worker_in) = RingBuffer::new(RING);
        let (worker_out, from_worker) = RingBuffer::new(RING);
        let link = Arc::new(Link {
            reset_req: AtomicU64::new(0),
            reset_ack: AtomicU64::new(0),
            fed: AtomicU64::new(0),
            consumed: AtomicU64::new(0),
            pitch: AtomicU32::new(0),
            stop: AtomicBool::new(false),
        });
        let w = Worker::new(ai.clone(), link.clone(), worker_in, worker_out);
        let handle = std::thread::Builder::new()
            .name("voxmorph-ai".into())
            .spawn(move || w.run())
            .expect("cannot start the AI worker thread");
        Self {
            ai,
            link,
            worker: handle.thread().clone(),
            to_worker,
            from_worker,
            state: State::Off,
            generation: u64::MAX,
            offline: false,
            fed: 0,
            silence: 0,
            prime: 0,
            delay: 0,
            dry: vec![0.0; DRY_MAX].into_boxed_slice(),
            dry_pos: 0,
            wet_gain: Smooth::new(1.0),
            mix: Smooth::new(1.0),
            starving: false,
            max_callback: 0,
            cb_generation: u64::MAX,
        }
    }

    /// Tell the stage how many frames the audio device delivers per callback. The worker only
    /// gets new input once per callback, so the margin must hold at least one callback on top
    /// of the model's own margin: grow it right away instead of after a series of dropouts.
    pub fn note_callback(&mut self, frames: usize) {
        let generation = self.ai.generation();
        if generation != self.cb_generation {
            // a new model starts from its own base margin: apply the callback size again
            self.cb_generation = generation;
            self.max_callback = 0;
        }
        if frames <= self.max_callback || self.offline {
            return;
        }
        self.max_callback = frames;
        if !self.ai.has_model() || self.ai.offline() {
            return;
        }
        let base = self.ai.base_margin();
        let need = (base + frames.saturating_sub(ENGINE_BLOCK_HINT)).div_ceil(128) * 128;
        let before = self.ai.margin();
        if need > before {
            let after = self.ai.grow_margin(need - before);
            if self.state != State::Off && after > before {
                self.silence += after - before;
                let (prime, total) = self.ai.delays();
                self.prime = prime;
                self.delay = total.min(DRY_MAX - 1);
            }
        }
    }

    /// Call for every block the engine is not in AI mode: the next AI block starts afresh.
    pub fn deactivate(&mut self) {
        self.state = State::Off;
    }

    /// Convert one engine block (any length <= ring size). With no model the voice passes
    /// through unchanged. Returns `true` on an underrun (worker too slow).
    pub fn process(&mut self, x: &[f32], y: &mut [f32], s: &AiSettings) -> bool {
        let n = x.len();
        let generation = self.ai.generation();
        if !self.ai.has_model() {
            y[..n].copy_from_slice(x);
            self.state = State::Off;
            self.generation = generation;
            return false;
        }
        if generation != self.generation || self.state == State::Off {
            self.generation = generation;
            self.offline = self.ai.offline();
            let (prime, total) = self.ai.delays();
            self.prime = prime;
            self.delay = total.min(DRY_MAX - 1);
            self.link.reset_req.fetch_add(1, Ordering::AcqRel);
            self.state = State::Resetting;
            self.worker.unpark();
        }
        if self.state == State::Resetting {
            let req = self.link.reset_req.load(Ordering::Acquire);
            if self.offline {
                let t0 = Instant::now();
                while self.link.reset_ack.load(Ordering::Acquire) != req && t0.elapsed() < OFFLINE_TIMEOUT {
                    self.worker.unpark();
                    std::thread::yield_now();
                }
            }
            if self.link.reset_ack.load(Ordering::Acquire) == req {
                // everything still in the out ring predates the reset
                let stale = self.from_worker.slots();
                if let Ok(c) = self.from_worker.read_chunk(stale) {
                    c.commit_all();
                }
                self.fed = 0;
                self.silence = self.prime;
                self.starving = false;
                self.state = State::Running;
            }
        }

        let running = self.state == State::Running;
        if running {
            let k = n.min(self.to_worker.slots());
            if let Ok(mut c) = self.to_worker.write_chunk(k) {
                let (a, b) = c.as_mut_slices();
                let split = a.len();
                a.copy_from_slice(&x[..split]);
                b.copy_from_slice(&x[split..k]);
                c.commit_all();
            }
            self.fed += k as u64;
            self.link.fed.store(self.fed, Ordering::Release);
            self.link.pitch.store(s.pitch.to_bits(), Ordering::Relaxed);
            self.worker.unpark();

            let need = n.saturating_sub(self.silence);
            if self.offline && need > 0 {
                let t0 = Instant::now();
                while self.from_worker.slots() < need
                    && self.link.consumed.load(Ordering::Acquire) < self.fed
                    && t0.elapsed() < OFFLINE_TIMEOUT
                {
                    std::thread::yield_now();
                }
            } else if !self.offline {
                // after an underrun the late data piles up: drop the excess so latency stays put
                let fill = self.from_worker.slots();
                let cap = self.prime + self.ai.prime.load(Ordering::Relaxed) + 256;
                if fill > cap {
                    if let Ok(c) = self.from_worker.read_chunk(fill - self.prime) {
                        c.commit_all();
                    }
                }
            }
        }

        let level = db_to_lin(s.level_db.clamp(-60.0, 24.0));
        let mix_t = s.mix.clamp(0.0, 1.0);
        let coef = tc_coeff(20.0, ENGINE_RATE as f32);
        let mut missing = 0usize;
        for k in 0..n {
            self.dry[self.dry_pos] = x[k];
            let di = (self.dry_pos + DRY_MAX - self.delay) % DRY_MAX;
            let dry = self.dry[di];
            self.dry_pos = (self.dry_pos + 1) % DRY_MAX;
            let wet = if !running {
                0.0
            } else if self.silence > 0 {
                self.silence -= 1;
                0.0
            } else {
                match self.from_worker.pop() {
                    Ok(v) => v,
                    Err(_) => {
                        missing += 1;
                        0.0
                    }
                }
            };
            let g = self.wet_gain.step(level, coef);
            let m = self.mix.step(mix_t, coef);
            y[k] = wet * g * m + dry * (1.0 - m);
        }
        let underrun = missing > 0;
        if underrun && !self.offline {
            // The device delivers bigger bursts than the margin covers. The late samples are
            // still coming, so the stream is now `missing` samples later: make that the new
            // latency (rounded up to whole engine blocks with extra silence) instead of
            // dropping them and underrunning again on the next burst.
            let grow = missing.div_ceil(128) * 128;
            let before = self.ai.margin();
            let after = self.ai.grow_margin(grow);
            if after > before {
                self.silence += (after - before).saturating_sub(missing);
                let (prime, total) = self.ai.delays();
                self.prime = prime;
                self.delay = total.min(DRY_MAX - 1);
            }
        }
        // count each underrun episode once
        let new_xrun = underrun && !self.starving;
        self.starving = underrun;
        new_xrun
    }
}

// ------------------------------------------------------------------- worker

struct Worker {
    ai: Arc<AiShared>,
    link: Arc<Link>,
    input: Consumer<f32>,
    output: Producer<f32>,
    ack: u64,
    runner: Option<StreamRunner>,
    down: Resampler<1>,
    up: Resampler<1>,
    ratio_down: f64,
    ratio_up: f64,
    resample: bool,
    block_in: Vec<f32>,
    block_out: Vec<f32>,
    pending: VecDeque<f32>,
    consumed: u64,
}

impl Worker {
    fn new(ai: Arc<AiShared>, link: Arc<Link>, input: Consumer<f32>, output: Producer<f32>) -> Self {
        Self {
            ai,
            link,
            input,
            output,
            ack: 0,
            runner: None,
            down: Resampler::new(),
            up: Resampler::new(),
            ratio_down: 1.0,
            ratio_up: 1.0,
            resample: false,
            block_in: Vec::new(),
            block_out: Vec::new(),
            pending: VecDeque::new(),
            consumed: 0,
        }
    }

    fn run(mut self) {
        raise_thread_priority();
        loop {
            if self.link.stop.load(Ordering::Acquire) || self.input.is_abandoned() {
                return;
            }
            let req = self.link.reset_req.load(Ordering::Acquire);
            if req != self.ack {
                self.reset();
                self.ack = req;
                self.link.reset_ack.store(req, Ordering::Release);
            }
            let worked = self.pump();
            if !worked {
                std::thread::park_timeout(Duration::from_millis(2));
            }
        }
    }

    fn reset(&mut self) {
        let stale = self.input.slots();
        if let Ok(c) = self.input.read_chunk(stale) {
            c.commit_all();
        }
        self.consumed = 0;
        self.link.consumed.store(0, Ordering::Release);
        self.down = Resampler::new();
        self.up = Resampler::new();
        self.block_in.clear();
        self.pending.clear();
        // the same model keeps its runner (just zero the state); a new one gets a new runner
        let model = self.ai.model();
        let same = matches!((&self.runner, &model), (Some(r), Some(m)) if Arc::ptr_eq(r.model(), m));
        if same {
            if let Some(r) = self.runner.as_mut() {
                r.reset();
            }
        } else {
            self.runner = None;
            if let Some(m) = model {
                match m.runner() {
                    Ok(r) => self.runner = Some(r),
                    Err(e) => self.ai.set_error(Some(e)),
                }
            }
        }
        if let Some(r) = &self.runner {
            let sr = r.model().meta.sample_rate as f64;
            let er = ENGINE_RATE as f64;
            self.resample = r.model().meta.sample_rate != ENGINE_RATE;
            self.ratio_down = er / sr;
            self.ratio_up = sr / er;
            self.block_in.reserve(r.block());
            self.block_out.resize(r.block(), 0.0);
        }
    }

    /// Move as much audio as possible through the model. Returns whether anything happened.
    fn pump(&mut self) -> bool {
        let mut worked = false;
        loop {
            let avail = self.input.slots();
            if avail == 0 {
                break;
            }
            let Some(runner) = self.runner.as_mut() else {
                // model failed to start: keep the stream flowing with silence
                let k = avail.min(self.output.slots());
                if k == 0 {
                    break;
                }
                if let Ok(c) = self.input.read_chunk(k) {
                    c.commit_all();
                }
                for _ in 0..k {
                    let _ = self.output.push(0.0);
                }
                self.consumed += k as u64;
                self.link.consumed.store(self.consumed, Ordering::Release);
                worked = true;
                continue;
            };
            let block = runner.block();
            // fill the model-rate block from the input ring
            let before = avail;
            if self.resample {
                let need_src = self.ratio_down.ceil() as usize;
                while self.block_in.len() < block && self.input.slots() >= need_src {
                    let input = &mut self.input;
                    let v = self.down.next(self.ratio_down, &mut || [input.pop().unwrap_or(0.0)]);
                    self.block_in.push(v[0]);
                }
            } else {
                while self.block_in.len() < block {
                    match self.input.pop() {
                        Ok(v) => self.block_in.push(v),
                        Err(_) => break,
                    }
                }
            }
            let used = before - self.input.slots();
            if self.block_in.len() == block {
                let pitch = f32::from_bits(self.link.pitch.load(Ordering::Relaxed));
                let t0 = Instant::now();
                let r = runner.process(&self.block_in, pitch, &mut self.block_out);
                self.ai.stats.record(t0.elapsed().as_nanos() as u64);
                if let Err(e) = r {
                    self.ai.set_error(Some(e));
                    self.block_out.fill(0.0);
                }
                self.pending.extend(self.block_out.iter().copied());
                self.block_in.clear();
            }
            // back to 48 kHz
            if self.resample {
                let need = self.ratio_up.ceil() as usize;
                while self.pending.len() >= need && self.output.slots() > 0 {
                    let pending = &mut self.pending;
                    let v = self.up.next(self.ratio_up, &mut || [pending.pop_front().unwrap_or(0.0)]);
                    let _ = self.output.push(v[0]);
                }
            } else {
                while self.output.slots() > 0 {
                    match self.pending.pop_front() {
                        Some(v) => {
                            let _ = self.output.push(v);
                        }
                        None => break,
                    }
                }
            }
            self.consumed += used as u64;
            self.link.consumed.store(self.consumed, Ordering::Release);
            if used == 0 {
                break;
            }
            worked = true;
        }
        worked
    }
}

/// The inference worker must not be preempted by the UI or other programs while a block is
/// due: run it above normal priority (the audio callback itself already runs at real-time
/// priority). Best effort; silently ignored where not permitted.
fn raise_thread_priority() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
}
