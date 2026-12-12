//! Live tail of a growing `metrics.jsonl` on a background thread.
//!
//! The file is polled (every ~0.5 s) instead of watched, which also works for files synced from
//! a remote machine. Truncation or replacement of the file restarts reading from the top.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, SystemTime};

use super::metrics::LineSplitter;

#[derive(Debug, PartialEq)]
pub enum TailMsg {
    /// The file was truncated or replaced: drop everything parsed so far.
    Reset,
    /// New complete lines.
    Lines(Vec<String>),
    /// The file does not exist (yet).
    Missing,
}

/// Incremental reader state (synchronous, so it is easy to test).
#[derive(Default)]
pub struct TailState {
    offset: u64,
    created: Option<SystemTime>,
    splitter: LineSplitter,
    missing: bool,
}

impl TailState {
    /// Read whatever was appended since the last call.
    pub fn poll(&mut self, path: &Path) -> Vec<TailMsg> {
        let mut out = Vec::new();
        let mut f = match File::open(path) {
            Ok(f) => f,
            Err(_) => {
                if !self.missing {
                    self.missing = true;
                    // Deleted: whatever appears next is a new file, read it from the top.
                    self.offset = 0;
                    self.created = None;
                    self.splitter.reset();
                    out.push(TailMsg::Missing);
                }
                return out;
            }
        };
        self.missing = false;
        let Ok(meta) = f.metadata() else { return out };
        let len = meta.len();
        let created = meta.created().ok();
        let replaced =
            self.offset > 0 && created.is_some() && self.created.is_some() && created != self.created;
        if len < self.offset || replaced {
            self.offset = 0;
            self.splitter.reset();
            out.push(TailMsg::Reset);
        }
        self.created = created;
        if len == self.offset {
            return out;
        }
        if f.seek(SeekFrom::Start(self.offset)).is_err() {
            return out;
        }
        // Read at most 64 MiB per poll so a huge file cannot stall the thread for long.
        let want = (len - self.offset).min(64 << 20);
        let mut buf = Vec::with_capacity(want as usize);
        if let Ok(n) = (&mut f).take(want).read_to_end(&mut buf) {
            self.offset += n as u64;
            let lines = self.splitter.feed(&buf[..n]);
            if !lines.is_empty() {
                out.push(TailMsg::Lines(lines));
            }
        }
        out
    }
}

/// Background tail thread; stops when dropped.
pub struct Tailer {
    pub path: PathBuf,
    pub rx: Receiver<TailMsg>,
    stop: Arc<AtomicBool>,
}

impl Tailer {
    /// Start tailing `path`; `wake` is called whenever new data arrived (e.g. request a repaint).
    pub fn spawn(path: PathBuf, wake: impl Fn() + Send + 'static) -> Self {
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (p, s) = (path.clone(), stop.clone());
        std::thread::Builder::new()
            .name("lab-tail".into())
            .spawn(move || run(p, s, tx, wake))
            .expect("spawn tail thread");
        Self { path, rx, stop }
    }

    /// All messages received so far (never blocks).
    pub fn drain(&self) -> Vec<TailMsg> {
        self.rx.try_iter().collect()
    }
}

impl Drop for Tailer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn run(path: PathBuf, stop: Arc<AtomicBool>, tx: Sender<TailMsg>, wake: impl Fn()) {
    let mut st = TailState::default();
    while !stop.load(Ordering::Relaxed) {
        let msgs = st.poll(&path);
        let got = !msgs.is_empty();
        for m in msgs {
            if tx.send(m).is_err() {
                return;
            }
        }
        if got {
            wake();
        }
        for _ in 0..5 {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}
