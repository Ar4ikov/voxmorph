//! Parsing and aggregation of `metrics.jsonl` (see `docs/metrics-jsonl.md`).
//!
//! Pure logic without any UI types, so it can be unit tested: line splitting that survives
//! partial writes, per-metric series with restart segments, EMA smoothing, best values,
//! throughput / ETA and a simple trend detector.

use std::collections::BTreeMap;

use serde_json::Value;

// ------------------------------------------------------------------ line splitting

/// Splits a byte stream into complete lines. A trailing line without `\n` stays buffered
/// until the rest of it arrives (training scripts may be caught mid-write).
#[derive(Default, Debug)]
pub struct LineSplitter {
    buf: Vec<u8>,
}

impl LineSplitter {
    /// Upper bound for a single buffered line; anything longer is garbage and is dropped.
    const MAX_LINE: usize = 4 << 20;

    pub fn feed(&mut self, bytes: &[u8]) -> Vec<String> {
        let mut out = Vec::new();
        let mut rest = bytes;
        while let Some(i) = rest.iter().position(|&b| b == b'\n') {
            self.buf.extend_from_slice(&rest[..i]);
            let line = String::from_utf8_lossy(&self.buf).trim_end_matches('\r').to_owned();
            self.buf.clear();
            out.push(line);
            rest = &rest[i + 1..];
        }
        self.buf.extend_from_slice(rest);
        if self.buf.len() > Self::MAX_LINE {
            self.buf.clear();
        }
        out
    }

    /// Bytes of an incomplete last line currently held back.
    pub fn pending(&self) -> usize {
        self.buf.len()
    }

    pub fn reset(&mut self) {
        self.buf.clear();
    }
}

// ------------------------------------------------------------------ records

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    /// Restart segment the point belongs to (0 for the first run, +1 per restart).
    pub seg: usize,
    pub step: f64,
    /// Unix seconds.
    pub t: f64,
    pub v: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Series {
    pub points: Vec<Point>,
}

impl Series {
    pub fn last(&self) -> Option<&Point> {
        self.points.last()
    }

    /// Points of one restart segment.
    pub fn segment(&self, seg: usize) -> impl Iterator<Item = &Point> {
        self.points.iter().filter(move |p| p.seg == seg)
    }

    /// Best value over all points: `(step, value)`.
    pub fn best(&self, higher_is_better: bool) -> Option<(f64, f64)> {
        let mut best: Option<&Point> = None;
        for p in &self.points {
            if !p.v.is_finite() {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => {
                    if higher_is_better {
                        p.v > b.v
                    } else {
                        p.v < b.v
                    }
                }
            };
            if better {
                best = Some(p);
            }
        }
        best.map(|p| (p.step, p.v))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Start,
    Checkpoint,
    Export,
    Done,
    Error,
    Other,
}

impl EventKind {
    fn parse(s: &str) -> Self {
        match s {
            "start" => Self::Start,
            "checkpoint" => Self::Checkpoint,
            "export" => Self::Export,
            "done" => Self::Done,
            "error" => Self::Error,
            _ => Self::Other,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Checkpoint => "checkpoint",
            Self::Export => "export",
            Self::Done => "done",
            Self::Error => "error",
            Self::Other => "event",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Event {
    pub kind: EventKind,
    /// Raw `event` string (useful for [`EventKind::Other`]).
    pub name: String,
    pub seg: usize,
    pub step: f64,
    pub t: f64,
    pub path: Option<String>,
    pub message: Option<String>,
}

impl Event {
    /// One-line human description.
    pub fn describe(&self) -> String {
        let mut s = format!("{} @ step {}", self.name, self.step as i64);
        if let Some(p) = &self.path {
            s.push_str(": ");
            s.push_str(p);
        }
        if let Some(m) = &self.message {
            s.push_str(": ");
            s.push_str(m);
        }
        s
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trend {
    Improving,
    Plateau,
    Worsening,
    /// Not enough points.
    Unknown,
}

impl Trend {
    pub fn label(self) -> &'static str {
        match self {
            Trend::Improving => "improving",
            Trend::Plateau => "plateau",
            Trend::Worsening => "worsening",
            Trend::Unknown => "-",
        }
    }
}

/// Metrics where a larger value is better (similarities, accuracies, scores).
pub fn higher_is_better(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["sim", "acc", "score", "f1", "psnr", "snr", "mos", "pesq", "stoi", "auc", "precision", "recall"]
        .iter()
        .any(|k| n.contains(k))
        && !n.contains("dist")
}

// ------------------------------------------------------------------ run aggregate

/// Everything parsed from one `metrics.jsonl`.
#[derive(Clone, Debug, Default)]
pub struct RunData {
    /// Training losses (`loss` map), one series per key.
    pub loss: BTreeMap<String, Series>,
    /// Validation metrics (`val` map).
    pub val: BTreeMap<String, Series>,
    /// Learning rate.
    pub lr: Series,
    pub events: Vec<Event>,
    /// `config` of the latest `start` event.
    pub config: Option<Value>,
    /// Current restart segment (number of restarts seen).
    pub segment: usize,
    /// First timestamp in the file.
    pub t0: Option<f64>,
    /// Timestamp of the latest segment's first record.
    pub seg_t0: Option<f64>,
    pub last_t: Option<f64>,
    pub last_step: Option<f64>,
    pub epoch: Option<f64>,
    /// Lines parsed successfully / rejected.
    pub lines: usize,
    pub bad_lines: usize,
    pub last_bad: Option<String>,
    /// `(t, step)` of the current segment, used for throughput.
    progress: Vec<(f64, f64)>,
}

fn num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

impl RunData {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.lines == 0
    }

    /// Feed many lines; returns the number of rejected ones.
    pub fn push_lines<S: AsRef<str>>(&mut self, lines: impl IntoIterator<Item = S>) -> usize {
        let mut bad = 0;
        for l in lines {
            if self.push_line(l.as_ref()).is_err() {
                bad += 1;
            }
        }
        bad
    }

    /// Parse one line. Blank lines are ignored; malformed ones are counted and reported.
    pub fn push_line(&mut self, line: &str) -> Result<(), String> {
        let line = line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() {
            return Ok(());
        }
        let r = self.parse(line);
        match &r {
            Ok(()) => self.lines += 1,
            Err(e) => {
                self.bad_lines += 1;
                let mut snippet: String = line.chars().take(60).collect();
                if snippet.len() < line.len() {
                    snippet.push_str("...");
                }
                self.last_bad = Some(format!("{e}: {snippet}"));
            }
        }
        r
    }

    fn parse(&mut self, line: &str) -> Result<(), String> {
        let v: Value = serde_json::from_str(line).map_err(|e| format!("bad JSON ({e})"))?;
        let obj = v.as_object().ok_or("not a JSON object")?;
        let step = obj.get("step").and_then(num).ok_or("missing \"step\"")?;
        let t = obj.get("t").and_then(num).or(self.last_t).unwrap_or(0.0);
        if !step.is_finite() || !t.is_finite() {
            return Err("non-finite step/t".into());
        }
        let event = obj.get("event").and_then(Value::as_str);

        // Restart detection: the step went backwards, or a new `start` after other records.
        let restarted = match self.last_step {
            Some(last) => step < last || (event == Some("start") && self.lines > 0),
            None => false,
        };
        if restarted {
            self.segment += 1;
            self.progress.clear();
            self.seg_t0 = Some(t);
        }
        if self.t0.is_none() {
            self.t0 = Some(t);
        }
        if self.seg_t0.is_none() {
            self.seg_t0 = Some(t);
        }
        self.last_t = Some(t);
        self.last_step = Some(step);
        let seg = self.segment;
        let pt = |v: f64| Point { seg, step, t, v };

        if let Some(e) = obj.get("epoch").and_then(num) {
            self.epoch = Some(e);
        }
        if let Some(lr) = obj.get("lr").and_then(num) {
            self.lr.points.push(pt(lr));
        }
        for (field, map) in [("loss", &mut self.loss), ("val", &mut self.val)] {
            match obj.get(field) {
                Some(Value::Object(m)) => {
                    for (k, x) in m {
                        if let Some(x) = num(x) {
                            map.entry(k.clone()).or_default().points.push(pt(x));
                        }
                    }
                }
                // A bare number is accepted as the "total" series.
                Some(x) => {
                    if let Some(x) = num(x) {
                        map.entry("total".into()).or_default().points.push(pt(x));
                    }
                }
                None => {}
            }
        }
        if let Some(name) = event {
            let kind = EventKind::parse(name);
            if kind == EventKind::Start {
                if let Some(c) = obj.get("config") {
                    self.config = Some(c.clone());
                }
            }
            let s = |k: &str| obj.get(k).and_then(Value::as_str).map(str::to_owned);
            self.events.push(Event {
                kind,
                name: name.to_owned(),
                seg,
                step,
                t,
                path: s("path"),
                message: s("message").or_else(|| s("error")),
            });
        }
        if self.progress.last().is_none_or(|&(_, s)| step > s) {
            self.progress.push((t, step));
            if self.progress.len() > 4096 {
                self.progress.drain(..2048);
            }
        }
        Ok(())
    }

    /// Total planned steps from the `start` event config (`steps`, `total_steps`, `max_steps`,
    /// also looked up inside a nested `train` / `training` object).
    pub fn total_steps(&self) -> Option<f64> {
        let c = self.config.as_ref()?;
        let keys = ["steps", "total_steps", "max_steps", "num_steps", "train_steps"];
        let find = |o: &Value| keys.iter().find_map(|k| o.get(*k).and_then(num)).filter(|s| *s > 0.0);
        find(c).or_else(|| ["train", "training"].iter().find_map(|k| c.get(*k).and_then(find)))
    }

    /// Recent throughput of the current segment (steps per second), over the last `window_s`
    /// seconds of records (at least two records).
    pub fn steps_per_sec(&self) -> Option<f64> {
        steps_per_sec(&self.progress, 120.0)
    }

    /// Seconds left until `total_steps`, from the recent throughput.
    pub fn eta_secs(&self) -> Option<f64> {
        let total = self.total_steps()?;
        let cur = self.last_step?;
        if self.is_done() {
            return Some(0.0);
        }
        eta(cur, total, self.steps_per_sec()?)
    }

    /// Wall time from the first record to the latest one.
    pub fn elapsed(&self) -> Option<f64> {
        Some(self.last_t? - self.t0?)
    }

    /// Fraction of planned steps done, if the total is known.
    pub fn progress(&self) -> Option<f64> {
        Some((self.last_step? / self.total_steps()?).clamp(0.0, 1.0))
    }

    pub fn last_event(&self) -> Option<&Event> {
        self.events.last()
    }

    /// The latest segment ended with `done`.
    pub fn is_done(&self) -> bool {
        self.events.iter().rev().find(|e| e.seg == self.segment).is_some_and(|e| e.kind == EventKind::Done)
    }

    pub fn errors(&self) -> impl Iterator<Item = &Event> {
        self.events.iter().filter(|e| e.kind == EventKind::Error)
    }

    /// Model files announced by `export` events (paths as written, usually relative to the run).
    pub fn exports(&self) -> impl Iterator<Item = &Event> {
        self.events.iter().filter(|e| e.kind == EventKind::Export && e.path.is_some())
    }
}

/// Steps per second over the trailing `window_s` seconds of `(t, step)` samples.
pub fn steps_per_sec(progress: &[(f64, f64)], window_s: f64) -> Option<f64> {
    let &(t1, s1) = progress.last()?;
    let mut first = None;
    for &(t, s) in progress.iter().rev().skip(1) {
        first = Some((t, s));
        if t1 - t >= window_s {
            break;
        }
    }
    let (t0, s0) = first?;
    let dt = t1 - t0;
    if dt <= 0.0 || s1 <= s0 {
        return None;
    }
    Some((s1 - s0) / dt)
}

/// Seconds to go from `current` to `total` at `rate` steps/s.
pub fn eta(current: f64, total: f64, rate: f64) -> Option<f64> {
    if rate <= 0.0 || !rate.is_finite() {
        return None;
    }
    Some(((total - current).max(0.0)) / rate)
}

/// Exponential moving average, TensorBoard style (`smoothing` in 0..1, 0 = raw), with the start-up
/// bias corrected so the curve does not begin at zero.
pub fn ema(values: &[f64], smoothing: f64) -> Vec<f64> {
    let a = smoothing.clamp(0.0, 0.999);
    if a <= 0.0 {
        return values.to_vec();
    }
    let mut out = Vec::with_capacity(values.len());
    let mut acc = 0.0;
    let mut w = 0.0;
    for &v in values {
        if !v.is_finite() {
            out.push(if w > 0.0 { acc / w } else { v });
            continue;
        }
        acc = acc * a + (1.0 - a) * v;
        w = w * a + (1.0 - a);
        out.push(acc / w);
    }
    out
}

/// Trend of the last `n` points `(x, y)` from the slope of a least-squares line, relative to the
/// mean magnitude: a change of less than `tol` (e.g. 0.02 = 2 %) across the window is a plateau.
pub fn trend(points: &[(f64, f64)], n: usize, higher_is_better: bool, tol: f64) -> Trend {
    let pts: Vec<(f64, f64)> =
        points.iter().rev().take(n).copied().filter(|(x, y)| x.is_finite() && y.is_finite()).collect();
    if pts.len() < 4 {
        return Trend::Unknown;
    }
    let k = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / k;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / k;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return Trend::Unknown;
    }
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let slope = sxy / sxx;
    let span =
        pts.iter().map(|p| p.0).fold(f64::MIN, f64::max) - pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
    let scale = pts.iter().map(|p| p.1.abs()).sum::<f64>() / k;
    if scale <= 1e-12 {
        return Trend::Plateau;
    }
    let rel = slope * span / scale;
    let rel = if higher_is_better { -rel } else { rel };
    if rel < -tol {
        Trend::Improving
    } else if rel > tol {
        Trend::Worsening
    } else {
        Trend::Plateau
    }
}

/// Trend of a series' current segment (last 20 points, 2 % tolerance).
pub fn series_trend(s: &Series, seg: usize, higher_is_better: bool) -> Trend {
    let pts: Vec<(f64, f64)> = s.segment(seg).map(|p| (p.step, p.v)).collect();
    trend(&pts, 20, higher_is_better, 0.02)
}

/// `1h 05m`, `3m 12s`, `42s`.
pub fn fmt_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "-".into();
    }
    let s = secs.round() as u64;
    let (d, h, m, sec) = (s / 86400, (s / 3600) % 24, (s / 60) % 60, s % 60);
    if d > 0 {
        format!("{d}d {h:02}h")
    } else if h > 0 {
        format!("{h}h {m:02}m")
    } else if m > 0 {
        format!("{m}m {sec:02}s")
    } else {
        format!("{sec}s")
    }
}

/// Compact number formatting for metric values.
pub fn fmt_value(v: f64) -> String {
    let a = v.abs();
    if !v.is_finite() {
        format!("{v}")
    } else if a == 0.0 {
        "0".into()
    } else if !(1e-3..1e5).contains(&a) {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else if a >= 1.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.4}")
    }
}
