//! Training Lab: a separate window that runs / watches model training (`metrics.jsonl`,
//! see `docs/metrics-jsonl.md`) with live charts, and hands finished models to the app.
//!
//! * [`metrics`] - parser / aggregator (series, EMA, best, ETA, trend), no UI.
//! * [`tail`] - background tail of a growing `metrics.jsonl`.
//! * [`process`] - local training process (python) with captured output.
//! * [`models`] - `.vxm` files of a run and their `meta.json`.
//! * [`demo`] - synthetic run generator (screenshots, `examples/fake_training.rs`, tests).

pub mod charts;
pub mod demo;
pub mod metrics;
pub mod models;
pub mod process;
mod recent;
pub mod tail;

use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke};

use charts::{ChartOpts, Item, PALETTE, XAxis};
use metrics::{EventKind, RunData, Trend, fmt_duration, fmt_value, higher_is_better, series_trend};
use models::ModelEntry;
use process::{SharedLog, TrainProcess};
use tail::{TailMsg, Tailer};

use crate::gui::theme::*;
use crate::gui::widgets::{caption, card, hint, segmented, status_dot, toggle};

const TITLE: &str = "VoxMorph Training Lab";

/// An opened run (a directory with `metrics.jsonl`, or the file itself).
struct Run {
    metrics: PathBuf,
    dir: PathBuf,
    data: RunData,
    tail: Tailer,
    last_data: Option<Instant>,
    missing: bool,
}

struct LaunchForm {
    python: String,
    script: String,
    dataset: String,
    out: String,
    steps: u32,
    batch: u32,
    extra: String,
}

impl Default for LaunchForm {
    fn default() -> Self {
        Self {
            python: String::new(),
            script: process::default_script().map(|p| p.display().to_string()).unwrap_or_default(),
            dataset: String::new(),
            out: String::new(),
            steps: 12000,
            batch: 16,
            extra: String::new(),
        }
    }
}

impl LaunchForm {
    fn args(&self) -> Vec<String> {
        let mut a = vec![self.script.clone()];
        if !self.dataset.is_empty() {
            a.extend(["--data".into(), self.dataset.clone()]);
        }
        if !self.out.is_empty() {
            a.extend(["--out".into(), self.out.clone()]);
        }
        a.extend(["--steps".into(), self.steps.to_string(), "--batch".into(), self.batch.to_string()]);
        a.extend(process::split_args(&self.extra));
        a
    }
}

pub struct Lab {
    /// Window visibility.
    pub open: bool,
    model_to_load: Option<PathBuf>,
    initialized: bool,
    /// Draw over the main window instead of a separate OS window (README screenshot).
    embedded: bool,
    /// Remember recent runs on disk.
    persist: bool,
    run: Option<Run>,
    recent: Vec<PathBuf>,
    opts: ChartOpts,
    form: LaunchForm,
    proc: Option<TrainProcess>,
    log: SharedLog,
    console_open: bool,
    python_rx: Option<Receiver<Vec<String>>>,
    pythons: Vec<String>,
    models: Vec<ModelEntry>,
    models_scan: Option<(Instant, usize)>,
    selected_model: Option<PathBuf>,
    status: Option<(String, bool)>,
    launch_open: bool,
}

impl Default for Lab {
    fn default() -> Self {
        Self {
            open: false,
            model_to_load: None,
            initialized: false,
            embedded: false,
            persist: true,
            run: None,
            recent: Vec::new(),
            opts: ChartOpts::default(),
            form: LaunchForm::default(),
            proc: None,
            log: SharedLog::default(),
            console_open: false,
            python_rx: None,
            pythons: Vec::new(),
            models: Vec::new(),
            models_scan: None,
            selected_model: None,
            status: None,
            launch_open: true,
        }
    }
}

impl Lab {
    /// Draw the lab window (a separate OS window / viewport) when `open`.
    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        self.init(ctx);
        self.pump(ctx);
        if self.embedded {
            let rect = ctx.content_rect();
            egui::Area::new(egui::Id::unique("lab_embedded"))
                .order(egui::Order::Foreground)
                .fixed_pos(rect.min)
                .show(ctx, |ui| {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                        ui.painter().rect_filled(rect, 0.0, BG);
                        ui.set_min_size(rect.size());
                        self.ui(ui);
                    });
                });
            return;
        }
        let vb = egui::ViewportBuilder::default()
            .with_title(TITLE)
            .with_inner_size([1280.0, 880.0])
            .with_min_inner_size([860.0, 560.0]);
        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("voxmorph_training_lab"),
            vb,
            |ui, _class| {
                if ui.ctx().input(|i| i.viewport().close_requested()) {
                    self.open = false;
                }
                self.ui(ui);
            },
        );
        if self.proc.is_some() || self.run.is_some() {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    /// A model the user asked to load into VoxMorph ("Use this model").
    pub fn take_model_to_load(&mut self) -> Option<PathBuf> {
        self.model_to_load.take()
    }

    /// Open the lab over the main window with a synthetic run (for `--screenshot --tab lab`).
    pub fn show_demo_embedded(&mut self) {
        self.embedded = true;
        self.persist = false;
        self.open = true;
        self.form.dataset = "datasets/my_voice".into();
        self.form.out = "runs/my_voice".into();
        if self.form.script.is_empty() {
            self.form.script = "training/train.py".into();
        }
        self.form.python = ".venv/Scripts/python.exe".into();
        self.pythons = vec![self.form.python.clone(), "python".into()];
    }

    fn init(&mut self, ctx: &egui::Context) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        if self.persist {
            self.recent = recent::load();
            let (tx, rx) = std::sync::mpsc::channel();
            let c = ctx.clone();
            std::thread::spawn(move || {
                let _ = tx.send(process::detect_python());
                c.request_repaint();
            });
            self.python_rx = Some(rx);
        }
        if !self.persist && self.run.is_none() {
            self.load_demo(ctx);
        }
    }

    /// Write a synthetic run to the temp dir and open it.
    fn load_demo(&mut self, ctx: &egui::Context) {
        let dir = std::env::temp_dir().join("voxmorph_lab_demo");
        let _ = std::fs::remove_dir_all(&dir);
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64());
        // Start the synthetic run ~38 minutes ago so wall-clock numbers look plausible.
        let t0 = now.unwrap_or(1.765e9) - 2280.0;
        match demo::write_demo_run(&dir, 12000, 8400, t0) {
            Ok(_) => {
                let keep = self.persist;
                self.persist = false;
                self.open_path(dir, ctx);
                self.persist = keep;
                self.status = Some(("Demo run loaded (synthetic data).".into(), false));
            }
            Err(e) => self.status = Some((format!("Cannot write demo run: {e}"), true)),
        }
    }

    fn open_path(&mut self, p: PathBuf, ctx: &egui::Context) {
        let (metrics, dir) = if p.is_dir() || p.extension().is_none() {
            (p.join("metrics.jsonl"), p.clone())
        } else {
            (p.clone(), p.parent().map(Path::to_path_buf).unwrap_or_default())
        };
        let c = ctx.clone();
        let tail = Tailer::spawn(metrics.clone(), move || c.request_repaint());
        self.run = Some(Run { metrics, dir, data: RunData::new(), tail, last_data: None, missing: false });
        self.models.clear();
        self.models_scan = None;
        self.selected_model = None;
        if self.persist {
            recent::touch(&mut self.recent, &p);
            recent::save(&self.recent);
        }
    }

    /// Pull new data from background threads.
    fn pump(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.python_rx {
            if let Ok(v) = rx.try_recv() {
                if self.form.python.is_empty() {
                    if let Some(first) = v.first() {
                        self.form.python = first.clone();
                    }
                }
                self.pythons = v;
                self.python_rx = None;
            }
        }
        if let Some(p) = &mut self.proc {
            p.running();
        }
        let Some(run) = &mut self.run else { return };
        for m in run.tail.drain() {
            match m {
                TailMsg::Reset => {
                    run.data = RunData::new();
                    self.models_scan = None;
                }
                TailMsg::Lines(l) => {
                    run.data.push_lines(l);
                    run.last_data = Some(Instant::now());
                    run.missing = false;
                }
                TailMsg::Missing => {
                    // Deleted / being replaced: the tail re-reads the new file from the top.
                    run.data = RunData::new();
                    run.missing = true;
                }
            }
        }
        let n_exports = run.data.exports().count();
        let rescan = match self.models_scan {
            None => true,
            Some((at, n)) => n != n_exports || at.elapsed() > Duration::from_secs(5),
        };
        if rescan {
            let ex: Vec<(f64, String)> =
                run.data.exports().filter_map(|e| e.path.clone().map(|p| (e.step, p))).collect();
            self.models = models::collect(&run.dir, &ex);
            self.models_scan = Some((Instant::now(), n_exports));
            if self.selected_model.is_none() {
                self.selected_model = self.models.iter().rev().find(|m| m.exists).map(|m| m.path.clone());
            }
        }
        let _ = ctx;
    }

    // ------------------------------------------------------------------ layout

    /// The whole lab UI (used both in the separate viewport and embedded).
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("lab_top")
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(Margin::symmetric(16, 10))
                    .stroke(Stroke::new(1.0, CARD_STROKE)),
            )
            .show(ui, |ui| self.top_bar(ui, &ctx));
        let has_log = self.log.lock().map(|l| !l.is_empty()).unwrap_or(false);
        if has_log || self.proc.is_some() {
            egui::Panel::bottom("lab_console")
                .resizable(self.console_open)
                .default_size(200.0)
                .frame(
                    egui::Frame::new()
                        .fill(PANEL)
                        .inner_margin(Margin::symmetric(14, 8))
                        .stroke(Stroke::new(1.0, CARD_STROKE)),
                )
                .show(ui, |ui| self.console(ui));
        }
        egui::Panel::left("lab_side")
            .resizable(true)
            .default_size(318.0)
            .size_range(260.0..=480.0)
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(Margin::symmetric(12, 12))
                    .stroke(Stroke::new(1.0, CARD_STROKE)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.runs_card(ui, &ctx);
                    ui.add_space(4.0);
                    self.launch_card(ui, &ctx);
                    ui.add_space(4.0);
                    self.models_card(ui);
                });
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG).inner_margin(Margin::symmetric(16, 12)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if self.run.as_ref().is_none_or(|r| r.data.is_empty()) {
                        self.empty_state(ui, &ctx);
                    } else {
                        self.analytics(ui);
                        ui.add_space(4.0);
                        self.charts(ui);
                        ui.add_space(4.0);
                        self.metrics_table(ui);
                    }
                });
            });
    }

    fn run_status(&self) -> (&'static str, Color32, String) {
        let Some(run) = &self.run else { return ("NO RUN", TEXT_DIM, "Open a run to start".into()) };
        let d = &run.data;
        if run.missing && d.is_empty() {
            return ("WAITING", WARN, "Waiting for metrics.jsonl to appear".into());
        }
        if d.errors().any(|e| e.seg == d.segment) {
            return ("ERROR", BAD, "The run reported an error".into());
        }
        if d.is_done() {
            return ("DONE", ACCENT2, "Training finished".into());
        }
        // Fresh = lines arrived lately AND their timestamps are recent (an old finished-but-
        // unterminated log loads all at once, which alone must not look live).
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        let fresh = run.last_data.is_some_and(|t| t.elapsed() < Duration::from_secs(90))
            && d.last_t.is_some_and(|t| now - t < 900.0);
        if self.proc.as_ref().is_some_and(|p| p.exit.is_none()) || fresh {
            ("LIVE", GOOD, "New data arrived recently".into())
        } else {
            ("IDLE", TEXT_DIM, "No new lines for a while (stopped, or the sync is lagging)".into())
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Training").size(22.0).strong().color(TEXT));
            ui.label(RichText::new("Lab").size(22.0).strong().color(ACCENT));
            ui.add_space(10.0);
            let (st, col, tip) = self.run_status();
            status_dot(ui, col);
            ui.label(RichText::new(st).size(12.5).strong().color(col)).on_hover_text(tip);
            if let Some(run) = &self.run {
                ui.add_space(6.0);
                let w = (ui.available_width() - 330.0).max(80.0);
                ui.scope(|ui| {
                    ui.set_max_width(w);
                    ui.add(
                        egui::Label::new(
                            RichText::new(run.metrics.display().to_string()).size(12.5).color(TEXT_DIM),
                        )
                        .truncate(),
                    )
                    .on_hover_text(run.metrics.display().to_string());
                });
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Demo run").on_hover_text("Load a synthetic run to try the Lab").clicked() {
                    self.load_demo(ctx);
                }
                if ui.button("Open file...").on_hover_text("Open a metrics.jsonl file").clicked() {
                    if let Some(p) =
                        rfd::FileDialog::new().add_filter("metrics", &["jsonl", "json", "log"]).pick_file()
                    {
                        self.open_path(p, ctx);
                    }
                }
                if ui
                    .button("Open run folder...")
                    .on_hover_text("A folder that contains metrics.jsonl")
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        self.open_path(p, ctx);
                    }
                }
            });
        });
        if let Some((msg, err)) = &self.status {
            ui.label(RichText::new(msg).size(12.0).color(if *err { BAD } else { TEXT_DIM }));
        }
    }

    // ------------------------------------------------------------------ side panel

    fn runs_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut open: Option<PathBuf> = None;
        let mut remove: Option<usize> = None;
        card(ui, "Runs", |ui| {
            if self.recent.is_empty() {
                hint(ui, "No recent runs. Open a run folder or a metrics.jsonl (top right).");
            }
            let current = self.run.as_ref().map(|r| r.dir.clone());
            for (i, p) in self.recent.iter().enumerate() {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.display().to_string());
                let sel = current.as_deref() == Some(p.as_path())
                    || self.run.as_ref().is_some_and(|r| r.metrics == *p);
                ui.horizontal(|ui| {
                    let r = ui.add(
                        egui::Button::selectable(
                            sel,
                            RichText::new(name).color(if sel { Color32::WHITE } else { TEXT }),
                        )
                        .truncate(),
                    );
                    if r.on_hover_text(p.display().to_string()).clicked() {
                        open = Some(p.clone());
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").on_hover_text("Remove from the list").clicked() {
                            remove = Some(i);
                        }
                    });
                });
            }
            ui.add_space(2.0);
            caption(
                ui,
                "Remote run: sync <run>/metrics.jsonl from your GPU server (scp, rsync, Syncthing...) and open it here - the Lab tails the file as it grows.",
            );
        });
        if let Some(i) = remove {
            self.recent.remove(i);
            if self.persist {
                recent::save(&self.recent);
            }
        }
        if let Some(p) = open {
            self.open_path(p, ctx);
        }
    }

    fn launch_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let running = self.proc.as_mut().is_some_and(|p| p.running());
        let mut start = false;
        let mut stop = false;
        card(ui, "", |ui| {
            let r = ui.horizontal(|ui| {
                let arrow = if self.launch_open { "v" } else { ">" };
                let r = ui.add(
                    egui::Label::new(
                        RichText::new(format!("{arrow}  LOCAL TRAINING")).size(11.5).strong().color(ACCENT),
                    )
                    .sense(egui::Sense::click()),
                );
                if running {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new("running").size(12.0).color(GOOD));
                        status_dot(ui, GOOD);
                    });
                }
                r
            });
            if r.inner.clicked() {
                self.launch_open = !self.launch_open;
            }
            if !self.launch_open {
                return;
            }
            let f = &mut self.form;
            let w = ui.available_width();
            egui::Grid::new("lab_launch").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                ui.label("Python");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut f.python)
                            .desired_width(w - 120.0)
                            .hint_text("python"),
                    )
                    .on_hover_text(
                        "Python interpreter (a venv with torch is best). Detected ones are in the list.",
                    );
                    egui::ComboBox::from_id_salt("lab_py").width(18.0).selected_text("").show_ui(ui, |ui| {
                        if self.pythons.is_empty() {
                            ui.label(RichText::new("none detected").color(TEXT_DIM));
                        }
                        for p in &self.pythons {
                            if ui.selectable_label(f.python == *p, p).clicked() {
                                f.python = p.clone();
                            }
                        }
                    });
                });
                ui.end_row();
                path_row(
                    ui,
                    "Script",
                    &mut f.script,
                    w,
                    "training/train.py",
                    false,
                    Some(("python", &["py"])),
                );
                path_row(ui, "Dataset", &mut f.dataset, w, "folder with your recordings", true, None);
                path_row(ui, "Output", &mut f.out, w, "run folder (metrics.jsonl goes here)", true, None);
                ui.label("Steps");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut f.steps).range(1..=10_000_000).speed(100));
                    ui.label("Batch");
                    ui.add(egui::DragValue::new(&mut f.batch).range(1..=4096));
                });
                ui.end_row();
                ui.label("Extra");
                ui.add(
                    egui::TextEdit::singleline(&mut f.extra)
                        .desired_width(w - 80.0)
                        .hint_text("--lr 3e-4 ..."),
                );
                ui.end_row();
            });
            let cmd = format!(
                "{} -u {}",
                if f.python.is_empty() { "python" } else { &f.python },
                f.args().iter().map(|a| process::quote(a)).collect::<Vec<_>>().join(" ")
            );
            ui.add(egui::Label::new(RichText::new(cmd).monospace().size(11.0).color(TEXT_DIM)).wrap());
            ui.horizontal(|ui| {
                ui.add_enabled_ui(!running, |ui| {
                    if ui
                        .add(egui::Button::new(RichText::new("Start training").strong().color(Color32::WHITE)).fill(ACCENT))
                        .on_hover_text("Run the script; its output appears in the console and <Output>/metrics.jsonl is tailed")
                        .clicked()
                    {
                        start = true;
                    }
                });
                ui.add_enabled_ui(running, |ui| {
                    if ui.add(egui::Button::new(RichText::new("Stop").color(Color32::WHITE)).fill(BAD.gamma_multiply(0.8))).clicked() {
                        stop = true;
                    }
                });
                if let Some(p) = &self.proc {
                    let txt = match p.exit {
                        None => fmt_duration(p.started.elapsed().as_secs_f64()),
                        Some(s) if s.success() => "finished".into(),
                        Some(s) => format!("exit {}", s.code().map(|c| c.to_string()).unwrap_or_else(|| "killed".into())),
                    };
                    ui.label(RichText::new(txt).size(12.0).color(TEXT_DIM));
                }
            });
        });
        if start {
            self.start_training(ctx);
        }
        if stop {
            if let Some(p) = &mut self.proc {
                p.stop();
                process::push_log(&self.log, "[stopped by user]".into(), true);
            }
        }
    }

    fn start_training(&mut self, ctx: &egui::Context) {
        // Resolve everything against the app's working directory: the script runs with its own
        // folder as cwd, so relative paths would otherwise point to different places for Python
        // and for the Lab's tail.
        let base = std::env::current_dir().unwrap_or_default();
        let abs = |s: &str| -> String {
            let s = s.trim();
            if s.is_empty() {
                return String::new();
            }
            let p = PathBuf::from(s);
            let p = if p.is_absolute() { p } else { base.join(p) };
            p.canonicalize().unwrap_or(p).display().to_string()
        };
        let mut form = LaunchForm {
            python: self.form.python.trim().to_owned(),
            script: abs(&self.form.script),
            dataset: abs(&self.form.dataset),
            out: String::new(),
            steps: self.form.steps,
            batch: self.form.batch,
            extra: self.form.extra.clone(),
        };
        let script = PathBuf::from(&form.script);
        if !script.is_file() {
            self.status = Some((format!("Training script not found: {}", self.form.script), true));
            return;
        }
        if self.form.out.trim().is_empty() {
            self.status = Some(("Choose an output folder first.".into(), true));
            return;
        }
        let out = {
            let p = PathBuf::from(self.form.out.trim());
            if p.is_absolute() { p } else { base.join(p) }
        };
        if let Err(e) = std::fs::create_dir_all(&out) {
            self.status = Some((format!("Cannot create {}: {e}", out.display()), true));
            return;
        }
        let out = out.canonicalize().unwrap_or(out);
        form.out = out.display().to_string();
        let python = if form.python.is_empty() { "python".to_owned() } else { form.python.clone() };
        let cwd = script.parent().map(Path::to_path_buf);
        match TrainProcess::spawn(&python, &form.args(), cwd.as_deref(), &self.log) {
            Ok(p) => {
                self.proc = Some(p);
                self.console_open = true;
                self.status = Some(("Training started.".into(), false));
                self.open_path(out, ctx);
            }
            Err(e) => self.status = Some((e, true)),
        }
    }

    fn models_card(&mut self, ui: &mut egui::Ui) {
        let mut use_model: Option<PathBuf> = None;
        card(ui, "Models", |ui| {
            if self.models.is_empty() {
                hint(ui, "Exported .vxm models of the run show up here (export events and <run>/export/).");
                return;
            }
            for m in self.models.iter().rev() {
                let sel = self.selected_model.as_ref() == Some(&m.path);
                let fill = if sel { ACCENT_DIM.gamma_multiply(0.5) } else { WIDGET.gamma_multiply(0.6) };
                let r = egui::Frame::new()
                    .fill(fill)
                    .stroke(Stroke::new(1.0, if sel { ACCENT } else { CARD_STROKE }))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(m.title()).strong().color(if m.exists {
                                TEXT
                            } else {
                                TEXT_DIM
                            }));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if let Some(s) = m.step {
                                    ui.label(
                                        RichText::new(format!("step {}", s as i64))
                                            .size(11.5)
                                            .color(TEXT_DIM),
                                    );
                                }
                            });
                        });
                        match &m.meta {
                            Ok(_) => {
                                ui.label(RichText::new(m.summary()).size(11.5).color(TEXT_DIM));
                            }
                            Err(e) => {
                                ui.label(RichText::new(e).size(11.5).color(if m.exists {
                                    BAD
                                } else {
                                    WARN
                                }));
                            }
                        }
                    })
                    .response
                    .interact(egui::Sense::click());
                if r.on_hover_text(m.path.display().to_string()).clicked() {
                    self.selected_model = Some(m.path.clone());
                }
            }
            let sel = self.selected_model.as_ref().and_then(|p| self.models.iter().find(|m| &m.path == p));
            if let Some(m) = sel {
                ui.add_space(4.0);
                if let Ok(meta) = &m.meta {
                    if let Some(d) =
                        meta.get("description").and_then(|v| v.as_str()).filter(|d| !d.is_empty())
                    {
                        caption(ui, d);
                    }
                    let mut facts = Vec::new();
                    for (k, label) in [("author", "by"), ("license", "license")] {
                        if let Some(v) = meta.get(k).and_then(|v| v.as_str()).filter(|v| !v.is_empty()) {
                            facts.push(format!("{label} {v}"));
                        }
                    }
                    if m.size >= 1_000_000 {
                        facts.push(format!("{:.1} MB", m.size as f64 / 1e6));
                    } else if m.size > 0 {
                        facts.push(format!("{:.0} KB", (m.size as f64 / 1e3).ceil()));
                    }
                    if !facts.is_empty() {
                        caption(ui, &facts.join(" · "));
                    }
                }
                let ok = m.exists && m.meta.is_ok();
                ui.add_enabled_ui(ok, |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Use this model in VoxMorph").strong().color(Color32::WHITE),
                            )
                            .fill(ACCENT),
                        )
                        .on_hover_text("Load the selected .vxm into the AI voice tab")
                        .clicked()
                    {
                        use_model = Some(m.path.clone());
                    }
                });
            }
        });
        if let Some(p) = use_model {
            self.status = Some((format!("Sent {} to VoxMorph.", p.display()), false));
            self.model_to_load = Some(p);
        }
    }

    fn console(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let arrow = if self.console_open { "v" } else { ">" };
            if ui
                .add(
                    egui::Label::new(
                        RichText::new(format!("{arrow}  CONSOLE")).size(11.5).strong().color(ACCENT),
                    )
                    .sense(egui::Sense::click()),
                )
                .clicked()
            {
                self.console_open = !self.console_open;
            }
            if let Some(p) = &self.proc {
                ui.label(RichText::new(&p.command_line).size(11.0).monospace().color(TEXT_DIM));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Clear").clicked() {
                    if let Ok(mut l) = self.log.lock() {
                        l.clear();
                    }
                }
            });
        });
        if !self.console_open {
            return;
        }
        let lines: Vec<process::LogLine> =
            self.log.lock().map(|l| l.iter().cloned().collect()).unwrap_or_default();
        egui::Frame::new().fill(BG).corner_radius(CornerRadius::same(6)).inner_margin(Margin::same(8)).show(
            ui,
            |ui| {
                let row_h = ui.text_style_height(&egui::TextStyle::Monospace);
                egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show_rows(
                    ui,
                    row_h,
                    lines.len(),
                    |ui, range| {
                        for l in &lines[range] {
                            let low = l.text.to_ascii_lowercase();
                            let col = if low.contains("error")
                                || low.contains("traceback")
                                || low.contains("exception")
                            {
                                BAD
                            } else if l.stderr {
                                Color32::from_rgb(200, 190, 150)
                            } else {
                                TEXT
                            };
                            ui.label(RichText::new(&l.text).monospace().size(12.0).color(col));
                        }
                    },
                );
            },
        );
    }

    // ------------------------------------------------------------------ central

    fn empty_state(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(60.0);
        ui.vertical_centered(|ui| {
            let waiting = self.run.as_ref().is_some_and(|r| r.missing || r.data.is_empty());
            ui.label(RichText::new(if waiting { "Waiting for data..." } else { "No run open" }).size(22.0).strong());
            ui.add_space(4.0);
            ui.label(
                RichText::new(if waiting {
                    "The Lab is tailing metrics.jsonl and will draw charts as soon as lines arrive."
                } else {
                    "Open a training run folder or a metrics.jsonl, start a local training on the left,\nor load a synthetic demo run."
                })
                .color(TEXT_DIM),
            );
            ui.add_space(14.0);
            ui.horizontal(|ui| {
                let w = 3.0 * 150.0 + 16.0;
                ui.add_space(((ui.available_width() - w) / 2.0).max(0.0));
                if ui.add(egui::Button::new("Open run folder...").min_size(egui::vec2(150.0, 32.0))).clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        self.open_path(p, ctx);
                    }
                }
                if ui.add(egui::Button::new("Open metrics.jsonl...").min_size(egui::vec2(150.0, 32.0))).clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("metrics", &["jsonl", "json", "log"]).pick_file() {
                        self.open_path(p, ctx);
                    }
                }
                if ui
                    .add(egui::Button::new(RichText::new("Load demo run").color(Color32::WHITE)).fill(ACCENT).min_size(egui::vec2(150.0, 32.0)))
                    .clicked()
                {
                    self.load_demo(ctx);
                }
            });
        });
    }

    fn analytics(&mut self, ui: &mut egui::Ui) {
        let Some(run) = &self.run else { return };
        let d = &run.data;
        let total = d.total_steps();
        let step = d.last_step.unwrap_or(0.0);

        // Tiles
        let tiles: Vec<(&str, String, String, Color32)> = vec![
            (
                "Step",
                thousands(step),
                total
                    .map(|t| format!("of {}  ({:.0}%)", thousands(t), d.progress().unwrap_or(0.0) * 100.0))
                    .unwrap_or_else(|| "total unknown".into()),
                TEXT,
            ),
            (
                "Speed",
                d.steps_per_sec()
                    .map(|r| if r >= 10.0 { format!("{r:.0}") } else { format!("{r:.2}") })
                    .unwrap_or_else(|| "-".into()),
                "steps / s".into(),
                TEXT,
            ),
            (
                "ETA",
                d.eta_secs().map(fmt_duration).unwrap_or_else(|| "-".into()),
                if d.is_done() {
                    "finished".into()
                } else if total.is_none() {
                    "needs config.steps".into()
                } else {
                    "remaining".into()
                },
                ACCENT2,
            ),
            (
                "Elapsed",
                d.elapsed().map(fmt_duration).unwrap_or_else(|| "-".into()),
                format!("epoch {}", d.epoch.map(|e| e as i64).unwrap_or(0)),
                TEXT,
            ),
            (
                "Last event",
                d.last_event().map(|e| e.name.clone()).unwrap_or_else(|| "-".into()),
                d.last_event()
                    .map(|e| {
                        let ago = d.last_t.map(|t| t - e.t).unwrap_or(0.0);
                        format!("step {} · {} ago", e.step as i64, fmt_duration(ago))
                    })
                    .unwrap_or_default(),
                match d.last_event().map(|e| e.kind) {
                    Some(EventKind::Error) => BAD,
                    Some(EventKind::Export) => GOOD,
                    _ => TEXT,
                },
            ),
        ];
        let n = tiles.len() as f32;
        let gap = 8.0;
        let tw = ((ui.available_width() - gap * (n - 1.0)) / n).floor();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (i, (title, value, sub, col)) in tiles.iter().enumerate() {
                tile(ui, tw, title, value, sub, *col, if i == 0 { d.progress() } else { None });
            }
        });

        // Errors / warnings
        for e in d.errors().filter(|e| e.seg == d.segment) {
            banner(
                ui,
                BAD,
                &format!(
                    "Error at step {}: {}",
                    e.step as i64,
                    e.message.clone().unwrap_or_else(|| "(no message)".into())
                ),
            );
        }
        if d.segment > 0 {
            banner(
                ui,
                WARN,
                &format!(
                    "Run restarted {} time(s) (step went backwards); older segments are drawn faded.",
                    d.segment
                ),
            );
        }
        if d.bad_lines > 0 {
            banner(
                ui,
                WARN,
                &format!(
                    "{} malformed line(s) skipped. Last: {}",
                    d.bad_lines,
                    d.last_bad.clone().unwrap_or_default()
                ),
            );
        }
    }

    fn metrics_table(&mut self, ui: &mut egui::Ui) {
        let Some(run) = &self.run else { return };
        let d = &run.data;
        card(ui, "Metrics", |ui| {
            egui::Grid::new("lab_metrics")
                .num_columns(6)
                .striped(true)
                .spacing([18.0, 4.0])
                .min_col_width(60.0)
                .show(ui, |ui| {
                    for h in ["metric", "latest", "best", "at step", "trend", ""] {
                        ui.label(RichText::new(h).size(11.5).color(TEXT_DIM));
                    }
                    ui.end_row();
                    let rows = d
                        .val
                        .iter()
                        .map(|(k, s)| ("val", k, s))
                        .chain(d.loss.iter().map(|(k, s)| ("loss", k, s)));
                    for (group, k, s) in rows {
                        let hib = higher_is_better(k);
                        ui.label(RichText::new(format!("{group}/{k}")).strong());
                        ui.label(s.last().map(|p| fmt_value(p.v)).unwrap_or_default());
                        match s.best(hib) {
                            Some((st, v)) => {
                                ui.label(RichText::new(fmt_value(v)).color(GOOD));
                                ui.label(thousands(st));
                            }
                            None => {
                                ui.label("-");
                                ui.label("-");
                            }
                        }
                        let tr = series_trend(s, d.segment, hib);
                        let (txt, col) = match tr {
                            Trend::Improving => (if hib { "^ improving" } else { "v improving" }, GOOD),
                            Trend::Plateau => ("= plateau", WARN),
                            Trend::Worsening => ("! worsening", BAD),
                            Trend::Unknown => ("-", TEXT_DIM),
                        };
                        ui.label(RichText::new(txt).color(col)).on_hover_text(
                            "Slope of the last 20 points of the current segment (2% band = plateau)",
                        );
                        ui.label(
                            RichText::new(if hib { "higher is better" } else { "" })
                                .size(11.0)
                                .color(TEXT_DIM),
                        );
                        ui.end_row();
                    }
                });
        });
    }

    fn charts(&mut self, ui: &mut egui::Ui) {
        // Controls
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("X axis").color(TEXT_DIM));
            segmented(ui, &mut self.opts.x, &[(XAxis::Step, "Step"), (XAxis::Time, "Wall time")], "");
            ui.add_space(10.0);
            ui.label(RichText::new("Smoothing").color(TEXT_DIM));
            ui.add(egui::Slider::new(&mut self.opts.smoothing, 0.0..=0.99).fixed_decimals(2))
                .on_hover_text("Exponential moving average (TensorBoard style). 0 = raw values.");
            ui.add_space(10.0);
            toggle(ui, &mut self.opts.log_y, "Log Y", "Logarithmic value axis (values <= 0 are hidden)");
            toggle(ui, &mut self.opts.show_raw, "Raw", "Show the unsmoothed values faintly behind the smoothed curve");
            toggle(
                ui,
                &mut self.opts.show_events,
                "Events",
                "Vertical markers: dashed grey = checkpoint, green = export, amber = restart, red = error. Hover one for details.",
            );
        });
        ui.add_space(2.0);
        let Some(run) = &self.run else { return };
        let d = &run.data;
        let mk = |m: &'_ std::collections::BTreeMap<String, metrics::Series>,
                  off: usize|
         -> Vec<(String, usize)> {
            m.keys().enumerate().map(|(i, k)| (k.clone(), (i + off) % PALETTE.len())).collect()
        };
        let loss_keys = mk(&d.loss, 0);
        let val_keys = mk(&d.val, 2);
        let loss_items: Vec<Item> =
            loss_keys.iter().map(|(k, c)| Item { name: k, series: &d.loss[k], color: PALETTE[*c] }).collect();
        let val_items: Vec<Item> =
            val_keys.iter().map(|(k, c)| Item { name: k, series: &d.val[k], color: PALETTE[*c] }).collect();
        let lr_items = [Item { name: "lr", series: &d.lr, color: WARN }];
        let opts = &mut self.opts;
        if !loss_items.is_empty() {
            card(ui, "", |ui| {
                charts::chart_header(ui, "Training loss", &loss_items);
                charts::chart(ui, "lab_chart_loss", &loss_items, d, opts, 250.0);
            });
        }
        let has_val = !val_items.is_empty();
        let has_lr = !d.lr.points.is_empty();
        let half = |ui: &mut egui::Ui, which: u8, opts: &mut ChartOpts| match which {
            0 => card(ui, "", |ui| {
                charts::chart_header(ui, "Validation", &val_items);
                charts::chart(ui, "lab_chart_val", &val_items, d, opts, 210.0);
            }),
            _ => card(ui, "", |ui| {
                charts::chart_header(ui, "Learning rate", &lr_items);
                charts::chart(ui, "lab_chart_lr", &lr_items, d, opts, 210.0);
            }),
        };
        if has_val && has_lr && ui.available_width() > 700.0 {
            ui.columns(2, |cols| {
                half(&mut cols[0], 0, opts);
                half(&mut cols[1], 1, opts);
            });
        } else {
            if has_val {
                half(ui, 0, opts);
            }
            if has_lr {
                half(ui, 1, opts);
            }
        }
        if let Some(c) = &d.config {
            egui::CollapsingHeader::new(RichText::new("Run configuration").color(TEXT_DIM))
                .id_salt("lab_cfg")
                .show(ui, |ui| {
                    let s = serde_json::to_string_pretty(c).unwrap_or_default();
                    ui.add(egui::Label::new(RichText::new(s).monospace().size(12.0)).wrap());
                });
        }
    }
}

fn path_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut String,
    w: f32,
    hint: &str,
    folder: bool,
    filter: Option<(&str, &[&str])>,
) {
    ui.label(label);
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(value).desired_width(w - 120.0).hint_text(hint));
        if ui.small_button("...").on_hover_text("Browse").clicked() {
            let mut d = rfd::FileDialog::new();
            if let Some((name, ext)) = filter {
                d = d.add_filter(name, ext);
            }
            let start = PathBuf::from(value.as_str());
            if let Some(dir) = if start.is_dir() { Some(start.as_path()) } else { start.parent() } {
                if dir.is_dir() {
                    d = d.set_directory(dir);
                }
            }
            let picked = if folder { d.pick_folder() } else { d.pick_file() };
            if let Some(p) = picked {
                *value = p.display().to_string();
            }
        }
    });
    ui.end_row();
}

fn tile(ui: &mut egui::Ui, w: f32, title: &str, value: &str, sub: &str, col: Color32, progress: Option<f64>) {
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, CARD_STROKE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.vertical(|ui| tile_body(ui, w, title, value, sub, col, progress));
        });
}

fn tile_body(
    ui: &mut egui::Ui,
    w: f32,
    title: &str,
    value: &str,
    sub: &str,
    col: Color32,
    progress: Option<f64>,
) {
    ui.set_width(w - 24.0);
    ui.set_height(62.0);
    ui.spacing_mut().item_spacing.y = 3.0;
    ui.label(RichText::new(title.to_uppercase()).size(11.0).strong().color(ACCENT));
    ui.add(egui::Label::new(RichText::new(value).size(21.0).strong().color(col)).truncate());
    if let Some(p) = progress {
        let (r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 4.0), egui::Sense::hover());
        ui.painter().rect_filled(r, 2.0, WIDGET);
        let mut f = r;
        f.set_width(r.width() * p as f32);
        ui.painter().rect_filled(f, 2.0, ACCENT);
    }
    ui.add(egui::Label::new(RichText::new(sub).size(11.5).color(TEXT_DIM)).truncate());
}

fn banner(ui: &mut egui::Ui, col: Color32, text: &str) {
    egui::Frame::new()
        .fill(col.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0, col.gamma_multiply(0.6)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(egui::Label::new(RichText::new(text).color(col)).wrap());
        });
}

/// `12345` -> `12,345`.
pub fn thousands(v: f64) -> String {
    let n = v.round() as i64;
    let s = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}
