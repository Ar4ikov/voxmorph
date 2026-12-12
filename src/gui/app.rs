//! Application state, header, background jobs and the main frame.
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use eframe::egui;
use eframe::egui::{CornerRadius, Margin, RichText, Stroke};

use super::theme::{self, *};
use super::widgets::*;
use crate::audio_file::{Clip, load_clip};
use crate::engine::{Engine, Shared};
use crate::io::{self, DeviceInfo, IoConfig, Running};
use crate::melody::Melody;
use crate::params::{Carrier, Mode, Scale, Settings};
use crate::presets::{self, AppConfig, Preset};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    Voice,
    Vocoder,
    Vocaloid,
    Ai,
    Effects,
    Presets,
    Setup,
}

impl Tab {
    pub const ALL: [(Tab, &'static str); 7] = [
        (Tab::Voice, "Voice"),
        (Tab::Vocoder, "Vocoder"),
        (Tab::Vocaloid, "Vocaloid"),
        (Tab::Ai, "AI voice"),
        (Tab::Effects, "Effects"),
        (Tab::Presets, "Presets"),
        (Tab::Setup, "Setup / Help"),
    ];
    fn parse(s: &str) -> Tab {
        match s.to_ascii_lowercase().as_str() {
            "vocoder" => Tab::Vocoder,
            "vocaloid" => Tab::Vocaloid,
            "ai" => Tab::Ai,
            "effects" | "fx" => Tab::Effects,
            "presets" => Tab::Presets,
            "setup" | "help" => Tab::Setup,
            _ => Tab::Voice,
        }
    }
}

pub struct ShotRequest {
    pub path: String,
    pub tab: String,
}

struct ShotState {
    path: String,
    start: Instant,
    requested: bool,
    done: Arc<AtomicBool>,
}

pub enum Msg {
    Track(Result<(Clip, Vec<f32>, crate::harmony::Harmony), String>),
    Melody(Result<Melody, String>),
    ExportVoice(Result<Clip, String>),
    ExportDone(Result<String, String>),
}

pub struct Toast {
    pub text: String,
    pub error: bool,
    pub at: Instant,
}

#[derive(Default)]
pub struct ExportState {
    pub voice: Option<Arc<Clip>>,
    pub out: Option<PathBuf>,
    pub busy: bool,
    pub loading: bool,
    pub progress: Arc<AtomicU32>,
}

pub struct App {
    pub shared: Arc<Shared>,
    pub settings: Settings,
    pub cfg: AppConfig,
    persist: bool,
    last_save: Instant,
    pub cfg_dirty: bool,
    pub tab: Tab,

    pub inputs: Vec<DeviceInfo>,
    pub outputs: Vec<DeviceInfo>,
    pub running: Option<Running>,
    pub want_running: bool,
    retry_at: Option<Instant>,
    pub summary: String,
    pub bypass: bool,
    pub mute: bool,
    pub reset_armed: Option<Instant>,
    pub lab: crate::gui::lab::Lab,
    last_sent: Option<Settings>,

    in_level: f32,
    out_level: f32,
    in_hold: f32,
    out_hold: f32,
    cpu: f32,

    pub toast: Option<Toast>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    pub track_peaks: Vec<f32>,
    pub track_loading: bool,
    pub melody_loading: bool,
    pub melody_info: String,

    pub kb_octave: i32,
    pub kb_held: [Option<u8>; 17],
    pub mouse_note: Option<u8>,

    pub builtin: Vec<Preset>,
    pub user_presets: Vec<Preset>,
    pub new_preset_name: String,
    pub export: ExportState,
    shot: Option<ShotState>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, shot: Option<ShotRequest>) -> Self {
        theme::apply(&cc.egui_ctx);
        let persist = shot.is_none();
        let mut cfg = if persist { AppConfig::load() } else { AppConfig::default() };
        let (tx, rx) = channel();
        let shared = Shared::new(cfg.settings);
        let mut app = App {
            shared,
            settings: cfg.settings,
            cfg: AppConfig::default(),
            persist,
            last_save: Instant::now(),
            cfg_dirty: false,
            tab: Tab::Voice,
            inputs: Vec::new(),
            outputs: Vec::new(),
            running: None,
            want_running: false,
            retry_at: None,
            summary: String::new(),
            bypass: false,
            mute: false,
            reset_armed: None,
            lab: crate::gui::lab::Lab::default(),
            last_sent: None,
            in_level: 0.0,
            out_level: 0.0,
            in_hold: 0.0,
            out_hold: 0.0,
            cpu: 0.0,
            toast: None,
            tx,
            rx,
            track_peaks: Vec::new(),
            track_loading: false,
            melody_loading: false,
            melody_info: String::new(),
            kb_octave: 4,
            kb_held: [None; 17],
            mouse_note: None,
            builtin: presets::builtin(),
            user_presets: presets::load_user_presets(),
            new_preset_name: String::new(),
            export: ExportState::default(),
            shot: None,
        };
        app.refresh_devices(&mut cfg);
        app.cfg = cfg;
        // AI voice model remembered from last time (loads in the background)
        app.restore_ai_model();
        // Restore the last typed melody.
        if let Ok(m) = Melody::parse_text(&app.cfg.melody_text) {
            app.melody_info = melody_summary(&m);
            app.shared.melody.store(Some(Arc::new(m)));
        }
        if let Some(s) = shot {
            if s.tab.eq_ignore_ascii_case("lab") {
                app.lab.show_demo_embedded(); // Training Lab drawn over the main window
            }
            app.tab = Tab::parse(&s.tab);
            app.prepare_screenshot();
            app.shot = Some(ShotState {
                path: s.path,
                start: Instant::now(),
                requested: false,
                done: Arc::new(AtomicBool::new(false)),
            });
        }
        app
    }

    // ------------------------------------------------------------ helpers

    pub fn err(&mut self, text: impl Into<String>) {
        self.toast = Some(Toast { text: text.into(), error: true, at: Instant::now() });
    }
    pub fn info(&mut self, text: impl Into<String>) {
        self.toast = Some(Toast { text: text.into(), error: false, at: Instant::now() });
    }
    pub fn mark_dirty(&mut self) {
        self.cfg_dirty = true;
    }

    pub fn start_dir(&self) -> Option<PathBuf> {
        self.cfg.last_dir.clone().filter(|p| p.is_dir())
    }
    pub fn remember_dir(&mut self, file: &Path) {
        if let Some(d) = file.parent() {
            self.cfg.last_dir = Some(d.to_path_buf());
            self.cfg_dirty = true;
        }
    }

    pub fn refresh_devices(&mut self, cfg: &mut AppConfig) {
        self.inputs = io::list_inputs();
        self.outputs = io::list_outputs();
        // Saved ids are kept even when a device is temporarily missing; starting audio then
        // fails with a clear message and auto-reconnect retries. On the very first run (no
        // config file yet) a virtual cable is preselected so other apps can hear VoxMorph.
        let first_run = crate::presets::config_file().is_some_and(|p| !p.exists());
        if first_run && cfg.output_id.is_none() {
            cfg.output_id = self.best_cable().map(|d| d.id.clone());
        }
    }

    /// The best virtual-cable output: plain stereo "CABLE Input" beats "CABLE In 16ch" and others.
    pub fn best_cable(&self) -> Option<&io::DeviceInfo> {
        let score = |d: &io::DeviceInfo| {
            let n = d.name.to_lowercase();
            let mut s = 0;
            if n.contains("cable input") {
                s += 10;
            }
            if n.contains("16ch") || n.contains("16 ch") {
                s -= 5;
            }
            if n.contains("cable") || n.contains("voicemeeter") || n.contains("blackhole") {
                s += 3;
            }
            s
        };
        self.outputs.iter().filter(|d| d.virtual_cable).max_by_key(|d| score(d))
    }

    /// Name of the currently selected output, if it is a virtual cable.
    pub fn output_is_cable(&self) -> Option<String> {
        let id = self.cfg.output_id.as_ref()?;
        self.outputs.iter().find(|d| &d.id == id && d.virtual_cable).map(|d| d.name.clone())
    }

    pub fn has_virtual_cable(&self) -> bool {
        self.outputs.iter().any(|d| d.virtual_cable)
    }

    fn io_config(&self) -> IoConfig {
        let monitor_id = if self.cfg.monitor_on {
            self.cfg.monitor_id.clone().or_else(|| {
                self.outputs
                    .iter()
                    .find(|d| d.is_default && !d.virtual_cable)
                    .or_else(|| self.outputs.iter().find(|d| !d.virtual_cable))
                    .map(|d| d.id.clone())
            })
        } else {
            None
        };
        IoConfig {
            input_id: self.cfg.input_id.clone(),
            output_id: self.cfg.output_id.clone(),
            monitor_id,
            input_channel: self.cfg.input_channel,
        }
    }

    pub fn start_audio(&mut self, user: bool) {
        self.running = None;
        self.shared.release_all_keys();
        match io::start(&self.io_config(), self.shared.clone()) {
            Ok(r) => {
                self.summary = r.summary.clone();
                self.running = Some(r);
                self.want_running = true;
                self.retry_at = None;
            }
            Err(e) => {
                if user {
                    self.want_running = false;
                    self.err(format!("Could not start audio: {e}"));
                } else {
                    self.summary = format!("Waiting for audio device... ({e})");
                    self.retry_at = Some(Instant::now() + Duration::from_millis(1500));
                }
            }
        }
    }

    pub fn stop_audio(&mut self) {
        self.want_running = false;
        self.running = None;
        self.retry_at = None;
        self.shared.release_all_keys();
        self.shared.playing.store(false, Ordering::Relaxed);
    }

    /// Restart with the new device configuration (if running).
    pub fn restart_if_running(&mut self) {
        if self.want_running {
            self.start_audio(true);
        }
    }

    fn effective_settings(&self) -> Settings {
        let mut s = if self.bypass {
            Settings {
                input_gain_db: self.settings.input_gain_db,
                output_gain_db: self.settings.output_gain_db,
                ..Settings::default()
            }
        } else {
            self.settings
        };
        if self.mute {
            s.output_gain_db = -90.0;
        }
        s
    }

    /// Apply a preset completely (devices are kept, everything that shapes the sound is not).
    pub fn apply_preset(&mut self, p: &Preset) {
        self.settings = p.settings;
        self.bypass = false;
        self.cfg.preset = p.name.clone();
        self.shared.release_all_keys();
        self.shared.test_tone.store(false, Ordering::Relaxed);
    }

    /// Factory reset of all sound settings (devices, track and melody stay loaded).
    pub fn reset_all(&mut self) {
        self.settings = Settings::default();
        self.bypass = false;
        self.mute = false;
        self.cfg.preset = "Natural".into();
        self.shared.release_all_keys();
        self.shared.test_tone.store(false, Ordering::Relaxed);
        self.info("All settings were reset to defaults.");
    }

    /// Small "Reset this tab" button aligned to the right.
    pub fn reset_tab_button(&mut self, ui: &mut egui::Ui, what: &str) -> bool {
        let mut clicked = false;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            clicked = ui
                .button(format!("Reset {what}"))
                .on_hover_text(format!("Put every {what} control back to its default value."))
                .clicked();
        });
        if clicked {
            self.info(format!("{what} reset to defaults."));
        }
        clicked
    }

    // ------------------------------------------------------------ background work

    pub fn spawn_load_track(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.track_loading = true;
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| load_clip(&path))
                .unwrap_or_else(|_| Err("decoder crashed on this file".into()))
                .map(|c| {
                    let peaks = c.peaks(1200);
                    let harmony =
                        std::panic::catch_unwind(|| crate::harmony::analyze(&c.mono())).unwrap_or_default();
                    (c, peaks, harmony)
                });
            let _ = tx.send(Msg::Track(r));
            ctx.request_repaint();
        });
    }

    pub fn spawn_melody_from_track(&mut self, ctx: &egui::Context) {
        let Some(track) = self.shared.track.load_full() else {
            self.err("Load a track first.");
            return;
        };
        self.melody_loading = true;
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| Melody::from_audio(&track.name, &track.mono()))
                .map_err(|_| "pitch analysis failed".to_string());
            let _ = tx.send(Msg::Melody(r));
            ctx.request_repaint();
        });
    }

    pub fn spawn_load_midi(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.melody_loading = true;
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| Melody::from_midi(&path))
                .unwrap_or_else(|_| Err("MIDI parser crashed on this file".into()));
            let _ = tx.send(Msg::Melody(r));
            ctx.request_repaint();
        });
    }

    pub fn spawn_load_export_voice(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.export.loading = true;
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| load_clip(&path))
                .unwrap_or_else(|_| Err("decoder crashed on this file".into()));
            let _ = tx.send(Msg::ExportVoice(r));
            ctx.request_repaint();
        });
    }

    pub fn spawn_render(&mut self, ctx: &egui::Context) {
        let (Some(voice), Some(out)) = (self.export.voice.clone(), self.export.out.clone()) else { return };
        self.export.busy = true;
        self.export.progress.store(0f32.to_bits(), Ordering::Relaxed);
        let job = crate::engine::OfflineJob {
            voice: (*voice).clone(),
            settings: self.settings,
            track: self.shared.track.load_full(),
            melody: self.shared.melody.load_full(),
            tail_seconds: 1.5,
        };
        let (tx, ctx, progress) = (self.tx.clone(), ctx.clone(), self.export.progress.clone());
        std::thread::spawn(move || {
            let c2 = ctx.clone();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut last = 0.0f32;
                let frames = crate::engine::render_offline(&job, |p| {
                    progress.store(p.to_bits(), Ordering::Relaxed);
                    if p - last > 0.02 {
                        last = p;
                        c2.request_repaint();
                    }
                });
                crate::audio_file::save_wav(&out, &frames, 48_000).map(|_| out.display().to_string())
            }))
            .unwrap_or_else(|_| Err("rendering failed unexpectedly".into()));
            let _ = tx.send(Msg::ExportDone(r));
            ctx.request_repaint();
        });
    }

    fn poll_msgs(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Track(r) => {
                    self.track_loading = false;
                    match r {
                        Ok((clip, peaks, harmony)) => {
                            let name = clip.name.clone();
                            self.track_peaks = peaks;
                            self.shared.seek_seconds(0.0);
                            self.shared.track.store(Some(Arc::new(clip)));
                            // "Load a track and go": vocoder follows the song automatically.
                            let key = harmony.key_name();
                            let chords = harmony.chords.len();
                            if !harmony.chords.is_empty() {
                                self.settings.voice.key = harmony.key;
                                self.settings.voice.scale =
                                    if harmony.minor { Scale::Minor } else { Scale::Major };
                            }
                            self.shared.harmony.store(Some(Arc::new(harmony)));
                            if self.settings.mode != Mode::Vocaloid {
                                self.settings.mode = Mode::Vocoder;
                                self.settings.vocoder.carrier =
                                    if chords > 0 { Carrier::TrackChords } else { Carrier::Track };
                                self.tab = Tab::Vocoder;
                            }
                            if self.settings.track_level < 0.05 {
                                self.settings.track_level = 0.6;
                            }
                            self.settings.loop_track = true;
                            if !self.want_running {
                                self.start_audio(true);
                            }
                            self.shared.playing.store(true, Ordering::Relaxed);
                            if chords > 0 {
                                self.info(format!(
                                    "{name}: key {key}, {chords} chords. The vocoder plays along - just talk!"
                                ));
                            } else {
                                self.info(format!("{name}: no clear chords found, using the raw track as carrier. Just talk!"));
                            }
                        }
                        Err(e) => self.err(format!("Could not load track: {e}")),
                    }
                }
                Msg::Melody(r) => {
                    self.melody_loading = false;
                    match r {
                        Ok(m) if m.is_empty() => self.err("No notes found in that source."),
                        Ok(m) => {
                            self.melody_info = melody_summary(&m);
                            self.info(format!("Melody loaded: {}", self.melody_info));
                            self.shared.melody.store(Some(Arc::new(m)));
                        }
                        Err(e) => self.err(format!("Could not load melody: {e}")),
                    }
                }
                Msg::ExportVoice(r) => {
                    self.export.loading = false;
                    match r {
                        Ok(c) => self.export.voice = Some(Arc::new(c)),
                        Err(e) => self.err(format!("Could not open voice file: {e}")),
                    }
                }
                Msg::ExportDone(r) => {
                    self.export.busy = false;
                    match r {
                        Ok(p) => self.info(format!("Saved {p}")),
                        Err(e) => self.err(format!("Export failed: {e}")),
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------ per-frame logic

    fn tick(&mut self, ctx: &egui::Context) {
        self.poll_msgs();

        // Auto restart.
        if self.running.as_ref().is_some_and(|r| r.has_failed()) {
            self.running = None;
            self.summary = "Audio device lost - reconnecting...".into();
            self.retry_at = Some(Instant::now() + Duration::from_millis(1500));
            self.err("An audio device failed (unplugged?). Trying to reconnect every 1.5 s.");
        }
        if self.want_running && self.running.is_none() && self.retry_at.is_some_and(|t| Instant::now() >= t) {
            self.start_audio(false);
        }

        // Settings -> engine.
        let eff = self.effective_settings();
        if self.last_sent != Some(eff) {
            self.shared.set_settings(eff);
            self.last_sent = Some(eff);
        }
        if self.settings != self.cfg.settings {
            self.cfg.settings = self.settings;
            self.cfg_dirty = true;
        }
        if self.persist && self.cfg_dirty && self.last_save.elapsed() > Duration::from_secs(1) {
            self.cfg.save();
            self.cfg_dirty = false;
            self.last_save = Instant::now();
        }

        // Meters.
        let m = &self.shared.meters;
        let (ip, op) = (m.take_in_peak(), m.take_out_peak());
        self.in_level = ip.max(self.in_level * 0.88);
        self.out_level = op.max(self.out_level * 0.88);
        self.in_hold = if ip > self.in_hold { ip } else { self.in_hold * 0.985 };
        self.out_hold = if op > self.out_hold { op } else { self.out_hold * 0.985 };
        self.cpu += (m.cpu() - self.cpu) * 0.1;

        // Toast expiry.
        if self.toast.as_ref().is_some_and(|t| !t.error && t.at.elapsed() > Duration::from_secs(8)) {
            self.toast = None;
        }

        ctx.request_repaint_after(Duration::from_millis(33));
        self.screenshot_step(ctx);
    }

    fn screenshot_step(&mut self, ctx: &egui::Context) {
        let Some(s) = self.shot.as_mut() else { return };
        if s.done.load(Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if !s.requested && s.start.elapsed() > Duration::from_millis(1800) {
            s.requested = true;
            let (path, done, c2) = (s.path.clone(), s.done.clone(), ctx.clone());
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(
                move |img| {
                    let [w, h] = img.resolution();
                    if let Err(e) =
                        image::save_buffer(&path, img.as_raw(), w as u32, h as u32, image::ColorType::Rgba8)
                    {
                        eprintln!("screenshot failed: {e}");
                    }
                    done.store(true, Ordering::Relaxed);
                    c2.request_repaint();
                },
            )));
        }
        if s.start.elapsed() > Duration::from_secs(20) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    /// Fill the UI with representative content for README images.
    fn prepare_screenshot(&mut self) {
        let s = &mut self.settings;
        match self.tab {
            Tab::Ai => {
                s.mode = Mode::Ai;
            }
            Tab::Voice => {
                s.mode = Mode::Voice;
                s.voice.pitch = 3.0;
                s.voice.formant = -2.0;
                s.voice.autotune = true;
                s.voice.key = 0;
                s.voice.scale = crate::params::Scale::Major;
                s.voice.speed_ms = 15.0;
                s.voice.original_mix = 0.15;
            }
            Tab::Vocoder => {
                s.mode = Mode::Vocoder;
                s.vocoder.carrier = crate::params::Carrier::Track;
                s.track_level = 0.2;
                let clip = demo_clip();
                self.track_peaks = clip.peaks(1200);
                self.shared.track.store(Some(Arc::new(clip)));
            }
            Tab::Vocaloid => {
                s.mode = Mode::Vocaloid;
                s.vocaloid.vibrato_cents = 30.0;
                s.vocaloid.synth_level = 0.4;
                s.vocaloid.retune_ms = 30.0;
                self.cfg.melody_text =
                    "bpm=110 E4 G4 A4:2 G4 E4 D4:2 E4 G4 A4 C5 B4:2 A4 G4:2 R E4 G4 A4:2 G4 E4 G4:3".into();
                self.shared.melody.store(Melody::parse_text(&self.cfg.melody_text).ok().map(Arc::new));
                if let Some(m) = self.shared.melody.load_full() {
                    self.melody_info = melody_summary(&m);
                }
            }
            Tab::Effects => {
                s.fx.comp_on = true;
                s.fx.chorus_on = true;
                s.fx.echo_on = true;
                s.fx.reverb_on = true;
                s.fx.eq_on = true;
                s.fx.bass_db = 3.0;
                s.fx.treble_db = 2.0;
            }
            Tab::Presets => {
                self.cfg.preset = "Natural".into();
                if let Some(p) = self.builtin.get(2).cloned() {
                    self.cfg.preset = p.name;
                }
            }
            Tab::Setup => {}
        }
    }

    // ------------------------------------------------------------ UI pieces

    fn header(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.label(RichText::new("Vox").size(26.0).strong().color(TEXT));
                ui.label(RichText::new("Morph").size(26.0).strong().color(ACCENT));
            });
            ui.add_space(14.0);
            let running = self.running.is_some();
            let (label, fill) = if self.want_running { ("Stop", BAD.gamma_multiply(0.8)) } else { ("Start", ACCENT) };
            if big_button(ui, label, fill, egui::vec2(120.0, 38.0))
                .on_hover_text(if self.want_running { "Stop processing and release the audio devices." } else { "Start processing: your microphone is processed live and sent to the output device (use a virtual cable output to talk through it in other apps)." })
                .clicked()
            {
                if self.want_running {
                    self.stop_audio();
                } else {
                    self.start_audio(true);
                }
            }
            ui.add_space(6.0);
            let (dot, text) = if running {
                (GOOD, self.summary.clone())
            } else if self.want_running {
                (WARN, if self.summary.is_empty() { "Reconnecting...".into() } else { self.summary.clone() })
            } else {
                (TEXT_DIM, "Stopped - press Start".to_string())
            };
            status_dot(ui, dot);
            let w = (ui.available_width() - 250.0).max(120.0);
            ui.allocate_ui(egui::vec2(w, 20.0), |ui| {
                ui.add(egui::Label::new(RichText::new(text).color(TEXT_DIM).size(13.0)).truncate()).on_hover_text("What is running: input device -> output device with sample rates.");
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Refresh devices").on_hover_text("Re-scan audio devices (after plugging in a headset or installing a virtual cable).").clicked() {
                    let mut cfg = std::mem::take(&mut self.cfg);
                    self.refresh_devices(&mut cfg);
                    self.cfg = cfg;
                    self.info(format!("{} inputs, {} outputs found", self.inputs.len(), self.outputs.len()));
                }
                ui.add_space(8.0);
                toggle(ui, &mut self.mute, "Mute", "Silence the output completely.");
                toggle(ui, &mut self.bypass, "Bypass", "Pass your plain voice through (all effects off). Your settings are kept and come back when you switch this off.");
            });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            caption(ui, "IN");
            level_bar(ui, self.in_level, self.in_hold, egui::vec2(150.0, 14.0), "Microphone level. Aim for the green/yellow zone; red means too loud (lower Input gain).");
            ui.add_space(8.0);
            caption(ui, "OUT");
            level_bar(ui, self.out_level, self.out_hold, egui::vec2(150.0, 14.0), "Level sent to the output device.");
            ui.add_space(14.0);
            let lat = Engine::latency_for(&self.effective_settings(), &self.shared) as f32 / 48.0;
            ui.label(RichText::new(format!("Latency ~{lat:.0} ms")).size(13.0)).on_hover_text("Delay added by the voice processing for the current mode. Your sound card's own buffers add a few milliseconds on top.");
            ui.add_space(8.0);
            let cpu = self.cpu * 100.0;
            ui.label(RichText::new(format!("CPU {cpu:.0}%")).size(13.0).color(if cpu > 70.0 { BAD } else if cpu > 40.0 { WARN } else { TEXT })).on_hover_text("Share of the real-time audio budget used by the DSP. Keep it well below 100%.");
            ui.add_space(8.0);
            let x = self.shared.meters.xruns.load(Ordering::Relaxed);
            ui.label(RichText::new(format!("Dropouts {x}")).size(13.0).color(if x > 0 { WARN } else { TEXT_DIM })).on_hover_text("Number of audio glitches (buffer under/overruns) since start.");
            let c = self.shared.meters.clips.load(Ordering::Relaxed);
            if c > 0 {
                ui.add_space(8.0);
                ui.label(RichText::new(format!("Clipping {c}")).size(13.0).color(BAD)).on_hover_text("The output exceeded 0 dBFS. Lower the Output gain or the effect levels.");
            }
        });
        let _ = ctx;
    }

    fn tabs_row(&mut self, ui: &mut egui::Ui) {
        let mut t = self.tab;
        segmented(ui, &mut t, &Tab::ALL, "");
        if t != self.tab {
            self.tab = t;
            self.shared.release_all_keys();
            self.mouse_note = None;
        }
    }

    /// Small banner when a tab's mode is not the active one.
    pub fn mode_banner(&mut self, ui: &mut egui::Ui, mode: Mode) {
        if self.settings.mode == mode {
            return;
        }
        egui::Frame::new()
            .fill(ACCENT_DIM.gamma_multiply(0.5))
            .stroke(Stroke::new(1.0, ACCENT_DIM))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "The active mode is \"{}\". These settings only apply in \"{}\" mode.",
                        self.settings.mode.label(),
                        mode.label()
                    ));
                    if ui.button(format!("Switch to {}", mode.label())).clicked() {
                        self.settings.mode = mode;
                    }
                });
            });
        ui.add_space(8.0);
    }

    fn toast_bar(&mut self, ui: &mut egui::Ui) {
        let mut close = false;
        if let Some(t) = &self.toast {
            let col = if t.error { BAD } else { GOOD };
            egui::Panel::bottom("toast")
                .frame(
                    egui::Frame::new()
                        .fill(PANEL)
                        .inner_margin(Margin::symmetric(16, 8))
                        .stroke(Stroke::new(1.0, col.gamma_multiply(0.5))),
                )
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        status_dot(ui, col);
                        ui.add(egui::Label::new(RichText::new(&t.text).color(TEXT)).wrap());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Dismiss").clicked() {
                                close = true;
                            }
                        });
                    });
                });
        }
        if close {
            self.toast = None;
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.tick(&ctx);

        egui::Panel::top("header")
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(Margin::symmetric(16, 10))
                    .stroke(Stroke::new(1.0, CARD_STROKE)),
            )
            .show(ui, |ui| self.header(ui));
        self.toast_bar(ui);
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG).inner_margin(Margin::symmetric(16, 12)))
            .show(ui, |ui| {
                self.tabs_row(ui);
                ui.add_space(6.0);
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    match self.tab {
                        Tab::Voice => self.voice_tab(ui),
                        Tab::Vocoder => self.vocoder_tab(ui),
                        Tab::Vocaloid => self.vocaloid_tab(ui),
                        Tab::Ai => self.ai_tab(ui),
                        Tab::Effects => self.effects_tab(ui),
                        Tab::Presets => self.presets_tab(ui),
                        Tab::Setup => self.setup_tab(ui),
                    }
                });
            });
        self.handle_keyboard(&ctx);
        // Training Lab lives in its own window (crate::gui::lab)
        self.lab.show(&ctx);
        self.poll_ai(&ctx);
        if let Some(path) = self.lab.take_model_to_load() {
            self.load_ai_model(path);
        }
    }

    fn on_exit(&mut self) {
        self.running = None;
        if self.persist {
            self.cfg.settings = self.settings;
            self.cfg.save();
        }
    }
}

pub fn melody_summary(m: &Melody) -> String {
    format!("{} notes, {:.1} s", m.notes.len(), m.length)
}

/// Procedural stand-in track used only for README screenshots.
fn demo_clip() -> Clip {
    let n = 48_000 * 24;
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / 48_000.0;
        let env = (0.5 + 0.5 * (t * 1.7).sin()).powf(1.5) * (0.35 + 0.65 * (t * 0.23).sin().abs());
        let f = 110.0 * (1.0 + 0.5 * ((t * 0.5).floor() % 4.0));
        v.push(
            0.8 * env
                * ((t * f * std::f32::consts::TAU).sin()
                    + 0.4 * (t * f * 2.0 * std::f32::consts::TAU).sin()
                    + 0.15 * (t * 37.0).sin()),
        );
    }
    Clip::from_mono("demo_track.mp3", &v)
}
