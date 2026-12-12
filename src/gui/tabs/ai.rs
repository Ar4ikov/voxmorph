//! AI voice tab: load a `.vxm` voice model, see what it is and how fast it runs, and set
//! pitch / mix / level. Inference itself lives in `crate::ai` (worker thread).
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui;
use eframe::egui::{RichText, Ui};

use crate::ai::{self, Provider, VcModel};
use crate::gui::app::App;
use crate::gui::theme::*;
use crate::gui::widgets::*;
use crate::params::{AiSettings, Mode};

type LoadResult = Result<Arc<VcModel>, String>;

/// UI-side state of the AI tab (the `App` struct is shared with other tabs, so it lives here).
struct TabState {
    loading: Option<(PathBuf, Receiver<LoadResult>)>,
    restored: bool,
    provider: Provider,
    /// Precision variants of the loaded model (path they were computed for, list).
    variants: Option<(PathBuf, Vec<(String, PathBuf)>)>,
}

static STATE: Mutex<TabState> =
    Mutex::new(TabState { loading: None, restored: false, provider: Provider::Auto, variants: None });

fn state() -> std::sync::MutexGuard<'static, TabState> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn ms(samples: usize) -> f32 {
    samples as f32 / 48.0
}

impl App {
    /// Load the model remembered in the config (once, at startup). `VOXMORPH_AI_MODEL` overrides
    /// it (handy for screenshots and testing a model without touching the config).
    pub(in crate::gui) fn restore_ai_model(&mut self) {
        if std::mem::replace(&mut state().restored, true) {
            return;
        }
        let path =
            std::env::var_os("VOXMORPH_AI_MODEL").map(PathBuf::from).or_else(|| self.cfg.ai_model.clone());
        if let Some(p) = path.filter(|p| p.is_file()) {
            self.start_ai_load(p);
        }
    }

    /// Load a `.vxm` model (called from the tab and from the Training Lab). Loading runs on a
    /// background thread; audio keeps running and switches over when the model is ready.
    pub(in crate::gui) fn load_ai_model(&mut self, path: PathBuf) {
        if !ai::AVAILABLE {
            self.err(ai::NOT_BUILT);
            return;
        }
        self.start_ai_load(path);
    }

    fn start_ai_load(&mut self, path: PathBuf) {
        let (tx, rx) = channel();
        let provider = {
            let mut st = state();
            st.loading = Some((path.clone(), rx));
            st.provider
        };
        let p = path.clone();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| VcModel::load_with(&p, provider))
                .unwrap_or_else(|_| Err("the model crashed ONNX Runtime while loading".into()));
            let _ = tx.send(r);
        });
    }

    /// Pick up finished loads (called every frame).
    pub(in crate::gui) fn poll_ai(&mut self, ctx: &egui::Context) {
        let done = {
            let mut st = state();
            let Some((_, rx)) = &st.loading else { return };
            let r = match rx.try_recv() {
                Ok(r) => Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(_) => Some(Err("model loader stopped unexpectedly".into())),
            };
            r.and_then(|r| st.loading.take().map(|(p, _)| (p, r)))
        };
        let Some((path, r)) = done else {
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        };
        match r {
            Ok(m) => {
                let name = m.display_name();
                let fallback = m.fallback.clone();
                let provider = m.provider.clone();
                self.shared.ai.set_model(Some(m.clone()));
                ai::set_active_model(Some(m));
                if self.cfg.ai_model.as_ref() != Some(&path) {
                    self.cfg.ai_model = Some(path.clone());
                    self.mark_dirty();
                }
                match fallback {
                    Some(why) => self.err(format!("\"{name}\" loaded on CPU - GPU unavailable: {why}")),
                    None => self.info(format!("AI voice \"{name}\" loaded ({provider}).")),
                }
            }
            Err(e) => self.err(format!("Could not load {}: {e}", path.display())),
        }
    }

    fn pick_ai_model(&mut self) {
        let mut d = rfd::FileDialog::new().add_filter("VoxMorph voice model", &["vxm"]);
        if let Some(dir) = self.start_dir() {
            d = d.set_directory(dir);
        }
        if let Some(path) = d.pick_file() {
            self.remember_dir(&path);
            self.load_ai_model(path);
        }
    }

    fn unload_ai_model(&mut self) {
        self.shared.ai.set_model(None);
        ai::set_active_model(None);
        self.cfg.ai_model = None;
        self.mark_dirty();
        self.info("AI model unloaded - your voice passes through unchanged.");
    }

    pub(in crate::gui) fn ai_tab(&mut self, ui: &mut Ui) {
        self.restore_ai_model();
        self.mode_banner(ui, Mode::Ai);
        let model = self.shared.ai.model();
        let loading = state().loading.as_ref().map(|(p, _)| p.clone());

        ui.horizontal(|ui| {
            let label = if model.is_some() { "Load another model..." } else { "Load voice model (.vxm)..." };
            let enabled = ai::AVAILABLE && loading.is_none();
            if ui
                .add_enabled(
                    enabled,
                    egui::Button::new(RichText::new(label).strong()).min_size(egui::vec2(0.0, 30.0)),
                )
                .on_hover_text(
                    "Open a .vxm voice model. It is loaded in the background; audio keeps running.",
                )
                .clicked()
            {
                self.pick_ai_model();
            }
            if model.is_some()
                && ui
                    .button("Unload")
                    .on_hover_text("Remove the model; your voice passes through unchanged.")
                    .clicked()
            {
                self.unload_ai_model();
            }
            if ui
                .button("Open Training Lab")
                .on_hover_text("Train your own voice model from recordings, right inside VoxMorph.")
                .clicked()
            {
                self.lab.open = true;
            }
            if let Some(p) = &loading {
                ui.add_space(8.0);
                ui.spinner();
                hint(
                    ui,
                    &format!(
                        "Loading {} ...",
                        p.file_name().map(|f| f.to_string_lossy()).unwrap_or_default()
                    ),
                );
            }
            if self.reset_tab_button(ui, "AI voice") {
                self.settings.ai = AiSettings::default();
            }
        });
        ui.add_space(6.0);

        if !ai::AVAILABLE {
            card(ui, "AI runtime missing", |ui| {
                ui.label(RichText::new(ai::NOT_BUILT).color(WARN));
                hint(ui, "Rebuild with the default features (cargo build --release) to run voice models.");
            });
            ui.add_space(8.0);
        }

        match &model {
            None => self.ai_empty_card(ui),
            Some(m) => {
                ui.columns(2, |cols| {
                    Self::ai_model_card(&mut cols[0], m);
                    self.ai_runtime_card(&mut cols[1], m);
                });
                ui.add_space(8.0);
                self.ai_variants(ui, m);
            }
        }
        ui.add_space(8.0);
        self.ai_controls_card(ui, model.as_deref());
        ui.add_space(8.0);
        card(ui, "Where models come from", |ui| {
            hint(
                ui,
                "Voice models are created with the open scripts in the training/ folder or with the Training Lab \
                 (record or import about 10-30 minutes of the target voice, train, export a .vxm). A .vxm is a \
                 plain zip with meta.json + model.onnx - rename it to .zip to look inside.",
            );
            ui.add_space(4.0);
            hint(
                ui,
                "Signal flow: microphone -> noise gate -> AI voice -> VoxMorph effects (EQ, compressor, reverb...) \
                 -> output. Everything on the Effects tab still applies on top of the AI voice.",
            );
        });
    }

    fn ai_empty_card(&mut self, ui: &mut Ui) {
        card(ui, "No voice model loaded", |ui| {
            ui.label(
                RichText::new("Your voice passes through unchanged until you load a model.")
                    .size(15.0)
                    .color(TEXT),
            );
            ui.add_space(4.0);
            hint(
                ui,
                "An AI voice model turns your voice into another voice in real time - timbre, accent and \
                 character, not just pitch. It runs locally on your CPU or GPU; nothing leaves your computer.",
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if big_button(ui, "Load voice model", ACCENT, egui::vec2(190.0, 38.0)).clicked()
                    && ai::AVAILABLE
                {
                    self.pick_ai_model();
                }
                ui.add_space(8.0);
                if big_button(ui, "Train my own", ACCENT_DIM, egui::vec2(160.0, 38.0)).clicked() {
                    self.lab.open = true;
                }
            });
        });
    }

    fn ai_model_card(ui: &mut Ui, m: &VcModel) {
        let meta = &m.meta;
        card(ui, "Model", |ui| {
            ui.label(RichText::new(m.display_name()).size(19.0).strong().color(TEXT));
            if !meta.description.trim().is_empty() {
                ui.add(egui::Label::new(RichText::new(&meta.description).size(12.5).color(TEXT_DIM)).wrap());
            }
            ui.add_space(6.0);
            let p = meta.pipeline();
            let or_dash = |s: &str| if s.trim().is_empty() { "-".to_string() } else { s.to_string() };
            let rows: [(&str, String); 8] = [
                ("Author", or_dash(&meta.author)),
                ("License", or_dash(&meta.license)),
                ("Architecture", or_dash(&meta.architecture)),
                ("Sample rate", format!("{:.1} kHz", meta.sample_rate as f32 / 1000.0)),
                ("Precision", meta.precision_label().to_string()),
                ("Block", format!("{} samples ({:.1} ms)", meta.block, meta.block_seconds() * 1000.0)),
                (
                    "Model delay",
                    format!(
                        "{:.1} ms",
                        meta.latency_samples as f32 / meta.sample_rate.max(1) as f32 * 1000.0
                    ),
                ),
                ("Pitch input", if meta.pitch_input { "yes".into() } else { "no".into() }),
            ];
            egui::Grid::new("ai_meta").num_columns(2).spacing([14.0, 4.0]).show(ui, |ui| {
                for (k, v) in rows {
                    caption(ui, k);
                    ui.label(RichText::new(v).color(TEXT));
                    ui.end_row();
                }
                caption(ui, "Total latency");
                ui.label(RichText::new(format!("~{:.0} ms", ms(p.total(true)))).color(ACCENT2).strong()).on_hover_text(
                    "Model block + worker buffering + resampling + the network's own delay. Your sound card adds a few ms on top.",
                );
                ui.end_row();
            });
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(RichText::new(m.path.display().to_string()).size(11.0).color(TEXT_DIM))
                    .truncate(),
            )
            .on_hover_text(m.path.display().to_string());
        });
    }

    fn ai_runtime_card(&mut self, ui: &mut Ui, m: &Arc<VcModel>) {
        card(ui, "Runtime", |ui| {
            ui.horizontal(|ui| {
                caption(ui, "Run on");
                let mut p = state().provider;
                let items: Vec<(Provider, &str)> = Provider::ALL.iter().map(|p| (*p, p.label())).collect();
                let gpus = ai::gpu_providers();
                let tip = if gpus.is_empty() {
                    "Auto/GPU: this build has no GPU provider (build with --features directml or cuda); CPU is used.".to_string()
                } else {
                    format!("GPU uses {}. Auto picks the GPU when it starts, else CPU.", gpus.join(" / "))
                };
                if segmented(ui, &mut p, &items, &tip) {
                    state().provider = p;
                    self.start_ai_load(m.path.clone());
                }
            });
            ui.add_space(4.0);
            let stats = &self.shared.ai.stats;
            let rtf = stats.realtime_factor();
            let col = if rtf > 0.7 {
                BAD
            } else if rtf > 0.35 {
                WARN
            } else {
                GOOD
            };
            egui::Grid::new("ai_rt").num_columns(2).spacing([14.0, 4.0]).show(ui, |ui| {
                caption(ui, "Execution provider");
                ui.horizontal(|ui| {
                    status_dot(ui, if m.fallback.is_some() { WARN } else { GOOD });
                    ui.label(RichText::new(&m.provider).strong().color(TEXT));
                });
                ui.end_row();
                caption(ui, "Inference / block");
                if stats.blocks() == 0 {
                    ui.label(RichText::new("idle (switch to AI voice mode and start audio)").color(TEXT_DIM));
                } else {
                    ui.label(
                        RichText::new(format!("{:.2} ms avg, {:.2} ms max", stats.infer_ms(), stats.max_ms()))
                            .color(TEXT),
                    );
                }
                ui.end_row();
                caption(ui, "Real-time load");
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(120.0, 10.0), egui::Sense::hover());
                    let pnt = ui.painter();
                    pnt.rect_filled(r, 4.0, WIDGET);
                    let mut fill = r;
                    fill.set_width(r.width() * rtf.clamp(0.0, 1.0));
                    pnt.rect_filled(fill, 4.0, col);
                    ui.label(RichText::new(format!("{:.0}%", rtf * 100.0)).color(col));
                })
                .response
                .on_hover_text("Inference time divided by the audio duration of a block. Above ~70% you will hear dropouts.");
                ui.end_row();
                caption(ui, "Blocks run");
                ui.label(RichText::new(stats.blocks().to_string()).color(TEXT));
                ui.end_row();
            });
            if let Some(why) = &m.fallback {
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("GPU unavailable, using CPU: {why}")).size(12.0).color(WARN),
                    )
                    .wrap(),
                );
            }
            let prec = m.meta.precision_label();
            if m.provider == "CPU" && (prec == "fp16" || prec == "bf16") {
                ui.add_space(4.0);
                hint(
                    ui,
                    &format!(
                        "{prec} models usually run slower on a CPU than fp32 - pick the GPU or an fp32 / int8 variant if it stutters."
                    ),
                );
            }
            if let Some(e) = self.shared.ai.error() {
                ui.add_space(4.0);
                ui.add(egui::Label::new(RichText::new(format!("Error: {e}")).size(12.0).color(BAD)).wrap());
            }
        });
    }

    fn ai_variants(&mut self, ui: &mut Ui, m: &VcModel) {
        // file probing is cached per model, not repeated every frame
        let variants = {
            let mut st = state();
            match &st.variants {
                Some((p, v)) if p == &m.path => v.clone(),
                _ => {
                    let v = ai::precision_variants(&m.path);
                    st.variants = Some((m.path.clone(), v.clone()));
                    v
                }
            }
        };
        if variants.is_empty() {
            return;
        }
        card(ui, "Precision variants", |ui| {
            ui.horizontal_wrapped(|ui| {
                for (label, path) in &variants {
                    let current = path == &m.path;
                    let b = egui::Button::new(RichText::new(label).strong().color(if current { TEXT } else { TEXT_DIM }))
                        .fill(if current { ACCENT_DIM } else { WIDGET })
                        .min_size(egui::vec2(64.0, 26.0));
                    if ui.add(b).on_hover_text(path.display().to_string()).clicked() && !current {
                        self.load_ai_model(path.clone());
                    }
                }
                ui.add_space(8.0);
                hint(ui, "fp32: reference quality. fp16 / bf16: fast on GPUs. int8 / int4: smallest and usually fastest on CPU.");
            });
        });
    }

    fn ai_controls_card(&mut self, ui: &mut Ui, model: Option<&VcModel>) {
        let pitch_ok = model.is_some_and(|m| m.meta.pitch_input);
        card(ui, "Voice", |ui| {
            ui.horizontal_wrapped(|ui| {
                let a = &mut self.settings.ai;
                ui.add_enabled_ui(pitch_ok, |ui| {
                    Knob::new("Pitch", &mut a.pitch, -12.0, 12.0)
                        .default(0.0)
                        .unit(" st")
                        .tip("Moves the converted voice up or down in semitones (only for models with a pitch input).")
                        .show(ui);
                });
                Knob::new("Mix", &mut a.mix, 0.0, 1.0)
                    .default(1.0)
                    .dec(2)
                    .tip("0 = your original voice, 1 = fully converted. The original is delayed to stay in sync.")
                    .show(ui);
                Knob::new("Level", &mut a.level_db, -24.0, 12.0)
                    .default(0.0)
                    .unit(" dB")
                    .tip("Loudness of the converted voice.")
                    .show(ui);
                ui.add_space(12.0);
                ui.vertical(|ui| {
                    if model.is_none() {
                        hint(ui, "Load a model to hear the AI voice.");
                    } else if !pitch_ok {
                        hint(ui, "This model has no pitch input: it keeps the pitch you sing or speak.");
                    } else {
                        hint(ui, "Tip: +12 st turns a low voice into a high one when the model expects it.");
                    }
                });
            });
        });
    }
}
