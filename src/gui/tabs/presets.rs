use std::sync::atomic::Ordering;

use eframe::egui;
use eframe::egui::{Align2, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Ui, vec2};

use crate::gui::app::App;
use crate::gui::theme::*;
use crate::gui::widgets::*;
use crate::presets::{self, Preset};

/// Grid of selectable preset cards. Returns the clicked preset.
fn preset_grid(ui: &mut Ui, items: &[&Preset], selected: &str) -> Option<Preset> {
    let gap = 10.0;
    let avail = ui.available_width();
    let cols = (((avail + gap) / (230.0 + gap)).floor() as usize).max(1);
    let w = (avail - gap * (cols as f32 - 1.0)) / cols as f32;
    let mut clicked = None;
    for row in items.chunks(cols) {
        let galleys: Vec<_> = row
            .iter()
            .map(|p| {
                ui.painter().layout(p.description.clone(), FontId::proportional(12.0), TEXT_DIM, w - 24.0)
            })
            .collect();
        let h = 34.0 + galleys.iter().map(|g| g.size().y).fold(0.0, f32::max) + 10.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (p, g) in row.iter().zip(galleys) {
                let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
                let sel = p.name == selected;
                let fill = if sel {
                    ACCENT_DIM.gamma_multiply(0.55)
                } else if resp.hovered() {
                    WIDGET
                } else {
                    CARD
                };
                let stroke = if sel {
                    Stroke::new(1.5, ACCENT)
                } else {
                    Stroke::new(1.0, if resp.hovered() { ACCENT_DIM } else { CARD_STROKE })
                };
                let pt = ui.painter();
                pt.rect_filled(rect, CornerRadius::same(9), fill);
                pt.rect_stroke(rect, CornerRadius::same(9), stroke, StrokeKind::Inside);
                pt.text(
                    Pos2::new(rect.left() + 12.0, rect.top() + 18.0),
                    Align2::LEFT_CENTER,
                    &p.name,
                    FontId::proportional(15.0),
                    if sel { egui::Color32::WHITE } else { TEXT },
                );
                pt.galley(Pos2::new(rect.left() + 12.0, rect.top() + 34.0), g, TEXT_DIM);
                if sel {
                    pt.circle_filled(Pos2::new(rect.right() - 14.0, rect.top() + 18.0), 4.5, ACCENT2);
                }
                if resp.clicked() {
                    clicked = Some((*p).clone());
                }
                resp.on_hover_text(format!("{}\n\nClick to apply.", p.description));
            }
        });
    }
    let _ = Rect::NOTHING;
    clicked
}

impl App {
    pub(in crate::gui) fn presets_tab(&mut self, ui: &mut Ui) {
        let mut apply: Option<Preset> = None;
        card(ui, "Start over", |ui| {
            ui.horizontal(|ui| {
                let armed = self.reset_armed.is_some_and(|t| t.elapsed().as_secs_f32() < 4.0);
                let text = if armed { "Click again to confirm" } else { "Reset everything to defaults" };
                let btn = egui::Button::new(RichText::new(text).strong()).fill(if armed { WARN.gamma_multiply(0.5) } else { WIDGET });
                if ui.add(btn).on_hover_text("Puts every voice, vocoder, vocaloid, effect and level setting back to factory defaults. Your audio devices, loaded track and melody stay.").clicked() {
                    if armed {
                        self.reset_armed = None;
                        self.reset_all();
                    } else {
                        self.reset_armed = Some(std::time::Instant::now());
                    }
                }
                ui.add_space(10.0);
                hint(ui, "Sounds worse than before? Reset, then pick a preset below - a preset now replaces all settings, including levels.");
            });
        });
        ui.add_space(8.0);
        let selected = self.cfg.preset.clone();

        // Built-in, grouped by category (in order of appearance).
        let mut cats: Vec<String> = Vec::new();
        for p in &self.builtin {
            if !cats.contains(&p.category) {
                cats.push(p.category.clone());
            }
        }
        for cat in &cats {
            ui.label(RichText::new(cat.to_uppercase()).size(12.0).strong().color(ACCENT));
            let items: Vec<&Preset> = self.builtin.iter().filter(|p| &p.category == cat).collect();
            if let Some(p) = preset_grid(ui, &items, &selected) {
                apply = Some(p);
            }
            ui.add_space(6.0);
        }

        // User presets.
        let mut delete: Option<String> = None;
        let mut export: Option<Preset> = None;
        let mut save_now = false;
        let mut import = false;
        card(ui, "My presets", |ui| {
            ui.horizontal(|ui| {
                let te = egui::TextEdit::singleline(&mut self.new_preset_name)
                    .hint_text("Name for the current settings")
                    .desired_width(220.0);
                ui.add(te)
                    .on_hover_text("Type a name, then press Save to store all current settings as a preset.");
                if ui
                    .add_enabled(!self.new_preset_name.trim().is_empty(), egui::Button::new("Save current"))
                    .on_hover_text("Save the current settings as a user preset.")
                    .clicked()
                {
                    save_now = true;
                }
                if ui
                    .button("Import JSON...")
                    .on_hover_text("Load a preset file shared by someone else.")
                    .clicked()
                {
                    import = true;
                }
            });
            if self.user_presets.is_empty() {
                hint(ui, "No saved presets yet.");
            }
            for p in &self.user_presets {
                ui.horizontal(|ui| {
                    let sel = p.name == selected;
                    if ui.selectable_label(sel, &p.name).on_hover_text("Apply this preset").clicked() {
                        apply = Some(p.clone());
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Delete").on_hover_text("Delete this preset file.").clicked() {
                            delete = Some(p.name.clone());
                        }
                        if ui
                            .small_button("Export...")
                            .on_hover_text("Save this preset as a JSON file to share.")
                            .clicked()
                        {
                            export = Some(p.clone());
                        }
                    });
                });
            }
        });

        if save_now {
            let name = self.new_preset_name.trim().to_owned();
            let p = Preset {
                name: name.clone(),
                category: "My presets".into(),
                description: "User preset".into(),
                settings: self.settings,
            };
            match presets::save_user_preset(&p) {
                Ok(_) => {
                    self.user_presets = presets::load_user_presets();
                    self.cfg.preset = name.clone();
                    self.new_preset_name.clear();
                    self.info(format!("Saved preset \"{name}\""));
                }
                Err(e) => self.err(format!("Could not save preset: {e}")),
            }
        }
        if let Some(n) = delete {
            match presets::delete_user_preset(&n) {
                Ok(_) => self.user_presets = presets::load_user_presets(),
                Err(e) => self.err(format!("Could not delete preset: {e}")),
            }
        }
        if let Some(p) = export
            && let Some(path) = rfd::FileDialog::new()
                .set_file_name(format!("{}.json", p.name))
                .add_filter("Preset", &["json"])
                .save_file()
        {
            match presets::export_preset(&path, &p) {
                Ok(_) => self.info(format!("Exported to {}", path.display())),
                Err(e) => self.err(format!("Export failed: {e}")),
            }
        }
        if import {
            let mut d = rfd::FileDialog::new().add_filter("Preset", &["json"]);
            if let Some(dir) = self.start_dir() {
                d = d.set_directory(dir);
            }
            if let Some(path) = d.pick_file() {
                self.remember_dir(&path);
                match presets::import_preset(&path) {
                    Ok(p) => match presets::save_user_preset(&p) {
                        Ok(_) => {
                            self.user_presets = presets::load_user_presets();
                            self.info(format!("Imported preset \"{}\"", p.name));
                            apply = Some(p);
                        }
                        Err(e) => self.err(format!("Could not store preset: {e}")),
                    },
                    Err(e) => self.err(e),
                }
            }
        }
        if let Some(p) = apply {
            self.apply_preset(&p);
            self.mark_dirty();
        }

        ui.add_space(8.0);
        self.export_card(ui);
    }

    fn export_card(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        card(ui, "Process a file", |ui| {
            hint(
                ui,
                "Run a recorded voice file through the current settings (and the loaded track / melody) and save the result as a 48 kHz WAV. Nothing needs to be running.",
            );
            ui.horizontal(|ui| {
                if ui
                    .button("Choose voice file...")
                    .on_hover_text("The recording to process (wav, mp3, flac, ogg, m4a ...).")
                    .clicked()
                {
                    let mut d = rfd::FileDialog::new()
                        .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a", "aac", "aif", "aiff"]);
                    if let Some(dir) = self.start_dir() {
                        d = d.set_directory(dir);
                    }
                    if let Some(p) = d.pick_file() {
                        self.remember_dir(&p);
                        if self.export.out.is_none() {
                            let stem = p
                                .file_stem()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "voice".into());
                            self.export.out = Some(p.with_file_name(format!("{stem}_voxmorph.wav")));
                        }
                        self.spawn_load_export_voice(&ctx, p);
                    }
                }
                if self.export.loading {
                    ui.spinner();
                    caption(ui, "Decoding...");
                } else if let Some(v) = &self.export.voice {
                    ui.label(format!("{} ({:.1} s)", v.name, v.seconds()));
                } else {
                    caption(ui, "No file chosen");
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .button("Choose output file...")
                    .on_hover_text("Where to save the processed WAV.")
                    .clicked()
                {
                    let mut d =
                        rfd::FileDialog::new().add_filter("WAV", &["wav"]).set_file_name("voxmorph_out.wav");
                    if let Some(dir) = self.start_dir() {
                        d = d.set_directory(dir);
                    }
                    if let Some(p) = d.save_file() {
                        self.remember_dir(&p);
                        self.export.out = Some(p);
                    }
                }
                match &self.export.out {
                    Some(o) => ui.label(o.display().to_string()),
                    None => ui.label(RichText::new("No output chosen").color(TEXT_DIM)),
                };
            });
            ui.horizontal(|ui| {
                let ready = self.export.voice.is_some() && self.export.out.is_some() && !self.export.busy;
                if ui
                    .add_enabled(ready, egui::Button::new(RichText::new("Render").strong()).fill(ACCENT))
                    .on_hover_text("Process the file with the current settings.")
                    .clicked()
                {
                    self.spawn_render(&ctx);
                }
                if self.export.busy {
                    let p = f32::from_bits(self.export.progress.load(Ordering::Relaxed)).clamp(0.0, 1.0);
                    ui.add(egui::ProgressBar::new(p).desired_width(300.0).show_percentage());
                }
            });
        });
    }
}
