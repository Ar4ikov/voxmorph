use std::sync::Arc;
use std::sync::atomic::Ordering;

use eframe::egui;
use eframe::egui::{RichText, Ui};

use super::shared::piano_roll;
use crate::gui::app::{App, melody_summary};
use crate::gui::theme::*;
use crate::gui::widgets::*;
use crate::melody::Melody;
use crate::params::Mode;

impl App {
    pub(in crate::gui) fn vocaloid_tab(&mut self, ui: &mut Ui) {
        self.mode_banner(ui, Mode::Vocaloid);
        ui.horizontal(|ui| {
            if self.reset_tab_button(ui, "vocaloid") {
                self.settings.vocaloid = crate::params::VocaloidSettings::default();
            }
        });
        let ctx = ui.ctx().clone();
        let shared = self.shared.clone();
        card(ui, "How it works", |ui| {
            ui.label("Sing or talk into the microphone: your voice is retuned note by note to a melody, like a singing synthesizer. Pick a melody source below, press play (or hold keys on the live keyboard), and just say the words.");
        });
        ui.add_space(8.0);
        ui.columns(2, |cols| {
            card(&mut cols[0], "Melody", |ui| {
                caption(ui, "Typed melody");
                let te = egui::TextEdit::multiline(&mut self.cfg.melody_text).desired_rows(3).desired_width(f32::INFINITY).hint_text("bpm=100 C4 D4 E4:2 R G4").font(egui::TextStyle::Monospace);
                if ui.add(te).on_hover_text("Notes separated by spaces. Example: bpm=120 C4 D4 E4:2 R G4").changed() {
                    self.mark_dirty();
                }
                hint(ui, "Notation: C4 D#4 Bb3 = notes, :2 = length in beats (default 1), R = rest, bpm=120 sets the tempo.");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Apply").on_hover_text("Parse the text and use it as the melody.").clicked() {
                        match Melody::parse_text(&self.cfg.melody_text) {
                            Ok(m) => {
                                self.melody_info = melody_summary(&m);
                                shared.melody.store(Some(Arc::new(m)));
                                self.info("Melody applied.");
                            }
                            Err(e) => self.err(format!("Melody text: {e}")),
                        }
                    }
                    if ui.button("Import MIDI...").on_hover_text("Use the first melodic track of a .mid file as the melody.").clicked() {
                        let mut d = rfd::FileDialog::new().add_filter("MIDI", &["mid", "midi"]);
                        if let Some(dir) = self.start_dir() {
                            d = d.set_directory(dir);
                        }
                        if let Some(p) = d.pick_file() {
                            self.remember_dir(&p);
                            self.spawn_load_midi(&ctx, p);
                        }
                    }
                    let has_track = shared.track.load().is_some();
                    if ui.add_enabled(has_track && !self.melody_loading, egui::Button::new("Melody from loaded track")).on_hover_text("Detects the sung / played notes of the loaded track (load one in the transport card on the right) and uses them as the melody. Works best with a single voice or instrument.").clicked() {
                        self.spawn_melody_from_track(&ctx);
                    }
                    if self.melody_loading {
                        ui.spinner();
                    }
                    if ui.button("Clear").on_hover_text("Remove the current melody.").clicked() {
                        shared.melody.store(None);
                        self.melody_info.clear();
                    }
                });
                let m = shared.melody.load_full();
                match &m {
                    Some(m) => ui.label(RichText::new(format!("{}  -  {}", m.name, self.melody_info)).color(ACCENT2)),
                    None => ui.label(RichText::new("No melody loaded").color(TEXT_DIM)),
                };
                let len = shared.transport_length();
                let ph = (len > 0.0).then(|| shared.position_seconds() / len);
                if let Some(m) = &m {
                    // The roll covers the melody; the playhead only matches when the melody defines the transport.
                    let ph = if shared.track.load().is_some() { Some(shared.position_seconds() / m.length.max(0.01)) } else { ph };
                    if let Some(f) = piano_roll(ui, m, 110.0, ph) {
                        shared.seek_seconds(f * m.length);
                    }
                } else {
                    let empty = Melody::new("", Vec::new());
                    piano_roll(ui, &empty, 110.0, None);
                }
            });
            self.transport_card(&mut cols[1], "Transport", false);
        });
        ui.add_space(8.0);
        card(ui, "Singing voice", |ui| {
            let v = &mut self.settings.vocaloid;
            ui.horizontal_wrapped(|ui| {
                Knob::new("Voice level", &mut v.voice_level, 0.0, 1.5).default(1.0).dec(2).tip("Level of your own voice, retuned to the melody.").show(ui);
                Knob::new("Synth level", &mut v.synth_level, 0.0, 1.5).default(0.0).dec(2).tip("Level of the synthetic vocoded 'choir' that sings the melody with your words. Mix with your voice for a layered vocaloid sound.").show(ui);
                Knob::new("Transpose", &mut v.transpose, -24.0, 24.0).default(0.0).unit(" st").dec(0).tip("Moves the whole melody up or down in semitones.").show(ui);
                Knob::new("Retune", &mut v.retune_ms, 0.0, 300.0).default(0.0).unit(" ms").dec(0).tip("Retune speed: 0 = snaps instantly (robotic), higher = glides smoothly into notes (more human).").show(ui);
                Knob::new("Formant", &mut v.formant, -12.0, 12.0).default(0.0).unit(" st").tip("Changes the character of the voice (negative = deeper, positive = brighter) without changing the notes.").show(ui);
                Knob::new("Vibrato", &mut v.vibrato_cents, 0.0, 100.0).default(0.0).unit(" ct").dec(0).tip("Depth of artificial vibrato in cents. 20-40 sounds natural.").show(ui);
                Knob::new("Vib. rate", &mut v.vibrato_rate, 2.0, 9.0).default(5.5).unit(" Hz").tip("Speed of the vibrato.").show(ui);
                Knob::new("Vib. delay", &mut v.vibrato_delay_ms, 0.0, 1000.0).default(250.0).unit(" ms").dec(0).tip("How long a note is held before the vibrato fades in.").show(ui);
                ui.vertical(|ui| {
                    ui.add_space(14.0);
                    toggle(ui, &mut v.follow_octave, "Follow my octave", "Keeps the melody in the octave you sing in, so you do not have to hit the exact octave. Turn off to force the written octave.");
                });
            });
        });
        ui.add_space(8.0);
        self.keyboard_card(ui);
        let _ = Ordering::Relaxed;
    }
}
