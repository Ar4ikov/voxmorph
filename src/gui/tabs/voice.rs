use eframe::egui;
use eframe::egui::{Align2, CornerRadius, FontId, Pos2, RichText, Sense, Stroke, Ui, vec2};

use crate::gui::app::App;
use crate::gui::theme::*;
use crate::gui::widgets::*;
use crate::params::{Mode, NOTE_NAMES, Scale, note_name};

fn hz_to_midi(hz: f32) -> f32 {
    69.0 + 12.0 * (hz / 440.0).log2()
}

impl App {
    pub(in crate::gui) fn voice_tab(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if self.reset_tab_button(ui, "voice") {
                self.settings.voice = crate::params::VoiceSettings::default();
            }
        });
        card(ui, "Mode", |ui| {
            ui.horizontal(|ui| {
                let items: Vec<(Mode, &str)> = Mode::ALL.iter().map(|m| (*m, m.label())).collect();
                segmented(ui, &mut self.settings.mode, &items, "Voice changer: pitch / formant / auto-tune / robot. Vocoder: your voice shapes a synth, track or noise. Vocaloid: your voice is retuned to a melody.");
                ui.add_space(10.0);
                hint(
                    ui,
                    match self.settings.mode {
                        Mode::Voice => "Classic voice changer: shift pitch and formants, auto-tune, robot.",
                        Mode::Vocoder => "Your voice articulates a synth, a loaded track or noise. See the Vocoder tab.",
                        Mode::Vocaloid => "Your voice is retuned to a melody, like a singing synthesizer. See the Vocaloid tab.",
                        Mode::Ai => "A neural network converts your voice into another one. See the AI voice tab.",
                    },
                );
            });
        });
        ui.add_space(8.0);
        let shared = self.shared.clone();
        ui.columns(2, |cols| {
            card(&mut cols[0], "Pitch & character", |ui| {
                let v = &mut self.settings.voice;
                ui.horizontal_wrapped(|ui| {
                    Knob::new("Pitch", &mut v.pitch, -12.0, 12.0).default(0.0).unit(" st").tip("Raises or lowers your voice in semitones. +12 is one octave up (higher, chipmunk), -12 one octave down (deeper).").show(ui);
                    Knob::new("Formant", &mut v.formant, -12.0, 12.0).default(0.0).unit(" st").tip("Changes the size of the 'throat' without changing the note. Positive = smaller, brighter, more feminine or childlike; negative = bigger, darker, more masculine or monster-like.").show(ui);
                    Knob::new("Original mix", &mut v.original_mix, 0.0, 1.0).default(0.0).dec(2).tip("Mixes your untouched voice back in (delay-matched). Good for subtle thickening or a harmony effect.").show(ui);
                });
                ui.separator();
                toggle(ui, &mut v.robot, "Robot voice", "Flattens your pitch to one constant note for a classic monotone robot voice.");
                ui.add_enabled_ui(v.robot, |ui| {
                    Knob::new("Robot pitch", &mut v.robot_hz, 40.0, 400.0).default(110.0).unit(" Hz").dec(0).log().tip("The constant pitch of the robot voice. ~100 Hz is deep, ~250 Hz is a small robot.").show(ui);
                });
            });
            card(&mut cols[1], "Auto-tune", |ui| {
                let v = &mut self.settings.voice;
                toggle(ui, &mut v.autotune, "Auto-tune on", "Pulls your singing to the nearest note of the chosen scale.");
                ui.horizontal(|ui| {
                    caption(ui, "Key");
                    let mut key = v.key;
                    egui::ComboBox::from_id_salt("key").width(70.0).selected_text(NOTE_NAMES[key as usize % 12]).show_ui(ui, |ui| {
                        for (i, n) in NOTE_NAMES.iter().enumerate() {
                            ui.selectable_value(&mut key, i as u8, *n);
                        }
                    }).response.on_hover_text("The root note of your song's key.");
                    v.key = key;
                    caption(ui, "Scale");
                    combo(ui, "scale", &mut v.scale, &Scale::ALL, |s| s.label().to_string(), 140.0, "Which notes are allowed. Chromatic = every semitone (T-Pain effect), Major/Minor = notes of a normal song key.");
                });
                ui.horizontal_wrapped(|ui| {
                    Knob::new("Strength", &mut v.strength, 0.0, 1.0).default(1.0).dec(2).tip("How strongly the pitch is pulled to the scale. 1 = fully corrected, lower = keeps some of your natural drift.").show(ui);
                    Knob::new("Speed", &mut v.speed_ms, 0.0, 400.0).default(20.0).unit(" ms").dec(0).tip("How fast the correction acts. 0 ms = instant, hard 'robotic' auto-tune. 100+ ms = smooth and natural.").show(ui);
                });
            });
        });
        ui.add_space(8.0);
        let f0 = shared.meters.f0();
        let target = shared.meters.target_midi();
        card(ui, "Live pitch", |ui| {
            ui.horizontal(|ui| {
                if f0 > 40.0 {
                    let m = hz_to_midi(f0);
                    ui.label(RichText::new(note_name(m.round() as i32)).size(34.0).strong().color(ACCENT));
                    ui.vertical(|ui| {
                        ui.label(RichText::new(format!("{f0:.1} Hz")).size(15.0));
                        let cents = (m - m.round()) * 100.0;
                        caption(ui, &format!("{cents:+.0} cents"));
                    });
                } else {
                    ui.label(RichText::new("--").size(34.0).strong().color(TEXT_DIM));
                    ui.vertical(|ui| {
                        ui.label(RichText::new("no voice").size(15.0).color(TEXT_DIM));
                        caption(ui, "start the engine and sing");
                    });
                }
                ui.add_space(30.0);
                if target >= 0.0 {
                    ui.label(RichText::new("target").color(TEXT_DIM));
                    ui.label(
                        RichText::new(note_name(target.round() as i32)).size(34.0).strong().color(ACCENT2),
                    );
                } else {
                    ui.label(RichText::new("target").color(TEXT_DIM));
                    ui.label(RichText::new("--").size(34.0).strong().color(TEXT_DIM));
                }
            });
            tuner_bar(
                ui,
                if f0 > 40.0 { Some((hz_to_midi(f0) - hz_to_midi(f0).round()) * 100.0) } else { None },
                if f0 > 40.0 && target >= 0.0 {
                    Some((target - hz_to_midi(f0).round()) * 100.0)
                } else {
                    None
                },
            );
        });
    }
}

/// Needle shows how many cents you are off the nearest note; the cyan mark is the target.
fn tuner_bar(ui: &mut Ui, cents: Option<f32>, target: Option<f32>) {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 30.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(6), BG);
    let x_of = |c: f32| rect.center().x + c.clamp(-50.0, 50.0) / 50.0 * (rect.width() / 2.0 - 8.0);
    for c in (-50..=50).step_by(10) {
        let x = x_of(c as f32);
        let major = c % 50 == 0 || c == 0;
        p.line_segment(
            [Pos2::new(x, rect.bottom() - if major { 14.0 } else { 8.0 }), Pos2::new(x, rect.bottom() - 3.0)],
            Stroke::new(1.0, if c == 0 { GOOD } else { TEXT_DIM }),
        );
    }
    p.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 9.0),
        Align2::LEFT_CENTER,
        "flat",
        FontId::proportional(11.0),
        TEXT_DIM,
    );
    p.text(
        Pos2::new(rect.right() - 8.0, rect.top() + 9.0),
        Align2::RIGHT_CENTER,
        "sharp",
        FontId::proportional(11.0),
        TEXT_DIM,
    );
    if let Some(t) = target {
        let x = x_of(t);
        p.circle_filled(Pos2::new(x, rect.center().y), 4.0, ACCENT2);
    }
    if let Some(c) = cents {
        let x = x_of(c);
        let col = if c.abs() < 8.0 {
            GOOD
        } else if c.abs() < 25.0 {
            WARN
        } else {
            BAD
        };
        p.rect_filled(
            egui::Rect::from_center_size(Pos2::new(x, rect.center().y), vec2(4.0, rect.height() - 6.0)),
            CornerRadius::same(2),
            col,
        );
    }
    resp.on_hover_text("Tuner: the bar shows how far your voice is from the nearest note (centre = in tune). The cyan dot is where the correction is heading.");
}
