//! Pieces used by several tabs: track transport, waveform, piano roll, keyboard.
use std::sync::atomic::Ordering;

use eframe::egui;
use eframe::egui::{Align2, CornerRadius, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, vec2};

use crate::gui::app::App;
use crate::gui::theme::*;
use crate::gui::widgets::*;
use crate::melody::Melody;
use crate::params::note_name;

const KEYMAP: [(Key, u8); 17] = [
    (Key::A, 0),
    (Key::W, 1),
    (Key::S, 2),
    (Key::E, 3),
    (Key::D, 4),
    (Key::F, 5),
    (Key::T, 6),
    (Key::G, 7),
    (Key::Y, 8),
    (Key::H, 9),
    (Key::U, 10),
    (Key::J, 11),
    (Key::K, 12),
    (Key::O, 13),
    (Key::L, 14),
    (Key::P, 15),
    (Key::Semicolon, 16),
];

fn key_label(k: Key) -> &'static str {
    match k {
        Key::A => "A",
        Key::W => "W",
        Key::S => "S",
        Key::E => "E",
        Key::D => "D",
        Key::F => "F",
        Key::T => "T",
        Key::G => "G",
        Key::Y => "Y",
        Key::H => "H",
        Key::U => "U",
        Key::J => "J",
        Key::K => "K",
        Key::O => "O",
        Key::L => "L",
        Key::P => "P",
        _ => ";",
    }
}

pub fn fmt_time(s: f32) -> String {
    let s = s.max(0.0);
    format!("{}:{:04.1}", (s / 60.0) as u32, s % 60.0)
}

/// Waveform with playhead. Returns a seek fraction when the user clicks / drags.
fn wave_view(ui: &mut Ui, peaks: &[f32], pos: f32, height: f32) -> Option<f32> {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(6), BG);
    let w = rect.width();
    let mid = rect.center().y;
    let n = w as usize;
    if !peaks.is_empty() && n > 0 {
        for x in 0..n {
            let f = x as f32 / n as f32;
            let i0 = (f * peaks.len() as f32) as usize;
            let i1 = (((x + 1) as f32 / n as f32 * peaks.len() as f32) as usize).max(i0 + 1).min(peaks.len());
            let a = peaks[i0.min(peaks.len() - 1)..i1].iter().cloned().fold(0.0f32, f32::max).sqrt().min(1.0);
            let hh = (a * (height * 0.5 - 4.0)).max(0.5);
            let col = if f < pos { ACCENT2 } else { ACCENT_DIM };
            let xx = rect.left() + x as f32 + 0.5;
            p.line_segment([Pos2::new(xx, mid - hh), Pos2::new(xx, mid + hh)], Stroke::new(1.0, col));
        }
    }
    let px = rect.left() + pos.clamp(0.0, 1.0) * w;
    p.line_segment(
        [Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())],
        Stroke::new(1.5, egui::Color32::WHITE),
    );
    if resp.clicked() || resp.dragged() {
        resp.interact_pointer_pos().map(|pp| ((pp.x - rect.left()) / w).clamp(0.0, 1.0))
    } else {
        None
    }
}

/// Piano roll of a melody; returns a seek fraction on click.
pub fn piano_roll(ui: &mut Ui, m: &Melody, height: f32, playhead: Option<f32>) -> Option<f32> {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(6), BG);
    if m.notes.is_empty() || m.length <= 0.0 {
        p.text(rect.center(), Align2::CENTER_CENTER, "No melody yet", FontId::proportional(13.0), TEXT_DIM);
        return None;
    }
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for n in &m.notes {
        lo = lo.min(n.midi);
        hi = hi.max(n.midi);
    }
    let lo = lo.floor() - 1.0;
    let hi = (hi.ceil() + 1.0).max(lo + 11.0);
    let rows = hi - lo + 1.0;
    let rh = (rect.height() - 6.0) / rows;
    // faint octave lines on every C
    let mut c = (lo / 12.0).ceil() * 12.0;
    while c <= hi {
        let y = rect.bottom() - 3.0 - (c - lo + 0.5) * rh;
        p.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.0, CARD_STROKE),
        );
        p.text(
            Pos2::new(rect.left() + 4.0, y - 6.0),
            Align2::LEFT_CENTER,
            note_name(c as i32),
            FontId::proportional(10.0),
            TEXT_DIM,
        );
        c += 12.0;
    }
    let total = m.length.max(0.001);
    for n in &m.notes {
        let x0 = rect.left() + n.start / total * rect.width();
        let x1 = (rect.left() + (n.start + n.dur) / total * rect.width()).max(x0 + 2.0);
        let y = rect.bottom() - 3.0 - (n.midi - lo + 1.0) * rh;
        let r = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, y + rh.max(2.0) - 1.0));
        let active = playhead.is_some_and(|ph| ph * total >= n.start && ph * total <= n.start + n.dur);
        p.rect_filled(r, CornerRadius::same(2), if active { ACCENT2 } else { ACCENT });
    }
    if let Some(ph) = playhead {
        let x = rect.left() + ph.clamp(0.0, 1.0) * rect.width();
        p.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            Stroke::new(1.5, egui::Color32::WHITE),
        );
    }
    if resp.clicked() || resp.dragged() {
        resp.interact_pointer_pos().map(|pp| ((pp.x - rect.left()) / rect.width()).clamp(0.0, 1.0))
    } else {
        None
    }
}

impl App {
    /// Pick an audio file and decode it in the background.
    pub fn load_track_dialog(&mut self, ctx: &egui::Context) {
        let mut d = rfd::FileDialog::new()
            .add_filter(
                "Audio",
                &["wav", "mp3", "flac", "ogg", "m4a", "aac", "aif", "aiff", "mp4", "mkv", "webm"],
            )
            .add_filter("All files", &["*"]);
        if let Some(dir) = self.start_dir() {
            d = d.set_directory(dir);
        }
        if let Some(p) = d.pick_file() {
            self.remember_dir(&p);
            self.spawn_load_track(ctx, p);
        }
    }

    /// Track loader + player (also used as melody transport).
    pub fn transport_card(&mut self, ui: &mut Ui, title: &str, show_track_level: bool) {
        let shared = self.shared.clone();
        let ctx = ui.ctx().clone();
        card(ui, title, |ui| {
            let track = shared.track.load_full();
            ui.horizontal(|ui| {
                if ui
                    .button("Load audio file...")
                    .on_hover_text(
                        "Open any mp3 / wav / flac / ogg / m4a file. It is decoded in the background.",
                    )
                    .clicked()
                {
                    self.load_track_dialog(&ctx);
                }
                if self.track_loading {
                    ui.spinner();
                    caption(ui, "Decoding...");
                } else if let Some(t) = &track {
                    ui.label(egui::RichText::new(&t.name).strong());
                    caption(ui, &fmt_time(t.seconds()));
                    if ui.small_button("Unload").on_hover_text("Remove the loaded track.").clicked() {
                        shared.playing.store(false, Ordering::Relaxed);
                        shared.track.store(None);
                        self.track_peaks.clear();
                    }
                } else {
                    caption(ui, "No track loaded");
                }
            });
            let len = shared.transport_length();
            let pos = shared.position_seconds();
            let frac = if len > 0.0 { (pos / len).clamp(0.0, 1.0) } else { 0.0 };
            let mut seek: Option<f32> = None;
            if track.is_some() {
                seek = wave_view(ui, &self.track_peaks, frac, 64.0);
            }
            ui.horizontal(|ui| {
                let playing = shared.playing.load(Ordering::Relaxed);
                if icon_button(
                    ui,
                    if playing { Icon::Pause } else { Icon::Play },
                    playing,
                    if playing { "Pause" } else { "Play the track / melody (it loops if Loop is on)." },
                )
                .clicked()
                {
                    shared.playing.store(!playing, Ordering::Relaxed);
                }
                if icon_button(ui, Icon::Stop, false, "Stop and return to the start.").clicked() {
                    shared.playing.store(false, Ordering::Relaxed);
                    shared.seek_seconds(0.0);
                }
                ui.label(format!("{} / {}", fmt_time(pos), fmt_time(len)));
                let mut p = pos;
                ui.spacing_mut().slider_width = (ui.available_width() - 190.0).max(80.0);
                if len > 0.0
                    && ui
                        .add(egui::Slider::new(&mut p, 0.0..=len).show_value(false))
                        .on_hover_text("Seek")
                        .changed()
                {
                    seek = Some(p / len);
                }
                toggle(
                    ui,
                    &mut self.settings.loop_track,
                    "Loop",
                    "Restart from the beginning when the end is reached.",
                );
            });
            if let Some(f) = seek {
                shared.seek_seconds(f * len);
            }
            if show_track_level {
                ui.horizontal(|ui| {
                    Knob::new("Track level", &mut self.settings.track_level, 0.0, 1.5).default(0.0).dec(2).tip("How loud the loaded track itself is in the output (like a backing track). 0 = only the processed voice is heard.").show(ui);
                    ui.vertical(|ui| {
                        ui.add_space(14.0);
                        hint(ui, "Tip: raise it to hear the track mixed with your voice, e.g. for karaoke.");
                    });
                });
            }
        });
    }

    pub fn keyboard_card(&mut self, ui: &mut Ui) {
        let shared = self.shared.clone();
        card(ui, "Live keyboard", |ui| {
            ui.horizontal(|ui| {
                hint(ui, "Click the keys, or play with your computer keyboard: A S D F G H J K L are the white keys, W E T Y U O P the black ones. Z / X change the octave.");
            });
            let base = 12 * (self.kb_octave + 1);
            let first = base - 12;
            let keys = 37;
            let h = 96.0;
            let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click_and_drag());
            let is_white = |m: i32| matches!(m.rem_euclid(12), 0 | 2 | 4 | 5 | 7 | 9 | 11);
            let nwhite = (first..first + keys).filter(|&m| is_white(m)).count() as f32;
            let ww = rect.width() / nwhite;
            let held = shared.held_notes();
            let mut white_rects = Vec::new();
            let mut black_rects = Vec::new();
            let mut wi = 0.0;
            for m in first..first + keys {
                if is_white(m) {
                    white_rects.push((
                        m,
                        Rect::from_min_size(Pos2::new(rect.left() + wi * ww, rect.top()), vec2(ww - 1.0, h)),
                    ));
                    wi += 1.0;
                } else {
                    let x = rect.left() + wi * ww - ww * 0.3;
                    black_rects
                        .push((m, Rect::from_min_size(Pos2::new(x, rect.top()), vec2(ww * 0.6, h * 0.62))));
                }
            }
            let hit = |pos: Pos2| -> Option<u8> {
                black_rects
                    .iter()
                    .find(|(_, r)| r.contains(pos))
                    .or_else(|| white_rects.iter().find(|(_, r)| r.contains(pos)))
                    .map(|(m, _)| *m as u8)
            };
            let down = resp.is_pointer_button_down_on();
            let new = if down { ui.input(|i| i.pointer.interact_pos()).and_then(hit) } else { None };
            if new != self.mouse_note {
                if let Some(o) = self.mouse_note {
                    shared.set_key(o, false);
                }
                if let Some(n) = new {
                    shared.set_key(n, true);
                }
                self.mouse_note = new;
            }
            let p = ui.painter_at(rect);
            let is_held = |m: i32| (0..128).contains(&m) && (held >> m) & 1 == 1;
            let hover = ui.input(|i| i.pointer.hover_pos()).filter(|pp| rect.contains(*pp)).and_then(hit);
            for (m, r) in &white_rects {
                let col = if is_held(*m) {
                    ACCENT
                } else if hover == Some(*m as u8) {
                    egui::Color32::from_rgb(214, 218, 235)
                } else {
                    egui::Color32::from_rgb(236, 238, 246)
                };
                p.rect_filled(*r, CornerRadius { nw: 0, ne: 0, sw: 5, se: 5 }, col);
                if m.rem_euclid(12) == 0 {
                    p.text(
                        Pos2::new(r.center().x, r.bottom() - 9.0),
                        Align2::CENTER_CENTER,
                        note_name(*m),
                        FontId::proportional(10.5),
                        egui::Color32::from_rgb(90, 96, 120),
                    );
                }
            }
            for (m, r) in &black_rects {
                let col = if is_held(*m) {
                    ACCENT2
                } else if hover == Some(*m as u8) {
                    egui::Color32::from_rgb(60, 66, 90)
                } else {
                    egui::Color32::from_rgb(22, 25, 38)
                };
                p.rect_filled(*r, CornerRadius { nw: 0, ne: 0, sw: 4, se: 4 }, col);
                p.rect_stroke(
                    *r,
                    CornerRadius { nw: 0, ne: 0, sw: 4, se: 4 },
                    Stroke::new(1.0, CARD_STROKE),
                    StrokeKind::Inside,
                );
            }
            // QWERTY labels
            for (k, off) in KEYMAP {
                let m = base + off as i32;
                let lab = key_label(k);
                if let Some((_, r)) = white_rects.iter().find(|(mm, _)| *mm == m) {
                    p.text(
                        Pos2::new(r.center().x, r.top() + h * 0.7),
                        Align2::CENTER_CENTER,
                        lab,
                        FontId::proportional(11.0),
                        ACCENT_DIM,
                    );
                } else if let Some((_, r)) = black_rects.iter().find(|(mm, _)| *mm == m) {
                    p.text(
                        Pos2::new(r.center().x, r.top() + h * 0.45),
                        Align2::CENTER_CENTER,
                        lab,
                        FontId::proportional(11.0),
                        TEXT_DIM,
                    );
                }
            }
            resp.on_hover_text(
                "Hold a key to sing through the synth / melody voice. Glide with the mouse across keys.",
            );
            ui.horizontal(|ui| {
                caption(
                    ui,
                    &format!(
                        "Computer keyboard starts at {} (Z = octave down, X = octave up)",
                        note_name(base)
                    ),
                );
                let held_names: Vec<String> = (0..128).filter(|&m| is_held(m)).map(note_name).collect();
                if !held_names.is_empty() {
                    ui.label(egui::RichText::new(held_names.join("  ")).color(ACCENT2).strong());
                }
            });
        });
    }

    /// Process QWERTY note keys.
    pub fn handle_keyboard(&mut self, ctx: &egui::Context) {
        let active = matches!(self.tab, crate::gui::app::Tab::Vocoder | crate::gui::app::Tab::Vocaloid)
            && !ctx.egui_wants_keyboard_input();
        let base = 12 * (self.kb_octave + 1);
        if active {
            if ctx.input(|i| i.key_pressed(Key::Z)) {
                self.kb_octave = (self.kb_octave - 1).max(1);
            }
            if ctx.input(|i| i.key_pressed(Key::X)) {
                self.kb_octave = (self.kb_octave + 1).min(7);
            }
        }
        for (i, (k, off)) in KEYMAP.iter().enumerate() {
            let down = active && ctx.input(|inp| inp.key_down(*k) && !inp.modifiers.command);
            match (down, self.kb_held[i]) {
                (true, None) => {
                    let n = (base + *off as i32).clamp(0, 127) as u8;
                    self.shared.set_key(n, true);
                    self.kb_held[i] = Some(n);
                }
                (false, Some(n)) => {
                    self.shared.set_key(n, false);
                    self.kb_held[i] = None;
                }
                _ => {}
            }
        }
    }
}
