//! Custom widgets: rotary knob, toggle switch, segmented control, meters, cards.
use std::f32::consts::PI;

use eframe::egui;
use eframe::egui::{
    Align2, Color32, CornerRadius, FontId, Key, Margin, Pos2, Rect, Response, RichText, Sense, Shape, Stroke,
    StrokeKind, Ui, Vec2, vec2,
};

use super::theme::*;

// ------------------------------------------------------------------ knob

pub struct Knob<'a> {
    value: &'a mut f32,
    min: f32,
    max: f32,
    default: f32,
    label: &'a str,
    unit: &'a str,
    decimals: usize,
    tip: &'a str,
    log: bool,
}

impl<'a> Knob<'a> {
    pub fn new(label: &'a str, value: &'a mut f32, min: f32, max: f32) -> Self {
        let default = (*value).clamp(min, max);
        Self { value, min, max, default, label, unit: "", decimals: 1, tip: "", log: false }
    }
    pub fn default(mut self, d: f32) -> Self {
        self.default = d;
        self
    }
    pub fn unit(mut self, u: &'a str) -> Self {
        self.unit = u;
        self
    }
    pub fn dec(mut self, d: usize) -> Self {
        self.decimals = d;
        self
    }
    pub fn tip(mut self, t: &'a str) -> Self {
        self.tip = t;
        self
    }
    pub fn log(mut self) -> Self {
        self.log = true;
        self
    }

    fn to_norm(&self, v: f32) -> f32 {
        if self.log {
            ((v.max(self.min) / self.min).ln() / (self.max / self.min).ln()).clamp(0.0, 1.0)
        } else {
            ((v - self.min) / (self.max - self.min)).clamp(0.0, 1.0)
        }
    }
    fn value_at(&self, n: f32) -> f32 {
        let n = n.clamp(0.0, 1.0);
        if self.log { self.min * (self.max / self.min).powf(n) } else { self.min + n * (self.max - self.min) }
    }

    /// Returns true when the value changed.
    pub fn show(self, ui: &mut Ui) -> bool {
        let (w, h) = (74.0, 92.0);
        let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click_and_drag());
        let before = *self.value;
        let mut n = self.to_norm(*self.value);
        let dn = self.to_norm(self.default);
        let id = resp.id;
        let raw_id = id.with("raw");
        let edit_id = id.with("edit");
        let value_rect =
            Rect::from_center_size(Pos2::new(rect.center().x, rect.bottom() - 8.0), vec2(w, 18.0));
        let fine = ui.input(|i| i.modifiers.shift || i.modifiers.ctrl);

        // typed entry: click the number under the knob
        let mut editing: Option<String> = ui.data(|d| d.get_temp(edit_id));
        let clicked_value =
            resp.clicked() && resp.interact_pointer_pos().is_some_and(|p| value_rect.contains(p));

        if resp.double_clicked() {
            *self.value = self.default;
            ui.data_mut(|d| d.remove::<String>(edit_id));
            editing = None;
        } else if clicked_value && editing.is_none() {
            editing = Some(format!("{:.*}", self.decimals, *self.value));
        } else if resp.drag_started() {
            ui.data_mut(|d| d.insert_temp(raw_id, n));
        } else if resp.dragged() {
            // drag in ANY direction: right or up = more, left or down = less. The raw position is
            // accumulated separately so small moves are never lost to rounding or the
            // default detent below.
            let d = resp.drag_delta();
            let mut raw: f32 = ui.data(|m| m.get_temp(raw_id)).unwrap_or(n);
            raw = (raw + (d.x - d.y) / 200.0 * if fine { 0.15 } else { 1.0 }).clamp(0.0, 1.0);
            ui.data_mut(|m| m.insert_temp(raw_id, raw));
            // gentle detent at the default (only while passing through it)
            n = if (raw - dn).abs() < 0.012 { dn } else { raw };
            *self.value = if n == dn { self.default } else { self.value_at(n) };
        } else if resp.hovered() {
            // mouse wheel / touchpad: consume it so the page does not scroll at the same time
            let s = ui.input(|i| i.smooth_scroll_delta.y + i.smooth_scroll_delta.x);
            if s != 0.0 {
                ui.input_mut(|i| i.smooth_scroll_delta = Vec2::ZERO);
                // one wheel notch (~50 px) = 2.5 % of the range
                n = (n + s / 2000.0 * if fine { 0.2 } else { 1.0 }).clamp(0.0, 1.0);
                *self.value = self.value_at(n);
            }
            // arrow keys while hovered
            let k = ui.input(|i| {
                (i.key_pressed(Key::ArrowUp) || i.key_pressed(Key::ArrowRight)) as i32
                    - (i.key_pressed(Key::ArrowDown) || i.key_pressed(Key::ArrowLeft)) as i32
            });
            if k != 0 && editing.is_none() {
                n = (n + k as f32 * if fine { 0.005 } else { 0.02 }).clamp(0.0, 1.0);
                *self.value = self.value_at(n);
            }
        }
        if *self.value != before && *self.value != self.default {
            let p = 10f32.powi(self.decimals as i32 + 1);
            *self.value = (*self.value * p).round() / p;
        }
        if let Some(mut text) = editing {
            let r = ui.put(
                Rect::from_center_size(value_rect.center(), vec2(w - 6.0, 20.0)),
                egui::TextEdit::singleline(&mut text)
                    .id(edit_id.with("te"))
                    .align(Align2::CENTER_CENTER)
                    .font(FontId::proportional(12.5)),
            );
            if !r.has_focus() && !r.lost_focus() {
                r.request_focus();
            }
            let done = r.lost_focus();
            let cancel = ui.input(|i| i.key_pressed(Key::Escape));
            if done && !cancel {
                let t = text.trim().trim_end_matches(self.unit.trim()).trim().replace(',', ".");
                if let Ok(v) = t.parse::<f32>() {
                    if v.is_finite() {
                        *self.value = v;
                    }
                }
            }
            ui.data_mut(|d| {
                if done || cancel {
                    d.remove::<String>(edit_id);
                } else {
                    d.insert_temp(edit_id, text);
                }
            });
        }
        *self.value = self.value.clamp(self.min, self.max);
        let n = self.to_norm(*self.value);
        let is_editing = ui.data(|d| d.get_temp::<String>(edit_id).is_some());

        let p = ui.painter_at(rect);
        let active = resp.hovered() || resp.dragged();
        p.text(
            Pos2::new(rect.center().x, rect.top() + 8.0),
            Align2::CENTER_CENTER,
            self.label,
            FontId::proportional(12.0),
            if active { TEXT } else { TEXT_DIM },
        );
        let c = Pos2::new(rect.center().x, rect.top() + 46.0);
        let r = 26.0;
        let arc = |a0: f32, a1: f32, rad: f32, col: Color32, wd: f32| {
            let steps = (((a1 - a0).abs() / 0.1) as usize).max(2);
            let pts: Vec<Pos2> = (0..=steps)
                .map(|k| {
                    let a = a0 + (a1 - a0) * k as f32 / steps as f32;
                    c + Vec2::angled(a) * rad
                })
                .collect();
            Shape::line(pts, Stroke::new(wd, col))
        };
        let a_start = 0.75 * PI;
        let a_end = 2.25 * PI;
        p.add(arc(a_start, a_end, r - 2.0, WIDGET, 4.5));
        let bipolar = self.min < 0.0 && self.max > 0.0 && !self.log;
        let zero_n = if bipolar { self.to_norm(0.0) } else { 0.0 };
        let a_val = a_start + n * (a_end - a_start);
        let a_zero = a_start + zero_n * (a_end - a_start);
        if (a_val - a_zero).abs() > 0.01 {
            p.add(arc(
                a_zero.min(a_val),
                a_zero.max(a_val),
                r - 2.0,
                if active { ACCENT2 } else { ACCENT },
                4.5,
            ));
        }
        p.circle_filled(c, r - 8.0, if active { WIDGET_HOVER } else { BG });
        p.circle_stroke(c, r - 8.0, Stroke::new(1.0, CARD_STROKE));
        p.line_segment(
            [c + Vec2::angled(a_val) * (r - 17.0), c + Vec2::angled(a_val) * (r - 9.5)],
            Stroke::new(2.5, Color32::WHITE),
        );
        if !is_editing {
            let hover_val = resp.hover_pos().is_some_and(|p| value_rect.contains(p));
            if hover_val {
                p.rect_filled(value_rect.shrink2(vec2(6.0, 0.0)), CornerRadius::same(4), WIDGET);
            }
            p.text(
                value_rect.center(),
                Align2::CENTER_CENTER,
                format!("{:.*}{}", self.decimals, *self.value, self.unit),
                FontId::proportional(12.5),
                TEXT,
            );
        }
        if !self.tip.is_empty() {
            resp.on_hover_text(format!("{}\n\nDrag in any direction (right/up = more), mouse wheel or arrow keys. Shift = fine. Click the number to type a value, double-click the knob to reset.", self.tip));
        }
        *self.value != before
    }
}

// ------------------------------------------------------------------ toggle

pub fn toggle(ui: &mut Ui, on: &mut bool, label: &str, tip: &str) -> bool {
    let galley = ui.painter().layout_no_wrap(label.to_owned(), FontId::proportional(14.0), TEXT);
    let sw = vec2(38.0, 20.0);
    let gap = if label.is_empty() { 0.0 } else { 8.0 };
    let size = vec2(sw.x + gap + galley.size().x, 24.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click());
    let mut changed = false;
    if resp.clicked() {
        *on = !*on;
        changed = true;
        resp.mark_changed();
    }
    let t = ui.ctx().animate_bool_with_time(resp.id, *on, 0.12);
    let sr = Rect::from_min_size(Pos2::new(rect.left(), rect.center().y - sw.y / 2.0), sw);
    let bg = lerp_col(WIDGET, ACCENT, t);
    let p = ui.painter();
    p.rect_filled(sr, CornerRadius::same(10), bg);
    p.rect_stroke(
        sr,
        CornerRadius::same(10),
        Stroke::new(1.0, if resp.hovered() { ACCENT } else { CARD_STROKE }),
        StrokeKind::Inside,
    );
    let kx = sr.left() + 10.0 + t * (sw.x - 20.0);
    p.circle_filled(Pos2::new(kx, sr.center().y), 7.0, if *on { Color32::WHITE } else { TEXT_DIM });
    if !label.is_empty() {
        p.galley(Pos2::new(sr.right() + gap, rect.center().y - galley.size().y / 2.0), galley, TEXT);
    }
    if !tip.is_empty() {
        resp.on_hover_text(tip);
    }
    changed
}

fn lerp_col(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}

// ------------------------------------------------------------------ segmented

pub fn segmented<T: PartialEq + Copy>(ui: &mut Ui, value: &mut T, items: &[(T, &str)], tip: &str) -> bool {
    let mut changed = false;
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.horizontal(|ui| {
            for (v, label) in items {
                let sel = *value == *v;
                let galley =
                    ui.painter().layout_no_wrap((*label).to_owned(), FontId::proportional(14.0), TEXT);
                let (rect, resp) = ui.allocate_exact_size(vec2(galley.size().x + 26.0, 28.0), Sense::click());
                let fill = if sel {
                    ACCENT
                } else if resp.hovered() {
                    WIDGET_HOVER
                } else {
                    WIDGET
                };
                ui.painter().rect_filled(rect, CornerRadius::same(7), fill);
                let col = if sel { Color32::WHITE } else { TEXT };
                ui.painter().galley(rect.center() - galley.size() / 2.0, galley, col);
                if resp.clicked() && !sel {
                    *value = *v;
                    changed = true;
                }
                if !tip.is_empty() {
                    resp.on_hover_text(tip);
                }
            }
        });
    });
    changed
}

/// Drop-down for enum-like values.
pub fn combo<T: PartialEq + Copy>(
    ui: &mut Ui,
    id: &str,
    value: &mut T,
    items: &[T],
    label: impl Fn(T) -> String,
    width: f32,
    tip: &str,
) -> bool {
    let mut changed = false;
    let r = egui::ComboBox::from_id_salt(id).width(width).selected_text(label(*value)).show_ui(ui, |ui| {
        for it in items {
            if ui.selectable_label(*value == *it, label(*it)).clicked() {
                *value = *it;
                changed = true;
            }
        }
    });
    if !tip.is_empty() {
        r.response.on_hover_text(tip);
    }
    changed
}

// ------------------------------------------------------------------ cards

pub fn card<R>(ui: &mut Ui, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, CARD_STROKE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if !title.is_empty() {
                ui.label(RichText::new(title.to_uppercase()).size(11.5).strong().color(ACCENT));
                ui.add_space(2.0);
            }
            add(ui)
        })
        .inner
}

/// Card whose title row carries an on/off switch; the body is dimmed while off.
pub fn card_toggle(ui: &mut Ui, title: &str, on: &mut bool, tip: &str, add: impl FnOnce(&mut Ui)) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, if *on { ACCENT_DIM } else { CARD_STROKE }))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height(128.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(title.to_uppercase()).size(11.5).strong().color(if *on {
                    ACCENT
                } else {
                    TEXT_DIM
                }));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    changed = toggle(ui, on, "", tip);
                });
            });
            ui.scope(|ui| {
                if !*on {
                    ui.set_opacity(0.55);
                }
                add(ui);
            });
        });
    changed
}

pub fn hint(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(12.5).color(TEXT_DIM));
}

pub fn caption(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(12.0).color(TEXT_DIM));
}

pub fn big_button(ui: &mut Ui, text: &str, fill: Color32, size: Vec2) -> Response {
    ui.add(
        egui::Button::new(RichText::new(text).size(16.0).strong().color(Color32::WHITE))
            .fill(fill)
            .min_size(size)
            .corner_radius(CornerRadius::same(9)),
    )
}

// ------------------------------------------------------------------ meters

pub fn db_frac(lin: f32) -> f32 {
    if lin <= 1e-6 {
        return 0.0;
    }
    ((20.0 * lin.log10() + 60.0) / 60.0).clamp(0.0, 1.0)
}

/// Horizontal level bar (-60..0 dBFS).
pub fn level_bar(ui: &mut Ui, level: f32, hold: f32, size: Vec2, tip: &str) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(4), BG);
    let f = db_frac(level);
    let n = ((size.x / 4.0) as usize).max(8);
    let seg_w = size.x / n as f32;
    for k in 0..n {
        let x0 = rect.left() + k as f32 * seg_w;
        let pos = (k as f32 + 0.5) / n as f32;
        let lit = pos <= f;
        let base = if pos > 0.92 {
            BAD
        } else if pos > 0.75 {
            WARN
        } else {
            GOOD
        };
        let col = if lit { base } else { Color32::from_rgb(30, 34, 48) };
        p.rect_filled(
            Rect::from_min_size(Pos2::new(x0 + 0.5, rect.top() + 2.0), vec2(seg_w - 1.5, size.y - 4.0)),
            CornerRadius::same(1),
            col,
        );
    }
    let hf = db_frac(hold);
    if hf > 0.02 {
        let x = rect.left() + hf * size.x;
        p.line_segment(
            [Pos2::new(x, rect.top() + 1.0), Pos2::new(x, rect.bottom() - 1.0)],
            Stroke::new(2.0, Color32::WHITE),
        );
    }
    if !tip.is_empty() {
        resp.on_hover_text(tip);
    }
}

pub fn status_dot(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 5.5, color);
    ui.painter().circle_stroke(rect.center(), 7.0, Stroke::new(1.0, color.gamma_multiply(0.35)));
}

// ------------------------------------------------------------------ transport icons

#[derive(Clone, Copy, PartialEq)]
pub enum Icon {
    Play,
    Pause,
    Stop,
}

pub fn icon_button(ui: &mut Ui, icon: Icon, active: bool, tip: &str) -> Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(40.0, 30.0), Sense::click());
    let fill = if active {
        ACCENT
    } else if resp.hovered() {
        WIDGET_HOVER
    } else {
        WIDGET
    };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(7), fill);
    let c = rect.center();
    let col = Color32::WHITE;
    match icon {
        Icon::Play => {
            p.add(Shape::convex_polygon(
                vec![c + vec2(-5.0, -8.0), c + vec2(-5.0, 8.0), c + vec2(8.0, 0.0)],
                col,
                Stroke::NONE,
            ));
        }
        Icon::Pause => {
            p.rect_filled(
                Rect::from_center_size(c + vec2(-4.5, 0.0), vec2(4.0, 14.0)),
                CornerRadius::same(1),
                col,
            );
            p.rect_filled(
                Rect::from_center_size(c + vec2(4.5, 0.0), vec2(4.0, 14.0)),
                CornerRadius::same(1),
                col,
            );
        }
        Icon::Stop => {
            p.rect_filled(Rect::from_center_size(c, vec2(12.0, 12.0)), CornerRadius::same(2), col);
        }
    }
    resp.on_hover_text(tip)
}

#[cfg(test)]
mod knob_tests {
    use super::*;
    use egui::{Event, PointerButton, RawInput};

    /// Drive a knob with synthetic pointer events; returns the value after each frame.
    fn drive(start: f32, default: f32, frames: &[Vec<Event>]) -> Vec<f32> {
        let ctx = egui::Context::default();
        let mut v = start;
        let mut out = vec![];
        for ev in frames {
            let input = RawInput { events: ev.clone(), ..Default::default() };
            let mut o = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    Knob::new("k", &mut v, -12.0, 12.0).default(default).dec(1).show(ui);
                });
            });
            o.textures_delta.clear();
            out.push(v);
        }
        out
    }
    fn mv(x: f32, y: f32) -> Event {
        Event::PointerMoved(Pos2::new(x, y))
    }
    fn btn(x: f32, y: f32, pressed: bool) -> Event {
        Event::PointerButton {
            pos: Pos2::new(x, y),
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        }
    }

    fn knob_center() -> (f32, f32) {
        // first widget in a CentralPanel: margin 8, knob 74x92, dial centre ~46 px from top
        (8.0 + 37.0, 8.0 + 46.0)
    }

    #[test]
    fn slow_drag_leaves_the_default() {
        let (x, y) = knob_center();
        let mut frames = vec![vec![mv(x, y)], vec![btn(x, y, true)]];
        // 60 frames of 1 px to the right: must move off the default (old bug: stuck at 0)
        for k in 1..=60 {
            frames.push(vec![mv(x + k as f32, y)]);
        }
        frames.push(vec![btn(x + 60.0, y, false)]);
        let vals = drive(0.0, 0.0, &frames);
        let last = *vals.last().unwrap();
        assert!(last > 5.0, "slow horizontal drag should raise value, got {last} ({vals:?})");
    }

    #[test]
    fn drag_left_and_down_lowers() {
        let (x, y) = knob_center();
        let mut frames = vec![vec![mv(x, y)], vec![btn(x, y, true)]];
        for k in 1..=40 {
            frames.push(vec![mv(x - k as f32, y + k as f32 * 0.5)]);
        }
        frames.push(vec![btn(x - 40.0, y + 20.0, false)]);
        let last = *drive(3.0, 0.0, &frames).last().unwrap();
        assert!(last < -2.0, "left/down drag should lower value, got {last}");
    }

    #[test]
    fn upward_drag_still_works() {
        let (x, y) = knob_center();
        let mut frames = vec![vec![mv(x, y)], vec![btn(x, y, true)]];
        for k in 1..=30 {
            frames.push(vec![mv(x, y - 2.0 * k as f32)]);
        }
        frames.push(vec![btn(x, y - 60.0, false)]);
        let last = *drive(0.0, 0.0, &frames).last().unwrap();
        assert!(last > 5.0, "up drag should raise value, got {last}");
    }

    #[test]
    fn wheel_changes_value() {
        let (x, y) = knob_center();
        let mut frames = vec![vec![mv(x, y)]];
        for _ in 0..10 {
            frames.push(vec![Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, 50.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Wheel,
                modifiers: Default::default(),
            }]);
        }
        for _ in 0..30 {
            frames.push(vec![]);
        }
        let last = *drive(0.0, 0.0, &frames).last().unwrap();
        assert!(last > 1.0, "wheel up should raise value, got {last}");
    }
}
