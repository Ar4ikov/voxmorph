//! Custom widgets: rotary knob, toggle switch, segmented control, meters, cards.
use std::f32::consts::PI;

use eframe::egui;
use eframe::egui::{
    Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, Response, RichText, Sense, Shape, Stroke,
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

        if resp.double_clicked() {
            *self.value = self.default;
            n = self.to_norm(self.default);
        } else if resp.dragged() {
            let d = resp.drag_delta();
            let fine = if ui.input(|i| i.modifiers.shift) { 0.2 } else { 1.0 };
            n = (n + (-d.y + d.x * 0.5) / 170.0 * fine).clamp(0.0, 1.0);
            *self.value = self.value_at(n);
        } else if resp.hovered() {
            let s = ui.input(|i| i.smooth_scroll_delta.y);
            if s != 0.0 {
                n = (n + s / 1500.0).clamp(0.0, 1.0);
                *self.value = self.value_at(n);
            }
        }
        if *self.value != before && !resp.double_clicked() {
            // sticky default: values very close to the default snap onto it, so e.g. a pitch
            // knob nudged to +0.2 st does not silently keep the pitch shifter running
            if (n - self.to_norm(self.default)).abs() < 0.025 {
                *self.value = self.default;
            }
        }
        if *self.value != before {
            let p = 10f32.powi(self.decimals as i32 + 1);
            *self.value = (*self.value * p).round() / p;
        }
        *self.value = self.value.clamp(self.min, self.max);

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
        p.text(
            Pos2::new(rect.center().x, rect.bottom() - 8.0),
            Align2::CENTER_CENTER,
            format!("{:.*}{}", self.decimals, *self.value, self.unit),
            FontId::proportional(12.5),
            TEXT,
        );
        if !self.tip.is_empty() {
            resp.on_hover_text(format!("{}\n\nDrag up/down to change (hold Shift for fine). Double-click to reset. Mouse wheel also works.", self.tip));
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
