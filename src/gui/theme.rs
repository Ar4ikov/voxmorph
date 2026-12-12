//! Dark theme with a violet accent.
use eframe::egui;
use eframe::egui::{Color32, CornerRadius, FontFamily, FontId, Stroke, TextStyle};

pub const BG: Color32 = Color32::from_rgb(14, 16, 24);
pub const PANEL: Color32 = Color32::from_rgb(19, 22, 33);
pub const CARD: Color32 = Color32::from_rgb(26, 30, 44);
pub const CARD_STROKE: Color32 = Color32::from_rgb(40, 46, 66);
pub const WIDGET: Color32 = Color32::from_rgb(36, 41, 60);
pub const WIDGET_HOVER: Color32 = Color32::from_rgb(48, 54, 78);
pub const TEXT: Color32 = Color32::from_rgb(230, 233, 242);
pub const TEXT_DIM: Color32 = Color32::from_rgb(136, 143, 166);
pub const ACCENT: Color32 = Color32::from_rgb(139, 108, 255);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(78, 62, 150);
pub const ACCENT2: Color32 = Color32::from_rgb(52, 211, 220);
pub const GOOD: Color32 = Color32::from_rgb(52, 211, 153);
pub const WARN: Color32 = Color32::from_rgb(251, 191, 36);
pub const BAD: Color32 = Color32::from_rgb(248, 113, 113);

pub fn apply(ctx: &egui::Context) {
    ctx.global_style_mut(|style| {
        let r = CornerRadius::same(7);
        let v = &mut style.visuals;
        v.dark_mode = true;
        v.panel_fill = PANEL;
        v.window_fill = CARD;
        v.extreme_bg_color = BG;
        v.faint_bg_color = CARD;
        v.window_stroke = Stroke::new(1.0, CARD_STROKE);
        v.window_corner_radius = CornerRadius::same(10);
        v.hyperlink_color = ACCENT2;
        v.selection.bg_fill = ACCENT_DIM;
        v.selection.stroke = Stroke::new(1.0, ACCENT);
        v.override_text_color = Some(TEXT);

        v.widgets.noninteractive.bg_fill = CARD;
        v.widgets.noninteractive.weak_bg_fill = CARD;
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, CARD_STROKE);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
        v.widgets.noninteractive.corner_radius = r;

        v.widgets.inactive.bg_fill = WIDGET;
        v.widgets.inactive.weak_bg_fill = WIDGET;
        v.widgets.inactive.bg_stroke = Stroke::new(1.0, CARD_STROKE);
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
        v.widgets.inactive.corner_radius = r;

        v.widgets.hovered.bg_fill = WIDGET_HOVER;
        v.widgets.hovered.weak_bg_fill = WIDGET_HOVER;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_DIM);
        v.widgets.hovered.fg_stroke = Stroke::new(1.5, Color32::WHITE);
        v.widgets.hovered.corner_radius = r;

        v.widgets.active.bg_fill = ACCENT_DIM;
        v.widgets.active.weak_bg_fill = ACCENT_DIM;
        v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
        v.widgets.active.fg_stroke = Stroke::new(1.5, Color32::WHITE);
        v.widgets.active.corner_radius = r;

        v.widgets.open.bg_fill = WIDGET;
        v.widgets.open.weak_bg_fill = WIDGET;
        v.widgets.open.corner_radius = r;

        let sp = &mut style.spacing;
        sp.item_spacing = egui::vec2(8.0, 8.0);
        sp.button_padding = egui::vec2(12.0, 6.0);
        sp.interact_size.y = 26.0;

        style.text_styles.insert(TextStyle::Heading, FontId::new(20.0, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Body, FontId::new(14.0, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Button, FontId::new(14.0, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Small, FontId::new(11.5, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace));
    });
}
