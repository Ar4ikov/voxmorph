//! Metric charts (egui_plot) with EMA smoothing, log scale and event markers.

use std::collections::HashMap;

use eframe::egui::{self, Color32, RichText};
use egui_plot::{
    ColorConflictHandling, Corner, GridInput, GridMark, HoverPosition, Legend, Line, LineStyle, Plot,
    PlotPoints, VLine,
};

use super::metrics::{EventKind, RunData, Series, ema, fmt_duration, fmt_value};
use crate::gui::theme::*;

pub const PALETTE: [Color32; 8] = [
    ACCENT,
    ACCENT2,
    GOOD,
    WARN,
    BAD,
    Color32::from_rgb(244, 114, 182),
    Color32::from_rgb(96, 165, 250),
    Color32::from_rgb(190, 242, 100),
];

/// Max points drawn per line (longer series are strided).
const MAX_POINTS: usize = 2500;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum XAxis {
    Step,
    Time,
}

pub struct ChartOpts {
    pub x: XAxis,
    /// EMA smoothing 0..0.99.
    pub smoothing: f32,
    pub log_y: bool,
    pub show_raw: bool,
    pub show_events: bool,
    /// x tolerance (plot units) for event hover, per chart, from the previous frame.
    pub tol: HashMap<String, f64>,
}

impl Default for ChartOpts {
    fn default() -> Self {
        Self {
            x: XAxis::Step,
            smoothing: 0.6,
            log_y: false,
            show_raw: true,
            show_events: true,
            tol: HashMap::new(),
        }
    }
}

pub struct Item<'a> {
    pub name: &'a str,
    pub series: &'a Series,
    pub color: Color32,
}

fn x_of(opts: &ChartOpts, run: &RunData, step: f64, t: f64) -> f64 {
    match opts.x {
        XAxis::Step => step,
        XAxis::Time => t - run.t0.unwrap_or(t),
    }
}

/// Axis tick label: short, without trailing zeros.
fn tick(v: f64) -> String {
    let a = v.abs();
    if a < 1e-12 {
        "0".into()
    } else if !(1e-3..1e5).contains(&a) {
        let s = format!("{v:.1e}");
        s.replace(".0e", "e")
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

fn clock(x: f64) -> String {
    let s = x.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}:{:02}h", s / 3600, (s / 60) % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

/// 1-2-5 grid with about five labelled lines across the visible range (egui_plot's default
/// base-10 grid often leaves a short chart with a single label).
fn nice_spacer(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 {
        return Vec::new();
    }
    let raw = span / 5.0;
    let mag = 10f64.powf(raw.log10().floor());
    let m = raw / mag;
    let major = mag
        * if m < 1.5 {
            1.0
        } else if m < 3.5 {
            2.0
        } else if m < 7.5 {
            5.0
        } else {
            10.0
        };
    let minor = major / 5.0;
    let mut out = Vec::new();
    let mut k = (lo / minor).floor() as i64;
    let end = (hi / minor).ceil() as i64;
    while k <= end && out.len() < 400 {
        let v = k as f64 * minor;
        let is_major = k.rem_euclid(5) == 0;
        if v >= lo && v <= hi {
            out.push(GridMark { value: v, step_size: if is_major { major } else { minor } });
        }
        k += 1;
    }
    out
}

/// Grid for a log10 axis: major lines on whole decades, minor ones at 2..9 x 10^k (or only
/// decades when the range spans many of them).
fn decade_spacer(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !(hi - lo).is_finite() || hi <= lo {
        return Vec::new();
    }
    let (k0, k1) = (lo.floor() as i64, hi.ceil() as i64);
    let decades = (k1 - k0).max(1);
    let stride = (decades / 6).max(1);
    let mut out = Vec::new();
    for k in k0..=k1 {
        if k.rem_euclid(stride) == 0 {
            out.push(GridMark { value: k as f64, step_size: stride as f64 });
        }
        if decades <= 3 {
            for m in 2..10 {
                out.push(GridMark { value: k as f64 + (m as f64).log10(), step_size: 0.05 });
            }
        }
    }
    out.retain(|m| m.value >= lo && m.value <= hi);
    out
}

fn decimate(v: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    if v.len() <= MAX_POINTS {
        return v;
    }
    let stride = v.len().div_ceil(MAX_POINTS);
    let last = *v.last().unwrap_or(&[0.0, 0.0]);
    let mut out: Vec<[f64; 2]> = v.into_iter().step_by(stride).collect();
    if out.last() != Some(&last) {
        out.push(last);
    }
    out
}

/// One chart. `id` must be unique in the window.
pub fn chart(ui: &mut egui::Ui, id: &str, items: &[Item], run: &RunData, opts: &mut ChartOpts, height: f32) {
    let log = opts.log_y;
    let ty = |v: f64| if log { if v > 0.0 { Some(v.log10()) } else { None } } else { Some(v) };

    // Event markers in plot coordinates.
    let mut marks: Vec<(f64, EventKind, String, bool)> = Vec::new();
    if opts.show_events {
        for e in &run.events {
            let restart = e.kind == EventKind::Start && e.seg > 0;
            if matches!(e.kind, EventKind::Checkpoint | EventKind::Export | EventKind::Error) || restart {
                marks.push((x_of(opts, run, e.step, e.t), e.kind, e.describe(), restart));
            }
        }
    }
    let tol = opts.tol.get(id).copied().unwrap_or(0.0);
    let x_opts = opts.x;
    let marks_for_label: Vec<(f64, String)> = marks.iter().map(|m| (m.0, m.2.clone())).collect();
    let fmt_x_l = move |x: f64| match x_opts {
        XAxis::Step => format!("step {}", x.round() as i64),
        XAxis::Time => format!("t +{}", fmt_duration(x)),
    };
    let label = move |pos: &HoverPosition<'_>| -> Option<String> {
        let (name, p) = match pos {
            HoverPosition::NearDataPoint { plot_name, position, .. } => (Some(*plot_name), *position),
            HoverPosition::Elsewhere { position } => (None, *position),
        };
        let mut s = String::new();
        if let Some(n) = name.filter(|n| !n.is_empty()) {
            let v = if log { 10f64.powf(p.y) } else { p.y };
            s.push_str(&format!("{n} = {}\n", fmt_value(v)));
        }
        s.push_str(&fmt_x_l(p.x));
        if tol > 0.0 {
            for (x, d) in &marks_for_label {
                if (x - p.x).abs() <= tol {
                    s.push('\n');
                    s.push_str(d);
                }
            }
        }
        Some(s)
    };

    let mut plot = Plot::new(id)
        .height(height)
        .legend(
            Legend::default()
                .position(Corner::RightTop)
                .background_alpha(0.55)
                .text_style(egui::TextStyle::Small)
                .color_conflict_handling(ColorConflictHandling::PickLast),
        )
        .allow_scroll(false)
        .allow_zoom(true)
        .allow_boxed_zoom(true)
        .show_background(false)
        .grid_color(Color32::from_rgba_unmultiplied(120, 130, 170, 40))
        .y_axis_min_width(44.0)
        .label_formatter(label)
        .set_margin_fraction(egui::vec2(0.02, 0.08));
    if opts.x == XAxis::Time {
        plot = plot.x_axis_formatter(|m, _| clock(m.value));
    }
    plot = if log { plot.y_grid_spacer(decade_spacer) } else { plot.y_grid_spacer(nice_spacer) };
    if log {
        // label whole decades only (minor marks have step_size < 1)
        plot =
            plot.y_axis_formatter(
                |m, _| if m.step_size >= 1.0 { tick(10f64.powf(m.value)) } else { String::new() },
            );
    } else {
        plot = plot.y_axis_formatter(|m, _| tick(m.value));
    }

    let smoothing = opts.smoothing as f64;
    let show_raw = opts.show_raw && smoothing > 0.0;
    let resp = plot.show(ui, |pui| {
        for it in items {
            for seg in 0..=run.segment {
                let pts: Vec<_> = it.series.segment(seg).collect();
                if pts.is_empty() {
                    continue;
                }
                let raw: Vec<f64> = pts.iter().map(|p| p.v).collect();
                let sm = ema(&raw, smoothing);
                let xs: Vec<f64> = pts.iter().map(|p| x_of(opts, run, p.step, p.t)).collect();
                let old = seg < run.segment;
                let col = if old { it.color.gamma_multiply(0.35) } else { it.color };
                if show_raw {
                    let v: Vec<[f64; 2]> =
                        xs.iter().zip(&raw).filter_map(|(x, y)| ty(*y).map(|y| [*x, y])).collect();
                    pui.line(
                        Line::new(it.name, PlotPoints::new(decimate(v)))
                            .color(col.gamma_multiply(0.28))
                            .width(1.0),
                    );
                }
                let v: Vec<[f64; 2]> =
                    xs.iter().zip(&sm).filter_map(|(x, y)| ty(*y).map(|y| [*x, y])).collect();
                pui.line(Line::new(it.name, PlotPoints::new(decimate(v))).color(col).width(1.8));
            }
        }
        for (x, kind, _, restart) in &marks {
            // Unnamed, so markers stay out of the legend (described in the hover readout).
            let (col, style) = match (kind, restart) {
                (_, true) => (WARN, LineStyle::Solid),
                (EventKind::Export, _) => (GOOD, LineStyle::Solid),
                (EventKind::Error, _) => (BAD, LineStyle::Solid),
                _ => (TEXT_DIM, LineStyle::dashed_loose()),
            };
            pui.vline(VLine::new("", *x).color(col.gamma_multiply(0.7)).style(style).width(1.0));
        }
    });
    let dv = resp.transform.dvalue_dpos()[0].abs();
    if dv.is_finite() {
        opts.tol.insert(id.to_owned(), dv * 6.0);
    }
}

/// Small title row above a chart: name and latest values in series colors.
pub fn chart_header(ui: &mut egui::Ui, title: &str, items: &[Item]) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(title.to_uppercase()).size(11.5).strong().color(ACCENT));
        ui.add_space(8.0);
        for it in items {
            if let Some(p) = it.series.last() {
                ui.label(RichText::new(format!("{} {}", it.name, fmt_value(p.v))).size(12.0).color(it.color));
            }
        }
    });
}
