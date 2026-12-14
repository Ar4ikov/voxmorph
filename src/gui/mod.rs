//! egui front-end.
mod app;
pub mod lab;
mod tabs;
mod theme;
mod widgets;

use std::sync::Arc;

use app::App;
use eframe::egui;

fn icon() -> egui::IconData {
    let n = 64usize;
    let mut rgba = vec![0u8; n * n * 4];
    let c = (n as f32 - 1.0) / 2.0;
    let heights = [0.18f32, 0.34, 0.55, 0.78, 0.55, 0.40, 0.24];
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (x as f32 - c, y as f32 - c);
            let d = (fx * fx + fy * fy).sqrt();
            let edge = (c - 1.0 - d).clamp(0.0, 1.0);
            if edge <= 0.0 {
                continue;
            }
            let t = (x as f32 + y as f32) / (2.0 * n as f32);
            let mut col = [(139.0 - 87.0 * t) as u8, (108.0 + 103.0 * t) as u8, (255.0 - 35.0 * t) as u8];
            // waveform bars
            let bw = 5.0;
            let gap = 3.0;
            let total = heights.len() as f32 * bw + (heights.len() as f32 - 1.0) * gap;
            let x0 = c - total / 2.0;
            let rx = x as f32 - x0;
            if rx >= 0.0 && rx < total {
                let k = (rx / (bw + gap)) as usize;
                let inb = rx - k as f32 * (bw + gap);
                if k < heights.len() && inb < bw {
                    let hh = heights[k] * n as f32 * 0.5;
                    if fy.abs() < hh {
                        col = [255, 255, 255];
                    }
                }
            }
            let i = (y * n + x) * 4;
            rgba[i] = col[0];
            rgba[i + 1] = col[1];
            rgba[i + 2] = col[2];
            rgba[i + 3] = (edge * 255.0) as u8;
        }
    }
    egui::IconData { rgba, width: n as u32, height: n as u32 }
}

fn options(size: [f32; 2]) -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("VoxMorph")
            .with_inner_size(size)
            .with_min_inner_size([900.0, 640.0])
            .with_icon(Arc::new(icon())),
        wgpu_options: wgpu_options(),
        ..Default::default()
    }
}

/// Render the UI on the low-power GPU (the integrated one on hybrid laptops). The discrete GPU
/// is then free for AI voice inference (DirectML picks the high-performance adapter); sharing
/// it made the UI renderer fail to allocate under load. `WGPU_POWER_PREF=high` overrides.
fn wgpu_options() -> eframe::egui_wgpu::WgpuConfiguration {
    use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup};
    use eframe::wgpu::PowerPreference;
    let mut cfg = WgpuConfiguration::default();
    if let WgpuSetup::CreateNew(setup) = &mut cfg.wgpu_setup {
        setup.power_preference = PowerPreference::from_env().unwrap_or(PowerPreference::LowPower);
    }
    cfg
}

/// Open the application window.
pub fn run() -> eframe::Result<()> {
    eframe::run_native("VoxMorph", options([1100.0, 760.0]), Box::new(|cc| Ok(Box::new(App::new(cc, None)))))
}

/// Open the window, wait for it to settle, save a PNG of `tab` and exit (used for README images).
pub fn run_screenshot(path: &str, tab: &str) -> eframe::Result<()> {
    let shot = app::ShotRequest { path: path.to_owned(), tab: tab.to_owned() };
    eframe::run_native(
        "VoxMorph",
        options([1100.0, 1040.0]),
        Box::new(move |cc| Ok(Box::new(App::new(cc, Some(shot))))),
    )
}
