//! Training Lab: a separate window that runs / watches model training (`metrics.jsonl`,
//! see `docs/metrics-jsonl.md`) with live charts, and hands finished models to the app.
//!
//! STUB - the real implementation replaces this module. Public API (keep it):

use std::path::PathBuf;

#[derive(Default)]
pub struct Lab {
    /// Window visibility.
    pub open: bool,
    model_to_load: Option<PathBuf>,
}

impl Lab {
    /// Draw the lab window (a separate OS window / viewport) when `open`.
    pub fn show(&mut self, _ctx: &eframe::egui::Context) {}

    /// A model the user asked to load into VoxMorph ("Use this model").
    pub fn take_model_to_load(&mut self) -> Option<PathBuf> {
        self.model_to_load.take()
    }
}
