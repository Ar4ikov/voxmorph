//! AI voice tab (STUB - replaced by the AI integration).
use eframe::egui::Ui;

use crate::gui::app::App;

impl App {
    pub(in crate::gui) fn ai_tab(&mut self, ui: &mut Ui) {
        ui.label("AI voice conversion - coming up.");
        if ui.button("Open Training Lab").clicked() {
            self.lab.open = true;
        }
    }

    /// Load a `.vxm` model (called from the tab and from the Training Lab).
    pub(in crate::gui) fn load_ai_model(&mut self, path: std::path::PathBuf) {
        self.info(format!("model {} (AI runtime not built yet)", path.display()));
    }
}
