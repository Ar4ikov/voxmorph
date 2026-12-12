use eframe::egui;
use eframe::egui::{Margin, RichText, Stroke, Ui};

use crate::gui::app::App;
use crate::gui::theme::*;
use crate::gui::widgets::*;
use crate::io::DeviceInfo;

fn label(d: &DeviceInfo) -> String {
    let mut s = d.name.clone();
    if d.virtual_cable {
        s.push_str(" (virtual cable)");
    }
    if d.is_default {
        s.push_str(" (default)");
    }
    s
}

fn device_combo(
    ui: &mut Ui,
    id: &str,
    current: &mut Option<String>,
    list: &[DeviceInfo],
    none_label: &str,
    tip: &str,
) -> bool {
    let mut changed = false;
    let text = match current {
        Some(i) => list.iter().find(|d| &d.id == i).map(label).unwrap_or_else(|| "(missing device)".into()),
        None => none_label.to_owned(),
    };
    let r = egui::ComboBox::from_id_salt(id).width(380.0).selected_text(text).show_ui(ui, |ui| {
        if ui.selectable_label(current.is_none(), none_label).clicked() {
            *current = None;
            changed = true;
        }
        for d in list {
            if ui.selectable_label(current.as_deref() == Some(d.id.as_str()), label(d)).clicked() {
                *current = Some(d.id.clone());
                changed = true;
            }
        }
    });
    r.response.on_hover_text(tip);
    changed
}

impl App {
    pub(in crate::gui) fn setup_tab(&mut self, ui: &mut Ui) {
        // Virtual microphone box
        let ready = self.has_virtual_cable();
        let (col, title) = if ready {
            (GOOD, "Virtual microphone: ready")
        } else {
            (WARN, "Virtual microphone: no virtual cable found")
        };
        egui::Frame::new().fill(col.gamma_multiply(0.12)).stroke(Stroke::new(1.5, col.gamma_multiply(0.7))).corner_radius(egui::CornerRadius::same(10)).inner_margin(Margin::same(14)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                status_dot(ui, col);
                ui.label(RichText::new(title).size(16.0).strong().color(col));
            });
            ui.add_space(4.0);
            if ready {
                ui.label(RichText::new("How it works:  your mic  ->  VoxMorph  ->  CABLE Input  =>  CABLE Output  ->  Discord / OBS / Zoom / games").strong());
                ui.label("A virtual cable is a pipe: VoxMorph plays INTO \"CABLE Input\", and other programs record FROM its other end, \"CABLE Output\". So it is correct that other apps only show \"CABLE Output\" - that IS your VoxMorph voice. Select \"CABLE Output\" as the microphone there.");
                match self.output_is_cable() {
                    Some(name) if !name.to_lowercase().contains("16ch") => {
                        let live = self.running.is_some();
                        ui.horizontal(|ui| {
                            status_dot(ui, if live { GOOD } else { WARN });
                            ui.label(if live {
                                format!("Sending your voice to \"{name}\" - apps hear it as \"CABLE Output\".")
                            } else {
                                format!("Output is \"{name}\". Press Start, then pick \"CABLE Output\" as microphone in your app.")
                            });
                        });
                    }
                    _ => {
                        let best = self.best_cable().map(|d| (d.id.clone(), d.name.clone()));
                        if let Some((id, name)) = best {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("VoxMorph is not sending to the plain cable yet.").color(WARN));
                                if ui.button(format!("Use \"{name}\" as output")).clicked() {
                                    self.cfg.output_id = Some(id);
                                    self.cfg_dirty = true;
                                    self.restart_if_running();
                                }
                            });
                        }
                    }
                }
                ui.horizontal(|ui| {
                    let mut tone = self.shared.test_tone.load(std::sync::atomic::Ordering::Relaxed);
                    if toggle(ui, &mut tone, "Send test tone", "Replaces your voice with a steady beep so you can check in Discord / OBS (Settings > Voice > Mic test) that VoxMorph arrives. The beep must sound perfectly steady; if it pulses, turn off Automatic Gain Control and Echo Cancellation in that app.") {
                        self.shared.test_tone.store(tone, std::sync::atomic::Ordering::Relaxed);
                        if tone && !self.want_running {
                            self.start_audio(true);
                        }
                    }
                });
                egui::CollapsingHeader::new("Voice 'pumps' or fades in waves in Discord?").default_open(false).show(ui, |ui| {
                    ui.label("In Discord: Settings > Voice & Video > turn OFF Echo Cancellation, Noise Suppression (None), Automatic Gain Control and 'Advanced Voice Activity'; set Input Sensitivity manually or use Push-to-Talk. Discord's processing is made for raw microphones and fights an already processed voice.");
                    ui.label("Use the plain \"CABLE Input\" as VoxMorph output, not \"CABLE In 16ch\". In Windows sound settings set CABLE Input and CABLE Output to the same format (2 ch, 48000 Hz).");
                });
                ui.label("Never pick the cable as speakers / output in those apps, or you will hear a loop.");
            } else {
                ui.label("Other apps can only hear your processed voice through a virtual audio cable (a fake microphone). It is free and takes a minute to set up:");
                ui.horizontal(|ui| {
                    ui.label("1.");
                    ui.hyperlink_to("Download and install VB-CABLE (vb-audio.com/Cable)", "https://vb-audio.com/Cable/");
                    ui.label("and restart Windows if asked.");
                });
                ui.label("2. Press \"Refresh devices\" here. \"CABLE Input\" appears as an output and gets selected automatically.");
                ui.label("3. In Discord / OBS / Zoom / games choose \"CABLE Output\" as your microphone.");
            }
            ui.add_space(4.0);
            egui::CollapsingHeader::new("Linux (PulseAudio / PipeWire)").default_open(cfg!(target_os = "linux")).show(ui, |ui| {
                ui.label("Create a virtual sink, then pick it as VoxMorph's output and use its monitor as the microphone in other apps:");
                ui.code("pactl load-module module-null-sink sink_name=voxmorph sink_properties=device.description=VoxMorph");
                ui.label("In the app, select \"Monitor of VoxMorph\" as the microphone.");
            });
            egui::CollapsingHeader::new("macOS").default_open(cfg!(target_os = "macos")).show(ui, |ui| {
                ui.label("Install the free BlackHole driver (existential.audio/blackhole), choose \"BlackHole 2ch\" as VoxMorph's output and as the microphone in other apps.");
            });
            egui::CollapsingHeader::new("Windows tips").default_open(false).show(ui, |ui| {
                ui.label("Use wired headphones for monitoring if possible, and close other exclusive-mode audio apps. If the voice sounds crackly, try another input device or lower CPU load.");
            });
        });
        ui.add_space(8.0);

        let mut restart = false;
        let (inputs, outputs) = (self.inputs.clone(), self.outputs.clone());
        card(ui, "Devices", |ui| {
            egui::Grid::new("devs").num_columns(2).spacing([14.0, 10.0]).show(ui, |ui| {
                ui.label("Microphone (input)");
                restart |= device_combo(ui, "in", &mut self.cfg.input_id, &inputs, "System default input", "The microphone to process.");
                ui.end_row();
                ui.label("Output");
                let mut v = self.cfg.output_id.clone();
                if device_combo(ui, "out", &mut v, &outputs, "System default output", "Where the processed voice is sent. Choose the virtual cable (e.g. CABLE Input) so other apps can use it as a microphone.") {
                    self.cfg.output_id = v;
                    restart = true;
                }
                ui.end_row();
                ui.label("Input channel");
                let cur = self.cfg.input_channel;
                let text = if cur == u16::MAX { "All channels (mixed)".to_string() } else { format!("Channel {}", cur + 1) };
                egui::ComboBox::from_id_salt("chan").width(200.0).selected_text(text).show_ui(ui, |ui| {
                    for c in 0u16..8 {
                        if ui.selectable_label(cur == c, format!("Channel {}", c + 1)).clicked() {
                            self.cfg.input_channel = c;
                            restart = true;
                        }
                    }
                    if ui.selectable_label(cur == u16::MAX, "All channels (mixed)").clicked() {
                        self.cfg.input_channel = u16::MAX;
                        restart = true;
                    }
                }).response.on_hover_text("Which channel of the microphone to use. Channel 1 is right for almost every mic; audio interfaces may need another.");
                ui.end_row();
                ui.label("Monitor (headphones)");
                ui.horizontal(|ui| {
                    if toggle(ui, &mut self.cfg.monitor_on, "Hear myself", "Also play the processed voice on a second device, e.g. your headphones, so you can hear what others hear.") {
                        restart = true;
                    }
                });
                ui.end_row();
                if self.cfg.monitor_on {
                    ui.label("Monitor device");
                    let mut v = self.cfg.monitor_id.clone();
                    if device_combo(ui, "mon", &mut v, &outputs, "Default output device", "Device for self-monitoring, normally your headphones (NOT the virtual cable).") {
                        self.cfg.monitor_id = v;
                        restart = true;
                    }
                    ui.end_row();
                }
            });
            if self.cfg.monitor_on {
                ui.add_space(4.0);
                ui.label(RichText::new("Use headphones for monitoring - with speakers the microphone will pick the sound up again and cause feedback (howling).").color(WARN));
            }
            ui.add_space(4.0);
            if self.running.is_some() {
                hint(ui, "Changing a device restarts the audio engine automatically.");
            }
        });
        if restart {
            self.mark_dirty();
            self.restart_if_running();
        }
        ui.add_space(8.0);
        card(ui, "Levels & noise gate", |ui| {
            ui.horizontal_wrapped(|ui| {
                Knob::new("Input gain", &mut self.settings.input_gain_db, -24.0, 24.0).default(0.0).unit(" dB").tip("Boosts or lowers the microphone before processing. Watch the IN meter: it should peak in the yellow, never red.").show(ui);
                Knob::new("Output gain", &mut self.settings.output_gain_db, -24.0, 12.0).default(0.0).unit(" dB").tip("Final loudness sent to the output device.").show(ui);
                ui.add_space(20.0);
                let g = &mut self.settings.gate;
                ui.vertical(|ui| {
                    toggle(ui, &mut g.enabled, "Noise gate", "Mutes the microphone when you are silent, cutting background noise and keyboard sounds.");
                });
                ui.add_enabled_ui(g.enabled, |ui| {
                    Knob::new("Threshold", &mut g.threshold_db, -80.0, -10.0).default(-50.0).unit(" dB").dec(0).tip("Level below which the gate closes. Raise it until the room noise disappears but your voice still opens it.").show(ui);
                    Knob::new("Release", &mut g.release_ms, 10.0, 800.0).default(150.0).unit(" ms").dec(0).tip("How long the gate stays open after you stop talking.").show(ui);
                });
            });
        });
        ui.add_space(8.0);
        card(ui, "Quick help", |ui| {
            ui.label("1. Pick your microphone and the virtual cable as output above.");
            ui.label(
                "2. Press Start, choose a preset (Presets tab) or tweak the Voice / Vocoder / Vocaloid tabs.",
            );
            ui.label("3. In your chat / streaming app pick the virtual cable as microphone.");
            ui.label("Latency depends on the mode: the vocoder is nearly instant, voice changing and vocaloid add a few tens of milliseconds.");
        });
    }
}
