use eframe::egui::Ui;

use crate::gui::app::App;
use crate::gui::widgets::*;

impl App {
    pub(in crate::gui) fn effects_tab(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if self.reset_tab_button(ui, "effects") {
                self.settings.fx = crate::params::FxSettings::default();
            }
        });
        hint(
            ui,
            "Effects run after the voice engine, in this order: EQ, drive, bitcrusher, ring mod, telephone, compressor, chorus, echo, reverb. Switch a card on to hear it.",
        );
        ui.add_space(6.0);
        let f = &mut self.settings.fx;
        ui.columns(3, |c| {
            card_toggle(&mut c[0], "Equalizer", &mut f.eq_on, "Turn the 3-band equalizer on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Bass", &mut f.bass_db, -12.0, 12.0).default(0.0).unit(" dB").tip("Boosts or cuts low frequencies (warmth, body).").show(ui);
                    Knob::new("Mid", &mut f.mid_db, -12.0, 12.0).default(0.0).unit(" dB").tip("Boosts or cuts the middle (presence, nasal tone).").show(ui);
                    Knob::new("Mid freq", &mut f.mid_hz, 200.0, 5000.0).default(1200.0).unit(" Hz").dec(0).log().tip("Centre frequency of the middle band.").show(ui);
                    Knob::new("Treble", &mut f.treble_db, -12.0, 12.0).default(0.0).unit(" dB").tip("Boosts or cuts high frequencies (air, sparkle).").show(ui);
                });
            });
            card_toggle(&mut c[1], "Drive", &mut f.drive_on, "Turn the distortion on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Drive", &mut f.drive, 0.0, 1.0).default(0.3).dec(2).tip("Amount of saturation / distortion. Low = warm, high = gritty and aggressive.").show(ui);
                    Knob::new("Mix", &mut f.drive_mix, 0.0, 1.0).default(1.0).dec(2).tip("Blend between clean and distorted signal.").show(ui);
                });
            });
            card_toggle(&mut c[2], "Bitcrusher", &mut f.crush_on, "Turn the lo-fi bitcrusher on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Bits", &mut f.crush_bits, 2.0, 16.0).default(8.0).dec(0).tip("Resolution of the sound. Fewer bits = noisier, crunchier, retro-game.").show(ui);
                    Knob::new("Downsample", &mut f.crush_down, 1.0, 32.0).default(4.0).dec(0).unit("x").tip("Reduces the sample rate. Higher = more metallic, aliased, 'old sampler' sound.").show(ui);
                });
            });
        });
        ui.add_space(8.0);
        ui.columns(3, |c| {
            card_toggle(&mut c[0], "Ring modulator", &mut f.ring_on, "Turn the ring modulator on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Frequency", &mut f.ring_hz, 5.0, 2000.0).default(60.0).unit(" Hz").dec(0).log().tip("Modulation frequency. Low = tremolo-like, high = metallic robot / Dalek voice.").show(ui);
                    Knob::new("Mix", &mut f.ring_mix, 0.0, 1.0).default(0.5).dec(2).tip("Blend between clean and ring-modulated signal.").show(ui);
                });
            });
            card_toggle(&mut c[1], "Telephone / radio", &mut f.band_on, "Turn the band-pass filter on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Low cut", &mut f.band_low, 80.0, 2000.0).default(400.0).unit(" Hz").dec(0).log().tip("Removes everything below this frequency.").show(ui);
                    Knob::new("High cut", &mut f.band_high, 1000.0, 12000.0).default(3400.0).unit(" Hz").dec(0).log().tip("Removes everything above this frequency. 400-3400 Hz is the classic telephone sound.").show(ui);
                });
            });
            card_toggle(&mut c[2], "Compressor", &mut f.comp_on, "Turn the compressor on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Threshold", &mut f.comp_threshold_db, -50.0, 0.0).default(-20.0).unit(" dB").dec(0).tip("Level above which the volume is reduced.").show(ui);
                    Knob::new("Ratio", &mut f.comp_ratio, 1.0, 20.0).default(3.0).unit(":1").tip("How strongly loud parts are reduced. Higher = more squashed and even.").show(ui);
                    Knob::new("Makeup", &mut f.comp_makeup_db, 0.0, 24.0).default(3.0).unit(" dB").tip("Gain added after compression to bring the level back up.").show(ui);
                });
            });
        });
        ui.add_space(8.0);
        ui.columns(3, |c| {
            card_toggle(&mut c[0], "Chorus", &mut f.chorus_on, "Turn the chorus on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Depth", &mut f.chorus_depth, 0.0, 1.0)
                        .default(0.5)
                        .dec(2)
                        .tip("How much the copies wobble in pitch. More = more seasick / wide.")
                        .show(ui);
                    Knob::new("Rate", &mut f.chorus_rate, 0.1, 5.0)
                        .default(0.8)
                        .unit(" Hz")
                        .dec(2)
                        .tip("Speed of the wobble.")
                        .show(ui);
                    Knob::new("Mix", &mut f.chorus_mix, 0.0, 1.0)
                        .default(0.4)
                        .dec(2)
                        .tip("Level of the chorus copies. Makes one voice sound like several.")
                        .show(ui);
                });
            });
            card_toggle(&mut c[1], "Echo", &mut f.echo_on, "Turn the echo on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Time", &mut f.echo_ms, 30.0, 1000.0)
                        .default(280.0)
                        .unit(" ms")
                        .dec(0)
                        .tip("Delay between repeats.")
                        .show(ui);
                    Knob::new("Feedback", &mut f.echo_feedback, 0.0, 0.95)
                        .default(0.35)
                        .dec(2)
                        .tip("How many times the echo repeats. High values ring on for a long time.")
                        .show(ui);
                    Knob::new("Mix", &mut f.echo_mix, 0.0, 1.0)
                        .default(0.3)
                        .dec(2)
                        .tip("Loudness of the echoes.")
                        .show(ui);
                });
            });
            card_toggle(&mut c[2], "Reverb", &mut f.reverb_on, "Turn the reverb on or off.", |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    Knob::new("Size", &mut f.reverb_size, 0.0, 1.0)
                        .default(0.6)
                        .dec(2)
                        .tip("Room size. Small = booth, large = hall or cathedral.")
                        .show(ui);
                    Knob::new("Damping", &mut f.reverb_damp, 0.0, 1.0)
                        .default(0.4)
                        .dec(2)
                        .tip("Absorbs high frequencies in the tail. More = darker, softer room.")
                        .show(ui);
                    Knob::new("Mix", &mut f.reverb_mix, 0.0, 1.0)
                        .default(0.25)
                        .dec(2)
                        .tip("Loudness of the reverb.")
                        .show(ui);
                });
            });
        });
    }
}
