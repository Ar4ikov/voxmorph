use eframe::egui;
use eframe::egui::Ui;

use crate::gui::app::App;
use crate::gui::theme::*;
use crate::gui::widgets::*;
use crate::params::{Carrier, Chord, Mode, Wave, note_name};

impl App {
    pub(in crate::gui) fn vocoder_tab(&mut self, ui: &mut Ui) {
        self.mode_banner(ui, Mode::Vocoder);
        ui.horizontal(|ui| {
            if self.reset_tab_button(ui, "vocoder") {
                let carrier = self.settings.vocoder.carrier;
                self.settings.vocoder = crate::params::VocoderSettings { carrier, ..Default::default() };
            }
        });
        card(ui, "Carrier - what your voice shapes", |ui| {
            ui.horizontal(|ui| {
                let items: Vec<(Carrier, &str)> = Carrier::ALL.iter().map(|c| (*c, c.label())).collect();
                segmented(ui, &mut self.settings.vocoder.carrier, &items, "Synth: built-in chord synth you play on the keyboard. Loaded track: any song becomes 'talking'. Noise: whispering ghost voice.");
                ui.add_space(10.0);
                hint(
                    ui,
                    match self.settings.vocoder.carrier {
                        Carrier::TrackChords => "Just load a song: a synth plays the song's chords in sync and your voice sings them over the track.",
                        Carrier::Synth => "Hold keys (or enable the drone) and talk: the synth speaks your words.",
                        Carrier::Track => "The song itself speaks with your words (works best with sustained, melodic music).",
                        Carrier::Noise => "White noise shaped by your mouth: whispers and breath effects.",
                    },
                );
            });
        });
        if let Some(h) = self.shared.harmony.load_full() {
            if self.shared.track.load().is_some() {
                card(ui, "Detected in the track", |ui| {
                    ui.horizontal(|ui| {
                        caption(ui, "Key");
                        ui.label(egui::RichText::new(h.key_name()).strong().color(ACCENT));
                        ui.add_space(16.0);
                        caption(ui, "Chord now");
                        let now = h.chord_at(self.shared.position_seconds());
                        ui.label(
                            egui::RichText::new(
                                now.map(|c| crate::harmony::Harmony::chord_name(&c))
                                    .unwrap_or_else(|| "-".into()),
                            )
                            .strong()
                            .size(18.0),
                        );
                        ui.add_space(16.0);
                        hint(
                            ui,
                            &format!(
                                "{} chords found. Auto-Tune key was set to this key too.",
                                h.chords.len()
                            ),
                        );
                    });
                });
            }
        }
        ui.add_space(8.0);
        ui.columns(2, |cols| {
            self.transport_card(&mut cols[0], "Track player", true);
            card(&mut cols[1], "Vocoder", |ui| {
                let v = &mut self.settings.vocoder;
                ui.horizontal_wrapped(|ui| {
                    let mut bands = v.bands as f32;
                    if Knob::new("Bands", &mut bands, 8.0, 48.0).default(28.0).dec(0).tip("Number of frequency bands. More bands = clearer words; fewer = more robotic, classic vocoder sound.").show(ui) {
                        v.bands = bands.round() as u32;
                    }
                    Knob::new("Bandwidth", &mut v.bandwidth, 0.5, 3.0).default(1.3).dec(2).tip("Width of each band filter. Wider = smoother and warmer, narrower = more distinct and buzzy.").show(ui);
                    Knob::new("Attack", &mut v.attack_ms, 0.5, 50.0).default(3.0).unit(" ms").tip("How quickly the effect reacts to your voice. Short = crisp consonants.").show(ui);
                    Knob::new("Release", &mut v.release_ms, 5.0, 300.0).default(35.0).unit(" ms").dec(0).tip("How long the sound lingers after you stop a syllable. Long = smeared, dreamy.").show(ui);
                    Knob::new("Formant", &mut v.formant, -12.0, 12.0).default(0.0).unit(" st").tip("Shifts the vocal character up (smaller voice) or down (bigger voice) without changing notes.").show(ui);
                    Knob::new("Sibilance", &mut v.sibilance, 0.0, 1.5).default(0.6).dec(2).tip("Passes your 's', 't' and 'sh' sounds straight through so words stay intelligible.").show(ui);
                    Knob::new("Flatten", &mut v.flatten, 0.0, 1.0).default(0.85).dec(2).tip("Evens out the carrier's spectrum so any track (even bass-heavy ones) becomes understandable.").show(ui);
                    Knob::new("Level", &mut v.level_db, -24.0, 24.0).default(0.0).unit(" dB").tip("Output loudness of the vocoded sound.").show(ui);
                    Knob::new("Voice mix", &mut v.voice_mix, 0.0, 1.0).default(0.0).dec(2).tip("Adds your dry voice to the vocoded sound for more clarity.").show(ui);
                    Knob::new("Low freq", &mut v.freq_low, 40.0, 400.0).default(90.0).unit(" Hz").dec(0).log().tip("Lowest frequency analysed. Raise it to cut rumble.").show(ui);
                    Knob::new("High freq", &mut v.freq_high, 4000.0, 16000.0).default(9000.0).unit(" Hz").dec(0).log().tip("Highest frequency analysed. Higher = more air and detail.").show(ui);
                });
            });
        });
        ui.add_space(8.0);
        card(ui, "Synth carrier", |ui| {
            let sy = &mut self.settings.vocoder.synth;
            ui.horizontal(|ui| {
                caption(ui, "Wave");
                let items: Vec<(Wave, &str)> = Wave::ALL.iter().map(|w| (*w, w.label())).collect();
                segmented(
                    ui,
                    &mut sy.wave,
                    &items,
                    "Saw is bright and buzzy (classic vocoder). Square is hollow and reedy.",
                );
                ui.add_space(8.0);
                caption(ui, "Chord");
                combo(
                    ui,
                    "chord",
                    &mut sy.chord,
                    &Chord::ALL,
                    |c| c.label().to_string(),
                    120.0,
                    "Each key you press plays this chord.",
                );
                ui.add_space(8.0);
                caption(ui, "Octave");
                let items = [(-2, "-2"), (-1, "-1"), (0, "0"), (1, "+1"), (2, "+2")];
                segmented(ui, &mut sy.octave, &items, "Shifts all played notes up or down by octaves.");
            });
            ui.horizontal_wrapped(|ui| {
                let mut un = sy.unison as f32;
                if Knob::new("Unison", &mut un, 1.0, 3.0).default(2.0).dec(0).tip("Number of stacked, slightly detuned voices per note. More = thicker, choir-like.").show(ui) {
                    sy.unison = un.round() as u32;
                }
                Knob::new("Detune", &mut sy.detune_cents, 0.0, 50.0).default(12.0).unit(" ct").dec(0).tip("How far apart the unison voices are tuned, in cents (1/100 of a semitone).").show(ui);
                Knob::new("Width", &mut sy.width, 0.0, 1.0).default(0.6).dec(2).tip("Stereo spread of the unison voices.").show(ui);
                Knob::new("Glide", &mut sy.glide_ms, 0.0, 300.0).default(25.0).unit(" ms").dec(0).tip("Slides smoothly between notes (portamento).").show(ui);
                ui.add_space(10.0);
                ui.vertical(|ui| {
                    toggle(ui, &mut sy.drone, "Drone", "Keeps playing the root chord when no key is held, so you can talk without touching the keyboard.");
                    ui.horizontal(|ui| {
                        caption(ui, "Root note");
                        let mut root = sy.root;
                        egui::ComboBox::from_id_salt("root").width(80.0).selected_text(note_name(root as i32)).show_ui(ui, |ui| {
                            for m in 24u8..=72 {
                                ui.selectable_value(&mut root, m, note_name(m as i32));
                            }
                        }).response.on_hover_text("The note of the drone chord.");
                        sy.root = root;
                    });
                });
            });
        });
        ui.add_space(8.0);
        self.keyboard_card(ui);
        let _ = TEXT;
    }
}
