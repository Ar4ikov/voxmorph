//! VoxMorph - real-time voice changer, vocoder and vocaloid-style retuner.

pub mod audio_file;
pub mod dsp;
pub mod melody;
pub mod params;

/// Internal sample rate of the DSP engine.
pub const ENGINE_RATE: u32 = 48_000;
pub mod engine;
pub mod io;
pub mod resample;
pub mod gui;
pub mod presets;
