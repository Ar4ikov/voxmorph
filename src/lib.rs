#![allow(
    clippy::needless_range_loop,
    clippy::collapsible_if,
    clippy::should_implement_trait,
    clippy::too_many_arguments
)]
//! VoxMorph - real-time voice changer, vocoder and vocaloid-style retuner.

pub mod ai;
pub mod audio_file;
pub mod dsp;
pub mod melody;
pub mod params;

/// Internal sample rate of the DSP engine.
pub const ENGINE_RATE: u32 = 48_000;
pub mod engine;
pub mod gui;
pub mod harmony;
pub mod io;
pub mod presets;
pub mod resample;
