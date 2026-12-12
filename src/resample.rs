//! Streaming cubic resampler with a continuously adjustable ratio. Used on both audio
//! device boundaries: it converts between the device rate and the engine rate and, with a
//! tiny ratio trim, absorbs the clock drift between two independent devices.

use crate::dsp::util::cubic;

pub struct Resampler<const N: usize> {
    hist: [[f32; N]; 4],
    frac: f64,
}

impl<const N: usize> Default for Resampler<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Resampler<N> {
    pub fn new() -> Self {
        Self { hist: [[0.0; N]; 4], frac: 0.0 }
    }

    /// Produce one output frame. `ratio` = source frames consumed per output frame;
    /// `pull` supplies the next source frame whenever one is needed.
    #[inline]
    pub fn next(&mut self, ratio: f64, pull: &mut impl FnMut() -> [f32; N]) -> [f32; N] {
        let t = self.frac as f32;
        let mut out = [0.0; N];
        for c in 0..N {
            out[c] = cubic(self.hist[0][c], self.hist[1][c], self.hist[2][c], self.hist[3][c], t);
        }
        self.frac += ratio;
        while self.frac >= 1.0 {
            self.frac -= 1.0;
            self.hist.rotate_left(1);
            self.hist[3] = pull();
        }
        out
    }
}

/// Estimates how far a ring buffer is from its target fill level and returns a small
/// ratio correction (proportional control, heavily smoothed, hard-limited to +-0.4 %).
pub struct DriftControl {
    smoothed: f64,
    target: f64,
    rate: f64,
}

impl DriftControl {
    pub fn new(target_frames: f64, rate: f64) -> Self {
        Self { smoothed: target_frames, target: target_frames, rate }
    }

    pub fn set_target(&mut self, target: f64) {
        self.target = target;
    }

    /// `fill` = frames currently buffered. Returns a multiplier close to 1.0.
    #[inline]
    pub fn correction(&mut self, fill: f64) -> f64 {
        self.smoothed += (fill - self.smoothed) * 0.002;
        let err = (self.smoothed - self.target) / (self.rate * 0.75);
        1.0 + err.clamp(-0.004, 0.004)
    }
}
