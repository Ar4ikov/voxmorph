//! Channel vocoder: the modulator (your voice) is split into bands, the envelope of
//! every band is imposed on the same band of the carrier (any signal).

use super::pitch::FS;
use super::util::{Biquad, db_to_lin, sanitize, tc_coeff};
use crate::params::VocoderSettings;

pub const MAX_BANDS: usize = 48;
const ENV_SCALE: f32 = std::f32::consts::FRAC_PI_2; // mean(|sine|) -> amplitude

#[derive(Clone, Copy)]
struct Cfg {
    bands: usize,
    low: f32,
    high: f32,
    bandwidth: f32,
}

pub struct ChannelVocoder {
    cfg: Option<Cfg>,
    n: usize,
    mod_f: Vec<[Biquad; 2]>,
    car_f: [Vec<[Biquad; 2]>; 2],
    env: [f32; MAX_BANDS],
    car_env: [[f32; MAX_BANDS]; 2],
    shifted: [f32; MAX_BANDS],
    sib_hp: Biquad,
    log_spacing: f32,
}

impl Default for ChannelVocoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelVocoder {
    pub fn new() -> Self {
        let id = [Biquad::identity(); 2];
        Self {
            cfg: None,
            n: 0,
            mod_f: vec![id; MAX_BANDS],
            car_f: [vec![id; MAX_BANDS], vec![id; MAX_BANDS]],
            env: [0.0; MAX_BANDS],
            car_env: [[0.0; MAX_BANDS]; 2],
            shifted: [0.0; MAX_BANDS],
            sib_hp: Biquad::highpass(5500.0, 0.7, FS),
            log_spacing: 0.1,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn configure(&mut self, p: &VocoderSettings) {
        let bands = (p.bands as usize).clamp(4, MAX_BANDS);
        let low = p.freq_low.clamp(40.0, 2000.0);
        let high = p.freq_high.clamp(low * 2.0, FS * 0.45);
        let cfg = Cfg { bands, low, high, bandwidth: p.bandwidth.clamp(0.4, 3.0) };
        if let Some(c) = self.cfg {
            if c.bands == cfg.bands && c.low == cfg.low && c.high == cfg.high && c.bandwidth == cfg.bandwidth {
                return;
            }
        }
        self.n = bands;
        let ratio = (high / low).powf(1.0 / (bands as f32 - 1.0));
        self.log_spacing = ratio.ln();
        let bw_oct = ratio.log2() * cfg.bandwidth;
        // RBJ: Q from bandwidth in octaves
        let q = 1.0 / (2.0 * (std::f32::consts::LN_2 / 2.0 * bw_oct).sinh());
        let q = q.clamp(0.7, 40.0);
        for i in 0..bands {
            let f = low * ratio.powi(i as i32);
            let bq = Biquad::bandpass(f, q, FS);
            self.mod_f[i][0].set_coeffs_from(&bq);
            self.mod_f[i][1].set_coeffs_from(&bq);
            for ch in 0..2 {
                self.car_f[ch][i][0].set_coeffs_from(&bq);
                self.car_f[ch][i][1].set_coeffs_from(&bq);
            }
        }
        self.cfg = Some(cfg);
    }

    /// `modu`: mono modulator, `car_l/car_r`: carrier. Output is written to `out_l/out_r`.
    pub fn process(
        &mut self,
        modu: &[f32],
        car_l: &[f32],
        car_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        p: &VocoderSettings,
    ) {
        self.configure(p);
        let n = self.n;
        let att = tc_coeff(p.attack_ms.max(0.2), FS);
        let rel = tc_coeff(p.release_ms.max(1.0), FS);
        let car_att = tc_coeff(4.0, FS);
        let car_rel = tc_coeff(60.0, FS);
        let flatten = p.flatten.clamp(0.0, 1.0);
        let gain = db_to_lin(p.level_db) * 1.6;
        let sib = p.sibilance;
        let shift_bands = if self.log_spacing > 0.0 {
            -(2f32.powf(p.formant / 12.0)).ln() / self.log_spacing
        } else {
            0.0
        };
        // sib_hp is fixed; sample loop
        for k in 0..modu.len() {
            let x = modu[k];
            let c = [car_l[k], car_r[k]];

            // analysis: modulator envelopes
            for i in 0..n {
                let m0 = self.mod_f[i][0].process(x);
                let m = self.mod_f[i][1].process(m0);
                let a = m.abs();
                let coef = if a > self.env[i] { att } else { rel };
                self.env[i] = a + (self.env[i] - a) * coef;
            }
            // formant shift = resample the envelope along the band axis
            if shift_bands.abs() < 1e-4 {
                self.shifted[..n].copy_from_slice(&self.env[..n]);
            } else {
                for i in 0..n {
                    let src = (i as f32 + shift_bands).clamp(0.0, (n - 1) as f32);
                    let i0 = src.floor() as usize;
                    let i1 = (i0 + 1).min(n - 1);
                    let t = src - i0 as f32;
                    self.shifted[i] = self.env[i0] * (1.0 - t) + self.env[i1] * t;
                }
            }

            // carrier bands
            let mut acc = [0.0f32; 2];
            for ch in 0..2 {
                let mut bands_out = [0.0f32; MAX_BANDS];
                let mut mean_amp = 0.0f32;
                for i in 0..n {
                    let c0 = self.car_f[ch][i][0].process(c[ch]);
                    let cb = self.car_f[ch][i][1].process(c0);
                    let a = cb.abs();
                    let coef = if a > self.car_env[ch][i] { car_att } else { car_rel };
                    self.car_env[ch][i] = a + (self.car_env[ch][i] - a) * coef;
                    bands_out[i] = cb;
                    mean_amp += self.car_env[ch][i];
                }
                let reference = (mean_amp / n as f32) * ENV_SCALE + 1e-5;
                for i in 0..n {
                    let amp_c = self.car_env[ch][i] * ENV_SCALE + 1e-5;
                    // blend between per-band normalisation and global normalisation
                    let g = (1.0 / amp_c).powf(flatten) * (1.0 / reference).powf(1.0 - flatten);
                    let v = (bands_out[i] * g).clamp(-3.0, 3.0);
                    acc[ch] += v * self.shifted[i] * ENV_SCALE;
                }
            }
            let hf = if sib > 0.0 { self.sib_hp.process(x) * sib } else { 0.0 };
            out_l[k] = sanitize(acc[0] * gain + hf);
            out_r[k] = sanitize(acc[1] * gain + hf);
        }
    }
}
