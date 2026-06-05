//! Polyphase rational resampler for complex baseband.
//!
//! Used to convert the 6.912 Msps bladeRF capture to the 6.144 Msps bootstrap
//! domain (ratio 8/9), so bootstrap processing matches the A/321 / gr-atsc3
//! construction exactly (FFT-2048, integer cyclic shifts).

use num_complex::Complex32;

pub struct RationalResampler {
    interp: usize,
    decim: usize,
    /// Polyphase taps: phase[p][k]; output phase selects a sub-filter.
    phases: Vec<Vec<f32>>,
    taps_per_phase: usize,
    /// History of the most recent input samples (length = taps_per_phase).
    history: Vec<Complex32>,
}

impl RationalResampler {
    /// `interp`/`decim` define the resampling ratio (output = input*interp/decim).
    /// `half_taps` controls the prototype low-pass length (taps_per_phase ≈ 2*half_taps).
    pub fn new(interp: usize, decim: usize, half_taps: usize) -> Self {
        let proto = design_prototype(interp, decim, half_taps);
        let taps_per_phase = proto.len().div_ceil(interp);
        // Pad prototype to a multiple of interp, then deinterleave into phases.
        let mut padded = proto.clone();
        padded.resize(taps_per_phase * interp, 0.0);
        let mut phases = vec![vec![0.0f32; taps_per_phase]; interp];
        for (i, &t) in padded.iter().enumerate() {
            phases[i % interp][i / interp] = t;
        }
        RationalResampler {
            interp,
            decim,
            phases,
            taps_per_phase,
            history: vec![Complex32::new(0.0, 0.0); taps_per_phase],
        }
    }

    /// Resample a whole buffer (offline; flushes nothing, stateful across calls).
    pub fn process(&mut self, input: &[Complex32]) -> Vec<Complex32> {
        // Conceptual upsampled index `n` runs at the interpolated rate. Output
        // sample j corresponds to upsampled index j*decim. Each output reads one
        // polyphase sub-filter against the input history.
        let mut out = Vec::with_capacity(input.len() * self.interp / self.decim + 2);
        let tpp = self.taps_per_phase;
        // We process sample-by-sample, advancing a phase accumulator.
        // `phase` = which polyphase branch; `in_advance` = inputs to shift in.
        // Standard L/M resampler commutator:
        let mut phase: usize = 0;
        let mut idx: usize = 0; // index into input of the *newest* sample in window
        // Prime: treat history as the samples before input[0].
        // Build a working window combining history + input via an index map.
        let get = |i: isize, hist: &[Complex32], inp: &[Complex32]| -> Complex32 {
            // i indexes the input stream with negative values reaching into history.
            if i >= 0 {
                inp.get(i as usize).copied().unwrap_or(Complex32::new(0.0, 0.0))
            } else {
                let h = (hist.len() as isize + i) as usize;
                hist[h]
            }
        };
        while idx < input.len() {
            // Compute one output for the current phase using taps_per_phase inputs
            // ending at `idx`.
            let taps = &self.phases[phase];
            let mut acc = Complex32::new(0.0, 0.0);
            for k in 0..tpp {
                let s = get(idx as isize - k as isize, &self.history, input);
                acc += s * taps[k];
            }
            out.push(acc * self.interp as f32);
            // Advance commutator by decim phase steps.
            phase += self.decim;
            idx += phase / self.interp;
            phase %= self.interp;
        }
        // Save the last tpp input samples as history for the next call.
        let n = input.len();
        for k in 0..tpp {
            let i = n as isize - tpp as isize + k as isize;
            self.history[k] = get(i, &self.history, input);
        }
        out
    }
}

/// Windowed-sinc low-pass prototype at the interpolated rate, cutoff at the
/// lower Nyquist of the two rates, Kaiser window (beta ~8).
fn design_prototype(interp: usize, decim: usize, half_taps: usize) -> Vec<f32> {
    let n_taps = 2 * half_taps * interp + 1;
    let fc = 0.5 / interp.max(decim) as f64; // normalized to interpolated rate
    let beta = 8.0f64;
    let i0_beta = bessel_i0(beta);
    let mid = (n_taps - 1) as f64 / 2.0;
    let mut taps = vec![0.0f32; n_taps];
    for (i, t) in taps.iter_mut().enumerate() {
        let x = i as f64 - mid;
        // sinc
        let s = if x == 0.0 {
            2.0 * fc
        } else {
            (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x)
        };
        // Kaiser window
        let r = x / mid;
        let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
        *t = (s * w) as f32;
    }
    // Normalize DC gain to 1.
    let sum: f32 = taps.iter().sum();
    for t in taps.iter_mut() {
        *t /= sum;
    }
    taps
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let halfx = x / 2.0;
    for k in 1..40 {
        term *= (halfx / k as f64).powi(2);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}
