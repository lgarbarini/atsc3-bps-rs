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
    /// Persistent commutator branch (0..interp) carried across `process` calls.
    phase: usize,
    /// Persistent input-cursor carry: how many leading samples of the *next*
    /// call's input the commutator has already advanced past (0..=1 here). Must
    /// persist with `phase` or every chunk boundary re-aligns to sample 0 and
    /// injects a fractional-sample timing glitch (plus a slow length drift).
    in_carry: usize,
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
        // Store each sub-filter reversed (oldest-tap first) so the convolution
        // pairs it forward with an oldest→newest input window — a forward/forward
        // dot product the compiler can vectorize (see `process`).
        for p in &mut phases {
            p.reverse();
        }
        RationalResampler {
            interp,
            decim,
            phases,
            taps_per_phase,
            history: vec![Complex32::new(0.0, 0.0); taps_per_phase],
            phase: 0,
            in_carry: 0,
        }
    }

    /// Resample a buffer, advancing filter and commutator state so that feeding
    /// a stream in arbitrary chunks yields the same output as one whole call.
    pub fn process(&mut self, input: &[Complex32]) -> Vec<Complex32> {
        let tpp = self.taps_per_phase;
        let mut out = Vec::with_capacity(input.len() * self.interp / self.decim + 2);

        // Resume the commutator where the previous call left off (NOT at 0) so
        // the resampled stream is phase-continuous across chunk boundaries.
        let mut phase: usize = self.phase;
        let mut idx: usize = self.in_carry; // newest input sample of the current window
        // Each output convolves the (reversed) sub-filter against the window that
        // ENDS at input[idx]: samples input[idx-tpp+1 ..= idx] (oldest→newest),
        // negative indices reaching into the carried history.
        let get = |i: isize, hist: &[Complex32], inp: &[Complex32]| -> Complex32 {
            if i >= 0 {
                inp.get(i as usize).copied().unwrap_or(Complex32::new(0.0, 0.0))
            } else {
                hist[(hist.len() as isize + i) as usize]
            }
        };
        let gain = self.interp as f32;
        while idx < input.len() {
            let taps = &self.phases[phase];
            let start = idx as isize + 1 - tpp as isize; // stream index of the oldest tap
            let acc = if start >= 0 {
                // Hot path: the whole window lies inside `input`. Accumulate with
                // four independent sums so the FMA chain isn't serialized on one
                // accumulator (a plain reduction is latency-bound — LLVM won't
                // reassociate floats — and runs several× slower).
                let w = &input[start as usize..=idx];
                let z = || Complex32::new(0.0, 0.0);
                let (mut a0, mut a1, mut a2, mut a3) = (z(), z(), z(), z());
                let (mut a4, mut a5, mut a6, mut a7) = (z(), z(), z(), z());
                let mut k = 0;
                while k + 8 <= tpp {
                    a0 += w[k] * taps[k];
                    a1 += w[k + 1] * taps[k + 1];
                    a2 += w[k + 2] * taps[k + 2];
                    a3 += w[k + 3] * taps[k + 3];
                    a4 += w[k + 4] * taps[k + 4];
                    a5 += w[k + 5] * taps[k + 5];
                    a6 += w[k + 6] * taps[k + 6];
                    a7 += w[k + 7] * taps[k + 7];
                    k += 8;
                }
                let mut acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
                while k < tpp {
                    acc += w[k] * taps[k];
                    k += 1;
                }
                acc
            } else {
                // Slow path (only the first ~tpp outputs of a call): the window
                // reaches back into the carried history.
                let mut acc = Complex32::new(0.0, 0.0);
                for (m, t) in taps.iter().enumerate() {
                    acc += get(start + m as isize, &self.history, input) * t;
                }
                acc
            };
            out.push(acc * gain);
            // Advance commutator by decim phase steps.
            phase += self.decim;
            idx += phase / self.interp;
            phase %= self.interp;
        }

        // Carry the commutator state into the next call. `idx` finished at the
        // first cursor position past this input; the overshoot becomes the next
        // call's starting offset (its leading samples already consumed).
        self.phase = phase;
        self.in_carry = idx - input.len();
        // History for the next call = the last tpp input samples.
        let n = input.len();
        for k in 0..tpp {
            self.history[k] = get(n as isize - tpp as isize + k as isize, &self.history, input);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeding the resampler in chunks (as the live SDR path does) must yield the
    /// same output — same length, same samples — as one whole-buffer call. This
    /// guards the commutator-state carry between `process` calls.
    #[test]
    fn chunked_matches_whole() {
        let n = 20_000usize;
        let sig: Vec<Complex32> = (0..n)
            .map(|i| {
                let t = i as f32;
                Complex32::new((0.013 * t).sin() + (0.0007 * t).cos(), (0.011 * t).cos())
            })
            .collect();
        let whole = RationalResampler::new(432, 625, 24).process(&sig);

        // Try a constant chunk size and an irregular (prime-ish, odd) one.
        for &csize in &[8192usize, 513, 1] {
            let mut r = RationalResampler::new(432, 625, 24);
            let mut chunked = Vec::new();
            for c in sig.chunks(csize) {
                chunked.extend(r.process(c));
            }
            assert_eq!(whole.len(), chunked.len(), "length drift at chunk {csize}");
            let maxerr = whole
                .iter()
                .zip(&chunked)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0f32, f32::max);
            assert!(maxerr < 1e-5, "chunk {csize} diverges from whole: {maxerr}");
        }
    }
}
