// Copyright 2021-2023 Ron Economos (gr-atsc3); modified for this receiver.
// SPDX-License-Identifier: GPL-3.0-or-later

//! A/321 bootstrap: reference sequence generation, detection, and signaling
//! decode. All processing is in the 6.144 Msps bootstrap domain (FFT-2048).
//! The sequence construction follows the gr-atsc3 transmitter.

use std::sync::Arc;

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::{BOOTSTRAP_FFT, B_SIZE, C_SIZE, NUM_BOOTSTRAP_SYMBOLS, PN_SEED, ZC_LEN, ZC_ROOT};

const N: usize = BOOTSTRAP_FFT; // 2048
const LEFT_NULLS: usize = 275; // TX places ZC starting here within the 2048 grid
const HALF: usize = ZC_LEN / 2; // 749 occupied carriers each side of the center null

/// Precomputed bootstrap references and FFT plans.
pub struct Bootstrap {
    /// Per-symbol frequency-domain reference (natural FFT order, DC at bin 0).
    /// Each bootstrap symbol uses a different PN segment, so all four differ.
    ref_freq: Vec<Vec<Complex32>>,
    /// Occupied subcarrier indices (same for every symbol).
    occupied: Vec<usize>,
    /// Time-domain A-part of symbol 0 (the un-shifted reference), length N.
    ref_time: Vec<Complex32>,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
}

/// Decoded bootstrap signaling.
#[derive(Debug, Clone)]
pub struct Signaling {
    /// Measured absolute cyclic shifts per symbol (symbol 0 ≈ 0).
    pub abs_shift: [i32; NUM_BOOTSTRAP_SYMBOLS],
    /// Recovered signaling bytes: [0]=frame-interval/bandwidth, [1]=BSR coeff,
    /// [2]=preamble_structure.
    pub signal: [u8; 3],
    /// Per-symbol cyclic-shift detection peak ratio (peak / mean), a quality metric.
    pub shift_quality: [f32; NUM_BOOTSTRAP_SYMBOLS],
}

/// A/321 fixed value of the second signalling field (BSR coefficient).
pub const BSR_COEFFICIENT: u8 = 2;

impl Signaling {
    /// Heuristic validity check used to reject false-alarm correlation peaks.
    /// The BSR coefficient is a known constant (2), the preamble_structure index
    /// is bounded (<160), and a real frame has strong, similar shift peaks.
    pub fn is_valid(&self) -> bool {
        let min_q = self.shift_quality.iter().cloned().fold(f32::INFINITY, f32::min);
        self.signal[1] == BSR_COEFFICIENT && self.signal[2] < 160 && min_q > 15.0
    }
}

impl Bootstrap {
    pub fn new() -> Self {
        let pn = pn_sequence(ZC_LEN * (NUM_BOOTSTRAP_SYMBOLS / 2));
        let zc = zadoff_chu();

        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(N);
        let ifft = planner.plan_fft_inverse(N);

        let mut ref_freq = Vec::with_capacity(NUM_BOOTSTRAP_SYMBOLS);
        for k in 0..NUM_BOOTSTRAP_SYMBOLS {
            ref_freq.push(build_ref_freq(&pn, &zc, k));
        }
        let occupied: Vec<usize> = (0..N).filter(|&i| ref_freq[0][i].norm_sqr() > 0.0).collect();

        // Reference time-domain A-part = IFFT(symbol-0 ref), normalized like TX.
        let mut ref_time = ref_freq[0].clone();
        ifft.process(&mut ref_time);
        let scale = 1.0 / ((N as f32) * (1498.0f32).sqrt());
        for s in ref_time.iter_mut() {
            *s *= scale;
        }

        Bootstrap { ref_freq, occupied, ref_time, fft, ifft }
    }

    /// The un-shifted symbol-0 A-part (2048 samples), for cross-correlation.
    pub fn reference_a(&self) -> &[Complex32] {
        &self.ref_time
    }

    /// Decode the cyclic shift of one received A-part (2048 samples) against the
    /// reference for bootstrap symbol `sym`: IFFT of `rx_freq * conj(ref_freq)`
    /// peaks at the absolute cyclic shift.
    pub fn decode_shift(&self, sym: usize, a_part: &[Complex32]) -> (i32, f32) {
        debug_assert_eq!(a_part.len(), N);
        let mut buf: Vec<Complex32> = a_part.to_vec();
        self.fft.process(&mut buf);
        let mut prod = vec![Complex32::new(0.0, 0.0); N];
        for &k in &self.occupied {
            prod[k] = buf[k] * self.ref_freq[sym][k].conj();
        }
        self.ifft.process(&mut prod);
        let mut peak = 0.0f32;
        let mut peak_i = 0usize;
        let mut sum = 0.0f32;
        for (i, v) in prod.iter().enumerate() {
            let m = v.norm_sqr();
            sum += m;
            if m > peak {
                peak = m;
                peak_i = i;
            }
        }
        let mean = sum / N as f32;
        let quality = if mean > 0.0 { peak / mean } else { 0.0 };
        (peak_i as i32, quality)
    }

    /// De-map one A-part for symbol `sym`: returns Y[k] = FFT(a)[k]·conj(ref[k])
    /// on occupied subcarriers (zero elsewhere). The phase of Y carries the
    /// symbol's cyclic shift as a linear ramp across k.
    pub fn demap(&self, sym: usize, a_part: &[Complex32]) -> Vec<Complex32> {
        let mut buf: Vec<Complex32> = a_part.to_vec();
        self.fft.process(&mut buf);
        let mut y = vec![Complex32::new(0.0, 0.0); N];
        for &k in &self.occupied {
            y[k] = buf[k] * self.ref_freq[sym][k].conj();
        }
        y
    }

    /// |IFFT(Yi · conj(Yj))|² — peaks at the *relative* cyclic shift (abs_i -
    /// abs_j). The common per-frame timing offset and CFO cancel in the product,
    /// so these can be accumulated non-coherently across frames.
    pub fn rel_corr_mag2(&self, yi: &[Complex32], yj: &[Complex32]) -> Vec<f32> {
        let mut p: Vec<Complex32> = (0..N).map(|k| yi[k] * yj[k].conj()).collect();
        self.ifft.process(&mut p);
        p.iter().map(|c| c.norm_sqr()).collect()
    }

    /// Map a measured relative cyclic shift to the 8-bit signalling value.
    pub fn shift_to_signal(rel_shift: i32) -> u8 {
        reversebits(inv_gray_code_cyclic_shift(rel_shift.rem_euclid(N as i32) as u32))
    }

    /// Given the four A-parts of a detected bootstrap, recover signaling.
    pub fn decode_signaling(&self, a_parts: &[&[Complex32]]) -> Signaling {
        let mut abs_shift = [0i32; NUM_BOOTSTRAP_SYMBOLS];
        let mut shift_quality = [0.0f32; NUM_BOOTSTRAP_SYMBOLS];
        for k in 0..NUM_BOOTSTRAP_SYMBOLS {
            let (s, q) = self.decode_shift(k, a_parts[k]);
            abs_shift[k] = s;
            shift_quality[k] = q;
        }
        let mut signal = [0u8; 3];
        for i in 0..3 {
            let rel = (abs_shift[i] - abs_shift[i + 1]).rem_euclid(N as i32);
            let revbits = inv_gray_code_cyclic_shift(rel as u32);
            signal[i] = reversebits(revbits);
        }
        Signaling { abs_shift, signal, shift_quality }
    }

    /// Synthesize a full 4-symbol bootstrap (12288 samples @6.144 Msps) carrying
    /// `signal`, mirroring the gr-atsc3 transmitter. Used for self-test.
    pub fn synthesize(&self, signal: [u8; 3]) -> Vec<Complex32> {
        let scale = 1.0 / ((N as f32) * (1498.0f32).sqrt());
        let mut out = Vec::with_capacity(NUM_BOOTSTRAP_SYMBOLS * (N + B_SIZE + C_SIZE));
        let mut abs_shift = 0i32;
        for k in 0..NUM_BOOTSTRAP_SYMBOLS {
            // Un-shifted A from this symbol's frequency reference.
            let mut a = self.ref_freq[k].clone();
            self.ifft.process(&mut a);
            for s in a.iter_mut() {
                *s *= scale;
            }
            // Apply cyclic shift carried by the previous signalling byte.
            let time: Vec<Complex32> = if k == 0 {
                a.clone()
            } else {
                let rel = gray_code_cyclic_shift(reversebits(signal[k - 1]) as u32) as i32;
                abs_shift = (abs_shift - rel).rem_euclid(N as i32);
                let s = abs_shift as usize;
                let mut t = vec![Complex32::new(0.0, 0.0); N];
                for i in 0..N {
                    t[(i + s) % N] = a[i];
                }
                t
            };
            let sign = if k == 3 { -1.0 } else { 1.0 };
            let time: Vec<Complex32> = time.iter().map(|&v| v * sign).collect();

            // B part (frequency-shifted partial copy), per TX.
            let twopi = 2.0 * std::f32::consts::PI;
            let mut partb = vec![Complex32::new(0.0, 0.0); B_SIZE];
            if k == 0 {
                for n in 0..B_SIZE {
                    let ph = twopi * (n + C_SIZE) as f32 / N as f32;
                    partb[n] = time[n + (N - B_SIZE)] * Complex32::from_polar(1.0, ph);
                }
            } else {
                for n in 0..B_SIZE {
                    let ph = -twopi * (n as f32 - C_SIZE as f32) / N as f32;
                    partb[n] = time[n + (N - C_SIZE)] * Complex32::from_polar(1.0, ph);
                }
            }
            // Assemble symbol.
            if k == 0 {
                out.extend_from_slice(&time[N - C_SIZE..N]); // C
                out.extend_from_slice(&time); // A
                out.extend_from_slice(&partb); // B
            } else {
                out.extend_from_slice(&partb); // B
                out.extend_from_slice(&time[N - C_SIZE..N]); // C
                out.extend_from_slice(&time); // A
            }
        }
        out
    }
}

impl Default for Bootstrap {
    fn default() -> Self {
        Self::new()
    }
}

/// Build the frequency-domain ZC*PN reference for bootstrap symbol `sym`, in
/// natural FFT order (DC at bin 0). Each symbol consumes its own PN segment.
fn build_ref_freq(pn: &[bool], zc: &[Complex32], sym: usize) -> Vec<Complex32> {
    let mut grid = vec![Complex32::new(0.0, 0.0); N];
    let base = sym * HALF; // PN index base (advances by HALF per symbol in TX)
    let mut zci = 0usize;
    for i in 0..HALF {
        grid[zci + LEFT_NULLS] = if pn[base + i] { -zc[zci] } else { zc[zci] };
        zci += 1;
    }
    grid[zci + LEFT_NULLS] = Complex32::new(0.0, 0.0); // center null
    zci += 1;
    for i in 0..HALF {
        // second half reads the same PN segment reversed
        grid[zci + LEFT_NULLS] = if pn[base + (HALF - 1 - i)] { -zc[zci] } else { zc[zci] };
        zci += 1;
    }
    // fftshift to natural order (DC at bin 0).
    let mut nat = vec![Complex32::new(0.0, 0.0); N];
    for i in 0..N {
        nat[i] = grid[(i + N / 2) % N];
    }
    nat
}

/// PN sequence (A/321): 16-bit LFSR, seed 0x19d, feedback taps 0,1,14,15,16.
fn pn_sequence(len: usize) -> Vec<bool> {
    let mut sr: u32 = PN_SEED as u32;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let b = ((sr) ^ (sr >> 1) ^ (sr >> 14) ^ (sr >> 15) ^ (sr >> 16)) & 1;
        out.push((sr & 1) != 0);
        sr >>= 1;
        if b != 0 {
            sr |= 0x8000;
        }
    }
    out
}

/// Zadoff-Chu sequence, root q=137, length 1499 (A/321).
fn zadoff_chu() -> Vec<Complex32> {
    let q = ZC_ROOT;
    (0..ZC_LEN as i64)
        .map(|n| {
            let phase = std::f64::consts::PI * q as f64 * (-(n) * (n + 1)) as f64 / 1499.0;
            Complex32::new(phase.cos() as f32, phase.sin() as f32)
        })
        .collect()
}

/// 8-bit reversal (A/321 reversebits).
fn reversebits(b: u8) -> u8 {
    let mut b = b;
    b = (b & 0xF0) >> 4 | (b & 0x0F) << 4;
    b = (b & 0xCC) >> 2 | (b & 0x33) << 2;
    b = (b & 0xAA) >> 1 | (b & 0x55) << 1;
    b
}

/// Forward Gray-code cyclic-shift map (mirror of gr-atsc3).
pub fn gray_code_cyclic_shift(signal_bits: u32) -> u32 {
    const VALID: i32 = 8;
    let mut m = [0i32; 11];
    for i in 0..11i32 {
        if i < 10 - VALID {
            m[i as usize] = 0;
        } else if i == 10 - VALID {
            m[i as usize] = 1;
        } else {
            let mut sum = 0;
            for k in 0..=(10 - i) {
                sum += ((signal_bits >> k) & 1) as i32;
            }
            m[i as usize] = sum % 2;
        }
    }
    let mut sum = 0u32;
    for n in 0..11 {
        sum += (m[n] as u32) << n;
    }
    sum
}

/// Invert the Gray-code cyclic-shift map: recover the 8-bit signalling value.
fn inv_gray_code_cyclic_shift(shift: u32) -> u8 {
    let m = |n: i32| ((shift >> n) & 1) as u8;
    let mut b = 0u8;
    b |= m(10); // b0
    for j in 1..8i32 {
        let bj = m(10 - j) ^ m(11 - j);
        b |= bj << j;
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_roundtrip() {
        for s in 0u32..256 {
            let shift = gray_code_cyclic_shift(s);
            assert_eq!(shift & 0x7, 0x4, "marker bits for signal {s}");
            let back = inv_gray_code_cyclic_shift(shift);
            assert_eq!(back as u32, s, "roundtrip signal {s} via shift {shift}");
        }
    }

    #[test]
    fn reversebits_involution() {
        for b in 0u16..256 {
            assert_eq!(reversebits(reversebits(b as u8)), b as u8);
        }
    }

    /// End-to-end: synthesize a known bootstrap, slice its A-parts at the A/321
    /// offsets, and confirm the decoder recovers the exact signalling bytes.
    #[test]
    fn synth_decode_roundtrip() {
        let boot = Bootstrap::new();
        // signal[1] must be BSR_COEFFICIENT(2); [0],[2] arbitrary in range.
        let signal = [0x0Du8, 0x02, 0x5A];
        let bs = boot.synthesize(signal);
        // A-part offsets within the 12288-sample bootstrap (sym0=C+A+B):
        // sym0 A at C_SIZE; sym k>0 A at k*3072 + B_SIZE + C_SIZE.
        let a_off = [
            C_SIZE,
            3072 + B_SIZE + C_SIZE,
            2 * 3072 + B_SIZE + C_SIZE,
            3 * 3072 + B_SIZE + C_SIZE,
        ];
        let a_parts: Vec<Vec<Complex32>> =
            a_off.iter().map(|&o| bs[o..o + N].to_vec()).collect();
        let refs: Vec<&[Complex32]> = a_parts.iter().map(|v| v.as_slice()).collect();
        let dec = boot.decode_signaling(&refs);
        assert_eq!(dec.abs_shift[0], 0, "symbol 0 shift must be 0");
        assert_eq!(dec.signal, signal, "recovered signalling mismatch: {:?}", dec);
    }
}
