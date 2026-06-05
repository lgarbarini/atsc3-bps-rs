//! Bootstrap presence detection + framing on a 6.912 Msps complex buffer.
//! Shared by the offline `bootstrap` decoder and the live `scan` tool.

use std::sync::Arc;

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::bootstrap::{Bootstrap, Signaling};
use crate::resample::RationalResampler;
use crate::{BOOTSTRAP_FFT, BOOTSTRAP_RATE};

const N: usize = BOOTSTRAP_FFT;
/// A-part start offsets (@6.144) of the 4 symbols, relative to the symbol-0 peak.
pub const A_OFFSETS: [usize; 4] = [0, 3576, 6648, 9720];

pub struct Detector {
    boot: Bootstrap,
    cfos: Vec<f32>,
    nb: usize,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    /// Per-CFO conj(FFT(reference)) precomputed once.
    href: Vec<Vec<Complex32>>,
    /// Σ|ref_time|², for normalized (amplitude-independent) correlation.
    ref_energy: f32,
}

/// A decoded bootstrap frame.
pub struct FrameDecode {
    pub p0: usize,
    pub cfo_hz: f32,
    pub sig: Signaling,
}

pub struct Analysis {
    /// Resampled signal at 6.144 Msps.
    pub x: Vec<Complex32>,
    /// Best correlation magnitude over the CFO grid, per sample.
    pub corr: Vec<f32>,
    /// CFO (Hz) that produced the best correlation, per sample.
    pub cfo: Vec<f32>,
    pub max: f32,
    pub median: f32,
    pub peak_over_median: f32,
    /// Candidate symbol-0 A-part positions in `x`.
    pub peaks: Vec<usize>,
}

impl Detector {
    pub fn new(cfos: Vec<f32>) -> Self {
        let boot = Bootstrap::new();
        let nb = 8192usize;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(nb);
        let ifft = planner.plan_fft_inverse(nb);
        let reference = boot.reference_a().to_vec();
        let mut href = Vec::with_capacity(cfos.len());
        for &f in &cfos {
            let mut h = vec![Complex32::new(0.0, 0.0); nb];
            for (m, &r) in reference.iter().enumerate() {
                let ph = 2.0 * std::f32::consts::PI * f * m as f32 / BOOTSTRAP_RATE as f32;
                h[m] = r * Complex32::from_polar(1.0, ph);
            }
            fft.process(&mut h);
            for v in h.iter_mut() {
                *v = v.conj();
            }
            href.push(h);
        }
        let ref_energy: f32 = reference.iter().map(|c| c.norm_sqr()).sum();
        Detector { boot, cfos, nb, fft, ifft, href, ref_energy }
    }

    pub fn bootstrap(&self) -> &Bootstrap {
        &self.boot
    }

    /// Resample `sig` (6.912) to 6.144, correlate over the CFO grid, find peaks.
    pub fn process(&self, sig_6912: &[Complex32]) -> Analysis {
        let mut rs = RationalResampler::new(8, 9, 16);
        let mut x = rs.process(sig_6912);
        let dc: Complex32 = x.iter().sum::<Complex32>() / x.len().max(1) as f32;
        for s in x.iter_mut() {
            *s -= dc;
        }

        let mut best_corr = vec![0.0f32; x.len()];
        let mut best_cfo = vec![0.0f32; x.len()];
        for (ci, _) in self.cfos.iter().enumerate() {
            let corr = self.xcorr(&x, &self.href[ci]);
            for i in 0..x.len() {
                if corr[i] > best_corr[i] {
                    best_corr[i] = corr[i];
                    best_cfo[i] = self.cfos[ci];
                }
            }
        }

        let mut sorted = best_corr.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        let max = sorted.last().copied().unwrap_or(0.0);
        let peak_over_median = max / median.max(1e-9);

        // peak picking — lenient threshold; false peaks are rejected later by
        // decode validation (BSR==2 etc.), so favour recall here.
        let thresh = (max * 0.4).max(median * 4.5);
        let guard = 3072;
        let mut peaks = Vec::new();
        let mut i = N;
        while i + N < best_corr.len() {
            if best_corr[i] > thresh {
                let lo = i.saturating_sub(guard);
                let hi = (i + guard).min(best_corr.len());
                let local_max = best_corr[lo..hi].iter().cloned().fold(0.0f32, f32::max);
                if best_corr[i] >= local_max {
                    peaks.push(i);
                    i += guard;
                    continue;
                }
            }
            i += 1;
        }

        Analysis { x, corr: best_corr, cfo: best_cfo, max, median, peak_over_median, peaks }
    }

    /// Derotate a 2048-sample A-part starting at `start` in `x` by `cfo` Hz.
    fn slice_derotate(&self, x: &[Complex32], start: usize, cfo: f32) -> Vec<Complex32> {
        let mut ap = vec![Complex32::new(0.0, 0.0); N];
        for n in 0..N {
            let ph = -2.0 * std::f32::consts::PI * cfo * (start + n) as f32 / BOOTSTRAP_RATE as f32;
            ap[n] = x[start + n] * Complex32::from_polar(1.0, ph);
        }
        ap
    }

    /// Decode signalling for a frame whose symbol-0 A-part starts at `p0`.
    /// Refines CFO around the coarse grid estimate (the 3 kHz subcarrier spacing
    /// makes the freq-domain shift decode sensitive to sub-kHz CFO).
    pub fn decode_frame(&self, a: &Analysis, p0: usize) -> Option<FrameDecode> {
        if p0 + A_OFFSETS[3] + N > a.x.len() {
            return None;
        }
        let coarse = a.cfo[p0];
        // Fine CFO search (±1.5 kHz, 100 Hz) maximizing symbol-0 decode quality.
        let mut best_cfo = coarse;
        let mut best_q = -1.0f32;
        for step in -15..=15i32 {
            let cfo = coarse + step as f32 * 100.0;
            let ap = self.slice_derotate(&a.x, p0, cfo);
            let (_, q) = self.boot.decode_shift(0, &ap);
            if q > best_q {
                best_q = q;
                best_cfo = cfo;
            }
        }
        let a_parts: Vec<Vec<Complex32>> = A_OFFSETS
            .iter()
            .map(|&off| self.slice_derotate(&a.x, p0 + off, best_cfo))
            .collect();
        let refs: Vec<&[Complex32]> = a_parts.iter().map(|v| v.as_slice()).collect();
        let sig = self.boot.decode_signaling(&refs);
        Some(FrameDecode { p0, cfo_hz: best_cfo, sig })
    }

    /// Sweep a wide CFO grid and report (cfo, max_corr, peak/median) for each.
    /// A real bootstrap shows a sharp peak/median spike at its true CFO; noise
    /// stays flat. Used to find a large uncalibrated VCTCXO offset.
    pub fn sweep_cfo(&self, sig_6912: &[Complex32], cfos: &[f32]) -> Vec<(f32, f32, f32)> {
        let mut rs = RationalResampler::new(8, 9, 16);
        let mut x = rs.process(sig_6912);
        let dc: Complex32 = x.iter().sum::<Complex32>() / x.len().max(1) as f32;
        for s in x.iter_mut() {
            *s -= dc;
        }
        let reference = self.boot.reference_a().to_vec();
        let mut out = Vec::with_capacity(cfos.len());
        for &f in cfos {
            let mut h = vec![Complex32::new(0.0, 0.0); self.nb];
            for (m, &r) in reference.iter().enumerate() {
                let ph = 2.0 * std::f32::consts::PI * f * m as f32 / BOOTSTRAP_RATE as f32;
                h[m] = r * Complex32::from_polar(1.0, ph);
            }
            self.fft.process(&mut h);
            for v in h.iter_mut() {
                *v = v.conj();
            }
            let corr = self.xcorr(&x, &h);
            let mut sorted = corr.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = sorted[sorted.len() / 2].max(1e-12);
            let max = *sorted.last().unwrap();
            out.push((f, max, max / median));
        }
        out
    }

    /// Recover signalling by **non-coherently accumulating** the relative-shift
    /// correlation across every detected frame. The signalling is identical in
    /// every frame, so pooling K frames gains ~√K in SNR — essential at the
    /// modest per-frame SNR of an over-the-air bootstrap. Returns the consensus
    /// signalling, the per-pair peak/mean quality, and the frame count used.
    pub fn decode_accumulated(&self, a: &Analysis) -> Option<(Signaling, [f32; 3], usize)> {
        let mut acc = [vec![0.0f32; N], vec![0.0f32; N], vec![0.0f32; N]];
        let mut used = 0usize;
        for &p0 in &a.peaks {
            if p0 + A_OFFSETS[3] + N > a.x.len() {
                continue;
            }
            let cfo = a.cfo[p0];
            let y: Vec<Vec<Complex32>> = A_OFFSETS
                .iter()
                .enumerate()
                .map(|(i, &off)| self.boot.demap(i, &self.slice_derotate(&a.x, p0 + off, cfo)))
                .collect();
            for pair in 0..3 {
                let m = self.boot.rel_corr_mag2(&y[pair], &y[pair + 1]);
                for k in 0..N {
                    acc[pair][k] += m[k];
                }
            }
            used += 1;
        }
        if used == 0 {
            return None;
        }
        let mut signal = [0u8; 3];
        let mut quality = [0.0f32; 3];
        let mut abs_shift = [0i32; 4];
        for pair in 0..3 {
            let (bin, q) = argmax_quality(&acc[pair]);
            let bin = bin as i32;
            signal[pair] = crate::bootstrap::Bootstrap::shift_to_signal(bin);
            quality[pair] = q;
            // record cumulative absolute shifts (informational): abs[i+1]=abs[i]-rel
            abs_shift[pair + 1] = (abs_shift[pair] - bin).rem_euclid(N as i32);
        }
        Some((Signaling { abs_shift, signal, shift_quality: [0.0; 4] }, quality, used))
    }

    /// **Normalized** cross-correlation (coherence) via overlap-save:
    /// ρ[L] = |Σ x[L+m]·conj(ref[m])| / √(E_window[L] · E_ref). This measures
    /// ZC *shape* match independent of amplitude, so bursts/interference don't
    /// masquerade as detections. ρ ∈ [0,1].
    fn xcorr(&self, x: &[Complex32], href: &[Complex32]) -> Vec<f32> {
        let nb = self.nb;
        let valid = nb - N + 1;
        // Prefix sum of |x|² for O(1) window energy.
        let mut pe = vec![0.0f32; x.len() + 1];
        for i in 0..x.len() {
            pe[i + 1] = pe[i] + x[i].norm_sqr();
        }
        let window_energy = |l: usize| -> f32 {
            let end = (l + N).min(x.len());
            pe[end] - pe[l]
        };
        let ref_energy = self.ref_energy.max(1e-12);
        let mut out = vec![0.0f32; x.len()];
        let mut s = 0usize;
        let mut block = vec![Complex32::new(0.0, 0.0); nb];
        while s < x.len() {
            let take = nb.min(x.len() - s);
            block[..take].copy_from_slice(&x[s..s + take]);
            for b in block.iter_mut().skip(take) {
                *b = Complex32::new(0.0, 0.0);
            }
            self.fft.process(&mut block);
            for (b, h) in block.iter_mut().zip(href.iter()) {
                *b *= *h;
            }
            self.ifft.process(&mut block);
            let nkeep = valid.min(x.len() - s);
            for n in 0..nkeep {
                // rustfft IFFT is unnormalized; |corr| = block[n].norm()/nb.
                let corr = block[n].norm() / nb as f32;
                let we = window_energy(s + n);
                out[s + n] = if we > 0.0 { corr / (we * ref_energy).sqrt() } else { 0.0 };
            }
            s += valid;
        }
        out
    }
}

/// Index of the maximum and its peak/mean ratio.
fn argmax_quality(v: &[f32]) -> (usize, f32) {
    let mut peak = 0.0f32;
    let mut idx = 0usize;
    let mut sum = 0.0f32;
    for (i, &x) in v.iter().enumerate() {
        sum += x;
        if x > peak {
            peak = x;
            idx = i;
        }
    }
    let mean = sum / v.len() as f32;
    (idx, if mean > 0.0 { peak / mean } else { 0.0 })
}
