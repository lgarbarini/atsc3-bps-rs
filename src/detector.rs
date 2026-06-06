//! Bootstrap presence detection + framing on a 6.912 Msps complex buffer.
//! Shared by the offline `bootstrap` decoder and the live `scan` tool.

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::sync::Arc;

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::bootstrap::{Bootstrap, Signaling};
use crate::resample::RationalResampler;
use crate::{BOOTSTRAP_FFT, BOOTSTRAP_RATE, C_SIZE, SYSTEM_RATE};

const N: usize = BOOTSTRAP_FFT;
/// A-part start offsets (@6.144) of the 4 symbols, relative to the symbol-0 peak.
/// (These also equal the cyclic-prefix offsets of the 4 symbols relative to
/// symbol-0's CP, since p0 - CP_start = C_SIZE is constant — see `process`.)
pub const A_OFFSETS: [usize; 4] = [0, 3576, 6648, 9720];

pub struct Detector {
    boot: Bootstrap,
    nb: usize,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    /// Σ|ref_time|², for normalized (amplitude-independent) correlation
    /// (used by the `sweep_cfo` diagnostic; the main detector is autocorrelation).
    ref_energy: f32,
}

/// A decoded bootstrap frame.
pub struct FrameDecode {
    pub p0: usize,
    pub cfo_hz: f32,
    pub sig: Signaling,
}

/// A bootstrap frame acquired directly in the native 6.912 Msps stream (no
/// resample) — for the preamble/timing decoder, which works in that domain.
pub struct NativeFrame {
    /// Symbol-0 A-part start in the 6.912 Msps stream.
    pub p0_6912: usize,
    /// Coarse CFO (Hz) from the CP-correlation phase.
    pub cfo_hz: f32,
    /// CP-autocorrelation metric at the plateau (lock quality, 0..1).
    pub metric: f32,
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
    /// `_cfos` is retained for API compatibility (callers historically passed a
    /// CFO search grid); the autocorrelation detector recovers CFO from the
    /// correlation phase and no longer needs a grid.
    pub fn new(_cfos: Vec<f32>) -> Self {
        let boot = Bootstrap::new();
        let nb = 8192usize;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(nb);
        let ifft = planner.plan_fft_inverse(nb);
        let reference = boot.reference_a().to_vec();
        let ref_energy: f32 = reference.iter().map(|c| c.norm_sqr()).sum();
        Detector { boot, nb, fft, ifft, ref_energy }
    }

    pub fn bootstrap(&self) -> &Bootstrap {
        &self.boot
    }

    /// Resample `sig` (6.912 → 6.144) and acquire bootstrap frames by **cyclic-
    /// prefix autocorrelation** (delay-and-correlate), the way real ATSC 3.0
    /// receivers do it.
    ///
    /// Every bootstrap symbol carries a plain 520-sample cyclic prefix `C` that
    /// is an exact copy of the body tail 2048 samples later (A/321; the TX places
    /// `bootstrap_time`'s last `C_SIZE` samples before the body). So a delay-2048
    /// correlation over an `L`-sample window lights up at every symbol's CP. This
    /// is fundamentally better than a ZC matched filter for *acquisition*:
    ///   * CFO-blind — the carrier offset cancels in the self-correlation and is
    ///     recovered from the correlation *phase*, so there is no CFO grid to
    ///     search (and nothing to fall outside of);
    ///   * one broad *plateau* per symbol instead of a sharp peak per multipath
    ///     echo — multipath broadens the plateau rather than spawning hundreds of
    ///     echo/sidelobe false alarms (the old failure mode);
    ///   * robust well below 0 dB SNR (the CP integrates ~500 samples).
    ///
    /// Symbol 0 is identified by the unique symbol0→symbol1 CP spacing
    /// (`A_OFFSETS[1]` = 3576; every other spacing is 3072). `p0` (the symbol-0
    /// A-part start the rest of the pipeline expects) = CP start + `C_SIZE`. The
    /// fine ZC matched filter / signaling decode then runs per frame in
    /// `decode_frame`; a constant CP-timing bias cancels there (relative shifts)
    /// and is absorbed by the preamble GI search, so no fine-timing pass here.
    pub fn process(&self, sig_6912: &[Complex32]) -> Analysis {
        let mut rs = RationalResampler::new(8, 9, 16);
        let mut x = rs.process(sig_6912);
        let dc: Complex32 = x.iter().sum::<Complex32>() / x.len().max(1) as f32;
        for s in x.iter_mut() {
            *s -= dc;
        }

        // delay-2048 CP autocorrelation. L < C_SIZE (520) leaves headroom for
        // channel delay spread / timing so the plateau stays clean under multipath.
        let d = N;
        let l = 480usize;
        let (corr, parg) = autocorr(&x, d, l);

        // max + median for the peak/median diagnostic — WITHOUT a full
        // O(N·logN) sort of the whole metric (~27M elements). max is a linear
        // scan; median is quickselect (`select_nth_unstable`, O(N) average).
        let max = corr.iter().cloned().fold(0.0f32, f32::max);
        let median = if corr.is_empty() {
            0.0
        } else {
            let mut scratch = corr.clone();
            let mid = scratch.len() / 2;
            scratch.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
            scratch[mid]
        };
        let peak_over_median = max / median.max(1e-9);

        // Per-sample coarse CFO from the CP-correlation phase: P[s] ≈ |·|·e^{jωd}
        // with ω = 2π·f_cfo/rate, so f_cfo = arg(P)·rate/(2π·d). Unambiguous to
        // ±rate/(2d) ≈ ±1.5 kHz (LibreSDR sits ~+0.5 kHz); decode_frame refines.
        let mut best_cfo = vec![0.0f32; x.len()];
        let k = BOOTSTRAP_RATE as f32 / (2.0 * PI * d as f32);
        for (s, &ph) in parg.iter().enumerate() {
            best_cfo[s] = ph * k;
        }

        // Find symbol-0 CPs (guard 1500 < 3072 symbol spacing; symbol0→symbol1
        // spacing A_OFFSETS[1]=3576 is unique). p0 = CP start + C_SIZE; the
        // CP-phase CFO is valid at the plateau, so copy it to a.cfo[p0].
        let mut peaks = Vec::new();
        for (c, cfo, _m) in find_frames(&corr, &parg, d, l, A_OFFSETS[1], 1500, 48, BOOTSTRAP_RATE as f32, 0.25) {
            let p0 = c + C_SIZE;
            if p0 + A_OFFSETS[3] + N <= x.len() {
                best_cfo[p0] = cfo;
                peaks.push(p0);
            }
        }

        Analysis { x, corr, cfo: best_cfo, max, median, peak_over_median, peaks }
    }

    /// Acquire bootstrap frames **directly in the native 6.912 Msps stream**,
    /// skipping the 8/9 resample entirely (the resample dominated `process`).
    ///
    /// The cyclic-prefix relationship is a property of the analog waveform:
    /// `w(t) = w(t + 2048/6.144MHz)`. Since `2048·9/8 = 2304` is an *integer* at
    /// 6.912 Msps, the same delay-and-correlate works on the native samples with
    /// `d = 2304`, window `l = 540` (< the native CP length 585.9 = 520·9/8). All
    /// other constants scale by 9/8: symbol0→symbol1 spacing `3576·9/8 = 4023`,
    /// guard `1687`, `C_SIZE·9/8 = 585`. CFO falls out of the phase exactly as in
    /// `process`. Used by the preamble decoder, which never needs the 6.144 ZC
    /// signaling, so it can run without any resample.
    pub fn acquire_6912(&self, sig: &[Complex32]) -> Vec<NativeFrame> {
        let d = 2304usize; // 2048 · 9/8 — CP→body delay in the native stream
        let l = 540usize; // 480 · 9/8 window (< native CP 585.9)
        let (corr, parg) = autocorr(sig, d, l);
        let c_native = 585usize; // C_SIZE · 9/8
        let mut out = Vec::new();
        // Native default floor 0.18 (< the 6.144 path's 0.25): the native stream
        // skips the resample's ~3.07 MHz low-pass, so out-of-band noise lowers the
        // CP metric slightly — compensate with a lower floor.
        for (c, cfo, m) in find_frames(&corr, &parg, d, l, 4023, 1687, 54, SYSTEM_RATE as f32, 0.18) {
            let p0 = c + c_native;
            if p0 + 11_000 < sig.len() {
                out.push(NativeFrame { p0_6912: p0, cfo_hz: cfo, metric: m });
            }
        }
        out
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

/// Sliding delay-and-correlate (Schmidl & Cox style). Returns `(metric, phase)`:
/// `metric[s] = |P[s]| / E[s]` in [0,1] and `phase[s] = arg(P[s])`, where
/// `P[s] = Σ_{n<l} conj(x[s+n])·x[s+n+d]` and `E[s] = ½ Σ_{n<l} (|x[s+n]|² +
/// |x[s+n+d]|²)`. Both running sums are updated incrementally → O(N) total.
fn autocorr(x: &[Complex32], d: usize, l: usize) -> (Vec<f32>, Vec<f32>) {
    let n = x.len();
    let mut metric = vec![0.0f32; n];
    let mut phase = vec![0.0f32; n];
    if n < d + l {
        return (metric, phase);
    }
    let last = n - d - l; // last valid window start
    let mut p = Complex32::new(0.0, 0.0);
    let mut e = 0.0f32;
    for nn in 0..l {
        p += x[nn].conj() * x[nn + d];
        e += x[nn].norm_sqr() + x[nn + d].norm_sqr();
    }
    for s in 0..=last {
        let energy = 0.5 * e;
        metric[s] = if energy > 1e-12 { p.norm() / energy } else { 0.0 };
        phase[s] = p.arg();
        if s < last {
            p -= x[s].conj() * x[s + d];
            p += x[s + l].conj() * x[s + l + d];
            e -= x[s].norm_sqr() + x[s + d].norm_sqr();
            e += x[s + l].norm_sqr() + x[s + l + d].norm_sqr();
        }
    }
    (metric, phase)
}

/// Pick CP plateaus from a delay-correlation metric and keep those that are a
/// symbol-0 cyclic prefix — identified by a partner plateau `spacing` samples
/// later (`±tol`), the unique symbol0→symbol1 spacing. `guard` is the local-max
/// suppression radius (< symbol spacing). `rate` maps the correlation phase to
/// CFO Hz. Returns `(cp_start, cfo_hz, metric)` per detected symbol 0. Shared by
/// the 6.144 (`process`) and native-6.912 (`acquire_6912`) detectors.
#[allow(clippy::too_many_arguments)]
fn find_frames(
    corr: &[f32],
    parg: &[f32],
    d: usize,
    l: usize,
    spacing: usize,
    guard: usize,
    tol: i64,
    rate: f32,
    thm_default: f32,
) -> Vec<(usize, f32, f32)> {
    // Absolute CP-correlation floor (noise ≈ 1/√L; a real CP is far above it
    // even below 0 dB). `DET_THM` overrides for tuning.
    let thm: f32 = std::env::var("DET_THM").ok().and_then(|s| s.parse().ok()).unwrap_or(thm_default);
    // Precompute the ±guard sliding-window maximum once (O(N) monotonic deque) so
    // the per-sample local-max test is O(1). The naive per-sample window fold is
    // O(N·guard) and blows up on noisy captures where many samples cross `thm`.
    let wmax = windowed_max(corr, guard);
    let mut plateaus = Vec::new();
    let end = corr.len().saturating_sub(d + l);
    let mut i = 0usize;
    while i < end {
        if corr[i] > thm && corr[i] >= wmax[i] {
            plateaus.push(i);
            i += guard;
            continue;
        }
        i += 1;
    }
    let cfo_k = rate / (2.0 * PI * d as f32);
    let mut out = Vec::new();
    for (idx, &c) in plateaus.iter().enumerate() {
        let want = c as i64 + spacing as i64;
        let partner = plateaus[idx + 1..]
            .iter()
            .take_while(|&&q| (q as i64) <= want + tol)
            .any(|&q| ((q as i64) - want).abs() <= tol);
        if partner {
            out.push((c, parg[c] * cfo_k, corr[c]));
        }
    }
    out
}

/// Sliding-window maximum: `out[i] = max(v[i-radius ..= i+radius])` (clamped to
/// the ends), computed in O(N) with a monotonic deque of indices.
fn windowed_max(v: &[f32], radius: usize) -> Vec<f32> {
    let n = v.len();
    let mut out = vec![0.0f32; n];
    let mut dq: VecDeque<usize> = VecDeque::new();
    let mut next = 0usize; // next index not yet pushed
    for i in 0..n {
        let hi = (i + radius).min(n - 1);
        while next <= hi {
            while dq.back().is_some_and(|&b| v[b] <= v[next]) {
                dq.pop_back();
            }
            dq.push_back(next);
            next += 1;
        }
        let lo = i.saturating_sub(radius);
        while *dq.front().unwrap() < lo {
            dq.pop_front();
        }
        out[i] = v[*dq.front().unwrap()];
    }
    out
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
