//! High-level frame decode: from a 6.912 Msps complex buffer to per-frame
//! L1-Basic / L1-Detail plus acquisition metadata. Shared by the `preamble`,
//! `scan`, and `time-track` tools.
//!
//! Pipeline per frame (all in the native 6.912 Msps domain — no resample):
//! bootstrap acquisition by cyclic-prefix autocorrelation
//! ([`Detector::acquire_6912`]) → locate the first preamble OFDM symbol by
//! guard-interval correlation → CFO-correct → 32K/GI-1024 OFDM demod →
//! FEC-decode L1-Basic then L1-Detail (which carries the BPS time).

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs::File;
use std::io::Read;
use std::sync::Arc;

use num_complex::Complex32;

use crate::detector::{Detector, NativeFrame};
use crate::l1::{basic_cell_count, decode_l1basic, decode_l1detail, Fec, L1Basic, L1Detail};
use crate::ofdm::{OfdmConfig, PreambleOfdm};
use crate::SYSTEM_RATE;

/// Minimum NORMALIZED GI correlation (|P|/energy, gain-independent) to attempt
/// the FEC decode. Just above the noise floor (~0.10); real preamble symbols
/// measure 0.17–0.95 and even the low end decodes (the equalizer recovers the
/// multipath-lowered CP correlation).
const GI_MIN: f32 = 0.12;

/// The preamble configuration a bootstrap's `preamble_structure` encodes
/// (A/321 table, from gr-atsc3 `bootstrap_cc_impl.cc`).
pub struct PreambleMode {
    /// Raw `preamble_structure` byte.
    pub ps: u8,
    /// Preamble FFT size: 8192 / 16384 / 32768.
    pub fft: u32,
    /// Guard-interval length in samples.
    pub gi: u32,
    /// L1-Basic FEC mode, 1..=5.
    pub fec_mode: u8,
    /// True for any 8K / 16K / 32K mode with FEC mode 1, which is the only
    /// L1 FEC mode this decoder implements.
    pub supported: bool,
}

impl PreambleMode {
    pub fn label(&self) -> String {
        format!("{}K FFT, GI {}, L1 FEC mode {}", self.fft / 1024, self.gi, self.fec_mode)
    }
}

/// Decode a bootstrap `preamble_structure` index into the preamble FFT/GI/FEC it
/// selects, or `None` if out of range (≥160). Block layout: 8K = 0..=34 (7 GIs),
/// 16K = 35..=89 (11 GIs), 32K = 90.. (12 GIs); within a block,
/// `+1` per FEC mode (1..5) and `+5` per guard interval.
pub fn preamble_mode(ps: u8) -> Option<PreambleMode> {
    const GI8: [u32; 7] = [192, 384, 512, 768, 1024, 1536, 2048];
    const GI16: [u32; 11] = [192, 384, 512, 768, 1024, 1536, 2048, 2432, 3072, 3648, 4096];
    const GI32: [u32; 12] = [192, 384, 512, 768, 1024, 1536, 2048, 2432, 3072, 3648, 4096, 4864];
    let (fft, start, gis): (u32, u8, &[u32]) = match ps {
        0..=34 => (8192, 0, &GI8),
        35..=89 => (16384, 35, &GI16),
        90..=159 => (32768, 90, &GI32),
        _ => return None,
    };
    let off = (ps - start) as usize;
    let gi = *gis.get(off / 5)?;
    let fec_mode = (off % 5) as u8 + 1;
    Some(PreambleMode { ps, fft, gi, fec_mode, supported: fec_mode <= 3 })
}

/// One decoded frame: acquisition metadata + the recovered L1 structures.
pub struct DecodedFrame {
    /// Symbol-0 A-part start in the 6.912 Msps stream.
    pub p0_6912: usize,
    /// Bootstrap CP-autocorrelation metric (acquisition lock quality).
    pub acq: f32,
    /// Preamble guard-interval lock (normalized, 0..1).
    pub gi: f32,
    /// Carrier frequency offset used for the decode (Hz).
    pub cfo: f32,
    pub l1b: Option<L1Basic>,
    pub detail: Option<L1Detail>,
}

impl DecodedFrame {
    /// True when both L1-Basic and L1-Detail passed their CRCs (full decode).
    pub fn ok(&self) -> bool {
        self.l1b.is_some() && self.detail.is_some()
    }
}

/// Reusable decoder: owns the detector, per-mode OFDM demodulators (one per
/// unique FFT/GI pair, shared across the 5 FEC modes within a GI block), and
/// the FEC engine.  All state is stateless across frames — build once, reuse.
pub struct Decoder {
    det: Detector,
    /// Indexed by `preamble_structure` (0..160); `None` for out-of-range values.
    modes: Vec<Option<Arc<PreambleOfdm>>>,
    fec: Fec,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        let fec = Fec::new();
        let mut gi_cache: HashMap<(u32, u32), Arc<PreambleOfdm>> = HashMap::new();
        let mut modes: Vec<Option<Arc<PreambleOfdm>>> = vec![None; 160];
        for ps in 0u8..160 {
            if let Some(cfg) = OfdmConfig::for_preamble_structure(ps) {
                let key = (cfg.fft as u32, cfg.gi as u32);
                let ofdm = gi_cache
                    .entry(key)
                    .or_insert_with(move || Arc::new(PreambleOfdm::new(cfg)))
                    .clone();
                modes[ps as usize] = Some(ofdm);
            }
        }
        Decoder { det: Detector::new(vec![]), modes, fec }
    }

    /// Acquire every bootstrap frame in `sig` (6.912 Msps) and decode each one
    /// using the OFDM configuration for `ps` (`preamble_structure` byte).
    /// `max_peaks` caps the strongest candidates by CP-lock metric; pass
    /// `usize::MAX` for no cap.
    pub fn decode_all(&self, sig: &[Complex32], max_peaks: usize, ps: u8) -> Vec<DecodedFrame> {
        let mut frames = self.det.acquire_6912(sig);
        if frames.len() > max_peaks {
            frames.sort_by(|a, b| b.metric.partial_cmp(&a.metric).unwrap());
            frames.truncate(max_peaks);
        }
        frames.sort_by_key(|f| f.p0_6912);
        frames.iter().map(|nf| self.decode_one(sig, nf, ps)).collect()
    }

    /// Acquire bootstrap frames (no decode) — a fast presence check, and the
    /// candidate list for decoding the *same* buffer.
    pub fn acquire(&self, sig: &[Complex32]) -> Vec<NativeFrame> {
        self.det.acquire_6912(sig)
    }

    /// Decode the bootstrap signaling — specifically the `preamble_structure`
    /// (which preamble FFT/GI/FEC the station uses) — by accumulating the ZC
    /// cyclic-shift correlation across all frames in the buffer. Returns the
    /// decoded [`PreambleMode`], or `None` if the signaling didn't validate
    /// (BSR≠2 / weak). Uses the 6.144 Msps ZC path (resamples), so call it only
    /// when a bootstrap is already known present.
    pub fn signaling(&self, sig: &[Complex32]) -> Option<PreambleMode> {
        let a = self.det.process(sig);
        let (s, q, _used) = self.det.decode_accumulated(&a)?;
        let qmin = q.iter().cloned().fold(f32::INFINITY, f32::min);
        // BSR coefficient is the known constant 2; require a real shift peak.
        if s.signal[1] != 2 || qmin < 15.0 {
            return None;
        }
        preamble_mode(s.signal[2])
    }

    /// Decode the given acquired candidates strongest-first and return the FIRST
    /// that fully decodes (L1-Basic+L1-Detail), or `None`. Stops at the first
    /// success instead of grinding every failing candidate — for scanning, where
    /// you only need to confirm/read one frame from the buffer you detected in.
    pub fn first_ok(&self, sig: &[Complex32], frames: &mut [NativeFrame], max_peaks: usize, ps: u8) -> Option<DecodedFrame> {
        frames.sort_by(|a, b| b.metric.partial_cmp(&a.metric).unwrap());
        frames.iter().take(max_peaks).map(|nf| self.decode_one(sig, nf, ps)).find(DecodedFrame::ok)
    }

    /// Decode one frame's preamble given its native-domain acquisition and the
    /// `preamble_structure` byte `ps` that identifies the OFDM mode.
    pub fn decode_one(&self, sig: &[Complex32], nf: &NativeFrame, ps: u8) -> DecodedFrame {
        let p0_6912 = nf.p0_6912;
        let mut f = DecodedFrame { p0_6912, acq: nf.metric, gi: 0.0, cfo: 0.0, l1b: None, detail: None };

        let Some(ofdm) = self.modes.get(ps as usize).and_then(Option::as_ref) else {
            return f;
        };
        let fft = ofdm.config().fft;
        let gi  = ofdm.config().gi;

        // Only FEC modes 1-3 (QPSK) are implemented; modes 4-5 (16/64QAM) bail early.
        let fec_mode = preamble_mode(ps).map_or(1, |m| m.fec_mode);
        if fec_mode > 3 {
            return f;
        }

        // Locate the first preamble OFDM symbol. The 4-symbol bootstrap is a
        // fixed ~13.8k samples at 6.912M, so the preamble start is at a fixed
        // offset from p0 — a tight window suffices regardless of FFT size.
        let win_lo = p0_6912 + 11_000;
        let win_hi = (p0_6912 + 16_000).min(sig.len().saturating_sub(fft + gi + 1));
        if win_hi <= win_lo {
            return f;
        }
        let (mut best_s, mut best_abs) = (win_lo, 0.0f32);
        for s in win_lo..win_hi {
            let m = gi_corr(sig, s, fft, gi).0.norm();
            if m > best_abs {
                best_abs = m;
                best_s = s;
            }
        }
        let (p_at, r_at) = gi_corr(sig, best_s, fft, gi);
        let gi_norm = p_at.norm() / r_at.max(1e-12);
        f.gi = gi_norm;

        // Fine CFO from the GI-correlation phase atop the coarse (CP-phase) CFO.
        let coarse = nf.cfo_hz;
        let dr = derotate(sig, best_s, fft + gi, coarse);
        let resid = -gi_corr(&dr, 0, fft, gi).0.arg() * SYSTEM_RATE as f32 / (2.0 * PI * fft as f32);
        let cfo = coarse + resid;
        f.cfo = cfo;

        eprintln!("[dbg] ps={ps} fft={fft} gi={gi} gi_norm={gi_norm:.4} cfo={cfo:.1} best_s={best_s}");
        if gi_norm < GI_MIN {
            eprintln!("[dbg] FAIL: gi_norm {gi_norm:.4} < GI_MIN {GI_MIN}");
            return f;
        }

        // Timing/CFO scan. The GI residual narrows the error to ±SYSTEM_RATE/(2·FFT)
        // Hz; one ±step grid bridges any remaining quantization gap.
        let step = SYSTEM_RATE as f32 / (2.0 * fft as f32);
        let dcfos = [0.0f32, -step, step];
        'scan: for dt in [0i64] {
            let s = (best_s as i64 + dt) as usize;
            if s + fft + gi >= sig.len() {
                continue;
            }
            for &dcfo in &dcfos {
                let sym = derotate(sig, s, fft + gi, cfo + dcfo);
                let mut cells = ofdm.demodulate(&sym);
                eprintln!("[dbg]   dcfo={dcfo:.1} cells={} basic_needed={}", cells.len(), basic_cell_count(fec_mode));
                if let Some(l1) = decode_l1basic(&self.fec, &cells, fec_mode) {
                    // L1B fields that control subsequent preamble geometry:
                    // preamble_num_symbols is zero-based (0 ⇒ 1 OFDM symbol);
                    // preamble_reduced_carriers is Cred for symbols 1..N;
                    // papr_reduction: 0=off, 1=TR, 2=ACE, 3=both.
                    let n_preamble = l1.preamble_num_symbols as usize + 1;
                    let cred = l1.preamble_reduced_carriers;
                    let papr_tr = l1.papr_reduction == 1 || l1.papr_reduction == 3;
                    eprintln!(
                        "[dbg]   L1B DECODE OK: detail_cells={} size_bytes={} fec_type={} \
                         n_preamble={} cred={} papr={} time_flag={}",
                        l1.l1_detail_total_cells,
                        l1.l1_detail_size_bytes,
                        l1.l1_detail_fec_type,
                        n_preamble,
                        cred,
                        l1.papr_reduction,
                        l1.time_info_flag,
                    );
                    let nb = basic_cell_count(fec_mode);
                    let total_needed = nb + l1.l1_detail_total_cells as usize;
                    // L1-Detail may overflow the first preamble OFDM symbol (common
                    // with 8K FFT). Fetch additional consecutive preamble symbols
                    // with Cred/PAPR geometry from L1B (first is always Cred=4).
                    let mut sym_n = 1usize;
                    while cells.len() < total_needed && sym_n < n_preamble.max(2).min(8) {
                        let sn = s + sym_n * (fft + gi);
                        if sn + fft + gi > sig.len() {
                            break;
                        }
                        let extra = derotate(sig, sn, fft + gi, cfo + dcfo);
                        let more = if cred == 4 && !papr_tr {
                            // Same active set as first preamble — cached H works.
                            ofdm.demodulate_symbol(&extra, sym_n)
                        } else {
                            ofdm.demodulate_subsequent(&extra, sym_n, cred, papr_tr)
                        };
                        eprintln!(
                            "[dbg]   sym{} cells={} (cred={} papr_tr={})",
                            sym_n,
                            more.len(),
                            cred,
                            papr_tr
                        );
                        cells.extend_from_slice(&more);
                        sym_n += 1;
                    }
                    eprintln!(
                        "[dbg]   multi-sym cells={} need={} syms={}",
                        cells.len(),
                        total_needed,
                        sym_n
                    );
                    if cells.len() >= total_needed {
                        // A/322 / gr-atsc3 framemapper: L1-Detail is block-
                        // interleaved across preamble symbols before the flat
                        // cell stream is packed onto OFDM symbols. Undo that
                        // before FEC (L1-Basic is NOT interleaved).
                        let nd = l1.l1_detail_total_cells as usize;
                        let l1d = deinterleave_l1_detail(&cells[nb..nb + nd], n_preamble);
                        // Soft quality: mean |cell| on L1B vs L1D (same symbol).
                        let mean_abs = |s: &[num_complex::Complex32]| {
                            if s.is_empty() {
                                0.0
                            } else {
                                s.iter().map(|c| c.re.abs() + c.im.abs()).sum::<f32>()
                                    / (2 * s.len()) as f32
                            }
                        };
                        eprintln!(
                            "[dbg]   cell_amp l1b={:.3} l1d={:.3} (n_preamble={})",
                            mean_abs(&cells[..nb]),
                            mean_abs(&l1d),
                            n_preamble
                        );
                        f.detail = decode_l1detail(&self.fec, &l1d, &l1);
                    } else {
                        eprintln!(
                            "[dbg]   L1D short cells: have {} need {}",
                            cells.len(),
                            total_needed
                        );
                    }
                    f.l1b = Some(l1);
                    break 'scan;
                }
            }
        }
        f
    }
}

/// Undo the L1-Detail cell interleave across `n_preamble` preamble symbols.
///
/// gr-atsc3 `framemapper` (A/322) writes L1-Detail as:
/// ```text
/// rows = n_cells / n_preamble
/// for i in 0..n_preamble:          # column
///   for j in 0..rows:              # row
///     stream.push(fec[j * n_preamble + i])
/// stream.extend(fec[rows * n_preamble..])  # remainder, natural order
/// ```
/// After OFDM demod the L1D slice of the concatenated preamble cell stream is
/// still in this order; reverse it before LDPC.
fn deinterleave_l1_detail(interleaved: &[Complex32], n_preamble: usize) -> Vec<Complex32> {
    let n = interleaved.len();
    if n_preamble <= 1 || n == 0 {
        return interleaved.to_vec();
    }
    let rows = n / n_preamble;
    let mut out = vec![Complex32::new(0.0, 0.0); n];
    let mut s = 0usize;
    for i in 0..n_preamble {
        for j in 0..rows {
            out[j * n_preamble + i] = interleaved[s];
            s += 1;
        }
    }
    for k in rows * n_preamble..n {
        out[k] = interleaved[k];
    }
    out
}

/// Load an interleaved little-endian SC16 (I,Q,I,Q…, Q11 scale 2048=1.0) file,
/// taking at most `secs` seconds at the 6.912 Msps system rate.
pub fn load_sc16(path: &str, secs: f64) -> Result<Vec<Complex32>, Box<dyn std::error::Error>> {
    let mut raw = Vec::new();
    File::open(path)?.read_to_end(&mut raw)?;
    let take = (raw.len() / 4).min((secs * SYSTEM_RATE as f64) as usize);
    let mut sig = Vec::with_capacity(take);
    for i in 0..take {
        let lo = i * 4;
        let qi = i16::from_le_bytes([raw[lo], raw[lo + 1]]);
        let qq = i16::from_le_bytes([raw[lo + 2], raw[lo + 3]]);
        sig.push(Complex32::new(qi as f32 / 2048.0, qq as f32 / 2048.0));
    }
    Ok(sig)
}

/// Derotate `x[start..start+len]` by `cfo` Hz at the 6.912 Msps stream rate.
fn derotate(x: &[Complex32], start: usize, len: usize, cfo: f32) -> Vec<Complex32> {
    let w = -2.0 * PI * cfo / SYSTEM_RATE as f32;
    (0..len)
        .map(|n| x[start + n] * Complex32::from_polar(1.0, w * (start + n) as f32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{deinterleave_l1_detail, preamble_mode};
    use num_complex::Complex32;

    #[test]
    fn l1d_block_deinterleave_p2() {
        // FEC order 0..7 → TX stream with P=2: 0,2,4,6, 1,3,5,7
        let fec: Vec<Complex32> = (0..8).map(|i| Complex32::new(i as f32, 0.0)).collect();
        let mut tx = Vec::new();
        let rows = 4;
        for i in 0..2 {
            for j in 0..rows {
                tx.push(fec[j * 2 + i]);
            }
        }
        let rx = deinterleave_l1_detail(&tx, 2);
        for (i, c) in rx.iter().enumerate() {
            assert_eq!(c.re, i as f32, "cell {i}");
        }
    }

    #[test]
    fn preamble_structure_mapping() {
        let m = preamble_mode(110).unwrap();
        assert_eq!((m.ps, m.fft, m.gi, m.fec_mode), (110, 32768, 1024, 1));
        assert!(m.supported);
        // block starts / FFT-size ranges.
        assert_eq!(preamble_mode(0).unwrap().fft, 8192); // 8K, GI-192, mode 1
        assert_eq!(preamble_mode(34).unwrap().fft, 8192); // last 8K
        assert_eq!(preamble_mode(35).unwrap().fft, 16384); // first 16K
        assert_eq!(preamble_mode(89).unwrap().fft, 16384); // last 16K
        assert_eq!(preamble_mode(90).unwrap().fft, 32768); // first 32K
        // FEC mode + GI decode within a block.
        let m = preamble_mode(4).unwrap(); // 8K, GI-192, mode 5
        assert_eq!((m.fft, m.gi, m.fec_mode, m.supported), (8192, 192, 5, false));
        assert!(preamble_mode(160).is_none()); // out of range
        // FEC modes 1-3 (QPSK) supported; modes 4-5 (16/64QAM) unsupported.
        assert!(preamble_mode(0).unwrap().supported);   // 8K/GI-192/mode-1
        assert!(preamble_mode(1).unwrap().supported);   // 8K/GI-192/mode-2
        assert!(preamble_mode(2).unwrap().supported);   // 8K/GI-192/mode-3
        assert!(!preamble_mode(3).unwrap().supported);  // 8K/GI-192/mode-4
        assert!(!preamble_mode(4).unwrap().supported);  // 8K/GI-192/mode-5
        assert!(preamble_mode(35).unwrap().supported);  // 16K/GI-192/mode-1
        assert!(preamble_mode(36).unwrap().supported);  // 16K/GI-192/mode-2
        assert!(preamble_mode(37).unwrap().supported);  // 16K/GI-192/mode-3
        assert!(!preamble_mode(38).unwrap().supported); // 16K/GI-192/mode-4
        assert!(preamble_mode(95).unwrap().supported);  // 32K/GI-384/mode-1
        assert!(preamble_mode(96).unwrap().supported);  // 32K/GI-384/mode-2
        assert!(!preamble_mode(98).unwrap().supported); // 32K/GI-384/mode-4
    }
}

/// Guard-interval (cyclic-prefix) correlation at lag `fft` over `gi` samples.
/// Returns the raw correlation `P` (|P| peaks at a symbol start; arg(P) gives the
/// residual CFO) and the window energy `R`. Use |P| to locate the symbol and the
/// normalized |P|/R to judge lock quality.
fn gi_corr(x: &[Complex32], s: usize, fft: usize, gi: usize) -> (Complex32, f32) {
    let mut p = Complex32::new(0.0, 0.0);
    let mut e = 0.0f32;
    for k in 0..gi {
        let (a, b) = (x[s + k], x[s + fft + k]);
        p += a * b.conj();
        e += a.norm_sqr() + b.norm_sqr();
    }
    (p, 0.5 * e)
}
