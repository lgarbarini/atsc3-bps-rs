//! High-level frame decode: from a 6.912 Msps complex buffer to per-frame
//! L1-Basic / L1-Detail plus acquisition metadata. Shared by the `preamble`,
//! `scan`, and `time-track` tools.
//!
//! Pipeline per frame (all in the native 6.912 Msps domain — no resample):
//! bootstrap acquisition by cyclic-prefix autocorrelation
//! ([`Detector::acquire_6912`]) → locate the first preamble OFDM symbol by
//! guard-interval correlation → CFO-correct → 32K/GI-1024 OFDM demod →
//! FEC-decode L1-Basic then L1-Detail (which carries the BPS time).

use std::f32::consts::PI;
use std::fs::File;
use std::io::Read;

use num_complex::Complex32;

use crate::detector::{Detector, NativeFrame};
use crate::l1::{decode_l1basic, decode_l1detail, encode_l1basic, Fec, L1Basic, L1Detail};
use crate::ofdm::{OfdmConfig, PreambleOfdm};
use crate::SYSTEM_RATE;

/// 32K / GI-1024 preamble (preamble_structure 110, this station's mode).
const FFT: usize = 32768;
const GI: usize = 1024;
/// Minimum NORMALIZED GI correlation (|P|/energy, gain-independent) to attempt
/// the FEC decode. Just above the noise floor (~0.10); real preamble symbols
/// measure 0.17–0.95 and even the low end decodes (the equalizer recovers the
/// multipath-lowered CP correlation).
const GI_MIN: f32 = 0.12;

/// The preamble configuration a bootstrap's `preamble_structure` encodes
/// (A/321 table, from gr-atsc3 `bootstrap_cc_impl.cc`).
pub struct PreambleMode {
    /// Preamble FFT size: 8192 / 16384 / 32768.
    pub fft: u32,
    /// Guard-interval length in samples.
    pub gi: u32,
    /// L1-Basic FEC mode, 1..=5.
    pub fec_mode: u8,
    /// True only for the mode this decoder actually demodulates: 32K / GI-1024 /
    /// FEC mode 1 (preamble_structure 110).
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
    Some(PreambleMode { fft, gi, fec_mode: (off % 5) as u8 + 1, supported: ps == 110 })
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

/// Reusable decoder: owns the detector, the 32K OFDM demodulator, and the FEC
/// engine (all stateless across frames, so build once and reuse).
pub struct Decoder {
    det: Detector,
    ofdm: PreambleOfdm,
    fec: Fec,
    nbasic: usize,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        let fec = Fec::new();
        let nbasic = encode_l1basic(&fec, &L1Basic::default()).len();
        Decoder {
            det: Detector::new(vec![]),
            ofdm: PreambleOfdm::new(OfdmConfig::p32k_gi1024()),
            fec,
            nbasic,
        }
    }

    /// Acquire every bootstrap frame in `sig` (6.912 Msps) and decode each one,
    /// in increasing sample order. `max_peaks` caps the strongest candidates by
    /// CP-lock metric (bounds per-frame cost on noisy captures); pass
    /// `usize::MAX` for no cap.
    pub fn decode_all(&self, sig: &[Complex32], max_peaks: usize) -> Vec<DecodedFrame> {
        let mut frames = self.det.acquire_6912(sig);
        if frames.len() > max_peaks {
            frames.sort_by(|a, b| b.metric.partial_cmp(&a.metric).unwrap());
            frames.truncate(max_peaks);
        }
        frames.sort_by_key(|f| f.p0_6912);
        frames.iter().map(|nf| self.decode_one(sig, nf)).collect()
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
    pub fn first_ok(&self, sig: &[Complex32], frames: &mut [NativeFrame], max_peaks: usize) -> Option<DecodedFrame> {
        frames.sort_by(|a, b| b.metric.partial_cmp(&a.metric).unwrap());
        frames.iter().take(max_peaks).map(|nf| self.decode_one(sig, nf)).find(DecodedFrame::ok)
    }

    /// Decode one frame's preamble given its native-domain acquisition.
    pub fn decode_one(&self, sig: &[Complex32], nf: &NativeFrame) -> DecodedFrame {
        let p0_6912 = nf.p0_6912;
        let mut f = DecodedFrame {
            p0_6912,
            acq: nf.metric,
            gi: 0.0,
            cfo: 0.0,
            l1b: None,
            detail: None,
        };

        // Locate the first preamble OFDM symbol. The 4-symbol bootstrap is a
        // fixed ~13.8k samples at 6.912M, so the preamble start is at a fixed
        // offset from p0 every frame — a tight window suffices.
        let win_lo = p0_6912 + 11_000;
        let win_hi = (p0_6912 + 16_000).min(sig.len().saturating_sub(FFT + GI + 1));
        if win_hi <= win_lo {
            return f;
        }
        // Locate the symbol start by ABSOLUTE CP correlation (sharp, robust).
        let (mut best_s, mut best_abs) = (win_lo, 0.0f32);
        for s in win_lo..win_hi {
            let m = gi_corr(sig, s).0.norm();
            if m > best_abs {
                best_abs = m;
                best_s = s;
            }
        }
        // Judge lock quality with the NORMALIZED metric at that start.
        let (p_at, r_at) = gi_corr(sig, best_s);
        let gi_norm = p_at.norm() / r_at.max(1e-12);
        f.gi = gi_norm;

        // Fine CFO from the GI-correlation phase atop the coarse (CP-phase) CFO.
        let coarse = nf.cfo_hz;
        let dr = derotate(sig, best_s, FFT + GI, coarse);
        let resid = -gi_corr(&dr, 0).0.arg() * SYSTEM_RATE as f32 / (2.0 * PI * FFT as f32);
        let cfo = coarse + resid;
        f.cfo = cfo;

        if gi_norm < GI_MIN {
            return f;
        }

        // Timing/CFO scan. Coarse CFO is the CP-phase estimate (a few hundred Hz
        // accurate); the GI residual fine-tunes within ±105 Hz, so a ~105 Hz dcfo
        // grid bridges the gap. Break on the first L1-Basic CRC pass (L1-Basic and
        // L1-Detail share the symbol, so a passing L1-Basic means this offset/CFO
        // is correct; an L1-Detail failure there is channel-limited).
        let dcfos = [0.0f32, -105.0, 105.0];
        'scan: for dt in [0i64] {
            let s = (best_s as i64 + dt) as usize;
            if s + FFT + GI >= sig.len() {
                continue;
            }
            for &dcfo in &dcfos {
                let sym = derotate(sig, s, FFT + GI, cfo + dcfo);
                let cells = self.ofdm.demodulate(&sym);
                if let Some(l1) = decode_l1basic(&self.fec, &cells) {
                    if cells.len() >= self.nbasic + l1.l1_detail_total_cells as usize {
                        f.detail = decode_l1detail(&self.fec, &cells[self.nbasic..], &l1);
                    }
                    f.l1b = Some(l1);
                    break 'scan;
                }
            }
        }
        f
    }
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
    use super::preamble_mode;

    #[test]
    fn preamble_structure_mapping() {
        // 110 = the station this decoder supports: 32K / GI-1024 / FEC mode 1.
        let m = preamble_mode(110).unwrap();
        assert_eq!((m.fft, m.gi, m.fec_mode), (32768, 1024, 1));
        assert!(m.supported);
        // block starts / FFT-size ranges.
        assert_eq!(preamble_mode(0).unwrap().fft, 8192); // 8K, GI 192, mode 1
        assert_eq!(preamble_mode(34).unwrap().fft, 8192); // last 8K
        assert_eq!(preamble_mode(35).unwrap().fft, 16384); // first 16K
        assert_eq!(preamble_mode(89).unwrap().fft, 16384); // last 16K
        assert_eq!(preamble_mode(90).unwrap().fft, 32768); // first 32K
        // FEC mode + GI decode within a block.
        let m = preamble_mode(4).unwrap(); // 8K, GI 192, mode 5
        assert_eq!((m.fft, m.gi, m.fec_mode, m.supported), (8192, 192, 5, false));
        assert!(preamble_mode(160).is_none()); // out of range
        // every other mode is detected-but-unsupported.
        assert!(!preamble_mode(0).unwrap().supported);
        assert!(!preamble_mode(95).unwrap().supported); // 32K but GI-384/mode-1
    }
}

/// Guard-interval (cyclic-prefix) correlation at lag `FFT` over `GI` samples.
/// Returns the raw correlation `P` (|P| peaks at a symbol start; arg(P) gives the
/// residual CFO) and the window energy `R`. Use |P| to locate the symbol and the
/// normalized |P|/R to judge lock quality.
fn gi_corr(x: &[Complex32], s: usize) -> (Complex32, f32) {
    let mut p = Complex32::new(0.0, 0.0);
    let mut e = 0.0f32;
    for k in 0..GI {
        let (a, b) = (x[s + k], x[s + FFT + k]);
        p += a * b.conj();
        e += a.norm_sqr() + b.norm_sqr();
    }
    (p, 0.5 * e)
}
