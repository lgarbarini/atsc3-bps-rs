//! Decode the ATSC 3.0 preamble (L1-Basic + L1-Detail) from a captured frame.
//!
//! Pipeline, per detected bootstrap: detect the A/321 bootstrap (reusing
//! `Detector`) for frame position + carrier frequency offset + announced
//! `preamble_structure`; then, in the original 6.912 Msps stream, find the first
//! preamble OFDM symbol by guard-interval (cyclic-prefix) correlation, correct
//! CFO, OFDM-demodulate it (32K / GI-1024 for preamble_structure 110), and
//! FEC-decode L1-Basic then L1-Detail (which carries the BPS time).
//!
//! Decodes EVERY bootstrap in the capture, so the per-frame TAI time should
//! advance by one frame period each row.
//!
//! Usage: preamble <in.sc16> [search_seconds]

use std::env;
use std::fs::File;
use std::io::Read;
use std::time::Instant;

use num_complex::Complex32;

use bps::detector::{Analysis, Detector};
use bps::l1::{decode_l1basic, decode_l1detail, encode_l1basic, Fec, L1Basic, L1Detail, TimeInfo};
use bps::ofdm::{OfdmConfig, PreambleOfdm};
use bps::SYSTEM_RATE;

/// 32K / GI-1024 preamble (preamble_structure 110).
const FFT: usize = 32768;
const GI: usize = 1024;
/// Minimum NORMALIZED GI correlation (|P|/energy, in [0,1]) to bother running
/// the FEC decode. Normalized so it's independent of capture gain/amplitude.
/// Set just above the noise floor (~0.10): real preamble symbols measure
/// 0.17–0.95 here, and even the low end decodes fully (multipath lowers CP
/// correlation but the equalizer recovers it) — so this only rejects noise.
const GI_MIN: f32 = 0.12;
/// Above this normalized GI correlation a real 32K symbol is unambiguous, so we
/// attempt the decode even if the (noisy) per-frame bootstrap signaling didn't
/// report preamble_structure 110.
const GI_HIGH: f32 = 0.45;

fn load_sc16(path: &str, secs: f64) -> Result<Vec<Complex32>, Box<dyn std::error::Error>> {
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
    let mut out = vec![Complex32::new(0.0, 0.0); len];
    let w = -2.0 * std::f32::consts::PI * cfo / SYSTEM_RATE as f32;
    for n in 0..len {
        out[n] = x[start + n] * Complex32::from_polar(1.0, w * (start + n) as f32);
    }
    out
}

/// Guard-interval (cyclic-prefix) correlation at lag `FFT` over `GI` samples.
/// Returns the raw correlation `P` (the CP copies the body tail, so |P| peaks at
/// a symbol start, and arg(P) gives a sub-carrier-unambiguous residual CFO) plus
/// the window energy `R`. Use |P| (absolute) to *locate* the symbol — it peaks
/// sharply — and the normalized |P|/R (gain-independent, ≈1 perfect, ≈0 noise)
/// only to *judge* lock quality at the chosen start.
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

struct Frame {
    p0_6912: usize,
    ps: u8,
    gi: f32,
    cfo: f32,
    l1b: Option<L1Basic>,
    detail: Option<L1Detail>,
}

/// Decode one frame's preamble given its bootstrap A-part position `p0` (6.144M).
fn decode_frame_preamble(
    sig: &[Complex32],
    det: &Detector,
    a: &Analysis,
    p0: usize,
    ofdm: &PreambleOfdm,
    fec: &Fec,
) -> Frame {
    let mut f = Frame { p0_6912: 0, ps: 0, gi: 0.0, cfo: 0.0, l1b: None, detail: None };
    let fd = match det.decode_frame(a, p0) {
        Some(x) => x,
        None => return f,
    };
    f.ps = fd.sig.signal[2];
    let p0_6912 = (p0 as f64 * 9.0 / 8.0).round() as usize;
    f.p0_6912 = p0_6912;

    // Locate the first preamble OFDM symbol. The 4-symbol bootstrap is a fixed
    // ~13.8k samples at 6.912M, so the preamble start is at a fixed offset from
    // p0 every frame — a tight window suffices (and is ~2x faster than a wide one).
    let win_lo = p0_6912 + 11_000;
    let win_hi = (p0_6912 + 16_000).min(sig.len().saturating_sub(FFT + GI + 1));
    if win_hi <= win_lo {
        return f;
    }
    // Locate the symbol start by the ABSOLUTE CP correlation (sharp, robust).
    let (mut best_s, mut best_abs) = (win_lo, 0.0f32);
    for s in win_lo..win_hi {
        let (p, _) = gi_corr(sig, s);
        let m = p.norm();
        if m > best_abs {
            best_abs = m;
            best_s = s;
        }
    }
    // Judge lock quality with the NORMALIZED metric at that start (0..1,
    // gain-independent), so the gate threshold doesn't depend on capture level.
    let (p_at, r_at) = gi_corr(sig, best_s);
    let gi_norm = p_at.norm() / r_at.max(1e-12);
    f.gi = gi_norm;

    // Fine CFO from the GI-correlation phase on the coarse-corrected signal.
    let coarse = fd.cfo_hz;
    let dr = derotate(sig, best_s, FFT + GI, coarse);
    let (pd, _) = gi_corr(&dr, 0);
    let resid = -pd.arg() * SYSTEM_RATE as f32 / (2.0 * std::f32::consts::PI * FFT as f32);
    let cfo = coarse + resid;
    f.cfo = cfo;

    // Require a real GI lock; accept the frame if it announced preamble_structure
    // 110 (32K/GI-1024) OR if the GI lock is strong enough to be unambiguous
    // (covers frames whose noisy per-frame bootstrap signaling mis-decoded ps).
    if gi_norm < GI_MIN || (f.ps != 110 && gi_norm < GI_HIGH) {
        return f;
    }

    let nbasic = encode_l1basic(fec, &L1Basic::default()).len();
    // Tight timing/CFO scan (3x3=9 attempts). The GI correlation already pins
    // timing (to the CP plateau) and CFO (residual <~100 Hz); wider/finer sweeps
    // were tested (±800 Hz, 5x5) and recovered nothing — failures are channel or
    // capture, not search resolution. A small grid keeps per-frame cost low even
    // when many candidate peaks fail to decode.
    let dcfos = [0.0f32, -60.0, 60.0];
    // Scan timing/CFO until L1-Basic's CRC passes, then stop: L1-Basic and
    // L1-Detail come from the SAME demodulated symbol, so a passing L1-Basic
    // means this offset/CFO is already correct. L1-Detail is decoded from the
    // same cells right here; if it fails it's channel/SNR-limited (proven: no
    // other offset rescues it), so there's no point re-scanning for it.
    'scan: for dt in [0i64, -16, 16] {
        let s = (best_s as i64 + dt) as usize;
        if s + FFT + GI >= sig.len() {
            continue;
        }
        for &dcfo in &dcfos {
            let sym = derotate(sig, s, FFT + GI, cfo + dcfo);
            let cells = ofdm.demodulate(&sym);
            if let Some(l1) = decode_l1basic(fec, &cells) {
                if cells.len() >= nbasic + l1.l1_detail_total_cells as usize {
                    f.detail = decode_l1detail(
                        fec,
                        &cells[nbasic..],
                        l1.time_info_flag,
                        l1.l1_detail_size_bytes,
                    );
                }
                f.l1b = Some(l1);
                break 'scan;
            }
        }
    }
    f
}

fn fmt_time(t: &TimeInfo) -> String {
    match *t {
        TimeInfo::Ns { sec, ms, us, ns } => format!("{sec}.{ms:03}.{us:03}.{ns:03}"),
        TimeInfo::Us { sec, ms, us } => format!("{sec}.{ms:03}.{us:03}"),
        TimeInfo::Ms { sec, ms } => format!("{sec}.{ms:03}"),
        TimeInfo::NotIncluded => "-".into(),
    }
}

/// Total nanoseconds within a second-resolution clock (for frame-to-frame delta).
fn time_ns(t: &TimeInfo) -> Option<i128> {
    let v = match *t {
        TimeInfo::Ns { sec, ms, us, ns } => {
            sec as i128 * 1_000_000_000 + ms as i128 * 1_000_000 + us as i128 * 1000 + ns as i128
        }
        TimeInfo::Us { sec, ms, us } => {
            sec as i128 * 1_000_000_000 + ms as i128 * 1_000_000 + us as i128 * 1000
        }
        TimeInfo::Ms { sec, ms } => sec as i128 * 1_000_000_000 + ms as i128 * 1_000_000,
        TimeInfo::NotIncluded => return None,
    };
    Some(v)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <in.sc16> [search_seconds]", args[0]);
        std::process::exit(2);
    }
    let path = &args[1];
    let secs: f64 = args.get(2).map_or(2.0, |s| s.parse().unwrap());
    let t = Instant::now();
    let sig = load_sc16(path, secs)?;
    let t_load = t.elapsed().as_secs_f64();
    println!("loaded {} samples ({:.3}s @6.912M)", sig.len(), sig.len() as f64 / 6.912e6);

    // Coarse CFO grid for bootstrap detection: ±4 kHz in 2 kHz steps. This is the
    // dominant cost (one full-capture cross-correlation per bin), so keep it
    // small — a Pluto/LibreSDR at 177 MHz stays within a few kHz even uncalibrated
    // (we observe ~+500 Hz), and `decode_frame` fine-searches ±1.5 kHz around the
    // chosen bin, giving ±5.5 kHz total coverage. (Was ±20 kHz / 21 bins.)
    let cfos: Vec<f32> = (-2..=2).map(|k| k as f32 * 2000.0).collect();
    let det = Detector::new(cfos);
    let t = Instant::now();
    let a = det.process(&sig);
    let t_detect = t.elapsed().as_secs_f64();
    if a.peaks.is_empty() {
        println!("no bootstrap detected (peak/median={:.1}).", a.peak_over_median);
        return Ok(());
    }
    let total_peaks = a.peaks.len();
    let mut peaks = a.peaks.clone();
    // Cap to the strongest candidates by bootstrap correlation. Real bootstraps
    // correlate far above multipath-echo / noise peaks, so this skips the costly
    // GI-search + FEC on hundreds of false peaks (heavy-multipath captures emit
    // 300+) without dropping decodable frames.
    const MAX_PEAKS: usize = 64;
    if peaks.len() > MAX_PEAKS {
        peaks.sort_by(|&i, &j| a.corr[j].partial_cmp(&a.corr[i]).unwrap());
        peaks.truncate(MAX_PEAKS);
    }
    peaks.sort_unstable();
    println!(
        "found {total_peaks} bootstrap(s); corr peak/median={:.1}{}\n",
        a.peak_over_median,
        if total_peaks > MAX_PEAKS {
            format!("  (processing top {MAX_PEAKS} by correlation)")
        } else {
            String::new()
        }
    );

    let ofdm = PreambleOfdm::new(OfdmConfig::p32k_gi1024());
    let fec = Fec::new();

    let mut first_full = true;
    let mut prev_ns: Option<i128> = None;
    let mut n_ok = 0usize;

    println!("frame  p0(6.912M)   gi_corr  ps   L1B   TAI time (s.ms.us.ns)        Δ frame");
    println!("-----  ----------   -------  ---   ---   --------------------------   -------");
    let t = Instant::now();
    for (fi, &p0) in peaks.iter().enumerate() {
        let f = decode_frame_preamble(&sig, &det, &a, p0, &ofdm, &fec);
        let (l1ok, tstr, delta) = match (&f.l1b, &f.detail) {
            (Some(_), Some(d)) => {
                n_ok += 1;
                let ns = time_ns(&d.time);
                let delta = match (prev_ns, ns) {
                    (Some(p), Some(c)) => format!("{:+.3} ms", (c - p) as f64 / 1e6),
                    _ => "-".into(),
                };
                prev_ns = ns;
                ("ok", fmt_time(&d.time), delta)
            }
            (Some(_), None) => ("L1B", "(L1-Detail failed)".into(), "-".into()),
            _ => ("--", "-".into(), "-".into()),
        };
        println!(
            "{fi:>4}   {:>10}   {:>7.2}  {:>3}   {l1ok:>3}   {tstr:<27}  {delta}",
            f.p0_6912, f.gi, f.ps
        );

        // Full dump once, for the first fully-decoded frame.
        if first_full {
            if let (Some(l1), Some(d)) = (&f.l1b, &f.detail) {
                first_full = false;
                println!("\n--- frame {fi} full L1 ---\n{l1:#?}\n{d:#?}\n");
                println!("frame  p0(6.912M)   gi_corr  ps   L1B   TAI time (s.ms.us.ns)        Δ frame");
                println!("-----  ----------   -------  ---   ---   --------------------------   -------");
            }
        }
    }

    let t_decode = t.elapsed().as_secs_f64();
    println!("\n{n_ok}/{} frames decoded L1-Basic+L1-Detail.", peaks.len());
    if n_ok >= 2 {
        println!("(Δ frame should be ~constant = the frame period; jitter reflects time-field resolution.)");
    }
    println!(
        "timing: load {t_load:.1}s  detect {t_detect:.1}s  decode {t_decode:.1}s"
    );
    Ok(())
}
