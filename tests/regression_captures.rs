//! End-to-end regression against over-the-air Airspy SC16 captures (Git LFS).
//!
//! Fixtures live in `captures/` and are tracked with Git LFS (see `.gitattributes`).
//! After a fresh clone: `git lfs pull`.
//!
//! Each file is trimmed to ~200–230 ms around **two** fully decoded L1 frames
//! (bootstrap + preamble), not a full wall-time capture. Tests exercise the
//! offline path — bootstrap acquire → OFDM demod → L1-Basic / L1-Detail FEC —
//! on two stations that cover different preamble modes:
//!
//! * **ch14** — 16K FFT, GI-1024, L1-Basic FEC mode 3 (`preamble_structure` 57)
//! * **ch31** — 8K FFT, GI-512, L1-Basic FEC mode 1 (`preamble_structure` 10)
//!
//! Prefer `cargo test --release --test regression_captures` (debug is ~10× slower).

use std::path::Path;
use std::time::Instant;

use bps::decode::{load_sc16, Decoder};
use bps::l1::TimeInfo;

const CH14: &str = "captures/ch14_airspy.sc16";
const CH31: &str = "captures/ch31_airspy.sc16";

/// Ensure the capture is a real SC16 payload, not a missing path or an unpulled
/// LFS pointer (~100–200 bytes of text).
fn require_capture(path: &str) -> &'static str {
    let p = Path::new(path);
    assert!(
        p.exists(),
        "missing capture {path}; expected under repo-root captures/ (cwd is the crate root for cargo test)"
    );
    let len = p.metadata().expect("stat capture").len();
    assert!(
        len > 1_000_000,
        "capture {path} is only {len} bytes — run `git lfs pull` to fetch the SC16 payload"
    );
    // Leak is fine in tests; keeps load_sc16(&str) simple without owning a String.
    Box::leak(path.to_string().into_boxed_str())
}

#[test]
fn ch14_16k_l1_basic_and_detail() {
    let path = require_capture(CH14);
    let t0 = Instant::now();
    // secs=1e9 → load the whole trimmed file (~216 ms / ~1.5M samples).
    let sig = load_sc16(path, 1e9).expect("load ch14 capture");
    let load_ms = t0.elapsed().as_millis();

    let dec = Decoder::new();
    // ps=57: 16K FFT, GI 1024, L1-Basic FEC mode 3 (A/321 preamble_structure).
    let ps = 57u8;
    let t1 = Instant::now();
    let frames = dec.decode_all(&sig, 64, ps);
    let decode_ms = t1.elapsed().as_millis();

    assert!(
        frames.len() >= 2,
        "expected 2 bootstraps in trimmed ch14, got {}",
        frames.len()
    );

    let l1b_ok: Vec<_> = frames.iter().filter(|f| f.l1b.is_some()).collect();
    assert!(
        !l1b_ok.is_empty(),
        "ch14: no L1-Basic CRC-OK frame (boots={}, max gi={:.3})",
        frames.len(),
        frames.iter().map(|f| f.gi).fold(0.0f32, f32::max)
    );

    let l1b = l1b_ok[0].l1b.as_ref().unwrap();
    assert_eq!(l1b.l1_detail_size_bytes, 31, "ch14 L1-Detail size");
    assert_eq!(l1b.l1_detail_fec_type, 2, "ch14 L1-Detail FEC type (mode 3)");
    // Field is zero-based: 0 ⇒ 1 OFDM preamble symbol.
    assert_eq!(l1b.preamble_num_symbols, 0, "ch14 preamble_num_symbols (0-based)");
    assert_eq!(l1b.time_info_flag, 3, "ch14 time_info_flag (ns)");
    assert_eq!(l1b.l1_detail_total_cells, 657, "ch14 detail_cells");

    let full: Vec<_> = frames.iter().filter(|f| f.ok()).collect();
    assert!(
        full.len() >= 2,
        "ch14: expected 2 full L1B+L1D decodes, got {} (L1B ok on {})",
        full.len(),
        l1b_ok.len()
    );

    let d = full[0].detail.as_ref().unwrap();
    assert_eq!(d.bsid, Some(0x1fde), "ch14 Broadcast Stream ID");
    match d.time {
        TimeInfo::Ns { sec, .. } => {
            assert!(sec > 1_700_000_000, "TAI seconds look implausible: {sec}");
        }
        other => panic!("ch14 expected ns-resolution time, got {other:?}"),
    }

    eprintln!(
        "ch14: {} boots, {} L1B, {} full | load {}ms decode {}ms | bsid={:04x?}",
        frames.len(),
        l1b_ok.len(),
        full.len(),
        load_ms,
        decode_ms,
        d.bsid
    );
}

#[test]
fn ch31_8k_l1_basic_and_detail() {
    let path = require_capture(CH31);
    let t0 = Instant::now();
    let sig = load_sc16(path, 1e9).expect("load ch31 capture");
    let load_ms = t0.elapsed().as_millis();

    let dec = Decoder::new();
    // ps=10: 8K FFT, GI 512, L1-Basic FEC mode 1.
    let ps = 10u8;
    let t1 = Instant::now();
    let frames = dec.decode_all(&sig, 64, ps);
    let decode_ms = t1.elapsed().as_millis();

    assert!(
        frames.len() >= 2,
        "expected 2 bootstraps in trimmed ch31, got {}",
        frames.len()
    );

    let full: Vec<_> = frames.iter().filter(|f| f.ok()).collect();
    assert!(
        full.len() >= 2,
        "ch31: expected 2 full L1B+L1D decodes, got {} (boots={}, max gi={:.3})",
        full.len(),
        frames.len(),
        frames.iter().map(|f| f.gi).fold(0.0f32, f32::max)
    );

    let l1b = full[0].l1b.as_ref().unwrap();
    assert_eq!(l1b.l1_detail_size_bytes, 51, "ch31 L1-Detail size");
    assert_eq!(l1b.l1_detail_fec_type, 0, "ch31 L1-Detail FEC type (mode 1)");
    // Field is zero-based: 1 ⇒ 2 OFDM preamble symbols.
    assert_eq!(l1b.preamble_num_symbols, 1, "ch31 preamble_num_symbols (0-based)");
    assert_eq!(l1b.time_info_flag, 3, "ch31 time_info_flag (ns)");
    assert_eq!(l1b.l1_detail_total_cells, 4048, "ch31 detail_cells");

    let d = full[0].detail.as_ref().unwrap();
    match d.time {
        TimeInfo::Ns { sec, .. } => {
            assert!(sec > 1_700_000_000, "TAI seconds look implausible: {sec}");
        }
        other => panic!("ch31 expected ns-resolution time, got {other:?}"),
    }

    eprintln!(
        "ch31: {} boots, {} full | load {}ms decode {}ms | time={:?}",
        frames.len(),
        full.len(),
        load_ms,
        decode_ms,
        d.time
    );
}
