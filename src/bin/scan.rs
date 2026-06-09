//! Scan a range of ATSC TV channels for an ATSC 3.0 bootstrap, and decode
//! L1-Basic / L1-Detail (the BPS time) on the channels that carry one.
//!
//! Per channel it captures ONE `--secs` window, detects bootstraps by cyclic-
//! prefix autocorrelation, and — only if a bootstrap is present — decodes L1 from
//! that *same* buffer (so detection and decode see the same slice of the fading
//! channel; you never "hear a bootstrap" then fail to decode a different window).
//! An empty channel costs just the capture + the cheap acquire, no decode.
//!
//! Live retunes one open LibreSDR/Pluto across the range; `--file` runs the same
//! detect+decode on a recorded SC16 capture.

use std::io::Write;

use clap::Parser;

use bps::channel::{channel_center_hz, parse_channels};
use bps::decode::{load_sc16, Decoder};
use bps::l1::{L1Detail, TimeInfo};
use bps::pluto::{Gain, Pluto};

/// Maximum bootstrap candidates decoded per channel (strongest by CP lock).
const MAX_PEAKS: usize = 64;

/// Per-channel result.
enum Outcome {
    /// L1 decoded; carries the formatted TAI time.
    Decoded(String),
    /// ATSC 3.0 present but its preamble mode isn't one we demodulate.
    Unsupported(String),
    /// Bootstrap present but no L1 decode (weak/multipath, or signaling unread).
    Present,
}

/// Scan ATSC channels for an ATSC 3.0 bootstrap, then decode L1-Basic/L1-Detail.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Channel range to scan, e.g. "7-13", "7,9,11", "2-6,14-36" (live mode).
    #[arg(default_value = "7-36")]
    channels: String,
    /// Per-channel capture window (seconds) — used for BOTH bootstrap detection
    /// and (if a bootstrap is present) the L1 decode. Longer = more decode chances
    /// on weak signals, but slower per empty channel.
    #[arg(long, default_value_t = 2.0)]
    secs: f64,
    /// Minimum bootstraps in the window to attempt an L1 decode.
    #[arg(long, default_value_t = 2)]
    min_bootstraps: usize,
    /// Manual RX gain in dB (omit for slow-attack AGC).
    #[arg(long)]
    gain: Option<f64>,
    /// Analog RX bandwidth in Hz.
    #[arg(long, default_value_t = 7_000_000)]
    bw: i64,
    /// libiio URI (default ip:192.168.2.1). Live mode only.
    #[arg(long)]
    uri: Option<String>,
    /// Offline: detect+decode this recorded SC16 file instead of the live SDR.
    #[arg(long)]
    file: Option<String>,
}

fn fmt_time(t: &TimeInfo) -> String {
    match *t {
        TimeInfo::Ns { sec, ms, us, ns } => format!("TAI {sec}.{ms:03}.{us:03}.{ns:03}"),
        TimeInfo::Us { sec, ms, us } => format!("TAI {sec}.{ms:03}.{us:03}"),
        TimeInfo::Ms { sec, ms } => format!("TAI {sec}.{ms:03}"),
        TimeInfo::NotIncluded => "no time field".into(),
    }
}

/// "BSID 0xNNNN  TAI …" for a decoded frame (BSID = Broadcast Stream ID, the
/// station identifier; `?` if the stream's config is outside the common-path
/// parser).
fn fmt_detail(d: &L1Detail) -> String {
    let bsid = d.bsid.map_or("BSID ?".into(), |b| format!("BSID 0x{b:04x}"));
    format!("{bsid}  {}", fmt_time(&d.time))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let dec = Decoder::new();

    // ---- offline file mode -------------------------------------------------
    if let Some(file) = &args.file {
        let sig = load_sc16(file, args.secs)?;
        println!("file {file}: {:.2}s @6.912M", sig.len() as f64 / 6.912e6);
        let mut boots = dec.acquire(&sig);
        println!("{} bootstrap(s) detected", boots.len());
        if boots.len() >= args.min_bootstraps {
            match dec.signaling(&sig) {
                Some(m) if !m.supported => println!(
                    "preamble: {} — UNSUPPORTED (FEC modes 2-5 not implemented)",
                    m.label()
                ),
                m => {
                    if let Some(m) = &m {
                        println!("preamble: {} (supported)", m.label());
                    }
                    let ps = m.as_ref().map_or(110, |m| m.ps);
                    match dec.first_ok(&sig, &mut boots, MAX_PEAKS, ps).and_then(|f| f.detail) {
                        Some(d) => println!("L1 decoded: {}", fmt_detail(&d)),
                        None => println!("bootstrap present, no L1 decode (weak/multipath)"),
                    }
                }
            }
        }
        return Ok(());
    }

    // ---- live scan ---------------------------------------------------------
    let channels = parse_channels(&args.channels)?;
    let sdr = Pluto::open_default(args.uri.as_deref())?;
    println!("device: {}", sdr.description());
    let gain = args.gain.map_or(Gain::Auto, Gain::Manual);
    let (rate, bw) = sdr.configure(bps::SYSTEM_RATE as i64, args.bw, &gain)?;
    println!(
        "rate {:.3} Msps  bw {:.3} MHz  gain {}  window {:.1}s/ch\n",
        rate as f64 / 1e6,
        bw as f64 / 1e6,
        args.gain.map_or("AGC".into(), |g| format!("{g} dB")),
        args.secs
    );
    println!(" ch  freq(MHz)  rssi  boots  result");
    println!(" --  ---------  ----  -----  ------");

    let mut hits = Vec::new();
    for &ch in &channels {
        let freq = channel_center_hz(ch).unwrap();
        sdr.tune(freq)?;
        let _ = sdr.capture(Pluto::nsamples(0.05))?; // settle after retune
        let cap = sdr.capture(Pluto::nsamples(args.secs))?;
        let rssi = sdr.signal_levels().map_or(f64::NAN, |(r, _)| r);
        let mut boots = dec.acquire(&cap);
        let nboot = boots.len();

        print!(" {ch:>3}  {:>7.0}   {rssi:>3.0}  {nboot:>5}  ", freq as f64 / 1e6);
        std::io::stdout().flush().ok(); // show progress before the decode wait
        if nboot < args.min_bootstraps {
            println!("-");
            continue;
        }
        // Bootstrap present = ATSC 3.0. Read the preamble_structure first: if it's
        // a mode we don't demodulate, say so (don't masquerade it as a weak 32K).
        let mode = dec.signaling(&cap);
        let outcome = match &mode {
            Some(m) if !m.supported => {
                println!("ATSC 3.0 — {} — UNSUPPORTED (FEC modes 2-5 not implemented)", m.label());
                Outcome::Unsupported(m.label())
            }
            _ => {
                let ps = mode.as_ref().map_or(110, |m| m.ps);
                match dec.first_ok(&cap, &mut boots, MAX_PEAKS, ps).and_then(|f| f.detail) {
                    Some(d) => {
                        let t = fmt_detail(&d);
                        println!("ATSC 3.0 — L1 decoded, {t}");
                        Outcome::Decoded(t)
                    }
                    None => {
                        let why = mode.as_ref().map_or_else(
                            || "weak/multipath".to_string(),
                            |m| format!("{}, weak/multipath", m.label()),
                        );
                        println!("ATSC 3.0 bootstrap present, no L1 decode ({why})");
                        Outcome::Present
                    }
                }
            }
        };
        hits.push((ch, freq, outcome));
    }

    println!();
    let decoded: Vec<_> = hits.iter().filter(|h| matches!(h.2, Outcome::Decoded(_))).collect();
    let unsupported: Vec<_> = hits.iter().filter(|h| matches!(h.2, Outcome::Unsupported(_))).collect();
    if hits.is_empty() {
        println!("No ATSC 3.0 bootstrap on channels {}.", args.channels);
    }
    if !decoded.is_empty() {
        println!("ATSC 3.0 decoded on:");
        for (ch, freq, o) in &decoded {
            if let Outcome::Decoded(t) = o {
                println!("  ch {ch} ({} MHz): {t}", freq / 1_000_000);
            }
        }
    }
    if !unsupported.is_empty() {
        println!("ATSC 3.0 present but UNSUPPORTED preamble mode on:");
        for (ch, freq, o) in &unsupported {
            if let Outcome::Unsupported(m) = o {
                println!("  ch {ch} ({} MHz): {m}", freq / 1_000_000);
            }
        }
    }
    Ok(())
}
