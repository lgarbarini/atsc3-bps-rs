//! Scan a range of ATSC TV channels for an ATSC 3.0 bootstrap using an Airspy
//! (R2/Mini), and decode L1-Basic / L1-Detail on the channels that carry one.
//!
//! Same logic as `scan` but the live source is an Airspy instead of a
//! Pluto/LibreSDR. The Airspy covers VHF (24 MHz – 1.8 GHz) so it reaches ch7
//! (177 MHz) where NextGen TV often lives. The Airspy is a real-sampling SDR:
//! host-side `IqConverter` converts the real USB stream to complex IQ, then a
//! rational resampler brings the device IQ rate to the ATSC system rate
//! (6.912 Msps) — identical to `airspy-capture`. Each channel open, captures
//! one `--secs` window, then closes before moving on.
//!
//! Supports the same `--file` offline mode as `scan`.

use std::io::Write;
use std::time::{Duration, Instant};

use clap::Parser;
use num_complex::Complex32;
use rs_spy::{Airspy, IqConverter, RECOMMENDED_BUFFER_SIZE};

use bps::channel::{channel_center_hz, parse_channels};
use bps::decode::{load_sc16, Decoder};
use bps::l1::{L1Detail, TimeInfo};
use bps::resample::RationalResampler;
use bps::SYSTEM_RATE;

const MAX_PEAKS: usize = 64;

enum Outcome {
    Decoded(String),
    Unsupported(String),
    Present,
}

/// Scan ATSC channels for an ATSC 3.0 bootstrap using an Airspy, then decode L1.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Channel range to scan, e.g. "7-13", "7,9,11", "2-6,14-36" (live mode).
    #[arg(default_value = "7-36")]
    channels: String,
    /// Per-channel capture window (seconds) — used for BOTH bootstrap detection
    /// and (if a bootstrap is present) the L1 decode.
    #[arg(long, default_value_t = 2.0)]
    secs: f64,
    /// Minimum bootstraps in the window to attempt an L1 decode.
    #[arg(long, default_value_t = 2)]
    min_bootstraps: usize,
    /// Airspy sensitivity gain, 0-21.
    #[arg(long, default_value_t = 12)]
    gain: u8,
    /// Airspy device sample-rate index (0 = highest).
    #[arg(long, default_value_t = 0)]
    rate_index: u8,
    /// Offline: detect+decode this recorded SC16 file instead of the live SDR.
    #[arg(long)]
    file: Option<String>,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn fmt_time(t: &TimeInfo) -> String {
    match *t {
        TimeInfo::Ns { sec, ms, us, ns } => format!("TAI {sec}.{ms:03}.{us:03}.{ns:03}"),
        TimeInfo::Us { sec, ms, us } => format!("TAI {sec}.{ms:03}.{us:03}"),
        TimeInfo::Ms { sec, ms } => format!("TAI {sec}.{ms:03}"),
        TimeInfo::NotIncluded => "no time field".into(),
    }
}

fn fmt_detail(d: &L1Detail) -> String {
    let bsid = d.bsid.map_or("BSID ?".into(), |b| format!("BSID 0x{b:04x}"));
    format!("{bsid}  {}", fmt_time(&d.time))
}

/// Open the Airspy, capture `nsamp` system-rate complex samples at `freq`, close.
fn capture_channel(
    freq: u32,
    gain: u8,
    rate_index: u8,
    nsamp: usize,
) -> Result<Vec<Complex32>, Box<dyn std::error::Error>> {
    let dev = Airspy::open_first()?;
    let rates = dev.supported_sample_rates()?;
    let r_iq = *rates.get(rate_index as usize).unwrap_or(&rates[0]);

    dev.set_freq(freq)?;
    dev.set_sample_rate(rate_index)?;
    dev.set_sensitivity_gain(gain)?;

    let g = gcd(SYSTEM_RATE, r_iq);
    let (interp, decim) = ((SYSTEM_RATE / g) as usize, (r_iq / g) as usize);
    let mut resampler = RationalResampler::new(interp, decim, 24);
    let mut iqc = IqConverter::new();

    dev.start_rx()?;
    let reader = dev.into_async_reader(8, RECOMMENDED_BUFFER_SIZE)?;
    let ctrl = reader.control_handle();

    let deadline = Duration::from_secs_f64(nsamp as f64 / SYSTEM_RATE as f64 + 5.0);
    let start = Instant::now();
    let mut out: Vec<Complex32> = Vec::with_capacity(nsamp + (1 << 16));

    while out.len() < nsamp && start.elapsed() < deadline {
        match reader.recv() {
            Some(Ok(bytes)) => {
                let mut reals: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|c| (u16::from_le_bytes([c[0], c[1]]) as f32 - 32768.0) * (1.0 / 32768.0))
                    .collect();
                let iq = iqc.process_to_complex(&mut reals);
                out.extend(resampler.process(&iq));
            }
            Some(Err(e)) => {
                ctrl.stop();
                while reader.recv().is_some() {}
                return Err(format!("stream error: {e}").into());
            }
            None => break,
        }
    }
    ctrl.stop();
    while reader.recv().is_some() {}
    out.truncate(nsamp);
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let dec = Decoder::new();

    // ---- offline file mode -------------------------------------------------
    if let Some(file) = &args.file {
        let sig = load_sc16(file, args.secs)?;
        println!("file {file}: {:.2}s @6.912M", sig.len() as f64 / SYSTEM_RATE as f64);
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

    {
        let dev = Airspy::open_first()?;
        let board = dev.board_id().unwrap_or(0xff);
        let rates = dev.supported_sample_rates()?;
        let r_iq = *rates.get(args.rate_index as usize).unwrap_or(&rates[0]);
        println!(
            "Airspy board id {board}  iq_rate {:.3} Msps  sensitivity_gain {}  window {:.1}s/ch\n",
            r_iq as f64 / 1e6,
            args.gain,
            args.secs,
        );
    }

    let nsamp = (args.secs * SYSTEM_RATE as f64) as usize;
    println!(" ch  freq(MHz)  boots  result");
    println!(" --  ---------  -----  ------");

    let mut hits = Vec::new();
    for &ch in &channels {
        let freq = channel_center_hz(ch).unwrap();
        let cap = capture_channel(freq as u32, args.gain, args.rate_index, nsamp)?;
        let mut boots = dec.acquire(&cap);
        let nboot = boots.len();

        print!(" {ch:>3}  {:>7.0}  {nboot:>5}  ", freq as f64 / 1e6);
        std::io::stdout().flush().ok();

        if nboot < args.min_bootstraps {
            println!("-");
            continue;
        }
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
