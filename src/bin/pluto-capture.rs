//! Capture IQ from a PlutoSDR / LibreSDR (over libiio) to a 6.912 Msps SC16 file.
//!
//! The AD936x delivers native complex IQ at the programmed rate, so we set it
//! directly to the ATSC 3.0 system rate (6.912 Msps) — no resampling. Output is
//! interleaved little-endian i16 (I,Q,…), Q11 scale (2048 == 1.0), drop-in for
//! the `preamble`/`scan`/`time-track` decoders.
//!
//! Reaching VHF ch7 (177 MHz) requires firmware whose AD936x range is unlocked
//! (e.g. Tezuka, reporting the chip as `ad9361`).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use clap::Parser;

use bps::pluto::{Gain, Pluto, DEFAULT_URI};
use bps::SYSTEM_RATE;

/// Capture IQ from a Pluto/LibreSDR to an SC16 file.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Output SC16 file.
    out: String,
    /// Capture duration in seconds.
    #[arg(default_value_t = 2.0)]
    seconds: f64,
    /// RX center frequency in Hz (default 177 MHz = ch7).
    #[arg(default_value_t = 177_000_000)]
    freq: i64,
    /// Manual RX gain in dB (omit for slow-attack AGC).
    #[arg(long)]
    gain: Option<f64>,
    /// libiio URI.
    #[arg(long, default_value = DEFAULT_URI)]
    uri: String,
    /// Analog RX bandwidth in Hz. 7 MHz keeps the AD9361 baseband filter flat
    /// across all data carriers (a 6 MHz setting rolls off the outer carriers).
    #[arg(long, default_value_t = 7_000_000)]
    bw: i64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let sdr = Pluto::open(&args.uri)?;
    println!("context: {}", sdr.description());
    let gain = args.gain.map_or(Gain::Auto, Gain::Manual);
    let (rate, bw) = sdr.configure(SYSTEM_RATE as i64, args.bw, &gain)?;
    let lo = sdr.tune(args.freq)?;
    println!(
        "freq={:.3} MHz  rate={:.3} Msps  bw={:.3} MHz  gain={}",
        lo as f64 / 1e6,
        rate as f64 / 1e6,
        bw as f64 / 1e6,
        args.gain.map_or("auto".into(), |g| format!("{g} dB"))
    );
    if rate as u32 != SYSTEM_RATE {
        eprintln!(
            "WARNING: device locked rate {:.3} Msps != ATSC system rate {:.3} Msps",
            rate as f64 / 1e6,
            SYSTEM_RATE as f64 / 1e6
        );
    }

    let nsamp = Pluto::nsamples(args.seconds);
    let start = Instant::now();
    let iq = sdr.capture_iq(nsamp)?;
    let elapsed = start.elapsed().as_secs_f64();

    let mut out = BufWriter::with_capacity(1 << 22, File::create(&args.out)?);
    let bytes = unsafe { std::slice::from_raw_parts(iq.as_ptr() as *const u8, iq.len() * 2) };
    out.write_all(bytes)?;
    out.flush()?;
    let written = iq.len() / 2;
    println!(
        "wrote {} samples ({:.1} MB) in {:.2}s -> {}",
        written,
        written as f64 * 4.0 / 1e6,
        elapsed,
        args.out
    );

    // Signal-level hint: rssi is dB below full scale (higher == weaker).
    if let Some((rssi, gain_db)) = sdr.signal_levels() {
        let hint = if rssi > 85.0 { "  <-- looks like NOISE FLOOR; check antenna / signal" } else { "" };
        println!("signal: rssi={rssi:.0} dB (lower=stronger)  hardwaregain={gain_db:.0} dB{hint}");
    }

    // Clipping: OFDM has ~12 dB PAPR, so even modest clipping distorts the
    // strongest frames and breaks their FEC. >~0.05% warrants lower gain.
    let clipped = iq.iter().filter(|&&v| v >= 2047 || v <= -2047).count();
    let clip_pct = 100.0 * clipped as f64 / iq.len() as f64;
    if clip_pct > 0.05 {
        let suggest = match args.gain {
            None => "set a MANUAL gain ~6-8 dB below the AGC value above".to_string(),
            Some(g) => format!("lower the manual gain (currently {g} dB) by ~6 dB"),
        };
        println!(
            "WARNING: {clip_pct:.3}% of samples clipped at full scale — OFDM peaks are railing \
             and will fail to decode. {suggest}."
        );
    } else {
        println!("clipping: {clip_pct:.3}% (ok)");
    }
    Ok(())
}
