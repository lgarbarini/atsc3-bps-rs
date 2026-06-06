//! Capture IQ from the bladeRF1 + XB-300 to a raw SC16 file for offline decode.
//!
//! Output format: interleaved little-endian i16 pairs (I,Q,I,Q,...), Q11 scale
//! (2048 == 1.0) — the same layout `bladeRF-cli rx` and GNU Radio expect.
//!
//! Usage:
//!   capture <out.sc16> [seconds] [freq_hz] [gain_db]
//! Defaults: 2.0 s, 527 MHz (ch 23 KQCA), 50 dB.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use clap::Parser;

use bps::device::BladeRf;
use bps::{CH23_CENTER_HZ, SYSTEM_RATE};

/// Capture IQ from the bladeRF1 + XB-300 to a raw SC16 file.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Output SC16 file.
    out: String,
    /// Capture duration in seconds.
    #[arg(default_value_t = 2.0)]
    seconds: f64,
    /// RX center frequency in Hz (default 527 MHz = ch23 KQCA).
    #[arg(default_value_t = CH23_CENTER_HZ)]
    freq: u64,
    /// RX gain in dB.
    #[arg(default_value_t = 50)]
    gain: i32,
    /// Sample rate in Hz (default = ATSC 3.0 system rate).
    #[arg(long, default_value_t = SYSTEM_RATE)]
    rate: u32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let path = &args.out;
    let seconds = args.seconds;
    let freq = args.freq;
    let gain = args.gain;
    let rate = args.rate;
    // Bandwidth tracks the rate (capped at the LMS6002D 28 MHz max).
    let bw: u32 = ((rate as f64 * 0.9) as u32).min(28_000_000).max(1_500_000);

    let dev = BladeRf::open(None)?;
    println!("opened bladeRF serial {}", dev.serial()?);

    let actual_rate = dev.set_sample_rate(rate)?;
    let actual_bw = dev.set_bandwidth(bw)?;
    dev.set_frequency(freq)?;

    // Enable the XB-300 LNA on the RX (TRX) path *before* RX is streaming.
    match dev.enable_xb300_rx_lna() {
        Ok(()) => println!("XB-300 attached, TRX->RX, LNA enabled"),
        Err(e) => eprintln!("WARNING: XB-300 setup failed ({e}); continuing without amp"),
    }
    dev.set_gain(gain)?;

    println!(
        "freq={} MHz  rate={} Msps  bw={} MHz  gain={} dB",
        freq as f64 / 1e6,
        actual_rate as f64 / 1e6,
        actual_bw as f64 / 1e6,
        gain
    );

    // Synchronous RX: a handful of large buffers keeps up with 6.912 Msps.
    let buffer_size = 32_768u32; // samples per buffer (must be multiple of 1024)
    dev.sync_config_rx(16, buffer_size, 8, 5_000)?;
    dev.enable_rx(true)?;

    let total_samples = (seconds * actual_rate as f64) as u64;
    let chunk = buffer_size as usize; // samples per sync_rx call
    let mut iq = vec![0i16; chunk * 2];

    let mut out = BufWriter::with_capacity(1 << 22, File::create(path)?);
    let mut got: u64 = 0;
    let start = Instant::now();
    while got < total_samples {
        dev.sync_rx(&mut iq, 5_000)?;
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(iq.as_ptr() as *const u8, iq.len() * 2) };
        out.write_all(bytes)?;
        got += chunk as u64;
    }
    out.flush()?;
    dev.enable_rx(false)?;

    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "wrote {} samples ({:.1} MB) in {:.2}s -> {}",
        got,
        got as f64 * 4.0 / 1e6,
        elapsed,
        path
    );
    Ok(())
}
