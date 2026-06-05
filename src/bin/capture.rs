//! Capture IQ from the bladeRF1 + XB-300 to a raw SC16 file for offline decode.
//!
//! Output format: interleaved little-endian i16 pairs (I,Q,I,Q,...), Q11 scale
//! (2048 == 1.0) — the same layout `bladeRF-cli rx` and GNU Radio expect.
//!
//! Usage:
//!   capture <out.sc16> [seconds] [freq_hz] [gain_db]
//! Defaults: 2.0 s, 527 MHz (ch 23 KQCA), 50 dB.

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use bps::device::BladeRf;
use bps::{CH23_CENTER_HZ, SYSTEM_RATE};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <out.sc16> [seconds] [freq_hz] [gain_db]", args[0]);
        std::process::exit(2);
    }
    let path = &args[1];
    let seconds: f64 = args.get(2).map_or(2.0, |s| s.parse().unwrap());
    let freq: u64 = args.get(3).map_or(CH23_CENTER_HZ, |s| s.parse().unwrap());
    let gain: i32 = args.get(4).map_or(50, |s| s.parse().unwrap());
    // Optional 5th arg: sample rate (Hz). Default = ATSC 3.0 system rate.
    let rate: u32 = args.get(5).map_or(SYSTEM_RATE, |s| s.parse().unwrap());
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
