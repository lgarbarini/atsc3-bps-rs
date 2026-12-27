//! Capture IQ from an Airspy (R2/Mini) to a 6.912 Msps SC16 file using the
//! pure-Rust `rs-spy` driver. The Airspy is a real-sampling SDR: we convert the
//! real USB stream to complex IQ on the host (rs-spy `IqConverter`), then
//! resample the device IQ rate to the ATSC 3.0 system rate so the output drops
//! straight into the offline `bootstrap` decoder.
//!
//! Unlike the bladeRF1, the Airspy R2 covers VHF (24 MHz–1.8 GHz), so it can
//! reach ch7 (177 MHz) where NextGen TV often lives.
//!
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

use clap::Parser;
use num_complex::Complex32;
use rs_spy::{Airspy, IqConverter, RECOMMENDED_BUFFER_SIZE};

use bps::resample::RationalResampler;
use bps::SYSTEM_RATE;

/// Capture IQ from an Airspy (R2/Mini) to a 6.912 Msps SC16 file.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Output SC16 file.
    out: String,
    /// Capture duration in seconds.
    #[arg(default_value_t = 2.0)]
    seconds: f64,
    /// RX center frequency in Hz.
    #[arg(default_value_t = 527_000_000)]
    freq: u32,
    /// Sensitivity gain, 0-21.
    #[arg(default_value_t = 12)]
    gain: u8,
    /// Device sample-rate index (0 = highest).
    #[arg(default_value_t = 0)]
    rate_index: u8,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let path = &args.out;
    let seconds = args.seconds;
    let freq = args.freq;
    let gain = args.gain;
    let rate_index = args.rate_index;

    let dev = Airspy::open_first()?;
    let board = dev.board_id().unwrap_or(0xff);
    let rates = dev.supported_sample_rates()?;
    println!("Airspy board id {board}, supported IQ rates: {rates:?}");
    let r_iq = *rates.get(rate_index as usize).unwrap_or(&rates[0]);

    dev.set_freq(freq)?;
    dev.set_sample_rate(rate_index)?;
    dev.set_sensitivity_gain(gain)?;
    println!(
        "freq={:.3} MHz  iq_rate={:.3} Msps  sensitivity_gain={}",
        freq as f64 / 1e6,
        r_iq as f64 / 1e6,
        gain
    );
    if r_iq < SYSTEM_RATE {
        eprintln!(
            "WARNING: device IQ rate {:.2} Msps < ATSC system rate {:.3} Msps; the 6 MHz \
             channel won't be fully covered (edge aliasing).",
            r_iq as f64 / 1e6,
            SYSTEM_RATE as f64 / 1e6
        );
    }

    // Resampler from the device IQ rate to 6.912 Msps.
    let g = gcd(SYSTEM_RATE, r_iq);
    let (interp, decim) = ((SYSTEM_RATE / g) as usize, (r_iq / g) as usize);
    println!("resampling {r_iq} -> {SYSTEM_RATE} (interp {interp} / decim {decim})");
    let mut resampler = RationalResampler::new(interp, decim, 24);
    let mut iqc = IqConverter::new();
    // USB bulk transfers complete on a short packet, so `recv()` chunk lengths
    // aren't always a multiple of 8 bytes (4 reals). The IqConverter's Fs/4
    // rotation and even/odd I/Q assignment restart at each call's buffer start
    // with no phase state, so a single mis-aligned chunk flips I/Q parity for
    // the rest of the stream. Carry the sub-group remainder between chunks.
    let mut carry: Vec<u8> = Vec::new();

    // Put the device into RX (receiver) mode before streaming. Without this the
    // bulk endpoint produces no data, the streaming thread hits its consecutive
    // error limit and closes the channel, and the capture exits with 0 samples.
    dev.start_rx()?;

    // Async reader: background thread keeps the USB pipe full (no drops).
    let reader = dev.into_async_reader(8, RECOMMENDED_BUFFER_SIZE)?;
    let ctrl = reader.control_handle();

    // Buffer float IQ first, then auto-scale into SC16. The Airspy real→complex
    // path plus resampling produces peak amplitudes ~1e-3..1e-4 — far below the
    // conventional Q11 unit (2048 == 1.0) used by Pluto/bladeRF captures. A
    // fixed *2048 quantizer therefore rounds nearly every sample to zero and
    // offline decode sees silence even though the live float path works.
    let target_out: usize = (seconds * SYSTEM_RATE as f64) as usize;
    let mut buf: Vec<Complex32> = Vec::with_capacity(target_out);
    let start = Instant::now();

    while buf.len() < target_out && start.elapsed() < Duration::from_secs_f64(seconds + 3.0) {
        match reader.recv() {
            Some(Ok(bytes)) => {
                // bytes: little-endian u16 real samples (12-bit data in high bits).
                // Only convert whole 4-real (8-byte) groups so the Fs/4 rotation
                // and I/Q parity stay aligned; carry the remainder to next chunk.
                carry.extend_from_slice(&bytes);
                let aligned = carry.len() & !7;
                if aligned == 0 {
                    continue;
                }
                let mut reals: Vec<f32> = carry[..aligned]
                    .chunks_exact(2)
                    .map(|c| {
                        let v = u16::from_le_bytes([c[0], c[1]]);
                        (v as f32 - 32768.0) * (1.0 / 32768.0)
                    })
                    .collect();
                carry.drain(..aligned);
                // real -> complex IQ at the device rate (decimates 2:1 internally)
                let iq: Vec<Complex32> = iqc.process_to_complex(&mut reals);
                // resample to 6.912 Msps
                let res = resampler.process(&iq);
                let take = res.len().min(target_out - buf.len());
                buf.extend_from_slice(&res[..take]);
            }
            Some(Err(e)) => {
                eprintln!("stream error: {e}");
                break;
            }
            None => break,
        }
    }
    ctrl.stop();
    // Drain any buffered chunks so the streaming thread's blocking `tx.send()`
    // unblocks, observes the stop flag, and exits. Without this the thread stays
    // parked in send() (the consumer has stopped reading), and dropping `reader`
    // joins a thread that never finishes — the process hangs after the summary.
    while reader.recv().is_some() {}

    // Peak |I|/|Q| after skipping the first ~50 ms (resampler/converter settle).
    // Map that peak to ~1800/2048 of Q11 full scale so soft-decision FEC keeps
    // headroom for OFDM PAPR without crushing the noise floor to zero.
    let skip = ((SYSTEM_RATE as f64) * 0.05) as usize;
    let peak = buf
        .iter()
        .skip(skip.min(buf.len().saturating_sub(1)))
        .fold(0.0f32, |p, s| p.max(s.re.abs()).max(s.im.abs()));
    let scale = if peak > 1e-12 { 1800.0 / peak } else { 2048.0 };
    println!(
        "auto-scale: peak={peak:.6e} (after 50ms settle) → SC16 scale {scale:.1} (Q11 unit=2048)"
    );

    let mut out = BufWriter::with_capacity(1 << 22, File::create(path)?);
    let mut clipped = 0u64;
    for s in &buf {
        let i = (s.re * scale).round();
        let q = (s.im * scale).round();
        if i.abs() > 2047.0 || q.abs() > 2047.0 {
            clipped += 1;
        }
        let i = i.clamp(-2047.0, 2047.0) as i16;
        let q = q.clamp(-2047.0, 2047.0) as i16;
        out.write_all(&i.to_le_bytes())?;
        out.write_all(&q.to_le_bytes())?;
    }
    out.flush()?;

    let written = buf.len() as u64;
    let dropped = ctrl.dropped_chunks();
    println!(
        "wrote {} samples @6.912M ({:.1} MB) in {:.2}s; dropped USB chunks: {}; clipped IQ: {} ({:.4}%) -> {}",
        written,
        written as f64 * 4.0 / 1e6,
        start.elapsed().as_secs_f64(),
        dropped,
        clipped,
        100.0 * clipped as f64 / written.max(1) as f64,
        path
    );
    if dropped > 0 {
        eprintln!("NOTE: dropped chunks mean gaps; fine for bootstrap detection, less so for full L1.");
    }
    Ok(())
}
