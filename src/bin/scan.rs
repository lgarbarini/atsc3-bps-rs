//! Scan the UHF TV band for an ATSC 3.0 bootstrap, retuning a single open
//! device (no per-channel re-open / XB-300 re-attach — that wedges USB).
//!
//! Usage: scan [first_ch] [last_ch] [dwell_s] [gain_db]
//! Defaults: 14 36 0.3 30

use std::env;

use num_complex::Complex32;

use bps::detector::Detector;
use bps::device::BladeRf;
use bps::{uhf_channel_center, SYSTEM_RATE};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let first: u32 = args.get(1).map_or(14, |s| s.parse().unwrap());
    let last: u32 = args.get(2).map_or(36, |s| s.parse().unwrap());
    let dwell: f64 = args.get(3).map_or(0.3, |s| s.parse().unwrap());
    let gain: i32 = args.get(4).map_or(30, |s| s.parse().unwrap());

    let dev = BladeRf::open(None)?;
    println!("bladeRF {} | rate {} bw 6M gain {} dB", dev.serial()?, SYSTEM_RATE, gain);
    dev.set_sample_rate(SYSTEM_RATE)?;
    dev.set_bandwidth(6_000_000)?;
    match dev.enable_xb300_rx_lna() {
        Ok(()) => println!("XB-300 LNA enabled"),
        Err(e) => eprintln!("WARN: XB-300 {e}"),
    }
    dev.set_gain(gain)?;
    dev.sync_config_rx(16, 32_768, 8, 5_000)?;
    dev.enable_rx(true)?;

    // CFO grid for presence detection (±40 kHz covers a large VCTCXO offset).
    let cfos: Vec<f32> = (-20..=20).map(|k| k as f32 * 2000.0).collect();
    let det = Detector::new(cfos);

    let n_samps = (dwell * SYSTEM_RATE as f64) as usize;
    let chunk = 32_768usize;
    let mut iq = vec![0i16; chunk * 2];

    // The real discriminator is the accumulated relative-shift quality: a true
    // bootstrap gives hundreds, noise gives ~2. BSR==2 confirms a valid decode.
    println!("\n ch  freq(MHz)  rms   pk/med  acc_qual   signalling (valid if BSR=0x02)");
    println!(" ---  --------  -----  ------  --------   ------------------------------");
    let mut hits = Vec::new();
    for ch in first..=last {
        let f = uhf_channel_center(ch);
        dev.set_frequency(f)?;
        for _ in 0..((0.05 * SYSTEM_RATE as f64 / chunk as f64) as usize + 1) {
            dev.sync_rx(&mut iq, 5_000)?;
        }
        let mut sig = Vec::with_capacity(n_samps);
        while sig.len() < n_samps {
            dev.sync_rx(&mut iq, 5_000)?;
            for i in 0..chunk {
                sig.push(Complex32::new(iq[2 * i] as f32 / 2048.0, iq[2 * i + 1] as f32 / 2048.0));
            }
        }
        let rms = (sig.iter().map(|c| c.norm_sqr()).sum::<f32>() / sig.len() as f32).sqrt() * 2048.0;
        let a = det.process(&sig);
        let (mut sig_str, mut qmin, mut valid) = (String::new(), 0.0f32, false);
        if let Some((s, q, used)) = det.decode_accumulated(&a) {
            qmin = q.iter().cloned().fold(f32::INFINITY, f32::min);
            valid = s.signal[1] == 2 && s.signal[2] < 160 && qmin > 30.0;
            sig_str = format!(
                "sig0={:#04x} BSR={:#04x} pre={} (q{:.0},{} frm)",
                s.signal[0], s.signal[1], s.signal[2], qmin, used
            );
        }
        println!(
            " {:3}   {:4}    {:5.0}  {:6.1}  {:8.0}   {}{}",
            ch, f / 1_000_000, rms, a.peak_over_median, qmin, sig_str,
            if valid { "  <== BOOTSTRAP" } else { "" }
        );
        if valid {
            hits.push((ch, f, qmin));
        }
    }
    dev.enable_rx(false)?;

    println!();
    if hits.is_empty() {
        println!("No valid ATSC 3.0 bootstrap on channels {first}..={last}.");
    } else {
        println!("Bootstrap decoded on:");
        for (ch, f, q) in hits {
            println!("  ch {ch} ({} MHz)  acc_quality={:.0}", f / 1_000_000, q);
        }
    }
    Ok(())
}
