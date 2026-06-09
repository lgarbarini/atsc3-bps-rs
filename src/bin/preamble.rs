//! Decode the ATSC 3.0 preamble (L1-Basic + L1-Detail, which carries the BPS
//! time) from a captured 6.912 Msps SC16 file.
//!
//! Acquires every bootstrap by cyclic-prefix autocorrelation, then per frame
//! locates the preamble OFDM symbol, CFO-corrects, demodulates (32K/GI-1024),
//! and FEC-decodes L1-Basic then L1-Detail. The per-frame TAI time should
//! advance by one frame period each decoded row.

use std::time::Instant;

use clap::Parser;

use bps::decode::{load_sc16, Decoder};
use bps::l1::TimeInfo;

/// Decode L1-Basic / L1-Detail (BPS time) from a recorded SC16 capture.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Input SC16 file (interleaved LE i16 I/Q at 6.912 Msps).
    file: String,
    /// Seconds of the capture to search.
    #[arg(default_value_t = 2.0)]
    seconds: f64,
    /// Cap the strongest bootstrap candidates processed (by CP-lock metric).
    #[arg(long, default_value_t = 64)]
    max_peaks: usize,
}

fn fmt_time(t: &TimeInfo) -> String {
    match *t {
        TimeInfo::Ns { sec, ms, us, ns } => format!("{sec}.{ms:03}.{us:03}.{ns:03}"),
        TimeInfo::Us { sec, ms, us } => format!("{sec}.{ms:03}.{us:03}"),
        TimeInfo::Ms { sec, ms } => format!("{sec}.{ms:03}"),
        TimeInfo::NotIncluded => "-".into(),
    }
}

/// Total nanoseconds of a timestamp (for the frame-to-frame delta).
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
    let args = Args::parse();

    let t = Instant::now();
    let sig = load_sc16(&args.file, args.seconds)?;
    let t_load = t.elapsed().as_secs_f64();
    println!("loaded {} samples ({:.3}s @6.912M)", sig.len(), sig.len() as f64 / 6.912e6);

    let dec = Decoder::new();
    let t = Instant::now();
    let ps = dec.signaling(&sig).map_or(110, |m| m.ps);
    let frames = dec.decode_all(&sig, args.max_peaks, ps);
    let t_proc = t.elapsed().as_secs_f64();
    if frames.is_empty() {
        println!("no bootstrap detected.");
        return Ok(());
    }
    println!("found {} bootstrap frame(s)\n", frames.len());

    let mut first_full = true;
    let mut prev_ns: Option<i128> = None;
    let mut n_ok = 0usize;

    println!("frame  p0(6.912M)   gi_corr   cp   L1B   TAI time (s.ms.us.ns)        Δ frame");
    println!("-----  ----------   -------  ----  ---   --------------------------   -------");
    for (fi, f) in frames.iter().enumerate() {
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
            "{fi:>4}   {:>10}   {:>7.2}  {:>4.2}  {l1ok:>3}   {tstr:<27}  {delta}",
            f.p0_6912, f.gi, f.acq
        );

        if first_full {
            if let (Some(l1), Some(d)) = (&f.l1b, &f.detail) {
                first_full = false;
                println!("\n--- frame {fi} full L1 ---\n{l1:#?}\n{d:#?}\n");
                println!("frame  p0(6.912M)   gi_corr   cp   L1B   TAI time (s.ms.us.ns)        Δ frame");
                println!("-----  ----------   -------  ----  ---   --------------------------   -------");
            }
        }
    }

    println!("\n{n_ok}/{} frames decoded L1-Basic+L1-Detail.", frames.len());
    if n_ok >= 2 {
        println!("(Δ frame should be ~constant = the frame period; jitter reflects time-field resolution.)");
    }
    println!("timing: load {t_load:.1}s  detect+decode {t_proc:.1}s");
    Ok(())
}
