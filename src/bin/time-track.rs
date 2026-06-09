//! ATSC 3.0 BPS time-tracking tool.
//!
//! From a live LibreSDR/Pluto capture (streaming) or a recorded SC16 file, this:
//!   1. measures the **jitter** of the bootstrap-derived sample counter — how
//!      consistently consecutive bootstraps land on the fixed frame grid;
//!   2. measures the SDR sample-clock error (**ppm**) and, live, the **host
//!      clock offset** vs broadcast time, both from the L1-Detail TAI timestamps;
//!   3. writes a per-decoded-frame **CSV**.
//!
//! CSV columns: frame,p0_6912,dt_samp,dt_ns,tai_s,tai_ns,host_unix_ns,ppm,host_off_ms
//!
//! Live runs **streaming**: it captures a short `--window`, decodes it, and emits
//! rows immediately, looping until `--seconds` (0 = forever / Ctrl-C). No big
//! buffer-then-decode pass. ppm and jitter are computed *within* each window
//! (the inter-window decode gap breaks sample-counter continuity); host_off_ms
//! is absolute per frame and valid across windows.
//!
//! Note: host_unix_ns is stamped at each window's capture start, so host_off_ms
//! carries the SDR/USB buffering latency (~10 ms) as a systematic offset.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::Parser;
use num_complex::Complex32;

use bps::channel::channel_center_hz;
use bps::decode::{load_sc16, Decoder};
use bps::l1::TimeInfo;
use bps::pluto::{Gain, Pluto};
use bps::SYSTEM_RATE;

/// Track ATSC 3.0 BPS time: bootstrap-counter jitter, SDR ppm, host clock offset.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Channel to track (live), e.g. 7. Ignored with --file.
    #[arg(long, default_value_t = 7)]
    channel: u32,
    /// Total run time in seconds (0 = run forever until Ctrl-C). Live only.
    #[arg(long, default_value_t = 0.0)]
    seconds: f64,
    /// Per-iteration capture/decode window in seconds (live streaming).
    #[arg(long, default_value_t = 2.0)]
    window: f64,
    /// TAI−UTC leap-second offset for the host comparison (seconds).
    #[arg(long, default_value_t = 37)]
    tai_offset: i64,
    /// Manual RX gain in dB (omit for slow-attack AGC). Live only.
    #[arg(long)]
    gain: Option<f64>,
    /// Analog RX bandwidth in Hz. Live only.
    #[arg(long, default_value_t = 7_000_000)]
    bw: i64,
    /// libiio URI (default ip:192.168.2.1). Live only.
    #[arg(long)]
    uri: Option<String>,
    /// Offline: process a recorded SC16 file (no host-clock offset).
    #[arg(long)]
    file: Option<String>,
    /// Write the CSV here instead of stdout.
    #[arg(long)]
    out: Option<String>,
    /// Cap the strongest bootstrap candidates decoded per window (by CP lock).
    #[arg(long, default_value_t = 64)]
    max_peaks: usize,
}

/// (TAI seconds, sub-second nanoseconds) from an L1-Detail time field.
fn tai_parts(t: &TimeInfo) -> Option<(i64, i64)> {
    match *t {
        TimeInfo::Ns { sec, ms, us, ns } => {
            Some((sec as i64, ms as i64 * 1_000_000 + us as i64 * 1000 + ns as i64))
        }
        TimeInfo::Us { sec, ms, us } => Some((sec as i64, ms as i64 * 1_000_000 + us as i64 * 1000)),
        TimeInfo::Ms { sec, ms } => Some((sec as i64, ms as i64 * 1_000_000)),
        TimeInfo::NotIncluded => None,
    }
}

fn now_ns() -> i128 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as i128
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let dec = Decoder::new();

    let mut w: BufWriter<Box<dyn Write>> = BufWriter::new(match &args.out {
        Some(p) => Box::new(File::create(p)?),
        None => Box::new(std::io::stdout()),
    });
    writeln!(w, "frame,p0_6912,dt_samp,dt_ns,tai_s,tai_ns,host_unix_ns,ppm,host_off_ms")?;
    w.flush()?;
    let mut frame_idx = 0usize;

    // ---- offline: one window over the whole file ---------------------------
    if let Some(file) = &args.file {
        let sig = load_sc16(file, if args.seconds > 0.0 { args.seconds } else { 1e9 })?;
        eprintln!("file {file}: {:.2}s @6.912M", sig.len() as f64 / SYSTEM_RATE as f64);
        process_window(&dec, &sig, None, &args, &mut w, &mut frame_idx)?;
        return Ok(());
    }

    // ---- live: streaming windows -------------------------------------------
    let freq = channel_center_hz(args.channel)
        .ok_or_else(|| format!("channel {} is not a US TV RF channel", args.channel))?;
    let sdr = Pluto::open_default(args.uri.as_deref())?;
    eprintln!("device: {}", sdr.description());
    let gain = args.gain.map_or(Gain::Auto, Gain::Manual);
    let (rate, bw) = sdr.configure(SYSTEM_RATE as i64, args.bw, &gain)?;
    let lo = sdr.tune(freq)?;
    eprintln!(
        "ch{} {:.3} MHz  rate {:.3} Msps  bw {:.3} MHz  gain {}  window {:.1}s",
        args.channel,
        lo as f64 / 1e6,
        rate as f64 / 1e6,
        bw as f64 / 1e6,
        args.gain.map_or("AGC".into(), |g| format!("{g} dB")),
        args.window
    );
    let _ = sdr.capture(Pluto::nsamples(0.05))?; // settle after tune
    eprintln!("streaming — Ctrl-C to stop. CSV → {}", args.out.as_deref().unwrap_or("stdout"));

    let start = Instant::now();
    let nsamp = Pluto::nsamples(args.window);
    loop {
        if args.seconds > 0.0 && start.elapsed().as_secs_f64() >= args.seconds {
            break;
        }
        let host0 = now_ns();
        let sig = sdr.capture(nsamp)?;
        process_window(&dec, &sig, Some(host0), &args, &mut w, &mut frame_idx)?;
    }
    Ok(())
}

/// Acquire + decode one window, emit its CSV rows, and print a one-line summary
/// (jitter + ppm + host offset) to stderr. ppm/jitter are intra-window; resets
/// the dt baseline each call since sample-counter continuity breaks between
/// windows (the SDR drops samples during decode).
fn process_window<W: Write>(
    dec: &Decoder,
    sig: &[Complex32],
    host0: Option<i128>,
    args: &Args,
    w: &mut W,
    frame_idx: &mut usize,
) -> Result<(), Box<dyn Error>> {
    let mut boots: Vec<usize> = dec.acquire(sig).iter().map(|f| f.p0_6912).collect();
    boots.sort_unstable();

    let ps = dec.signaling(sig).map_or(110, |m| m.ps);
    let frames = dec.decode_all(sig, args.max_peaks, ps);
    let decoded: Vec<_> = frames.iter().filter(|f| f.ok()).collect();

    let sample_ns = 1e9 / SYSTEM_RATE as f64;
    let mut prev: Option<(usize, i128)> = None;
    let mut ppm_acc = Vec::new();
    let mut off_acc = Vec::new();
    for f in &decoded {
        let Some((tai_s, sub_ns)) = f.detail.as_ref().and_then(|d| tai_parts(&d.time)) else {
            continue;
        };
        let total_tai = tai_s as i128 * 1_000_000_000 + sub_ns as i128;
        let p0 = f.p0_6912;

        let (dt_samp, dt_ns, ppm) = match prev {
            Some((pp0, ptai)) => {
                let ds = p0 as i128 - pp0 as i128;
                let dn = total_tai - ptai;
                let ppm = if dn != 0 {
                    (ds as f64 * 1e9 / dn as f64 / SYSTEM_RATE as f64 - 1.0) * 1e6
                } else {
                    f64::NAN
                };
                if ppm.is_finite() && ppm.abs() < 50.0 {
                    ppm_acc.push(ppm);
                }
                (Some(ds), Some(dn), Some(ppm))
            }
            None => (None, None, None),
        };
        prev = Some((p0, total_tai));

        let (host_ns, host_off_ms) = match host0 {
            Some(h0) => {
                let host = h0 + (p0 as f64 * sample_ns) as i128;
                let bcast = (tai_s - args.tai_offset) as i128 * 1_000_000_000 + sub_ns as i128;
                let off = (host - bcast) as f64 / 1e6;
                off_acc.push(off);
                (Some(host), Some(off))
            }
            None => (None, None),
        };

        writeln!(
            w,
            "{},{p0},{},{},{tai_s},{sub_ns},{},{},{}",
            *frame_idx,
            dt_samp.map_or(String::new(), |v| v.to_string()),
            dt_ns.map_or(String::new(), |v| v.to_string()),
            host_ns.map_or(String::new(), |v| v.to_string()),
            ppm.map_or(String::new(), |v| format!("{v:.3}")),
            host_off_ms.map_or(String::new(), |v| format!("{v:.3}")),
        )?;
        *frame_idx += 1;
    }
    w.flush()?;

    // one-line stderr summary for this window.
    let jit = jitter_ns(&boots);
    let ppm = if ppm_acc.is_empty() { None } else { Some(median(&ppm_acc)) };
    let off = if off_acc.is_empty() { None } else { Some(median(&off_acc)) };
    let bsid = decoded
        .iter()
        .find_map(|f| f.detail.as_ref().and_then(|d| d.bsid))
        .map_or("-".into(), |b| format!("0x{b:04x}"));
    eprintln!(
        "  {} boots, {} decoded | BSID {bsid} | jitter {} | clock {} | host {}",
        boots.len(),
        decoded.len(),
        jit.map_or("-".into(), |(p, _)| format!("{p:.0} ns")),
        ppm.map_or("-".into(), |p| format!("{p:+.2} ppm")),
        off.map_or("-".into(), |o| format!("{o:+.1} ms")),
    );
    Ok(())
}

/// Median of a slice (clones + sorts; empty → 0).
fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

/// Bootstrap sample-counter jitter, returning (median_ns, p95_ns) of the gap
/// residuals vs the nearest integer multiple of the estimated frame period.
fn jitter_ns(p0s: &[usize]) -> Option<(f64, f64)> {
    if p0s.len() < 3 {
        return None;
    }
    let gaps: Vec<f64> = p0s.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let med = median(&gaps);
    let cluster: Vec<f64> = gaps.iter().copied().filter(|&g| g > 0.85 * med && g < 1.15 * med).collect();
    let period = if cluster.is_empty() { med } else { median(&cluster) };
    let mut res: Vec<f64> = gaps.iter().map(|&g| (g - (g / period).round() * period).abs()).collect();
    res.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let to_ns = |s: f64| s * 1e9 / SYSTEM_RATE as f64;
    Some((to_ns(res[res.len() / 2]), to_ns(res[(res.len() * 95 / 100).min(res.len() - 1)])))
}
