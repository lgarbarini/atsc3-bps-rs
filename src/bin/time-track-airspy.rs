//! ATSC 3.0 BPS time-tracking tool — **Airspy** live source.
//!
//! Same analysis as the `time-track` binary (bootstrap-counter jitter, SDR ppm,
//! and live host-clock offset vs broadcast TAI, with a per-decoded-frame CSV),
//! but the live source is an Airspy (R2/Mini) instead of a Pluto/LibreSDR. The
//! Airspy is a real-sampling SDR, so the live path converts the real USB stream
//! to complex IQ on the host (`IqConverter`) and resamples the device IQ rate to
//! the ATSC system rate (6.912 Msps) before decoding — identical to the
//! `airspy-capture` tool. The Airspy covers VHF, so it can reach ch7 (177 MHz).
//!
//! CSV columns: frame,p0_6912,dt_samp,dt_ns,tai_s,tai_ns,host_unix_ns,ppm,host_off_ms
//!
//! Live runs **streaming**: each iteration flushes the backlog buffered during
//! the previous decode, captures a fresh contiguous `--window`, decodes it, and
//! emits rows immediately, looping until `--seconds` (0 = forever / Ctrl-C). ppm
//! and jitter are computed *within* each window (the inter-window decode gap
//! breaks sample-counter continuity); host_off_ms is absolute per frame.
//!
//! Note: host_unix_ns is stamped at each window's capture start, so host_off_ms
//! carries the SDR/USB buffering latency as a systematic offset.

use std::collections::VecDeque;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::Parser;
use num_complex::Complex32;
use rs_spy::transport::{AsyncReadControlHandle, AsyncReadHandle};
use rs_spy::{Airspy, IqConverter, RECOMMENDED_BUFFER_SIZE};

use bps::channel::channel_center_hz;
use bps::decode::{load_sc16, Decoder};
use bps::l1::TimeInfo;
use bps::resample::RationalResampler;
use bps::SYSTEM_RATE;

/// Track ATSC 3.0 BPS time from an Airspy: jitter, SDR ppm, host clock offset.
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
    /// Airspy sensitivity gain, 0-21. Live only.
    #[arg(long, default_value_t = 12)]
    gain: u8,
    /// Airspy device sample-rate index (0 = highest). Live only.
    #[arg(long, default_value_t = 0)]
    rate_index: u8,
    /// Offline: process a recorded SC16 file (no host-clock offset).
    #[arg(long)]
    file: Option<String>,
    /// Write the CSV here instead of stdout.
    #[arg(long)]
    out: Option<String>,
    /// Cap the strongest bootstrap candidates decoded per window (by CP lock).
    #[arg(long, default_value_t = 64)]
    max_peaks: usize,
    /// Override preamble_structure byte (0–159) instead of auto-detecting from the
    /// bootstrap signaling. Use when signaling fails on weak/8K stations.
    /// e.g. 20 = 8K FFT GI-1024 mode 1, 110 = 32K FFT GI-1024 mode 1.
    #[arg(long)]
    ps: Option<u8>,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Live Airspy source: a background streaming thread feeds real USB samples
/// through a host real→complex converter and a rational resampler so the main
/// loop can pull contiguous complex windows at the ATSC system rate, mirroring
/// the `Pluto::capture` interface used by the sibling `time-track` tool.
struct AirspySource {
    reader: AsyncReadHandle,
    ctrl: AsyncReadControlHandle,
    iqc: IqConverter,
    resampler: RationalResampler,
    /// Resampled samples produced past the last window's request (carried over,
    /// but discarded whenever we flush the backlog at the start of a window).
    leftover: VecDeque<Complex32>,
    /// USB-chunk bytes that didn't fill a whole 4-real (8-byte) converter group,
    /// prepended to the next chunk. USB bulk transfers complete on a short packet
    /// so `recv()` chunk lengths aren't always a multiple of 8; the IqConverter's
    /// Fs/4 rotation (groups of 4 reals) and even/odd I/Q assignment restart at
    /// each call's buffer start with NO phase state, so a single mis-aligned
    /// chunk would flip I/Q parity for the entire rest of the stream (acquisition
    /// survives, but the OFDM/FEC decode then fails on every later window).
    carry: Vec<u8>,
    /// Wall-time one USB chunk represents at the live cadence; used to size the
    /// "caught up" latency test and to report how much backlog we drop.
    chunk_secs: Duration,
    /// recv() wall-time below which a chunk was already buffered (an instant
    /// channel pop, ~µs) vs. at/above which recv() had to *wait* for the device —
    /// meaning the channel ran dry and we've caught up to live. The flush doesn't
    /// feed() while draining, so a live recv blocks ~a full chunk_secs and this
    /// threshold has wide margin.
    live_threshold: Duration,
}

/// Backstop on how many chunks the per-window backlog flush will discard, so a
/// host that can't quite keep up with real time never loops forever.
const FLUSH_CAP: usize = 256;

impl AirspySource {
    fn open(freq: u32, gain: u8, rate_index: u8) -> Result<(Self, u32), Box<dyn Error>> {
        let dev = Airspy::open_first()?;
        let board = dev.board_id().unwrap_or(0xff);
        let rates = dev.supported_sample_rates()?;
        let r_iq = *rates.get(rate_index as usize).unwrap_or(&rates[0]);
        eprintln!("Airspy board id {board}, supported IQ rates: {rates:?}");

        dev.set_freq(freq)?;
        dev.set_sample_rate(rate_index)?;
        dev.set_sensitivity_gain(gain)?;

        // The USB stream delivers real samples at 2× the listed IQ rate; the
        // host IqConverter decimates 2:1, so the complex rate equals r_iq. The
        // chunk cadence is therefore RECOMMENDED_BUFFER_SIZE/2 reals over 2*r_iq.
        let real_chunk_samples = (RECOMMENDED_BUFFER_SIZE / 2) as f64;
        let chunk_secs = real_chunk_samples / (2.0 * r_iq as f64);

        let g = gcd(SYSTEM_RATE, r_iq);
        let (interp, decim) = ((SYSTEM_RATE / g) as usize, (r_iq / g) as usize);
        eprintln!("resampling {r_iq} -> {SYSTEM_RATE} (interp {interp} / decim {decim})");

        // Enable RX before handing the device to the streaming reader; without
        // it the bulk endpoint yields no data and the reader's thread exits.
        dev.start_rx()?;
        let reader = dev.into_async_reader(8, RECOMMENDED_BUFFER_SIZE)?;
        let ctrl = reader.control_handle();

        Ok((
            Self {
                reader,
                ctrl,
                iqc: IqConverter::new(),
                resampler: RationalResampler::new(interp, decim, 24),
                leftover: VecDeque::new(),
                carry: Vec::new(),
                chunk_secs: Duration::from_secs_f64(chunk_secs),
                // A buffered recv is an instant channel pop (~µs); a live recv
                // blocks ~a full chunk. Half a chunk cleanly separates them.
                live_threshold: Duration::from_secs_f64(chunk_secs * 0.5),
            },
            r_iq,
        ))
    }

    fn recv(&self) -> Result<Vec<u8>, Box<dyn Error>> {
        match self.reader.recv() {
            Some(Ok(b)) => Ok(b),
            Some(Err(e)) => Err(format!("airspy stream error: {e}").into()),
            None => Err("airspy stream closed".into()),
        }
    }

    /// Convert one USB chunk of little-endian u16 reals to resampled complex IQ
    /// at the system rate, advancing the converter/resampler filter state.
    fn feed(&mut self, bytes: &[u8]) -> Vec<Complex32> {
        // Only ever hand the converter whole 4-real (8-byte) groups so its Fs/4
        // rotation and I/Q parity stay aligned across short/odd USB transfers;
        // carry the 0..7-byte remainder to the next chunk (see `carry`).
        self.carry.extend_from_slice(bytes);
        let aligned = self.carry.len() & !7;
        if aligned == 0 {
            return Vec::new();
        }
        let mut reals: Vec<f32> = self.carry[..aligned]
            .chunks_exact(2)
            .map(|c| (u16::from_le_bytes([c[0], c[1]]) as f32 - 32768.0) * (1.0 / 32768.0))
            .collect();
        self.carry.drain(..aligned);
        let iq = self.iqc.process_to_complex(&mut reals);
        self.resampler.process(&iq)
    }

    /// Drain (and DROP) the backlog the previous decode let pile up so the next
    /// window is contiguous LIVE data. We deliberately discard stale data rather
    /// than decode it: a window that splices pre- and post-drop samples is a
    /// gappy patchwork the OFDM/FEC decode fails on wholesale, so falling behind
    /// must cost dropped time, never decode ability. Returns the wall-time of
    /// buffered data discarded.
    ///
    /// "Caught up to live" = two consecutive chunks whose recv() blocked for
    /// ~a chunk (the channel ran dry). We do NOT feed() the dropped chunks — only
    /// recv() and discard — for two reasons: (1) resampling data we're about to
    /// throw away is pure waste, and feed() being ~half the chunk cadence makes
    /// draining a backlog take ~2× as many iterations (it produces fresh chunks
    /// while we drain), so we'd discard far more live data than necessary; (2)
    /// without feed() in the loop, a live recv() blocks the FULL chunk_secs, so
    /// the buffered-vs-live test has wide margin. Skipping feed() leaves the
    /// IqConverter/resampler unfed across the gap — only a ~tens-of-samples filter
    /// transient at the window's very start, long before any bootstrap. I/Q
    /// alignment is unaffected: capture()'s feed() always consumes whole 4-real
    /// groups via `carry`, so dropping whole chunks never shifts the parity.
    /// Requiring two slow recvs in a row keeps a lone scheduling hiccup from
    /// ending the flush early. Bounded by FLUSH_CAP.
    fn flush_backlog(&mut self) -> Result<Duration, Box<dyn Error>> {
        self.leftover.clear();
        let mut discarded = 0usize;
        let mut live_streak = 0u32;
        for _ in 0..FLUSH_CAP {
            let t = Instant::now();
            let _ = self.recv()?;
            if t.elapsed() >= self.live_threshold {
                live_streak += 1;
                if live_streak >= 2 {
                    break;
                }
            } else {
                discarded += 1;
                live_streak = 0;
            }
        }
        Ok(self.chunk_secs.mul_f64(discarded as f64))
    }

    /// Flush the stale backlog, then capture a fresh contiguous window of
    /// `nsamp` system-rate complex samples. Returns the host-clock timestamp
    /// (ns since the Unix epoch) stamped at the window's start, and the wall-time
    /// of backlog dropped to resync.
    fn capture(&mut self, nsamp: usize) -> Result<(i128, Vec<Complex32>, Duration), Box<dyn Error>> {
        let dropped = self.flush_backlog()?;
        let host0 = now_ns();
        let mut out: Vec<Complex32> = Vec::with_capacity(nsamp + (1 << 16));
        while out.len() < nsamp {
            let bytes = self.recv()?;
            out.extend(self.feed(&bytes));
        }
        out.truncate(nsamp);
        Ok((host0, out, dropped))
    }
}

impl Drop for AirspySource {
    fn drop(&mut self) {
        // Signal the streaming thread and drain so its blocking send unblocks,
        // letting the reader's own Drop join the thread instead of hanging.
        self.ctrl.stop();
        while self.reader.recv().is_some() {}
    }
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

    // ---- live: streaming windows from the Airspy ---------------------------
    let freq = channel_center_hz(args.channel)
        .ok_or_else(|| format!("channel {} is not a US TV RF channel", args.channel))?;
    let (mut src, r_iq) = AirspySource::open(freq as u32, args.gain, args.rate_index)?;
    eprintln!(
        "ch{} {:.3} MHz  iq_rate {:.3} Msps  gain {}  window {:.1}s",
        args.channel,
        freq as f64 / 1e6,
        r_iq as f64 / 1e6,
        args.gain,
        args.window
    );
    eprintln!(
        "streaming — Ctrl-C to stop. CSV → {}",
        args.out.as_deref().unwrap_or("stdout")
    );

    let start = Instant::now();
    let nsamp = (args.window * SYSTEM_RATE as f64) as usize;
    loop {
        if args.seconds > 0.0 && start.elapsed().as_secs_f64() >= args.seconds {
            break;
        }
        let (host0, sig, dropped) = src.capture(nsamp)?;
        // Each window drops the in-flight backlog that piled up during the prior
        // decode (~the USB queue depth) — that's the normal streaming gap. Only
        // warn when the drop is large enough to mean the host can't keep up with
        // real time even while flushing (feed() slower than the chunk cadence).
        if dropped >= Duration::from_millis(500) {
            eprintln!(
                "  ⚠ host can't keep up with real time — dropped ~{:.0} ms to resync",
                dropped.as_secs_f64() * 1e3
            );
        }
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

    let ps = args.ps.unwrap_or_else(|| match dec.signaling(sig) {
        Some(m) => m.ps,
        None => {
            eprintln!("  [signaling failed — using ps=110 fallback, try --ps <value>]");
            110
        }
    });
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
