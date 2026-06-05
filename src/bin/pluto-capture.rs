//! Capture IQ from a PlutoSDR / LibreSDR (over libiio) to a 6.912 Msps SC16 file.
//!
//! The AD936x is a quadrature (zero-IF) transceiver: it delivers *native complex*
//! IQ at a programmable rate. So unlike `airspy-capture` (real sampling -> host
//! real->complex + rational resample) or the bladeRF path, we set the device
//! directly to the ATSC 3.0 system rate (6.912 Msps) and there is NO resampling
//! and NO real->complex conversion. Its 12-bit samples already span +/-2048, i.e.
//! the SC16_Q11 scale (2048 == 1.0) the offline `bootstrap` decoder expects, so
//! the output drops straight in.
//!
//! Reaching VHF ch7 (177 MHz) requires firmware whose AD936x range is unlocked
//! (e.g. Tezuka, which reports the chip as `ad9361`). A stock Pluto clamped to
//! `ad9363a` floors the LO at 325 MHz and will reject 177 MHz.
//!
//! Output format: interleaved little-endian i16 pairs (I,Q,I,Q,...), the same
//! layout `capture`/`airspy-capture` write and `bootstrap` reads.
//!
//! Usage:
//!   pluto-capture <out.sc16> [seconds] [freq_hz] [gain_db|auto] [uri] [bw_hz]
//! Defaults: 2.0 s, 177 MHz (ch7), auto gain (slow_attack AGC), auto device,
//! 7 MHz analog bandwidth (flat across the full 6 MHz channel's carriers).

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use industrial_io as iio;
use industrial_io::Direction;

use bps::SYSTEM_RATE;

/// US VHF RF channel 7 occupies 174-180 MHz; center = 177 MHz.
const CH7_CENTER_HZ: i64 = 177_000_000;

/// The Pluto/LibreSDR USB-ethernet gadget always presents this IP, so it is a
/// stable default — unlike the `usb:1.N.5` URI, whose bus number changes on every
/// re-enumeration.
const DEFAULT_NET_URI: &str = "ip:192.168.2.1";

/// Pick a context URI: explicit arg wins; otherwise scan USB and take the first
/// AD936x-looking device (Pluto/LibreSDR); failing that, fall back to the stable
/// network URI. The plain `Context::new()` would open the *host's* local IIO
/// (laptop sensors), never the SDR, so we must scan or use a URI.
///
/// Note: the USB scan is empty on libiio >= 0.25 because `libiio-sys` calls the
/// removed `iio_create_scan_context` API; the network fallback covers that, and
/// you can always pass an explicit `usb:1.N.5` / `ip:HOST` URI.
fn resolve_uri(explicit: Option<&str>) -> String {
    if let Some(u) = explicit {
        return u.to_string();
    }
    if let Ok(scan) = iio::ScanContext::new_usb() {
        for (uri, descr) in scan.iter() {
            let d = descr.to_lowercase();
            if d.contains("pluto") || d.contains("libre") || d.contains("ad936") {
                println!("found {uri}  ({descr})");
                return uri;
            }
        }
    }
    println!("USB scan empty; falling back to {DEFAULT_NET_URI}");
    DEFAULT_NET_URI.to_string()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: {} <out.sc16> [seconds] [freq_hz] [gain_db|auto] [uri] [bw_hz]",
            args[0]
        );
        std::process::exit(2);
    }
    let path = &args[1];
    let seconds: f64 = args.get(2).map_or(2.0, |s| s.parse().unwrap());
    let freq: i64 = args.get(3).map_or(CH7_CENTER_HZ, |s| s.parse().unwrap());
    let gain_arg = args.get(4).map_or_else(|| "auto".to_string(), |s| s.clone());
    // Analog RX bandwidth. Default 7 MHz (not 6): the AD9361 baseband filter is
    // only flat to ~0.8·(BW/2), so a 6 MHz setting attenuates the outer carriers
    // (±2.4–2.92 MHz) of the 5.83 MHz-wide signal. 7 MHz keeps the passband flat
    // across all data carriers. Raise the risk of adjacent ch8 ingress if it's
    // active locally; pass a smaller value to tighten.
    let bw: i64 = args.get(6).map_or(7_000_000, |s| s.parse().unwrap());

    let uri = resolve_uri(args.get(5).map(String::as_str));
    let ctx = iio::Context::from_uri(&uri)?;
    println!("context: {}", ctx.description());

    // ---- control plane: ad9361-phy -----------------------------------------
    let phy = ctx
        .find_device("ad9361-phy")
        .ok_or("ad9361-phy not found (is this a Pluto/LibreSDR?)")?;

    // RX LO lives on the altvoltage0 *output* channel.
    let lo = phy
        .find_channel("altvoltage0", Direction::Output)
        .ok_or("no altvoltage0 (RX LO) channel")?;
    lo.attr_write_int("frequency", freq)
        .map_err(|e| format!("set LO {freq} Hz failed ({e}); firmware may clamp VHF"))?;

    // RX baseband config lives on the voltage0 *input* channel.
    let rx_ctrl = phy
        .find_channel("voltage0", Direction::Input)
        .ok_or("no RX voltage0 control channel")?;
    rx_ctrl.attr_write_int("sampling_frequency", SYSTEM_RATE as i64)?;
    rx_ctrl.attr_write_int("rf_bandwidth", bw)?;
    if gain_arg == "auto" {
        rx_ctrl.attr_write_str("gain_control_mode", "slow_attack")?;
    } else {
        let g: f64 = gain_arg.parse().map_err(|_| "gain must be a dB number or 'auto'")?;
        rx_ctrl.attr_write_str("gain_control_mode", "manual")?;
        rx_ctrl.attr_write_float("hardwaregain", g)?;
    }

    let actual_rate = rx_ctrl.attr_read_int("sampling_frequency").unwrap_or(SYSTEM_RATE as i64);
    let actual_lo = lo.attr_read_int("frequency").unwrap_or(freq);
    let actual_bw = rx_ctrl.attr_read_int("rf_bandwidth").unwrap_or(bw);
    println!(
        "freq={:.3} MHz  rate={:.3} Msps  bw={:.3} MHz  gain={}",
        actual_lo as f64 / 1e6,
        actual_rate as f64 / 1e6,
        actual_bw as f64 / 1e6,
        gain_arg
    );
    if actual_rate as u32 != SYSTEM_RATE {
        eprintln!(
            "WARNING: device locked rate {:.3} Msps != ATSC system rate {:.3} Msps",
            actual_rate as f64 / 1e6,
            SYSTEM_RATE as f64 / 1e6
        );
    }

    // ---- data plane: cf-ad9361-lpc (RX ADC), I=voltage0 Q=voltage1 ----------
    let rx = ctx
        .find_device("cf-ad9361-lpc")
        .ok_or("cf-ad9361-lpc (RX ADC) not found")?;
    let i_ch = rx
        .find_channel("voltage0", Direction::Input)
        .ok_or("no RX I channel (voltage0)")?;
    let q_ch = rx
        .find_channel("voltage1", Direction::Input)
        .ok_or("no RX Q channel (voltage1)")?;
    i_ch.enable();
    q_ch.enable();

    // Give the device several kernel buffers so it keeps DMA'ing while the host
    // is busy writing to disk. Without this, the single refill->process->write
    // loop serializes USB transfer and processing, the on-device ADC FIFO
    // overflows during processing, and dropped samples create discontinuities
    // that wreck OFDM demod (and spray false bootstrap correlations).
    let _ = rx.set_num_kernel_buffers(8);

    let buf_samples = 1 << 16; // samples per refill
    let mut buf = rx.create_buffer(buf_samples, false)?;

    let target: u64 = (seconds * actual_rate as f64) as u64;
    let mut out = BufWriter::with_capacity(1 << 22, File::create(path)?);
    let mut written: u64 = 0;
    let mut clipped: u64 = 0; // I/Q components railed at +/-2047 (12-bit full scale)
    // Preallocated interleave scratch: index-fill (no per-sample Vec growth) then
    // one bulk write — keeps per-buffer processing well under the refill period.
    let mut iq: Vec<i16> = vec![0i16; buf_samples * 2];
    let start = Instant::now();

    while written < target {
        buf.refill()?;
        let i_data: Vec<i16> = i_ch.read(&buf)?;
        let q_data: Vec<i16> = q_ch.read(&buf)?;
        let n = i_data.len().min(q_data.len());
        for k in 0..n {
            iq[2 * k] = i_data[k];
            iq[2 * k + 1] = q_data[k];
        }
        let take = n.min((target - written) as usize);
        for &v in &iq[..take * 2] {
            if v >= 2047 || v <= -2047 {
                clipped += 1;
            }
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(iq.as_ptr() as *const u8, take * 4) };
        out.write_all(bytes)?;
        written += take as u64;
    }
    out.flush()?;

    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "wrote {} samples ({:.1} MB) in {:.2}s -> {}",
        written,
        written as f64 * 4.0 / 1e6,
        elapsed,
        path
    );

    // Signal-level hint: AD9361 `rssi` is dB *below* full scale (higher == weaker;
    // ~90+ dB is the noise floor). In AGC, `hardwaregain` pinned near max also
    // means "nothing there". Surfacing both makes a dead/loose antenna obvious.
    if let (Ok(rssi), Ok(gain)) = (
        rx_ctrl.attr_read_float("rssi"),
        rx_ctrl.attr_read_float("hardwaregain"),
    ) {
        let hint = if rssi > 85.0 {
            "  <-- looks like NOISE FLOOR; check antenna / signal"
        } else {
            ""
        };
        println!("signal: rssi={rssi:.0} dB (lower=stronger)  hardwaregain={gain:.0} dB{hint}");
    }

    // Clipping check: OFDM has ~12 dB peak-to-average, so even modest clipping
    // distorts the strongest frames and breaks their FEC. Anything above ~0.05%
    // is worth lowering the gain for (more headroom).
    let clip_pct = 100.0 * clipped as f64 / (written as f64 * 2.0).max(1.0);
    if clip_pct > 0.05 {
        let suggest = match gain_arg.as_str() {
            "auto" => "set a MANUAL gain ~6-8 dB below the AGC value above".to_string(),
            g => format!("lower the manual gain (currently {g} dB) by ~6 dB"),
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
