//! Live IQ capture from a PlutoSDR / LibreSDR over libiio, into `Complex32`.
//!
//! The AD936x is a zero-IF quadrature transceiver delivering native complex IQ
//! at a programmable rate, so we set it directly to the ATSC 3.0 system rate
//! (6.912 Msps) — no resampling, no real→complex. Its 12-bit samples span ±2048
//! = the SC16_Q11 scale (2048 == 1.0) the decoder expects.
//!
//! Reaching VHF ch7 (177 MHz) needs firmware whose AD936x range is unlocked
//! (e.g. Tezuka, which reports the chip as `ad9361`).

use std::error::Error;

use industrial_io as iio;
use industrial_io::Direction;
use num_complex::Complex32;

use crate::SYSTEM_RATE;

/// The Pluto/LibreSDR USB-ethernet gadget's default IP — a stable fallback URI.
pub const DEFAULT_URI: &str = "ip:192.168.2.1";

/// RX gain control.
pub enum Gain {
    /// Slow-attack AGC (the device picks the gain).
    Auto,
    /// Fixed manual gain in dB.
    Manual(f64),
}

/// An opened Pluto/LibreSDR RX, retunable and capturable. Holds the control and
/// data channels (all reference-counted, so they keep the context alive).
pub struct Pluto {
    ctx: iio::Context,
    lo: iio::Channel,
    rx_ctrl: iio::Channel,
    rx: iio::Device,
    i_ch: iio::Channel,
    q_ch: iio::Channel,
    buf_samples: usize,
}

impl Pluto {
    /// Open the device at `uri` (e.g. `ip:192.168.2.1`, `usb:1.6.5`) and wire up
    /// the control (`ad9361-phy`) and data (`cf-ad9361-lpc`) channels.
    pub fn open(uri: &str) -> Result<Self, Box<dyn Error>> {
        let ctx = iio::Context::from_uri(uri)?;
        let phy = ctx
            .find_device("ad9361-phy")
            .ok_or("ad9361-phy not found (is this a Pluto/LibreSDR?)")?;
        let lo = phy
            .find_channel("altvoltage0", Direction::Output)
            .ok_or("no altvoltage0 (RX LO) channel")?;
        let rx_ctrl = phy
            .find_channel("voltage0", Direction::Input)
            .ok_or("no RX voltage0 control channel")?;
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
        // Several kernel buffers so the device keeps DMA'ing while the host
        // processes — otherwise the ADC FIFO overflows and drops samples, which
        // wrecks OFDM demod and sprays false bootstrap correlations.
        let _ = rx.set_num_kernel_buffers(8);
        Ok(Pluto { ctx, lo, rx_ctrl, rx, i_ch, q_ch, buf_samples: 1 << 16 })
    }

    /// Open at an explicit URI, or the stable default if `None`.
    pub fn open_default(uri: Option<&str>) -> Result<Self, Box<dyn Error>> {
        Self::open(uri.unwrap_or(DEFAULT_URI))
    }

    pub fn description(&self) -> String {
        self.ctx.description()
    }

    /// Set sample rate (Hz), analog RX bandwidth (Hz), and gain. Returns the
    /// device-reported (sampling_frequency, rf_bandwidth).
    pub fn configure(&self, rate: i64, bw: i64, gain: &Gain) -> Result<(i64, i64), Box<dyn Error>> {
        self.rx_ctrl.attr_write_int("sampling_frequency", rate)?;
        self.rx_ctrl.attr_write_int("rf_bandwidth", bw)?;
        match gain {
            Gain::Auto => self.rx_ctrl.attr_write_str("gain_control_mode", "slow_attack")?,
            Gain::Manual(g) => {
                self.rx_ctrl.attr_write_str("gain_control_mode", "manual")?;
                self.rx_ctrl.attr_write_float("hardwaregain", *g)?;
            }
        }
        let actual_rate = self.rx_ctrl.attr_read_int("sampling_frequency").unwrap_or(rate);
        let actual_bw = self.rx_ctrl.attr_read_int("rf_bandwidth").unwrap_or(bw);
        Ok((actual_rate, actual_bw))
    }

    /// Tune the RX LO to `freq` Hz. Returns the actual LO frequency. Errors if
    /// the firmware clamps the requested frequency (e.g. a locked VHF range).
    pub fn tune(&self, freq: i64) -> Result<i64, Box<dyn Error>> {
        self.lo
            .attr_write_int("frequency", freq)
            .map_err(|e| format!("set LO {freq} Hz failed ({e}); firmware may clamp VHF"))?;
        Ok(self.lo.attr_read_int("frequency").unwrap_or(freq))
    }

    /// `rssi` (dB below full scale; higher = weaker, ~90+ is noise floor) and
    /// `hardwaregain` (dB), if readable.
    pub fn signal_levels(&self) -> Option<(f64, f64)> {
        match (self.rx_ctrl.attr_read_float("rssi"), self.rx_ctrl.attr_read_float("hardwaregain")) {
            (Ok(r), Ok(g)) => Some((r, g)),
            _ => None,
        }
    }

    /// Capture `nsamples` interleaved i16 (I,Q,I,Q…) — exact device samples, for
    /// file output / clip analysis.
    pub fn capture_iq(&self, nsamples: usize) -> Result<Vec<i16>, Box<dyn Error>> {
        let mut buf = self.rx.create_buffer(self.buf_samples, false)?;
        let mut out: Vec<i16> = Vec::with_capacity(nsamples * 2);
        while out.len() < nsamples * 2 {
            buf.refill()?;
            let i_data: Vec<i16> = self.i_ch.read(&buf)?;
            let q_data: Vec<i16> = self.q_ch.read(&buf)?;
            let n = i_data.len().min(q_data.len());
            for k in 0..n {
                out.push(i_data[k]);
                out.push(q_data[k]);
                if out.len() >= nsamples * 2 {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Capture `nsamples` as `Complex32` at Q11 scale (2048 == 1.0) — drop-in for
    /// the decoder.
    pub fn capture(&self, nsamples: usize) -> Result<Vec<Complex32>, Box<dyn Error>> {
        let iq = self.capture_iq(nsamples)?;
        Ok(iq
            .chunks_exact(2)
            .map(|c| Complex32::new(c[0] as f32 / 2048.0, c[1] as f32 / 2048.0))
            .collect())
    }

    /// Samples for `secs` seconds at the ATSC system rate.
    pub fn nsamples(secs: f64) -> usize {
        (secs * SYSTEM_RATE as f64) as usize
    }
}
