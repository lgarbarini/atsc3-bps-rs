//! Thin safe-ish wrapper over `bladerf-sys` for a bladeRF1 + XB-300 RX path.
//!
//! The published `bladerf` crate is a thin wrapper over this same `-sys` crate
//! but exposes no XB-300 expansion API and hides the raw device pointer, so it
//! cannot enable the amplifier our antenna is wired through. We therefore drive
//! libbladeRF directly here.

use std::ffi::{CStr, CString};
use std::os::raw::c_void;
use std::ptr;

use bladerf_sys::*;

/// RX channel 0. `BLADERF_CHANNEL_RX(0)` expands to `((0 << 1) | 0)` == 0.
const CHANNEL_RX0: bladerf_channel = 0;

pub struct BladeRf {
    dev: *mut bladerf,
}

#[derive(Debug)]
pub struct Error {
    pub code: i32,
    pub ctx: &'static str,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = unsafe {
            CStr::from_ptr(bladerf_strerror(self.code))
                .to_string_lossy()
                .into_owned()
        };
        write!(f, "{}: {} (code {})", self.ctx, msg, self.code)
    }
}
impl std::error::Error for Error {}

fn check(code: i32, ctx: &'static str) -> Result<(), Error> {
    if code >= 0 {
        Ok(())
    } else {
        Err(Error { code, ctx })
    }
}

impl BladeRf {
    /// Open the first available device (or a specific identifier string).
    pub fn open(identifier: Option<&str>) -> Result<Self, Error> {
        let mut dev: *mut bladerf = ptr::null_mut();
        let cstr = identifier.map(|s| CString::new(s).unwrap());
        let id_ptr = cstr.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        unsafe {
            check(bladerf_open(&mut dev, id_ptr), "bladerf_open")?;
        }
        Ok(BladeRf { dev })
    }

    pub fn serial(&self) -> Result<String, Error> {
        // bladerf_get_serial wants a caller buffer of at least 33 bytes.
        let mut buf = [0i8; 33];
        unsafe {
            check(bladerf_get_serial(self.dev, buf.as_mut_ptr()), "get_serial")?;
            Ok(CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
        }
    }

    pub fn set_frequency(&self, hz: u64) -> Result<(), Error> {
        unsafe { check(bladerf_set_frequency(self.dev, CHANNEL_RX0, hz), "set_frequency") }
    }

    /// Returns the actual sample rate the hardware locked to.
    pub fn set_sample_rate(&self, sps: u32) -> Result<u32, Error> {
        let mut actual = 0u32;
        unsafe {
            check(
                bladerf_set_sample_rate(self.dev, CHANNEL_RX0, sps, &mut actual),
                "set_sample_rate",
            )?;
        }
        Ok(actual)
    }

    /// Returns the actual bandwidth the hardware locked to.
    pub fn set_bandwidth(&self, hz: u32) -> Result<u32, Error> {
        let mut actual = 0u32;
        unsafe {
            check(
                bladerf_set_bandwidth(self.dev, CHANNEL_RX0, hz, &mut actual),
                "set_bandwidth",
            )?;
        }
        Ok(actual)
    }

    /// Overall RX gain in dB (libbladeRF maps this across LNA/VGA1/VGA2).
    pub fn set_gain(&self, db: i32) -> Result<(), Error> {
        unsafe { check(bladerf_set_gain(self.dev, CHANNEL_RX0, db), "set_gain") }
    }

    // ---- XB-300 amplifier board -------------------------------------------

    /// Attach the XB-300, route the TRX port to RX, and enable the RX LNA.
    pub fn enable_xb300_rx_lna(&self) -> Result<(), Error> {
        unsafe {
            check(
                bladerf_expansion_attach(self.dev, bladerf_xb_BLADERF_XB_300),
                "expansion_attach(XB-300)",
            )?;
            check(
                bladerf_xb300_set_trx(self.dev, bladerf_xb300_trx_BLADERF_XB300_TRX_RX),
                "xb300_set_trx(RX)",
            )?;
            check(
                bladerf_xb300_set_amplifier_enable(
                    self.dev,
                    bladerf_xb300_amplifier_BLADERF_XB300_AMP_LNA,
                    true,
                ),
                "xb300_enable(LNA)",
            )?;
        }
        Ok(())
    }

    // ---- streaming ---------------------------------------------------------

    pub fn enable_rx(&self, enable: bool) -> Result<(), Error> {
        unsafe { check(bladerf_enable_module(self.dev, CHANNEL_RX0, enable), "enable_module") }
    }

    /// Configure the synchronous RX interface with SC16_Q11 samples.
    pub fn sync_config_rx(
        &self,
        num_buffers: u32,
        buffer_size: u32,
        num_transfers: u32,
        timeout_ms: u32,
    ) -> Result<(), Error> {
        unsafe {
            check(
                bladerf_sync_config(
                    self.dev,
                    bladerf_channel_layout_BLADERF_RX_X1,
                    bladerf_format_BLADERF_FORMAT_SC16_Q11,
                    num_buffers,
                    buffer_size,
                    num_transfers,
                    timeout_ms,
                ),
                "sync_config",
            )
        }
    }

    /// Receive `buf.len()/2` complex samples as interleaved i16 (I,Q,I,Q,...).
    pub fn sync_rx(&self, buf: &mut [i16], timeout_ms: u32) -> Result<(), Error> {
        let n_samples = (buf.len() / 2) as u32;
        unsafe {
            check(
                bladerf_sync_rx(
                    self.dev,
                    buf.as_mut_ptr() as *mut c_void,
                    n_samples,
                    ptr::null_mut(),
                    timeout_ms,
                ),
                "sync_rx",
            )
        }
    }
}

impl Drop for BladeRf {
    fn drop(&mut self) {
        unsafe {
            if !self.dev.is_null() {
                let _ = bladerf_enable_module(self.dev, CHANNEL_RX0, false);
                bladerf_close(self.dev);
            }
        }
    }
}
