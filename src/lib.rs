//! ATSC 3.0 BPS receiver DSP library.
//!
//! Goal: from bladeRF IQ at the ATSC 3.0 6 MHz system rate (6.912 Msps),
//! detect the A/321 bootstrap, decode its signaling, demodulate the preamble,
//! and recover the L1-Detail time information used for broadcast positioning.

pub mod bootstrap;
pub mod channel;
pub mod decode;
pub mod detector;
pub mod fec;
pub mod l1;
pub mod ofdm;
#[cfg(feature = "bladerf")]
pub mod device;
pub mod pluto;
pub mod resample;

/// Center frequency (Hz) of US UHF TV RF channel `ch` (14..=36 post-repack).
/// Channel 14 = 470–476 MHz (center 473); each channel is 6 MHz wide.
pub fn uhf_channel_center(ch: u32) -> u64 {
    473_000_000 + 6_000_000 * (ch as u64 - 14)
}

/// ATSC 3.0 system sample rate for a 6 MHz channel (A/322): 6.912 Msps.
/// The bootstrap is generated at 6.144 Msps then resampled by 9/8 to this rate,
/// at which the 8k/16k/32k FFTs and guard intervals are all integer samples.
pub const SYSTEM_RATE: u32 = 6_912_000;

/// US TV channel 23 occupies 524–530 MHz; center = 527 MHz (KQCA, Sacramento).
pub const CH23_CENTER_HZ: u64 = 527_000_000;

// ---- A/321 bootstrap structural constants (from gr-atsc3 ground truth) -----

/// Bootstrap is generated/processed at 6.144 Msps before the 9/8 resample.
pub const BOOTSTRAP_RATE: u32 = 6_144_000;
/// Bootstrap inner FFT size (subcarrier spacing = 6.144e6 / 2048 = 3 kHz).
pub const BOOTSTRAP_FFT: usize = 2048;
/// Zadoff-Chu sequence length and root.
pub const ZC_LEN: usize = 1499;
pub const ZC_ROOT: i64 = 137;
/// Number of bootstrap symbols.
pub const NUM_BOOTSTRAP_SYMBOLS: usize = 4;
/// Time-domain partial lengths appended/prepended to the A part.
pub const B_SIZE: usize = 504;
pub const C_SIZE: usize = 520;
/// One bootstrap symbol = A + B + C samples at the bootstrap rate.
pub const BOOTSTRAP_SYMBOL_LEN: usize = BOOTSTRAP_FFT + B_SIZE + C_SIZE; // 3072
/// PN sequence LFSR seed (16-bit), poly taps at 0,1,14,15,16.
pub const PN_SEED: u16 = 0x19d;
