# atsc3-bps-rs

An ATSC 3.0 Broadcast Positioning System (BPS) time receiver written in Rust.

ATSC 3.0 (NextGen TV) stations can broadcast a TAI timestamp with nanosecond
resolution in every frame's Layer 1 signaling. `atsc3-bps-rs` recovers it from live SDR
samples or a recorded capture: it finds the A/321 bootstrap, demodulates the
preamble, FEC-decodes L1-Basic and L1-Detail, and prints the time.

## Features

- Bootstrap acquisition by cyclic-prefix autocorrelation, with no carrier offset
  search
- Bootstrap signaling decode, used to select the preamble configuration
- 8K, 16K and 32K preamble OFDM demodulation, including multi-symbol preambles,
  with maximum-ratio combining
- L1-Basic and L1-Detail FEC: LDPC (rates 3/15 and 6/15), BCH and CRC-32
- L1-Detail time (seconds, ms, µs, ns) and Broadcast Stream ID (BSID)
- Channel scanning, and time tracking with CSV output (bootstrap jitter, SDR
  sample clock error, host clock offset)
- Offline decoding of recorded captures

## Quick start

Building requires a stable Rust toolchain and the libiio development package
(`libiio-dev` on Debian and Ubuntu). The sample captures are stored with
[Git LFS](https://git-lfs.com).

```sh
git clone https://github.com/lgarbarini/atsc3-bps-rs
cd atsc3-bps-rs
git lfs pull
cargo build --release
./target/release/preamble captures/ch14_airspy.sc16
```

The output includes a per-frame table with the broadcast time, followed by the
decoded L1 fields:

```text
frame  p0(6.912M)   gi_corr   cp   L1B   TAI time (s.ms.us.ns)        Δ frame
-----  ----------   -------  ----  ---   --------------------------   -------
   0        80000      0.88  0.88   ok   1785222182.415.111.111       -
```

The time is TAI. Subtract the current TAI−UTC offset (37 s) to get Unix time.

## Hardware

| SDR | Tools | Notes |
|---|---|---|
| Airspy R2 / Mini | `airspy-capture`, `scan-airspy`, `time-track-airspy` | Covers VHF and UHF. Uses the pure-Rust `rs-spy` driver. |
| PlutoSDR / LibreSDR | `pluto-capture`, `scan`, `time-track` | Over libiio. VHF needs firmware that unlocks the AD936x tuning range. |
| bladeRF 1 with XB-300 | `capture` | Cannot reach VHF channels. Needs `--features bladerf` and libbladeRF. |

## Tools

Run any tool with `cargo run --release --bin <name> -- <args>`. All of them
accept `--help`.

| Tool | Purpose |
|---|---|
| `preamble` | Decode L1-Basic, L1-Detail and time from a capture |
| `bootstrap` | Bootstrap detection and diagnostics (`decode`, `selftest`, `cfoscan`, `synthfile`) |
| `scan`, `scan-airspy` | Find ATSC 3.0 stations across a channel range and decode their time |
| `time-track`, `time-track-airspy` | Track broadcast time continuously and write CSV |
| `airspy-capture`, `pluto-capture`, `capture` | Record IQ to a file |

```sh
# Scan VHF-high and a few UHF channels with an Airspy
cargo run --release --bin scan-airspy -- 7-13,30-36

# Track channel 7 with a Pluto, writing CSV
cargo run --release --bin time-track -- --channel 7 > clock.csv

# Record 2 seconds at 177 MHz, then decode it
cargo run --release --bin airspy-capture -- ch7.sc16 2 177000000
cargo run --release --bin preamble -- ch7.sc16

# bladeRF capture
cargo run --release --features bladerf --bin capture -- out.sc16 2 527000000
```

The Pluto tools connect to `ip:192.168.2.1` unless `--uri` says otherwise.

### Capture format

Interleaved little-endian `i16` I/Q pairs at 6.912 Msps, with 2048 representing
full scale (SC16 Q11).

### CSV columns

`frame,p0_6912,dt_samp,dt_ns,tai_s,tai_ns,host_unix_ns,ppm,host_off_ms`

The host timestamp is taken when each capture window starts, so `host_off_ms`
includes SDR and USB latency.

## Limitations

- L1 FEC modes 1 to 3 (QPSK) are implemented. Modes 4 to 7 (higher-order QAM)
  are not.
- Over-the-air decoding has been exercised on a small number of stations. The
  included captures cover a 16K preamble (L1-Basic mode 3) and an 8K preamble
  (mode 1).
- The BSID is only parsed for single-RF, single-subframe configurations.
- Data PLPs are not decoded, so BPS data packets (transmitter position, clock
  error) are not recovered.
- Timestamps are decoded but not used to discipline a clock. Host clock
  comparisons are limited by SDR buffering latency.
- Weak or multipath-affected signals may show bootstraps but fail L1 decoding. A
  better antenna usually helps.

## Library layout

The `bps` library crate is in `src/`:

| Module | Contents |
|---|---|
| `detector`, `bootstrap` | Acquisition and A/321 signaling |
| `ofdm` | Preamble demodulation, plus a modulator for tests |
| `fec::ldpc`, `l1` | LDPC and the L1-Basic / L1-Detail codecs |
| `decode` | The end-to-end pipeline |
| `resample`, `channel` | Rational resampler and US channel frequencies |
| `pluto`, `device` | Pluto and bladeRF drivers |

## Tests

```sh
cargo test --release
```

The regression tests decode the two over-the-air captures in `captures/`.

## Credits

- [gr-atsc3](https://github.com/drmpeg/gr-atsc3) by Ron Economos, an ATSC 3.0
  transmitter for GNU Radio. The LDPC and interleaver tables, pilot tables,
  signal construction and L1 encoder here are ported from or modeled on it.
- The ATSC standards
  [A/321](https://www.atsc.org/wp-content/uploads/2025/08/A321-2025-07-System-Discovery-and-Signaling.pdf)
  (system discovery and signaling) and
  [A/322](https://www.atsc.org/wp-content/uploads/2026/06/A322-2026-06-Physical-Layer-Protocol.pdf)
  (physical layer protocol).
- [RustFFT](https://github.com/ejmahler/RustFFT), `rs-spy`, `industrial-io` and
  `bladerf-sys`.
- Much of the DSP and FEC code was written with Anthropic's Claude, and tested
  against over-the-air captures.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE). Portions are derived from gr-atsc3,
Copyright Ron Economos, under the same license.
