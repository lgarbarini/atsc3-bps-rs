# bps-rx — ATSC 3.0 Broadcast Positioning (BPS) receiver

A from-scratch Rust receiver for the **ATSC 3.0 bootstrap → preamble → L1
signaling** chain, built to recover the **L1-Detail timing field** (`L1D_time`:
TAI `tv_sec` + ms/µs/ns) that ATSC 3.0 *Broadcast Positioning System* stations
transmit. Given IQ at the 6.912 Msps system rate (live from an SDR or a recorded
`.sc16` file) it detects the A/321 bootstrap, demodulates the 32K preamble OFDM
symbol, FEC-decodes L1-Basic and L1-Detail, and prints the broadcast time.

The reference station this was developed against is **US VHF channel 7
(177 MHz)**, `preamble_structure = 110` (32K FFT / GI 1/32 / L1 FEC mode 1).

---

## Status at a glance

- ✅ Full chain works end-to-end on real over-the-air captures: bootstrap →
  preamble OFDM → L1-Basic → L1-Detail → TAI time. Decoded times across frames
  advance by exact integer multiples of the 246.444 ms frame period (independent
  cross-check that the decode is correct).
- ✅ Detection uses cyclic-prefix **autocorrelation** (the method real ATSC 3.0
  receivers use) directly in the native 6.912 Msps stream — CFO-blind, fast, and
  robust to multipath false alarms.
- ⚠️ Decode **yield is signal/antenna-limited**: clean captures decode most
  frames; weak/multipath captures detect bootstraps fine but decode few L1
  frames. The big lever is the antenna, not the code (see
  [Outstanding work](#outstanding-work-bugs--improvements)).
- Only the **32K / GI-1024** preamble mode is wired for on-air decode (8K/GI-192
  exists for tests). Other FFT/GI/FEC modes need their config tables ported.

---

## Architecture

All processing happens at one of two sample rates:

- **`SYSTEM_RATE = 6.912 Msps`** — the ATSC 3.0 6 MHz system rate. The whole
  preamble/L1 chain and the live detector run here.
- **`BOOTSTRAP_RATE = 6.144 Msps`** — the rate the A/321 bootstrap is *defined*
  at (FFT-2048, 3 kHz spacing). Used by the offline ZC-signaling decoder.

### Library (`src/`, crate name `bps`)

| module | responsibility |
|---|---|
| `lib.rs` | crate constants (`SYSTEM_RATE`, `BOOTSTRAP_*`, ZC/PN params) |
| `channel.rs` | US TV channel ↔ center frequency (ch 2–36) + range parsing (`"7-13"`, `"7,9,11"`) |
| `bootstrap.rs` | A/321 bootstrap: ZC/PN reference generation, cyclic-shift signaling decode, synthesis |
| `detector.rs` | bootstrap **acquisition**: CP autocorrelation (`acquire_6912` native, `process` 6.144), ZC fine-sync + signaling (`decode_frame`/`decode_accumulated`), CFO sweep diagnostic |
| `ofdm.rs` | preamble OFDM demod: CP removal, FFT, pilot channel estimation + interpolation, **MRC** equalization, frequency de-interleave (8K and 32K), + a matching modulator for round-trip tests |
| `fec/ldpc.rs` | ATSC3 short-frame LDPC (N=16200, rate 3/15), sparse Tanner graph + normalized min-sum BP decoder with early termination |
| `l1.rs` | L1-Basic / L1-Detail codecs: scramble + BCH-168 + LDPC + group-interleave + repeat/puncture + QPSK, and the field layouts incl. the `TimeInfo` time fields |
| `decode.rs` | **high-level pipeline**: `Decoder` ties detector+ofdm+fec together. `decode_all`, `first_ok`, `acquire`, `decode_one`, `load_sc16`. Returns `DecodedFrame { p0_6912, acq, gi, cfo, l1b, detail }` |
| `pluto.rs` | reusable live capture from a Pluto/LibreSDR over libiio: `open`/`configure`/`tune`/`capture`/`capture_iq`/`signal_levels` |
| `device.rs` | bladeRF1 + XB-300 control (VHF-incapable; see notes) |
| `resample.rs` | polyphase rational resampler (e.g. 8/9 for 6.912↔6.144) |

### The decode pipeline (native 6.912 Msps, no resample)

```
IQ 6.912 Msps
   │  Detector::acquire_6912  — delay-2304 CP autocorrelation
   │     • one plateau per bootstrap symbol (CFO from the correlation phase)
   │     • symbol-0 found by the unique 4023-sample symbol0→symbol1 CP spacing
   ▼  NativeFrame { p0_6912, cfo_hz, metric }
   │  Decoder::decode_one
   │     • locate the preamble OFDM symbol by guard-interval correlation
   │     • CFO-correct, OFDM demod (32K/GI-1024) with MRC equalization
   │     • decode L1-Basic (LDPC+BCH+CRC32), then L1-Detail from the same cells
   ▼  DecodedFrame → L1Detail::time  (TAI seconds + ms/µs/ns)
```

Two design choices that matter for yield (both validated this far):

- **Autocorrelation acquisition**, not a ZC matched filter over a CFO grid. The
  bootstrap's parts B/C are frequency-shifted cyclic extensions of part A, so a
  delay-and-correlate detector finds frames with no CFO search and produces one
  broad plateau per symbol instead of a sharp peak per multipath echo (the old
  matched filter emitted hundreds of echo false-alarms and missed faded frames).
- **MRC (matched-filter) equalization**, not zero-forcing. ZF (`·conj(h)/|h|²`)
  amplifies noise on deep-fade carriers; with fixed-scale LLRs those poison the
  LDPC block. MRC (`·conj(h)`) leaves faded carriers low-confidence — the correct
  soft value for a min-sum decoder.

---

## Building

```sh
cargo build --release
cargo test  --release        # 17 lib tests (FEC, OFDM round-trips, channel map, …)
```

Dependencies for the live SDR tools: `libiio` (`libiio-dev`/`libiio-utils`).
The bladeRF and Airspy capture bins additionally need `libbladeRF` / nusb access.

---

## Binaries & how to run

Run with `cargo run --release --bin <name> -- <args>`, or call the built binary in
`target/release/`. All bins use `--help`.

### `preamble` — offline L1 decode (the main decoder)
Decodes L1-Basic/L1-Detail from a recorded capture and prints a per-frame table
with the TAI time and the frame-to-frame delta.
```sh
preamble <file.sc16> [seconds] [--max-peaks N]
preamble ../files/ch7_3_4_clean.sc16 10
```

### `scan` — find ATSC 3.0 across a channel range, decode the time
Per channel: capture one `--secs` window, detect bootstraps, and — only if a
bootstrap is present — decode L1 from that **same** buffer. Empty channels cost
just the capture. Live (retunes the SDR) or `--file` for offline.
```sh
scan [channels] [--secs S] [--min-bootstraps N] [--gain dB] [--bw Hz] [--uri URI] [--file F]
scan 7-13 --uri ip:192.168.1.140            # live, scan VHF-high
scan 7 --secs 10 --uri ip:192.168.1.140     # dwell longer on one channel
scan --file ../files/ch7_newant2.sc16 --secs 10
```

### `time-track` — BPS time tracking → CSV
Measures bootstrap-counter **jitter**, SDR **ppm**, and (live) **host clock
offset** vs broadcast, emitting one CSV row per decoded frame. Live mode
**streams**: it captures a short `--window`, decodes it, emits rows immediately,
and loops until `--seconds` (0 = forever). `--file` runs one-shot.
```
CSV: frame,p0_6912,dt_samp,dt_ns,tai_s,tai_ns,host_unix_ns,ppm,host_off_ms
```
```sh
time-track --channel 7 --uri ip:192.168.1.140 > clock.csv   # live, streaming
time-track --file ../files/ch7_3_4_clean.sc16 --seconds 4
```
Notes: `--tai-offset` (default 37) is TAI−UTC for the host comparison; ppm/jitter
are computed within each window; `host_off_ms` carries ~10 ms of SDR/USB capture
latency as a systematic offset.

### `pluto-capture` — record IQ from a Pluto/LibreSDR
```sh
pluto-capture <out.sc16> [seconds] [freq_hz] [--gain dB] [--uri URI] [--bw Hz]
pluto-capture /tmp/ch7.sc16 10 177000000 --gain 36 --uri ip:192.168.1.140
```
Prints post-capture `rssi` and a **clipping %** warning (OFDM has ~12 dB PAPR, so
even mild clipping breaks FEC — back the gain off if it warns).

### `bootstrap` — offline bootstrap detector + diagnostics (subcommands)
```sh
bootstrap decode <file.sc16> [seconds]     # detect + decode signaling (6.144 ZC path)
bootstrap selftest [snr_db]                # synthesize a known bootstrap and recover it
bootstrap cfoscan <file.sc16> [seconds]    # CFO sweep (find a large uncalibrated offset)
bootstrap synthfile <out.sc16> [snr] [cfo] # write a synthetic capture
```

### `capture` (bladeRF1+XB-300) / `airspy-capture` (Airspy R2/Mini)
Other capture front-ends writing the same SC16 format.
```sh
capture <out.sc16> [seconds] [freq_hz] [gain_db] [--rate Hz]
airspy-capture <out.sc16> [seconds] [freq_hz] [gain 0-21] [rate_index]
```

### SC16 format
All captures/decoders use interleaved little-endian `i16` pairs (I,Q,I,Q,…) at
Q11 scale (2048 == 1.0), 6.912 Msps — the layout `bladeRF-cli`/GNU Radio expect.

---

## Hardware notes (LibreSDR / ch7)

- Reaching VHF ch7 (177 MHz) needs firmware whose AD936x range is unlocked —
  the unit runs **Tezuka** firmware (reports the chip as `ad9361`, full range).
  Stock Pluto firmware clamps the LO floor at 325 MHz.
- The Pluto/LibreSDR outputs native complex IQ at exactly 6.912 Msps → **no
  resampling, no real→complex** on capture.
- **Throughput**: USB-ethernet / plain USB can't sustain 6.912 Msps and drops
  samples (garbage decode). A direct **GbE** link, or the USB streaming backend,
  is drop-free. Dropped-sample regions show up clearly in `time-track`'s ppm
  column as huge per-interval outliers.
- **Gain**: manual ~34–38 dB is the sweet spot; AGC tends to clip OFDM peaks on
  fades (watch `pluto-capture`'s clipping %).
- The **bladeRF1+XB-300 cannot tune below ~237.5 MHz**, so it can't reach VHF
  ch 2–13 — use the LibreSDR/Airspy for VHF.

---

## Outstanding work / bugs & improvements

Things known/discussed but not yet done:

1. **Decode yield is signal-limited.** Weak/multipath captures detect plenty of
   bootstraps but decode few L1 frames. Ruled out as causes (by testing): CFO,
   raw SNR, channel-estimate density. Remaining cause = frequency-selective
   fading / multipath. **Biggest lever is the antenna** (directional VHF-high
   Yagi, line-of-sight, LNA) — not the DSP. A better channel estimator
   (DFT/time-domain windowing instead of linear pilot interpolation) is the next
   code-side improvement to try.
2. **`time-track` jitter period mis-estimates on weak signals.** When most frames
   are missed (e.g. ~8 of ~40 detected per 10 s), most bootstrap gaps are
   *multiples* of the frame period, so the period estimate can lock onto 2×/3×
   (739/985 ms instead of 246.444 ms), making the jitter residuals meaningless.
   Fix = detect more bootstraps (antenna), or a GCD-style period estimator.
3. **Host clock offset has ~10 ms uncertainty.** `host_unix_ns` is stamped at
   each capture window's start, so SDR/USB buffering latency shows up as a
   systematic offset. ppm (frame-to-frame) and jitter are unaffected. Hardware
   timestamping would tighten the absolute host offset.
4. **Decode is the throughput bottleneck.** Per failing candidate it runs 3
   CFO attempts × (32K demod + LDPC). Wins already applied: native-domain
   detection (no resample), removed the redundant timing sweep, precomputed LDPC
   slot maps, early-exit `first_ok` for scan. Further ideas: parallelize
   candidates, a cheaper pre-reject before full FEC, or fewer LDPC iterations.
5. **Only 32K/GI-1024 (preamble_structure 110) is wired for on-air decode.**
   `scan` now decodes the bootstrap `preamble_structure` and **warns** when a
   station uses an unsupported mode (e.g. "8K FFT, GI 192, L1 FEC mode 1 —
   UNSUPPORTED"), so it no longer masquerades as a weak 32K signal — but it still
   can't *decode* those. Actually decoding 8K/16K (or other FEC modes) needs the
   per-mode `OfdmConfig` carrier/pilot/cell tables (8K/GI-192 is partially there)
   plus L1 FEC modes 2–5, ported from gr-atsc3 (`pilotgenerator` /
   `freqinterleaver` / `params`). Bootstrap *detection* is config-independent, so
   no station is ever missed at the detection stage.
6. **Live paths under-tested.** `scan`/`time-track`/`pluto-capture` mirror the
   proven capture flow but have had limited end-to-end hardware validation; the
   offline `--file` paths are well-exercised against the reference captures.
7. **Two compiler warnings** remain (`l1.rs`: unused `npunc` binding, unused
   `L1Detail::time_flag`) — harmless, not yet cleaned up.

---

## Repository context

Sibling reference repos in the workspace are ground truth, not dependencies:
`gr-atsc3` (drmpeg, TX-only — ZC/PN/cyclic-shift construction and L1 bit layout),
`dtv-utils`, `libatsc3_2` (app-layer only, no RF PHY). Reference captures live in
`../files/*.sc16`.
