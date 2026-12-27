//! ATSC 3.0 L1-Basic and L1-Detail FEC chains (A/322 §6) — encoder port + inverse.
//!
//! Both use BCH-168 + LDPC short-frame (N=16200) + group interleave + repetition
//! + puncturing + QPSK (FEC mode 1, the common, most-robust L1 mode). The chain
//! is shared via [`Fec`]/[`FecParams`]; L1-Basic and L1-Detail differ only in the
//! shortening/group table index and the repeat/puncture formulas, plus the
//! signalling field layout. Ported faithfully from gr-atsc3 (V&V-verified) so the
//! decoder is validated by exact round-trip.

use num_complex::Complex32;

use crate::fec::ldpc::{Ldpc, Ldpc6_15, K, K6, N};

const BCH_PARITY: usize = 168;
const CRC_POLY: u32 = 0x0021_0801;

// shortening_table[0..5] / group_table[0..5]  (from A/322 / gr-atsc3)
const SHORT0: [usize; 9]  = [4, 1, 5, 2, 8, 6, 0, 7, 3];                    // L1-Basic all modes
const SHORT1: [usize; 9]  = [7, 8, 5, 4, 1, 2, 6, 3, 0];                    // L1-Detail mode 1
const SHORT2: [usize; 9]  = [6, 1, 7, 8, 0, 2, 4, 3, 5];                    // L1-Detail mode 2
const SHORT3: [usize; 18] = [0, 12, 15, 13, 2, 5, 7, 9, 8, 6, 16, 10, 14, 1, 17, 11, 4, 3]; // mode 3
const SHORT4: [usize; 18] = [0, 15, 5, 16, 17, 1, 6, 13, 11, 4, 7, 12, 8, 14, 2, 3, 9, 10]; // mode 4
const SHORT5: [usize; 18] = [2, 4, 5, 17, 9, 7, 1, 6, 15, 8, 10, 14, 16, 0, 11, 13, 12, 3]; // mode 5

const GROUP0: [usize; 36] = [20, 23, 25, 32, 38, 41, 18, 9, 10, 11, 31, 24, 14, 15, 26, 40, 33, 19, 28, 34, 16, 39, 27, 30, 21, 44, 43, 35, 42, 36, 12, 13, 29, 22, 37, 17];
const GROUP1: [usize; 36] = [16, 22, 27, 30, 37, 44, 20, 23, 25, 32, 38, 41, 9, 10, 17, 18, 21, 33, 35, 14, 28, 12, 15, 19, 11, 24, 29, 34, 36, 13, 40, 43, 31, 26, 39, 42];
const GROUP2: [usize; 36] = [9, 31, 23, 10, 11, 25, 43, 29, 36, 16, 27, 34, 26, 18, 37, 15, 13, 17, 35, 21, 20, 24, 44, 12, 22, 40, 19, 32, 38, 41, 30, 33, 14, 28, 39, 42];
const GROUP3: [usize; 27] = [19, 37, 30, 42, 23, 44, 27, 40, 21, 34, 25, 32, 29, 24, 26, 35, 39, 20, 18, 43, 31, 36, 38, 22, 33, 28, 41];
const GROUP4: [usize; 27] = [20, 35, 42, 39, 26, 23, 30, 18, 28, 37, 32, 27, 44, 43, 41, 40, 38, 36, 34, 33, 31, 29, 25, 24, 22, 21, 19];
const GROUP5: [usize; 27] = [19, 37, 33, 26, 40, 43, 22, 29, 24, 35, 44, 31, 27, 20, 21, 39, 25, 42, 34, 18, 32, 38, 23, 30, 28, 36, 41];

/// FEC parameters per L1 mode.
struct FecParams {
    short: &'static [usize],
    group: &'static [usize],
    nbch: usize,    // LDPC K: K (3240, rate 3/15) or K6 (6480, rate 6/15)
    modbits: usize, // bits per symbol: 2=QPSK, 4=16QAM, 6=64QAM
    /// Returns (nrepeat, npunctemp) given (nouter, nbch).
    rep_punct: fn(usize, usize) -> (usize, usize),
}

fn rp_basic1(_no: usize, _nb: usize) -> (usize, usize) { (3672, 9360)  }
fn rp_basic2(_no: usize, _nb: usize) -> (usize, usize) { (0,    11460) }
fn rp_basic3(_no: usize, _nb: usize) -> (usize, usize) { (0,    12360) }
fn rp_basic4(_no: usize, _nb: usize) -> (usize, usize) { (0,    12292) }
fn rp_basic5(_no: usize, _nb: usize) -> (usize, usize) { (0,    12350) }
fn rp_det1(no: usize, nb: usize) -> (usize, usize) { (2 * ((61 * no) / 16) - 508, (7 * (nb - no)) / 2) }
fn rp_det2(no: usize, nb: usize) -> (usize, usize) { (0, 2 * (nb - no) + 6036) }
fn rp_det3(no: usize, nb: usize) -> (usize, usize) { (0, (11 * (nb - no)) / 16 + 4653) }
fn rp_det4(no: usize, nb: usize) -> (usize, usize) { (0, (29 * (nb - no)) / 32 + 3200) }
fn rp_det5(no: usize, nb: usize) -> (usize, usize) { (0, (3  * (nb - no)) / 4  + 4284) }

fn basic_params(fec_mode: u8) -> FecParams {
    let (modbits, rp): (usize, fn(usize, usize) -> (usize, usize)) = match fec_mode {
        1 => (2, rp_basic1),
        2 => (2, rp_basic2),
        3 => (2, rp_basic3),
        4 => (4, rp_basic4),
        5 => (6, rp_basic5),
        _ => (2, rp_basic1),
    };
    FecParams { short: &SHORT0, group: &GROUP0, nbch: K, modbits, rep_punct: rp }
}

fn detail_params(fec_mode: u8) -> FecParams {
    match fec_mode {
        1 => FecParams { short: &SHORT1, group: &GROUP1, nbch: K,  modbits: 2, rep_punct: rp_det1 },
        2 => FecParams { short: &SHORT2, group: &GROUP2, nbch: K,  modbits: 2, rep_punct: rp_det2 },
        3 => FecParams { short: &SHORT3, group: &GROUP3, nbch: K6, modbits: 2, rep_punct: rp_det3 },
        4 => FecParams { short: &SHORT4, group: &GROUP4, nbch: K6, modbits: 4, rep_punct: rp_det4 },
        5 => FecParams { short: &SHORT5, group: &GROUP5, nbch: K6, modbits: 6, rep_punct: rp_det5 },
        _ => detail_params(1),
    }
}

fn qpsk() -> [Complex32; 4] {
    let s = 1.0 / 2f32.sqrt();
    [
        Complex32::new(s, s),
        Complex32::new(-s, s),
        Complex32::new(s, -s),
        Complex32::new(-s, -s),
    ]
}

// ----------------------------------------------------------------------------
// Bit I/O
// ----------------------------------------------------------------------------
struct BitWriter {
    bits: Vec<u8>,
}
impl BitWriter {
    fn new() -> Self {
        BitWriter { bits: Vec::new() }
    }
    fn put(&mut self, val: u64, n: u32) {
        for i in (0..n).rev() {
            self.bits.push(((val >> i) & 1) as u8);
        }
    }
    fn pad_to(&mut self, nbits: usize) {
        while self.bits.len() < nbits {
            self.bits.push(0);
        }
    }
}
struct BitReader<'a> {
    bits: &'a [u8],
    pos: usize,
}
impl<'a> BitReader<'a> {
    fn new(bits: &'a [u8]) -> Self {
        BitReader { bits, pos: 0 }
    }
    fn get(&mut self, n: u32) -> u64 {
        let mut v = 0u64;
        for _ in 0..n {
            v = (v << 1) | self.bits[self.pos] as u64;
            self.pos += 1;
        }
        v
    }
    /// Bounds-checked read: `None` if fewer than `n` bits remain (so a
    /// variable-length parse can fail gracefully instead of panicking).
    fn try_get(&mut self, n: u32) -> Option<u64> {
        if self.pos + n as usize > self.bits.len() {
            return None;
        }
        Some(self.get(n))
    }
}

// ----------------------------------------------------------------------------
// Shared FEC engine
// ----------------------------------------------------------------------------
pub struct Fec {
    ldpc:  Ldpc,
    ldpc6: Ldpc6_15,
    fm: Vec<u8>,
    bch_g: Vec<u8>,
}

impl Fec {
    pub fn new() -> Self {
        Fec { ldpc: Ldpc::new(), ldpc6: Ldpc6_15::new(), fm: fm_randomize(), bch_g: bch_generator() }
    }

    /// Encode a byte-aligned message (signalling bits + 32-bit CRC already
    /// appended) into cells. Supports QPSK (modes 1-3); panics for higher modes.
    fn encode_message(&self, msg_in: &[u8], p: &FecParams) -> Vec<Complex32> {
        assert_eq!(p.modbits, 2, "encode_message: only QPSK (modes 1-3) implemented");
        let offset_bits = msg_in.len();
        assert_eq!(offset_bits % 8, 0, "message must be byte-aligned");
        let mut msg = msg_in.to_vec();
        self.scramble(&mut msg);
        let parity = self.bch_encode(&msg);
        let nouter = offset_bits + BCH_PARITY;

        let (npad, padbits) = shorten_layout(nouter, p.nbch);
        let mut info = vec![0x55u8; p.nbch];
        zero_shortening(&mut info, p.short, npad, padbits, 0);
        place(&mut info, &msg);
        place(&mut info, &parity);

        let cw = if p.nbch == K { self.ldpc.encode(&info) } else { self.ldpc6.encode(&info) };

        // group interleave (group entries are absolute codeword group indices)
        let mut t = vec![0u8; N];
        t[..p.nbch].copy_from_slice(&cw[..p.nbch]);
        for (j, &blk) in p.group.iter().enumerate() {
            t[p.nbch + j * 360..p.nbch + j * 360 + 360]
                .copy_from_slice(&cw[blk * 360..blk * 360 + 360]);
        }

        let (numbits, _npunc, nrepeat, main) = sizes(nouter, p);
        let out_len = p.nbch + nrepeat + main;
        let mut out = vec![0u8; out_len];
        out[..p.nbch].copy_from_slice(&t[..p.nbch]);
        out[p.nbch..p.nbch + nrepeat].copy_from_slice(&t[p.nbch..p.nbch + nrepeat]);
        out[p.nbch + nrepeat..out_len].copy_from_slice(&t[p.nbch..p.nbch + main]);

        // zero removal
        zero_shortening(&mut out, p.short, npad, padbits, 0x55);
        let mut comp: Vec<u8> = out.iter().take(p.nbch).copied().filter(|&v| v != 0x55).collect();
        let count = comp.len();
        comp.extend_from_slice(&out[p.nbch..p.nbch + (numbits - count)]);

        // block interleaver + QPSK (2 columns)
        let rows = comp.len() / 2;
        let qp = qpsk();
        let (c1, c2) = comp.split_at(rows);
        (0..rows).map(|j| qp[((c1[j] << 1) | c2[j]) as usize]).collect()
    }

    /// Decode cells back to the descrambled message bits (incl. CRC),
    /// or `None` if the CRC fails or the mode is not yet implemented (modbits!=2).
    /// `msg_bits` is the message length (signalling bits + 32-bit CRC).
    fn decode_message(&self, cells: &[Complex32], p: &FecParams, msg_bits: usize) -> Option<Vec<u8>> {
        if p.modbits != 2 {
            return None; // 16QAM / 64QAM not yet implemented
        }
        let nouter = msg_bits + BCH_PARITY;
        let (numbits, _npunc, nrepeat, main) = sizes(nouter, p);
        let rows = numbits / 2;
        if cells.len() < rows {
            return None;
        }
        // QPSK demap → bit LLRs (+ve ⇒ bit 0): b0=imag (c1), b1=real (c2).
        // Adaptive scale: for unit-amplitude cells, RMS≈1 → scale≈4 is the
        // usual 2/σ² with σ²≈0.5. Real EQ leaves residual gain/noise; estimate
        // σ² from scatter about the QPSK square so heavily punctured mode-3
        // L1D (CH14: only ~900 of 9720 parity bits on air) still has usable LLRs.
        let mut mean_e = 0.0f32;
        for c in cells.iter().take(rows) {
            mean_e += c.re.abs() + c.im.abs();
        }
        mean_e /= (2 * rows) as f32;
        let amp = mean_e.max(1e-3);
        // Soft noise: mean squared residual from ±amp
        let mut noise = 0.0f32;
        for c in cells.iter().take(rows) {
            let er = c.re.abs() - amp;
            let ei = c.im.abs() - amp;
            noise += er * er + ei * ei;
        }
        noise = (noise / (2 * rows) as f32).max(1e-4);
        let scale = (2.0 * amp / noise).clamp(1.0, 32.0);
        let mut llr = vec![0.0f32; numbits];
        for j in 0..rows {
            llr[j] = cells[j].im * scale;
            llr[rows + j] = cells[j].re * scale;
        }

        let (npad, padbits) = shorten_layout(nouter, p.nbch);
        let mut shortened = vec![false; p.nbch];
        mark_shortening(&mut shortened, p.short, npad, padbits);

        let big = 1e6f32;
        let mut info_llr = vec![0.0f32; p.nbch];
        let mut idx = 0usize;
        for i in 0..p.nbch {
            if shortened[i] {
                info_llr[i] = big;
            } else {
                info_llr[i] = llr[idx];
                idx += 1;
            }
        }
        let parity_stream = &llr[nouter..];

        // undo repetition + puncturing
        let pbits = N - p.nbch;
        let mut grouped = vec![0.0f32; pbits];
        for k in 0..nrepeat {
            grouped[k] += parity_stream[k];
        }
        for k in 0..main {
            grouped[k] += parity_stream[nrepeat + k];
        }

        // undo group interleave
        let mut par_llr = vec![0.0f32; pbits];
        for (j, &blk) in p.group.iter().enumerate() {
            for k in 0..360 {
                par_llr[blk * 360 - p.nbch + k] = grouped[j * 360 + k];
            }
        }

        let mut full = vec![0.0f32; N];
        full[..p.nbch].copy_from_slice(&info_llr);
        full[p.nbch..].copy_from_slice(&par_llr);
        // Heavily punctured L1D mode 3 (6/15) needs more BP work than mode-1 L1B.
        let max_iters = if p.nbch == K6 { 200 } else { 100 };
        let (hard, syn, sw) = if p.nbch == K {
            let (hard, syn) = self.ldpc.decode(&full, max_iters);
            let sw = self.ldpc.syndrome_weight(&hard);
            (hard, syn, sw)
        } else {
            let (hard, syn) = self.ldpc6.decode(&full, max_iters);
            let sw = self.ldpc6.syndrome_weight(&hard);
            (hard, syn, sw)
        };
        eprintln!(
            "[dbg-fec] nbch={} numbits={} nrepeat={} main={} syn={} sw={} amp={:.3} scale={:.1}",
            p.nbch, numbits, nrepeat, main, syn, sw, amp, scale
        );

        // de-shorten -> extract message bits, descramble, CRC check
        let mut scrambled = Vec::with_capacity(msg_bits);
        let mut taken = 0usize;
        for i in 0..p.nbch {
            if !shortened[i] {
                if taken < msg_bits {
                    scrambled.push(hard[i]);
                }
                taken += 1;
            }
        }
        if syn {
            let raw_byte0: u8 = (0..8).fold(0u8, |b, j| (b << 1) | scrambled[j]);
            eprintln!("[dbg-bits] raw_byte0=0x{:02x} (before descramble)", raw_byte0);
        }
        self.scramble(&mut scrambled);
        if syn {
            // print computed CRC vs stored CRC
            let body = scrambled.len() - 32;
            let mut crc: u32 = 0xffff_ffff;
            for &bit in scrambled.iter().take(body) {
                let b = bit as u32 ^ ((crc >> 31) & 1);
                crc <<= 1;
                if b != 0 { crc ^= CRC_POLY; }
            }
            let stored: u32 = (0..32).fold(0u32, |v, n| (v << 1) | scrambled[body + n] as u32);
            eprintln!("[dbg-crc-detail] syn={} computed=0x{:08x} stored=0x{:08x}", syn, crc, stored);
        }
        let crc_ok = check_crc32(&scrambled);
        eprintln!("[dbg-crc] crc_ok={}", crc_ok);
        if !crc_ok {
            return None;
        }
        Some(scrambled)
    }

    fn scramble(&self, bits: &mut [u8]) {
        for i in (0..bits.len()).step_by(8) {
            let mut byte = 0u8;
            for j in 0..8 {
                byte = (byte << 1) | bits[i + j];
            }
            byte ^= self.fm[i / 8];
            for j in 0..8 {
                bits[i + j] = (byte >> (7 - j)) & 1;
            }
        }
    }

    fn bch_encode(&self, msg: &[u8]) -> Vec<u8> {
        let mut reg = vec![0u8; BCH_PARITY];
        for &bit in msg {
            let fb = bit ^ reg[BCH_PARITY - 1];
            for k in (1..BCH_PARITY).rev() {
                reg[k] = reg[k - 1];
            }
            reg[0] = 0;
            if fb == 1 {
                for k in 0..BCH_PARITY {
                    reg[k] ^= self.bch_g[k];
                }
            }
        }
        (0..BCH_PARITY).rev().map(|k| reg[k]).collect()
    }
}

impl Default for Fec {
    fn default() -> Self {
        Self::new()
    }
}

fn shorten_layout(nouter: usize, nbch: usize) -> (usize, usize) {
    let npad = (nbch - nouter) / 360;
    let padbits = (nbch - nouter) - 360 * npad;
    (npad, padbits)
}

fn zero_shortening(buf: &mut [u8], short: &[usize], npad: usize, padbits: usize, fill: u8) {
    for &g in short.iter().take(npad) {
        for k in 0..360 {
            buf[g * 360 + k] = fill;
        }
    }
    for k in 0..padbits {
        buf[short[npad] * 360 + k] = fill;
    }
}

fn mark_shortening(flags: &mut [bool], short: &[usize], npad: usize, padbits: usize) {
    for &g in short.iter().take(npad) {
        for k in 0..360 {
            flags[g * 360 + k] = true;
        }
    }
    for k in 0..padbits {
        flags[short[npad] * 360 + k] = true;
    }
}

/// Returns (numbits, npunc, nrepeat, main).
fn sizes(nouter: usize, p: &FecParams) -> (usize, usize, usize, usize) {
    let (nrepeat, npunctemp) = (p.rep_punct)(nouter, p.nbch);
    let nfectemp = nouter + (N - p.nbch) - npunctemp;
    let nfec = nfectemp.div_ceil(p.modbits) * p.modbits;
    let npunc = npunctemp - (nfec - nfectemp);
    let numbits = nfec + nrepeat;
    let main = N - p.nbch - npunc;
    (numbits, npunc, nrepeat, main)
}

fn place(dst: &mut [u8], src: &[u8]) {
    let mut s = 0usize;
    for d in dst.iter_mut() {
        if s == src.len() {
            break;
        }
        if *d == 0x55 {
            *d = src[s];
            s += 1;
        }
    }
}

// ----------------------------------------------------------------------------
// L1-Basic
// ----------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq, Default)]
pub struct L1Basic {
    pub version: u8,
    pub mimo_scattered_pilot_encoding: u8,
    pub lls_flag: u8,
    pub time_info_flag: u8,
    pub return_channel_flag: u8,
    pub papr_reduction: u8,
    pub frame_length_mode: u8,
    pub frame_length: u16,
    pub excess_samples_per_symbol: u32,
    pub num_subframes: u8,
    pub preamble_num_symbols: u8,
    pub preamble_reduced_carriers: u8,
    pub l1_detail_content_tag: u8,
    pub l1_detail_size_bytes: u16,
    pub l1_detail_fec_type: u8,
    pub l1_detail_additional_parity_mode: u8,
    pub l1_detail_total_cells: u32,
    pub first_sub_mimo: u8,
    pub first_sub_miso: u8,
    pub first_sub_fft_size: u8,
    pub first_sub_reduced_carriers: u8,
    pub first_sub_guard_interval: u8,
    pub first_sub_num_ofdm_symbols: u16,
    pub first_sub_scattered_pilot_pattern: u8,
    pub first_sub_scattered_pilot_boost: u8,
    pub first_sub_sbs_first: u8,
    pub first_sub_sbs_last: u8,
    pub reserved: u64,
}

impl L1Basic {
    fn pack(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(self.version as u64, 3);
        w.put(self.mimo_scattered_pilot_encoding as u64, 1);
        w.put(self.lls_flag as u64, 1);
        w.put(self.time_info_flag as u64, 2);
        w.put(self.return_channel_flag as u64, 1);
        w.put(self.papr_reduction as u64, 2);
        w.put(self.frame_length_mode as u64, 1);
        w.put(self.frame_length as u64, 10);
        w.put(self.excess_samples_per_symbol as u64, 13);
        w.put(self.num_subframes as u64, 8);
        w.put(self.preamble_num_symbols as u64, 3);
        w.put(self.preamble_reduced_carriers as u64, 3);
        w.put(self.l1_detail_content_tag as u64, 2);
        w.put(self.l1_detail_size_bytes as u64, 13);
        w.put(self.l1_detail_fec_type as u64, 3);
        w.put(self.l1_detail_additional_parity_mode as u64, 2);
        w.put(self.l1_detail_total_cells as u64, 19);
        w.put(self.first_sub_mimo as u64, 1);
        w.put(self.first_sub_miso as u64, 2);
        w.put(self.first_sub_fft_size as u64, 2);
        w.put(self.first_sub_reduced_carriers as u64, 3);
        w.put(self.first_sub_guard_interval as u64, 4);
        w.put(self.first_sub_num_ofdm_symbols as u64, 11);
        w.put(self.first_sub_scattered_pilot_pattern as u64, 5);
        w.put(self.first_sub_scattered_pilot_boost as u64, 3);
        w.put(self.first_sub_sbs_first as u64, 1);
        w.put(self.first_sub_sbs_last as u64, 1);
        w.put(self.reserved, 48);
        w.bits
    }
    fn unpack(bits: &[u8]) -> L1Basic {
        let mut r = BitReader::new(bits);
        L1Basic {
            version: r.get(3) as u8,
            mimo_scattered_pilot_encoding: r.get(1) as u8,
            lls_flag: r.get(1) as u8,
            time_info_flag: r.get(2) as u8,
            return_channel_flag: r.get(1) as u8,
            papr_reduction: r.get(2) as u8,
            frame_length_mode: r.get(1) as u8,
            frame_length: r.get(10) as u16,
            excess_samples_per_symbol: r.get(13) as u32,
            num_subframes: r.get(8) as u8,
            preamble_num_symbols: r.get(3) as u8,
            preamble_reduced_carriers: r.get(3) as u8,
            l1_detail_content_tag: r.get(2) as u8,
            l1_detail_size_bytes: r.get(13) as u16,
            l1_detail_fec_type: r.get(3) as u8,
            l1_detail_additional_parity_mode: r.get(2) as u8,
            l1_detail_total_cells: r.get(19) as u32,
            first_sub_mimo: r.get(1) as u8,
            first_sub_miso: r.get(2) as u8,
            first_sub_fft_size: r.get(2) as u8,
            first_sub_reduced_carriers: r.get(3) as u8,
            first_sub_guard_interval: r.get(4) as u8,
            first_sub_num_ofdm_symbols: r.get(11) as u16,
            first_sub_scattered_pilot_pattern: r.get(5) as u8,
            first_sub_scattered_pilot_boost: r.get(3) as u8,
            first_sub_sbs_first: r.get(1) as u8,
            first_sub_sbs_last: r.get(1) as u8,
            reserved: r.get(48),
        }
    }
}

pub fn encode_l1basic(fec: &Fec, l1: &L1Basic, fec_mode: u8) -> Vec<Complex32> {
    let mut msg = l1.pack();
    append_crc32(&mut msg);
    fec.encode_message(&msg, &basic_params(fec_mode))
}

pub fn decode_l1basic(fec: &Fec, cells: &[Complex32], fec_mode: u8) -> Option<L1Basic> {
    let sig_bits = L1Basic::default().pack().len(); // 168
    let msg = fec.decode_message(cells, &basic_params(fec_mode), sig_bits + 32)?;
    Some(L1Basic::unpack(&msg[..sig_bits]))
}

/// Number of QPSK cells occupied by L1-Basic at the given FEC mode.
pub fn basic_cell_count(fec_mode: u8) -> usize {
    let p = basic_params(fec_mode);
    let msg_bits = L1Basic::default().pack().len() + 32;
    let nouter = msg_bits + BCH_PARITY;
    let (numbits, _, _, _) = sizes(nouter, &p);
    numbits / p.modbits
}

// ----------------------------------------------------------------------------
// L1-Detail (timing fields + reserved payload to fill the byte size)
// ----------------------------------------------------------------------------

/// Time precision carried in L1-Detail, selected by L1-Basic `time_info_flag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeInfo {
    NotIncluded,
    /// TAI seconds + milliseconds.
    Ms { sec: u32, ms: u16 },
    /// + microseconds.
    Us { sec: u32, ms: u16, us: u16 },
    /// + nanoseconds — the full BPS timestamp.
    Ns { sec: u32, ms: u16, us: u16, ns: u16 },
}

/// The L1-Detail fields we model explicitly (everything needed for BPS timing).
/// Remaining subframe/PLP fields are carried as opaque reserved bits so the
/// message round-trips bit-exactly at the chosen `size_bytes`.
#[derive(Debug, Clone, PartialEq)]
pub struct L1Detail {
    pub version: u8, // 4
    pub num_rf: u8,  // 3
    pub time: TimeInfo,
    pub size_bytes: u16, // L1_Detail_size_bytes (from L1-Basic)
    /// L1D_bsid — the 16-bit Broadcast Stream ID (station identifier), the last
    /// field of L1-Detail. `None` when the stream uses a config the common-path
    /// parser doesn't handle (num_rf>0, or >1 subframe). See [`parse_bsid`].
    pub bsid: Option<u16>,
}

impl L1Detail {
    fn time_flag(&self) -> u8 {
        match self.time {
            TimeInfo::NotIncluded => 0,
            TimeInfo::Ms { .. } => 1,
            TimeInfo::Us { .. } => 2,
            TimeInfo::Ns { .. } => 3,
        }
    }

    fn pack(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(self.version as u64, 4);
        w.put(self.num_rf as u64, 3);
        match self.time {
            TimeInfo::NotIncluded => {}
            TimeInfo::Ms { sec, ms } => {
                w.put(sec as u64, 32);
                w.put(ms as u64, 10);
            }
            TimeInfo::Us { sec, ms, us } => {
                w.put(sec as u64, 32);
                w.put(ms as u64, 10);
                w.put(us as u64, 10);
            }
            TimeInfo::Ns { sec, ms, us, ns } => {
                w.put(sec as u64, 32);
                w.put(ms as u64, 10);
                w.put(us as u64, 10);
                w.put(ns as u64, 10);
            }
        }
        // pad reserved up to (size_bytes*8 - 32) bits (CRC is added by the codec)
        w.pad_to(self.size_bytes as usize * 8 - 32);
        w.bits
    }

    /// Parse the leading fields from a decoded L1-Detail message. `time_flag`
    /// comes from the companion L1-Basic.
    fn unpack(bits: &[u8], time_flag: u8, size_bytes: u16) -> L1Detail {
        let mut r = BitReader::new(bits);
        let version = r.get(4) as u8;
        let num_rf = r.get(3) as u8;
        let time = match time_flag {
            0 => TimeInfo::NotIncluded,
            1 => TimeInfo::Ms { sec: r.get(32) as u32, ms: r.get(10) as u16 },
            2 => TimeInfo::Us {
                sec: r.get(32) as u32,
                ms: r.get(10) as u16,
                us: r.get(10) as u16,
            },
            _ => TimeInfo::Ns {
                sec: r.get(32) as u32,
                ms: r.get(10) as u16,
                us: r.get(10) as u16,
                ns: r.get(10) as u16,
            },
        };
        L1Detail { version, num_rf, time, size_bytes, bsid: None }
    }
}

/// Parse `L1D_bsid` (the 16-bit Broadcast Stream ID, last L1-Detail field) from a
/// decoded L1-Detail message. BSID sits *after* the variable per-subframe/per-PLP
/// section, so we must walk those fields (widths/conditionals ported from
/// gr-atsc3 `framemapper_cc_impl.cc add_l1detail`). Handles the common path —
/// `num_rf == 0` and a single subframe (`L1B_num_subframes == 0`); returns `None`
/// for configs outside that (channel bonding / multi-subframe) or on overrun.
/// `msg` is the descrambled L1-Detail signalling bits (excluding the CRC32).
fn parse_bsid(msg: &[u8], l1b: &L1Basic) -> Option<u16> {
    let mut r = BitReader::new(msg);
    r.try_get(4)?; // L1D_version
    if r.try_get(3)? != 0 {
        return None; // num_rf>0: per-RF loop not modeled
    }
    match l1b.time_info_flag {
        0 => {}
        1 => {
            r.try_get(32)?;
            r.try_get(10)?;
        }
        2 => {
            r.try_get(32)?;
            r.try_get(10)?;
            r.try_get(10)?;
        }
        _ => {
            r.try_get(32)?;
            r.try_get(10)?;
            r.try_get(10)?;
            r.try_get(10)?;
        }
    }
    if l1b.num_subframes != 0 {
        return None; // >1 subframe: per-subframe OFDM block layout varies
    }
    // single subframe (i == 0): the per-subframe OFDM fields are carried in
    // L1-Basic (first_sub_*), so none appear here; subframe_multiplex is present
    // only for num_subframes>0.
    r.try_get(1)?; // L1D_frequency_interleaver
    if l1b.first_sub_sbs_first == 1 || l1b.first_sub_sbs_last == 1 {
        r.try_get(13)?; // L1D_sbs_null_cells
    }
    let num_plp = r.try_get(6)?; // count is num_plp+1
    for _ in 0..=num_plp {
        r.try_get(6)?; // plp_id
        r.try_get(1)?; // plp_lls_flag
        let plp_layer = r.try_get(2)?;
        r.try_get(24)?; // plp_start
        r.try_get(24)?; // plp_size
        r.try_get(2)?; // plp_scrambler_type
        r.try_get(4)?; // plp_fec_type
        let plp_mod = r.try_get(4)?;
        r.try_get(4)?; // plp_cod
        let ti_mode = r.try_get(2)?;
        match ti_mode {
            0 => r.try_get(15).map(|_| ())?, // TI_MODE_OFF: plp_block_start (15)
            1 => r.try_get(22).map(|_| ())?, // TI_MODE_CONVOLUTIONAL: (22)
            _ => {}                           // TI_MODE_HYBRID: none here
        }
        if plp_layer == 0 {
            let plp_type = r.try_get(1)?;
            if plp_type == 1 {
                r.try_get(14)?; // plp_num_subslices
                r.try_get(24)?; // plp_subslice_interval
            }
            if (ti_mode == 1 || ti_mode == 2) && plp_mod == 0 {
                r.try_get(1)?; // plp_TI_extended_interleaving (QPSK only)
            }
            match ti_mode {
                1 => {
                    r.try_get(3)?; // plp_CTI_depth
                    r.try_get(11)?; // plp_CTI_start_row
                }
                2 => {
                    r.try_get(1)?; // plp_HTI_inter_subframe
                    r.try_get(4)?; // plp_HTI_num_ti_blocks
                    r.try_get(12)?; // plp_HTI_num_fec_blocks_max
                    r.try_get(12)?; // plp_HTI_num_fec_blocks
                    r.try_get(1)?; // plp_HTI_cell_interleaver
                }
                _ => {}
            }
        } else {
            r.try_get(5)?; // plp_ldm_injection_level
        }
    }
    Some(r.try_get(16)? as u16) // L1D_bsid
}

pub fn encode_l1detail(fec: &Fec, l1: &L1Detail, fec_mode: u8) -> Vec<Complex32> {
    let mut msg = l1.pack();
    append_crc32(&mut msg);
    fec.encode_message(&msg, &detail_params(fec_mode))
}

/// Decode L1-Detail cells. The companion `l1b` (decoded first) fixes the message
/// length, the time-field layout, and the per-subframe/PLP field syntax needed to
/// locate `bsid`. Fills `time` and (best-effort) `bsid`.
pub fn decode_l1detail(fec: &Fec, cells: &[Complex32], l1b: &L1Basic) -> Option<L1Detail> {
    let fec_mode = l1b.l1_detail_fec_type + 1; // fec_type 0 = mode 1
    let msg_bits = l1b.l1_detail_size_bytes as usize * 8;
    let msg = fec.decode_message(cells, &detail_params(fec_mode), msg_bits)?;
    let signalling = &msg[..msg_bits - 32];
    let mut d = L1Detail::unpack(signalling, l1b.time_info_flag, l1b.l1_detail_size_bytes);
    d.bsid = parse_bsid(signalling, l1b);
    Some(d)
}

// ----------------------------------------------------------------------------
// scrambler, BCH generator, CRC
// ----------------------------------------------------------------------------
fn fm_randomize() -> Vec<u8> {
    const MAX: usize = 6312;
    const POLY: i32 = 0xd31c;
    let mut sr: i32 = 0x18f;
    let mut out = vec![0u8; MAX];
    for o in out.iter_mut() {
        *o = (((sr & 0x4) << 5)
            | ((sr & 0x8) << 3)
            | ((sr & 0x10) << 1)
            | ((sr & 0x20) >> 1)
            | ((sr & 0x200) >> 6)
            | ((sr & 0x1000) >> 10)
            | ((sr & 0x2000) >> 12)
            | ((sr & 0x8000) >> 15)) as u8;
        let b = sr & 1;
        sr >>= 1;
        if b != 0 {
            sr ^= POLY;
        }
    }
    out
}

fn bch_generator() -> Vec<u8> {
    let polys: [[u8; 15]; 12] = [
        [1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1],
        [1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1],
        [1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1],
        [1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1],
        [1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1],
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
        [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1],
        [1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1],
    ];
    let mut acc = vec![1u8];
    for p in &polys {
        acc = poly_mult(&acc, p);
    }
    acc.truncate(BCH_PARITY);
    acc
}

fn poly_mult(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; a.len() + b.len()];
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0 {
            continue;
        }
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] ^= ai & bj;
        }
    }
    while out.len() > 1 && *out.last().unwrap() == 0 {
        out.pop();
    }
    out
}

fn append_crc32(bits: &mut Vec<u8>) {
    let mut crc: u32 = 0xffff_ffff;
    for &bit in bits.iter() {
        let b = bit as u32 ^ ((crc >> 31) & 1);
        crc <<= 1;
        if b != 0 {
            crc ^= CRC_POLY;
        }
    }
    for n in (0..32).rev() {
        bits.push(((crc >> n) & 1) as u8);
    }
}

fn check_crc32(bits: &[u8]) -> bool {
    if bits.len() < 32 {
        return false;
    }
    let body = bits.len() - 32;
    let mut crc: u32 = 0xffff_ffff;
    for &bit in bits.iter().take(body) {
        let b = bit as u32 ^ ((crc >> 31) & 1);
        crc <<= 1;
        if b != 0 {
            crc ^= CRC_POLY;
        }
    }
    for n in (0..32).rev() {
        if ((crc >> n) & 1) as u8 != bits[body + (31 - n)] {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_basic() -> L1Basic {
        L1Basic {
            time_info_flag: 3,
            frame_length_mode: 1,
            frame_length: 500,
            preamble_num_symbols: 2,
            l1_detail_size_bytes: 25,
            l1_detail_fec_type: 0,
            l1_detail_total_cells: 4000,
            first_sub_fft_size: 2,
            first_sub_guard_interval: 6,
            first_sub_num_ofdm_symbols: 100,
            ..Default::default()
        }
    }

    #[test]
    fn l1basic_roundtrip_noiseless_and_noisy() {
        let fec = Fec::new();
        let l1 = sample_basic();
        let cells = encode_l1basic(&fec, &l1, 1);
        assert_eq!(decode_l1basic(&fec, &cells, 1).unwrap(), l1);
        let noisy = add_awgn(&cells, 0.30, 7);
        assert_eq!(decode_l1basic(&fec, &noisy, 1).unwrap(), l1);
    }

    #[test]
    fn l1detail_timing_roundtrip() {
        let fec = Fec::new();
        let l1 = L1Detail {
            version: 1,
            num_rf: 0,
            time: TimeInfo::Ns { sec: 1_780_000_000, ms: 123, us: 456, ns: 789 },
            size_bytes: 25,
            bsid: None,
        };
        let cells = encode_l1detail(&fec, &l1, 1);
        // l1_detail_fec_type=0 → fec_mode 1 (matches encode above)
        let l1b = L1Basic { time_info_flag: 3, l1_detail_size_bytes: 25, ..Default::default() };
        let dec = decode_l1detail(&fec, &cells, &l1b).expect("noiseless decode");
        assert_eq!(dec.time, l1.time);
        assert_eq!((dec.version, dec.num_rf, dec.size_bytes), (1, 0, 25));
        let noisy = add_awgn(&cells, 0.30, 99);
        let dec = decode_l1detail(&fec, &noisy, &l1b).expect("noisy decode");
        assert_eq!(dec.time, l1.time);
    }

    #[test]
    fn l1detail_mode3_roundtrip() {
        // CH14 uses L1-Detail fec_type=2 → mode 3 (rate 6/15, K=6480).
        let fec = Fec::new();
        let l1 = L1Detail {
            version: 1,
            num_rf: 0,
            time: TimeInfo::Ns { sec: 1_780_000_000, ms: 10, us: 20, ns: 30 },
            size_bytes: 31,
            bsid: None,
        };
        let cells = encode_l1detail(&fec, &l1, 3);
        assert_eq!(cells.len(), 657, "mode-3 size_bytes=31 cell count");
        let l1b = L1Basic {
            time_info_flag: 3,
            l1_detail_size_bytes: 31,
            l1_detail_fec_type: 2,
            l1_detail_total_cells: cells.len() as u32,
            ..Default::default()
        };
        let dec = decode_l1detail(&fec, &cells, &l1b).expect("mode-3 noiseless");
        assert_eq!(dec.time, l1.time);
        let noisy = add_awgn(&cells, 0.25, 42);
        let dec = decode_l1detail(&fec, &noisy, &l1b).expect("mode-3 noisy");
        assert_eq!(dec.time, l1.time);
    }

    fn add_awgn(cells: &[Complex32], sigma: f32, seed: u64) -> Vec<Complex32> {
        let mut st = seed;
        let mut g = move || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = ((st >> 33) as f32 / (1u64 << 31) as f32).max(1e-6);
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = (st >> 33) as f32 / (1u64 << 31) as f32;
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        };
        cells.iter().map(|c| Complex32::new(c.re + sigma * g(), c.im + sigma * g())).collect()
    }
}
