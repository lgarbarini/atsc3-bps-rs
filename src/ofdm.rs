//! ATSC 3.0 preamble OFDM demodulation (A/322 §7–8).
//!
//! Turns time-domain preamble OFDM symbols into the equalized QPSK cells that
//! feed the L1 decoders. Implements the real receiver DSP: cyclic-prefix
//! removal, FFT, scattered/preamble-pilot channel estimation with interpolation,
//! zero-forcing equalization, frequency de-interleaving, and data-cell
//! extraction. A matching modulator (mirroring gr-atsc3 pilotgenerator /
//! freqinterleaver / cyclicprefixer) lets the demod be validated by exact
//! round-trip through a multipath + AWGN channel.
//!
//! Configured here for FFT-8K, GI 1/192 (the values plug straight in for other
//! sizes via [`OfdmConfig`]).

use std::sync::Arc;

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

#[derive(Clone, Copy)]
pub struct OfdmConfig {
    pub fft: usize,
    pub gi: usize,
    pub active: usize,      // active (non-null) carriers, centered on DC
    pub preamble_dx: usize, // preamble pilot spacing
    /// Preamble-pilot amplitude (BPSK boost). Cancels in channel-est/equalize so
    /// it only affects soft-decision scaling, not QPSK signs.
    pub pilot_amp: f32,
    /// `max_carriers` for this FFT (the Cred=0 carrier span). Used to place the
    /// continual-pilot table (which is referenced to the max-carrier grid).
    pub max_carriers: usize,
}

impl OfdmConfig {
    /// FFT-8K, GI 1/192 preamble (A/322): 6529 active carriers, pilots every 16,
    /// preamble-pilot power 5.30 dB.
    pub fn p8k_gi192() -> Self {
        OfdmConfig { fft: 8192, gi: 192, active: 6529, preamble_dx: 16, pilot_amp: 1.8424, max_carriers: 6913 }
    }

    /// FFT-32K, GI 5 (1/32, 1024 samples) first preamble symbol (A/322): 26113
    /// active carriers, pilots every 12, preamble-pilot power 4.60 dB. This is
    /// the config a `preamble_structure == 110` bootstrap announces.
    pub fn p32k_gi1024() -> Self {
        OfdmConfig {
            fft: 32768,
            gi: 1024,
            active: 26113,
            preamble_dx: 12,
            pilot_amp: 1.6982, // 10^(4.60/20)
            max_carriers: 27649,
        }
    }

    /// Return the first-preamble-symbol `OfdmConfig` for the given
    /// `preamble_structure` byte (A/321 §9.3), covering all 8K / 16K / 32K
    /// guard-interval variants.  Returns `None` for out-of-range values (≥160).
    ///
    /// All five FEC modes within one (FFT, GI) block share the same OFDM
    /// geometry, so this maps the whole block to one config.  Pilot amplitudes
    /// from A/322 Table 6-22 `pow(10, dB/20)`; pilot spacing and active-carrier
    /// counts from A/321 Tables 9.1/9.2 (gr-atsc3 `params.h` reference).
    pub fn for_preamble_structure(ps: u8) -> Option<Self> {
        // (gi_samples, preamble_dx, pilot_amp = 10^(dB/20))
        const P8K: [(usize, usize, f32); 7] = [
            ( 192, 16, 1.8424), // 5.30 dB
            ( 384,  8, 1.5136), // 3.60 dB
            ( 512,  6, 1.3950), // 2.90 dB
            ( 768,  4, 1.2303), // 1.80 dB
            (1024,  3, 1.1092), // 0.90 dB
            (1536,  4, 1.2303), // 1.80 dB
            (2048,  3, 1.1092), // 0.90 dB
        ];
        const P16K: [(usize, usize, f32); 11] = [
            ( 192, 32, 2.1878), // 6.80 dB
            ( 384, 16, 1.8424), // 5.30 dB
            ( 512, 12, 1.6982), // 4.60 dB
            ( 768,  8, 1.5136), // 3.60 dB
            (1024,  6, 1.3950), // 2.90 dB
            (1536,  4, 1.2746), // 2.10 dB
            (2048,  3, 1.1614), // 1.30 dB
            (2432,  3, 1.1614), // 1.30 dB
            (3072,  4, 1.2746), // 2.10 dB
            (3648,  4, 1.2746), // 2.10 dB
            (4096,  3, 1.1614), // 1.30 dB
        ];
        const P32K: [(usize, usize, f32); 12] = [
            ( 192, 32, 2.1878), // 6.80 dB
            ( 384, 32, 2.1878), // 6.80 dB
            ( 512, 24, 2.0417), // 6.20 dB
            ( 768, 16, 1.8424), // 5.30 dB
            (1024, 12, 1.6982), // 4.60 dB
            (1536,  8, 1.5849), // 4.00 dB
            (2048,  6, 1.4454), // 3.20 dB
            (2432,  6, 1.4454), // 3.20 dB
            (3072,  8, 1.5849), // 4.00 dB  (SP8 pilot-pattern variant)
            (3648,  8, 1.5849), // 4.00 dB  (SP8 pilot-pattern variant)
            (4096,  3, 1.1614), // 1.30 dB
            (4864,  3, 1.1614), // 1.30 dB
        ];
        let (fft, active, max_carriers, params, start): (usize, usize, usize, &[(usize, usize, f32)], u8) =
            match ps {
                0..=34  => (8192,  6529,  6913,  &P8K,  0),
                35..=89 => (16384, 13057, 13825, &P16K, 35),
                90..=159 => (32768, 26113, 27649, &P32K, 90),
                _ => return None,
            };
        let off = (ps - start) as usize;
        let (gi, preamble_dx, pilot_amp) = *params.get(off / 5)?;
        Some(OfdmConfig { fft, gi, active, preamble_dx, pilot_amp, max_carriers })
    }
}

/// Continual-pilot BPSK boost (A/322: 8.52 dB), used for channel estimation in
/// addition to the preamble pilots.
const CP_AMP: f32 = 2.6677; // 10^(8.52/20)

pub struct PreambleOfdm {
    cfg: OfdmConfig,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    prbs: Vec<u8>,
    /// active-carrier indices carrying data cells.
    data_idx: Vec<usize>,
    /// all reference (channel-estimation) carriers, sorted: preamble pilots plus
    /// continual pilots. Denser than `pilot_idx` alone -> better interpolation.
    ref_idx: Vec<usize>,
    /// frequency interleaver address table over the data-cell count.
    h: Vec<usize>,
}

impl PreambleOfdm {
    pub fn new(cfg: OfdmConfig) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(cfg.fft);
        let ifft = planner.plan_fft_inverse(cfg.fft);
        let prbs = pilot_prbs(cfg.active);

        // Continual pilots for the first preamble symbol: the table is
        // referenced to the max-carrier grid; only entries that fall within the
        // preamble active band (shift < v < shift + active) are present.  They
        // are excluded from the data-carrier set so the de-interleaver lines up
        // with the transmitter's data-cell ordering.
        let cp_table: &[i32] = match cfg.fft {
            8192  => &CONTINUAL_PILOT_TABLE_8K,
            16384 => &CONTINUAL_PILOT_TABLE_16K,
            32768 => &CONTINUAL_PILOT_TABLE_32K,
            _     => &[],
        };
        let mut excluded = vec![false; cfg.active];
        let shift = (cfg.max_carriers - cfg.active) / 2;
        for &v in cp_table {
            let v = v as usize;
            if v > shift && v - shift < cfg.active {
                excluded[v - shift] = true;
            }
        }
        // Data carriers: not a preamble pilot (every Dx) and not a continual pilot.
        let data_idx: Vec<usize> = (0..cfg.active)
            .filter(|&i| i % cfg.preamble_dx != 0 && !excluded[i])
            .collect();
        // Channel-estimation reference carriers: preamble pilots + continual.
        let ref_idx: Vec<usize> =
            (0..cfg.active).filter(|&i| i % cfg.preamble_dx == 0 || excluded[i]).collect();
        let h = build_interleaver(cfg.fft, data_idx.len());
        PreambleOfdm { cfg, fft, ifft, prbs, data_idx, ref_idx, h }
    }

    pub fn config(&self) -> &OfdmConfig {
        &self.cfg
    }

    /// Number of data cells carried by one preamble symbol.
    pub fn data_cells(&self) -> usize {
        self.data_idx.len()
    }

    /// Map active-carrier index (0..active, DC-centered) to natural FFT bin.
    fn bin(&self, i: usize) -> usize {
        let off = i as isize - (self.cfg.active / 2) as isize;
        ((off + self.cfg.fft as isize) % self.cfg.fft as isize) as usize
    }

    /// Known value of a reference carrier: preamble pilots (every Dx) use the
    /// preamble boost; the remaining reference carriers are continual pilots and
    /// use the (higher) continual boost. Both BPSK-modulated by the PRBS.
    fn ref_value(&self, active_i: usize) -> Complex32 {
        let s = if self.prbs[active_i] == 0 { 1.0 } else { -1.0 };
        let amp = if active_i % self.cfg.preamble_dx == 0 { self.cfg.pilot_amp } else { CP_AMP };
        Complex32::new(amp * s, 0.0)
    }

    /// Modulate `cells` into one time-domain preamble symbol (fft+gi samples).
    /// `cells` shorter than `data_cells()` is zero-padded.
    pub fn modulate(&self, cells: &[Complex32]) -> Vec<Complex32> {
        let mut padded = cells.to_vec();
        padded.resize(self.data_idx.len(), Complex32::new(0.0, 0.0));
        let mut freq = vec![Complex32::new(0.0, 0.0); self.cfg.fft];
        // pilots (preamble + continual)
        for &i in &self.ref_idx {
            freq[self.bin(i)] = self.ref_value(i);
        }
        // data: carrier n (n-th data carrier) holds cell H[n] (frequency interleave)
        for (n, &di) in self.data_idx.iter().enumerate() {
            freq[self.bin(di)] = padded[self.h[n]];
        }
        let mut t = freq;
        self.ifft.process(&mut t);
        let norm = 1.0 / (self.cfg.fft as f32).sqrt();
        for s in t.iter_mut() {
            *s *= norm;
        }
        // prepend cyclic prefix (last gi samples)
        let mut out = Vec::with_capacity(self.cfg.fft + self.cfg.gi);
        out.extend_from_slice(&t[self.cfg.fft - self.cfg.gi..]);
        out.extend_from_slice(&t);
        out
    }

    /// Demodulate one preamble symbol (>= fft+gi samples) to equalized data
    /// cells (de-interleaved). Estimates the channel from the pilots.
    pub fn demodulate(&self, sym: &[Complex32]) -> Vec<Complex32> {
        assert!(sym.len() >= self.cfg.fft + self.cfg.gi);
        // drop cyclic prefix, FFT
        let mut buf: Vec<Complex32> = sym[self.cfg.gi..self.cfg.gi + self.cfg.fft].to_vec();
        self.fft.process(&mut buf);
        let norm = 1.0 / (self.cfg.fft as f32).sqrt();
        for s in buf.iter_mut() {
            *s *= norm;
        }
        // extract active carriers
        let mut active: Vec<Complex32> = (0..self.cfg.active).map(|i| buf[self.bin(i)]).collect();

        // channel estimate at all reference carriers (preamble + continual
        // pilots), then linear-interpolate across all carriers
        let mut chan = vec![Complex32::new(1.0, 0.0); self.cfg.active];
        for &pi in &self.ref_idx {
            chan[pi] = active[pi] / self.ref_value(pi);
        }
        interpolate_channel(&mut chan, &self.ref_idx);

        // Estimate mean channel power from pilots so we can normalise the MRC
        // output to a fixed amplitude regardless of absolute signal level.  Without
        // this, MRC produces cells proportional to |h|² × data_amp: for strong
        // signals the cells are large and LLRs are well-conditioned; for weak
        // stations (e.g. 8K preambles at the edge of coverage) |h| is tiny and the
        // LLRs collapse to ~0, making min-sum BP fail despite the signal being
        // present.  Dividing the MRC output by mean(|h|²) restores the data
        // amplitude to ~1 (or ~|h_i|²/mean_h² for faded carriers), preserving
        // per-carrier soft weights while fixing the global scale.
        let mean_h2: f32 = self.ref_idx.iter()
            .map(|&pi| chan[pi].norm_sqr())
            .sum::<f32>() / self.ref_idx.len() as f32;
        let norm = if mean_h2 > 1e-20 { 1.0 / mean_h2 } else { 1.0 };

        for i in 0..self.cfg.active {
            active[i] = active[i] * chan[i].conj() * norm;
        }

        // extract data carriers, then frequency de-interleave
        let mut cells = vec![Complex32::new(0.0, 0.0); self.data_idx.len()];
        for (n, &di) in self.data_idx.iter().enumerate() {
            cells[self.h[n]] = active[di];
        }
        cells
    }
}

/// Pilot PRBS (A/322 pilotgenerator init_prbs): seed 0x1b, taps 0,1,3,4.
fn pilot_prbs(len: usize) -> Vec<u8> {
    let mut sr: i32 = 0x1b;
    let mut out = vec![0u8; len];
    for o in out.iter_mut() {
        let b = ((sr) ^ (sr >> 1) ^ (sr >> 3) ^ (sr >> 4)) & 1;
        *o = (sr & 1) as u8;
        sr >>= 1;
        if b != 0 {
            sr |= 0x1000;
        }
    }
    out
}

/// Linear interpolation (and edge hold) of the complex channel between pilots.
fn interpolate_channel(chan: &mut [Complex32], pilots: &[usize]) {
    if pilots.is_empty() {
        return;
    }
    // edges: hold nearest pilot
    let first = pilots[0];
    let last = *pilots.last().unwrap();
    let hfirst = chan[first];
    let hlast = chan[last];
    for c in chan.iter_mut().take(first) {
        *c = hfirst;
    }
    for c in chan.iter_mut().skip(last + 1) {
        *c = hlast;
    }
    for w in pilots.windows(2) {
        let (a, b) = (w[0], w[1]);
        let ha = chan[a];
        let hb = chan[b];
        let span = (b - a) as f32;
        for k in 1..(b - a) {
            let t = k as f32 / span;
            chan[a + k] = ha * (1.0 - t) + hb * t;
        }
    }
}

/// ATSC 3.0 frequency-interleaver address table for the FIRST preamble symbol
/// (symbol 0, even), mirroring gr-atsc3 `freqinterleaver`. Returns `H` such that
/// `out[n] = in[H[n]]` on the transmit side (so the receiver assigns
/// `cells[H[n]] = data_carrier[n]`).
///
/// 8K (pn_degree 12) uses the forward "even" list directly. 32K (pn_degree 14,
/// `bitperm32k`) builds the forward list then uses its *inverse* — gr-atsc3 does
/// `HevenFP[HoddFP[n]] = n` for 32K and symbol 0 reads that inverted table.
fn build_interleaver(fft: usize, ncells: usize) -> Vec<usize> {
    let (pn_degree, pn_mask, logic, bitperm, invert): (i32, i32, &[i32], &[usize], bool) =
        match fft {
            8192  => (12, 0xfff,   &[0, 1, 4, 6],       &BITPERM_8K,  false),
            16384 => (13, 0x1fff,  &[0, 1, 4, 5, 9, 11], &BITPERM_16K, false),
            32768 => (14, 0x3fff,  &[0, 1, 2, 12],       &BITPERM_32K, true),
            _ => panic!("unsupported FFT size {fft} for preamble interleaver"),
        };
    let max_states = fft as i32;
    let lfsr2 = (pn_mask << 1) | 0x1; // symbol-0 (i==0) offset
    let mut forward = Vec::with_capacity(ncells);
    let mut lfsr: i32 = 0;
    for j in 0..max_states {
        if j == 0 || j == 1 {
            lfsr = 0;
        } else if j == 2 {
            lfsr = 1;
        } else {
            let mut result = 0;
            for &l in logic {
                result ^= (lfsr >> l) & 1;
            }
            lfsr &= pn_mask;
            lfsr >>= 1;
            lfsr |= result << (pn_degree - 1);
        }
        let mut addr = 0i32;
        for n in 0..pn_degree as usize {
            addr |= ((lfsr >> n) & 0x1) << bitperm[n];
        }
        addr += (j % 2) * (max_states / 2);
        addr ^= lfsr2;
        if (addr as usize) < ncells {
            forward.push(addr as usize);
        }
    }
    if !invert {
        return forward;
    }
    let mut h = vec![0usize; forward.len()];
    for (n, &a) in forward.iter().enumerate() {
        h[a] = n;
    }
    h
}

const BITPERM_8K:  [usize; 12] = [7, 1, 4, 2, 9, 6, 8, 10, 0, 3, 11, 5];
const BITPERM_16K: [usize; 13] = [9, 7, 6, 10, 12, 5, 1, 11, 0, 2, 3, 4, 8];
const BITPERM_32K: [usize; 14] = [7, 13, 3, 4, 9, 2, 12, 11, 1, 8, 10, 0, 5, 6];

/// Continual pilot tables from A/322 / gr-atsc3 `pilotgenerator_cc_impl.cc`,
/// referenced to the max-carrier grid. Used (shifted) to exclude continual-pilot
/// carriers from the first preamble symbol's data-carrier set.
const CONTINUAL_PILOT_TABLE_8K: [i32; 48] = [
    59, 167, 307, 469, 637, 751, 865, 1031, 1159, 1333, 1447, 1607, 1811, 1943, 2041, 2197,
    2323, 2519, 2605, 2767, 2963, 3029, 3175, 3325, 3467, 3665, 3833, 3901, 4073, 4235, 4325, 4511,
    4627, 4825, 4907, 5051, 5227, 5389, 5531, 5627, 5833, 5905, 6053, 6197, 6353, 6563, 6637, 6809,
];

const CONTINUAL_PILOT_TABLE_16K: [i32; 96] = [
    118, 178, 334, 434, 614, 670, 938, 1070, 1274, 1358, 1502, 1618, 1730, 1918, 2062, 2078,
    2318, 2566, 2666, 2750, 2894, 3010, 3214, 3250, 3622, 3686, 3886, 3962, 4082, 4166, 4394, 4558,
    4646, 4718, 5038, 5170, 5210, 5342, 5534, 5614, 5926, 5942, 6058, 6134, 6350, 6410, 6650, 6782,
    6934, 7154, 7330, 7438, 7666, 7742, 7802, 7894, 8146, 8258, 8470, 8494, 8650, 8722, 9022, 9118,
    9254, 9422, 9650, 9670, 9814, 9902, 10102, 10166, 10454, 10598, 10778, 10822, 11062, 11138,
    11254, 11318, 11666, 11758, 11810, 11974, 12106, 12242, 12394, 12502, 12706, 12866, 13126, 13190,
    13274, 13466, 13618, 13666,
];

const CONTINUAL_PILOT_TABLE_32K: [i32; 192] = [
    236, 316, 356, 412, 668, 716, 868, 1100, 1228, 1268, 1340, 1396, 1876, 1916, 2140, 2236,
    2548, 2644, 2716, 2860, 3004, 3164, 3236, 3436, 3460, 3700, 3836, 4028, 4124, 4132, 4156, 4316,
    4636, 5012, 5132, 5140, 5332, 5372, 5500, 5524, 5788, 6004, 6020, 6092, 6428, 6452, 6500, 6740,
    7244, 7316, 7372, 7444, 7772, 7844, 7924, 8020, 8164, 8308, 8332, 8348, 8788, 8804, 9116, 9140,
    9292, 9412, 9436, 9604, 10076, 10204, 10340, 10348, 10420, 10660, 10684, 10708, 11068, 11132,
    11228, 11356, 11852, 11860, 11884, 12044, 12116, 12164, 12268, 12316, 12700, 12772, 12820, 12988,
    13300, 13340, 13564, 13780, 13868, 14084, 14308, 14348, 14660, 14828, 14876, 14948, 15332, 15380,
    15484, 15532, 15604, 15764, 15788, 15796, 16292, 16420, 16516, 16580, 16940, 16964, 16988, 17228,
    17300, 17308, 17444, 17572, 18044, 18212, 18236, 18356, 18508, 18532, 18844, 18860, 19300, 19316,
    19340, 19484, 19628, 19724, 19804, 19876, 20204, 20276, 20332, 20404, 20908, 21148, 21196, 21220,
    21556, 21628, 21644, 21860, 22124, 22148, 22276, 22316, 22508, 22516, 22636, 23012, 23332, 23492,
    23516, 23524, 23620, 23812, 23948, 24188, 24212, 24412, 24484, 24644, 24788, 24932, 25004, 25100,
    25412, 25508, 25732, 25772, 26252, 26308, 26380, 26420, 26548, 26780, 26932, 26980, 27236, 27292,
    27332, 27412,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l1::{decode_l1basic, encode_l1basic, Fec, L1Basic};

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }

    fn qpsk_cells(n: usize, seed: u64) -> Vec<Complex32> {
        let mut s = seed;
        let a = 1.0 / 2f32.sqrt();
        (0..n)
            .map(|_| {
                let re = if lcg(&mut s) > 0.0 { a } else { -a };
                let im = if lcg(&mut s) > 0.0 { a } else { -a };
                Complex32::new(re, im)
            })
            .collect()
    }

    #[test]
    fn interleaver_is_a_permutation() {
        let ofdm = PreambleOfdm::new(OfdmConfig::p8k_gi192());
        let mut seen = vec![false; ofdm.data_cells()];
        assert_eq!(ofdm.h.len(), ofdm.data_cells());
        for &x in &ofdm.h {
            assert!(!seen[x], "duplicate interleaver address {x}");
            seen[x] = true;
        }
    }

    #[test]
    fn p32k_data_cell_count_matches_spec() {
        // gr-atsc3: first_preamble_cells = preamble_cells_table[GI_5_1024][Cred4]
        // = 23756. If our preamble-pilot + continual-pilot carrier map is exact,
        // the data-carrier count must equal this.
        let ofdm = PreambleOfdm::new(OfdmConfig::p32k_gi1024());
        assert_eq!(ofdm.data_cells(), 23756, "32K preamble data-cell count");
    }

    #[test]
    fn interleaver_32k_is_a_permutation() {
        let ofdm = PreambleOfdm::new(OfdmConfig::p32k_gi1024());
        assert_eq!(ofdm.h.len(), ofdm.data_cells());
        let mut seen = vec![false; ofdm.data_cells()];
        for &x in &ofdm.h {
            assert!(!seen[x], "duplicate 32K interleaver address {x}");
            seen[x] = true;
        }
    }

    #[test]
    fn ofdm_roundtrip_32k_multipath_awgn() {
        let ofdm = PreambleOfdm::new(OfdmConfig::p32k_gi1024());
        let cells = qpsk_cells(ofdm.data_cells(), 3);
        let sym = ofdm.modulate(&cells);
        let mut chan = vec![Complex32::new(0.0, 0.0); sym.len()];
        for i in 0..sym.len() {
            chan[i] = sym[i];
            if i >= 50 {
                chan[i] += Complex32::from_polar(0.4, 0.6) * sym[i - 50];
            }
        }
        let mut s = 99u64;
        for c in chan.iter_mut() {
            *c += Complex32::new(0.02 * lcg(&mut s), 0.02 * lcg(&mut s));
        }
        let out = ofdm.demodulate(&chan);
        let errs = cells
            .iter()
            .zip(&out)
            .filter(|(a, b)| a.re.signum() != b.re.signum() || a.im.signum() != b.im.signum())
            .count();
        assert_eq!(errs, 0, "{errs} QPSK errors after 32K equalization");
    }

    #[test]
    fn ofdm_roundtrip_flat_noiseless() {
        let ofdm = PreambleOfdm::new(OfdmConfig::p8k_gi192());
        let cells = qpsk_cells(ofdm.data_cells(), 1);
        let sym = ofdm.modulate(&cells);
        let out = ofdm.demodulate(&sym);
        let err: f32 = cells.iter().zip(&out).map(|(a, b)| (a - b).norm()).sum::<f32>()
            / cells.len() as f32;
        assert!(err < 1e-3, "mean cell error {err} too large");
    }

    #[test]
    fn ofdm_roundtrip_multipath_awgn() {
        let ofdm = PreambleOfdm::new(OfdmConfig::p8k_gi192());
        let cells = qpsk_cells(ofdm.data_cells(), 2);
        let sym = ofdm.modulate(&cells);
        // multipath: main tap + echo at delay 20 (< GI) + AWGN
        let mut chan = vec![Complex32::new(0.0, 0.0); sym.len()];
        for i in 0..sym.len() {
            chan[i] = sym[i];
            if i >= 20 {
                chan[i] += Complex32::from_polar(0.45, 1.1) * sym[i - 20];
            }
        }
        let mut s = 42u64;
        let sigma = 0.02;
        for c in chan.iter_mut() {
            *c += Complex32::new(sigma * lcg(&mut s), sigma * lcg(&mut s));
        }
        let out = ofdm.demodulate(&chan);
        // QPSK hard decisions must match (equalizer corrects the channel)
        let errs = cells
            .iter()
            .zip(&out)
            .filter(|(a, b)| a.re.signum() != b.re.signum() || a.im.signum() != b.im.signum())
            .count();
        assert_eq!(errs, 0, "{errs} QPSK symbol errors after equalization");
    }

    #[test]
    fn end_to_end_ofdm_to_l1basic() {
        // Full front-end: L1-Basic struct -> FEC cells -> OFDM symbol ->
        // multipath+noise -> OFDM demod -> FEC decode -> struct.
        let fec = Fec::new();
        let ofdm = PreambleOfdm::new(OfdmConfig::p8k_gi192());
        let l1 = L1Basic {
            time_info_flag: 3,
            frame_length_mode: 1,
            frame_length: 500,
            preamble_num_symbols: 2,
            l1_detail_size_bytes: 25,
            l1_detail_total_cells: 4000,
            first_sub_fft_size: 2,
            first_sub_guard_interval: 6,
            first_sub_num_ofdm_symbols: 100,
            ..Default::default()
        };
        let cells = encode_l1basic(&fec, &l1, 1);
        assert!(cells.len() <= ofdm.data_cells(), "L1-Basic must fit in one preamble symbol");
        let sym = ofdm.modulate(&cells);
        // multipath + noise
        let mut chan = vec![Complex32::new(0.0, 0.0); sym.len()];
        for i in 0..sym.len() {
            chan[i] = sym[i];
            if i >= 15 {
                chan[i] += Complex32::from_polar(0.3, -0.7) * sym[i - 15];
            }
        }
        let mut s = 7u64;
        for c in chan.iter_mut() {
            *c += Complex32::new(0.015 * lcg(&mut s), 0.015 * lcg(&mut s));
        }
        let rx = ofdm.demodulate(&chan);
        let dec = decode_l1basic(&fec, &rx[..cells.len()], 1).expect("L1-Basic decode after OFDM");
        assert_eq!(dec, l1);
    }
}
