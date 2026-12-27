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
    /// Frequency interleaver H for preamble symbol 0 (even).
    h: Vec<usize>,
    /// Frequency interleaver H for preamble symbol 1 (odd). Same LFSR2 as
    /// symbol 0 but odd bitperm — required when L1-Detail spills past symbol 0.
    h_odd: Vec<usize>,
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
        let h = build_interleaver(cfg.fft, data_idx.len(), 0);
        let h_odd = build_interleaver(cfg.fft, data_idx.len(), 1);
        PreambleOfdm {
            cfg,
            fft,
            ifft,
            prbs,
            data_idx,
            ref_idx,
            h,
            h_odd,
        }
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
    /// `cells` shorter than `data_cells()` is zero-padded. Uses even H (symbol 0).
    pub fn modulate(&self, cells: &[Complex32]) -> Vec<Complex32> {
        self.modulate_symbol(cells, 0)
    }

    /// Modulate with the frequency-interleaver table for preamble `sym_idx`.
    pub fn modulate_symbol(&self, cells: &[Complex32], sym_idx: usize) -> Vec<Complex32> {
        let mut padded = cells.to_vec();
        padded.resize(self.data_idx.len(), Complex32::new(0.0, 0.0));
        let mut freq = vec![Complex32::new(0.0, 0.0); self.cfg.fft];
        for &i in &self.ref_idx {
            freq[self.bin(i)] = self.ref_value(i);
        }
        let h_owned;
        let h: &[usize] = match sym_idx {
            0 => &self.h,
            1 => &self.h_odd,
            _ => {
                h_owned = build_interleaver(self.cfg.fft, self.data_idx.len(), sym_idx);
                &h_owned
            }
        };
        for (n, &di) in self.data_idx.iter().enumerate() {
            freq[self.bin(di)] = padded[h[n]];
        }
        let mut t = freq;
        self.ifft.process(&mut t);
        let norm = 1.0 / (self.cfg.fft as f32).sqrt();
        for s in t.iter_mut() {
            *s *= norm;
        }
        let mut out = Vec::with_capacity(self.cfg.fft + self.cfg.gi);
        out.extend_from_slice(&t[self.cfg.fft - self.cfg.gi..]);
        out.extend_from_slice(&t);
        out
    }

    /// Demodulate preamble symbol 0 (even interleaver, first-preamble Cred=4 geometry).
    pub fn demodulate(&self, sym: &[Complex32]) -> Vec<Complex32> {
        self.demodulate_symbol(sym, 0)
    }

    /// Demodulate first-preamble geometry (Cred=4 active set) with even/odd H.
    /// Correct for symbol 0 always; for subsequent symbols only when
    /// `preamble_reduced_carriers == 4` and PAPR is off.
    pub fn demodulate_symbol(&self, sym: &[Complex32], sym_idx: usize) -> Vec<Complex32> {
        self.demodulate_symbol_geom(sym, sym_idx, self.cfg.active, &self.data_idx, &self.ref_idx, &self.prbs)
    }

    /// Demodulate a subsequent preamble symbol using the Cred announced in L1-Basic
    /// (`preamble_reduced_carriers`). First preamble is always Cred=4; later
    /// preamble symbols use this Cred and may have a different data-cell count
    /// and interleaver length (A/322 / gr-atsc3 pilotgenerator + freqinterleaver).
    pub fn demodulate_subsequent(
        &self,
        sym: &[Complex32],
        sym_idx: usize,
        cred: u8,
        papr_tr: bool,
    ) -> Vec<Complex32> {
        assert!(sym_idx >= 1, "subsequent demod is for sym_idx>=1");
        let active = carriers_for_cred(self.cfg.fft, self.cfg.max_carriers, cred);
        let (data_idx, ref_idx) =
            build_carrier_maps(active, self.cfg.max_carriers, self.cfg.preamble_dx, papr_tr);
        let prbs = pilot_prbs(active);
        self.demodulate_symbol_geom(sym, sym_idx, active, &data_idx, &ref_idx, &prbs)
    }

    fn demodulate_symbol_geom(
        &self,
        sym: &[Complex32],
        sym_idx: usize,
        active_n: usize,
        data_idx: &[usize],
        ref_idx: &[usize],
        prbs: &[u8],
    ) -> Vec<Complex32> {
        assert!(sym.len() >= self.cfg.fft + self.cfg.gi);
        let mut buf: Vec<Complex32> = sym[self.cfg.gi..self.cfg.gi + self.cfg.fft].to_vec();
        self.fft.process(&mut buf);
        let fft_norm = 1.0 / (self.cfg.fft as f32).sqrt();
        for s in buf.iter_mut() {
            *s *= fft_norm;
        }
        // Active band is always DC-centered for the chosen carrier count.
        let mut active: Vec<Complex32> = (0..active_n)
            .map(|i| {
                let off = i as isize - (active_n / 2) as isize;
                let bin = ((off + self.cfg.fft as isize) % self.cfg.fft as isize) as usize;
                buf[bin]
            })
            .collect();

        let mut chan = vec![Complex32::new(1.0, 0.0); active_n];
        for &pi in ref_idx {
            let s = if prbs[pi] == 0 { 1.0 } else { -1.0 };
            let amp = if pi % self.cfg.preamble_dx == 0 {
                self.cfg.pilot_amp
            } else {
                CP_AMP
            };
            let known = Complex32::new(amp * s, 0.0);
            chan[pi] = active[pi] / known;
        }
        interpolate_channel(&mut chan, ref_idx);

        let mean_h2: f32 = ref_idx.iter().map(|&pi| chan[pi].norm_sqr()).sum::<f32>()
            / ref_idx.len() as f32;
        let scale = if mean_h2 > 1e-20 { 1.0 / mean_h2 } else { 1.0 };
        for i in 0..active_n {
            active[i] = active[i] * chan[i].conj() * scale;
        }

        // Interleaver length follows this symbol's data-cell count (first vs
        // subsequent Cred may differ).
        let h = match (sym_idx, data_idx.len() == self.data_idx.len()) {
            (0, true) => self.h.clone(),
            (1, true) => self.h_odd.clone(),
            _ => build_interleaver(self.cfg.fft, data_idx.len(), sym_idx),
        };

        let mut cells = vec![Complex32::new(0.0, 0.0); data_idx.len()];
        for (n, &di) in data_idx.iter().enumerate() {
            cells[h[n]] = active[di];
        }
        cells
    }
}

/// Active (non-null) carrier count for FFT size + Cred (A/322 / gr-atsc3
/// `carriers_table`). First preamble always uses Cred=4; subsequent preambles
/// use L1B `preamble_reduced_carriers`.
fn carriers_for_cred(fft: usize, max_carriers: usize, cred: u8) -> usize {
    let table: &[usize] = match fft {
        8192 => &[6913, 6817, 6721, 6625, 6529],
        16384 => &[13825, 13633, 13441, 13249, 13057],
        32768 => &[27649, 27265, 26881, 26497, 26113],
        _ => return max_carriers,
    };
    table.get(cred as usize).copied().unwrap_or(table[4])
}

/// Data / reference carrier maps for a preamble symbol with the given active
/// count. `papr_tr` excludes TR-PAPR reserved tones on subsequent symbols only
/// (first preamble never carries TR).
fn build_carrier_maps(
    active: usize,
    max_carriers: usize,
    preamble_dx: usize,
    papr_tr: bool,
) -> (Vec<usize>, Vec<usize>) {
    let cp_table: &[i32] = match max_carriers {
        6913 => &CONTINUAL_PILOT_TABLE_8K,
        13825 => &CONTINUAL_PILOT_TABLE_16K,
        27649 => &CONTINUAL_PILOT_TABLE_32K,
        _ => &[],
    };
    let shift = (max_carriers - active) / 2;
    let mut is_cp = vec![false; active];
    for &v in cp_table {
        let v = v as usize;
        if v > shift && v - shift < active {
            is_cp[v - shift] = true;
        }
    }
    let mut is_tr = vec![false; active];
    if papr_tr {
        // gr-atsc3: Dx 3/4/8 use the alt table; others use the primary table.
        // Only 8K tables are ported (covers CH31 and other 8K preambles).
        let tr: &[i32] = match max_carriers {
            6913 if preamble_dx == 3 || preamble_dx == 4 || preamble_dx == 8 => {
                &TRPAPR_ALT_TABLE_8K
            }
            6913 => &TRPAPR_TABLE_8K,
            _ => &[],
        };
        for &v in tr {
            let v = v as usize;
            // Tables are on the max-carrier grid; map into the active band.
            if v > shift && v - shift < active {
                is_tr[v - shift] = true;
            }
        }
    }
    // Data: not preamble pilot, not CP, not TR.
    let data_idx: Vec<usize> = (0..active)
        .filter(|&i| i % preamble_dx != 0 && !is_cp[i] && !is_tr[i])
        .collect();
    // Channel refs: known BPSK pilots only (TR tones are zeroed on air).
    let ref_idx: Vec<usize> = (0..active)
        .filter(|&i| !is_tr[i] && (i % preamble_dx == 0 || is_cp[i]))
        .collect();
    (data_idx, ref_idx)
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

/// ATSC 3.0 frequency-interleaver H for preamble symbol `sym_idx` (0-based),
/// mirroring gr-atsc3 `freqinterleaver`. `cells[H[n]] = data_carrier[n]`.
///
/// Even symbols use the even bitperm; odd symbols use the odd bitperm. LFSR2
/// starts at `(pn_mask<<1)|1` and advances on each even symbol index > 0.
/// 32K applies the gr-atsc3 inverse map on the forward list for even tables.
fn build_interleaver(fft: usize, ncells: usize, sym_idx: usize) -> Vec<usize> {
    let (pn_degree, pn_mask, logic, logic2, bitperm_even, bitperm_odd, invert): (
        i32,
        i32,
        &[i32],
        &[i32],
        &[usize],
        &[usize],
        bool,
    ) = match fft {
        8192 => (
            12,
            0xfff,
            &[0, 1, 4, 6],
            &[0, 1, 4, 5, 9, 11],
            &BITPERM_8K_EVEN,
            &BITPERM_8K_ODD,
            false,
        ),
        16384 => (
            13,
            0x1fff,
            &[0, 1, 4, 5, 9, 11],
            &[0, 1, 2, 12],
            &BITPERM_16K_EVEN,
            &BITPERM_16K_ODD,
            false,
        ),
        32768 => (
            14,
            0x3fff,
            &[0, 1, 2, 12],
            &[0, 1],
            &BITPERM_32K,
            &BITPERM_32K,
            true,
        ),
        _ => panic!("unsupported FFT size {fft} for preamble interleaver"),
    };

    // LFSR2 for this symbol.
    let mut lfsr2: i32 = (pn_mask << 1) | 0x1;
    for i in 0..=sym_idx {
        if i > 0 && i % 2 == 0 {
            let mut result = 0i32;
            for &k in logic2 {
                result ^= (lfsr2 >> k) & 1;
            }
            lfsr2 &= (pn_mask << 1) | 0x1;
            lfsr2 >>= 1;
            lfsr2 |= result << pn_degree;
        }
    }

    let odd = sym_idx % 2 == 1;
    let bitperm = if odd { bitperm_odd } else { bitperm_even };
    let max_states = fft as i32;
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
    // 32K even path: gr-atsc3 stores inverse of the odd-generated list into Heven.
    // For odd symbols we keep the forward odd list. For even, invert.
    if invert && !odd {
        let mut h = vec![0usize; forward.len()];
        for (n, &a) in forward.iter().enumerate() {
            h[a] = n;
        }
        return h;
    }
    forward
}

const BITPERM_8K_EVEN: [usize; 12] = [7, 1, 4, 2, 9, 6, 8, 10, 0, 3, 11, 5];
const BITPERM_8K_ODD: [usize; 12] = [11, 4, 9, 3, 1, 2, 5, 0, 6, 7, 10, 8];
const BITPERM_16K_EVEN: [usize; 13] = [9, 7, 6, 10, 12, 5, 1, 11, 0, 2, 3, 4, 8];
const BITPERM_16K_ODD: [usize; 13] = [6, 8, 10, 12, 2, 0, 4, 1, 11, 3, 5, 9, 7];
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

// TR-PAPR reserved tones on the max-carrier grid (gr-atsc3 pilotgenerator).
// Used only on subsequent preamble symbols when L1B papr_reduction is TR/BOTH.
// 8K fully ported (CH31 path). 16K/32K TR exclusion is a no-op until needed.
const TRPAPR_TABLE_8K: [i32; 72] = [
    250, 386, 407, 550, 591, 717, 763, 787, 797, 839, 950, 1090, 1105, 1199, 1738, 1867, 1903, 1997,
    2114, 2260, 2356, 2427, 2428, 2444, 2452, 2475, 2564, 2649, 2663, 2678, 2740, 2777, 2819, 2986,
    3097, 3134, 3253, 3284, 3323, 3442, 3596, 3694, 3719, 3751, 3763, 3836, 4154, 4257, 4355, 4580,
    4587, 4678, 4805, 5084, 5126, 5161, 5229, 5321, 5445, 5649, 5741, 5746, 5885, 5918, 6075, 6093,
    6319, 6421, 6463, 6511, 6517, 6577,
];
const TRPAPR_ALT_TABLE_8K: [i32; 72] = [
    295, 329, 347, 365, 463, 473, 481, 553, 578, 602, 742, 749, 829, 922, 941, 1115, 1123, 1174,
    1363, 1394, 1402, 1615, 1657, 1702, 1898, 1910, 1997, 2399, 2506, 2522, 2687, 2735, 3043, 3295,
    3389, 3454, 3557, 3647, 3719, 3793, 3794, 3874, 3898, 3970, 4054, 4450, 4609, 4666, 4829, 4855,
    4879, 4961, 4969, 5171, 5182, 5242, 5393, 5545, 5567, 5618, 5630, 5734, 5861, 5897, 5987, 5989,
    6002, 6062, 6074, 6205, 6334, 6497,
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

    #[test]
    fn even_odd_interleaver_roundtrip() {
        let ofdm = PreambleOfdm::new(OfdmConfig::for_preamble_structure(10).unwrap());
        assert_eq!(ofdm.data_cells(), 5395);
        // Odd H must be a full permutation and differ from even.
        assert_eq!(ofdm.h_odd.len(), ofdm.data_cells());
        let mut seen = vec![false; ofdm.data_cells()];
        for &x in &ofdm.h_odd {
            assert!(!seen[x], "duplicate odd interleaver address {x}");
            seen[x] = true;
        }
        let same = ofdm.h.iter().zip(&ofdm.h_odd).filter(|(a, b)| a == b).count();
        assert!(same < ofdm.data_cells() / 10, "even/odd H nearly identical ({same} matches)");

        let cells = qpsk_cells(ofdm.data_cells(), 11);
        let sym0 = ofdm.modulate_symbol(&cells, 0);
        let sym1 = ofdm.modulate_symbol(&cells, 1);
        let out0 = ofdm.demodulate_symbol(&sym0, 0);
        let out1 = ofdm.demodulate_symbol(&sym1, 1);
        let err0: f32 = cells.iter().zip(&out0).map(|(a, b)| (a - b).norm()).sum::<f32>()
            / cells.len() as f32;
        let err1: f32 = cells.iter().zip(&out1).map(|(a, b)| (a - b).norm()).sum::<f32>()
            / cells.len() as f32;
        assert!(err0 < 1e-3, "even-H mean cell error {err0}");
        assert!(err1 < 1e-3, "odd-H mean cell error {err1}");

        // Cross-demod must scramble.
        let cross = ofdm.demodulate_symbol(&sym1, 0); // wrong H
        let cross_errs = cells
            .iter()
            .zip(&cross)
            .filter(|(a, b)| a.re.signum() != b.re.signum() || a.im.signum() != b.im.signum())
            .count();
        assert!(cross_errs > cells.len() / 4, "wrong H should scramble, errs={cross_errs}");
    }

    #[test]
    fn multi_sym_l1_roundtrip() {
        use crate::l1::{decode_l1detail, encode_l1detail, L1Detail, TimeInfo};
        let fec = Fec::new();
        // 8K GI-512 (ps=10): 5395 data cells. L1B mode1 = 3820 cells → 1575 left;
        // size_bytes=50 → ~3999 L1D cells, spills into symbol 1.
        let ofdm = PreambleOfdm::new(OfdmConfig::for_preamble_structure(10).unwrap());
        let detail = L1Detail {
            version: 1,
            num_rf: 0,
            time: TimeInfo::Ns {
                sec: 1_780_000_000,
                ms: 100,
                us: 200,
                ns: 300,
            },
            size_bytes: 50,
            bsid: None,
        };
        let d_cells = encode_l1detail(&fec, &detail, 1);
        let l1b = L1Basic {
            time_info_flag: 3,
            preamble_num_symbols: 1, // 2 OFDM symbols
            preamble_reduced_carriers: 4,
            l1_detail_size_bytes: detail.size_bytes,
            l1_detail_fec_type: 0,
            l1_detail_total_cells: d_cells.len() as u32,
            ..Default::default()
        };
        let b_cells = encode_l1basic(&fec, &l1b, 1);
        assert_eq!(b_cells.len(), 3820);
        assert!(b_cells.len() + d_cells.len() > ofdm.data_cells());

        // Mirror gr-atsc3 framemapper: block-interleave L1D across preamble symbols.
        let n_preamble = 2usize;
        let nd = d_cells.len();
        let rows = nd / n_preamble;
        let mut d_il = Vec::with_capacity(nd);
        for i in 0..n_preamble {
            for j in 0..rows {
                d_il.push(d_cells[j * n_preamble + i]);
            }
        }
        d_il.extend_from_slice(&d_cells[rows * n_preamble..]);

        let mut stream = b_cells.clone();
        stream.extend_from_slice(&d_il);
        let s0 = stream[..ofdm.data_cells()].to_vec();
        let mut s1 = stream[ofdm.data_cells()..].to_vec();
        s1.resize(ofdm.data_cells(), Complex32::new(0.0, 0.0));
        let t0 = ofdm.modulate_symbol(&s0, 0);
        let t1 = ofdm.modulate_symbol(&s1, 1);
        let r0 = ofdm.demodulate_symbol(&t0, 0);
        let r1 = ofdm.demodulate_symbol(&t1, 1);
        let mut rx = r0;
        rx.extend_from_slice(&r1);
        let dec_b = decode_l1basic(&fec, &rx[..b_cells.len()], 1).expect("L1B multi-sym");
        assert_eq!(dec_b.l1_detail_total_cells, l1b.l1_detail_total_cells);
        // Deinterleave L1D (same transform as decode::deinterleave_l1_detail).
        let il = &rx[b_cells.len()..b_cells.len() + nd];
        let mut d_rx = vec![Complex32::new(0.0, 0.0); nd];
        let mut s = 0usize;
        for i in 0..n_preamble {
            for j in 0..rows {
                d_rx[j * n_preamble + i] = il[s];
                s += 1;
            }
        }
        for k in rows * n_preamble..nd {
            d_rx[k] = il[k];
        }
        let dec_d = decode_l1detail(&fec, &d_rx, &dec_b).expect("L1D multi-sym");
        assert_eq!(dec_d.time, detail.time);
    }

    #[test]
    fn subsequent_cred0_cell_count() {
        // GI-512 Dx=6: first=5395 (Cred4); subsequent Cred0 without PAPR = 5712.
        let ofdm = PreambleOfdm::new(OfdmConfig::for_preamble_structure(10).unwrap());
        assert_eq!(ofdm.data_cells(), 5395);
        let (data, refs) = build_carrier_maps(6913, 6913, 6, false);
        assert_eq!(data.len(), 5712, "Cred0 subsequent data cells");
        assert!(!refs.is_empty());
        let (data_tr, _) = build_carrier_maps(6913, 6913, 6, true);
        assert_eq!(data_tr.len(), 5712 - 72, "Cred0 subsequent with TR-PAPR");
    }
}
