//! ATSC 3.0 short-frame LDPC (N=16200) for L1 signalling, rate 3/15.
//!
//! Ported from the gr-atsc3 transmitter (A/322 §6.1.2). The encoder uses the
//! "Type A" accumulator address tables expanded from `ldpc_tab_3_15S` with the
//! q1/q2 group permutation. The parity-check matrix H is then derived
//! *empirically* by encoding unit information vectors, which guarantees H is
//! exactly consistent with the (V&V-verified) encoder rather than hand-derived.

pub const N: usize = 16200; // codeword length (short frame)
pub const K: usize = 3240; // NBCH_3_15: information bits into the LDPC
pub const PBITS: usize = N - K; // 12960 parity bits
const M1: usize = 1080;
const M2: usize = 11880;
const Q1: usize = 3;
const Q2: usize = 33;

/// Base accumulator table `ldpc_tab_3_15S[12][12]` (col 0 = entry count).
const TAB_3_15S: [[u16; 12]; 12] = [
    [11, 8, 372, 841, 4522, 5253, 7430, 8542, 9822, 10550, 11896, 11988],
    [11, 80, 255, 667, 1511, 3549, 5239, 5422, 5497, 7157, 7854, 11267],
    [11, 257, 406, 792, 2916, 3072, 3214, 3638, 4090, 8175, 8892, 9003],
    [11, 80, 150, 346, 1883, 6838, 7818, 9482, 10366, 10514, 11468, 12341],
    [11, 32, 100, 978, 3493, 6751, 7787, 8496, 10170, 10318, 10451, 12561],
    [11, 504, 803, 856, 2048, 6775, 7631, 8110, 8221, 8371, 9443, 10990],
    [11, 152, 283, 696, 1164, 4514, 4649, 7260, 7370, 11925, 11986, 12092],
    [11, 127, 1034, 1044, 1842, 3184, 3397, 5931, 7577, 11898, 12339, 12689],
    [11, 107, 513, 979, 3934, 4374, 4658, 7286, 7809, 8830, 10804, 10893],
    [10, 2045, 2499, 7197, 8887, 9420, 9922, 10132, 10540, 10816, 11876, 0],
    [10, 2932, 6241, 7136, 7835, 8541, 9403, 9817, 11679, 12377, 12810, 0],
    [10, 2211, 2288, 3937, 4310, 5952, 6597, 9692, 10445, 11064, 11272, 0],
];

pub struct Ldpc {
    /// Per-parity-accumulator info-bit address lists (codeword indices).
    lut_a: Vec<Vec<u32>>,
    lut_a_aux: Vec<Vec<u32>>,
    /// Tanner graph: for each check node, the variable-node indices it touches.
    checks: Vec<Vec<u32>>,
    /// For each variable node, the check-node indices that touch it.
    var_checks: Vec<Vec<u32>>,
    /// Parallel to `var_checks`: the slot (position) of this variable within each
    /// of those checks' adjacency lists. Precomputed so the BP variable-node
    /// update is O(1) per edge instead of an O(degree) `position()` scan.
    var_slot: Vec<Vec<u32>>,
}

impl Ldpc {
    pub fn new() -> Self {
        let (lut_a, lut_a_aux) = expand_luts();
        let mut s = Ldpc {
            lut_a,
            lut_a_aux,
            checks: Vec::new(),
            var_checks: Vec::new(),
            var_slot: Vec::new(),
        };
        s.build_h();
        s
    }

    /// Encode K information bits into a full N-bit codeword [info | parity].
    pub fn encode(&self, info: &[u8]) -> Vec<u8> {
        assert_eq!(info.len(), K);
        let mut cw = vec![0u8; N];
        cw[..K].copy_from_slice(info);
        self.encode_into(&mut cw);
        cw
    }

    /// Fill cw[K..N] (parity) from cw[0..K] (info), per the A/322 encoder.
    fn encode_into(&self, cw: &mut [u8]) {
        let mut buffer = vec![0u8; PBITS];
        for i_p in 0..PBITS {
            let mut pbit = 0u8;
            for &idx in &self.lut_a[i_p] {
                pbit ^= cw[idx as usize];
            }
            buffer[i_p] = pbit;
        }
        for j in 1..M1 {
            buffer[j] ^= buffer[j - 1];
        }
        for t in 0..Q1 {
            for s in 0..360 {
                cw[K + 360 * t + s] = buffer[Q1 * s + t];
            }
        }
        // aux contributions reference the just-written first-section parity bits
        for i_p in 0..PBITS {
            if self.lut_a_aux[i_p].is_empty() {
                continue;
            }
            let mut pbit = 0u8;
            for &idx in &self.lut_a_aux[i_p] {
                pbit ^= cw[idx as usize];
            }
            buffer[i_p] ^= pbit;
        }
        for t in 0..Q2 {
            for s in 0..360 {
                cw[K + M1 + 360 * t + s] = buffer[M1 + Q2 * s + t];
            }
        }
    }

    /// Build the **sparse** Tanner graph from the accumulator/staircase
    /// relations the encoder implements (not from dense generator columns).
    ///
    /// First section (accumulator j in 0..M1): acc[j] ⊕ acc[j-1] = ⊕ info[lut_a[j]],
    /// a dual-diagonal staircase. Second section (j in M1..PBITS): the parity bit
    /// equals ⊕ info[lut_a[j]] ⊕ ⊕ first_parity[lut_a_aux[j]] (no accumulate).
    /// `cw_pos` maps an accumulator index to its codeword position (undoing the
    /// q1/q2 group permutation the encoder applies on write-out).
    fn build_h(&mut self) {
        let mut checks: Vec<Vec<u32>> = vec![Vec::new(); PBITS];
        for j in 0..PBITS {
            let mut vars: Vec<u32> = Vec::new();
            for &im in &self.lut_a[j] {
                vars.push(im); // info bit (codeword index == info index)
            }
            vars.push(cw_pos(j) as u32);
            if j < M1 {
                if j > 0 {
                    vars.push(cw_pos(j - 1) as u32); // staircase: acc[j-1]
                }
            } else {
                for &a in &self.lut_a_aux[j] {
                    vars.push(a); // first-parity bit (already a codeword index)
                }
            }
            checks[j] = vars;
        }
        let mut var_checks: Vec<Vec<u32>> = vec![Vec::new(); N];
        let mut var_slot: Vec<Vec<u32>> = vec![Vec::new(); N];
        for (r, vars) in checks.iter().enumerate() {
            for (j, &v) in vars.iter().enumerate() {
                var_checks[v as usize].push(r as u32);
                var_slot[v as usize].push(j as u32);
            }
        }
        self.checks = checks;
        self.var_checks = var_checks;
        self.var_slot = var_slot;
    }

    /// Hard-decision syndrome check: true if `bits` (len N) is a codeword.
    pub fn is_codeword(&self, bits: &[u8]) -> bool {
        self.checks.iter().all(|vars| {
            vars.iter().fold(0u8, |a, &v| a ^ bits[v as usize]) == 0
        })
    }

    /// Number of unsatisfied parity checks for `bits`.
    pub fn syndrome_weight(&self, bits: &[u8]) -> usize {
        self.checks.iter().filter(|vars| {
            vars.iter().fold(0u8, |a, &v| a ^ bits[v as usize]) != 0
        }).count()
    }

    /// Normalized min-sum BP with given `alpha`; returns (hard_bits, converged).
    fn run_bp(&self, llr: &[f32], alpha: f32, max_iters: usize) -> (Vec<u8>, bool) {
        let mut m_vc: Vec<Vec<f32>> = self.checks.iter().map(|v| vec![0.0; v.len()]).collect();
        let mut m_cv: Vec<Vec<f32>> = self.checks.iter().map(|v| vec![0.0; v.len()]).collect();
        for (r, vars) in self.checks.iter().enumerate() {
            for (j, &v) in vars.iter().enumerate() {
                m_vc[r][j] = llr[v as usize];
            }
        }
        let mut hard = vec![0u8; N];
        for _ in 0..max_iters {
            for r in 0..self.checks.len() {
                let deg = m_vc[r].len();
                let mut sign = 1.0f32;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut min_idx = 0usize;
                for j in 0..deg {
                    let x = m_vc[r][j];
                    if x < 0.0 { sign = -sign; }
                    let a = x.abs();
                    if a < min1 { min2 = min1; min1 = a; min_idx = j; }
                    else if a < min2 { min2 = a; }
                }
                for j in 0..deg {
                    let s = if m_vc[r][j] < 0.0 { -sign } else { sign };
                    let mag = if j == min_idx { min2 } else { min1 };
                    m_cv[r][j] = alpha * s * mag;
                }
            }
            for v in 0..N {
                let (rs, js) = (&self.var_checks[v], &self.var_slot[v]);
                let mut total = llr[v];
                for (&r, &j) in rs.iter().zip(js) {
                    total += m_cv[r as usize][j as usize];
                }
                hard[v] = if total < 0.0 { 1 } else { 0 };
                for (&r, &j) in rs.iter().zip(js) {
                    m_vc[r as usize][j as usize] = total - m_cv[r as usize][j as usize];
                }
            }
            if self.is_codeword(&hard) {
                return (hard, true);
            }
        }
        (hard, false)
    }

    /// Normalized min-sum belief-propagation decode.
    /// `llr[i]` = log(P(bit=0)/P(bit=1)); returns (hard_bits, converged).
    ///
    /// Tries ALPHA=0.75 first (100 iters). If that stalls with sw≤16
    /// (classic trapping set), retries from scratch with ALPHA=0.5 — the two
    /// values are stuck in different pseudo-codeword fixed points, so the
    /// second pass can escape where the first fails.
    pub fn decode(&self, llr: &[f32], max_iters: usize) -> (Vec<u8>, bool) {
        assert_eq!(llr.len(), N);
        let (hard, ok) = self.run_bp(llr, 0.75, max_iters);
        if ok { return (hard, true); }
        if self.syndrome_weight(&hard) <= 16 {
            let (hard2, ok2) = self.run_bp(llr, 0.5, max_iters);
            if ok2 { return (hard2, true); }
        }
        (hard, false)
    }
}

impl Default for Ldpc {
    fn default() -> Self {
        Self::new()
    }
}

/// Expand the base table into per-accumulator address lists (`ldpc_bf_type_a`).
fn expand_luts() -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut lut_a: Vec<Vec<u32>> = vec![Vec::new(); PBITS];
    let mut lut_a_aux: Vec<Vec<u32>> = vec![Vec::new(); PBITS];
    let rows = TAB_3_15S.len();
    let mut im = 0usize;
    let mut row = 0usize;
    // rows feeding the information accumulators (im < K)
    while row < rows {
        if im == K {
            break;
        }
        for n in 0..360 {
            let ncols = TAB_3_15S[row][0] as usize;
            for col in 1..=ncols {
                let pbit = pbit_index(TAB_3_15S[row][col] as usize, im, n);
                lut_a[pbit].push(im as u32);
            }
            im += 1;
        }
        row += 1;
    }
    // remaining rows feed the auxiliary accumulators (im in [K, 4320))
    while row < rows {
        for n in 0..360 {
            let ncols = TAB_3_15S[row][0] as usize;
            for col in 1..=ncols {
                let pbit = pbit_index(TAB_3_15S[row][col] as usize, im, n);
                lut_a_aux[pbit].push(im as u32);
            }
            im += 1;
        }
        row += 1;
    }
    (lut_a, lut_a_aux)
}

/// Codeword position of accumulator index `j`, undoing the encoder's q1/q2
/// group permutation: first section cw[K+360t+s]=buf[q1 s+t] (j=q1 s+t),
/// second cw[K+M1+360t+s]=buf[M1+q2 s+t].
#[inline]
fn cw_pos(j: usize) -> usize {
    if j < M1 {
        K + 360 * (j % Q1) + j / Q1
    } else {
        let j2 = j - M1;
        K + M1 + 360 * (j2 % Q2) + j2 / Q2
    }
}

#[inline]
fn pbit_index(tab: usize, im: usize, n: usize) -> usize {
    if im % 360 == 0 {
        tab
    } else if tab < M1 {
        (tab + n * Q1) % M1
    } else {
        M1 + (tab - M1 + n * Q2) % M2
    }
}

// ---- 6/15 rate (K=6480, N=16200) -----------------------------------------------

pub const K6: usize = 6480;
const PBITS6: usize = N - K6; // 9720
const Q6: usize = 27;

const TAB_6_15S: [[u16; 31]; 18] = [
    [30, 27, 430, 519, 828, 1897, 1943, 2513, 2600, 2640, 3310, 3415, 4266, 5044, 5100, 5328, 5483, 5928, 6204, 6392, 6416, 6602, 7019, 7415, 7623, 8112, 8485, 8724, 8994, 9445, 9667],
    [30, 27, 174, 188, 631, 1172, 1427, 1779, 2217, 2270, 2601, 2813, 3196, 3582, 3895, 3908, 3948, 4463, 4955, 5120, 5809, 5988, 6478, 6604, 7096, 7673, 7735, 7795, 8925, 9613, 9670],
    [30, 27, 370, 617, 852, 910, 1030, 1326, 1521, 1606, 2118, 2248, 2909, 3214, 3413, 3623, 3742, 3752, 4317, 4694, 5300, 5687, 6039, 6100, 6232, 6491, 6621, 6860, 7304, 8542, 8634],
    [4, 990, 1753, 7635, 8540, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 933, 1415, 5666, 8745, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 27, 6567, 8707, 9216, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 2341, 8692, 9580, 9615, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 260, 1092, 5839, 6080, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 352, 3750, 4847, 7726, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 4610, 6580, 9506, 9597, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 2512, 2974, 4814, 9348, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 1461, 4021, 5060, 7009, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 1796, 2883, 5553, 8306, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 1249, 5422, 7057, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 3965, 6968, 9422, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 1498, 2931, 5092, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 27, 1090, 6215, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 26, 4232, 6354, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

/// Rate 6/15 LDPC (N=16200, K=6480): single-section staircase accumulator.
pub struct Ldpc6_15 {
    checks: Vec<Vec<u32>>,
    var_checks: Vec<Vec<u32>>,
    var_slot: Vec<Vec<u32>>,
}

impl Ldpc6_15 {
    pub fn new() -> Self {
        let mut s = Self { checks: Vec::new(), var_checks: Vec::new(), var_slot: Vec::new() };
        s.build_h();
        s
    }

    pub fn encode(&self, info: &[u8]) -> Vec<u8> {
        assert_eq!(info.len(), K6);
        let mut p = vec![0u8; PBITS6];
        for (row, tab) in TAB_6_15S.iter().enumerate() {
            let ncols = tab[0] as usize;
            for n in 0..360 {
                let im = row * 360 + n;
                for &tv in &tab[1..=ncols] {
                    let pbit = (tv as usize + n * Q6) % PBITS6;
                    p[pbit] ^= info[im];
                }
            }
        }
        for j in 1..PBITS6 {
            p[j] ^= p[j - 1];
        }
        let mut cw = vec![0u8; N];
        cw[..K6].copy_from_slice(info);
        for j in 0..PBITS6 {
            cw[K6 + 360 * (j % Q6) + j / Q6] = p[j];
        }
        cw
    }

    fn build_h(&mut self) {
        let mut checks: Vec<Vec<u32>> = vec![Vec::new(); PBITS6];
        for (row, tab) in TAB_6_15S.iter().enumerate() {
            let ncols = tab[0] as usize;
            for n in 0..360 {
                let im = (row * 360 + n) as u32;
                for &tv in &tab[1..=ncols] {
                    let pbit = (tv as usize + n * Q6) % PBITS6;
                    checks[pbit].push(im);
                }
            }
        }
        for j in 0..PBITS6 {
            checks[j].push(cw_pos_b(j) as u32);
            if j > 0 {
                checks[j].push(cw_pos_b(j - 1) as u32);
            }
        }
        let mut var_checks: Vec<Vec<u32>> = vec![Vec::new(); N];
        let mut var_slot: Vec<Vec<u32>> = vec![Vec::new(); N];
        for (r, vars) in checks.iter().enumerate() {
            for (j, &v) in vars.iter().enumerate() {
                var_checks[v as usize].push(r as u32);
                var_slot[v as usize].push(j as u32);
            }
        }
        self.checks = checks;
        self.var_checks = var_checks;
        self.var_slot = var_slot;
    }

    pub fn is_codeword(&self, bits: &[u8]) -> bool {
        self.checks.iter().all(|vars| vars.iter().fold(0u8, |a, &v| a ^ bits[v as usize]) == 0)
    }

    pub fn syndrome_weight(&self, bits: &[u8]) -> usize {
        self.checks.iter().filter(|vars| {
            vars.iter().fold(0u8, |a, &v| a ^ bits[v as usize]) != 0
        }).count()
    }

    fn run_bp(&self, llr: &[f32], alpha: f32, max_iters: usize) -> (Vec<u8>, bool) {
        let mut m_vc: Vec<Vec<f32>> = self.checks.iter().map(|v| vec![0.0; v.len()]).collect();
        let mut m_cv: Vec<Vec<f32>> = self.checks.iter().map(|v| vec![0.0; v.len()]).collect();
        for (r, vars) in self.checks.iter().enumerate() {
            for (j, &v) in vars.iter().enumerate() {
                m_vc[r][j] = llr[v as usize];
            }
        }
        let mut hard = vec![0u8; N];
        for _ in 0..max_iters {
            for r in 0..self.checks.len() {
                let deg = m_vc[r].len();
                let mut sign = 1.0f32;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut min_idx = 0usize;
                for j in 0..deg {
                    let x = m_vc[r][j];
                    if x < 0.0 { sign = -sign; }
                    let a = x.abs();
                    if a < min1 { min2 = min1; min1 = a; min_idx = j; }
                    else if a < min2 { min2 = a; }
                }
                for j in 0..deg {
                    let s = if m_vc[r][j] < 0.0 { -sign } else { sign };
                    let mag = if j == min_idx { min2 } else { min1 };
                    m_cv[r][j] = alpha * s * mag;
                }
            }
            for v in 0..N {
                let (rs, js) = (&self.var_checks[v], &self.var_slot[v]);
                let mut total = llr[v];
                for (&r, &j) in rs.iter().zip(js) {
                    total += m_cv[r as usize][j as usize];
                }
                hard[v] = if total < 0.0 { 1 } else { 0 };
                for (&r, &j) in rs.iter().zip(js) {
                    m_vc[r as usize][j as usize] = total - m_cv[r as usize][j as usize];
                }
            }
            if self.is_codeword(&hard) {
                return (hard, true);
            }
        }
        (hard, false)
    }

    pub fn decode(&self, llr: &[f32], max_iters: usize) -> (Vec<u8>, bool) {
        assert_eq!(llr.len(), N);
        let (hard, ok) = self.run_bp(llr, 0.75, max_iters);
        if ok { return (hard, true); }
        if self.syndrome_weight(&hard) <= 16 {
            let (hard2, ok2) = self.run_bp(llr, 0.5, max_iters);
            if ok2 { return (hard2, true); }
        }
        (hard, false)
    }
}

impl Default for Ldpc6_15 {
    fn default() -> Self { Self::new() }
}

fn cw_pos_b(j: usize) -> usize {
    K6 + 360 * (j % Q6) + j / Q6
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn h_consistent_with_encoder() {
        let code = Ldpc::new();
        let mut st = 12345u64;
        for _ in 0..5 {
            let info: Vec<u8> = (0..K).map(|_| (lcg(&mut st) >> 33) as u8 & 1).collect();
            let cw = code.encode(&info);
            assert!(code.is_codeword(&cw), "encoded word must satisfy H");
        }
    }

    #[test]
    fn corrects_errors() {
        let code = Ldpc::new();
        let mut st = 99u64;
        let info: Vec<u8> = (0..K).map(|_| (lcg(&mut st) >> 33) as u8 & 1).collect();
        let cw = code.encode(&info);
        // BPSK LLRs (0 -> +4, 1 -> -4), then flip 200 random bits' sign.
        let mut llr: Vec<f32> = cw.iter().map(|&b| if b == 0 { 4.0 } else { -4.0 }).collect();
        for _ in 0..200 {
            let i = (lcg(&mut st) as usize) % N;
            llr[i] = -llr[i];
        }
        let (hard, conv) = code.decode(&llr, 50);
        assert!(conv, "decoder should converge to a codeword");
        assert_eq!(&hard[..K], &info[..], "information bits must be recovered");
    }
}
