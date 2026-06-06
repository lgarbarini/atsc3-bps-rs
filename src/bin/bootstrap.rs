//! Offline ATSC 3.0 bootstrap detector + signaling decoder (and diagnostics).

use std::fs::File;
use std::io::Read;

use clap::{Parser, Subcommand};
use num_complex::Complex32;

use bps::bootstrap::Signaling;
use bps::detector::Detector;

/// ATSC 3.0 bootstrap detector + signaling decoder.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Detect + decode bootstraps from a recorded SC16 file.
    Decode {
        /// Input SC16 file.
        file: String,
        /// Seconds to search.
        #[arg(default_value_t = 0.6)]
        seconds: f64,
    },
    /// Synthesize a known bootstrap at a given SNR and detect it (self-test).
    Selftest {
        #[arg(default_value_t = 3.0)]
        snr_db: f64,
    },
    /// Sweep CFO over an SC16 file and report peak/median per offset.
    Cfoscan {
        file: String,
        #[arg(default_value_t = 1.0)]
        seconds: f64,
    },
    /// Write a synthetic capture (given SNR + CFO) to an SC16 file.
    Synthfile {
        out: String,
        #[arg(default_value_t = 3.0)]
        snr_db: f64,
        #[arg(default_value_t = 0.0)]
        cfo: f64,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let mut sig: Vec<Complex32> = match args.cmd {
        Cmd::Cfoscan { file, seconds } => {
            let sig = load_sc16(&file, seconds)?;
            let det = Detector::new(vec![0.0]);
            let cfos: Vec<f32> = (-80..=80).map(|k| k as f32 * 1000.0).collect();
            println!("CFO sweep over {seconds:.1}s:");
            let mut best = (0.0f32, 0.0f32, 0.0f32);
            for (f, max, pm) in det.sweep_cfo(&sig, &cfos) {
                let bar = "#".repeat((pm.min(60.0)) as usize);
                println!("  {f:+7.0} Hz  pm={pm:5.1}  {bar}");
                if pm > best.2 {
                    best = (f, max, pm);
                }
            }
            println!("\nbest CFO ≈ {:+.0} Hz (peak/median={:.1})", best.0, best.2);
            return Ok(());
        }
        Cmd::Synthfile { out, snr_db, cfo } => {
            let sig = synth_capture_cfo(snr_db, cfo);
            let mut bytes = Vec::with_capacity(sig.len() * 4);
            for c in &sig {
                let i = (c.re * 2048.0).round().clamp(-2047.0, 2047.0) as i16;
                let q = (c.im * 2048.0).round().clamp(-2047.0, 2047.0) as i16;
                bytes.extend_from_slice(&i.to_le_bytes());
                bytes.extend_from_slice(&q.to_le_bytes());
            }
            std::fs::write(&out, &bytes)?;
            println!("wrote synth capture ({} samples, cfo {cfo} Hz) -> {out}", sig.len());
            return Ok(());
        }
        Cmd::Selftest { snr_db } => synth_capture_cfo(snr_db, 0.0),
        Cmd::Decode { file, seconds } => load_sc16(&file, seconds)?,
    };
    if std::env::var("BPS_CONJ").is_ok() {
        for s in sig.iter_mut() {
            *s = s.conj();
        }
        println!("(conjugated input — testing spectral inversion)");
    }
    println!("loaded {} samples ({:.3}s @6.912M)", sig.len(), sig.len() as f64 / 6.912e6);

    // Coarse CFO grid ±20 kHz, 2 kHz steps.
    let cfos: Vec<f32> = (-1..=1).map(|k| k as f32 * 2000.0).collect();
    let det = Detector::new(cfos);
    let a = det.process(&sig);

    println!(
        "resampled to {} @6.144M | corr max={:.4} median={:.5} peak/median={:.1}",
        a.x.len(),
        a.max,
        a.median,
        a.peak_over_median
    );
    println!("found {} candidate bootstrap peak(s)", a.peaks.len());

    if a.peaks.is_empty() {
        println!("\nNo bootstrap detected (peak/median={:.1}). Wrong channel, no ATSC 3.0,", a.peak_over_median);
        println!("or SNR below ~-9 dB in the 4.5 MHz bootstrap band.");
        return Ok(());
    }
    if a.peaks.len() >= 2 {
        let mut d: Vec<usize> = a.peaks.windows(2).map(|w| w[1] - w[0]).collect();
        d.sort();
        let m = d[d.len() / 2];
        println!("median peak spacing = {} @6.144M = {:.3} ms", m, m as f64 / 6.144e6 * 1000.0);
    }

    // Decode every detected frame.
    let all: Vec<bps::detector::FrameDecode> =
        a.peaks.iter().filter_map(|&p0| det.decode_frame(&a, p0)).collect();
    // Raw per-frame dump (first 10) for diagnosis.
    for (fi, fd) in all.iter().take(10).enumerate() {
        println!(
            "  f{:<2} @{:>8} cfo{:+6.0}  shifts {:?}  q {:?}  sig [{:#04x},{:#04x},{}] {}",
            fi,
            fd.p0,
            fd.cfo_hz,
            fd.sig.abs_shift,
            fd.sig.shift_quality.map(|q| q as i32),
            fd.sig.signal[0],
            fd.sig.signal[1],
            fd.sig.signal[2],
            if fd.sig.is_valid() { "VALID" } else { "" }
        );
    }
    let nvalid = all.iter().filter(|fd| fd.sig.is_valid()).count();
    println!("{}/{} single-frame decodes self-validated (per-frame is noisy)", nvalid, a.peaks.len());

    // Robust path: accumulate the relative-shift correlation across all frames.
    match det.decode_accumulated(&a) {
        Some((sig, q, used)) => {
            println!("\n=== ACCUMULATED over {used} frames ===");
            println!("  relative-shift peak/mean quality: {:?}", q.map(|x| x.round()));
            println!(
                "  signalling = sig0={:#04x} BSR={:#04x} preamble_structure={}",
                sig.signal[0], sig.signal[1], sig.signal[2]
            );
            describe(&sig);
        }
        None => println!("nothing to accumulate"),
    }
    Ok(())
}

fn describe(sig: &Signaling) {
    let bw = sig.signal[0] & 0x3;
    let frame_interval = sig.signal[0] >> 2;
    println!("    bandwidth_code={bw} (0=6MHz)  min_time_to_next_code={frame_interval}");
    println!("    BSR coefficient (expect 2) = {}", sig.signal[1]);
    if sig.signal[2] < 160 {
        println!("    preamble_structure {} is a valid A/321 index", sig.signal[2]);
    } else {
        println!("    preamble_structure {} OUT OF RANGE — likely decode error", sig.signal[2]);
    }
}

fn load_sc16(path: &str, secs: f64) -> Result<Vec<Complex32>, Box<dyn std::error::Error>> {
    let mut raw = Vec::new();
    File::open(path)?.read_to_end(&mut raw)?;
    let take = ((raw.len() / 4).min((secs * 6_912_000.0) as usize)) as usize;
    let mut sig = Vec::with_capacity(take);
    for i in 0..take {
        let lo = i * 4;
        let qi = i16::from_le_bytes([raw[lo], raw[lo + 1]]);
        let qq = i16::from_le_bytes([raw[lo + 2], raw[lo + 3]]);
        sig.push(Complex32::new(qi as f32 / 2048.0, qq as f32 / 2048.0));
    }
    Ok(sig)
}

/// Synthesize bootstraps (known signalling) in AWGN at `snr_db`, with a carrier
/// frequency offset of `cfo` Hz applied across the whole 6.912 Msps stream.
fn synth_capture_cfo(snr_db: f64, cfo: f64) -> Vec<Complex32> {
    use bps::bootstrap::Bootstrap;
    use bps::resample::RationalResampler;
    let signal = [0x0Du8, 0x02, 0x5A];
    println!("SELFTEST: signalling {signal:?} at {snr_db} dB SNR, CFO {cfo} Hz");
    let boot = Bootstrap::new();
    let bs_6144 = boot.synthesize(signal);
    let mut up = RationalResampler::new(9, 8, 16);
    let bs = up.process(&bs_6144);
    let sig_pwr: f32 = bs.iter().map(|c| c.norm_sqr()).sum::<f32>() / bs.len() as f32;
    let frame = 50_000usize;
    let nframes = 8;
    let total = frame * nframes;
    let mut out = vec![Complex32::new(0.0, 0.0); total];
    for f in 0..nframes {
        let start = f * frame + 1234;
        for (i, &s) in bs.iter().enumerate() {
            if start + i < total {
                out[start + i] = s;
            }
        }
    }
    // apply CFO at the 6.912 Msps capture rate
    if cfo != 0.0 {
        for (n, s) in out.iter_mut().enumerate() {
            let ph = 2.0 * std::f64::consts::PI * cfo * n as f64 / 6_912_000.0;
            *s *= Complex32::from_polar(1.0, ph as f32);
        }
    }
    let sigma = (sig_pwr / 10f32.powf(snr_db as f32 / 10.0) / 2.0).sqrt();
    let mut rng = Rng::new(0xC0FFEE);
    for s in out.iter_mut() {
        *s += Complex32::new(rng.gauss() * sigma, rng.gauss() * sigma);
    }
    out
}

struct Rng {
    state: u64,
    spare: Option<f32>,
}
impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed | 1, spare: None }
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 40) as f32 / (1u64 << 24) as f32
    }
    fn gauss(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_f32().max(1e-9);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let t = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
}
