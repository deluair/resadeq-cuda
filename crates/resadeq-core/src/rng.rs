//! Deterministic counter-based PRNG and normal variate helpers for Common Random Numbers (CRN).
//!
//! Every simulated year `y` and stream `s` derives an independent, thread-count-invariant
//! `Xoshiro256++` or `SplitMix64` state from `(base_seed, y, s)` so that parallel execution
//! across `std::thread::scope` produces bit-identical results regardless of worker thread count
//! and preserves CRN during ELCC bisection.

/// Stateless SplitMix64 mixing step.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Derives a deterministic 64-bit substream seed from `(base_seed, year_idx, stream_idx)`.
#[inline]
pub fn derive_stream_seed(base_seed: u64, year_idx: u64, stream_idx: u64) -> u64 {
    let h1 = splitmix64(base_seed ^ year_idx.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    splitmix64(h1 ^ stream_idx.wrapping_mul(0xA076_1D64_78BD_642F))
}

/// Fast, deterministic Xoshiro256++ generator for per-year chronological trajectories.
#[derive(Debug, Clone)]
pub struct YearRng {
    s: [u64; 4],
}

impl YearRng {
    /// Creates a new `YearRng` deterministically seeded by `(base_seed, year_idx, stream_idx)`.
    #[inline]
    pub fn from_counter(base_seed: u64, year_idx: usize, stream_idx: usize) -> Self {
        let mut z = derive_stream_seed(base_seed, year_idx as u64, stream_idx as u64);
        let s0 = splitmix64(z);
        z = s0;
        let s1 = splitmix64(z);
        z = s1;
        let s2 = splitmix64(z);
        z = s2;
        let s3 = splitmix64(z);
        Self {
            s: [s0, s1, s2, s3],
        }
    }

    /// Generates the next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Use top 53 bits for exact IEEE-754 mantissa precision.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a standard normal `N(0, 1)` variate via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = (self.next_f64()).max(1e-15);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        r * theta.cos()
    }
}
