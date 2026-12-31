//! Integer single-area Monte Carlo screening shared with the Metal backend.
use crate::{trace::Trace, ResadeqError::InvalidInput, ResadeqResult};

/// Validated annual residual demand and hypothetical supply (whole MW).
pub struct Screen {
    residual: Vec<i32>,
    block: i32,
    power: i32,
}

/// Annual outcomes in days, hours and MWh, in simulation order.
pub type Annual = [i32; 3];

/// A 32-bit permutation of a unique (year, hour) counter.
#[inline(always)]
fn draw(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

impl Screen {
    /// Subtract always-available firm generation. The additional block trips
    /// as one unit. A lossless four-hour battery starts each year full.
    pub fn new(trace: &Trace, firm: i32, block: i32, power: i32) -> ResadeqResult<Self> {
        if !(0..=1_000_000).contains(&firm)
            || !(0..=1_000_000).contains(&block)
            || !(0..=1_000_000).contains(&power)
            || trace.demand.len() != 8760
            || trace.wind.len() != 8760
            || trace.solar.len() != 8760
        {
            return Err(InvalidInput(
                "screen requires 8760 hours and capacities in 0..=1000000 MW".into(),
            ));
        }
        let mut residual = Vec::with_capacity(8760);
        let mut worst = 0i64;
        for ((&d, &w), &s) in trace.demand.iter().zip(&trace.wind).zip(&trace.solar) {
            let net = (d - (w + s)).round();
            if !(-1e6..=1e6).contains(&net) {
                return Err(InvalidInput("screen net load outside ±1000000 MW".into()));
            }
            let r = net as i32 - firm;
            worst += i64::from(r.max(0));
            residual.push(r);
        }
        if worst > i64::from(i32::MAX) {
            return Err(InvalidInput(
                "annual deficit exceeds screen integer range".into(),
            ));
        }
        Ok(Self {
            residual,
            block,
            power,
        })
    }

    /// Input for the stand-alone Metal runner.
    pub fn residual_mw(&self) -> &[i32] {
        &self.residual
    }

    /// Fill preallocated outputs with independent chronological runs. Each
    /// 32-year tile fits in L1. Lanes share the same hour, never battery state.
    pub fn run(&self, seed: u32, threads: usize, out: &mut [Annual]) -> ResadeqResult<()> {
        if out.is_empty() || out.len() > u32::MAX as usize / 8760 || threads == 0 || threads > 1024
        {
            return Err(InvalidInput("invalid screen year or worker count".into()));
        }
        const N: usize = 32;
        let chunk = out.len().div_ceil(threads).next_multiple_of(N);
        std::thread::scope(|scope| {
            for (part, years) in out.chunks_mut(chunk).enumerate() {
                scope.spawn(move || {
                    for (batch, rows) in years.chunks_mut(N).enumerate() {
                        let start = part * chunk + batch * N;
                        let mut soc = [4 * self.power; N];
                        let mut cutoff = [u32::MAX / 17; N];
                        let mut skipped = 0;
                        let mut recharge = 4;
                        let mut days = [0; N];
                        let mut hours = [0; N];
                        let mut energy = [0; N];
                        for (day, profile) in self.residual.as_chunks::<24>().0.iter().enumerate() {
                            let before = hours;
                            for (h, &res) in profile.iter().enumerate() {
                                let t = (day * 24 + h) as u32;
                                let random = |j: usize| {
                                    draw(
                                        (((start + j) as u32).wrapping_mul(8760).wrapping_add(t))
                                            ^ seed,
                                    )
                                };
                                // Four hours of guaranteed full-power charging fill every path.
                                if recharge >= 4 && res <= 0 {
                                    skipped += 1;
                                    continue;
                                }
                                // During a surplus, a draw below p_fail or above the
                                // persistence cutoff sets the same state for either prior
                                // state. Only the last such draw can affect dispatch.
                                if skipped > 0 {
                                    for (j, limit) in cutoff.iter_mut().enumerate() {
                                        let offset = ((start + j) as u32).wrapping_mul(8760);
                                        for hour in (t - skipped..t).rev() {
                                            let x = draw(offset.wrapping_add(hour) ^ seed);
                                            if hour == 0 || !(0x00800000..0xf8000000).contains(&x) {
                                                *limit = if x < *limit {
                                                    0xf8000000
                                                } else {
                                                    0x00800000
                                                };
                                                break;
                                            }
                                        }
                                    }
                                    skipped = 0;
                                }
                                recharge = if res <= -self.power { recharge + 1 } else { 0 };
                                for j in 0..N {
                                    let down = random(j) < cutoff[j];
                                    cutoff[j] = if down { 0xf8000000 } else { 0x00800000 };
                                    let gap = res - if down { 0 } else { self.block };
                                    let used = gap.clamp(-self.power, self.power).min(soc[j]);
                                    soc[j] = (soc[j] - used).min(4 * self.power);
                                    let lost = (gap - used).max(0);
                                    hours[j] += i32::from(lost > 0);
                                    energy[j] += lost;
                                }
                            }
                            for j in 0..N {
                                days[j] += i32::from(hours[j] > before[j]);
                            }
                        }
                        for (j, row) in rows.iter_mut().enumerate() {
                            *row = [days[j], hours[j], energy[j]];
                        }
                    }
                });
            }
        });
        Ok(())
    }
}
