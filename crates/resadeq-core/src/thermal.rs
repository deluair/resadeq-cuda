//! Thermal generator forced outage models: two-state Markov (MTTF/MTTR),
//! multi-state derated Markov chains, and ambient-cold correlated failure clusters.

use crate::error::{ResadeqError, ResadeqResult};
use crate::rng::YearRng;

/// Single state inside a multi-state derated thermal Markov model.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkovState {
    /// Human-readable label (e.g., `"full"`, `"derated_50"`, `"forced_out"`).
    pub name: String,
    /// Availability factor in `[0.0, 1.0]` applied to `capacity_mw`.
    pub availability: f64,
}

/// Markov transition specification for a thermal generating unit.
#[derive(Debug, Clone, PartialEq)]
pub enum ThermalOutageModel {
    /// Classical two-state continuous-time Markov chain (`Online` <-> `Outage`).
    ///
    /// Hourly transition probabilities are derived from exact matrix exponential
    /// over `dt = 1.0` hour, guaranteeing stationary outage probability
    /// `EFORd = lambda / (lambda + mu) = mttr / (mttf + mttr)`.
    TwoState {
        /// Mean Time To Failure (hours, `> 0`).
        mttf_h: f64,
        /// Mean Time To Repair (hours, `> 0`).
        mttr_h: f64,
        /// Hourly transition probability `Online -> Outage`.
        p_fail_1h: f64,
        /// Hourly transition probability `Outage -> Online`.
        p_repair_1h: f64,
        /// Exact stationary forced outage rate `EFORd`.
        eford: f64,
    },
    /// General `K`-state derated discrete-time hourly Markov chain.
    MultiState {
        /// States with availability factors in `[0.0, 1.0]`.
        states: Vec<MarkovState>,
        /// Row-major `K x K` transition probability matrix (each row sums to 1.0).
        transition_matrix: Vec<f64>,
        /// Row-major `K x K` cumulative transition probabilities for fast sampling.
        cdf_matrix: Vec<f64>,
        /// Stationary state distribution (sums to 1.0).
        stationary: Vec<f64>,
        /// Cumulative stationary distribution for initial-hour sampling.
        stationary_cdf: Vec<f64>,
    },
}

impl ThermalOutageModel {
    /// Constructs a two-state Markov model from `mttf_h` and `mttr_h` (hours).
    pub fn two_state_mttf_mttr(mttf_h: f64, mttr_h: f64) -> ResadeqResult<Self> {
        if !mttf_h.is_finite() || mttf_h <= 0.0 || !mttr_h.is_finite() || mttr_h <= 0.0 {
            return Err(ResadeqError::InvalidInput(
                "MTTF and MTTR must be finite and > 0".to_string(),
            ));
        }
        let lambda = 1.0 / mttf_h;
        let mu = 1.0 / mttr_h;
        let rate_sum = lambda + mu;
        let eford = lambda / rate_sum;
        if !rate_sum.is_finite() {
            return Err(ResadeqError::InvalidInput(
                "unrepresentable outage rates".into(),
            ));
        }
        let change = -(-rate_sum).exp_m1();
        let p_fail_1h = eford * change;
        let p_repair_1h = (mu / rate_sum) * change;
        Ok(Self::TwoState {
            mttf_h,
            mttr_h,
            p_fail_1h,
            p_repair_1h,
            eford,
        })
    }

    /// Constructs a two-state Markov model from stationary `eford` in `(0, 1)` and `mttr_h > 0`.
    pub fn two_state_eford(eford: f64, mttr_h: f64) -> ResadeqResult<Self> {
        if !eford.is_finite() || !(0.0..1.0).contains(&eford) {
            return Err(ResadeqError::InvalidInput(format!(
                "EFORd must be in [0, 1), got {eford}"
            )));
        }
        if !mttr_h.is_finite() || mttr_h <= 0.0 {
            return Err(ResadeqError::InvalidInput(
                "MTTR must be finite and > 0".to_string(),
            ));
        }
        if eford == 0.0 {
            return Ok(Self::TwoState {
                mttf_h: f64::INFINITY,
                mttr_h,
                p_fail_1h: 0.0,
                p_repair_1h: 1.0,
                eford: 0.0,
            });
        }
        let mttf_h = mttr_h * (1.0 - eford) / eford;
        Self::two_state_mttf_mttr(mttf_h, mttr_h)
    }

    /// Constructs a multi-state derated Markov model from states and a row-major `K x K`
    /// hourly transition probability matrix `transition_matrix`.
    pub fn multi_state(
        states: Vec<MarkovState>,
        transition_matrix: Vec<f64>,
    ) -> ResadeqResult<Self> {
        let k = states.len();
        if k < 2 {
            return Err(ResadeqError::InvalidInput(
                "multi-state Markov model requires at least 2 states".to_string(),
            ));
        }
        if transition_matrix.len() != k * k {
            return Err(ResadeqError::InvalidInput(format!(
                "expected {k}x{k} transition matrix, got len {}",
                transition_matrix.len()
            )));
        }
        for s in &states {
            if !s.availability.is_finite() || s.availability < 0.0 || s.availability > 1.0 {
                return Err(ResadeqError::InvalidInput(format!(
                    "state '{}' availability must be in [0, 1], got {}",
                    s.name, s.availability
                )));
            }
        }
        let mut cdf_matrix = vec![0.0; k * k];
        for r in 0..k {
            let mut sum = 0.0;
            for c in 0..k {
                let p = transition_matrix[r * k + c];
                if !p.is_finite() || p < 0.0 {
                    return Err(ResadeqError::InvalidInput(format!(
                        "invalid transition probability at ({r}, {c}): {p}"
                    )));
                }
                sum += p;
                cdf_matrix[r * k + c] = sum;
            }
            if (sum - 1.0).abs() > 1e-12 {
                return Err(ResadeqError::InvalidInput(format!(
                    "transition matrix row {r} sums to {sum}, expected 1.0"
                )));
            }
            cdf_matrix[r * k + (k - 1)] = 1.0;
        }

        let stationary = compute_stationary_distribution(k, &transition_matrix)?;
        let mut stationary_cdf = vec![0.0; k];
        let mut acc = 0.0;
        for i in 0..k {
            acc += stationary[i];
            stationary_cdf[i] = acc;
        }
        stationary_cdf[k - 1] = 1.0;

        Ok(Self::MultiState {
            states,
            transition_matrix,
            cdf_matrix,
            stationary,
            stationary_cdf,
        })
    }

    /// Convenience builder for a standard 3-state (Online / Derated / Forced Outage) unit.
    pub fn three_state_derated(
        eford_full_out: f64,
        eford_derated: f64,
        derated_availability: f64,
        mttr_full_h: f64,
        mttr_derated_h: f64,
    ) -> ResadeqResult<Self> {
        if !eford_full_out.is_finite()
            || !eford_derated.is_finite()
            || eford_full_out < 0.0
            || eford_derated < 0.0
            || eford_full_out + eford_derated >= 1.0
            || !mttr_full_h.is_finite()
            || mttr_full_h <= 0.0
            || !mttr_derated_h.is_finite()
            || mttr_derated_h <= 0.0
        {
            return Err(ResadeqError::InvalidInput(
                "invalid 3-state derated parameters".to_string(),
            ));
        }
        let pi_0 = 1.0 - eford_full_out - eford_derated;
        let p_20 = -(-1.0 / mttr_full_h).exp_m1();
        let p_10 = -(-1.0 / mttr_derated_h).exp_m1();
        // Set transitions from state 0 to states 1 and 2 to match exact stationary distribution:
        // pi_1 = pi_0 * p_01 / p_10 => p_01 = p_10 * (pi_1 / pi_0)
        // pi_2 = pi_0 * p_02 / p_20 => p_02 = p_20 * (pi_2 / pi_0)
        let p_01 = p_10 * (eford_derated / pi_0);
        let p_02 = p_20 * (eford_full_out / pi_0);
        let p_00 = 1.0 - p_01 - p_02;
        if p_00 < 0.0 {
            return Err(ResadeqError::InvalidInput(
                "3-state transition probabilities infeasible for given EFORd/MTTR".to_string(),
            ));
        }
        let states = vec![
            MarkovState {
                name: "online".to_string(),
                availability: 1.0,
            },
            MarkovState {
                name: "derated".to_string(),
                availability: derated_availability,
            },
            MarkovState {
                name: "forced_out".to_string(),
                availability: 0.0,
            },
        ];
        let matrix = vec![
            p_00,
            p_01,
            p_02,
            p_10,
            1.0 - p_10,
            0.0,
            p_20,
            0.0,
            1.0 - p_20,
        ];
        Self::multi_state(states, matrix)
    }

    /// Returns the exact stationary expected unavailability (`1 - E[availability]`).
    pub fn stationary_unavailability(&self) -> f64 {
        match self {
            Self::TwoState { eford, .. } => *eford,
            Self::MultiState {
                states, stationary, ..
            } => {
                let expected_avail: f64 = states
                    .iter()
                    .zip(stationary.iter())
                    .map(|(s, &p)| s.availability * p)
                    .sum();
                (1.0 - expected_avail).clamp(0.0, 1.0)
            }
        }
    }

    /// Returns discrete availability levels and stationary probabilities for exact COPT convolution.
    pub fn copt_distribution(&self) -> Vec<(f64, f64)> {
        match self {
            Self::TwoState { eford, .. } => {
                vec![(1.0, 1.0 - *eford), (0.0, *eford)]
            }
            Self::MultiState {
                states, stationary, ..
            } => states
                .iter()
                .zip(stationary.iter())
                .map(|(s, &p)| (s.availability, p))
                .collect(),
        }
    }

    /// Samples the initial state index at hour `h = 0` from the exact stationary distribution.
    #[inline]
    pub fn sample_initial_state(&self, rng: &mut YearRng) -> usize {
        let u = rng.next_f64();
        match self {
            Self::TwoState { eford, .. } => {
                if u < *eford {
                    1
                } else {
                    0
                }
            }
            Self::MultiState { stationary_cdf, .. } => {
                for (idx, &c) in stationary_cdf.iter().enumerate() {
                    if u < c {
                        return idx;
                    }
                }
                stationary_cdf.len() - 1
            }
        }
    }

    /// Advances the Markov chain by 1 hour from `state` with an optional failure-rate multiplier
    /// `fail_mult >= 1.0` (used during ambient-cold correlated failure stress).
    #[inline]
    pub fn step(&self, state: usize, fail_mult: f64, rng: &mut YearRng) -> usize {
        let u = rng.next_f64();
        match self {
            Self::TwoState {
                p_fail_1h,
                p_repair_1h,
                ..
            } => {
                if state == 0 {
                    let p = (*p_fail_1h * fail_mult).min(1.0);
                    if u < p {
                        1
                    } else {
                        0
                    }
                } else if u < *p_repair_1h {
                    0
                } else {
                    1
                }
            }
            Self::MultiState {
                states, cdf_matrix, ..
            } => {
                let k = states.len();
                let row = state.min(k - 1);
                if (fail_mult - 1.0).abs() < 1e-12 || row != 0 {
                    let base = row * k;
                    for c in 0..k {
                        if u < cdf_matrix[base + c] {
                            return c;
                        }
                    }
                    k - 1
                } else {
                    // Scale transitions out of full-capacity state 0 during cold-weather stress.
                    let base = 0;
                    let mut p_stay = cdf_matrix[base];
                    let p_leave = ((1.0 - p_stay) * fail_mult).min(1.0);
                    p_stay = 1.0 - p_leave;
                    if u < p_stay {
                        return 0;
                    }
                    let denom = (1.0 - cdf_matrix[base]).max(1e-15);
                    let rem_u = (u - p_stay) / p_leave.max(1e-15);
                    for c in 1..k {
                        let cum = (cdf_matrix[base + c] - cdf_matrix[base]) / denom;
                        if rem_u < cum {
                            return c;
                        }
                    }
                    k - 1
                }
            }
        }
    }

    /// Availability factor `[0.0, 1.0]` for the given state index.
    #[inline]
    pub fn availability(&self, state: usize) -> f64 {
        match self {
            Self::TwoState { .. } => {
                if state == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::MultiState { states, .. } => states[state.min(states.len() - 1)].availability,
        }
    }

    /// Samples exact geometric holding time `dwell >= 1` (hours) in `state` and the next
    /// distinct state index upon transition. Returns `(dwell_hours, next_state)`.
    #[inline]
    pub fn sample_jump(
        &self,
        state: usize,
        max_horizon: usize,
        rng: &mut YearRng,
    ) -> (usize, usize) {
        match self {
            Self::TwoState {
                p_fail_1h,
                p_repair_1h,
                ..
            } => {
                let p_leave = if state == 0 { *p_fail_1h } else { *p_repair_1h };
                let p_stay = 1.0 - p_leave;
                if p_stay >= 1.0 {
                    return (max_horizon, state);
                }
                if p_stay <= 0.0 {
                    return (1, 1 - state);
                }
                let u = (1.0 - rng.next_f64()).max(1e-15);
                let steps = (u.ln() / p_stay.ln()).floor().max(0.0);
                let dwell = 1 + (steps.min(max_horizon as f64) as usize);
                (dwell, 1 - state)
            }
            Self::MultiState {
                states,
                transition_matrix,
                ..
            } => {
                let k = states.len();
                let row = state.min(k - 1);
                let base = row * k;
                let p_stay = transition_matrix[base + row].clamp(0.0, 1.0);
                let p_leave = (1.0 - p_stay).max(0.0);
                if p_leave <= 1e-15 || p_stay >= 1.0 {
                    return (max_horizon, row);
                }
                let dwell = if p_stay <= 0.0 {
                    1
                } else {
                    let u = (1.0 - rng.next_f64()).max(1e-15);
                    let steps = (u.ln() / p_stay.ln()).floor().max(0.0);
                    1 + (steps.min(max_horizon as f64) as usize)
                };
                let target = rng.next_f64() * p_leave;
                let mut acc = 0.0;
                let mut next_s = row;
                for c in 0..k {
                    if c == row {
                        continue;
                    }
                    acc += transition_matrix[base + c];
                    next_s = c;
                    if target < acc {
                        break;
                    }
                }
                (dwell, next_s)
            }
        }
    }
}

/// Computes the stationary distribution `pi` satisfying `pi * P = pi` via linear solve
/// (`(P^T - I) pi = 0` with normalization row `sum(pi) = 1`) using column-pivoted Householder QR.
fn compute_stationary_distribution(k: usize, p: &[f64]) -> ResadeqResult<Vec<f64>> {
    let mut a = vec![0.0; k * k];
    let mut b = vec![0.0; k];
    for r in 0..(k - 1) {
        for c in 0..k {
            a[r * k + c] = p[c * k + r] - if r == c { 1.0 } else { 0.0 };
        }
        b[r] = 0.0;
    }
    for c in 0..k {
        a[(k - 1) * k + c] = 1.0;
    }
    b[k - 1] = 1.0;

    let mut order: Vec<_> = (0..k).collect();
    let mut v = vec![0.; k];
    for j in 0..k {
        let mut pivot = j;
        let mut best = 0.;
        for col in j..k {
            let norm = (j..k).map(|r| a[r * k + col].powi(2)).sum::<f64>().sqrt();
            if norm > best {
                pivot = col;
                best = norm;
            }
        }
        if best <= f64::EPSILON * k as f64 * (k as f64).sqrt() {
            return Err(ResadeqError::InvalidInput(
                "rank-deficient Markov balance equations, stationary law not identifiable".into(),
            ));
        }
        order.swap(j, pivot);
        for r in 0..k {
            a.swap(r * k + j, r * k + pivot);
            v[r] = a[r * k + j];
        }
        v[j] += best.copysign(v[j]);
        let beta = 2. / v[j..].iter().map(|x| x * x).sum::<f64>();
        for col in j..k {
            let factor = beta * (j..k).map(|r| v[r] * a[r * k + col]).sum::<f64>();
            for r in j..k {
                a[r * k + col] -= factor * v[r];
            }
        }
        let factor = beta * (j..k).map(|r| v[r] * b[r]).sum::<f64>();
        for r in j..k {
            b[r] -= factor * v[r];
        }
    }

    let mut x = vec![0.0; k];
    for r in (0..k).rev() {
        let mut sum = b[r];
        for c in (r + 1)..k {
            sum -= a[r * k + c] * x[c];
        }
        x[r] = sum / a[r * k + r];
    }
    for (j, &idx) in order.iter().enumerate() {
        v[idx] = x[j];
    }
    let mut x = v;
    if x.iter().any(|val| !val.is_finite() || *val < -1e-10) {
        return Err(ResadeqError::NumericalError(
            "invalid stationary probabilities".into(),
        ));
    }
    let total: f64 = x.iter().map(|v| v.max(0.0)).sum();
    if total <= 0.0 {
        return Err(ResadeqError::NumericalError(
            "failed to compute stationary distribution".to_string(),
        ));
    }
    for v in &mut x {
        *v = v.max(0.0) / total;
    }
    for j in 0..k {
        let predicted = (0..k).map(|r| x[r] * p[r * k + j]).sum::<f64>();
        if (predicted - x[j]).abs() > 1e-10 {
            return Err(ResadeqError::NumericalError(
                "stationary balance residual exceeds tolerance".into(),
            ));
        }
    }
    Ok(x)
}

/// Dispatchable thermal generator with forced outage Markov chain.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalUnit {
    /// Unit identifier.
    pub id: String,
    /// Zero-based zone index.
    pub zone_idx: usize,
    /// Nameplate / seasonal maximum capacity (MW).
    pub capacity_mw: f64,
    /// Forced outage Markov chain model.
    pub outage_model: ThermalOutageModel,
}

impl ThermalUnit {
    /// Validates a thermal unit definition.
    pub fn validate(&self, n_zones: usize) -> ResadeqResult<()> {
        if self.zone_idx >= n_zones {
            return Err(ResadeqError::InvalidInput(format!(
                "unit '{}' zone_idx {} >= n_zones {}",
                self.id, self.zone_idx, n_zones
            )));
        }
        if !self.capacity_mw.is_finite() || self.capacity_mw < 0.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "unit '{}' capacity_mw must be finite and >= 0",
                self.id
            )));
        }
        Ok(())
    }
}

/// Ambient-temperature / common-mode correlated failure cluster (e.g. winter cold-snap
/// gas supply freeze-offs affecting multiple gas/thermal generators simultaneously).
#[derive(Debug, Clone, PartialEq)]
pub struct FailureCluster {
    /// Cluster identifier.
    pub id: String,
    /// Zone index whose ambient temperature drives this cluster.
    pub zone_idx: usize,
    /// Indices into `AdequacySystem::thermal_units`.
    pub unit_indices: Vec<usize>,
    /// Ambient temperature threshold (deg C) below which cold-snap risk activates.
    pub cold_threshold_c: f64,
    /// Severe cold temperature (deg C) at which common-mode trigger reaches full intensity.
    pub severe_cold_c: f64,
    /// Hourly probability of entering a cluster common-mode freeze/curtailment event at `<= severe_cold_c`.
    pub common_mode_onset_prob: f64,
    /// Mean duration (hours) of a common-mode cluster event (`>= 1`).
    pub mean_duration_h: f64,
    /// Multiplicative factor applied to unit failure transitions when `temp <= cold_threshold_c`.
    pub cold_fail_multiplier: f64,
    /// Availability cap `[0.0, 1.0]` applied to cluster units while the common-mode event is active.
    pub cluster_availability_cap: f64,
}

impl FailureCluster {
    /// Validates a correlated failure cluster definition.
    pub fn validate(&self, n_zones: usize, n_units: usize) -> ResadeqResult<()> {
        if self.zone_idx >= n_zones {
            return Err(ResadeqError::InvalidInput(format!(
                "cluster '{}' zone_idx {} >= n_zones {}",
                self.id, self.zone_idx, n_zones
            )));
        }
        for &idx in &self.unit_indices {
            if idx >= n_units {
                return Err(ResadeqError::InvalidInput(format!(
                    "cluster '{}' unit index {} >= n_units {}",
                    self.id, idx, n_units
                )));
            }
        }
        if !self.cold_threshold_c.is_finite()
            || !self.severe_cold_c.is_finite()
            || self.severe_cold_c >= self.cold_threshold_c
        {
            return Err(ResadeqError::InvalidInput(format!(
                "cluster '{}' severe_cold_c must be < cold_threshold_c",
                self.id
            )));
        }
        if !self.common_mode_onset_prob.is_finite()
            || self.common_mode_onset_prob < 0.0
            || self.common_mode_onset_prob > 1.0
        {
            return Err(ResadeqError::InvalidInput(format!(
                "cluster '{}' common_mode_onset_prob must be in [0, 1]",
                self.id
            )));
        }
        if !self.mean_duration_h.is_finite() || self.mean_duration_h < 1.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "cluster '{}' mean_duration_h must be >= 1",
                self.id
            )));
        }
        if !self.cold_fail_multiplier.is_finite() || self.cold_fail_multiplier < 1.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "cluster '{}' cold_fail_multiplier must be >= 1.0",
                self.id
            )));
        }
        if !self.cluster_availability_cap.is_finite()
            || self.cluster_availability_cap < 0.0
            || self.cluster_availability_cap > 1.0
        {
            return Err(ResadeqError::InvalidInput(format!(
                "cluster '{}' cluster_availability_cap must be in [0, 1]",
                self.id
            )));
        }
        Ok(())
    }

    /// Computes `(cold_severity in [0,1], p_recover)` for ambient temperature `temp_c`.
    #[inline]
    pub fn hourly_rates(&self, temp_c: f64) -> (f64, f64) {
        let p_recover = 1.0 / self.mean_duration_h;
        if temp_c >= self.cold_threshold_c {
            return (0.0, p_recover);
        }
        let span = (self.cold_threshold_c - self.severe_cold_c).max(1e-6);
        let sev = ((self.cold_threshold_c - temp_c) / span).clamp(0.0, 1.0);
        (sev, p_recover)
    }
}
