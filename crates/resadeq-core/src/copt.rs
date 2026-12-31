//! Exact analytical Capacity Outage Probability Table (COPT) evaluator
//! for single-node zero-storage systems with independent two-state or multi-state thermal units.

use crate::error::{ResadeqError, ResadeqResult};
use crate::model::AdequacySystem;

/// Exact analytical reliability metrics derived from COPT convolution.
#[derive(Debug, Clone, PartialEq)]
pub struct CoptMetrics {
    /// Exact Loss-of-Load Hours (hours/yr).
    pub lolh_hours_per_yr: f64,
    /// Exact Daily-Peak Loss-of-Load Expectation (days/yr, evaluating each day's peak net-load hour).
    pub lole_daily_peak_days_per_yr: f64,
    /// Exact Expected Unserved Energy (MWh/yr).
    pub eue_mwh_per_yr: f64,
    /// Exact Normalized EUE (ppm).
    pub neue_ppm: f64,
    /// Total installed thermal capacity (MW).
    pub total_thermal_mw: f64,
    /// Number of discrete capacity states in the rounded COPT table.
    pub table_states: usize,
}

/// Computes exact COPT metrics on a single-zone, zero-storage, zero-cluster system
/// with capacity grid resolution `step_mw` (e.g. `1.0` MW; use `0.5` or `1.0` for exact match
/// when unit capacities are integer MW).
pub fn evaluate_exact_copt(system: &AdequacySystem, step_mw: f64) -> ResadeqResult<CoptMetrics> {
    system.validate()?;
    if system.zones.len() != 1 {
        return Err(ResadeqError::InvalidInput(
            "exact COPT requires a single-zone system".to_string(),
        ));
    }
    if !system.storage_units.is_empty() || !system.hydro_units.is_empty() {
        return Err(ResadeqError::InvalidInput(
            "exact COPT assumes zero chronological storage/hydro units".to_string(),
        ));
    }
    if !system.failure_clusters.is_empty() {
        return Err(ResadeqError::InvalidInput(
            "exact COPT assumes independent thermal outages (no failure clusters)".to_string(),
        ));
    }
    if !step_mw.is_finite() || step_mw <= 0.0 {
        return Err(ResadeqError::InvalidInput(
            "COPT step_mw must be finite and > 0".to_string(),
        ));
    }

    if !system.weather_years.is_empty() {
        return Err(ResadeqError::InvalidInput(
            "COPT requires a single fixed weather trace".into(),
        ));
    }
    let total_thermal = system.total_thermal_mw();
    let max_bins = system.thermal_units.iter().try_fold(1usize, |bins, u| {
        bins.checked_add((u.capacity_mw / step_mw).round() as usize)
            .filter(|&n| n <= 10_000_000)
            .ok_or_else(|| {
                ResadeqError::InvalidInput("COPT exceeds 10 million bins, increase step_mw".into())
            })
    })?;
    let mut probs = vec![0.0_f64; max_bins];
    probs[0] = 1.0;
    let mut current_max_bin = 0usize;

    // Convolve each unit's discrete stationary availability distribution.
    for unit in &system.thermal_units {
        let dist = unit.outage_model.copt_distribution();
        let unit_max_bin = ((unit.capacity_mw / step_mw).round() as usize).min(max_bins - 1);
        let new_max_bin = (current_max_bin + unit_max_bin).min(max_bins - 1);
        let mut next = vec![0.0_f64; new_max_bin + 1];

        for &(avail, p) in &dist {
            if p <= 0.0 {
                continue;
            }
            let cap_bin = ((unit.capacity_mw * avail / step_mw).round() as usize).min(unit_max_bin);
            for (b, &pb) in probs.iter().enumerate().take(current_max_bin + 1) {
                if pb > 0.0 {
                    let nb = (b + cap_bin).min(new_max_bin);
                    next[nb] += pb * p;
                }
            }
        }
        probs[..(new_max_bin + 1)].copy_from_slice(&next[..(new_max_bin + 1)]);
        current_max_bin = new_max_bin;
    }

    // Build cumulative probability `P(Available < x)` and expected shortfall `E[(x - Available)+]`.
    // Let `avail_mw[b] = b * step_mw`.
    let n_bins = current_max_bin + 1;
    let mut cum_prob_lt = vec![0.0_f64; n_bins + 1];
    let mut expected_shortfall_at_bin = vec![0.0_f64; n_bins + 1];
    let mut running_p = 0.0;
    let mut running_e = 0.0;
    for b in 0..n_bins {
        cum_prob_lt[b] = running_p;
        expected_shortfall_at_bin[b] = running_e;
        running_p += probs[b];
        running_e += probs[b] * (b as f64) * step_mw;
    }
    cum_prob_lt[n_bins] = running_p;
    expected_shortfall_at_bin[n_bins] = running_e;

    // Exact evaluation for arbitrary net load `req_mw`:
    // P(Avail < req_mw) and E[(req_mw - Avail)+] = sum_{b: b*step < req_mw} P(b) * (req_mw - b*step).
    let eval_hour = |req_mw: f64| -> (f64, f64) {
        if req_mw <= 1e-12 {
            return (0.0, 0.0);
        }
        // Smallest bin index `k` such that `k * step_mw >= req_mw - 1e-12` (so `b < k` means `b*step < req_mw`).
        let k = ((req_mw - 1e-12) / step_mw).ceil().max(0.0) as usize;
        let k_clamped = k.min(n_bins);
        let p_lt = cum_prob_lt[k_clamped];
        let eue = (req_mw * p_lt - expected_shortfall_at_bin[k_clamped]).max(0.0);
        (p_lt, eue)
    };

    let zone = &system.zones[0];
    let mut lolh = 0.0;
    let mut eue = 0.0;
    let hours = system.hours_per_year;
    let n_days = hours.div_ceil(24);
    let mut lole_peak = 0.0;

    for h in 0..hours {
        let req = (zone.load_mw[h] - zone.renewable_mw[h] - zone.firm_capacity_mw).max(0.0);
        let (p, e) = eval_hour(req);
        lolh += p;
        eue += e;
    }

    for d in 0..n_days {
        let mut peak_req = 0.0_f64;
        for h in d * 24..((d + 1) * 24).min(hours) {
            let req = (zone.load_mw[h] - zone.renewable_mw[h] - zone.firm_capacity_mw).max(0.0);
            if req > peak_req {
                peak_req = req;
            }
        }
        let (p_peak, _) = eval_hour(peak_req);
        lole_peak += p_peak;
    }

    let ann_demand = system.base_annual_energy_mwh();
    let neue_ppm = if ann_demand > 0.0 {
        (eue / ann_demand) * 1_000_000.0
    } else {
        0.0
    };

    Ok(CoptMetrics {
        lolh_hours_per_yr: lolh,
        lole_daily_peak_days_per_yr: lole_peak,
        eue_mwh_per_yr: eue,
        neue_ppm,
        total_thermal_mw: total_thermal,
        table_states: n_bins,
    })
}
