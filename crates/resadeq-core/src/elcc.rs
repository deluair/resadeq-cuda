//! Common-Random-Numbers (CRN) safeguarded Brent / bisection solver for
//! Marginal ELCC and Average / Portfolio ELCC accreditation against LOLE (0.1 days/yr),
//! LOLH, and EUE reliability targets.

use crate::error::{ResadeqError, ResadeqResult};
use crate::model::{AdequacySystem, ReliabilityMetrics, SimulationConfig};
use crate::sim::run_sequential_mc;
use crate::storage::StorageUnit;

/// Reliability metric used as the ELCC equivalence target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ElccTarget {
    /// LOLE in days/yr (industry standard `0.1` days/yr = 1 day in 10 years).
    LoleDaysPerYr(f64),
    /// LOLH in hours/yr.
    LolhHoursPerYr(f64),
    /// EUE in MWh/yr.
    EueMwhPerYr(f64),
}

impl ElccTarget {
    /// Extracts the scalar reliability metric from `ReliabilityMetrics` corresponding to `self`.
    #[inline]
    pub fn extract(self, m: &ReliabilityMetrics) -> f64 {
        match self {
            Self::LoleDaysPerYr(_) => m.lole_days_per_yr,
            Self::LolhHoursPerYr(_) => m.lolh_hours_per_yr,
            Self::EueMwhPerYr(_) => m.eue_mwh_per_yr,
        }
    }

    /// Returns the numeric target value.
    #[inline]
    pub fn value(self) -> f64 {
        match self {
            Self::LoleDaysPerYr(v) | Self::LolhHoursPerYr(v) | Self::EueMwhPerYr(v) => v,
        }
    }
}

/// Candidate resource addition used for Marginal or Average ELCC accreditation.
#[derive(Debug, Clone, PartialEq)]
pub enum ElccResource {
    /// Hourly renewable generation profile (MW per hour, length = `hours_per_year`) added to `zone_idx`.
    RenewableProfile {
        /// Target zone index.
        zone_idx: usize,
        /// Nameplate capacity (MW, `> 0`) represented by `hourly_mw`.
        nameplate_mw: f64,
        /// Hourly generation profile (MW, length = `hours_per_year`) matching `nameplate_mw`.
        hourly_mw: Vec<f64>,
    },
    /// Battery storage unit addition (power scaled by nameplate MW, energy by duration hours).
    BatteryStorage {
        /// Storage unit template (power/energy capacities represent total nameplate).
        unit: StorageUnit,
    },
    /// Combined portfolio of zonal renewable additions and storage units.
    Portfolio {
        /// Total nameplate MW for percentage reporting (`> 0`).
        nameplate_mw: f64,
        /// Per-zone hourly renewable additions `(zone_idx, hourly_mw)`.
        renewables: Vec<(usize, Vec<f64>)>,
        /// Storage units to add.
        storage_units: Vec<StorageUnit>,
    },
}

impl ElccResource {
    /// Total nameplate capacity (MW) of the candidate resource.
    pub fn nameplate_mw(&self) -> f64 {
        match self {
            Self::RenewableProfile { nameplate_mw, .. } => *nameplate_mw,
            Self::BatteryStorage { unit } => unit.discharge_power_mw,
            Self::Portfolio { nameplate_mw, .. } => *nameplate_mw,
        }
    }

    /// Applies the resource scaled by `scale` (`1.0` = full resource) to `sys`.
    pub fn apply_to_system(&self, sys: &mut AdequacySystem, scale: f64) -> ResadeqResult<()> {
        match self {
            Self::RenewableProfile {
                zone_idx,
                hourly_mw,
                ..
            } => {
                let z = sys.zones.get_mut(*zone_idx).ok_or_else(|| {
                    ResadeqError::InvalidInput(format!("invalid ELCC zone_idx {zone_idx}"))
                })?;
                if hourly_mw.len() != sys.hours_per_year
                    || hourly_mw.iter().any(|x| !x.is_finite() || *x < 0.)
                {
                    return Err(ResadeqError::InvalidInput(
                        "ELCC invalid hourly_mw profile".to_string(),
                    ));
                }
                for (h, &v) in hourly_mw.iter().enumerate() {
                    z.renewable_mw[h] += v * scale;
                }
                for wy in &mut sys.weather_years {
                    for (h, &v) in hourly_mw.iter().enumerate() {
                        wy.renewable_mw[*zone_idx][h] += v * scale;
                    }
                }
            }
            Self::BatteryStorage { unit } => {
                let mut scaled = unit.clone();
                scaled.charge_power_mw *= scale;
                scaled.discharge_power_mw *= scale;
                scaled.energy_max_mwh *= scale;
                scaled.energy_min_mwh *= scale;
                scaled.initial_energy_mwh *= scale;
                sys.storage_units.push(scaled);
            }
            Self::Portfolio {
                renewables,
                storage_units,
                ..
            } => {
                for (zone_idx, hourly_mw) in renewables {
                    let z = sys.zones.get_mut(*zone_idx).ok_or_else(|| {
                        ResadeqError::InvalidInput(format!("invalid ELCC zone_idx {zone_idx}"))
                    })?;
                    if hourly_mw.len() != sys.hours_per_year
                        || hourly_mw.iter().any(|x| !x.is_finite() || *x < 0.)
                    {
                        return Err(ResadeqError::InvalidInput(
                            "ELCC portfolio invalid hourly_mw profile".to_string(),
                        ));
                    }
                    for (h, &v) in hourly_mw.iter().enumerate() {
                        z.renewable_mw[h] += v * scale;
                    }
                    for wy in &mut sys.weather_years {
                        for (h, &v) in hourly_mw.iter().enumerate() {
                            wy.renewable_mw[*zone_idx][h] += v * scale;
                        }
                    }
                }
                for unit in storage_units {
                    let mut scaled = unit.clone();
                    scaled.charge_power_mw *= scale;
                    scaled.discharge_power_mw *= scale;
                    scaled.energy_max_mwh *= scale;
                    scaled.energy_min_mwh *= scale;
                    scaled.initial_energy_mwh *= scale;
                    sys.storage_units.push(scaled);
                }
            }
        }
        Ok(())
    }
}

/// Configuration for ELCC bisection / Brent root finding.
#[derive(Debug, Clone, PartialEq)]
pub struct ElccConfig {
    /// Target reliability metric type (`LoleDaysPerYr`, `LolhHoursPerYr`, or `EueMwhPerYr`).
    pub target: ElccTarget,
    /// Zone index where equivalent firm capacity is placed (typically load center / zone 0).
    pub firm_zone_idx: usize,
    /// Whether Average ELCC first calibrates `base_system` to `target.value()` via firm capacity offset.
    pub calibrate_base_to_target: bool,
    /// Firm capacity tolerance (MW) stopping criterion.
    pub tol_mw: f64,
    /// Metric tolerance stopping criterion.
    pub tol_metric: f64,
    /// Maximum root-finding iterations per stage.
    pub max_iters: usize,
}

impl ElccConfig {
    fn validate(&self, system: &AdequacySystem) -> ResadeqResult<()> {
        if self.firm_zone_idx >= system.zones.len()
            || !self.target.value().is_finite()
            || self.target.value() < 0.
            || !self.tol_mw.is_finite()
            || self.tol_mw <= 0.
            || !self.tol_metric.is_finite()
            || self.tol_metric < 0.
            || self.max_iters == 0
        {
            return Err(ResadeqError::InvalidInput(
                "invalid ELCC zone, target, tolerance or iteration limit".into(),
            ));
        }
        Ok(())
    }
}

impl Default for ElccConfig {
    fn default() -> Self {
        Self {
            target: ElccTarget::LoleDaysPerYr(0.1),
            firm_zone_idx: 0,
            calibrate_base_to_target: true,
            tol_mw: 0.25,
            tol_metric: 1e-4,
            max_iters: 35,
        }
    }
}

/// Result of a Marginal or Average/Portfolio ELCC run.
#[derive(Debug, Clone, PartialEq)]
pub struct ElccResult {
    /// Accreditation kind (`"marginal"` or `"average"`).
    pub kind: String,
    /// Accredited firm capacity equivalent (MW).
    pub elcc_mw: f64,
    /// Accredited capacity factor (`elcc_mw / resource_nameplate_mw`, in `[0, 1]`).
    pub elcc_fraction: f64,
    /// Nameplate MW evaluated (`delta_mw` for marginal, portfolio nameplate for average).
    pub evaluated_nameplate_mw: f64,
    /// Firm capacity calibration offset applied to base system to hit target (0.0 if uncalibrated).
    pub base_calibration_mw: f64,
    /// Baseline reliability metric before adding the evaluated resource.
    pub base_metric: f64,
    /// Reliability metric after adding the evaluated resource (before firm equivalence removal).
    pub post_metric: f64,
    /// Final reliability metric at the converged ELCC solution.
    pub matched_metric: f64,
    /// Number of sequential MC evaluations executed during root finding.
    pub evaluations: usize,
    /// Final bracket width (MW).
    pub bracket_width_mw: f64,
}

/// Safeguarded Brent-Bisection root finder for a monotonically non-increasing function `f(x)`
/// where `f(lo) >= 0 >= f(hi)` (or `f(lo) <= 0 <= f(hi)`).
#[allow(clippy::too_many_arguments)]
fn brent_bisect_monotone<F>(
    mut a: f64,
    mut b: f64,
    mut fa: f64,
    mut fb: f64,
    tol_x: f64,
    tol_f: f64,
    max_iters: usize,
    mut eval: F,
) -> ResadeqResult<(f64, f64, usize, f64)>
where
    F: FnMut(f64) -> ResadeqResult<f64>,
{
    if fa.abs() <= tol_f {
        return Ok((a, fa, 0, (b - a).abs()));
    }
    if fb.abs() <= tol_f {
        return Ok((b, fb, 0, (b - a).abs()));
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(ResadeqError::NumericalError(format!(
            "ELCC root not bracketed on [{a:.3}, {b:.3}]: f(a)={fa:.6}, f(b)={fb:.6}"
        )));
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    let mut evals = 0usize;

    for _ in 0..max_iters {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol_x;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb.abs() <= tol_f {
            return Ok((b, fb, evals, (c - b).abs()));
        }

        // Attempt inverse quadratic interpolation or secant step when safe; fall back to bisection.
        if e.abs() >= tol1 && fa.abs() > fb.abs() && (fa - fb).abs() > 1e-12 {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() < 1e-12 {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q1 = fa / fc;
                let r1 = fb / fc;
                let p_val = s * (2.0 * xm * q1 * (q1 - r1) - (b - a) * (r1 - 1.0));
                let q_val = (q1 - 1.0) * (r1 - 1.0) * (s - 1.0);
                (p_val, q_val)
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if q.abs() > 1e-14 && 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += if xm >= 0.0 { tol1 } else { -tol1 };
        }
        fb = eval(b)?;
        evals += 1;
    }

    if fb.abs() <= tol_f {
        return Ok((b, fb, evals, (c - b).abs()));
    }
    Err(ResadeqError::NumericalError(
        "ELCC iteration limit reached".into(),
    ))
}

/// Calibrates `base_system` by adjusting `zones[firm_zone_idx].firm_capacity_mw` via CRN
/// Brent/bisection so the reliability metric matches `target.value()`.
/// Returns `(calibration_offset_mw, calibrated_metric, eval_count)`.
pub fn calibrate_system_to_target(
    base_system: &AdequacySystem,
    sim_cfg: &SimulationConfig,
    elcc_cfg: &ElccConfig,
) -> ResadeqResult<(f64, f64, usize)> {
    base_system.validate()?;
    sim_cfg.validate()?;
    elcc_cfg.validate(base_system)?;

    let target_val = elcc_cfg.target.value();
    let eval_offset = |offset: f64| -> ResadeqResult<f64> {
        let mut s = base_system.clone();
        s.zones[elcc_cfg.firm_zone_idx].firm_capacity_mw += offset;
        let m = run_sequential_mc(&s, sim_cfg)?;
        Ok(elcc_cfg.target.extract(&m) - target_val)
    };

    let f0 = eval_offset(0.0)?;
    let mut evals = 1usize;
    if f0.abs() <= elcc_cfg.tol_metric {
        return Ok((0.0, target_val + f0, evals));
    }

    // Expand bracket monotonically.
    let step_base = base_system.total_thermal_mw().max(100.0) * 0.1;
    let mut lo = 0.0;
    let mut flo = f0;
    let mut hi = 0.0;
    let mut fhi = f0;

    if f0 > 0.0 {
        // System has too much LOLE -> need positive firm capacity.
        let mut step = step_base;
        for _ in 0..20 {
            hi = step;
            fhi = eval_offset(hi)?;
            evals += 1;
            if fhi <= 0.0 {
                break;
            }
            lo = hi;
            flo = fhi;
            step *= 2.0;
        }
    } else {
        // System is over-adequate (LOLE < target) -> need negative firm offset (or higher load).
        let mut step = -step_base;
        for _ in 0..20 {
            lo = step;
            flo = eval_offset(lo)?;
            evals += 1;
            if flo >= 0.0 {
                break;
            }
            hi = lo;
            fhi = flo;
            step *= 2.0;
        }
    }

    let (root, f_res, sub_evals, _width) = brent_bisect_monotone(
        lo,
        hi,
        flo,
        fhi,
        elcc_cfg.tol_mw,
        elcc_cfg.tol_metric,
        elcc_cfg.max_iters,
        eval_offset,
    )?;
    evals += sub_evals;

    Ok((root, target_val + f_res, evals))
}

/// Computes **Marginal ELCC** for an incremental addition of `delta_mw` of `resource`
/// on `base_system` using Common Random Numbers (CRN) safeguarded Brent/bisection.
///
/// If `elcc_cfg.calibrate_base_to_target` is true, first calibrates `base_system` to
/// `elcc_cfg.target` (e.g., `0.1 days/yr` LOLE). Then adds `delta_mw` of `resource` and finds
/// the exact firm capacity increment `c_firm in [0, delta_mw]` giving identical reliability.
pub fn compute_marginal_elcc(
    base_system: &AdequacySystem,
    sim_cfg: &SimulationConfig,
    elcc_cfg: &ElccConfig,
    resource: &ElccResource,
    delta_mw: f64,
) -> ResadeqResult<ElccResult> {
    if !delta_mw.is_finite() || delta_mw <= 0.0 {
        return Err(ResadeqError::InvalidInput(
            "delta_mw must be finite and > 0".to_string(),
        ));
    }
    let orig_np = resource.nameplate_mw();
    if !orig_np.is_finite() || orig_np <= 0.0 {
        return Err(ResadeqError::InvalidInput(
            "resource nameplate_mw must be > 0".to_string(),
        ));
    }

    elcc_cfg.validate(base_system)?;
    let mut work_base = base_system.clone();
    let mut evals = 0usize;
    let mut base_cal_mw = 0.0;

    if elcc_cfg.calibrate_base_to_target {
        let (cal, _m, c_evals) = calibrate_system_to_target(base_system, sim_cfg, elcc_cfg)?;
        work_base.zones[elcc_cfg.firm_zone_idx].firm_capacity_mw += cal;
        base_cal_mw = cal;
        evals += c_evals;
    }

    let base_metrics = run_sequential_mc(&work_base, sim_cfg)?;
    evals += 1;
    let base_val = elcc_cfg.target.extract(&base_metrics);

    // Build marginal system: work_base + delta_mw of resource.
    let mut marg_sys = work_base.clone();
    let scale = delta_mw / orig_np;
    resource.apply_to_system(&mut marg_sys, scale)?;
    let post_metrics = run_sequential_mc(&marg_sys, sim_cfg)?;
    evals += 1;
    let post_val = elcc_cfg.target.extract(&post_metrics);

    if (base_val - post_val).abs() <= 1e-12 {
        return Ok(ElccResult {
            kind: "marginal".to_string(),
            elcc_mw: 0.0,
            elcc_fraction: 0.0,
            evaluated_nameplate_mw: delta_mw,
            base_calibration_mw: base_cal_mw,
            base_metric: base_val,
            post_metric: post_val,
            matched_metric: base_val,
            evaluations: evals,
            bracket_width_mw: 0.0,
        });
    }

    // Solve `eval(work_base + c * firm) - post_val = 0` for `c in [0, upper]`.
    let eval_firm = |c: f64| -> ResadeqResult<f64> {
        let mut s = work_base.clone();
        s.zones[elcc_cfg.firm_zone_idx].firm_capacity_mw += c;
        let m = run_sequential_mc(&s, sim_cfg)?;
        Ok(elcc_cfg.target.extract(&m) - post_val)
    };

    let lo = 0.0;
    let flo = base_val - post_val; // >= 0
    let hi = delta_mw;
    let fhi = eval_firm(hi)?;
    evals += 1;
    let (root, f_res, sub_evals, width) = brent_bisect_monotone(
        lo,
        hi,
        flo,
        fhi,
        elcc_cfg.tol_mw,
        elcc_cfg.tol_metric,
        elcc_cfg.max_iters,
        eval_firm,
    )?;
    evals += sub_evals;

    let elcc_mw = root.clamp(0.0, delta_mw);
    Ok(ElccResult {
        kind: "marginal".to_string(),
        elcc_mw,
        elcc_fraction: (elcc_mw / delta_mw).clamp(0.0, 1.0),
        evaluated_nameplate_mw: delta_mw,
        base_calibration_mw: base_cal_mw,
        base_metric: base_val,
        post_metric: post_val,
        matched_metric: post_val + f_res,
        evaluations: evals,
        bracket_width_mw: width,
    })
}

/// Computes **Average / Portfolio ELCC** for adding the entire `resource` portfolio to `base_system`.
///
/// If `elcc_cfg.calibrate_base_to_target` is true, calibrates `base_system` to `elcc_cfg.target`
/// (e.g., `0.1 days/yr` LOLE), adds `resource`, and removes firm capacity `c_firm` from
/// `post_system` via CRN Brent/bisection until reliability returns to `base_metric` (`~0.1 days/yr`).
/// With calibration disabled the same removal is matched to the original baseline.
pub fn compute_average_elcc(
    base_system: &AdequacySystem,
    sim_cfg: &SimulationConfig,
    elcc_cfg: &ElccConfig,
    resource: &ElccResource,
) -> ResadeqResult<ElccResult> {
    let nameplate_mw = resource.nameplate_mw();
    if !nameplate_mw.is_finite() || nameplate_mw <= 0.0 {
        return Err(ResadeqError::InvalidInput(
            "resource nameplate_mw must be > 0".to_string(),
        ));
    }

    elcc_cfg.validate(base_system)?;
    let mut work_base = base_system.clone();
    let mut evals = 0usize;
    let mut base_cal_mw = 0.0;

    if elcc_cfg.calibrate_base_to_target {
        let (cal, _m, c_evals) = calibrate_system_to_target(base_system, sim_cfg, elcc_cfg)?;
        work_base.zones[elcc_cfg.firm_zone_idx].firm_capacity_mw += cal;
        base_cal_mw = cal;
        evals += c_evals;
    }

    let base_metrics = run_sequential_mc(&work_base, sim_cfg)?;
    evals += 1;
    let base_val = elcc_cfg.target.extract(&base_metrics);

    let mut port_sys = work_base.clone();
    resource.apply_to_system(&mut port_sys, 1.0)?;
    let post_metrics = run_sequential_mc(&port_sys, sim_cfg)?;
    evals += 1;
    let post_val = elcc_cfg.target.extract(&post_metrics);

    if (base_val - post_val).abs() <= 1e-12 {
        return Ok(ElccResult {
            kind: "average".to_string(),
            elcc_mw: 0.0,
            elcc_fraction: 0.0,
            evaluated_nameplate_mw: nameplate_mw,
            base_calibration_mw: base_cal_mw,
            base_metric: base_val,
            post_metric: post_val,
            matched_metric: base_val,
            evaluations: evals,
            bracket_width_mw: 0.0,
        });
    }

    // Remove firm capacity `c` from `port_sys` until metric increases back up to `base_val`.
    // Wait: `eval(port_sys - c * firm)` is monotonically NON-DECREASING in `c`.
    let eval_remove = |c: f64| -> ResadeqResult<f64> {
        let mut s = port_sys.clone();
        s.zones[elcc_cfg.firm_zone_idx].firm_capacity_mw -= c;
        let m = run_sequential_mc(&s, sim_cfg)?;
        Ok(elcc_cfg.target.extract(&m) - base_val)
    };

    let lo = 0.0;
    let flo = post_val - base_val; // <= 0
    let hi = nameplate_mw;
    let fhi = eval_remove(hi)?;
    evals += 1;
    let (root, f_res, sub_evals, width) = brent_bisect_monotone(
        lo,
        hi,
        flo,
        fhi,
        elcc_cfg.tol_mw,
        elcc_cfg.tol_metric,
        elcc_cfg.max_iters,
        eval_remove,
    )?;
    evals += sub_evals;

    let elcc_mw = root.max(0.0);
    Ok(ElccResult {
        kind: "average".to_string(),
        elcc_mw,
        elcc_fraction: (elcc_mw / nameplate_mw).clamp(0.0, 1.0),
        evaluated_nameplate_mw: nameplate_mw,
        base_calibration_mw: base_cal_mw,
        base_metric: base_val,
        post_metric: post_val,
        matched_metric: base_val + f_res,
        evaluations: evals,
        bracket_width_mw: width,
    })
}
