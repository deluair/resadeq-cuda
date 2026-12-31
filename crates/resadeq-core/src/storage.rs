//! Chronological Battery Energy Storage (BESS) and Hydro Reservoir models
//! supporting multi-day Dunkelflaute SoC depletion, round-trip efficiencies,
//! inflows, environmental minimum releases, and strict SoC conservation.

use crate::error::{ResadeqError, ResadeqResult};

/// Chronological Battery Energy Storage System (BESS) specification.
#[derive(Debug, Clone, PartialEq)]
pub struct StorageUnit {
    /// Unit identifier.
    pub id: String,
    /// Zero-based zone index.
    pub zone_idx: usize,
    /// Maximum charging power at grid interface (MW, `>= 0`).
    pub charge_power_mw: f64,
    /// Maximum discharging power at grid interface (MW, `>= 0`).
    pub discharge_power_mw: f64,
    /// Maximum stored energy capacity (MWh, `> 0` when active).
    pub energy_max_mwh: f64,
    /// Minimum allowed stored energy (MWh, `0 <= energy_min_mwh <= energy_max_mwh`).
    pub energy_min_mwh: f64,
    /// Initial state of charge at hour 0 (MWh).
    pub initial_energy_mwh: f64,
    /// Charging efficiency in `(0.0, 1.0]`.
    pub charge_eff: f64,
    /// Discharging efficiency in `(0.0, 1.0]`.
    pub discharge_eff: f64,
    /// Hourly fractional self-discharge / standby loss in `[0.0, 1.0)`.
    pub self_discharge_per_h: f64,
    /// Marginal discharge priority cost ($/MWh, small positive tie-breaker `<< VOLL`).
    pub discharge_cost_per_mwh: f64,
}

impl StorageUnit {
    /// Validates BESS parameters.
    pub fn validate(&self, n_zones: usize) -> ResadeqResult<()> {
        if self.zone_idx >= n_zones {
            return Err(ResadeqError::InvalidInput(format!(
                "storage '{}' zone_idx {} >= n_zones {}",
                self.id, self.zone_idx, n_zones
            )));
        }
        if !self.charge_power_mw.is_finite()
            || self.charge_power_mw < 0.0
            || !self.discharge_power_mw.is_finite()
            || self.discharge_power_mw < 0.0
        {
            return Err(ResadeqError::InvalidInput(format!(
                "storage '{}' power limits must be finite and >= 0",
                self.id
            )));
        }
        if !self.energy_max_mwh.is_finite()
            || !self.energy_min_mwh.is_finite()
            || self.energy_min_mwh < 0.0
            || self.energy_max_mwh < self.energy_min_mwh
        {
            return Err(ResadeqError::InvalidInput(format!(
                "storage '{}' energy bounds invalid",
                self.id
            )));
        }
        if !self.initial_energy_mwh.is_finite()
            || self.initial_energy_mwh < self.energy_min_mwh - 1e-9
            || self.initial_energy_mwh > self.energy_max_mwh + 1e-9
        {
            return Err(ResadeqError::InvalidInput(format!(
                "storage '{}' initial_energy_mwh out of [min, max]",
                self.id
            )));
        }
        if !self.charge_eff.is_finite()
            || self.charge_eff <= 0.0
            || self.charge_eff > 1.0
            || !self.discharge_eff.is_finite()
            || self.discharge_eff <= 0.0
            || self.discharge_eff > 1.0
        {
            return Err(ResadeqError::InvalidInput(format!(
                "storage '{}' efficiencies must be in (0, 1]",
                self.id
            )));
        }
        if !self.self_discharge_per_h.is_finite()
            || self.self_discharge_per_h < 0.0
            || self.self_discharge_per_h >= 1.0
        {
            return Err(ResadeqError::InvalidInput(format!(
                "storage '{}' self_discharge_per_h must be in [0, 1)",
                self.id
            )));
        }
        if !self.discharge_cost_per_mwh.is_finite() || self.discharge_cost_per_mwh < 0.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "storage '{}' discharge_cost_per_mwh must be >= 0",
                self.id
            )));
        }
        Ok(())
    }

    fn retained(&self, soc: f64) -> f64 {
        (soc * (1. - self.self_discharge_per_h)).max(self.energy_min_mwh)
    }

    /// Maximum grid-side discharge power (MW) available this hour from `soc_mwh`.
    #[inline]
    pub fn max_discharge_mw(&self, soc_mwh: f64) -> f64 {
        let avail_energy = (self.retained(soc_mwh) - self.energy_min_mwh).max(0.0);
        self.discharge_power_mw
            .min(avail_energy * self.discharge_eff)
    }

    /// Maximum grid-side charge power (MW) absorbable this hour from `soc_mwh`.
    #[inline]
    pub fn max_charge_mw(&self, soc_mwh: f64) -> f64 {
        let headroom = (self.energy_max_mwh - self.retained(soc_mwh)).max(0.0);
        self.charge_power_mw.min(headroom / self.charge_eff)
    }

    /// Updates SoC after charging `charge_mw` and discharging `discharge_mw` during 1 hour.
    #[inline]
    pub fn step_soc(&self, soc_mwh: f64, charge_mw: f64, discharge_mw: f64) -> f64 {
        let retained = self.retained(soc_mwh);
        let next = retained + charge_mw * self.charge_eff - discharge_mw / self.discharge_eff;
        next.clamp(self.energy_min_mwh, self.energy_max_mwh)
    }
}

/// Chronological Hydro Reservoir specification with hourly inflows and minimum release.
#[derive(Debug, Clone, PartialEq)]
pub struct HydroUnit {
    /// Unit identifier.
    pub id: String,
    /// Zero-based zone index.
    pub zone_idx: usize,
    /// Maximum turbine electric output (MW, `>= 0`).
    pub max_power_mw: f64,
    /// Mandatory minimum environmental/downstream release electric equivalent (MW, `>= 0`).
    pub min_release_mw: f64,
    /// Maximum reservoir storage energy equivalent (MWh, `>= energy_min_mwh`).
    pub energy_max_mwh: f64,
    /// Minimum reservoir storage energy equivalent (MWh, `>= 0`).
    pub energy_min_mwh: f64,
    /// Initial reservoir volume energy equivalent at hour 0 (MWh).
    pub initial_energy_mwh: f64,
    /// Turbine conversion efficiency in `(0.0, 1.0]`.
    pub turbine_eff: f64,
    /// Hourly natural energy inflow series (MWh/h, length = `hours_per_year`).
    pub inflow_mwh: Vec<f64>,
    /// Marginal discretionary hydro dispatch priority cost ($/MWh, `<< VOLL`).
    pub dispatch_cost_per_mwh: f64,
}

impl HydroUnit {
    /// Validates hydro reservoir parameters.
    pub fn validate(&self, n_zones: usize, hours_per_year: usize) -> ResadeqResult<()> {
        if self.zone_idx >= n_zones {
            return Err(ResadeqError::InvalidInput(format!(
                "hydro '{}' zone_idx {} >= n_zones {}",
                self.id, self.zone_idx, n_zones
            )));
        }
        if !self.max_power_mw.is_finite()
            || self.max_power_mw < 0.0
            || !self.min_release_mw.is_finite()
            || self.min_release_mw < 0.0
            || self.min_release_mw > self.max_power_mw + 1e-9
        {
            return Err(ResadeqError::InvalidInput(format!(
                "hydro '{}' min_release_mw / max_power_mw invalid",
                self.id
            )));
        }
        if !self.energy_max_mwh.is_finite()
            || !self.energy_min_mwh.is_finite()
            || self.energy_min_mwh < 0.0
            || self.energy_max_mwh < self.energy_min_mwh
        {
            return Err(ResadeqError::InvalidInput(format!(
                "hydro '{}' reservoir bounds invalid",
                self.id
            )));
        }
        if !self.initial_energy_mwh.is_finite()
            || self.initial_energy_mwh < self.energy_min_mwh - 1e-9
            || self.initial_energy_mwh > self.energy_max_mwh + 1e-9
        {
            return Err(ResadeqError::InvalidInput(format!(
                "hydro '{}' initial_energy_mwh out of [min, max]",
                self.id
            )));
        }
        if !self.turbine_eff.is_finite() || self.turbine_eff <= 0.0 || self.turbine_eff > 1.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "hydro '{}' turbine_eff must be in (0, 1]",
                self.id
            )));
        }
        if self.inflow_mwh.len() != hours_per_year {
            return Err(ResadeqError::InvalidInput(format!(
                "hydro '{}' inflow_mwh length {} != hours_per_year {}",
                self.id,
                self.inflow_mwh.len(),
                hours_per_year
            )));
        }
        for (h, &v) in self.inflow_mwh.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(ResadeqError::InvalidInput(format!(
                    "hydro '{}' inflow_mwh[{h}] must be finite and >= 0",
                    self.id
                )));
            }
        }
        if !self.dispatch_cost_per_mwh.is_finite() || self.dispatch_cost_per_mwh < 0.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "hydro '{}' dispatch_cost_per_mwh must be >= 0",
                self.id
            )));
        }
        Ok(())
    }

    /// Computes `(mandatory_mw, discretionary_max_mw, post_inflow_soc_mwh)` at hour `h`.
    #[inline]
    pub fn hourly_limits(&self, soc_mwh: f64, hour: usize, inflow_scale: f64) -> (f64, f64, f64) {
        let inflow = self.inflow_mwh[hour] * inflow_scale;
        let soc_with_inflow = soc_mwh + inflow;
        let avail_energy = (soc_with_inflow - self.energy_min_mwh).max(0.0);
        let max_total_mw = self.max_power_mw.min(avail_energy * self.turbine_eff);
        let mandatory_mw = self.min_release_mw.min(max_total_mw);
        let discretionary_mw = (max_total_mw - mandatory_mw).max(0.0);
        (mandatory_mw, discretionary_mw, soc_with_inflow)
    }

    /// Updates reservoir volume after total turbine generation `gen_mw`, spilling overflow above `energy_max_mwh`.
    /// Returns `(next_soc_mwh, spilled_mwh)`.
    #[inline]
    pub fn step_reservoir(&self, soc_with_inflow_mwh: f64, gen_mw: f64) -> (f64, f64) {
        let raw = soc_with_inflow_mwh - gen_mw / self.turbine_eff;
        if raw > self.energy_max_mwh {
            (self.energy_max_mwh, raw - self.energy_max_mwh)
        } else {
            (raw.max(self.energy_min_mwh), 0.0)
        }
    }
}
