//! System topology, hourly load/renewable/temperature weather profiles,
//! simulation configuration, and reliability metric outputs.

use crate::error::{ResadeqError, ResadeqResult};
use crate::network::TransmissionLine;
use crate::storage::{HydroUnit, StorageUnit};
use crate::thermal::{FailureCluster, ThermalUnit};

/// Definition of daily Loss-of-Load Expectation (`LOLE`, days/year).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoleDefinition {
    /// Standard sequential MC definition: a day counts if `>= 1` hour has unserved energy `> 1e-6` MW.
    DailyAnyHour,
    /// Daily-peak definition: a day counts if its peak-load hour (or daily maximum deficit) has unserved energy.
    DailyPeakHour,
}

/// A single market/reliability zone in the power system.
#[derive(Debug, Clone, PartialEq)]
pub struct Zone {
    /// Zone name / identifier.
    pub id: String,
    /// Value of Lost Load ($/MWh, `> 0`) prioritizing load shedding across zones.
    pub voll_per_mwh: f64,
    /// Constant firm capacity offset (MW, can be positive or negative for ELCC sweeps).
    pub firm_capacity_mw: f64,
    /// Base hourly load series (MW, length = `hours_per_year`).
    pub load_mw: Vec<f64>,
    /// Base hourly non-dispatchable / renewable generation series (MW, length = `hours_per_year`).
    pub renewable_mw: Vec<f64>,
    /// Optional hourly ambient temperature series (deg C, length = `hours_per_year`).
    pub temperature_c: Option<Vec<f64>>,
}

impl Zone {
    /// Validates a zone definition against `hours_per_year`.
    pub fn validate(&self, hours_per_year: usize) -> ResadeqResult<()> {
        if !self.voll_per_mwh.is_finite() || self.voll_per_mwh <= 0.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "zone '{}' voll_per_mwh must be finite and > 0",
                self.id
            )));
        }
        if !self.firm_capacity_mw.is_finite() {
            return Err(ResadeqError::InvalidInput(format!(
                "zone '{}' firm_capacity_mw must be finite",
                self.id
            )));
        }
        if self.load_mw.len() != hours_per_year {
            return Err(ResadeqError::InvalidInput(format!(
                "zone '{}' load_mw len {} != hours_per_year {}",
                self.id,
                self.load_mw.len(),
                hours_per_year
            )));
        }
        if self.renewable_mw.len() != hours_per_year {
            return Err(ResadeqError::InvalidInput(format!(
                "zone '{}' renewable_mw len {} != hours_per_year {}",
                self.id,
                self.renewable_mw.len(),
                hours_per_year
            )));
        }
        for (h, &v) in self.load_mw.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(ResadeqError::InvalidInput(format!(
                    "zone '{}' load_mw[{h}] must be finite and >= 0",
                    self.id
                )));
            }
        }
        for (h, &v) in self.renewable_mw.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(ResadeqError::InvalidInput(format!(
                    "zone '{}' renewable_mw[{h}] must be finite and >= 0",
                    self.id
                )));
            }
        }
        if let Some(temp) = &self.temperature_c {
            if temp.len() != hours_per_year {
                return Err(ResadeqError::InvalidInput(format!(
                    "zone '{}' temperature_c len {} != hours_per_year {}",
                    self.id,
                    temp.len(),
                    hours_per_year
                )));
            }
            for (h, &t) in temp.iter().enumerate() {
                if !t.is_finite() {
                    return Err(ResadeqError::InvalidInput(format!(
                        "zone '{}' temperature_c[{h}] must be finite",
                        self.id
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Optional multi-year historical weather-and-load ensemble trace for synthetic weather sampling.
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherYearSample {
    /// Per-zone load scaling or full hourly load trace `[zone][hour]`.
    pub load_mw: Vec<Vec<f64>>,
    /// Per-zone renewable hourly trace `[zone][hour]`.
    pub renewable_mw: Vec<Vec<f64>>,
    /// Per-zone ambient temperature trace `[zone][hour]`.
    pub temperature_c: Option<Vec<Vec<f64>>>,
}

/// Complete multi-area chronological resource adequacy system model.
#[derive(Debug, Clone, PartialEq)]
pub struct AdequacySystem {
    /// Number of hours per simulated year (standard `8760`).
    pub hours_per_year: usize,
    /// Zones (`>= 1`).
    pub zones: Vec<Zone>,
    /// Thermal generating units with two-state or multi-state Markov outages.
    pub thermal_units: Vec<ThermalUnit>,
    /// Correlated ambient-temperature / common-mode failure clusters.
    pub failure_clusters: Vec<FailureCluster>,
    /// Chronological battery storage units.
    pub storage_units: Vec<StorageUnit>,
    /// Chronological hydro reservoirs.
    pub hydro_units: Vec<HydroUnit>,
    /// Directed transmission corridors.
    pub lines: Vec<TransmissionLine>,
    /// Optional pool of historical weather years sampled uniformly per MC year.
    /// If empty, uses `zones[z]` base traces (+ optional synthetic weather noise in `SimulationConfig`).
    pub weather_years: Vec<WeatherYearSample>,
}

impl AdequacySystem {
    /// Validates the full system model before simulation.
    pub fn validate(&self) -> ResadeqResult<()> {
        if self.hours_per_year == 0 {
            return Err(ResadeqError::InvalidInput(
                "hours_per_year must be > 0".to_string(),
            ));
        }
        if self.zones.is_empty() {
            return Err(ResadeqError::InvalidInput(
                "system must contain at least 1 zone".to_string(),
            ));
        }
        let n_zones = self.zones.len();
        for z in &self.zones {
            z.validate(self.hours_per_year)?;
        }
        for u in &self.thermal_units {
            u.validate(n_zones)?;
        }
        for c in &self.failure_clusters {
            c.validate(n_zones, self.thermal_units.len())?;
        }
        for s in &self.storage_units {
            s.validate(n_zones)?;
        }
        for h in &self.hydro_units {
            h.validate(n_zones, self.hours_per_year)?;
        }
        for l in &self.lines {
            l.validate(n_zones)?;
        }
        for (wy_idx, wy) in self.weather_years.iter().enumerate() {
            if wy.load_mw.len() != n_zones || wy.renewable_mw.len() != n_zones {
                return Err(ResadeqError::InvalidInput(format!(
                    "weather_year[{wy_idx}] zone count mismatch"
                )));
            }
            for z in 0..n_zones {
                if wy.load_mw[z].len() != self.hours_per_year
                    || wy.renewable_mw[z].len() != self.hours_per_year
                {
                    return Err(ResadeqError::InvalidInput(format!(
                        "weather_year[{wy_idx}] zone {z} hourly trace length mismatch"
                    )));
                }
                for (h, &v) in wy.load_mw[z].iter().enumerate() {
                    if !v.is_finite() || v < 0.0 {
                        return Err(ResadeqError::InvalidInput(format!(
                            "weather_year[{wy_idx}] zone {z} load_mw[{h}] must be finite and >= 0"
                        )));
                    }
                }
                for (h, &v) in wy.renewable_mw[z].iter().enumerate() {
                    if !v.is_finite() || v < 0.0 {
                        return Err(ResadeqError::InvalidInput(format!(
                            "weather_year[{wy_idx}] zone {z} renewable_mw[{h}] must be finite and >= 0"
                        )));
                    }
                }
            }
            if let Some(temps) = &wy.temperature_c {
                if temps.len() != n_zones {
                    return Err(ResadeqError::InvalidInput(format!(
                        "weather_year[{wy_idx}] temperature zone count mismatch"
                    )));
                }
                for (z, tz) in temps.iter().enumerate() {
                    if tz.len() != self.hours_per_year {
                        return Err(ResadeqError::InvalidInput(format!(
                            "weather_year[{wy_idx}] temperature zone {z} len mismatch"
                        )));
                    }
                    for (h, &t) in tz.iter().enumerate() {
                        if !t.is_finite() {
                            return Err(ResadeqError::InvalidInput(format!(
                                "weather_year[{wy_idx}] temperature zone {z}[{h}] must be finite"
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Total annual demand (MWh) across all zones using base profiles.
    pub fn base_annual_energy_mwh(&self) -> f64 {
        self.zones
            .iter()
            .flat_map(|z| z.load_mw.iter())
            .sum::<f64>()
    }

    /// Total installed thermal nameplate capacity (MW).
    pub fn total_thermal_mw(&self) -> f64 {
        self.thermal_units.iter().map(|u| u.capacity_mw).sum()
    }
}

/// Configuration for sequential chronological Monte Carlo simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulationConfig {
    /// Number of synthetic years to simulate (`>= 1`).
    pub n_years: usize,
    /// Deterministic base seed for counter-based Common Random Numbers.
    pub seed: u64,
    /// Worker thread count (`0` = `std::thread::available_parallelism()`).
    pub n_threads: usize,
    /// Optional annual temperature/weather anomaly standard deviation (deg C) when
    /// perturbing base temperatures (`0.0` = deterministic base profiles / weather pool only).
    pub temp_anomaly_std_c: f64,
    /// Optional independent annual Gaussian load multiplier std (`0.0` = deterministic load traces).
    pub load_weather_std: f64,
    /// Minimum MW unserved threshold to count a loss-of-load hour (`default 1e-6`).
    pub lol_threshold_mw: f64,
    /// Primary LOLE definition (`DailyAnyHour` vs `DailyPeakHour`).
    pub lole_definition: LoleDefinition,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            n_years: 10_000,
            seed: 20_261_231,
            n_threads: 0,
            temp_anomaly_std_c: 0.0,
            load_weather_std: 0.0,
            lol_threshold_mw: 1e-6,
            lole_definition: LoleDefinition::DailyAnyHour,
        }
    }
}

impl SimulationConfig {
    /// Validates simulation configuration.
    pub fn validate(&self) -> ResadeqResult<()> {
        if self.n_years == 0 {
            return Err(ResadeqError::InvalidInput(
                "n_years must be >= 1".to_string(),
            ));
        }
        if !self.temp_anomaly_std_c.is_finite() || self.temp_anomaly_std_c < 0.0 {
            return Err(ResadeqError::InvalidInput(
                "temp_anomaly_std_c must be finite and >= 0".to_string(),
            ));
        }
        if !self.load_weather_std.is_finite() || self.load_weather_std < 0.0 {
            return Err(ResadeqError::InvalidInput(
                "load_weather_std must be finite and >= 0".to_string(),
            ));
        }
        if !self.lol_threshold_mw.is_finite() || self.lol_threshold_mw < 0.0 {
            return Err(ResadeqError::InvalidInput(
                "lol_threshold_mw must be finite and >= 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Aggregated reliability adequacy output across `n_years` sequential trajectories.
#[derive(Debug, Clone, PartialEq)]
pub struct ReliabilityMetrics {
    /// Number of simulated Monte Carlo years.
    pub n_years: usize,
    /// Number of worker threads used.
    pub n_threads: usize,
    /// Primary LOLE (days/yr) matching `SimulationConfig::lole_definition`.
    pub lole_days_per_yr: f64,
    /// Standard error of primary LOLE (days/yr).
    pub lole_se: f64,
    /// Daily any-hour LOLE (days/yr: days with `>= 1` shortfall hour).
    pub lole_daily_any_hour: f64,
    /// Daily peak-hour LOLE (days/yr: days whose daily peak-load hour has shortfall).
    pub lole_daily_peak_hour: f64,
    /// Loss of Load Hours (hours/yr).
    pub lolh_hours_per_yr: f64,
    /// Standard error of LOLH (hours/yr).
    pub lolh_se: f64,
    /// Expected Unserved Energy (MWh/yr).
    pub eue_mwh_per_yr: f64,
    /// Standard error of EUE (MWh/yr).
    pub eue_se: f64,
    /// Normalized EUE (`EUE / Annual_Demand * 1e6`, parts per million).
    pub neue_ppm: f64,
    /// 95th-percentile Conditional Value at Risk of annual EUE (MWh/yr).
    pub eue_cvar95_mwh: f64,
    /// Mean annual curtailed renewable/surplus energy (MWh/yr).
    pub curtailed_mwh_per_yr: f64,
    /// Maximum single-hour system shortfall observed across all simulated years (MW).
    pub max_hourly_shortfall_mw: f64,
    /// Average annual cold-snap common-mode cluster outage hours across clusters.
    pub cluster_outage_hours_per_yr: f64,
    /// Per-zone mean EUE (MWh/yr).
    pub zone_eue_mwh_per_yr: Vec<f64>,
    /// Per-zone mean LOLH (hours/yr).
    pub zone_lolh_hours_per_yr: Vec<f64>,
    /// Minimum storage SoC observed across all years for each storage unit (MWh).
    pub min_storage_soc_mwh: Vec<f64>,
    /// Minimum reservoir SoC observed across all years for each hydro unit (MWh).
    pub min_hydro_soc_mwh: Vec<f64>,
}
