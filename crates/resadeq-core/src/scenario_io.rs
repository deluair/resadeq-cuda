//! JSON scenario loader converting `JsonValue` trees into `AdequacySystem` and `SimulationConfig`.

use crate::error::{ResadeqError, ResadeqResult};
use crate::json::JsonValue;
use crate::model::{AdequacySystem, LoleDefinition, SimulationConfig, WeatherYearSample, Zone};
use crate::network::TransmissionLine;
use crate::storage::{HydroUnit, StorageUnit};
use crate::thermal::{FailureCluster, MarkovState, ThermalOutageModel, ThermalUnit};

/// Parses a JSON string into `(AdequacySystem, SimulationConfig)`.
pub fn parse_scenario_json(text: &str) -> ResadeqResult<(AdequacySystem, SimulationConfig)> {
    let root = JsonValue::parse(text)?;
    validate_fields(&root)?;
    let hours_per_year = root
        .get("hours_per_year")
        .and_then(|v| v.as_usize())
        .unwrap_or(8760);

    let zones_arr = root
        .get("zones")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ResadeqError::InvalidInput("missing 'zones' array".to_string()))?;

    let mut zones = Vec::with_capacity(zones_arr.len());
    for (zi, zv) in zones_arr.iter().enumerate() {
        let id = zv
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("ZONE_{zi}"));
        let voll_per_mwh = zv
            .get("voll_per_mwh")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0);
        let firm_capacity_mw = zv
            .get("firm_capacity_mw")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let load_mw = zv
            .get("load_mw")
            .ok_or_else(|| ResadeqError::InvalidInput(format!("zone[{zi}] missing 'load_mw'")))?
            .as_f64_vec("load_mw")?;
        let renewable_mw = if let Some(rv) = zv.get("renewable_mw") {
            rv.as_f64_vec("renewable_mw")?
        } else {
            vec![0.0; load_mw.len()]
        };
        let temperature_c = if let Some(tv) = zv.get("temperature_c") {
            Some(tv.as_f64_vec("temperature_c")?)
        } else {
            None
        };
        zones.push(Zone {
            id,
            voll_per_mwh,
            firm_capacity_mw,
            load_mw,
            renewable_mw,
            temperature_c,
        });
    }

    let mut thermal_units = Vec::new();
    if let Some(arr) = root.get("thermal_units").and_then(|v| v.as_array()) {
        for (ui, uv) in arr.iter().enumerate() {
            let id = uv
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("THERM_{ui}"));
            let zone_idx = uv.get("zone_idx").and_then(|v| v.as_usize()).unwrap_or(0);
            let capacity_mw = uv
                .get("capacity_mw")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    ResadeqError::InvalidInput(format!("thermal_units[{ui}] missing capacity_mw"))
                })?;

            let model_kind = uv
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("two_state");

            let outage_model = match model_kind {
                "two_state" => {
                    if let (Some(mttf), Some(mttr)) = (
                        uv.get("mttf_h").and_then(|v| v.as_f64()),
                        uv.get("mttr_h").and_then(|v| v.as_f64()),
                    ) {
                        ThermalOutageModel::two_state_mttf_mttr(mttf, mttr)?
                    } else {
                        let eford = uv.get("eford").and_then(|v| v.as_f64()).unwrap_or(0.05);
                        let mttr = uv.get("mttr_h").and_then(|v| v.as_f64()).unwrap_or(40.0);
                        ThermalOutageModel::two_state_eford(eford, mttr)?
                    }
                }
                "three_state" => {
                    let eford_out = uv
                        .get("eford_full_out")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.04);
                    let eford_der = uv
                        .get("eford_derated")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.05);
                    let der_avail = uv
                        .get("derated_availability")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.6);
                    let mttr_out = uv
                        .get("mttr_full_h")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(40.0);
                    let mttr_der = uv
                        .get("mttr_derated_h")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(20.0);
                    ThermalOutageModel::three_state_derated(
                        eford_out, eford_der, der_avail, mttr_out, mttr_der,
                    )?
                }
                "multi_state" => {
                    let avails = uv
                        .get("availabilities")
                        .ok_or_else(|| {
                            ResadeqError::InvalidInput("multi_state missing availabilities".into())
                        })?
                        .as_f64_vec("availabilities")?;
                    let mat = uv
                        .get("transition_matrix")
                        .ok_or_else(|| {
                            ResadeqError::InvalidInput(
                                "multi_state missing transition_matrix".into(),
                            )
                        })?
                        .as_f64_vec("transition_matrix")?;
                    let states: Vec<MarkovState> = avails
                        .into_iter()
                        .enumerate()
                        .map(|(k, a)| MarkovState {
                            name: format!("S{k}"),
                            availability: a,
                        })
                        .collect();
                    ThermalOutageModel::multi_state(states, mat)?
                }
                other => {
                    return Err(ResadeqError::InvalidInput(format!(
                        "unknown thermal outage model '{other}'"
                    )))
                }
            };

            thermal_units.push(ThermalUnit {
                id,
                zone_idx,
                capacity_mw,
                outage_model,
            });
        }
    }

    let mut failure_clusters = Vec::new();
    if let Some(arr) = root.get("failure_clusters").and_then(|v| v.as_array()) {
        for (ci, cv) in arr.iter().enumerate() {
            failure_clusters.push(FailureCluster {
                id: cv
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("CLUSTER_{ci}")),
                zone_idx: cv.get("zone_idx").and_then(|v| v.as_usize()).unwrap_or(0),
                unit_indices: cv
                    .get("unit_indices")
                    .ok_or_else(|| {
                        ResadeqError::InvalidInput(format!("cluster[{ci}] missing unit_indices"))
                    })?
                    .as_usize_vec("unit_indices")?,
                cold_threshold_c: cv
                    .get("cold_threshold_c")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(-5.0),
                severe_cold_c: cv
                    .get("severe_cold_c")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(-15.0),
                common_mode_onset_prob: cv
                    .get("common_mode_onset_prob")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.05),
                mean_duration_h: cv
                    .get("mean_duration_h")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(24.0),
                cold_fail_multiplier: cv
                    .get("cold_fail_multiplier")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(2.5),
                cluster_availability_cap: cv
                    .get("cluster_availability_cap")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.5),
            });
        }
    }

    let mut storage_units = Vec::new();
    if let Some(arr) = root.get("storage_units").and_then(|v| v.as_array()) {
        for (si, sv) in arr.iter().enumerate() {
            let emax = sv
                .get("energy_max_mwh")
                .and_then(|v| v.as_f64())
                .unwrap_or(400.0);
            storage_units.push(StorageUnit {
                id: sv
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("BESS_{si}")),
                zone_idx: sv.get("zone_idx").and_then(|v| v.as_usize()).unwrap_or(0),
                charge_power_mw: sv
                    .get("charge_power_mw")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(100.0),
                discharge_power_mw: sv
                    .get("discharge_power_mw")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(100.0),
                energy_max_mwh: emax,
                energy_min_mwh: sv
                    .get("energy_min_mwh")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                initial_energy_mwh: sv
                    .get("initial_energy_mwh")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(emax * 0.5),
                charge_eff: sv
                    .get("charge_eff")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.92),
                discharge_eff: sv
                    .get("discharge_eff")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.92),
                self_discharge_per_h: sv
                    .get("self_discharge_per_h")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                discharge_cost_per_mwh: sv
                    .get("discharge_cost_per_mwh")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.002),
            });
        }
    }

    let mut hydro_units = Vec::new();
    if let Some(arr) = root.get("hydro_units").and_then(|v| v.as_array()) {
        for (hi, hv) in arr.iter().enumerate() {
            let emax = hv
                .get("energy_max_mwh")
                .and_then(|v| v.as_f64())
                .unwrap_or(5000.0);
            let inflow_mwh = if let Some(iv) = hv.get("inflow_mwh") {
                iv.as_f64_vec("inflow_mwh")?
            } else {
                vec![0.0; hours_per_year]
            };
            hydro_units.push(HydroUnit {
                id: hv
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("HYDRO_{hi}")),
                zone_idx: hv.get("zone_idx").and_then(|v| v.as_usize()).unwrap_or(0),
                max_power_mw: hv
                    .get("max_power_mw")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(200.0),
                min_release_mw: hv
                    .get("min_release_mw")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(20.0),
                energy_max_mwh: emax,
                energy_min_mwh: hv
                    .get("energy_min_mwh")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                initial_energy_mwh: hv
                    .get("initial_energy_mwh")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(emax * 0.5),
                turbine_eff: hv
                    .get("turbine_eff")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.92),
                inflow_mwh,
                dispatch_cost_per_mwh: hv
                    .get("dispatch_cost_per_mwh")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0005),
            });
        }
    }

    let mut lines = Vec::new();
    if let Some(arr) = root.get("lines").and_then(|v| v.as_array()) {
        for (li, lv) in arr.iter().enumerate() {
            let from_zone = lv
                .get("from_zone")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| {
                    ResadeqError::InvalidInput(format!("lines[{li}] missing from_zone"))
                })?;
            let to_zone = lv
                .get("to_zone")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| {
                    ResadeqError::InvalidInput(format!("lines[{li}] missing to_zone"))
                })?;
            let atc_mw = lv.get("atc_mw").and_then(|v| v.as_f64()).unwrap_or(0.0);
            lines.push(TransmissionLine {
                id: lv
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("LINE_{li}")),
                from_zone,
                to_zone,
                atc_mw,
                wheeling_cost_per_mwh: lv
                    .get("wheeling_cost_per_mwh")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0),
                loss_rate: lv.get("loss_rate").and_then(|v| v.as_f64()).unwrap_or(0.0),
            });
        }
    }

    let mut weather_years = Vec::new();
    if let Some(arr) = root.get("weather_years").and_then(|v| v.as_array()) {
        for (wi, wv) in arr.iter().enumerate() {
            let load_arr = wv
                .get("load_mw")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    ResadeqError::InvalidInput(format!("weather_years[{wi}] missing load_mw"))
                })?;
            let mut load_mw = Vec::with_capacity(load_arr.len());
            for row in load_arr {
                load_mw.push(row.as_f64_vec("weather.load_mw")?);
            }
            let ren_arr = wv
                .get("renewable_mw")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    ResadeqError::InvalidInput(format!("weather_years[{wi}] missing renewable_mw"))
                })?;
            let mut renewable_mw = Vec::with_capacity(ren_arr.len());
            for row in ren_arr {
                renewable_mw.push(row.as_f64_vec("weather.renewable_mw")?);
            }
            let temperature_c =
                if let Some(tarr) = wv.get("temperature_c").and_then(|v| v.as_array()) {
                    let mut rows = Vec::with_capacity(tarr.len());
                    for row in tarr {
                        rows.push(row.as_f64_vec("weather.temperature_c")?);
                    }
                    Some(rows)
                } else {
                    None
                };
            weather_years.push(WeatherYearSample {
                load_mw,
                renewable_mw,
                temperature_c,
            });
        }
    }

    let sys = AdequacySystem {
        hours_per_year,
        zones,
        thermal_units,
        failure_clusters,
        storage_units,
        hydro_units,
        lines,
        weather_years,
    };

    let mut cfg = SimulationConfig::default();
    if let Some(sc) = root.get("simulation") {
        if let Some(ny) = sc.get("n_years").and_then(|v| v.as_usize()) {
            cfg.n_years = ny;
        }
        if let Some(seed) = sc.get("seed").and_then(|v| v.as_usize()) {
            cfg.seed = seed as u64;
        }
        if let Some(nt) = sc.get("n_threads").and_then(|v| v.as_usize()) {
            cfg.n_threads = nt;
        }
        if let Some(ta) = sc.get("temp_anomaly_std_c").and_then(|v| v.as_f64()) {
            cfg.temp_anomaly_std_c = ta;
        }
        if let Some(lw) = sc.get("load_weather_std").and_then(|v| v.as_f64()) {
            cfg.load_weather_std = lw;
        }
        if let Some(threshold) = sc.get("lol_threshold_mw").and_then(JsonValue::as_f64) {
            cfg.lol_threshold_mw = threshold;
        }
        if let Some(ld) = sc.get("lole_definition").and_then(|v| v.as_str()) {
            cfg.lole_definition = match ld {
                "peak" | "daily_peak" => LoleDefinition::DailyPeakHour,
                "any" | "daily_any" | "daily_any_hour" => LoleDefinition::DailyAnyHour,
                _ => return Err(ResadeqError::InvalidInput("invalid LOLE definition".into())),
            };
        }
    }

    sys.validate()?;
    cfg.validate()?;
    Ok((sys, cfg))
}

// A supplied invalid value must not activate a default intended for omitted fields.
fn validate_fields(value: &JsonValue) -> ResadeqResult<()> {
    match value {
        JsonValue::Object(fields) => {
            for (key, item) in fields {
                let valid = match key.as_str() {
                    "hours_per_year" | "n_years" | "seed" | "n_threads" | "zone_idx"
                    | "from_zone" | "to_zone" => item.as_usize().is_some(),
                    "simulation" => matches!(item, JsonValue::Object(_)),
                    "zones" | "thermal_units" | "failure_clusters" | "storage_units"
                    | "hydro_units" | "lines" | "weather_years" => item
                        .as_array()
                        .is_some_and(|a| a.iter().all(|v| matches!(v, JsonValue::Object(_)))),
                    "id" | "model" | "lole_definition" => item.as_str().is_some(),
                    "load_mw" | "renewable_mw" | "temperature_c" | "inflow_mwh"
                    | "unit_indices" | "transition_matrix" | "availabilities" => {
                        item.as_array().is_some()
                    }
                    "atc_mw"
                    | "capacity_mw"
                    | "charge_eff"
                    | "charge_power_mw"
                    | "cluster_availability_cap"
                    | "cold_fail_multiplier"
                    | "cold_threshold_c"
                    | "common_mode_onset_prob"
                    | "derated_availability"
                    | "discharge_cost_per_mwh"
                    | "discharge_eff"
                    | "discharge_power_mw"
                    | "dispatch_cost_per_mwh"
                    | "eford"
                    | "eford_derated"
                    | "eford_full_out"
                    | "energy_max_mwh"
                    | "energy_min_mwh"
                    | "firm_capacity_mw"
                    | "initial_energy_mwh"
                    | "load_weather_std"
                    | "lol_threshold_mw"
                    | "loss_rate"
                    | "max_power_mw"
                    | "mean_duration_h"
                    | "min_release_mw"
                    | "mttf_h"
                    | "mttr_derated_h"
                    | "mttr_full_h"
                    | "mttr_h"
                    | "self_discharge_per_h"
                    | "severe_cold_c"
                    | "temp_anomaly_std_c"
                    | "turbine_eff"
                    | "voll_per_mwh"
                    | "wheeling_cost_per_mwh" => item.as_f64().is_some(),
                    _ => true,
                };
                if !valid {
                    return Err(ResadeqError::InvalidInput(format!(
                        "invalid scenario field {key}"
                    )));
                }
                validate_fields(item)?;
            }
        }
        JsonValue::Array(values) => {
            for item in values {
                validate_fields(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}
