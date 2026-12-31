//! Built-in industry-standard benchmark presets:
//! 1. IEEE RTS-79 32-unit thermal reliability test system (`3,405 MW` installed, `2,850 MW` peak load).
//! 2. Multi-zone Dunkelflaute + winter cold-snap gas-thermal cluster + BESS + hydro preset.

use crate::error::ResadeqResult;
use crate::model::{AdequacySystem, Zone};
use crate::network::TransmissionLine;
use crate::storage::{HydroUnit, StorageUnit};
use crate::thermal::{FailureCluster, ThermalOutageModel, ThermalUnit};

/// Generates a realistic 8,760-hour IEEE RTS-79 seasonal/weekly/daily load curve (MW)
/// scaled to `peak_mw` (default `2850.0` MW).
pub fn rts79_hourly_load_mw(peak_mw: f64) -> Vec<f64> {
    let mut load = Vec::with_capacity(8760);
    for h in 0..8760 {
        let day = h / 24;
        let hod = h % 24;
        let dow = day % 7; // 0..4 weekday, 5..6 weekend
        let week = (day / 7).min(51);

        // Seasonal envelope: winter peak (weeks 0..6, 48..51) & secondary summer peak (weeks 22..32).
        let w_f = week as f64;
        let seasonal = if (46..=51).contains(&week) || week <= 5 {
            0.94 + 0.06 * ((w_f - 50.0) / 6.0).cos().abs()
        } else if (21..=33).contains(&week) {
            0.84 + 0.11 * (-((w_f - 27.0) / 4.5).powi(2)).exp()
        } else {
            0.70 + 0.10 * ((w_f * std::f64::consts::TAU / 52.0).cos())
        };

        // Day-of-week factor (weekends ~77-80% of weekday peak).
        let day_factor = if dow < 5 {
            1.0 - 0.015 * ((dow as f64 - 2.0).abs())
        } else if dow == 5 {
            0.81
        } else {
            0.77
        };

        // Diurnal hourly profile (morning ramp + evening peak at hours 17..20).
        let hod_f = hod as f64;
        let diurnal = 0.64
            + 0.21 * (-((hod_f - 10.5) / 3.8).powi(2)).exp()
            + 0.36 * (-((hod_f - 18.5) / 2.9).powi(2)).exp();

        let raw = peak_mw * seasonal * day_factor * diurnal.min(1.0);
        load.push(raw.min(peak_mw));
    }
    // Guarantee exact annual peak matches `peak_mw`.
    let max_val = load.iter().copied().fold(0.0_f64, f64::max);
    if max_val > 0.0 {
        let scale = peak_mw / max_val;
        for v in &mut load {
            *v *= scale;
        }
    }
    load
}

/// Builds the classic 32-unit IEEE RTS-79 single-node thermal adequacy system (`3,405 MW`
/// total thermal capacity, `2,850 MW` peak demand, zero storage).
pub fn ieee_rts79_single_node() -> ResadeqResult<AdequacySystem> {
    // IEEE RTS-79 generating fleet: (count, capacity_mw, mttf_h, mttr_h)
    let specs: [(usize, f64, f64, f64); 9] = [
        (5, 12.0, 2940.0, 60.0),   // U12 Oil/Steam (FOR=0.02)
        (4, 20.0, 450.0, 50.0),    // U20 Combustion Turbine (FOR=0.10)
        (6, 50.0, 1980.0, 20.0),   // U50 Hydro (modeled as thermal FOR=0.01)
        (4, 76.0, 1960.0, 40.0),   // U76 Coal/Steam (FOR=0.02)
        (3, 100.0, 1200.0, 50.0),  // U100 Oil/Steam (FOR=0.04)
        (4, 155.0, 960.0, 40.0),   // U155 Coal/Steam (FOR=0.04)
        (3, 197.0, 950.0, 50.0),   // U197 Oil/Steam (FOR=0.05)
        (1, 350.0, 1150.0, 100.0), // U350 Coal/Steam (FOR=0.08)
        (2, 400.0, 1100.0, 150.0), // U400 Nuclear (FOR=0.12)
    ];

    let mut thermal_units = Vec::with_capacity(32);
    let mut uid = 0usize;
    for &(cnt, cap, mttf, mttr) in &specs {
        for _ in 0..cnt {
            uid += 1;
            thermal_units.push(ThermalUnit {
                id: format!("RTS79_U{}_{}", cap as u32, uid),
                zone_idx: 0,
                capacity_mw: cap,
                outage_model: ThermalOutageModel::two_state_mttf_mttr(mttf, mttr)?,
            });
        }
    }

    let load_mw = rts79_hourly_load_mw(2850.0);
    let renewable_mw = vec![0.0; 8760];

    Ok(AdequacySystem {
        hours_per_year: 8760,
        zones: vec![Zone {
            id: "RTS79_BUS".to_string(),
            voll_per_mwh: 10_000.0,
            firm_capacity_mw: 0.0,
            load_mw,
            renewable_mw,
            temperature_c: None,
        }],
        thermal_units,
        failure_clusters: Vec::new(),
        storage_units: Vec::new(),
        hydro_units: Vec::new(),
        lines: Vec::new(),
        weather_years: Vec::new(),
    })
}

/// Generates a synthetic 8,760h wind+solar hourly profile (MW) with a severe 5-day
/// winter Dunkelflaute event (hours 360..480, days 15..20) where renewable output drops <5%.
pub fn dunkelflaute_renewable_profile(nameplate_mw: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(8760);
    for h in 0..8760 {
        let h_f = h as f64;
        let hod = (h % 24) as f64;
        // Solar diurnal + seasonal term (about 30% of mix).
        let day_yr = (h / 24) as f64;
        let solar_season = 0.65 + 0.35 * ((day_yr - 172.0) * std::f64::consts::TAU / 365.0).cos();
        let solar_diurnal = ((hod - 6.0) * std::f64::consts::PI / 12.0).sin().max(0.0);
        let solar_cf = 0.55 * solar_season * solar_diurnal;

        // Wind synoptic cycles (about 70% of mix).
        let wind_cf = (0.38
            + 0.22 * (h_f * std::f64::consts::TAU / 97.0).sin()
            + 0.14 * (h_f * std::f64::consts::TAU / 37.0 + 0.7).cos())
        .clamp(0.05, 0.85);

        let mut cf = 0.70 * wind_cf + 0.30 * solar_cf;
        // Multi-day winter Dunkelflaute lull: days 15..20 (hours 360..480).
        if (360..480).contains(&h) {
            cf *= 0.08;
        }
        // Secondary late-summer wind lull: days 220..223 (hours 5280..5352).
        if (5280..5352).contains(&h) {
            cf *= 0.15;
        }
        out.push((nameplate_mw * cf).clamp(0.0, nameplate_mw));
    }
    out
}

/// Builds a 3-zone interconnected Dunkelflaute + winter cold-snap + BESS + Hydro preset.
pub fn dunkelflaute_multizone_preset() -> ResadeqResult<AdequacySystem> {
    let base_load = rts79_hourly_load_mw(2000.0);
    let load_z0: Vec<f64> = base_load.iter().map(|&v| v * 0.45).collect(); // 900 MW peak (NorthWind)
    let load_z1: Vec<f64> = base_load.iter().map(|&v| v * 1.10).collect(); // 2200 MW peak (CentralLoad)
    let load_z2: Vec<f64> = base_load.iter().map(|&v| v * 0.55).collect(); // 1100 MW peak (SouthHydroGas)

    let ren_z0 = dunkelflaute_renewable_profile(1600.0);
    let ren_z1 = dunkelflaute_renewable_profile(400.0);
    let ren_z2 = vec![0.0; 8760];

    // Ambient temperature (deg C) with a winter freeze event coinciding with Dunkelflaute (hours 360..480).
    let mut temp_c = Vec::with_capacity(8760);
    for h in 0..8760 {
        let day = (h / 24) as f64;
        let hod = (h % 24) as f64;
        let seasonal = 11.0 - 15.0 * ((day - 15.0) * std::f64::consts::TAU / 365.0).cos();
        let diurnal = 3.5 * ((hod - 14.0) * std::f64::consts::TAU / 24.0).cos();
        let mut t = seasonal + diurnal;
        if (350..490).contains(&h) {
            t -= 14.0; // Deep cold snap (-15C to -20C)
        }
        temp_c.push(t);
    }

    let mut thermal_units = Vec::new();
    // Zone 0: 2 x 200 MW gas CCGTs
    for i in 0..2 {
        thermal_units.push(ThermalUnit {
            id: format!("Z0_CCGT_{i}"),
            zone_idx: 0,
            capacity_mw: 200.0,
            outage_model: ThermalOutageModel::three_state_derated(0.03, 0.04, 0.65, 36.0, 18.0)?,
        });
    }
    // Zone 1: 4 x 350 MW baseload + 3 x 150 MW gas peakers
    for i in 0..4 {
        thermal_units.push(ThermalUnit {
            id: format!("Z1_BASE_{i}"),
            zone_idx: 1,
            capacity_mw: 350.0,
            outage_model: ThermalOutageModel::two_state_eford(0.05, 48.0)?,
        });
    }
    let mut gas_cluster_units = Vec::new();
    for i in 0..3 {
        let idx = thermal_units.len();
        gas_cluster_units.push(idx);
        thermal_units.push(ThermalUnit {
            id: format!("Z1_PEAK_{i}"),
            zone_idx: 1,
            capacity_mw: 150.0,
            outage_model: ThermalOutageModel::two_state_eford(0.06, 24.0)?,
        });
    }
    // Zone 2: 3 x 250 MW gas CCGTs (also exposed to South cold snap)
    for i in 0..3 {
        let idx = thermal_units.len();
        gas_cluster_units.push(idx);
        thermal_units.push(ThermalUnit {
            id: format!("Z2_CCGT_{i}"),
            zone_idx: 2,
            capacity_mw: 250.0,
            outage_model: ThermalOutageModel::three_state_derated(0.04, 0.05, 0.60, 32.0, 16.0)?,
        });
    }

    let failure_clusters = vec![FailureCluster {
        id: "WINTER_GAS_FREEZE_CLUSTER".to_string(),
        zone_idx: 1,
        unit_indices: gas_cluster_units,
        cold_threshold_c: -5.0,
        severe_cold_c: -16.0,
        common_mode_onset_prob: 0.08,
        mean_duration_h: 24.0,
        cold_fail_multiplier: 3.0,
        cluster_availability_cap: 0.50,
    }];

    let storage_units = vec![
        StorageUnit {
            id: "Z0_BESS_4H".to_string(),
            zone_idx: 0,
            charge_power_mw: 250.0,
            discharge_power_mw: 250.0,
            energy_max_mwh: 1000.0,
            energy_min_mwh: 100.0,
            initial_energy_mwh: 800.0,
            charge_eff: 0.92,
            discharge_eff: 0.92,
            self_discharge_per_h: 0.0001,
            discharge_cost_per_mwh: 0.002,
        },
        StorageUnit {
            id: "Z1_BESS_8H".to_string(),
            zone_idx: 1,
            charge_power_mw: 200.0,
            discharge_power_mw: 200.0,
            energy_max_mwh: 1600.0,
            energy_min_mwh: 160.0,
            initial_energy_mwh: 1200.0,
            charge_eff: 0.90,
            discharge_eff: 0.90,
            self_discharge_per_h: 0.0001,
            discharge_cost_per_mwh: 0.002,
        },
    ];

    let mut inflow = vec![0.0; 8760];
    for (h, v) in inflow.iter_mut().enumerate() {
        let day = (h / 24) as f64;
        *v = 110.0 + 60.0 * ((day - 120.0) * std::f64::consts::TAU / 365.0).cos();
    }

    let hydro_units = vec![HydroUnit {
        id: "Z2_HYDRO_RES".to_string(),
        zone_idx: 2,
        max_power_mw: 400.0,
        min_release_mw: 50.0,
        energy_max_mwh: 12_000.0,
        energy_min_mwh: 1_200.0,
        initial_energy_mwh: 8_000.0,
        turbine_eff: 0.92,
        inflow_mwh: inflow,
        dispatch_cost_per_mwh: 0.0005,
    }];

    let lines = vec![
        TransmissionLine {
            id: "Z0_TO_Z1".to_string(),
            from_zone: 0,
            to_zone: 1,
            atc_mw: 750.0,
            wheeling_cost_per_mwh: 2.0,
            loss_rate: 0.0,
        },
        TransmissionLine {
            id: "Z1_TO_Z0".to_string(),
            from_zone: 1,
            to_zone: 0,
            atc_mw: 600.0,
            wheeling_cost_per_mwh: 2.0,
            loss_rate: 0.0,
        },
        TransmissionLine {
            id: "Z2_TO_Z1".to_string(),
            from_zone: 2,
            to_zone: 1,
            atc_mw: 650.0,
            wheeling_cost_per_mwh: 1.5,
            loss_rate: 0.0,
        },
        TransmissionLine {
            id: "Z1_TO_Z2".to_string(),
            from_zone: 1,
            to_zone: 2,
            atc_mw: 650.0,
            wheeling_cost_per_mwh: 1.5,
            loss_rate: 0.0,
        },
        TransmissionLine {
            id: "Z0_TO_Z2".to_string(),
            from_zone: 0,
            to_zone: 2,
            atc_mw: 300.0,
            wheeling_cost_per_mwh: 3.0,
            loss_rate: 0.0,
        },
    ];

    Ok(AdequacySystem {
        hours_per_year: 8760,
        zones: vec![
            Zone {
                id: "NorthWind".to_string(),
                voll_per_mwh: 10_000.0,
                firm_capacity_mw: 0.0,
                load_mw: load_z0,
                renewable_mw: ren_z0,
                temperature_c: Some(temp_c.clone()),
            },
            Zone {
                id: "CentralLoad".to_string(),
                voll_per_mwh: 15_000.0,
                firm_capacity_mw: 0.0,
                load_mw: load_z1,
                renewable_mw: ren_z1,
                temperature_c: Some(temp_c.clone()),
            },
            Zone {
                id: "SouthHydroGas".to_string(),
                voll_per_mwh: 10_000.0,
                firm_capacity_mw: 0.0,
                load_mw: load_z2,
                renewable_mw: ren_z2,
                temperature_c: Some(temp_c),
            },
        ],
        thermal_units,
        failure_clusters,
        storage_units,
        hydro_units,
        lines,
        weather_years: Vec::new(),
    })
}
