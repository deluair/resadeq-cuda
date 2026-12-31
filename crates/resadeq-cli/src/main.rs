//! CLI entrypoint for `resadeq` sequential chronological Monte Carlo resource adequacy,
//! COPT analytical verification, multi-area network dispatch, and Marginal/Average ELCC.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod screen;
use resadeq_core::sim::{run_with_uncertainty, StandardError};
use resadeq_core::trace::Trace;
use std::env;
use std::fs;
use std::process::ExitCode;

use resadeq_core::json::{fmt_f64, json_str, JsonValue};
use resadeq_core::{
    compute_average_elcc, compute_marginal_elcc, dunkelflaute_multizone_preset,
    dunkelflaute_renewable_profile, evaluate_exact_copt, ieee_rts79_single_node,
    parse_scenario_json, AdequacySystem, DispatchScratch, ElccConfig, ElccResource, ElccTarget,
    LoleDefinition, ResadeqError, ResadeqResult, SimulationConfig, StorageUnit, ThermalOutageModel,
    ThermalUnit, TransmissionLine,
};

struct CliArgs {
    mode: String,
    se: Option<String>,
    preset: String,
    input: Option<String>,
    firm: Option<i32>,
    block: i32,
    battery: i32,
    repeats: Option<usize>,
    metal: bool,
    years: Option<usize>,
    threads: Option<usize>,
    seed: Option<u64>,
    lole_def: Option<LoleDefinition>,
    step_mw: f64,
    elcc_kind: String,
    target_metric: String,
    target_val: f64,
    delta_mw: f64,
    nameplate_mw: f64,
    resource: String,
    bess_hours: f64,
    calibrate: bool,
}

fn parse_args() -> ResadeqResult<CliArgs> {
    let mut args = CliArgs {
        se: None,
        mode: "eval".to_string(),
        preset: "rts79".to_string(),
        input: None,
        firm: None,
        block: 0,
        battery: 0,
        repeats: None,
        metal: false,
        years: None,
        threads: None,
        seed: None,
        lole_def: None,
        step_mw: 1.0,
        elcc_kind: "marginal".to_string(),
        target_metric: "lole".to_string(),
        target_val: 0.1,
        delta_mw: 100.0,
        nameplate_mw: 400.0,
        resource: "wind".to_string(),
        bess_hours: 4.0,
        calibrate: true,
    };

    let raw: Vec<String> = env::args().collect();
    let mut i = 1usize;
    while i < raw.len() {
        match raw[i].as_str() {
            "--se" => {
                i += 1;
                args.se = Some(
                    raw.get(i)
                        .ok_or_else(|| ResadeqError::InvalidInput("missing --se".into()))?
                        .clone(),
                );
            }
            "--mode" => {
                i += 1;
                args.mode = raw
                    .get(i)
                    .ok_or_else(|| ResadeqError::InvalidInput("--mode requires a value".into()))?
                    .clone();
            }
            "--preset" => {
                i += 1;
                args.preset = raw
                    .get(i)
                    .ok_or_else(|| ResadeqError::InvalidInput("--preset requires a value".into()))?
                    .clone();
            }
            "--input" => {
                i += 1;
                args.input = Some(
                    raw.get(i)
                        .ok_or_else(|| {
                            ResadeqError::InvalidInput("--input requires a path".into())
                        })?
                        .clone(),
                );
            }
            "--metal" => args.metal = true,
            "--firm-mw" | "--block-mw" | "--battery-mw" | "--repeats" => {
                let flag = &raw[i];
                i += 1;
                let value = raw
                    .get(i)
                    .and_then(|s| s.parse::<i32>().ok())
                    .ok_or_else(|| ResadeqError::InvalidInput(format!("invalid {flag}")))?;
                match flag.as_str() {
                    "--firm-mw" => args.firm = Some(value),
                    "--block-mw" => args.block = value,
                    "--battery-mw" => args.battery = value,
                    _ => args.repeats = Some(value as usize),
                }
            }
            "--years" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--years requires an integer".into())
                })?;
                args.years =
                    Some(s.parse::<usize>().map_err(|_| {
                        ResadeqError::InvalidInput(format!("invalid --years '{s}'"))
                    })?);
            }
            "--threads" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--threads requires an integer".into())
                })?;
                args.threads =
                    Some(s.parse::<usize>().map_err(|_| {
                        ResadeqError::InvalidInput(format!("invalid --threads '{s}'"))
                    })?);
            }
            "--seed" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--seed requires an integer".into())
                })?;
                args.seed =
                    Some(s.parse::<u64>().map_err(|_| {
                        ResadeqError::InvalidInput(format!("invalid --seed '{s}'"))
                    })?);
            }
            "--lole-def" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--lole-def requires 'any' or 'peak'".into())
                })?;
                args.lole_def = Some(match s.as_str() {
                    "any" => LoleDefinition::DailyAnyHour,
                    "peak" => LoleDefinition::DailyPeakHour,
                    _ => {
                        return Err(ResadeqError::InvalidInput(format!(
                            "invalid --lole-def '{s}'"
                        )))
                    }
                });
            }
            "--step-mw" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--step-mw requires a float".into())
                })?;
                args.step_mw = s
                    .parse::<f64>()
                    .map_err(|_| ResadeqError::InvalidInput(format!("invalid --step-mw '{s}'")))?;
            }
            "--kind" => {
                i += 1;
                args.elcc_kind = raw
                    .get(i)
                    .ok_or_else(|| {
                        ResadeqError::InvalidInput("--kind requires marginal|average".into())
                    })?
                    .clone();
            }
            "--target-metric" => {
                i += 1;
                args.target_metric = raw
                    .get(i)
                    .ok_or_else(|| {
                        ResadeqError::InvalidInput("--target-metric requires lole|lolh|eue".into())
                    })?
                    .clone();
            }
            "--target-val" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--target-val requires a float".into())
                })?;
                args.target_val = s.parse::<f64>().map_err(|_| {
                    ResadeqError::InvalidInput(format!("invalid --target-val '{s}'"))
                })?;
            }
            "--delta-mw" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--delta-mw requires a float".into())
                })?;
                args.delta_mw = s
                    .parse::<f64>()
                    .map_err(|_| ResadeqError::InvalidInput(format!("invalid --delta-mw '{s}'")))?;
            }
            "--nameplate-mw" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--nameplate-mw requires a float".into())
                })?;
                args.nameplate_mw = s.parse::<f64>().map_err(|_| {
                    ResadeqError::InvalidInput(format!("invalid --nameplate-mw '{s}'"))
                })?;
            }
            "--resource" => {
                i += 1;
                args.resource = raw
                    .get(i)
                    .ok_or_else(|| {
                        ResadeqError::InvalidInput("--resource requires wind|solar|bess".into())
                    })?
                    .clone();
            }
            "--bess-hours" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--bess-hours requires a float".into())
                })?;
                args.bess_hours = s.parse::<f64>().map_err(|_| {
                    ResadeqError::InvalidInput(format!("invalid --bess-hours '{s}'"))
                })?;
            }
            "--calibrate" => {
                i += 1;
                let s = raw.get(i).ok_or_else(|| {
                    ResadeqError::InvalidInput("--calibrate requires true|false".into())
                })?;
                args.calibrate = match s.as_str() {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => {
                        return Err(ResadeqError::InvalidInput(format!(
                            "invalid --calibrate '{s}'"
                        )))
                    }
                };
            }
            "--help" | "-h" => {
                return Err(ResadeqError::InvalidInput(
                    "usage: resadeq [--mode eval|copt|elcc|dispatch-check|screen] [--preset rts79|dunkelflaute] [--input PATH] [--years N] [--threads T] [--seed S] [--firm-mw MW] [--block-mw MW] [--battery-mw MW] [--metal] [--repeats N] [--se METHOD]".into(),
                ));
            }
            other => {
                return Err(ResadeqError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
        i += 1;
    }

    if args.mode != "screen" && (args.metal || args.repeats.is_some()) {
        return Err(ResadeqError::InvalidInput(
            "Metal and repeats require screen mode".into(),
        ));
    }
    if (args.firm.is_some() || args.block != 0 || args.battery != 0)
        && !args.input.as_ref().is_some_and(|p| p.ends_with(".csv"))
    {
        return Err(ResadeqError::InvalidInput(
            "firm, block and battery capacities require CSV input".into(),
        ));
    }
    if args.block < 0 || args.battery < 0 {
        return Err(ResadeqError::InvalidInput(
            "negative block or battery size".into(),
        ));
    }
    if args.mode == "screen" && args.lole_def == Some(LoleDefinition::DailyPeakHour) {
        return Err(ResadeqError::InvalidInput(
            "screen uses any-hour LOLE".into(),
        ));
    }
    if args.se.is_some() && args.mode != "eval" {
        return Err(ResadeqError::InvalidInput("--se requires eval".into()));
    }
    Ok(args)
}

fn load_system_and_cfg(args: &CliArgs) -> ResadeqResult<(AdequacySystem, SimulationConfig)> {
    let (sys, mut cfg) = if let Some(path) = &args.input {
        let txt = fs::read_to_string(path)
            .map_err(|e| ResadeqError::IoError(format!("failed reading '{path}': {e}")))?;
        if path.ends_with(".csv") {
            let firm = args
                .firm
                .ok_or_else(|| ResadeqError::InvalidInput("CSV requires --firm-mw".into()))?;
            let mut sys = Trace::parse(&txt)?.system(f64::from(firm));
            if args.block > 0 {
                // Calibrate continuous rates to the screen's hourly transition matrix.
                let rate = -(-17_f64 / 512.).ln_1p();
                sys.thermal_units.push(ThermalUnit {
                    id: "block".into(),
                    zone_idx: 0,
                    capacity_mw: args.block.into(),
                    outage_model: ThermalOutageModel::two_state_eford(
                        1. / 17.,
                        17. / (16. * rate),
                    )?,
                });
            }
            if args.battery > 0 {
                let power = f64::from(args.battery);
                sys.storage_units.push(StorageUnit {
                    id: "battery".into(),
                    zone_idx: 0,
                    charge_power_mw: power,
                    discharge_power_mw: power,
                    energy_max_mwh: 4. * power,
                    energy_min_mwh: 0.,
                    initial_energy_mwh: 4. * power,
                    charge_eff: 1.,
                    discharge_eff: 1.,
                    self_discharge_per_h: 0.,
                    discharge_cost_per_mwh: 0.002,
                });
            }
            (sys, SimulationConfig::default())
        } else {
            parse_scenario_json(&txt)?
        }
    } else {
        let sys = match args.preset.as_str() {
            "rts79" => ieee_rts79_single_node()?,
            "dunkelflaute" => dunkelflaute_multizone_preset()?,
            other => {
                return Err(ResadeqError::InvalidInput(format!(
                    "unknown preset '{other}'"
                )))
            }
        };
        (sys, SimulationConfig::default())
    };
    if let Some(y) = args.years {
        cfg.n_years = y;
    }
    if let Some(t) = args.threads {
        cfg.n_threads = t;
    }
    if let Some(s) = args.seed {
        cfg.seed = s;
    }
    if let Some(ld) = args.lole_def {
        cfg.lole_definition = ld;
    }
    Ok((sys, cfg))
}

fn fmt_f64_vec(vals: &[f64]) -> String {
    let parts: Vec<String> = vals.iter().map(|&v| fmt_f64(v)).collect();
    format!("[{}]", parts.join(", "))
}

fn run_eval(args: &CliArgs) -> ResadeqResult<String> {
    let (sys, cfg) = load_system_and_cfg(args)?;
    let method = args.se.as_deref().unwrap_or("sample");
    let invalid = || {
        ResadeqError::InvalidInput(
            "expected sample, hc0..hc3, crv1..crv3, hac:L or bootstrap:B".into(),
        )
    };
    let se = match method {
        "sample" | "hc1" | "hc2" | "crv1" | "crv2" => StandardError::Sample,
        "hc0" => StandardError::Hc0,
        "hc3" | "crv3" => StandardError::Hc3,
        _ => {
            let (kind, n) = method.split_once(':').ok_or_else(invalid)?;
            let n = n.parse().map_err(|_| invalid())?;
            match kind {
                "hac" => StandardError::Hac(n),
                "bootstrap" => StandardError::Bootstrap(n),
                _ => return Err(invalid()),
            }
        }
    };
    let m = run_with_uncertainty(&sys, &cfg, se)?;
    Ok(format!(
        "{{\n  \"mode\": \"eval\",\n  \"se_method\": \"{method}\",\n  \"n_years\": {},\n  \"n_threads\": {},\n  \"lole_days_per_yr\": {},\n  \"lole_se\": {},\n  \"lole_daily_any_hour\": {},\n  \"lole_daily_peak_hour\": {},\n  \"lolh_hours_per_yr\": {},\n  \"lolh_se\": {},\n  \"eue_mwh_per_yr\": {},\n  \"eue_se\": {},\n  \"neue_ppm\": {},\n  \"eue_cvar95_mwh\": {},\n  \"curtailed_mwh_per_yr\": {},\n  \"max_hourly_shortfall_mw\": {},\n  \"cluster_outage_hours_per_yr\": {},\n  \"zone_eue_mwh_per_yr\": {},\n  \"zone_lolh_hours_per_yr\": {},\n  \"min_storage_soc_mwh\": {},\n  \"min_hydro_soc_mwh\": {}\n}}",
        m.n_years,
        m.n_threads,
        fmt_f64(m.lole_days_per_yr),
        fmt_f64(m.lole_se),
        fmt_f64(m.lole_daily_any_hour),
        fmt_f64(m.lole_daily_peak_hour),
        fmt_f64(m.lolh_hours_per_yr),
        fmt_f64(m.lolh_se),
        fmt_f64(m.eue_mwh_per_yr),
        fmt_f64(m.eue_se),
        fmt_f64(m.neue_ppm),
        fmt_f64(m.eue_cvar95_mwh),
        fmt_f64(m.curtailed_mwh_per_yr),
        fmt_f64(m.max_hourly_shortfall_mw),
        fmt_f64(m.cluster_outage_hours_per_yr),
        fmt_f64_vec(&m.zone_eue_mwh_per_yr),
        fmt_f64_vec(&m.zone_lolh_hours_per_yr),
        fmt_f64_vec(&m.min_storage_soc_mwh),
        fmt_f64_vec(&m.min_hydro_soc_mwh),
    ))
}

fn run_copt(args: &CliArgs) -> ResadeqResult<String> {
    let (sys, _) = load_system_and_cfg(args)?;
    let c = evaluate_exact_copt(&sys, args.step_mw)?;
    Ok(format!(
        "{{\n  \"mode\": \"copt\",\n  \"total_thermal_mw\": {},\n  \"table_states\": {},\n  \"lole_daily_peak_days_per_yr\": {},\n  \"lolh_hours_per_yr\": {},\n  \"eue_mwh_per_yr\": {},\n  \"neue_ppm\": {}\n}}",
        fmt_f64(c.total_thermal_mw),
        c.table_states,
        fmt_f64(c.lole_daily_peak_days_per_yr),
        fmt_f64(c.lolh_hours_per_yr),
        fmt_f64(c.eue_mwh_per_yr),
        fmt_f64(c.neue_ppm),
    ))
}

fn build_solar_profile(nameplate_mw: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(8760);
    for h in 0..8760 {
        let day = (h / 24) as f64;
        let hod = (h % 24) as f64;
        let season = 0.65 + 0.35 * ((day - 172.0) * std::f64::consts::TAU / 365.0).cos();
        let diurnal = ((hod - 6.0) * std::f64::consts::PI / 12.0).sin().max(0.0);
        out.push((nameplate_mw * 0.78 * season * diurnal).clamp(0.0, nameplate_mw));
    }
    out
}

fn run_elcc(args: &CliArgs) -> ResadeqResult<String> {
    let (sys, cfg) = load_system_and_cfg(args)?;
    let target = match args.target_metric.as_str() {
        "lole" => ElccTarget::LoleDaysPerYr(args.target_val),
        "lolh" => ElccTarget::LolhHoursPerYr(args.target_val),
        "eue" => ElccTarget::EueMwhPerYr(args.target_val),
        other => {
            return Err(ResadeqError::InvalidInput(format!(
                "unknown --target-metric '{other}'"
            )))
        }
    };
    let elcc_cfg = ElccConfig {
        target,
        firm_zone_idx: 0,
        calibrate_base_to_target: args.calibrate,
        tol_mw: 0.25,
        tol_metric: 1e-4,
        max_iters: 35,
    };

    if !args.nameplate_mw.is_finite() || args.nameplate_mw <= 0.0 {
        return Err(ResadeqError::InvalidInput(
            "nameplate must be finite and positive".into(),
        ));
    }
    let resource = match args.resource.as_str() {
        "wind" | "solar" if args.input.as_ref().is_some_and(|p| p.ends_with(".csv")) => {
            let trace = Trace::parse(
                &fs::read_to_string(args.input.as_deref().unwrap_or_default())
                    .map_err(|e| ResadeqError::IoError(e.to_string()))?,
            )?;
            let mut hourly_mw = if args.resource == "wind" {
                trace.wind
            } else {
                trace.solar
            };
            let peak = hourly_mw.iter().copied().fold(0., f64::max);
            if peak <= 0. {
                return Err(ResadeqError::InvalidInput("zero output profile".into()));
            }
            for x in &mut hourly_mw {
                *x = (*x / peak) * args.nameplate_mw;
            }
            ElccResource::RenewableProfile {
                zone_idx: 0,
                nameplate_mw: args.nameplate_mw,
                hourly_mw,
            }
        }
        "wind" => ElccResource::RenewableProfile {
            zone_idx: 0,
            nameplate_mw: args.nameplate_mw,
            hourly_mw: dunkelflaute_renewable_profile(args.nameplate_mw),
        },
        "solar" => ElccResource::RenewableProfile {
            zone_idx: 0,
            nameplate_mw: args.nameplate_mw,
            hourly_mw: build_solar_profile(args.nameplate_mw),
        },
        "bess" => {
            let emax = args.nameplate_mw * args.bess_hours;
            ElccResource::BatteryStorage {
                unit: StorageUnit {
                    id: "ELCC_BESS".to_string(),
                    zone_idx: 0,
                    charge_power_mw: args.nameplate_mw,
                    discharge_power_mw: args.nameplate_mw,
                    energy_max_mwh: emax,
                    energy_min_mwh: 0.0,
                    initial_energy_mwh: emax * 0.8,
                    charge_eff: 0.92,
                    discharge_eff: 0.92,
                    self_discharge_per_h: 0.0,
                    discharge_cost_per_mwh: 0.002,
                },
            }
        }
        other => {
            return Err(ResadeqError::InvalidInput(format!(
                "unknown --resource '{other}'"
            )))
        }
    };

    let res = match args.elcc_kind.as_str() {
        "marginal" => compute_marginal_elcc(&sys, &cfg, &elcc_cfg, &resource, args.delta_mw)?,
        "average" => compute_average_elcc(&sys, &cfg, &elcc_cfg, &resource)?,
        other => {
            return Err(ResadeqError::InvalidInput(format!(
                "unknown --kind '{other}'"
            )))
        }
    };

    Ok(format!(
        "{{\n  \"mode\": \"elcc\",\n  \"kind\": {},\n  \"resource\": {},\n  \"n_years\": {},\n  \"evaluated_nameplate_mw\": {},\n  \"elcc_mw\": {},\n  \"elcc_fraction\": {},\n  \"base_calibration_mw\": {},\n  \"base_metric\": {},\n  \"post_metric\": {},\n  \"matched_metric\": {},\n  \"evaluations\": {},\n  \"bracket_width_mw\": {}\n}}",
        json_str(&res.kind),
        json_str(&args.resource),
        cfg.n_years,
        fmt_f64(res.evaluated_nameplate_mw),
        fmt_f64(res.elcc_mw),
        fmt_f64(res.elcc_fraction),
        fmt_f64(res.base_calibration_mw),
        fmt_f64(res.base_metric),
        fmt_f64(res.post_metric),
        fmt_f64(res.matched_metric),
        res.evaluations,
        fmt_f64(res.bracket_width_mw),
    ))
}

fn run_dispatch_check(args: &CliArgs) -> ResadeqResult<String> {
    let path = args.input.as_ref().ok_or_else(|| {
        ResadeqError::InvalidInput("--mode dispatch-check requires --input PATH".into())
    })?;
    let txt = fs::read_to_string(path)
        .map_err(|e| ResadeqError::IoError(format!("failed reading '{path}': {e}")))?;
    let root = JsonValue::parse(&txt)?;
    let cases = root
        .get("cases")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ResadeqError::InvalidInput("missing 'cases' array".into()))?;

    let mut out_items = Vec::with_capacity(cases.len());
    for (ci, cv) in cases.iter().enumerate() {
        let gen_mw = cv
            .get("gen_mw")
            .ok_or_else(|| ResadeqError::InvalidInput(format!("case[{ci}] missing gen_mw")))?
            .as_f64_vec("gen_mw")?;
        let load_mw = cv
            .get("load_mw")
            .ok_or_else(|| ResadeqError::InvalidInput(format!("case[{ci}] missing load_mw")))?
            .as_f64_vec("load_mw")?;
        let voll = cv
            .get("voll_per_mwh")
            .ok_or_else(|| ResadeqError::InvalidInput(format!("case[{ci}] missing voll_per_mwh")))?
            .as_f64_vec("voll_per_mwh")?;
        let n_zones = gen_mw.len();
        let hydro_dis = if let Some(v) = cv.get("hydro_dis_max_mw") {
            v.as_f64_vec("hydro_dis_max_mw")?
        } else {
            vec![0.0; n_zones]
        };
        let hydro_cost = if let Some(v) = cv.get("hydro_cost") {
            v.as_f64_vec("hydro_cost")?
        } else {
            vec![0.0005; n_zones]
        };
        let bess_dis = if let Some(v) = cv.get("bess_dis_max_mw") {
            v.as_f64_vec("bess_dis_max_mw")?
        } else {
            vec![0.0; n_zones]
        };
        let bess_dis_cost = if let Some(v) = cv.get("bess_dis_cost") {
            v.as_f64_vec("bess_dis_cost")?
        } else {
            vec![0.002; n_zones]
        };
        let bess_ch = if let Some(v) = cv.get("bess_ch_max_mw") {
            v.as_f64_vec("bess_ch_max_mw")?
        } else {
            vec![0.0; n_zones]
        };

        let mut lines = Vec::new();
        if let Some(larr) = cv.get("lines").and_then(|v| v.as_array()) {
            for (li, lv) in larr.iter().enumerate() {
                lines.push(TransmissionLine {
                    id: format!("L{li}"),
                    from_zone: lv.get("from_zone").and_then(|v| v.as_usize()).unwrap_or(0),
                    to_zone: lv.get("to_zone").and_then(|v| v.as_usize()).unwrap_or(0),
                    atc_mw: lv.get("atc_mw").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    wheeling_cost_per_mwh: lv
                        .get("wheeling_cost_per_mwh")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                    loss_rate: lv.get("loss_rate").and_then(|v| v.as_f64()).unwrap_or(0.0),
                });
            }
        }
        for line in &lines {
            line.validate(n_zones)?;
        }

        let mut scratch = DispatchScratch::new(n_zones, &lines);
        let obj_cost = scratch.solve_hour(
            &gen_mw,
            &load_mw,
            &voll,
            &hydro_dis,
            &hydro_cost,
            &bess_dis,
            &bess_dis_cost,
            &bess_ch,
            &lines,
        )?;
        let total_unserved: f64 = scratch.unserved_mw.iter().sum();

        out_items.push(format!(
            "    {{\n      \"case\": {ci},\n      \"objective_cost\": {},\n      \"total_unserved_mw\": {},\n      \"unserved_mw\": {},\n      \"curtailed_mw\": {},\n      \"hydro_dispatched_mw\": {},\n      \"battery_discharged_mw\": {},\n      \"battery_charged_mw\": {},\n      \"line_flows_mw\": {}\n    }}",
            fmt_f64(obj_cost),
            fmt_f64(total_unserved),
            fmt_f64_vec(&scratch.unserved_mw),
            fmt_f64_vec(&scratch.curtailed_mw),
            fmt_f64_vec(&scratch.hydro_dispatched_mw),
            fmt_f64_vec(&scratch.battery_discharged_mw),
            fmt_f64_vec(&scratch.battery_charged_mw),
            fmt_f64_vec(&scratch.line_flows_mw),
        ));
    }

    Ok(format!(
        "{{\n  \"mode\": \"dispatch-check\",\n  \"cases\": [\n{}\n  ]\n}}",
        out_items.join(",\n")
    ))
}

fn dispatch(args: &CliArgs) -> ResadeqResult<String> {
    match args.mode.as_str() {
        "screen" => screen::run(args),
        "eval" => run_eval(args),
        "copt" => run_copt(args),
        "elcc" => run_elcc(args),
        "dispatch-check" => run_dispatch_check(args),
        other => Err(ResadeqError::InvalidInput(format!(
            "unknown --mode '{other}'"
        ))),
    }
}

fn main() -> ExitCode {
    match parse_args().and_then(|a| dispatch(&a)) {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}
