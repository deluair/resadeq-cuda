//! Multi-threaded (`std::thread::scope`) sequential chronological Monte Carlo
//! simulator across `10,000-100,000+` synthetic years with deterministic CRN.

use crate::error::ResadeqResult;
use crate::model::{AdequacySystem, LoleDefinition, ReliabilityMetrics, SimulationConfig};
use crate::network::DispatchScratch;
use crate::rng::YearRng;

#[derive(Debug, Clone)]
struct YearSummary {
    demand_mwh: f64,
    lole_any_days: f64,
    lole_peak_days: f64,
    lolh_hours: f64,
    eue_mwh: f64,
    curtailed_mwh: f64,
    max_shortfall_mw: f64,
    cluster_outage_hours: f64,
    zone_eue: Vec<f64>,
    zone_lolh: Vec<f64>,
    min_storage_soc: Vec<f64>,
    min_hydro_soc: Vec<f64>,
}

/// Runs the full multi-threaded chronological sequential Monte Carlo simulation.
pub fn run_sequential_mc(
    system: &AdequacySystem,
    config: &SimulationConfig,
) -> ResadeqResult<ReliabilityMetrics> {
    run_with_uncertainty(system, config, StandardError::Sample)
}

/// Standard errors for an intercept-only mean of annual observations.
/// With one observation per independent year each cluster is a singleton.
#[derive(Clone, Copy, Debug)]
pub enum StandardError {
    /// Sample standard deviation divided by sqrt(n), also HC1, HC2, CRV1 and CRV2.
    Sample,
    /// Unadjusted sandwich estimate.
    Hc0,
    /// Squared leverage correction, also singleton CRV3.
    Hc3,
    /// Bartlett kernel on annual scores with specified maximum lag.
    Hac(usize),
    /// Deterministic resampling of entire years with replacement.
    Bootstrap(usize),
}

impl StandardError {
    fn estimate(self, values: &[f64], mean: f64, seed: u64) -> f64 {
        let n = values.len();
        if n < 2 {
            return 0.;
        }
        let count = n as f64;
        let ss = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
        match self {
            Self::Sample => (ss / (count * (count - 1.))).sqrt(),
            Self::Hc0 => ss.sqrt() / count,
            Self::Hc3 => ss.sqrt() / (count - 1.),
            Self::Hac(lags) => {
                let mut variance = ss;
                for lag in 1..=lags {
                    let cross = values[lag..]
                        .iter()
                        .zip(values)
                        .map(|(a, b)| (a - mean) * (b - mean))
                        .sum::<f64>();
                    variance += 2. * (1. - lag as f64 / (lags + 1) as f64) * cross;
                }
                variance.max(0.).sqrt() / count
            }
            Self::Bootstrap(reps) => {
                let mut rng = YearRng::from_counter(seed, 0, 3);
                let (mut avg, mut m2) = (0., 0.);
                for i in 1..=reps {
                    let sample = (0..n)
                        .map(|_| values[(rng.next_u64() % n as u64) as usize] - mean)
                        .sum::<f64>()
                        / count;
                    let diff = sample - avg;
                    avg += diff / i as f64;
                    m2 += diff * (sample - avg);
                }
                (m2 / (reps - 1) as f64).sqrt()
            }
        }
    }
}

/// Simulate with a chosen sampling-error estimator for LOLE, LOLH and EUE.
pub fn run_with_uncertainty(
    system: &AdequacySystem,
    config: &SimulationConfig,
    se: StandardError,
) -> ResadeqResult<ReliabilityMetrics> {
    if matches!(se,StandardError::Hac(l) if l>=config.n_years)
        || matches!(se, StandardError::Bootstrap(0 | 1))
    {
        return Err(crate::ResadeqError::InvalidInput(
            "HAC lag must be below years and bootstrap needs at least two draws".into(),
        ));
    }
    system.validate()?;
    config.validate()?;

    let avail_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if config.n_threads == 0 {
        avail_threads.min(config.n_years)
    } else {
        config.n_threads.min(config.n_years).min(avail_threads)
    }
    .max(1);

    let years_per_chunk = config.n_years.div_ceil(n_threads);
    let mut chunk_results: Vec<Vec<YearSummary>> = vec![Vec::new(); n_threads];

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, slot) in chunk_results.iter_mut().enumerate() {
            let start_yr = tid * years_per_chunk;
            let end_yr = ((tid + 1) * years_per_chunk).min(config.n_years);
            if start_yr >= end_yr {
                continue;
            }
            handles.push(scope.spawn(move || -> ResadeqResult<()> {
                let mut local = Vec::with_capacity(end_yr - start_yr);
                let mut worker = WorkerBuffers::new(system);
                for yr in start_yr..end_yr {
                    let summary = worker.simulate_year(system, config, yr)?;
                    local.push(summary);
                }
                *slot = local;
                Ok(())
            }));
        }
        for h in handles {
            if let Ok(res) = h.join() {
                res?;
            } else {
                return Err(crate::error::ResadeqError::NumericalError(
                    "worker thread panicked unexpectedly".to_string(),
                ));
            }
        }
        Ok::<(), crate::error::ResadeqError>(())
    })?;

    let n_zones = system.zones.len();
    let n_stor = system.storage_units.len();
    let n_hydro = system.hydro_units.len();
    let ny = config.n_years as f64;

    let mut sum_demand = 0.;
    let mut all_lole = Vec::with_capacity(config.n_years);
    let mut all_lolh = Vec::with_capacity(config.n_years);
    let mut all_eue = Vec::with_capacity(config.n_years);
    let mut sum_lole_any = 0.0;
    let mut sum_lole_peak = 0.0;
    let mut sum_lolh = 0.0;
    let mut sum_eue = 0.0;
    let mut sum_curtail = 0.0;
    let mut sum_cluster_out = 0.0;
    let mut max_shortfall = 0.0_f64;
    let mut zone_eue_sum = vec![0.0; n_zones];
    let mut zone_lolh_sum = vec![0.0; n_zones];
    let mut min_storage_soc = vec![f64::INFINITY; n_stor];
    let mut min_hydro_soc = vec![f64::INFINITY; n_hydro];

    for chunk in chunk_results {
        for ys in chunk {
            sum_lole_any += ys.lole_any_days;
            sum_lole_peak += ys.lole_peak_days;
            sum_lolh += ys.lolh_hours;
            sum_eue += ys.eue_mwh;
            sum_demand += ys.demand_mwh;
            all_lole.push(match config.lole_definition {
                LoleDefinition::DailyAnyHour => ys.lole_any_days,
                LoleDefinition::DailyPeakHour => ys.lole_peak_days,
            });
            all_lolh.push(ys.lolh_hours);
            all_eue.push(ys.eue_mwh);
            sum_curtail += ys.curtailed_mwh;
            sum_cluster_out += ys.cluster_outage_hours;
            if ys.max_shortfall_mw > max_shortfall {
                max_shortfall = ys.max_shortfall_mw;
            }
            for z in 0..n_zones {
                zone_eue_sum[z] += ys.zone_eue[z];
                zone_lolh_sum[z] += ys.zone_lolh[z];
            }
            for (dst, &val) in min_storage_soc.iter_mut().zip(ys.min_storage_soc.iter()) {
                if val < *dst {
                    *dst = val;
                }
            }
            for (dst, &val) in min_hydro_soc.iter_mut().zip(ys.min_hydro_soc.iter()) {
                if val < *dst {
                    *dst = val;
                }
            }
        }
    }

    if n_stor == 0 {
        min_storage_soc.clear();
    }
    if n_hydro == 0 {
        min_hydro_soc.clear();
    }

    let lole_any = sum_lole_any / ny;
    let lole_peak = sum_lole_peak / ny;
    let lolh = sum_lolh / ny;
    let eue = sum_eue / ny;

    let lole_days_per_yr = match config.lole_definition {
        LoleDefinition::DailyAnyHour => lole_any,
        LoleDefinition::DailyPeakHour => lole_peak,
    };
    let lole_se = se.estimate(&all_lole, lole_days_per_yr, config.seed);
    let lolh_se = se.estimate(&all_lolh, lolh, config.seed);
    let eue_se = se.estimate(&all_eue, eue, config.seed);

    // Average exactly 5% of the probability mass, splitting the boundary year.
    all_eue.sort_unstable_by(|a, b| b.total_cmp(a));
    let whole = config.n_years / 20;
    let fraction = (config.n_years % 20) as f64 / 20.;
    let eue_cvar95_mwh =
        (all_eue[..whole].iter().sum::<f64>() + fraction * all_eue[whole]) / (ny / 20.);
    let ann_demand = sum_demand / ny;
    let neue_ppm = if ann_demand > 0.0 {
        (eue / ann_demand) * 1_000_000.0
    } else {
        0.0
    };

    let zone_eue_mwh_per_yr = zone_eue_sum.into_iter().map(|v| v / ny).collect();
    let zone_lolh_hours_per_yr = zone_lolh_sum.into_iter().map(|v| v / ny).collect();

    Ok(ReliabilityMetrics {
        n_years: config.n_years,
        n_threads,
        lole_days_per_yr,
        lole_se,
        lole_daily_any_hour: lole_any,
        lole_daily_peak_hour: lole_peak,
        lolh_hours_per_yr: lolh,
        lolh_se,
        eue_mwh_per_yr: eue,
        eue_se,
        neue_ppm,
        eue_cvar95_mwh,
        curtailed_mwh_per_yr: sum_curtail / ny,
        max_hourly_shortfall_mw: max_shortfall,
        cluster_outage_hours_per_yr: sum_cluster_out / ny,
        zone_eue_mwh_per_yr,
        zone_lolh_hours_per_yr,
        min_storage_soc_mwh: min_storage_soc,
        min_hydro_soc_mwh: min_hydro_soc,
    })
}

struct WorkerBuffers {
    unit_states: Vec<usize>,
    unit_fail_mult: Vec<f64>,
    unit_cap_cap: Vec<f64>,
    unit_in_cluster: Vec<bool>,
    noncluster_thermal_mw: Vec<Vec<f64>>,
    cluster_active: Vec<bool>,
    storage_soc: Vec<f64>,
    hydro_soc: Vec<f64>,
    min_storage_soc: Vec<f64>,
    min_hydro_soc: Vec<f64>,
    gen_mw: Vec<f64>,
    load_mw: Vec<f64>,
    voll_per_mwh: Vec<f64>,
    hydro_mand_mw: Vec<f64>,
    hydro_dis_max_mw: Vec<f64>,
    hydro_cost: Vec<f64>,
    hydro_post_inflow: Vec<f64>,
    bess_dis_max_mw: Vec<f64>,
    bess_dis_cost: Vec<f64>,
    bess_ch_max_mw: Vec<f64>,
    zone_eue: Vec<f64>,
    zone_lolh: Vec<f64>,
    dispatch: DispatchScratch,
    has_clusters: bool,
    has_storage_or_hydro: bool,
}

impl WorkerBuffers {
    fn new(system: &AdequacySystem) -> Self {
        let n_zones = system.zones.len();
        let n_units = system.thermal_units.len();
        let n_clusters = system.failure_clusters.len();
        let n_stor = system.storage_units.len();
        let n_hydro = system.hydro_units.len();
        let voll_per_mwh: Vec<f64> = system.zones.iter().map(|z| z.voll_per_mwh).collect();

        let mut unit_in_cluster = vec![false; n_units];
        for cl in &system.failure_clusters {
            for &idx in &cl.unit_indices {
                if idx < n_units {
                    unit_in_cluster[idx] = true;
                }
            }
        }

        let mut hydro_cost = vec![f64::INFINITY; n_zones];
        for h in &system.hydro_units {
            hydro_cost[h.zone_idx] = hydro_cost[h.zone_idx].min(h.dispatch_cost_per_mwh);
        }
        for c in &mut hydro_cost {
            if !c.is_finite() {
                *c = 0.0;
            }
        }
        let mut bess_dis_cost = vec![f64::INFINITY; n_zones];
        for s in &system.storage_units {
            bess_dis_cost[s.zone_idx] = bess_dis_cost[s.zone_idx].min(s.discharge_cost_per_mwh);
        }
        for c in &mut bess_dis_cost {
            if !c.is_finite() {
                *c = 0.0;
            }
        }

        Self {
            unit_states: vec![0; n_units],
            unit_fail_mult: vec![1.0; n_units],
            unit_cap_cap: vec![1.0; n_units],
            unit_in_cluster,
            noncluster_thermal_mw: vec![vec![0.0; system.hours_per_year]; n_zones],
            cluster_active: vec![false; n_clusters],
            storage_soc: vec![0.0; n_stor],
            hydro_soc: vec![0.0; n_hydro],
            min_storage_soc: vec![0.0; n_stor],
            min_hydro_soc: vec![0.0; n_hydro],
            gen_mw: vec![0.0; n_zones],
            load_mw: vec![0.0; n_zones],
            voll_per_mwh,
            hydro_mand_mw: vec![0.0; n_hydro],
            hydro_dis_max_mw: vec![0.0; n_zones],
            hydro_cost,
            hydro_post_inflow: vec![0.0; n_hydro],
            bess_dis_max_mw: vec![0.0; n_zones],
            bess_dis_cost,
            bess_ch_max_mw: vec![0.0; n_zones],
            zone_eue: vec![0.0; n_zones],
            zone_lolh: vec![0.0; n_zones],
            dispatch: DispatchScratch::new(n_zones, &system.lines),
            has_clusters: n_clusters > 0,
            has_storage_or_hydro: n_stor > 0 || n_hydro > 0,
        }
    }

    fn simulate_year(
        &mut self,
        system: &AdequacySystem,
        config: &SimulationConfig,
        year_idx: usize,
    ) -> ResadeqResult<YearSummary> {
        let mut weather_rng = YearRng::from_counter(config.seed, year_idx, 0);
        let mut outage_rng = YearRng::from_counter(config.seed, year_idx, 1);
        let mut cluster_rng = YearRng::from_counter(config.seed, year_idx, 2);

        let n_zones = system.zones.len();
        let hours = system.hours_per_year;

        // Sample weather-year trace if weather pool is provided.
        let wy_opt = if !system.weather_years.is_empty() {
            let idx = (weather_rng.next_u64() as usize) % system.weather_years.len();
            Some(&system.weather_years[idx])
        } else {
            None
        };

        let temp_shift = if config.temp_anomaly_std_c > 0.0 {
            weather_rng.next_normal() * config.temp_anomaly_std_c
        } else {
            0.0
        };
        let load_scale = if config.load_weather_std > 0.0 {
            (1.0 + weather_rng.next_normal() * config.load_weather_std).max(0.5)
        } else {
            1.0
        };

        // Pre-generate exact hourly capacity trajectory for all non-clustered Markov units
        // using geometric holding-time jump sampling into a difference array + prefix sum.
        for buf in &mut self.noncluster_thermal_mw {
            buf.fill(0.0);
        }
        for (i, u) in system.thermal_units.iter().enumerate() {
            if self.unit_in_cluster[i] {
                self.unit_states[i] = u.outage_model.sample_initial_state(&mut outage_rng);
                continue;
            }
            let z_buf = &mut self.noncluster_thermal_mw[u.zone_idx];
            let mut cur_state = u.outage_model.sample_initial_state(&mut outage_rng);
            let mut cur_avail = u.outage_model.availability(cur_state);
            z_buf[0] += u.capacity_mw * cur_avail;
            let mut h = 0usize;
            while h < hours {
                let (dwell, next_state) =
                    u.outage_model
                        .sample_jump(cur_state, hours - h, &mut outage_rng);
                let h_next = h.saturating_add(dwell);
                if h_next >= hours {
                    break;
                }
                let next_avail = u.outage_model.availability(next_state);
                z_buf[h_next] += u.capacity_mw * (next_avail - cur_avail);
                cur_state = next_state;
                cur_avail = next_avail;
                h = h_next;
            }
        }
        for z_buf in &mut self.noncluster_thermal_mw {
            let mut running = 0.0;
            for v in z_buf.iter_mut() {
                running += *v;
                *v = running;
            }
        }

        self.cluster_active.fill(false);

        // Initialize storage and hydro states of charge.
        for (i, s) in system.storage_units.iter().enumerate() {
            self.storage_soc[i] = s.initial_energy_mwh;
            self.min_storage_soc[i] = s.initial_energy_mwh;
        }
        for (i, h) in system.hydro_units.iter().enumerate() {
            self.hydro_soc[i] = h.initial_energy_mwh;
            self.min_hydro_soc[i] = h.initial_energy_mwh;
        }

        self.zone_eue.fill(0.0);
        self.zone_lolh.fill(0.0);

        let mut demand_mwh = 0.;
        let mut lolh_hours = 0.0;
        let mut eue_mwh = 0.0;
        let mut curtailed_mwh = 0.0;
        let mut max_shortfall_mw = 0.0_f64;
        let mut cluster_outage_hours = 0.0;
        let mut lole_any_days = 0.0;
        let mut lole_peak_days = 0.0;

        let mut day_has_lol = false;
        let mut day_peak_load = -1.0_f64;
        let mut day_peak_unserved = 0.0_f64;

        let lol_eps = config.lol_threshold_mw;

        for h in 0..hours {
            // 1. Update ambient-cold correlated failure clusters if present.
            if self.has_clusters {
                self.unit_fail_mult.fill(1.0);
                self.unit_cap_cap.fill(1.0);
                for (c_idx, cl) in system.failure_clusters.iter().enumerate() {
                    let base_temp = wy_opt
                        .and_then(|wy| wy.temperature_c.as_ref())
                        .map(|t| t[cl.zone_idx][h])
                        .or_else(|| {
                            system.zones[cl.zone_idx]
                                .temperature_c
                                .as_ref()
                                .map(|t| t[h])
                        })
                        .unwrap_or(15.);
                    let temp_c = base_temp + temp_shift;
                    let (sev, p_rec) = cl.hourly_rates(temp_c);
                    let active = if self.cluster_active[c_idx] {
                        cluster_rng.next_f64() >= p_rec
                    } else if sev > 0.0 {
                        cluster_rng.next_f64() < (cl.common_mode_onset_prob * sev)
                    } else {
                        false
                    };
                    self.cluster_active[c_idx] = active;
                    if active {
                        cluster_outage_hours += 1.0;
                    }
                    let unit_mult = 1.0 + (cl.cold_fail_multiplier - 1.0) * sev;
                    for &u_idx in &cl.unit_indices {
                        if unit_mult > self.unit_fail_mult[u_idx] {
                            self.unit_fail_mult[u_idx] = unit_mult;
                        }
                        if active && cl.cluster_availability_cap < self.unit_cap_cap[u_idx] {
                            self.unit_cap_cap[u_idx] = cl.cluster_availability_cap;
                        }
                    }
                }
            }

            // 2. Accumulate renewables, firm capacity, non-clustered thermal, and clustered thermal.
            for z in 0..n_zones {
                let ren = if let Some(wy) = wy_opt {
                    wy.renewable_mw[z][h]
                } else {
                    system.zones[z].renewable_mw[h]
                };
                let ld = if let Some(wy) = wy_opt {
                    wy.load_mw[z][h]
                } else {
                    system.zones[z].load_mw[h]
                };
                self.gen_mw[z] =
                    ren + system.zones[z].firm_capacity_mw + self.noncluster_thermal_mw[z][h];
                self.load_mw[z] = ld * load_scale;
                demand_mwh += self.load_mw[z];
            }

            if self.has_clusters {
                for (i, u) in system.thermal_units.iter().enumerate() {
                    if !self.unit_in_cluster[i] {
                        continue;
                    }
                    if h > 0 {
                        self.unit_states[i] = u.outage_model.step(
                            self.unit_states[i],
                            self.unit_fail_mult[i],
                            &mut outage_rng,
                        );
                    }
                    let avail = u
                        .outage_model
                        .availability(self.unit_states[i])
                        .min(self.unit_cap_cap[i]);
                    self.gen_mw[u.zone_idx] += u.capacity_mw * avail;
                }
            }

            // 3. Hydro mandatory minimum releases + storage/hydro dispatch bounds.
            if self.has_storage_or_hydro {
                self.hydro_dis_max_mw.fill(0.0);
                self.bess_dis_max_mw.fill(0.0);
                self.bess_ch_max_mw.fill(0.0);
                self.hydro_cost.fill(f64::INFINITY);
                self.bess_dis_cost.fill(f64::INFINITY);
                for (i, hu) in system.hydro_units.iter().enumerate() {
                    let (mand, disc, post_inflow) = hu.hourly_limits(self.hydro_soc[i], h, 1.0);
                    self.hydro_mand_mw[i] = mand;
                    self.hydro_post_inflow[i] = post_inflow;
                    self.gen_mw[hu.zone_idx] += mand;
                    self.hydro_dis_max_mw[hu.zone_idx] += disc;
                    if disc > 0.0 && hu.dispatch_cost_per_mwh < self.hydro_cost[hu.zone_idx] {
                        self.hydro_cost[hu.zone_idx] = hu.dispatch_cost_per_mwh;
                    }
                }
                for (i, su) in system.storage_units.iter().enumerate() {
                    let dcap = su.max_discharge_mw(self.storage_soc[i]);
                    self.bess_dis_max_mw[su.zone_idx] += dcap;
                    self.bess_ch_max_mw[su.zone_idx] += su.max_charge_mw(self.storage_soc[i]);
                    if dcap > 0.0 && su.discharge_cost_per_mwh < self.bess_dis_cost[su.zone_idx] {
                        self.bess_dis_cost[su.zone_idx] = su.discharge_cost_per_mwh;
                    }
                }
                for c in &mut self.hydro_cost {
                    if !c.is_finite() {
                        *c = 0.0;
                    }
                }
                for c in &mut self.bess_dis_cost {
                    if !c.is_finite() {
                        *c = 0.0;
                    }
                }
            }

            // 4. Solve exact hourly multi-area dispatch.
            let _cost = self.dispatch.solve_hour(
                &self.gen_mw,
                &self.load_mw,
                &self.voll_per_mwh,
                &self.hydro_dis_max_mw,
                &self.hydro_cost,
                &self.bess_dis_max_mw,
                &self.bess_dis_cost,
                &self.bess_ch_max_mw,
                &system.lines,
            )?;

            // 5. Update storage & hydro chronological SoC proportionally within each zone.
            if self.has_storage_or_hydro {
                for (i, su) in system.storage_units.iter().enumerate() {
                    let z = su.zone_idx;
                    let z_dis_cap = self.bess_dis_max_mw[z];
                    let dis = if z_dis_cap > 1e-12 && self.dispatch.battery_discharged_mw[z] > 0.0 {
                        self.dispatch.battery_discharged_mw[z]
                            * (su.max_discharge_mw(self.storage_soc[i]) / z_dis_cap)
                    } else {
                        0.0
                    };
                    let z_ch_cap = self.bess_ch_max_mw[z];
                    let ch = if z_ch_cap > 1e-12 && self.dispatch.battery_charged_mw[z] > 0.0 {
                        self.dispatch.battery_charged_mw[z]
                            * (su.max_charge_mw(self.storage_soc[i]) / z_ch_cap)
                    } else {
                        0.0
                    };
                    self.storage_soc[i] = su.step_soc(self.storage_soc[i], ch, dis);
                    if self.storage_soc[i] < self.min_storage_soc[i] {
                        self.min_storage_soc[i] = self.storage_soc[i];
                    }
                }
                for (i, hu) in system.hydro_units.iter().enumerate() {
                    let z = hu.zone_idx;
                    let z_h_cap = self.hydro_dis_max_mw[z];
                    let (_, disc_i, _) = hu.hourly_limits(self.hydro_soc[i], h, 1.0);
                    let disc_used = if z_h_cap > 1e-12 && self.dispatch.hydro_dispatched_mw[z] > 0.0
                    {
                        self.dispatch.hydro_dispatched_mw[z] * (disc_i / z_h_cap)
                    } else {
                        0.0
                    };
                    let total_gen = self.hydro_mand_mw[i] + disc_used;
                    let (next_soc, _spill) =
                        hu.step_reservoir(self.hydro_post_inflow[i], total_gen);
                    self.hydro_soc[i] = next_soc;
                    if next_soc < self.min_hydro_soc[i] {
                        self.min_hydro_soc[i] = next_soc;
                    }
                }
            }

            // 6. Accumulate adequacy metrics (LOLE, LOLH, EUE, Curtailment).
            let mut hour_unserved = 0.0;
            let mut hour_net_load = 0.0;
            for z in 0..n_zones {
                let u = self.dispatch.unserved_mw[z];
                let ren = if let Some(wy) = wy_opt {
                    wy.renewable_mw[z][h]
                } else {
                    system.zones[z].renewable_mw[h]
                };
                hour_unserved += u;
                hour_net_load +=
                    (self.load_mw[z] - ren - system.zones[z].firm_capacity_mw).max(0.0);
                curtailed_mwh += self.dispatch.curtailed_mw[z];
                self.zone_eue[z] += u;
                if u > lol_eps {
                    self.zone_lolh[z] += 1.0;
                }
            }

            eue_mwh += hour_unserved;
            max_shortfall_mw = max_shortfall_mw.max(hour_unserved);
            if hour_unserved > lol_eps {
                lolh_hours += 1.0;
                day_has_lol = true;
            }

            if hour_net_load > day_peak_load {
                day_peak_load = hour_net_load;
                day_peak_unserved = hour_unserved;
            }

            if (h + 1) % 24 == 0 || h + 1 == hours {
                if day_has_lol {
                    lole_any_days += 1.0;
                }
                if day_peak_unserved > lol_eps {
                    lole_peak_days += 1.0;
                }
                day_has_lol = false;
                day_peak_load = -1.0;
                day_peak_unserved = 0.0;
            }
        }

        Ok(YearSummary {
            demand_mwh,
            lole_any_days,
            lole_peak_days,
            lolh_hours,
            eue_mwh,
            curtailed_mwh,
            max_shortfall_mw,
            cluster_outage_hours,
            zone_eue: self.zone_eue.clone(),
            zone_lolh: self.zone_lolh.clone(),
            min_storage_soc: self.min_storage_soc.clone(),
            min_hydro_soc: self.min_hydro_soc.clone(),
        })
    }
}
