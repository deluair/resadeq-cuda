use resadeq_core::{
    compute_average_elcc, compute_marginal_elcc, dunkelflaute_multizone_preset,
    dunkelflaute_renewable_profile, evaluate_exact_copt, ieee_rts79_single_node,
    parse_scenario_json, run_sequential_mc, AdequacySystem, DispatchScratch, ElccConfig,
    ElccResource, ElccTarget, FailureCluster, HydroUnit, LoleDefinition, SimulationConfig,
    StorageUnit, ThermalOutageModel, ThermalUnit, TransmissionLine, WeatherYearSample, Zone,
};

fn build_binomial_test_system(
    n_units: usize,
    unit_mw: f64,
    eford: f64,
    load_mw_const: f64,
) -> AdequacySystem {
    let mut thermal_units = Vec::with_capacity(n_units);
    for i in 0..n_units {
        thermal_units.push(ThermalUnit {
            id: format!("U_{i}"),
            zone_idx: 0,
            capacity_mw: unit_mw,
            outage_model: ThermalOutageModel::two_state_eford(eford, 12.0).unwrap(),
        });
    }
    AdequacySystem {
        hours_per_year: 8760,
        zones: vec![Zone {
            id: "Z0".to_string(),
            voll_per_mwh: 10_000.0,
            firm_capacity_mw: 0.0,
            load_mw: vec![load_mw_const; 8760],
            renewable_mw: vec![0.0; 8760],
            temperature_c: None,
        }],
        thermal_units,
        failure_clusters: Vec::new(),
        storage_units: Vec::new(),
        hydro_units: Vec::new(),
        lines: Vec::new(),
        weather_years: Vec::new(),
    }
}

#[test]
fn binomial_copt_and_mc_match_analytical() {
    // 10 identical 100 MW units, EFORd = 0.10, constant load = 850 MW.
    // Outage occurs iff >= 2 units are on outage (available <= 800 MW < 850 MW).
    // P(X >= 2) = 1 - (0.9^10 + 10 * 0.1 * 0.9^9) = 1 - (0.3486784401 + 0.387420489) = 0.2639010709
    let sys = build_binomial_test_system(10, 100.0, 0.10, 850.0);
    let copt = evaluate_exact_copt(&sys, 1.0).unwrap();

    let p_lol_exact = 1.0 - (0.9_f64.powi(10) + 10.0 * 0.1 * 0.9_f64.powi(9));
    let expected_lolh = 8760.0 * p_lol_exact;

    // Exact binomial EUE per hour: sum_{k=2}^{10} C(10,k) 0.1^k 0.9^(10-k) * (850 - 100*(10-k))
    let mut e_short_1h = 0.0;
    let mut binom = 1.0;
    for k in 0..=10_i32 {
        if k > 0 {
            binom = binom * ((11 - k) as f64) / (k as f64);
        }
        let pk = binom * 0.1_f64.powi(k) * 0.9_f64.powi(10 - k);
        let avail = 100.0 * ((10 - k) as f64);
        if avail < 850.0 {
            e_short_1h += pk * (850.0 - avail);
        }
    }
    let expected_eue = 8760.0 * e_short_1h;

    assert!(
        (copt.lolh_hours_per_yr - expected_lolh).abs() < 1e-8,
        "COPT LOLH {} != exact {}",
        copt.lolh_hours_per_yr,
        expected_lolh
    );
    assert!(
        (copt.eue_mwh_per_yr - expected_eue).abs() < 1e-6,
        "COPT EUE {} != exact {}",
        copt.eue_mwh_per_yr,
        expected_eue
    );

    let cfg = SimulationConfig {
        n_years: 4000,
        seed: 42,
        n_threads: 4,
        ..SimulationConfig::default()
    };
    let mc = run_sequential_mc(&sys, &cfg).unwrap();
    let rel_lolh = (mc.lolh_hours_per_yr - expected_lolh).abs() / expected_lolh;
    let rel_eue = (mc.eue_mwh_per_yr - expected_eue).abs() / expected_eue;
    assert!(rel_lolh < 0.015, "MC LOLH rel diff {rel_lolh}");
    assert!(rel_eue < 0.02, "MC EUE rel diff {rel_eue}");
}

#[test]
fn rts79_copt_and_thread_invariance() {
    let sys = ieee_rts79_single_node().unwrap();
    let copt = evaluate_exact_copt(&sys, 1.0).unwrap();

    let cfg_1t = SimulationConfig {
        n_years: 2000,
        seed: 12345,
        n_threads: 1,
        lole_definition: LoleDefinition::DailyPeakHour,
        ..SimulationConfig::default()
    };
    let cfg_4t = SimulationConfig {
        n_threads: 4,
        ..cfg_1t.clone()
    };

    let m1 = run_sequential_mc(&sys, &cfg_1t).unwrap();
    let m4 = run_sequential_mc(&sys, &cfg_4t).unwrap();

    // Thread-count invariance: bit-identical under CRN counter-based RNG.
    assert_eq!(m1.lole_days_per_yr.to_bits(), m4.lole_days_per_yr.to_bits());
    assert_eq!(
        m1.lolh_hours_per_yr.to_bits(),
        m4.lolh_hours_per_yr.to_bits()
    );
    assert_eq!(m1.eue_mwh_per_yr.to_bits(), m4.eue_mwh_per_yr.to_bits());

    // COPT match within Monte Carlo tolerance.
    assert!(
        (m4.lole_daily_peak_hour - copt.lole_daily_peak_days_per_yr).abs()
            <= 4.0 * m4.lole_se + 0.05,
        "MC peak LOLE {} vs COPT {}",
        m4.lole_daily_peak_hour,
        copt.lole_daily_peak_days_per_yr
    );
    assert!(
        (m4.lolh_hours_per_yr - copt.lolh_hours_per_yr).abs() <= 4.0 * m4.lolh_se + 0.5,
        "MC LOLH {} vs COPT {}",
        m4.lolh_hours_per_yr,
        copt.lolh_hours_per_yr
    );
}

#[test]
fn three_state_derated_markov_copt_parity() {
    let u = ThermalUnit {
        id: "DERATED_100".to_string(),
        zone_idx: 0,
        capacity_mw: 100.0,
        outage_model: ThermalOutageModel::three_state_derated(0.05, 0.10, 0.60, 20.0, 10.0)
            .unwrap(),
    };
    let expected_unavail = 0.05 * 1.0 + 0.10 * 0.40;
    assert!((u.outage_model.stationary_unavailability() - expected_unavail).abs() < 1e-10);

    let sys = AdequacySystem {
        hours_per_year: 8760,
        zones: vec![Zone {
            id: "Z0".to_string(),
            voll_per_mwh: 10_000.0,
            firm_capacity_mw: 0.0,
            load_mw: vec![80.0; 8760], // shortfall when capacity <= 60 (derated or full out)
            renewable_mw: vec![0.0; 8760],
            temperature_c: None,
        }],
        thermal_units: vec![u],
        failure_clusters: Vec::new(),
        storage_units: Vec::new(),
        hydro_units: Vec::new(),
        lines: Vec::new(),
        weather_years: Vec::new(),
    };
    let copt = evaluate_exact_copt(&sys, 1.0).unwrap();
    // P(avail < 80) = 0.05 + 0.10 = 0.15 -> LOLH = 8760 * 0.15 = 1314.0
    assert!((copt.lolh_hours_per_yr - 1314.0).abs() < 1e-6);

    let cfg = SimulationConfig {
        n_years: 2000,
        seed: 77,
        n_threads: 4,
        ..SimulationConfig::default()
    };
    let mc = run_sequential_mc(&sys, &cfg).unwrap();
    assert!((mc.lolh_hours_per_yr - 1314.0).abs() / 1314.0 < 0.02);
}

#[test]
fn dunkelflaute_cold_snap_cluster_and_storage_bounds() {
    let sys_with_cluster = dunkelflaute_multizone_preset().unwrap();
    let mut sys_no_cluster = sys_with_cluster.clone();
    sys_no_cluster.failure_clusters.clear();

    let cfg = SimulationConfig {
        n_years: 200,
        seed: 99,
        n_threads: 4,
        ..SimulationConfig::default()
    };
    let m_with = run_sequential_mc(&sys_with_cluster, &cfg).unwrap();
    let m_without = run_sequential_mc(&sys_no_cluster, &cfg).unwrap();

    assert!(m_with.cluster_outage_hours_per_yr > 0.0);
    assert_eq!(m_without.cluster_outage_hours_per_yr, 0.0);
    assert!(
        m_with.eue_mwh_per_yr >= m_without.eue_mwh_per_yr,
        "cold-snap correlated cluster should increase/not reduce EUE: {} vs {}",
        m_with.eue_mwh_per_yr,
        m_without.eue_mwh_per_yr
    );
    for (i, su) in sys_with_cluster.storage_units.iter().enumerate() {
        assert!(m_with.min_storage_soc_mwh[i] >= su.energy_min_mwh - 1e-9);
        assert!(m_with.min_storage_soc_mwh[i] <= su.energy_max_mwh + 1e-9);
    }
    for (i, hu) in sys_with_cluster.hydro_units.iter().enumerate() {
        assert!(m_with.min_hydro_soc_mwh[i] >= hu.energy_min_mwh - 1e-9);
        assert!(m_with.min_hydro_soc_mwh[i] <= hu.energy_max_mwh + 1e-9);
    }
}

#[test]
fn storage_soc_conservation_across_dunkelflaute() {
    // Deterministic 48-hour cycle: 24h surplus followed by 24h deficit, verifying exact SoC bounds & efficiency.
    let mut load = vec![100.0; 48];
    let mut ren = vec![150.0; 48];
    for h in 24..48 {
        ren[h] = 0.0;
        load[h] = 150.0;
    }
    let bess = StorageUnit {
        id: "B".to_string(),
        zone_idx: 0,
        charge_power_mw: 50.0,
        discharge_power_mw: 50.0,
        energy_max_mwh: 800.0,
        energy_min_mwh: 100.0,
        initial_energy_mwh: 100.0,
        charge_eff: 0.90,
        discharge_eff: 0.90,
        self_discharge_per_h: 0.0,
        discharge_cost_per_mwh: 0.001,
    };
    let sys = AdequacySystem {
        hours_per_year: 48,
        zones: vec![Zone {
            id: "Z0".to_string(),
            voll_per_mwh: 10_000.0,
            firm_capacity_mw: 100.0,
            load_mw: load,
            renewable_mw: ren,
            temperature_c: None,
        }],
        thermal_units: Vec::new(),
        failure_clusters: Vec::new(),
        storage_units: vec![bess],
        hydro_units: Vec::new(),
        lines: Vec::new(),
        weather_years: Vec::new(),
    };
    // Note: firm=100, load[0..24]=100 + ren=150 => 150 surplus per hour, capped at charge_power_mw=50.
    // 24h * 50 * 0.90 = 1080 MWh stored, capped at 800 MWh (700 MWh usable above E_min=100).
    // Deficit hours 24..48: load=150, firm=100 => 50 MW deficit per hour = 1200 MWh needed.
    // Max energy deliverable from 700 MWh stored = 700 * 0.90 = 630 MWh!
    // Therefore exact EUE = 1200 - 630 = 570 MWh!
    let cfg = SimulationConfig {
        n_years: 10,
        seed: 1,
        n_threads: 1,
        ..SimulationConfig::default()
    };
    let m = run_sequential_mc(&sys, &cfg).unwrap();
    assert!(
        (m.eue_mwh_per_yr - 570.0).abs() < 1e-6,
        "expected exact 570 MWh EUE, got {}",
        m.eue_mwh_per_yr
    );
    assert!((m.min_storage_soc_mwh[0] - 100.0).abs() < 1e-6);
}

#[test]
fn multi_zone_lossy_and_lossless_dispatch_optimality() {
    let lines = vec![
        TransmissionLine {
            id: "0->1".to_string(),
            from_zone: 0,
            to_zone: 1,
            atc_mw: 100.0,
            wheeling_cost_per_mwh: 2.0,
            loss_rate: 0.0,
        },
        TransmissionLine {
            id: "1->2".to_string(),
            from_zone: 1,
            to_zone: 2,
            atc_mw: 80.0,
            wheeling_cost_per_mwh: 3.0,
            loss_rate: 0.0,
        },
    ];
    let mut sc = DispatchScratch::new(3, &lines);
    let gen = [200.0, 50.0, 20.0];
    let load = [50.0, 100.0, 120.0];
    let voll = [5_000.0, 10_000.0, 20_000.0];
    let zeros = [0.0; 3];
    let costs = [0.001; 3];
    sc.solve_hour(
        &gen, &load, &voll, &zeros, &costs, &zeros, &costs, &zeros, &lines,
    )
    .unwrap();
    // Zone 0 has 150 surplus, exports 100 to Zone 1 (line 0->1 full).
    // Zone 1 has 50+100=150 supply vs 100 load + high-VOLL Zone 2 deficit (100 MW):
    // Exports 50 or 80 to Zone 2? Since VOLL_2 = 20k > VOLL_1 = 10k, Zone 1 exports up to 80 MW to Zone 2!
    // Wait: Zone 1 gets 100 from Zone 0 + 50 own = 150. Exporting 80 to Zone 2 leaves 70 for Zone 1 (unserved=30),
    // giving Zone 2 20+80=100 (unserved=20). Total cost = 30*10k + 20*20k + 100*2 + 80*3 = 700,440!
    // Whereas keeping 100 in Zone 1 (exporting only 50 to Zone 2) costs 50*20k = 1,000,000.
    assert!((sc.line_flows_mw[0] - 100.0).abs() < 1e-9);
    assert!((sc.line_flows_mw[1] - 80.0).abs() < 1e-9);
    assert!((sc.unserved_mw[1] - 30.0).abs() < 1e-9);
    assert!((sc.unserved_mw[2] - 20.0).abs() < 1e-9);

    // Lossy network check (10% loss on 0->1).
    let lossy_lines = vec![TransmissionLine {
        id: "0->1".to_string(),
        from_zone: 0,
        to_zone: 1,
        atc_mw: 100.0,
        wheeling_cost_per_mwh: 5.0,
        loss_rate: 0.10,
    }];
    let mut sc_lossy = DispatchScratch::new(2, &lossy_lines);
    sc_lossy
        .solve_hour(
            &[200.0, 0.0],
            &[50.0, 120.0],
            &[10_000.0, 10_000.0],
            &[0.0; 2],
            &[0.001; 2],
            &[0.0; 2],
            &[0.001; 2],
            &[0.0; 2],
            &lossy_lines,
        )
        .unwrap();
    // 100 MW sent * (1 - 0.10) = 90 MW delivered -> unserved[1] = 30 MW.
    assert!((sc_lossy.line_flows_mw[0] - 100.0).abs() < 1e-9);
    assert!((sc_lossy.unserved_mw[1] - 30.0).abs() < 1e-9);
}

#[test]
fn elcc_marginal_and_average_convergence() {
    let sys = ieee_rts79_single_node().unwrap();
    let sim_cfg = SimulationConfig {
        n_years: 400,
        seed: 2026,
        n_threads: 4,
        ..SimulationConfig::default()
    };
    let elcc_cfg = ElccConfig {
        target: ElccTarget::LoleDaysPerYr(0.1),
        firm_zone_idx: 0,
        calibrate_base_to_target: true,
        tol_mw: 0.5,
        tol_metric: 1e-4,
        max_iters: 30,
    };

    let wind_profile = dunkelflaute_renewable_profile(200.0);
    let wind = ElccResource::RenewableProfile {
        zone_idx: 0,
        nameplate_mw: 200.0,
        hourly_mw: wind_profile,
    };
    let marg = compute_marginal_elcc(&sys, &sim_cfg, &elcc_cfg, &wind, 100.0).unwrap();
    assert!(marg.elcc_fraction > 0.05 && marg.elcc_fraction < 0.90);
    assert!(marg.elcc_mw > 0.0 && marg.elcc_mw <= 100.0);

    let bess = ElccResource::BatteryStorage {
        unit: StorageUnit {
            id: "BESS_4H".to_string(),
            zone_idx: 0,
            charge_power_mw: 200.0,
            discharge_power_mw: 200.0,
            energy_max_mwh: 800.0,
            energy_min_mwh: 0.0,
            initial_energy_mwh: 640.0,
            charge_eff: 0.92,
            discharge_eff: 0.92,
            self_discharge_per_h: 0.0,
            discharge_cost_per_mwh: 0.002,
        },
    };
    let avg = compute_average_elcc(&sys, &sim_cfg, &elcc_cfg, &bess).unwrap();
    assert!(avg.elcc_fraction > 0.50 && avg.elcc_fraction <= 1.0);
    assert!((avg.matched_metric - avg.base_metric).abs() < 0.05);
}

#[test]
fn invalid_inputs_return_error_without_panic() {
    assert!(ThermalOutageModel::two_state_eford(1.2, 24.0).is_err());
    assert!(ThermalOutageModel::two_state_mttf_mttr(0.0, 24.0).is_err());
    let bad_hydro = HydroUnit {
        id: "BAD".to_string(),
        zone_idx: 0,
        max_power_mw: 100.0,
        min_release_mw: 150.0,
        energy_max_mwh: 1000.0,
        energy_min_mwh: 0.0,
        initial_energy_mwh: 500.0,
        turbine_eff: 0.9,
        inflow_mwh: vec![10.0; 8760],
        dispatch_cost_per_mwh: 0.001,
    };
    assert!(bad_hydro.validate(1, 8760).is_err());

    // NaN / negative weather_years validation
    let mut bad_wy = build_binomial_test_system(1, 100.0, 0.05, 50.0);
    bad_wy.hours_per_year = 4;
    bad_wy.zones[0].load_mw = vec![50.0; 4];
    bad_wy.zones[0].renewable_mw = vec![0.0; 4];
    bad_wy.weather_years = vec![WeatherYearSample {
        load_mw: vec![vec![10.0, f64::NAN, 10.0, 10.0]],
        renewable_mw: vec![vec![0.0; 4]],
        temperature_c: Some(vec![vec![10.0, 10.0, f64::INFINITY, 10.0]]),
    }];
    assert!(bad_wy.validate().is_err());

    // Malformed JSON inputs
    assert!(parse_scenario_json("not json").is_err());
    assert!(parse_scenario_json("{\"zones\": []}").is_err());
    assert!(parse_scenario_json("{\"zones\": [{\"load_mw\": [1.0, -5.0]}]}").is_err());
}

#[test]
fn negative_firm_capacity_consistency_across_single_lossless_and_lossy() {
    let mut sc1 = DispatchScratch::new(1, &[]);
    let cost1 = sc1
        .solve_hour(
            &[-50.0],
            &[100.0],
            &[10_000.0],
            &[0.0],
            &[0.0],
            &[0.0],
            &[0.0],
            &[0.0],
            &[],
        )
        .unwrap();
    assert!((sc1.unserved_mw[0] - 150.0).abs() < 1e-10);
    assert!((cost1 - 1_500_000.0).abs() < 1e-6);

    let lines_ll = vec![TransmissionLine {
        id: "0->1".to_string(),
        from_zone: 0,
        to_zone: 1,
        atc_mw: 80.0,
        wheeling_cost_per_mwh: 2.0,
        loss_rate: 0.0,
    }];
    let mut sc_ll = DispatchScratch::new(2, &lines_ll);
    let cost_ll = sc_ll
        .solve_hour(
            &[180.0, -40.0],
            &[60.0, 50.0],
            &[10_000.0, 12_000.0],
            &[0.0; 2],
            &[0.0; 2],
            &[0.0; 2],
            &[0.0; 2],
            &[0.0; 2],
            &lines_ll,
        )
        .unwrap();
    assert!((sc_ll.line_flows_mw[0] - 80.0).abs() < 1e-9);
    assert!((sc_ll.unserved_mw[1] - 10.0).abs() < 1e-9);
    assert!((cost_ll - (10.0 * 12_000.0 + 80.0 * 2.0)).abs() < 1e-6);

    let lines_lossy = vec![TransmissionLine {
        id: "0->1".to_string(),
        from_zone: 0,
        to_zone: 1,
        atc_mw: 80.0,
        wheeling_cost_per_mwh: 2.0,
        loss_rate: 0.05,
    }];
    let mut sc_ls = DispatchScratch::new(2, &lines_lossy);
    let cost_ls = sc_ls
        .solve_hour(
            &[180.0, -40.0],
            &[60.0, 50.0],
            &[10_000.0, 12_000.0],
            &[0.0; 2],
            &[0.0; 2],
            &[0.0; 2],
            &[0.0; 2],
            &[0.0; 2],
            &lines_lossy,
        )
        .unwrap();
    assert!((sc_ls.line_flows_mw[0] - 80.0).abs() < 1e-9);
    assert!((sc_ls.unserved_mw[1] - 14.0).abs() < 1e-9);
    assert!((cost_ls - (14.0 * 12_000.0 + 80.0 * 2.0)).abs() < 1e-6);
}

#[test]
fn merit_order_respects_actual_hydro_bess_and_wheeling_costs() {
    let sys = AdequacySystem {
        hours_per_year: 24,
        zones: vec![
            Zone {
                id: "Z0".to_string(),
                voll_per_mwh: 10_000.0,
                firm_capacity_mw: 100.0,
                load_mw: vec![20.0; 24],
                renewable_mw: vec![0.0; 24],
                temperature_c: None,
            },
            Zone {
                id: "Z1".to_string(),
                voll_per_mwh: 10_000.0,
                firm_capacity_mw: 0.0,
                load_mw: vec![90.0; 24],
                renewable_mw: vec![0.0; 24],
                temperature_c: None,
            },
        ],
        thermal_units: Vec::new(),
        failure_clusters: Vec::new(),
        storage_units: vec![StorageUnit {
            id: "BESS".to_string(),
            zone_idx: 1,
            charge_power_mw: 50.0,
            discharge_power_mw: 50.0,
            energy_max_mwh: 500.0,
            energy_min_mwh: 0.0,
            initial_energy_mwh: 500.0,
            charge_eff: 1.0,
            discharge_eff: 1.0,
            self_discharge_per_h: 0.0,
            discharge_cost_per_mwh: 2.0,
        }],
        hydro_units: vec![HydroUnit {
            id: "HYDRO".to_string(),
            zone_idx: 1,
            max_power_mw: 50.0,
            min_release_mw: 0.0,
            energy_max_mwh: 500.0,
            energy_min_mwh: 0.0,
            initial_energy_mwh: 500.0,
            turbine_eff: 1.0,
            inflow_mwh: vec![0.0; 24],
            dispatch_cost_per_mwh: 10.0,
        }],
        lines: vec![TransmissionLine {
            id: "0->1".to_string(),
            from_zone: 0,
            to_zone: 1,
            atc_mw: 80.0,
            wheeling_cost_per_mwh: 5.0,
            loss_rate: 0.0,
        }],
        weather_years: Vec::new(),
    };
    let cfg = SimulationConfig {
        n_years: 1,
        seed: 1,
        n_threads: 1,
        ..SimulationConfig::default()
    };
    let m = run_sequential_mc(&sys, &cfg).unwrap();
    // Hours 0..10: BESS (cost 2.0) supplies 50 MW/h + tie-line (cost 5.0) supplies 40 MW/h -> BESS empties at hour 10.
    // Hours 10..24 (14h): tie-line maxes out at 80 MW/h ATC, so Hydro (cost 10.0) supplies remaining 10 MW/h -> 500 - 14*10 = 360 MWh.
    assert!((m.eue_mwh_per_yr).abs() < 1e-9);
    assert!((m.min_storage_soc_mwh[0]).abs() < 1e-9);
    assert!((m.min_hydro_soc_mwh[0] - 360.0).abs() < 1e-9);
}

#[test]
fn zero_cost_bess_prevents_simultaneous_charge_and_discharge() {
    let lines = vec![TransmissionLine {
        id: "0->1".to_string(),
        from_zone: 0,
        to_zone: 1,
        atc_mw: 50.0,
        wheeling_cost_per_mwh: 0.0,
        loss_rate: 0.0,
    }];
    let mut sc = DispatchScratch::new(2, &lines);
    let cost = sc
        .solve_hour(
            &[120.0, 40.0],
            &[80.0, 100.0],
            &[10_000.0, 10_000.0],
            &[0.0; 2],
            &[0.0; 2],
            &[50.0, 30.0],
            &[0.0, 0.0],
            &[50.0, 30.0],
            &lines,
        )
        .unwrap();
    assert!((cost).abs() < 1e-12);
    for z in 0..2 {
        assert!(
            !(sc.battery_charged_mw[z] > 1e-9 && sc.battery_discharged_mw[z] > 1e-9),
            "simultaneous charge/discharge in zone {z}"
        );
    }

    let lossy = vec![TransmissionLine {
        id: "0->1".to_string(),
        from_zone: 0,
        to_zone: 1,
        atc_mw: 50.0,
        wheeling_cost_per_mwh: 1.0,
        loss_rate: 0.05,
    }];
    let mut sc_lossy = DispatchScratch::new(2, &lossy);
    let lossy_cost = sc_lossy
        .solve_hour(
            &[0.0, 0.0],
            &[20.0, 0.0],
            &[10_000.0, 10_000.0],
            &[0.0; 2],
            &[0.0; 2],
            &[30.0, 0.0],
            &[0.0, 0.0],
            &[30.0, 0.0],
            &lossy,
        )
        .unwrap();
    assert!((sc_lossy.battery_discharged_mw[0] - 20.0).abs() < 1e-9);
    assert!((sc_lossy.battery_charged_mw[0]).abs() < 1e-9);
    assert!((lossy_cost).abs() < 1e-12);
}

#[test]
fn edge_cases_zero_load_full_outage_extreme_cold_zero_storage_disconnected_zones() {
    let zero_load_sys = build_binomial_test_system(2, 100.0, 0.05, 0.0);
    let cfg = SimulationConfig {
        n_years: 10,
        seed: 7,
        n_threads: 2,
        ..SimulationConfig::default()
    };
    let m_zero = run_sequential_mc(&zero_load_sys, &cfg).unwrap();
    assert_eq!(m_zero.eue_mwh_per_yr, 0.0);
    assert_eq!(m_zero.neue_ppm, 0.0);
    assert_eq!(m_zero.lole_days_per_yr, 0.0);

    let full_out_sys = AdequacySystem {
        hours_per_year: 48,
        zones: vec![Zone {
            id: "Z0".to_string(),
            voll_per_mwh: 10_000.0,
            firm_capacity_mw: 0.0,
            load_mw: vec![100.0; 48],
            renewable_mw: vec![0.0; 48],
            temperature_c: None,
        }],
        thermal_units: vec![ThermalUnit {
            id: "DEAD".to_string(),
            zone_idx: 0,
            capacity_mw: 100.0,
            outage_model: ThermalOutageModel::two_state_mttf_mttr(1e-9, 1e9).unwrap(),
        }],
        failure_clusters: Vec::new(),
        storage_units: vec![StorageUnit {
            id: "ZERO_BESS".to_string(),
            zone_idx: 0,
            charge_power_mw: 0.0,
            discharge_power_mw: 0.0,
            energy_max_mwh: 0.0,
            energy_min_mwh: 0.0,
            initial_energy_mwh: 0.0,
            charge_eff: 0.9,
            discharge_eff: 0.9,
            self_discharge_per_h: 0.0,
            discharge_cost_per_mwh: 0.0,
        }],
        hydro_units: vec![HydroUnit {
            id: "ZERO_HYDRO".to_string(),
            zone_idx: 0,
            max_power_mw: 0.0,
            min_release_mw: 0.0,
            energy_max_mwh: 0.0,
            energy_min_mwh: 0.0,
            initial_energy_mwh: 0.0,
            turbine_eff: 0.9,
            inflow_mwh: vec![0.0; 48],
            dispatch_cost_per_mwh: 0.0,
        }],
        lines: Vec::new(),
        weather_years: Vec::new(),
    };
    let m_dead = run_sequential_mc(&full_out_sys, &cfg).unwrap();
    assert!((m_dead.eue_mwh_per_yr - 4800.0).abs() < 1e-6);
    assert!((m_dead.lolh_hours_per_yr - 48.0).abs() < 1e-6);
    assert!((m_dead.neue_ppm - 1_000_000.0).abs() < 1e-3);

    let mut cold_sys = build_binomial_test_system(2, 100.0, 0.02, 150.0);
    cold_sys.hours_per_year = 240;
    cold_sys.zones[0].load_mw = vec![150.0; 240];
    cold_sys.zones[0].renewable_mw = vec![0.0; 240];
    cold_sys.zones[0].temperature_c = Some(vec![-40.0; 240]);
    cold_sys.failure_clusters.push(FailureCluster {
        id: "ARCTIC".to_string(),
        zone_idx: 0,
        unit_indices: vec![0, 1],
        cold_threshold_c: -5.0,
        severe_cold_c: -20.0,
        common_mode_onset_prob: 0.5,
        mean_duration_h: 12.0,
        cold_fail_multiplier: 4.0,
        cluster_availability_cap: 0.25,
    });
    let m_cold = run_sequential_mc(&cold_sys, &cfg).unwrap();
    assert!(m_cold.cluster_outage_hours_per_yr > 100.0);
    assert!(m_cold.eue_mwh_per_yr > 0.0);

    let disc_ll = vec![TransmissionLine {
        id: "0->1".to_string(),
        from_zone: 0,
        to_zone: 1,
        atc_mw: 100.0,
        wheeling_cost_per_mwh: 1.0,
        loss_rate: 0.0,
    }];
    let mut sc_d_ll = DispatchScratch::new(3, &disc_ll);
    sc_d_ll
        .solve_hour(
            &[200.0, 0.0, 10.0],
            &[50.0, 50.0, 40.0],
            &[10_000.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &disc_ll,
        )
        .unwrap();
    assert!(sc_d_ll.unserved_mw[1].abs() < 1e-9);
    assert!((sc_d_ll.unserved_mw[2] - 30.0).abs() < 1e-9);

    let disc_ls = vec![TransmissionLine {
        id: "0->1".to_string(),
        from_zone: 0,
        to_zone: 1,
        atc_mw: 100.0,
        wheeling_cost_per_mwh: 1.0,
        loss_rate: 0.1,
    }];
    let mut sc_d_ls = DispatchScratch::new(3, &disc_ls);
    sc_d_ls
        .solve_hour(
            &[200.0, 0.0, 10.0],
            &[50.0, 45.0, 40.0],
            &[10_000.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &[0.0; 3],
            &disc_ls,
        )
        .unwrap();
    assert!(sc_d_ls.unserved_mw[1].abs() < 1e-9);
    assert!((sc_d_ls.unserved_mw[2] - 30.0).abs() < 1e-9);
}
