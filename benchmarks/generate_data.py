#!/usr/bin/env python3
"""Deterministic scenario & dispatch test data generator for resadeq-cuda benchmarks and parity checks."""

import json
import math
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent


def build_rts79_load(peak_mw: float = 2850.0) -> list[float]:
    load: list[float] = []
    for h in range(8760):
        day = h // 24
        hod = h % 24
        dow = day % 7
        week = min(day // 7, 51)
        if 46 <= week <= 51 or week <= 5:
            seasonal = 0.94 + 0.06 * abs(math.cos((week - 50.0) / 6.0))
        elif 21 <= week <= 33:
            seasonal = 0.84 + 0.11 * math.exp(-(((week - 27.0) / 4.5) ** 2))
        else:
            seasonal = 0.70 + 0.10 * math.cos(week * math.tau / 52.0)
        day_factor = (
            1.0 - 0.015 * abs(dow - 2.0) if dow < 5 else (0.81 if dow == 5 else 0.77)
        )
        diurnal = min(
            1.0,
            0.64
            + 0.21 * math.exp(-(((hod - 10.5) / 3.8) ** 2))
            + 0.36 * math.exp(-(((hod - 18.5) / 2.9) ** 2)),
        )
        load.append(min(peak_mw, peak_mw * seasonal * day_factor * diurnal))
    max_v = max(load)
    scale = peak_mw / max_v
    return [v * scale for v in load]


def generate_copt_workload() -> dict:
    # 12-unit heterogeneous thermal system (mix of 2-state and 3-state derated units)
    # calibrated so LOLH ~ 15-30 hrs/yr and EUE is non-trivial for tight MC convergence.
    units = []
    for i in range(4):
        units.append(
            {
                "id": f"BASE_200_{i}",
                "zone_idx": 0,
                "capacity_mw": 200.0,
                "model": "two_state",
                "eford": 0.08,
                "mttr_h": 24.0,
            }
        )
    for i in range(4):
        units.append(
            {
                "id": f"MID_100_{i}",
                "zone_idx": 0,
                "capacity_mw": 100.0,
                "model": "three_state",
                "eford_full_out": 0.05,
                "eford_derated": 0.10,
                "derated_availability": 0.60,
                "mttr_full_h": 20.0,
                "mttr_derated_h": 10.0,
            }
        )
    for i in range(4):
        units.append(
            {
                "id": f"PEAK_50_{i}",
                "zone_idx": 0,
                "capacity_mw": 50.0,
                "model": "two_state",
                "eford": 0.10,
                "mttr_h": 12.0,
            }
        )
    # Total installed = 1400 MW. Load varies 850..1200 MW.
    load_mw = [
        920.0 + 240.0 * max(0.0, math.sin((h % 24 - 7.0) * math.pi / 14.0))
        for h in range(8760)
    ]
    return {
        "hours_per_year": 8760,
        "zones": [
            {
                "id": "SINGLE_BUS",
                "voll_per_mwh": 10000.0,
                "firm_capacity_mw": 0.0,
                "load_mw": load_mw,
                "renewable_mw": [0.0] * 8760,
            }
        ],
        "thermal_units": units,
        "simulation": {
            "n_years": 25000,
            "seed": 20261231,
            "n_threads": 0,
            "lole_definition": "peak",
        },
    }


def generate_dispatch_cases() -> dict:
    cases = [
        # Case 0: 3-zone lossless tie-line bottleneck + asymmetric VOLL
        {
            "gen_mw": [220.0, 60.0, 30.0],
            "load_mw": [80.0, 120.0, 150.0],
            "voll_per_mwh": [5000.0, 9000.0, 18000.0],
            "hydro_dis_max_mw": [0.0, 15.0, 20.0],
            "hydro_cost": [0.0005, 0.0005, 0.0005],
            "bess_dis_max_mw": [0.0, 10.0, 15.0],
            "bess_dis_cost": [0.002, 0.002, 0.002],
            "bess_ch_max_mw": [25.0, 0.0, 0.0],
            "lines": [
                {"from_zone": 0, "to_zone": 1, "atc_mw": 100.0, "wheeling_cost_per_mwh": 2.0, "loss_rate": 0.0},
                {"from_zone": 1, "to_zone": 2, "atc_mw": 85.0, "wheeling_cost_per_mwh": 3.0, "loss_rate": 0.0},
                {"from_zone": 0, "to_zone": 2, "atc_mw": 25.0, "wheeling_cost_per_mwh": 4.5, "loss_rate": 0.0},
            ],
        },
        # Case 1: 4-zone mesh with cross-zone surplus battery charging + deficit serving
        {
            "gen_mw": [300.0, 110.0, 90.0, 40.0],
            "load_mw": [120.0, 150.0, 60.0, 130.0],
            "voll_per_mwh": [10000.0, 12000.0, 8000.0, 15000.0],
            "hydro_dis_max_mw": [0.0, 0.0, 0.0, 25.0],
            "hydro_cost": [0.0005, 0.0005, 0.0005, 0.0005],
            "bess_dis_max_mw": [0.0, 10.0, 0.0, 15.0],
            "bess_dis_cost": [0.002, 0.002, 0.002, 0.002],
            "bess_ch_max_mw": [30.0, 0.0, 45.0, 0.0],
            "lines": [
                {"from_zone": 0, "to_zone": 1, "atc_mw": 60.0, "wheeling_cost_per_mwh": 1.5, "loss_rate": 0.0},
                {"from_zone": 0, "to_zone": 2, "atc_mw": 70.0, "wheeling_cost_per_mwh": 1.0, "loss_rate": 0.0},
                {"from_zone": 2, "to_zone": 3, "atc_mw": 55.0, "wheeling_cost_per_mwh": 2.5, "loss_rate": 0.0},
                {"from_zone": 1, "to_zone": 3, "atc_mw": 40.0, "wheeling_cost_per_mwh": 2.2, "loss_rate": 0.0},
            ],
        },
        # Case 2: Lossy transmission network (5%-8% line losses)
        {
            "gen_mw": [260.0, 70.0, 35.0],
            "load_mw": [90.0, 110.0, 140.0],
            "voll_per_mwh": [8000.0, 11000.0, 16000.0],
            "hydro_dis_max_mw": [0.0, 10.0, 10.0],
            "hydro_cost": [0.0005, 0.0005, 0.0005],
            "bess_dis_max_mw": [0.0, 10.0, 20.0],
            "bess_dis_cost": [0.002, 0.002, 0.002],
            "bess_ch_max_mw": [20.0, 0.0, 0.0],
            "lines": [
                {"from_zone": 0, "to_zone": 1, "atc_mw": 110.0, "wheeling_cost_per_mwh": 3.0, "loss_rate": 0.05},
                {"from_zone": 1, "to_zone": 2, "atc_mw": 75.0, "wheeling_cost_per_mwh": 2.5, "loss_rate": 0.06},
                {"from_zone": 0, "to_zone": 2, "atc_mw": 40.0, "wheeling_cost_per_mwh": 4.0, "loss_rate": 0.08},
            ],
        },
        # Case 3: Pure surplus curtailment + storage charging over congested tie-lines
        {
            "gen_mw": [400.0, 200.0, 50.0],
            "load_mw": [120.0, 100.0, 40.0],
            "voll_per_mwh": [10000.0, 10000.0, 10000.0],
            "hydro_dis_max_mw": [0.0, 0.0, 0.0],
            "hydro_cost": [0.0005, 0.0005, 0.0005],
            "bess_dis_max_mw": [0.0, 0.0, 0.0],
            "bess_dis_cost": [0.002, 0.002, 0.002],
            "bess_ch_max_mw": [80.0, 60.0, 120.0],
            "lines": [
                {"from_zone": 0, "to_zone": 2, "atc_mw": 45.0, "wheeling_cost_per_mwh": 1.2, "loss_rate": 0.0},
                {"from_zone": 1, "to_zone": 2, "atc_mw": 50.0, "wheeling_cost_per_mwh": 0.8, "loss_rate": 0.0},
            ],
        },
        # Case 4: High-wheeling vs lower-VOLL tradeoff (never wheel if wheeling > VOLL)
        {
            "gen_mw": [200.0, 20.0],
            "load_mw": [50.0, 100.0],
            "voll_per_mwh": [10000.0, 50.0],
            "hydro_dis_max_mw": [0.0, 0.0],
            "hydro_cost": [0.0005, 0.0005],
            "bess_dis_max_mw": [0.0, 0.0],
            "bess_dis_cost": [0.002, 0.002],
            "bess_ch_max_mw": [0.0, 0.0],
            "lines": [
                {"from_zone": 0, "to_zone": 1, "atc_mw": 100.0, "wheeling_cost_per_mwh": 80.0, "loss_rate": 0.0},
            ],
        },
        # Case 5: Negative gen_mw (from negative firm_capacity_mw during ELCC calibration) in lossy network
        {
            "gen_mw": [180.0, -40.0],
            "load_mw": [60.0, 50.0],
            "voll_per_mwh": [10000.0, 12000.0],
            "hydro_dis_max_mw": [0.0, 10.0],
            "hydro_cost": [0.0005, 0.0005],
            "bess_dis_max_mw": [0.0, 15.0],
            "bess_dis_cost": [0.0, 0.0],
            "bess_ch_max_mw": [20.0, 15.0],
            "lines": [
                {"from_zone": 0, "to_zone": 1, "atc_mw": 80.0, "wheeling_cost_per_mwh": 1.0, "loss_rate": 0.05},
            ],
        },
        # Case 6: Zero-cost BESS + zero wheeling cost (anti-simultaneous charge/discharge)
        {
            "gen_mw": [120.0, 40.0],
            "load_mw": [80.0, 100.0],
            "voll_per_mwh": [10000.0, 10000.0],
            "hydro_dis_max_mw": [0.0, 0.0],
            "hydro_cost": [0.0, 0.0],
            "bess_dis_max_mw": [50.0, 30.0],
            "bess_dis_cost": [0.0, 0.0],
            "bess_ch_max_mw": [50.0, 30.0],
            "lines": [
                {"from_zone": 0, "to_zone": 1, "atc_mw": 50.0, "wheeling_cost_per_mwh": 0.0, "loss_rate": 0.0},
            ],
        },
    ]
    return {"cases": cases}


def main() -> None:
    (BENCH_DIR / "workload_copt.json").write_text(
        json.dumps(generate_copt_workload(), indent=2) + "\n", encoding="utf-8"
    )
    (BENCH_DIR / "workload_dispatch.json").write_text(
        json.dumps(generate_dispatch_cases(), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
