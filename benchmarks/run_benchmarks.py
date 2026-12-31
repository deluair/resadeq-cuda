#!/usr/bin/env python3
"""Benchmark & numerical parity runner for resadeq-cuda -> benchmarks/results.json."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import scipy
from generate_data import generate_copt_workload, generate_dispatch_cases
from python_ref import simulate

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
BIN = ROOT / "target/release/resadeq"
YEARS = 100000
REPEATS = 9
SEED = 20261231
WORKERS = min(12, os.cpu_count() or 1)
METAL = platform.system() == "Darwin" and platform.machine() == "arm64"
FLAGS = [
    "-O3",
    "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native",
    "-pthread",
]


def solve_dispatch_scipy(case: dict) -> dict:
    """Independent LP reference using scipy.optimize.linprog (HiGHS)."""
    from scipy.optimize import linprog

    gen_raw = case["gen_mw"]
    load_raw = case["load_mw"]
    gen = [max(0.0, g) for g in gen_raw]
    load = [max(0.0, l) + max(0.0, -g) for g, l in zip(gen_raw, load_raw, strict=True)]
    voll = case["voll_per_mwh"]
    h_dis = case["hydro_dis_max_mw"]
    h_cost = case["hydro_cost"]
    b_dis = case["bess_dis_max_mw"]
    b_cost = case["bess_dis_cost"]
    b_ch = case["bess_ch_max_mw"]
    lines = case["lines"]

    z_cnt = len(gen)
    # Variables: [curtail_z, unserved_z, hydro_dis_z, bess_dis_z, bess_ch_z, line_e]
    n_vars = 5 * z_cnt + len(lines)
    c = np.zeros(n_vars, dtype=np.float64)
    bounds: list[tuple[float, float]] = []

    for z in range(z_cnt):
        bounds.append((0.0, gen[z]))  # curtail
        c[z] = 0.0
    for z in range(z_cnt):
        bounds.append((0.0, load[z]))  # unserved
        c[z_cnt + z] = voll[z]
    for z in range(z_cnt):
        bounds.append((0.0, h_dis[z]))  # hydro_dis
        c[2 * z_cnt + z] = max(h_cost[z], 5e-6)
    for z in range(z_cnt):
        bounds.append((0.0, b_dis[z]))  # bess_dis
        # Match small charging tie-breaker hierarchy (discharge > 0 > charge_bonus)
        c[3 * z_cnt + z] = max(b_cost[z], 1e-5)
    for z in range(z_cnt):
        bounds.append((0.0, b_ch[z]))  # bess_ch
        c[4 * z_cnt + z] = -1e-6
    for idx, line in enumerate(lines):
        bounds.append((0.0, line["atc_mw"]))
        c[5 * z_cnt + idx] = line["wheeling_cost_per_mwh"]

    a_eq = np.zeros((z_cnt, n_vars), dtype=np.float64)
    b_eq = np.zeros(z_cnt, dtype=np.float64)
    for z in range(z_cnt):
        a_eq[z, z] = -1.0
        a_eq[z, z_cnt + z] = 1.0
        a_eq[z, 2 * z_cnt + z] = 1.0
        a_eq[z, 3 * z_cnt + z] = 1.0
        a_eq[z, 4 * z_cnt + z] = -1.0
        b_eq[z] = load[z] - gen[z]

    for idx, line in enumerate(lines):
        col = 5 * z_cnt + idx
        a_eq[line["from_zone"], col] = -1.0
        a_eq[line["to_zone"], col] = 1.0 - line["loss_rate"]

    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"scipy linprog failed: {res.message}")
    x = res.x
    # True operational cost (excluding tiny -1e-6 charging tie-breaker)
    true_cost = float(
        np.sum(x[z_cnt : 2 * z_cnt] * np.array(voll))
        + np.sum(x[2 * z_cnt : 3 * z_cnt] * np.array(h_cost))
        + np.sum(x[3 * z_cnt : 4 * z_cnt] * np.array(b_cost))
        + sum(
            x[5 * z_cnt + i] * lines[i]["wheeling_cost_per_mwh"]
            for i in range(len(lines))
        )
    )
    return {
        "objective_cost": true_cost,
        "curtailed_mw": x[:z_cnt].tolist(),
        "unserved_mw": x[z_cnt : 2 * z_cnt].tolist(),
        "hydro_dispatched_mw": x[2 * z_cnt : 3 * z_cnt].tolist(),
        "battery_discharged_mw": x[3 * z_cnt : 4 * z_cnt].tolist(),
        "battery_charged_mw": x[4 * z_cnt : 5 * z_cnt].tolist(),
        "line_flows_mw": x[5 * z_cnt :].tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resadeq-cuda benchmarks and parity checks."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for receipt JSON (defaults to benchmarks/results.json).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run live benchmarks and parity checks without overwriting benchmarks/results.json.",
    )
    return parser.parse_args()


def output(*cmd, **kwargs):
    return subprocess.check_output(cmd, cwd=ROOT, text=True, **kwargs).strip()


def cli(*args):
    return json.loads(output(BIN, *args))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def build():
    subprocess.run(
        ["cargo", "build", "--release", "--workspace"],
        cwd=ROOT,
        env={**os.environ, "RUSTFLAGS": "-C target-cpu=native"},
        check=True,
    )
    subprocess.run(
        [
            "clang",
            *FLAGS,
            "-Wall",
            "-Werror",
            "benchmarks/reference.c",
            "-o",
            "target/release/reference",
        ],
        cwd=ROOT,
        check=True,
    )
    if METAL:
        subprocess.run(
            [
                "clang",
                "-O3",
                "-Wall",
                "-Werror",
                "-fobjc-arc",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "gpu/metal.m",
                "-o",
                "target/release/resadeq-metal",
            ],
            cwd=ROOT,
            check=True,
        )


def diagnostics():
    # Keep generated cases in the build tree. No input files are modified.
    copt_file = ROOT / "target/workload_copt.json"
    dispatch_file = ROOT / "target/workload_dispatch.json"
    copt_file.write_text(json.dumps(generate_copt_workload()))
    cases = generate_dispatch_cases()
    dispatch_file.write_text(json.dumps(cases))
    exact = cli("--mode", "copt", "--input", copt_file)
    mc = cli("--input", copt_file, "--years", "100000", "--lole-def", "peak")
    check = {}
    for metric in ["lolh_hours_per_yr", "eue_mwh_per_yr"]:
        relative = abs(mc[metric] / exact[metric] - 1)
        require(relative <= 1e-3, (metric, relative))
        check[metric] = relative
    dispatch = cli("--mode", "dispatch-check", "--input", dispatch_file)
    err = 0.0
    for case, observed in zip(cases["cases"], dispatch["cases"], strict=True):
        for key, expected in solve_dispatch_scipy(case).items():
            diff = np.abs(np.asarray(expected) - observed[key])
            require(np.all(diff <= 1e-10), (key, diff))
            err = max(err, float(np.max(diff, initial=0.0)))
    elcc = cli("--mode", "elcc", "--years", "1000", "--target-val", "0.1")
    require(abs(elcc["post_metric"] - elcc["matched_metric"]) <= 1e-4, elcc)
    return {
        "dispatch_cases": len(cases["cases"]),
        "dispatch_max_abs_diff": err,
        "copt_100k_relative_errors": check,
        "copt_peak_lole_abs_diff": abs(
            exact["lole_daily_peak_days_per_yr"] - mc["lole_daily_peak_hour"]
        ),
        "elcc": elcc,
    }


def empirical(file):
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    require(sha in (file.parent / "MANIFEST.md").read_text(), file)
    with file.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 8760 and all(len(row) == 6 for row in rows), file)
    for i, r in enumerate(rows):
        require(
            int(r["hour_idx"]) == i
            and Decimal(r["wind_mw"]) + Decimal(r["solar_mw"]) == Decimal(r["vre_mw"]),
            i,
        )
    demand = [Decimal(r["demand_mw"]) for r in rows]
    vre = [Decimal(r["vre_mw"]) for r in rows]
    net = [d - g for d, g in zip(demand, vre, strict=True)]
    summary = {
        "sha256": sha,
        "hours": len(rows),
        "demand_mwh": float(sum(demand)),
        "vre_mwh": float(sum(vre)),
        "peak_demand_mw": float(max(demand)),
        "peak_net_mw": float(max(net)),
        "peak_net_lst": rows[net.index(max(net))]["lst_timestamp"],
    }
    return summary, np.array(
        [int(x.to_integral_value(rounding="ROUND_HALF_UP")) for x in net],
        dtype=np.int32,
    )


def benchmark(file):
    summary, net = empirical(file)
    firm, high = map(int, np.quantile(net, [0.99, 0.999], method="higher"))
    block = high - firm
    power = block // 2
    residual = net - firm
    scenario = {
        "firm_mw": firm,
        "block_mw": block,
        "battery_mw": power,
        "battery_mwh": 4 * power,
    }
    params = [
        "--mode",
        "screen",
        "--input",
        file,
        "--firm-mw",
        str(firm),
        "--block-mw",
        str(block),
        "--battery-mw",
        str(power),
        "--years",
        str(YEARS),
        "--seed",
        str(SEED),
        "--repeats",
        str(REPEATS),
    ]
    results = {}

    def record(engine, times, annual):
        data = np.asarray(annual, dtype="<i4")
        require(data.shape == (YEARS, 3), data.shape)
        require(
            len(times) == REPEATS and all(math.isfinite(x) and x > 0 for x in times),
            times,
        )
        if not results:
            record.reference = data
        diff = np.abs(data.astype(np.int64) - record.reference).max(axis=0)
        require(np.all(diff <= 1e-10), (engine, diff))
        results[engine] = {
            "runs_ms": times,
            "median_ms": statistics.median(times),
            "max_abs_diff": int(diff.max()),
            "checksum": data.sum(axis=0).tolist(),
            "annual_sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        }

    for workers, label in [(1, "single"), (WORKERS, "parallel")]:
        rust = cli(*params, "--threads", str(workers))
        record("rust_" + label, rust["times_ms"], rust["annual"])
        payload = f"{YEARS} {SEED} {block} {power} {workers} {REPEATS}\n" + " ".join(
            map(str, residual)
        )
        lines = output(BIN.with_name("reference"), input=payload).splitlines()
        record(
            "clang_" + label,
            list(map(float, lines[:REPEATS])),
            np.loadtxt(lines[REPEATS:], dtype=np.int32),
        )
    if METAL:
        gpu = cli(*params, "--metal")
        record("metal", gpu["times_ms"], gpu["annual"])
    times = []
    for run in range(REPEATS + 1):
        start = time.perf_counter_ns()
        annual = simulate(residual, YEARS, SEED, block, power)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if run:
            times.append(elapsed)
        require(np.array_equal(annual, record.reference), "NumPy annual parity")
    record("numpy", times, annual)
    for name, engine in results.items():
        label = "single" if name.endswith("single") else "parallel"
        for other in ["numpy", "clang_" + label]:
            engine["speedup_vs_" + other] = (
                results[other]["median_ms"] / engine["median_ms"]
            )
    # Exercise the unrounded CSV and general dispatch separately from the timed kernel.
    full_args = [
        "--input",
        file,
        "--firm-mw",
        str(firm),
        "--block-mw",
        str(block),
        "--battery-mw",
        str(power),
        "--years",
        "1000",
    ]
    full = cli(*full_args)
    for i, metric in enumerate(
        ["lole_days_per_yr", "lolh_hours_per_yr", "eue_mwh_per_yr"]
    ):
        require(
            abs(full[metric] - record.reference[:, i].mean())
            < 5 * full[["lole_se", "lolh_se", "eue_se"][i]],
            metric,
        )
    credit = cli(
        *full_args,
        "--mode",
        "elcc",
        "--kind",
        "average",
        "--resource",
        "solar",
        "--nameplate-mw",
        "1000",
        "--target-metric",
        "eue",
        "--calibrate",
        "false",
    )
    require(
        credit["bracket_width_mw"] <= 0.25
        or abs(credit["matched_metric"] - credit["base_metric"]) <= 1e-4,
        credit,
    )
    return {
        "general_mc": full,
        "average_solar_eue": credit,
        "empirical": summary,
        "scenario": scenario,
        "means": record.reference.mean(axis=0).tolist(),
        "sample_se": (record.reference.std(axis=0, ddof=1) / math.sqrt(YEARS)).tolist(),
        "engines": results,
    }


def validate_saved(saved, live):
    require(
        saved["diagnostics"]["dispatch_max_abs_diff"] <= 1e-10, "saved dispatch parity"
    )
    require(
        all(
            x <= 1e-3
            for x in saved["diagnostics"]["copt_100k_relative_errors"].values()
        ),
        "saved COPT parity",
    )
    require(saved["workload"] == live["workload"], "stale benchmark workload")
    for key, run in live["profiles"].items():
        prior = saved["profiles"][key]
        for field in ("empirical", "scenario", "means"):
            require(prior[field] == run[field], (key, field))
        require(
            np.allclose(prior["sample_se"], run["sample_se"], atol=1e-10, rtol=0),
            "annual SE",
        )
        if saved["host"]["architecture"] == "arm64" and saved["host"]["os"].startswith(
            "macOS"
        ):
            require("metal" in prior["engines"], "missing Metal results")
        for name, entry in prior["engines"].items():
            compare = run["engines"].get(name, run["engines"]["rust_single"])
            for field in ("annual_sha256", "checksum", "max_abs_diff"):
                require(entry[field] == compare[field], (key, name, field))
            ts = entry["runs_ms"]
            require(
                len(ts) == REPEATS
                and all(math.isfinite(t) and t > 0 for t in ts)
                and statistics.median(ts) == entry["median_ms"],
                (key, name),
            )
            label = "single" if name.endswith("single") else "parallel"
            for other in ["numpy", "clang_" + label]:
                require(
                    entry["speedup_vs_" + other]
                    == prior["engines"][other]["median_ms"] / entry["median_ms"],
                    (key, name, other),
                )
        require(
            {"rust_single", "rust_parallel", "clang_single", "clang_parallel", "numpy"}
            <= prior["engines"].keys(),
            key,
        )


def main():
    args = parse_args()
    build()
    host = {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "workers": WORKERS,
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin"
        else platform.processor(),
        "memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
    }
    versions = {
        "rustc": output("rustc", "--version"),
        "clang": output("clang", "--version").splitlines()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "Rscript": output("Rscript", "--version") if shutil.which("Rscript") else None,
    }
    results = {
        "host": host,
        "versions": versions,
        "flags": {"rust": "--release -C target-cpu=native", "clang": FLAGS},
        "workload": {
            "years_per_profile": YEARS,
            "hours_per_year": 8760,
            "seed": SEED,
            "warmups": 1,
            "runs": REPEATS,
            "annual_columns": ["loss_days", "loss_hours", "unserved_mwh"],
            "annual_storage": "row-major signed little-endian int32",
        },
        "diagnostics": diagnostics(),
        "profiles": {},
    }
    for name in ("ercot", "pjm"):
        run = benchmark(ROOT / f"data/{name}_hourly_2025.csv")
        results["profiles"][name] = run
        print(
            name,
            {k: round(v["median_ms"], 4) for k, v in run["engines"].items()},
            flush=True,
        )
    results["measured_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    dest = args.out or BENCH_DIR / "results.json"
    if args.check:
        validate_saved(json.loads(dest.read_text()), results)
    else:
        dest.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
