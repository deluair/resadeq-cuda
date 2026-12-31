#!/usr/bin/env python3
"""Benchmark & numerical parity runner for resadeq-cuda -> benchmarks/results.json."""

import argparse
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent


def resolve_sci_python() -> str:
    if (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("scipy") is not None
    ):
        return sys.executable
    res = subprocess.run(
        [
            "uv",
            "run",
            "--with",
            "numpy",
            "--with",
            "scipy",
            "python3",
            "-c",
            "import sys; print(sys.executable)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip().splitlines()[-1]


def run_timed(cmd: list[str], warmup: int = 1, repeats: int = 3) -> tuple[float, float, str]:
    """Runs `cmd` under `/usr/bin/time -l`, returning (median_ms, peak_rss_mib, last_stdout)."""
    for _ in range(warmup):
        subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)

    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = ""
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = subprocess.run(
            ["/usr/bin/time", "-l", *cmd],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)
        last_stdout = res.stdout.strip()
        m = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
        if m:
            rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))

    med_ms = statistics.median(times_ms)
    med_rss = statistics.median(rss_mibs) if rss_mibs else 0.0
    return med_ms, med_rss, last_stdout


def solve_dispatch_scipy(case: dict) -> dict:
    """Independent LP reference using scipy.optimize.linprog (HiGHS)."""
    import numpy as np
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
        + sum(x[5 * z_cnt + i] * lines[i]["wheeling_cost_per_mwh"] for i in range(len(lines)))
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
    parser = argparse.ArgumentParser(description="Run resadeq-cuda benchmarks and parity checks.")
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


def main() -> None:
    args = parse_args()
    py_exe = resolve_sci_python()

    # 1. Generate deterministic COPT & multi-zone dispatch test workloads
    subprocess.run([py_exe, str(BENCH_DIR / "generate_data.py")], cwd=ROOT, check=True)
    copt_wl = BENCH_DIR / "workload_copt.json"
    disp_wl = BENCH_DIR / "workload_dispatch.json"

    # 2. Build release Rust binary
    subprocess.run(["cargo", "build", "--release", "--workspace"], cwd=ROOT, check=True)
    rust_bin = ROOT / "target" / "release" / "resadeq"

    # 3. Verify exact COPT vs 50,000-yr Sequential MC parity (<= 1e-3 MC tolerance)
    copt_out = json.loads(
        subprocess.run(
            [str(rust_bin), "--mode", "copt", "--input", str(copt_wl), "--step-mw", "1.0"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    mc_copt_out = json.loads(
        subprocess.run(
            [
                str(rust_bin),
                "--mode",
                "eval",
                "--input",
                str(copt_wl),
                "--years",
                "100000",
                "--lole-def",
                "peak",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    copt_lole_abs_diff = abs(
        float(mc_copt_out["lole_daily_peak_hour"]) - float(copt_out["lole_daily_peak_days_per_yr"])
    )
    copt_lolh_rel_diff = abs(
        float(mc_copt_out["lolh_hours_per_yr"]) - float(copt_out["lolh_hours_per_yr"])
    ) / max(float(copt_out["lolh_hours_per_yr"]), 1e-12)
    copt_eue_rel_diff = abs(
        float(mc_copt_out["eue_mwh_per_yr"]) - float(copt_out["eue_mwh_per_yr"])
    ) / max(float(copt_out["eue_mwh_per_yr"]), 1e-12)

    # 4. Verify multi-zone network dispatch optimality vs independent scipy.optimize.linprog
    disp_rust = json.loads(
        subprocess.run(
            [str(rust_bin), "--mode", "dispatch-check", "--input", str(disp_wl)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    disp_cases = json.loads(disp_wl.read_text(encoding="utf-8"))["cases"]
    dispatch_max_abs_diff = 0.0
    for rc, raw_case in zip(disp_rust["cases"], disp_cases, strict=True):
        # Run scipy reference in the resolved scipy python if current python lacks scipy
        if py_exe == sys.executable:
            sc = solve_dispatch_scipy(raw_case)
        else:
            code = (
                "import json, sys; "
                "from benchmarks.run_benchmarks import solve_dispatch_scipy; "
                "print(json.dumps(solve_dispatch_scipy(json.loads(sys.argv[1]))))"
            )
            sc = json.loads(
                subprocess.run(
                    [py_exe, "-c", code, json.dumps(raw_case)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
        dispatch_max_abs_diff = max(
            dispatch_max_abs_diff, abs(float(rc["objective_cost"]) - float(sc["objective_cost"]))
        )
        for key in (
            "unserved_mw",
            "curtailed_mw",
            "hydro_dispatched_mw",
            "battery_discharged_mw",
            "battery_charged_mw",
            "line_flows_mw",
        ):
            for rv, sv in zip(rc[key], sc[key], strict=True):
                dispatch_max_abs_diff = max(dispatch_max_abs_diff, abs(float(rv) - float(sv)))

    # 5. Verify Marginal ELCC convergence on IEEE RTS-79 + Wind
    elcc_out = json.loads(
        subprocess.run(
            [
                str(rust_bin),
                "--mode",
                "elcc",
                "--preset",
                "rts79",
                "--kind",
                "marginal",
                "--resource",
                "wind",
                "--delta-mw",
                "100",
                "--years",
                "1000",
                "--target-val",
                "0.1",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    elcc_match_err = abs(float(elcc_out["matched_metric"]) - float(elcc_out["post_metric"]))

    # 6. Large-scale 10,000-year x 8,760h sequential chronological benchmark
    rust_mt_cmd = [str(rust_bin), "--mode", "eval", "--preset", "rts79", "--years", "10000", "--threads", "0"]
    rust_1t_cmd = [str(rust_bin), "--mode", "eval", "--preset", "rts79", "--years", "10000", "--threads", "1"]
    py_cmd = [py_exe, str(BENCH_DIR / "python_ref.py"), "--years", "10000"]

    rust_mt_ms, rust_mt_rss, rust_mt_out = run_timed(rust_mt_cmd, warmup=1, repeats=3)
    rust_1t_ms, rust_1t_rss, rust_1t_out = run_timed(rust_1t_cmd, warmup=0, repeats=2)
    py_ms, py_rss, py_out = run_timed(py_cmd, warmup=0, repeats=1)

    rm_mt = json.loads(rust_mt_out)
    rm_1t = json.loads(rust_1t_out)
    pm = json.loads(py_out)

    # Confirm bit-identical thread invariance on 10,000-yr run
    thread_invariance_diff = abs(
        float(rm_mt["eue_mwh_per_yr"]) - float(rm_1t["eue_mwh_per_yr"])
    )
    rts79_mc_rel_diff = abs(
        float(rm_mt["lolh_hours_per_yr"]) - float(pm["lolh_hours_per_yr"])
    ) / max(float(rm_mt["lolh_hours_per_yr"]), 1e-12)

    results = {
        "repo": "resadeq-cuda",
        "crate": "resadeq",
        "domain": "energy",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "workload": "IEEE RTS-79 32-unit sequential chronological Monte Carlo, 10,000 synthetic years x 8,760 hours (87.6M unit-hours x 32)",
        "engines": {
            "rust_m5": {
                "median_ms": round(rust_mt_ms, 4),
                "scale_ms_median": round(rust_mt_ms, 4),
                "peak_rss_mib": round(rust_mt_rss, 3),
                "execution": f"multi-threaded std::thread::scope ({rm_mt['n_threads']} threads)",
            },
            "rust_1t_m5": {
                "median_ms": round(rust_1t_ms, 4),
                "scale_ms_median": round(rust_1t_ms, 4),
                "peak_rss_mib": round(rust_1t_rss, 3),
                "execution": "single-threaded Rust (--threads 1)",
            },
            "python_m5": {
                "median_ms": round(py_ms, 4),
                "scale_ms_median": round(py_ms, 4),
                "peak_rss_mib": round(py_rss, 3),
                "execution": "vectorized NumPy (batch=200 years)",
            },
        },
        "speedups": {
            "rust_vs_python": round(py_ms / rust_mt_ms, 3),
            "rust_1t_vs_python": round(py_ms / rust_1t_ms, 3),
            "rust_mt_vs_1t": round(rust_1t_ms / rust_mt_ms, 3),
        },
        "parity": {
            "max_abs_diff": float(f"{dispatch_max_abs_diff:.3e}"),
            "dispatch_vs_scipy_linprog_max_abs_diff": float(f"{dispatch_max_abs_diff:.3e}"),
            "copt_100k_lole_abs_diff": float(f"{copt_lole_abs_diff:.3e}"),
            "copt_100k_lolh_rel_diff": float(f"{copt_lolh_rel_diff:.3e}"),
            "copt_100k_eue_rel_diff": float(f"{copt_eue_rel_diff:.3e}"),
            "thread_invariance_abs_diff": float(f"{thread_invariance_diff:.3e}"),
            "elcc_marginal_fraction": round(float(elcc_out["elcc_fraction"]), 6),
            "elcc_match_err": float(f"{elcc_match_err:.3e}"),
            "rts79_vs_numpy_lolh_rel_diff": float(f"{rts79_mc_rel_diff:.3e}"),
        },
    }

    if args.check:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "results.json"
            tmp_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            assert tmp_out.exists()
        committed = BENCH_DIR / "results.json"
        if not committed.exists():
            raise SystemExit("ERROR: benchmarks/results.json missing during --check")
        committed_data = json.loads(committed.read_text(encoding="utf-8"))
        for eng in ("rust_m5", "rust_1t_m5", "python_m5"):
            if committed_data["engines"][eng]["median_ms"] <= 0.0:
                raise SystemExit(f"ERROR: invalid committed timing for {eng}")
        if results["parity"]["dispatch_vs_scipy_linprog_max_abs_diff"] > 1e-9:
            raise SystemExit("ERROR: multi-zone dispatch diff vs scipy.optimize.linprog > 1e-9")
        if results["parity"]["copt_100k_lolh_rel_diff"] > 1e-3:
            raise SystemExit("ERROR: COPT vs 100k MC LOLH rel diff > 1e-3")
        if results["parity"]["copt_100k_eue_rel_diff"] > 1e-3:
            raise SystemExit("ERROR: COPT vs 100k MC EUE rel diff > 1e-3")
        if results["parity"]["thread_invariance_abs_diff"] > 1e-12:
            raise SystemExit("ERROR: threads=0 vs threads=1 mismatch")
    else:
        out_path = args.out if args.out is not None else (BENCH_DIR / "results.json")
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
