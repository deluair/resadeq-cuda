# resadeq-cuda

Estimate loss-of-load risk and capacity credit with chronological Monte Carlo simulation. The Rust workspace has no external Cargo dependencies. A separate Metal runner accelerates single-area screening on Apple GPUs. The full network and accreditation models run on the CPU. There is no NVIDIA CUDA backend.

## What the 2025 profiles show

| Area | Demand (MWh) | Wind + solar (MWh) | Peak demand (MW) | Peak net load (MW) | Net peak (LST) |
|---|---:|---:|---:|---:|---|
| ERCOT | 487,957,087 | 182,609,250 | 83,597 | 69,167 | 2025-02-20 07:00 |
| PJM | 843,194,057 | 56,796,731 | 160,560 | 150,466 | 2025-06-24 18:00 |

Net load is demand less wind and solar. ERCOT's highest net load occurred on a February morning. PJM's occurred on a June evening. The two timestamps use each authority's local standard time. The [data manifest](data/MANIFEST.md) identifies the EIA-930 files, column mapping and SHA-256 digests. The supplied extracts interpolate 24 hours in ERCOT and one in PJM.

## Run a study

Build with a recent stable Rust toolchain. From the repository root, run

```sh
cargo build --release --workspace
bin=./target/release/resadeq
ercot=data/ercot_hourly_2025.csv

# General simulator, unrounded input and annual bootstrap errors
"$bin" --input "$ercot" --firm-mw 61591 --block-mw 5383 --battery-mw 2691 \
  --years 1000 --se bootstrap:1000

# Equivalent firm capacity removed after adding a solar profile
"$bin" --mode elcc --input "$ercot" --firm-mw 61591 --block-mw 5383 \
  --battery-mw 2691 --kind average --resource solar --nameplate-mw 1000 \
  --target-metric eue --calibrate false --years 1000

# Marginal capacity credit after calibrating a synthetic fleet
"$bin" --mode elcc --preset rts79 --kind marginal --resource wind \
  --delta-mw 100 --years 1000 --target-metric lole --target-val 0.1

# Multi-area cold event and an analytical single-area cross-check
"$bin" --preset dunkelflaute --years 1000
"$bin" --mode copt --preset rts79 --step-mw 1
```

CSV input requires `--firm-mw` and the exact unquoted six-column header in [the ERCOT extract](data/ercot_hourly_2025.csv). Use a continuous, non-leap calendar year. Blank, NA, NaN or null renewable fields are recoverable when the remaining components determine the missing value. Missing demand, negative generation, inconsistent totals, gaps and duplicates fail validation. Wind and solar additions scale the observed series to the specified maximum output. Observed peak output is a proxy for nameplate.

For a custom network, pass `--input scenario.json` to eval, copt or elcc. The [JSON loader](crates/resadeq-core/src/scenario_io.rs) defines the fields. The local verification script creates `target/workload_copt.json`, a complete example. Library users can call `parse_scenario_json` or build an `AdequacySystem` from `trace::Trace::parse`.

## Empirical stress scenario

The screen replays each 2025 trace for 100,000 outage years, or 876 million system-hours per profile per run. These are conditional scenarios with hypothetical capacity. They do not estimate historical outages or either operator's actual reserve position.

Round hourly net load to whole MW. Set firm MW to its 99th percentile and total supply with the thermal block online to its 99.9th percentile (NumPy higher order statistic). Battery power is half the difference rounded down. Storage starts each year full, holds four hours of output and has unit efficiency. It charges from surplus and discharges against deficits, carrying its state through midnight. The common thermal block fails with hourly probability 1/512 and recovers with probability 1/32. Initial outage probability is 1/17 to 32-bit precision.

| Area | Firm / block / battery (MW) | LOLE (days/yr) | LOLH (h/yr) | EUE (MWh/yr) |
|---|---:|---:|---:|---:|
| ERCOT | 61,591 / 5,383 / 2,691 | 1.02080 ± 0.00414 | 1.96069 ± 0.00930 | 3,721.85 ± 20.45 |
| PJM | 135,119 / 12,058 / 6,029 | 0.41293 ± 0.00259 | 2.53186 ± 0.01736 | 15,551.13 ± 117.88 |

LOLE counts days with any shortfall. LOLH counts shortfall hours. EUE sums unserved MW over one-hour intervals. Each cell reports the mean and its Monte Carlo standard error across years. The standard error excludes weather and model uncertainty.

| Area | Average solar ELCC (MW) | Base EUE (MWh/yr) | With solar | After firm removal |
|---|---:|---:|---:|---:|
| ERCOT | 30.89 | 3,744.318 | 3,675.296 | 3,744.233 |
| PJM | 524.80 | 14,441.379 | 12,926.956 | 14,441.379 |

The solar calculation uses the general simulator on unrounded profiles with 1,000 common-random-number years. It adds a profile scaled to a 1,000 MW peak and removes firm capacity until EUE returns to the initial level, within the metric or MW stopping tolerance. A single weather year cannot establish a planning capacity credit.

## Same-host kernel timings

Apple M5 Max, 18 logical CPUs, 36 GiB. Measured 2026-12-31 with Rust 1.98.1, Apple Clang 21.0.0 and Python 3.12.14 with NumPy 2.6.0. Both CPU builds target the native processor.

| Area | Engine | Median (ms) | vs NumPy | vs Clang | Max abs. error |
|---|---|---:|---:|---:|---:|
| ERCOT | Rust, 1 worker | 105.3157 | 30.405× | 1.578× | 0 |
| ERCOT | Clang, 1 worker | 166.2340 | 19.263× | 1.000× | 0 |
| ERCOT | Rust, 12 workers | 12.1335 | 263.911× | 1.532× | 0 |
| ERCOT | Clang, 12 workers | 18.5910 | 172.243× | 1.000× | 0 |
| ERCOT | Metal GPU | 2.8270 | 1132.711× | 6.576× | 0 |
| ERCOT | NumPy | 3,202.1728 | 1.000× | 0.006× | 0 |
| PJM | Rust, 1 worker | 47.6010 | 64.590× | 3.206× | 0 |
| PJM | Clang, 1 worker | 152.6240 | 20.145× | 1.000× | 0 |
| PJM | Rust, 12 workers | 6.3184 | 486.605× | 2.763× | 0 |
| PJM | Clang, 12 workers | 17.4600 | 176.091× | 1.000× | 0 |
| PJM | Metal GPU | 3.8480 | 799.001× | 4.537× | 0 |
| PJM | NumPy | 3,074.5550 | 1.000× | 0.006× | 0 |

Each entry is the median of nine measured runs after one warm-up. Timers exclude process launch, parsing, compilation and output formatting. CPU timings include worker creation and joins. Metal includes command encoding, submission and completion on shared buffers. Speedups divide the reference median by the row median. Single-worker comparisons use single-worker Clang. Other rows use parallel Clang.

Rust and C use 32-year tiles and the same full-battery shortcut. Rust also scans backward over surplus intervals to the last transition that fixes the outage state regardless of the preceding state. Clang, Metal and NumPy advance the outage process hour by hour. Every engine uses the same 32-bit counter permutation and seed 20261231. NumPy vectorizes across years. The error column compares **every annual triple** to single-worker Rust. [results.json](benchmarks/results.json) contains raw timings, annual output sums, binary digests, host and compiler versions, plus separate solver diagnostics.

These timings apply only to the integer screening kernel. They do not measure full-network simulation, ELCC searches or commercial software. Rscript was absent on this host.

```sh
# CPU screen
"$bin" --mode screen --input "$ercot" --firm-mw 61591 --block-mw 5383 \
  --battery-mw 2691 --years 100000 --threads 12

# Apple Silicon, with the command line developer tools
clang -O3 -fobjc-arc -framework Metal -framework Foundation gpu/metal.m \
  -o target/release/resadeq-metal
"$bin" --mode screen --metal --input "$ercot" --firm-mw 61591 \
  --block-mw 5383 --battery-mw 2691 --years 100000
```

## General simulator and limits

- Independent two-state units use continuous-time rates or EFORd and repair duration. Geometric holding times advance non-clustered chains. Column-pivoted QR solves multi-state stationary probabilities and rejects non-identifiable chains. Cold clusters use temperature-dependent failure multipliers and common availability caps.
- Dispatch minimizes hourly cost using directed transfer limits, wheeling costs and zonal lost-load values. Lossless corridors use min-cost flow and lossy corridors use bounded simplex. Battery and reservoir dispatch is myopic. Within a zone, units of the same storage class share dispatch proportionally at the cheapest available cost. Use separate zones for distinct bids. Curtailment includes unused dispatchable supply.
- `--lole-def peak` uses the first daily peak net-load hour. The loss threshold affects counts. EUE includes all positive deficits. NEUE divides mean EUE by mean simulated demand and scales to ppm. COPT evaluates independent units on a rounded capacity grid with one fixed weather profile and no storage or clusters. It is exact only for capacities on that grid.
- `--se sample` uses annual sample variance. For the mean with one observation per simulated year, HC1, HC2, CRV1 and CRV2 coincide with sample, and HC3 coincides with singleton CRV3. HC0 is unadjusted. Use lowercase names, `hac:L` for Bartlett weights through lag L in simulation order or `bootstrap:B` for B whole-year draws of the annual sample. Independent simulated years have no historical serial ordering. With one year the reported SE is zero by convention.
- ELCC accepts `lole`, `lolh` and `eue`. Marginal ELCC adds equivalent firm capacity to the baseline. Average ELCC removes firm capacity from the augmented system. Both use safeguarded Brent/bisection and common random numbers. Discrete loss counts can jump across the target. Check the returned base, post and matched metrics and bracket width. An unbracketed search fails.

## Local verification

```sh
./scripts/verify.sh
# Refresh the measured receipt deliberately
uv run --with numpy --with scipy python benchmarks/run_benchmarks.py
```

Verification runs format, Clippy, release tests, Ruff, live benchmarks and numerical checks. It leaves the recorded timings untouched. The benchmark requires Clang, NumPy and SciPy, and runs Metal on Apple Silicon. The checks include SciPy HiGHS dispatch comparisons, analytical COPT versus Monte Carlo, and annual parity across execution modes. There are no hosted workflows.
