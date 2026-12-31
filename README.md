# resadeq-cuda

Pure Rust (`std`-only) multi-threaded Sequential Chronological Monte Carlo Resource Adequacy engine (`LOLE`, `LOLH`, `EUE`, `NEUE`) — implemented as a portable CPU equivalent replacing CUDA kernels (`std::thread::scope`, counter-based Common Random Numbers, exact geometric jump-chain Markov sampling, and pre-allocated per-worker dispatch buffers).

Designed for `GE MARS`, `Astrape SERVM`, `PLEXOS PASA`, `E3 RECAP`, and `NREL PRAS.jl` workflows with zero external Cargo dependencies (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`).

## Power System & Adequacy Architecture

- **Chronological Sequential Monte Carlo (`sim`, `rng`):**
  - Simulates `10,000-100,000+` synthetic weather-and-outage years at `8,760` hours/year (`std::thread::scope` parallelism).
  - Counter-based deterministic `Xoshiro256++` / `SplitMix64` RNG seeded per `(base_seed, year_idx, stream_idx)` guarantees **bit-identical** metrics across thread counts (`threads=1` vs `threads=N`) and exact **Common Random Numbers (CRN)** during ELCC root finding.
- **Thermal Forced Outages & Cold-Snap Correlated Clusters (`thermal`):**
  - **Two-State Markov (`MTTF` / `MTTR` or `EFORd`):** Exact continuous-time matrix-exponential hourly transition probabilities and event-driven geometric holding-time jumping for non-clustered units.
  - **Multi-State Derated Markov:** General `K`-state transition matrices with exact stationary distribution initialization (`pi * P = pi`) and convenience 3-state (`Online / Derated / Forced Out`) builder.
  - **Ambient-Cold Failure Clusters:** Temperature-triggered common-mode curtailment events and cold-stress failure-rate multipliers across gas/thermal clusters.
- **Chronological Battery & Hydro Storage (`storage`):**
  - Battery Energy Storage Systems (BESS) with separate charge/discharge power limits (`P_ch`, `P_dis`), round-trip efficiencies (`eta_c`, `eta_d`), energy bounds (`E_min <= SoC <= E_max`), standby self-discharge, and multi-day Dunkelflaute depletion.
  - Hydro reservoirs with hourly inflows, mandatory minimum environmental releases, turbine limits, and reservoir overflow spillage.
- **Multi-Area Zonal Network Dispatch (`network`):**
  - Exact SPFA-based Successive Shortest Augmenting Path Min-Cost Max-Flow solver for lossless tie-lines (ATC limits, wheeling costs, zonal VOLL load-shedding priority, and cross-zone surplus battery charging) plus exact bounded-variable revised Simplex LP solver when linear transmission losses (`loss_rate > 0`) are present.
- **Exact COPT & CRN ELCC Accreditation (`copt`, `elcc`):**
  - Discrete Capacity Outage Probability Table (COPT) convolution for exact analytical `LOLH`, `Daily-Peak LOLE`, and `EUE` verification.
  - Safeguarded Brent-Bisection with CRN for both **Marginal ELCC** (incremental MW vs equivalent firm capacity) and **Average / Portfolio ELCC** against `0.1 days/yr` LOLE, `LOLH`, or `EUE` targets.

## CLI & Library Usage

```bash
cargo build --release --workspace

# Evaluate 10,000 synthetic years x 8,760h on IEEE RTS-79 preset
./target/release/resadeq --mode eval --preset rts79 --years 10000

# Evaluate 3-zone Dunkelflaute + winter cold-snap + BESS + Hydro preset
./target/release/resadeq --mode eval --preset dunkelflaute --years 1000

# Exact analytical COPT evaluation
./target/release/resadeq --mode copt --preset rts79

# Marginal ELCC accreditation for wind against 0.1 days/yr LOLE target
./target/release/resadeq --mode elcc --preset rts79 --kind marginal --resource wind --delta-mw 100 --years 1000 --target-val 0.1

# Evaluate custom JSON scenario
./target/release/resadeq --mode eval --input scenario.json
```

## Measured Parity & Benchmarks (Apple M5)

Measured by `benchmarks/run_benchmarks.py` on the 32-unit IEEE RTS-79 sequential chronological Monte Carlo workload (`10,000` synthetic years × `8,760` hours = `87.6M` system-hours × `32` units):

| Engine | Execution Mode | Median Time (ms) | Peak RSS (MiB) | Speedup vs NumPy |
|---|---|---|---|---|
| `resadeq` (Rust) | Multi-threaded (`std::thread::scope`, 10 threads) | 568.6241 | 4.797 | 34.501× |
| `resadeq` (Rust) | Single-threaded (`--threads 1`) | 1830.2044 | 3.883 | 10.719× |
| Python / NumPy reference | Vectorized NumPy (`batch=200` years) | 19618.0615 | 93.594 | — |

Parity & verification receipts (`benchmarks/results.json`):
- Multi-zone network dispatch vs independent `scipy.optimize.linprog` (`HiGHS`, across 7 lossless, congested, lossy, negative-firm-offset, zero-cost-BESS, and VOLL-tradeoff cases): `max_abs_diff = 4.256e-11` (`<= 1e-9`)
- Exact COPT vs 100,000-yr sequential MC (heterogeneous 2-state & 3-state derated fleet):
  - `LOLH` relative difference: `0.0004414` (`<= 1e-3`)
  - `EUE` relative difference: `0.0009674` (`<= 1e-3`)
  - `Daily-Peak LOLE` absolute difference: `0.003168` days/yr
- Thread-count invariance (`threads=1` vs `threads=10` on 10,000-yr RTS-79): `0.0` (bit-identical)
- Marginal ELCC convergence on RTS-79 + Wind (`0.1 days/yr` target): `elcc_fraction = 0.210198`, `match_err = 0.0`

## Verification

```bash
./scripts/verify.sh
```
