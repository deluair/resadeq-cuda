# Resource adequacy ledger

## 2026-12-31 baseline audit

At 308f20b the Rust workspace ran CPU simulations only. The benchmark
timed whole CLI processes, used different repetition counts and compared
synthetic RTS-like runs with different random paths. The release profile
already used optimization level 3, fat LTO and one codegen unit.

The empirical source comparison and interpolation exceptions are in
[data/MANIFEST.md](../data/MANIFEST.md). Both profiles use local standard
time. Equal indices across authorities are one hour apart in UTC.

## 2026-12-31 implementation and checks

- The six-column CSV reader enforces a contiguous non-leap year. Local CLI probes recovered a missing component, rejected a missing demand, a timestamp gap and an inconsistent total. The JSON reader checks numeric fields, duplicates, integer indices and nesting.
- The general CPU model now uses column-pivoted Householder QR with a stationary residual check. A two-absorbing-state matrix was rejected. Infeasible three-state parameters fail instead of clipping transition probabilities. Cluster duration is the mean geometric duration in hours. Base temperatures remain available if a sampled year omits them.
- Battery limits include standby loss. Monte Carlo EUE includes subthreshold deficits, NEUE uses realized demand and CVaR weights the fractional tail observation. The sampling error estimators operate on annual means. All ten CLI choices were exercised locally. Singleton year clusters cannot estimate common shocks across years.
- COPT counts partial days, bounds the summed grid and rejects weather mixtures. ELCC now rejects unbracketed roots and exhausted searches. Discrete metrics may meet the MW stopping rule without attaining the exact target.
- Dispatch reuses graph and simplex buffers and rejects an exhausted simplex solve. SciPy HiGHS independently checked seven dispatch cases. The maximum difference across costs and quantities was below 1e-10. Distinct costs within a zone and storage class remain pooled at the cheapest price. This limits mixed-fleet merit-order studies.
- Integer screening uses a single common outage block, one lossless battery and fixed hourly net load. It does not run network, hydro, cold-cluster or ELCC calculations on the GPU. The Metal runner requires Apple Silicon for local verification. CUDA and R were unavailable on the measurement host.
- The 100,000-year comparison verified annual loss days, hours and MWh for both profiles against forward Clang, NumPy and Metal calculations. Rust can skip transitions that cannot affect dispatch while all batteries are full. The final state is determined by the latest draw outside the persistence interval or the prior state if no such draw exists. See [the receipt](../benchmarks/results.json) for full timings, digests and separate analytical diagnostics.
- Additional screening checks compared Rust and Metal year by year for 67-year runs on the ERCOT extract, including no storage, a partially filled final tile, both extreme 32-bit seeds and varying firm capacity. All results matched. An independent pass recomputed medians, speedups and annual means and checked the staged CSV hashes.
