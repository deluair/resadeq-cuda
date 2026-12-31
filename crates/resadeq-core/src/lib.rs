//! Pure Rust (`std`-only) multi-threaded Sequential Monte Carlo Resource Adequacy
//! engine (`LOLE`, `LOLH`, `EUE`, `NEUE`), multi-state Markov & ambient-cold correlated
//! thermal outages, chronological battery & hydro dispatch, multi-area zonal network
//! min-cost shortfall/curtailment optimization, and CRN Brent/bisection ELCC accreditation.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod copt;
pub mod elcc;
pub mod error;
pub mod json;
pub mod model;
pub mod network;
pub mod presets;
pub mod rng;
pub mod scenario_io;
pub mod screen;
pub mod sim;
pub mod storage;
pub mod thermal;
pub mod trace;

pub use copt::{evaluate_exact_copt, CoptMetrics};
pub use elcc::{
    calibrate_system_to_target, compute_average_elcc, compute_marginal_elcc, ElccConfig,
    ElccResource, ElccResult, ElccTarget,
};
pub use error::{ResadeqError, ResadeqResult};
pub use model::{
    AdequacySystem, LoleDefinition, ReliabilityMetrics, SimulationConfig, WeatherYearSample, Zone,
};
pub use network::{DispatchScratch, HourlyDispatchResult, TransmissionLine};
pub use presets::{
    dunkelflaute_multizone_preset, dunkelflaute_renewable_profile, ieee_rts79_single_node,
    rts79_hourly_load_mw,
};
pub use rng::YearRng;
pub use scenario_io::parse_scenario_json;
pub use sim::run_sequential_mc;
pub use storage::{HydroUnit, StorageUnit};
pub use thermal::{FailureCluster, MarkovState, ThermalOutageModel, ThermalUnit};
