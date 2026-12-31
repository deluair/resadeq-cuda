//! Multi-area zonal transmission dispatch: exact Min-Cost Max-Flow solver
//! for lossless tie-lines (Successive Shortest Augmenting Path with SPFA) and
//! exact bounded-variable Simplex LP solver when transmission losses are present.

use crate::error::{ResadeqError, ResadeqResult};

/// Directed transmission corridor between two zones.
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionLine {
    /// Line identifier.
    pub id: String,
    /// Source zone index (`0..n_zones`).
    pub from_zone: usize,
    /// Destination zone index (`0..n_zones`).
    pub to_zone: usize,
    /// Available Transfer Capability from `from_zone` to `to_zone` (MW, `>= 0`).
    pub atc_mw: f64,
    /// Wheeling / transmission hurdle cost ($/MWh, `>= 0`).
    pub wheeling_cost_per_mwh: f64,
    /// Linear fractional transmission loss in `[0.0, 0.5)`.
    pub loss_rate: f64,
}

impl TransmissionLine {
    /// Validates a directed transmission line.
    pub fn validate(&self, n_zones: usize) -> ResadeqResult<()> {
        if self.from_zone >= n_zones || self.to_zone >= n_zones {
            return Err(ResadeqError::InvalidInput(format!(
                "line '{}' zone indices ({}, {}) out of bounds for {} zones",
                self.id, self.from_zone, self.to_zone, n_zones
            )));
        }
        if self.from_zone == self.to_zone {
            return Err(ResadeqError::InvalidInput(format!(
                "line '{}' cannot be a self-loop",
                self.id
            )));
        }
        if !self.atc_mw.is_finite() || self.atc_mw < 0.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "line '{}' atc_mw must be finite and >= 0",
                self.id
            )));
        }
        if !self.wheeling_cost_per_mwh.is_finite() || self.wheeling_cost_per_mwh < 0.0 {
            return Err(ResadeqError::InvalidInput(format!(
                "line '{}' wheeling_cost_per_mwh must be finite and >= 0",
                self.id
            )));
        }
        if !self.loss_rate.is_finite() || self.loss_rate < 0.0 || self.loss_rate >= 0.5 {
            return Err(ResadeqError::InvalidInput(format!(
                "line '{}' loss_rate must be in [0.0, 0.5)",
                self.id
            )));
        }
        Ok(())
    }
}

/// Result of a single-hour multi-area zonal shortfall & storage dispatch solve.
#[derive(Debug, Clone, PartialEq)]
pub struct HourlyDispatchResult {
    /// Unserved energy (MW = MWh/h) in each zone.
    pub unserved_mw: Vec<f64>,
    /// Curtailed surplus generation (MW) in each zone.
    pub curtailed_mw: Vec<f64>,
    /// Discretionary hydro discharge (MW) in each zone.
    pub hydro_dispatched_mw: Vec<f64>,
    /// Battery discharge (MW) in each zone.
    pub battery_discharged_mw: Vec<f64>,
    /// Battery charge (MW) in each zone.
    pub battery_charged_mw: Vec<f64>,
    /// Flow on each directed transmission line (MW leaving `from_zone`).
    pub line_flows_mw: Vec<f64>,
    /// Total dispatch objective cost ($).
    pub total_cost: f64,
}

#[derive(Debug, Clone)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
    flow: f64,
    cost: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VarKind {
    Curtail(usize),
    Unserved(usize),
    HydroDis(usize),
    BessDis(usize),
    BessCh(usize),
    Line(usize),
}

#[derive(Debug, Clone)]
struct Simplex {
    // Variable, upper bound, pricing cost, true cost.
    vars: Vec<(VarKind, f64, f64, f64)>,
    a: Vec<Vec<f64>>,
    x: Vec<f64>,
    at_upper: Vec<bool>,
    is_basic: Vec<bool>,
    basis: Vec<usize>,
    b_mat: Vec<f64>,
    pi: Vec<f64>,
    d: Vec<f64>,
}

impl Simplex {
    fn new(z: usize, lines: usize) -> Self {
        let n = 5 * z + lines;
        Self {
            vars: Vec::with_capacity(n),
            a: vec![vec![0.; z]; n],
            x: vec![0.; n],
            at_upper: vec![false; n],
            is_basic: vec![false; n],
            basis: vec![0; z],
            b_mat: vec![0.; z * z],
            pi: vec![0.; z],
            d: vec![0.; z],
        }
    }
}

/// Reusable scratch buffers for zero-allocation-per-hour multi-area dispatch.
#[derive(Debug, Clone)]
pub struct DispatchScratch {
    n_zones: usize,
    has_losses: bool,
    adj: Vec<Vec<FlowEdge>>,
    dist: Vec<f64>,
    parent_node: Vec<usize>,
    parent_edge: Vec<usize>,
    in_queue: Vec<bool>,
    queue: Vec<usize>,
    // Output slices reused each hour.
    /// Unserved energy per zone (MW = MWh/h) from the last solved hour.
    pub unserved_mw: Vec<f64>,
    /// Curtailed surplus per zone (MW) from the last solved hour.
    pub curtailed_mw: Vec<f64>,
    /// Discretionary hydro dispatch per zone (MW) from the last solved hour.
    pub hydro_dispatched_mw: Vec<f64>,
    /// Battery discharge per zone (MW) from the last solved hour.
    pub battery_discharged_mw: Vec<f64>,
    /// Battery charge per zone (MW) from the last solved hour.
    pub battery_charged_mw: Vec<f64>,
    /// Directed transmission flow per line (MW) from the last solved hour.
    pub line_flows_mw: Vec<f64>,
    // Tracking edge handles in graph.
    eff_gen: Vec<f64>,
    eff_load: Vec<f64>,
    unserved_edge_idx: Vec<(usize, usize)>,
    hydro_edge_idx: Vec<(usize, usize)>,
    bess_dis_edge_idx: Vec<(usize, usize)>,
    line_edge_idx: Vec<(usize, usize)>,
    gen_edge_idx: Vec<(usize, usize)>,
    scratch: Vec<f64>,
    simplex: Option<Simplex>,
    rem_gen: Vec<f64>,
    rem_line_cap: Vec<f64>,
}

impl DispatchScratch {
    /// Creates reusable dispatch scratch buffers for `n_zones` and `lines`.
    pub fn new(n_zones: usize, lines: &[TransmissionLine]) -> Self {
        let has_losses = lines.iter().any(|l| l.loss_rate > 1e-12);
        let n_nodes = n_zones + 2;
        Self {
            n_zones,
            has_losses,
            adj: vec![Vec::new(); n_nodes],
            dist: vec![0.0; n_nodes],
            parent_node: vec![0; n_nodes],
            parent_edge: vec![0; n_nodes],
            in_queue: vec![false; n_nodes],
            queue: Vec::with_capacity(n_nodes * 4),
            unserved_mw: vec![0.0; n_zones],
            curtailed_mw: vec![0.0; n_zones],
            hydro_dispatched_mw: vec![0.0; n_zones],
            battery_discharged_mw: vec![0.0; n_zones],
            battery_charged_mw: vec![0.0; n_zones],
            line_flows_mw: vec![0.0; lines.len()],
            eff_gen: vec![0.0; n_zones],
            eff_load: vec![0.0; n_zones],
            unserved_edge_idx: vec![(0, 0); n_zones],
            hydro_edge_idx: vec![(0, 0); n_zones],
            bess_dis_edge_idx: vec![(0, 0); n_zones],
            line_edge_idx: vec![(0, 0); lines.len()],
            gen_edge_idx: vec![(0, 0); n_zones],
            scratch: vec![0.; n_zones],
            simplex: has_losses.then(|| Simplex::new(n_zones, lines.len())),
            rem_gen: vec![0.0; n_zones],
            rem_line_cap: vec![0.0; lines.len()],
        }
    }

    #[inline]
    fn clear_graph(&mut self) {
        for list in &mut self.adj {
            list.clear();
        }
    }

    #[inline]
    fn add_edge(&mut self, from: usize, to: usize, cap: f64, cost: f64) -> (usize, usize) {
        let fwd_idx = self.adj[from].len();
        let rev_idx = self.adj[to].len();
        self.adj[from].push(FlowEdge {
            to,
            rev: rev_idx,
            cap,
            flow: 0.0,
            cost,
        });
        self.adj[to].push(FlowEdge {
            to: from,
            rev: fwd_idx,
            cap: 0.0,
            flow: 0.0,
            cost: -cost,
        });
        (from, fwd_idx)
    }

    /// Runs SPFA-based successive shortest augmenting path until `target_flow` is pushed,
    /// no augmenting path remains, or shortest path cost exceeds `max_path_cost` (when `Some`).
    /// Returns `(pushed_flow, total_cost)`.
    fn run_mcmf(
        &mut self,
        source: usize,
        sink: usize,
        target_flow: f64,
        max_path_cost: Option<f64>,
    ) -> (f64, f64) {
        let n = self.adj.len();
        let mut total_flow = 0.0;
        let mut total_cost = 0.0;
        const INF: f64 = 1e30;
        const EPS: f64 = 1e-11;

        while total_flow + EPS < target_flow {
            self.dist.fill(INF);
            self.in_queue.fill(false);
            self.queue.clear();

            self.dist[source] = 0.0;
            self.queue.push(source);
            self.in_queue[source] = true;

            let mut head = 0;
            while head < self.queue.len() {
                let u = self.queue[head];
                head += 1;
                self.in_queue[u] = false;
                let du = self.dist[u];
                for e_idx in 0..self.adj[u].len() {
                    let e = &self.adj[u][e_idx];
                    if e.cap - e.flow > EPS {
                        let nd = du + e.cost;
                        if nd + 1e-12 < self.dist[e.to] {
                            self.dist[e.to] = nd;
                            self.parent_node[e.to] = u;
                            self.parent_edge[e.to] = e_idx;
                            if !self.in_queue[e.to] {
                                self.queue.push(e.to);
                                self.in_queue[e.to] = true;
                            }
                        }
                    }
                }
            }

            if self.dist[sink] >= INF * 0.5 {
                break;
            }
            if let Some(cap_cost) = max_path_cost {
                if self.dist[sink] >= cap_cost {
                    break;
                }
            }

            let mut push = target_flow - total_flow;
            let mut v = sink;
            while v != source {
                let u = self.parent_node[v];
                let e_idx = self.parent_edge[v];
                let avail = self.adj[u][e_idx].cap - self.adj[u][e_idx].flow;
                if avail < push {
                    push = avail;
                }
                v = u;
            }
            if push <= EPS {
                break;
            }

            let mut v = sink;
            while v != source {
                let u = self.parent_node[v];
                let e_idx = self.parent_edge[v];
                let rev = self.adj[u][e_idx].rev;
                self.adj[u][e_idx].flow += push;
                self.adj[v][rev].flow -= push;
                v = u;
            }
            total_flow += push;
            total_cost += push * self.dist[sink];
        }

        let _ = n;
        (total_flow, total_cost)
    }

    /// Solves exact hourly multi-area dispatch and writes results into `self`'s output slices.
    /// Returns total hourly dispatch cost ($).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_hour(
        &mut self,
        gen_mw: &[f64],
        load_mw: &[f64],
        voll_per_mwh: &[f64],
        hydro_dis_max_mw: &[f64],
        hydro_cost: &[f64],
        bess_dis_max_mw: &[f64],
        bess_dis_cost: &[f64],
        bess_ch_max_mw: &[f64],
        lines: &[TransmissionLine],
    ) -> ResadeqResult<f64> {
        let z_cnt = self.n_zones;
        if z_cnt == 0
            || [
                gen_mw,
                load_mw,
                voll_per_mwh,
                hydro_dis_max_mw,
                hydro_cost,
                bess_dis_max_mw,
                bess_dis_cost,
                bess_ch_max_mw,
            ]
            .iter()
            .any(|v| v.len() != z_cnt)
            || lines.len() != self.line_flows_mw.len()
            || lines
                .iter()
                .any(|l| l.from_zone >= z_cnt || l.to_zone >= z_cnt)
            || self.has_losses != lines.iter().any(|l| l.loss_rate > 1e-12)
        {
            return Err(ResadeqError::InvalidInput(
                "dispatch topology or zone dimensions mismatch".into(),
            ));
        }
        self.unserved_mw.fill(0.0);
        self.curtailed_mw.fill(0.0);
        self.hydro_dispatched_mw.fill(0.0);
        self.battery_discharged_mw.fill(0.0);
        self.battery_charged_mw.fill(0.0);
        self.line_flows_mw.fill(0.0);

        // Fold any negative firm-capacity/net-generation offsets into effective zonal load
        // so all supply/demand/unserved bounds stay non-negative and consistent.
        for z in 0..z_cnt {
            let neg = (-gen_mw[z]).max(0.0);
            self.eff_gen[z] = gen_mw[z].max(0.0);
            self.eff_load[z] = load_mw[z].max(0.0) + neg;
        }

        // Fast-path for single-zone systems (exact arithmetic, zero graph allocation).
        if z_cnt == 1 {
            let g = self.eff_gen[0];
            let l = self.eff_load[0];
            if g >= l {
                let surplus = g - l;
                let charge = surplus.min(bess_ch_max_mw[0]);
                self.battery_charged_mw[0] = charge;
                self.curtailed_mw[0] = (surplus - charge).max(0.0);
                return Ok(0.0);
            }
            let mut deficit = l - g;
            let hydro = if hydro_cost[0] <= voll_per_mwh[0] {
                hydro_dis_max_mw[0]
            } else {
                0.
            };
            let battery = if bess_dis_cost[0] <= voll_per_mwh[0] {
                bess_dis_max_mw[0]
            } else {
                0.
            };
            // Use cheaper of hydro vs battery discharge first.
            let mut cost = 0.0;
            if hydro_cost[0] <= bess_dis_cost[0] {
                let h_use = deficit.min(hydro);
                self.hydro_dispatched_mw[0] = h_use;
                cost += h_use * hydro_cost[0];
                deficit -= h_use;
                let b_use = deficit.min(battery);
                self.battery_discharged_mw[0] = b_use;
                cost += b_use * bess_dis_cost[0];
                deficit -= b_use;
            } else {
                let b_use = deficit.min(battery);
                self.battery_discharged_mw[0] = b_use;
                cost += b_use * bess_dis_cost[0];
                deficit -= b_use;
                let h_use = deficit.min(hydro);
                self.hydro_dispatched_mw[0] = h_use;
                cost += h_use * hydro_cost[0];
                deficit -= h_use;
            }
            self.unserved_mw[0] = deficit.max(0.0);
            cost += self.unserved_mw[0] * voll_per_mwh[0];
            return Ok(cost);
        }

        // Fast-path when every zone independently meets its load and either has no battery
        // charge headroom or absorbs all local surplus locally without needing remote surplus.
        let mut any_deficit = false;
        let mut any_unfilled_charge = false;
        let mut any_remaining_surplus = false;
        for (z, &ch_max) in bess_ch_max_mw.iter().enumerate().take(z_cnt) {
            if self.eff_gen[z] + 1e-11 < self.eff_load[z] {
                any_deficit = true;
                break;
            }
            let surplus = (self.eff_gen[z] - self.eff_load[z]).max(0.0);
            if surplus > ch_max + 1e-11 {
                any_remaining_surplus = true;
            } else if ch_max > surplus + 1e-11 {
                any_unfilled_charge = true;
            }
        }
        if !(any_deficit || any_unfilled_charge && any_remaining_surplus) {
            for (z, &ch_max) in bess_ch_max_mw.iter().enumerate().take(z_cnt) {
                let surplus = (self.eff_gen[z] - self.eff_load[z]).max(0.0);
                let ch = surplus.min(ch_max);
                self.battery_charged_mw[z] = ch;
                self.curtailed_mw[z] = (surplus - ch).max(0.0);
            }
            return Ok(0.0);
        }

        if self.has_losses {
            return self.solve_lossy_simplex(
                voll_per_mwh,
                hydro_dis_max_mw,
                hydro_cost,
                bess_dis_max_mw,
                bess_dis_cost,
                bess_ch_max_mw,
                lines,
            );
        }

        // Exact lossless Min-Cost Max-Flow:
        // Step 1: Meet all zonal loads D_z at minimum cost (local gen -> imports -> hydro/BESS -> VOLL).
        let source = z_cnt;
        let sink = z_cnt + 1;
        self.clear_graph();

        let mut total_load = 0.0;
        for z in 0..z_cnt {
            let l = self.eff_load[z];
            total_load += l;
            if self.eff_gen[z] > 0.0 {
                self.gen_edge_idx[z] = self.add_edge(source, z, self.eff_gen[z], 0.0);
            } else {
                self.gen_edge_idx[z] = (usize::MAX, 0);
            }
            if hydro_dis_max_mw[z] > 0.0 {
                let h_price = hydro_cost[z].max(5e-6);
                self.hydro_edge_idx[z] = self.add_edge(source, z, hydro_dis_max_mw[z], h_price);
            } else {
                self.hydro_edge_idx[z] = (usize::MAX, 0);
            }
            if bess_dis_max_mw[z] > 0.0 {
                let b_price = bess_dis_cost[z].max(1e-5);
                self.bess_dis_edge_idx[z] = self.add_edge(source, z, bess_dis_max_mw[z], b_price);
            } else {
                self.bess_dis_edge_idx[z] = (usize::MAX, 0);
            }
            if l > 0.0 {
                self.unserved_edge_idx[z] = self.add_edge(source, z, l, voll_per_mwh[z]);
                self.add_edge(z, sink, l, 0.0);
            } else {
                self.unserved_edge_idx[z] = (usize::MAX, 0);
            }
        }
        for (idx, line) in lines.iter().enumerate() {
            if line.atc_mw > 0.0 {
                self.line_edge_idx[idx] = self.add_edge(
                    line.from_zone,
                    line.to_zone,
                    line.atc_mw,
                    line.wheeling_cost_per_mwh,
                );
            } else {
                self.line_edge_idx[idx] = (usize::MAX, 0);
            }
        }

        let (_flow1, _raw_cost1) = self.run_mcmf(source, sink, total_load, None);

        let mut total_rem_gen = 0.0;
        let mut total_ch_cap = 0.0;
        let mut total_cost = 0.0;
        for z in 0..z_cnt {
            let used_gen = if self.gen_edge_idx[z].0 != usize::MAX {
                let (u, ei) = self.gen_edge_idx[z];
                self.adj[u][ei].flow.max(0.0)
            } else {
                0.0
            };
            self.rem_gen[z] = (self.eff_gen[z] - used_gen).max(0.0);
            total_rem_gen += self.rem_gen[z];

            if self.hydro_edge_idx[z].0 != usize::MAX {
                let (u, ei) = self.hydro_edge_idx[z];
                let hf = self.adj[u][ei].flow.max(0.0);
                self.hydro_dispatched_mw[z] = hf;
                total_cost += hf * hydro_cost[z];
            }
            if self.bess_dis_edge_idx[z].0 != usize::MAX {
                let (u, ei) = self.bess_dis_edge_idx[z];
                let bf = self.adj[u][ei].flow.max(0.0);
                self.battery_discharged_mw[z] = bf;
                total_cost += bf * bess_dis_cost[z];
            }
            if self.unserved_edge_idx[z].0 != usize::MAX {
                let (u, ei) = self.unserved_edge_idx[z];
                let uf = self.adj[u][ei].flow.max(0.0);
                self.unserved_mw[z] = uf;
                total_cost += uf * voll_per_mwh[z];
            }
            // Prevent simultaneous charge and discharge in the same zone during Step 2.
            if self.battery_discharged_mw[z] <= 1e-11 {
                total_ch_cap += bess_ch_max_mw[z];
            }
        }
        for (idx, line) in lines.iter().enumerate() {
            if self.line_edge_idx[idx].0 != usize::MAX {
                let (u, ei) = self.line_edge_idx[idx];
                let f = self.adj[u][ei].flow.max(0.0);
                self.line_flows_mw[idx] = f;
                total_cost += f * line.wheeling_cost_per_mwh;
                self.rem_line_cap[idx] = (line.atc_mw - f).max(0.0);
            } else {
                self.rem_line_cap[idx] = 0.0;
            }
        }

        // Step 2: Route residual surplus generation into battery charging (local first,
        // then over residual tie-line capacity) at minimum wheeling cost; remainder is curtailed.
        if total_rem_gen > 1e-11 && total_ch_cap > 1e-11 {
            // First absorb local surplus in each zone before cross-zone wheeling.
            let mut rem_surplus = 0.0;
            let mut rem_ch = 0.0;
            for (z, rem_cap) in self.scratch.iter_mut().enumerate().take(z_cnt) {
                let eff_ch_max = if self.battery_discharged_mw[z] <= 1e-11 {
                    bess_ch_max_mw[z]
                } else {
                    0.0
                };
                let local_ch = self.rem_gen[z].min(eff_ch_max);
                self.battery_charged_mw[z] = local_ch;
                self.rem_gen[z] -= local_ch;
                *rem_cap = eff_ch_max - local_ch;
                rem_surplus += self.rem_gen[z];
                rem_ch += *rem_cap;
            }

            if rem_surplus > 1e-11 && rem_ch > 1e-11 {
                self.clear_graph();
                for z in 0..z_cnt {
                    let rem_c = self.scratch[z];
                    if self.rem_gen[z] > 1e-11 {
                        self.add_edge(source, z, self.rem_gen[z], 0.0);
                    }
                    if rem_c > 1e-11 {
                        self.bess_dis_edge_idx[z] = self.add_edge(z, sink, rem_c, 0.0);
                    } else {
                        self.bess_dis_edge_idx[z] = (usize::MAX, 0);
                    }
                }
                for (idx, line) in lines.iter().enumerate() {
                    if self.rem_line_cap[idx] > 1e-11 {
                        self.line_edge_idx[idx] = self.add_edge(
                            line.from_zone,
                            line.to_zone,
                            self.rem_line_cap[idx],
                            line.wheeling_cost_per_mwh,
                        );
                    } else {
                        self.line_edge_idx[idx] = (usize::MAX, 0);
                    }
                }
                let (_flow2, cost2) =
                    self.run_mcmf(source, sink, rem_surplus.min(rem_ch), Some(1e-6));
                total_cost += cost2;

                // Track cross-zone charged amounts and residual generation per zone.
                for z in 0..z_cnt {
                    if self.bess_dis_edge_idx[z].0 != usize::MAX {
                        let (u, ei) = self.bess_dis_edge_idx[z];
                        let extra_ch = self.adj[u][ei].flow.max(0.0);
                        self.battery_charged_mw[z] += extra_ch;
                    }
                }
                for idx in 0..lines.len() {
                    if self.line_edge_idx[idx].0 != usize::MAX {
                        let (u, ei) = self.line_edge_idx[idx];
                        let extra_f = self.adj[u][ei].flow.max(0.0);
                        self.line_flows_mw[idx] += extra_f;
                    }
                }
            }
        }

        // Compute exact zonal curtailment from flow balance:
        // eff_gen_z + hydro_dis_z + bess_dis_z + unserved_z + imports_z = eff_load_z + bess_ch_z + exports_z + curtailed_z
        let net_imports = &mut self.scratch;
        net_imports.fill(0.);
        for (idx, line) in lines.iter().enumerate() {
            let f = self.line_flows_mw[idx];
            net_imports[line.from_zone] -= f;
            net_imports[line.to_zone] += f;
        }
        for (z, &imp) in net_imports.iter().enumerate().take(z_cnt) {
            let supply = self.eff_gen[z]
                + self.hydro_dispatched_mw[z]
                + self.battery_discharged_mw[z]
                + self.unserved_mw[z]
                + imp;
            let demand = self.eff_load[z] + self.battery_charged_mw[z];
            self.curtailed_mw[z] = (supply - demand).max(0.0);
        }

        Ok(total_cost)
    }

    /// Exact bounded-variable revised simplex LP solver for multi-area dispatch with
    /// linear transmission losses `loss_rate > 0`.
    #[allow(clippy::too_many_arguments)]
    fn solve_lossy_simplex(
        &mut self,
        voll_per_mwh: &[f64],
        hydro_dis_max_mw: &[f64],
        hydro_cost: &[f64],
        bess_dis_max_mw: &[f64],
        bess_dis_cost: &[f64],
        bess_ch_max_mw: &[f64],
        lines: &[TransmissionLine],
    ) -> ResadeqResult<f64> {
        let z_cnt = self.n_zones;
        let Simplex {
            vars,
            a,
            x,
            at_upper,
            is_basic,
            basis,
            b_mat,
            pi,
            d,
        } = self
            .simplex
            .as_mut()
            .ok_or_else(|| ResadeqError::InvalidInput("missing lossy dispatch workspace".into()))?;
        vars.clear();
        x.fill(0.);
        at_upper.fill(false);
        is_basic.fill(false);
        for z in 0..z_cnt {
            vars.push((VarKind::Curtail(z), self.eff_gen[z], 0.0, 0.0));
            vars.push((
                VarKind::Unserved(z),
                self.eff_load[z],
                voll_per_mwh[z],
                voll_per_mwh[z],
            ));
            vars.push((
                VarKind::HydroDis(z),
                hydro_dis_max_mw[z].max(0.0),
                hydro_cost[z].max(5e-6),
                hydro_cost[z],
            ));
            vars.push((
                VarKind::BessDis(z),
                bess_dis_max_mw[z].max(0.0),
                bess_dis_cost[z].max(1e-5),
                bess_dis_cost[z],
            ));
            vars.push((VarKind::BessCh(z), bess_ch_max_mw[z].max(0.0), -1e-6, 0.0));
        }
        for (idx, line) in lines.iter().enumerate() {
            vars.push((
                VarKind::Line(idx),
                line.atc_mw.max(0.0),
                line.wheeling_cost_per_mwh,
                line.wheeling_cost_per_mwh,
            ));
        }

        for (j, &(kind, _, _, _)) in vars.iter().enumerate() {
            match kind {
                VarKind::Curtail(z) => a[j][z] = -1.0,
                VarKind::Unserved(z) => a[j][z] = 1.0,
                VarKind::HydroDis(z) => a[j][z] = 1.0,
                VarKind::BessDis(z) => a[j][z] = 1.0,
                VarKind::BessCh(z) => a[j][z] = -1.0,
                VarKind::Line(e) => {
                    a[j].fill(0.);
                    let l = &lines[e];
                    a[j][l.from_zone] = -1.0;
                    a[j][l.to_zone] = 1.0 - l.loss_rate;
                }
            }
        }

        for (z, slot) in basis.iter_mut().enumerate() {
            let rhs = self.eff_load[z] - self.eff_gen[z];
            if rhs >= 0.0 {
                let bv = 5 * z + 1;
                *slot = bv;
                is_basic[bv] = true;
                x[bv] = rhs;
            } else {
                let bv = 5 * z;
                *slot = bv;
                is_basic[bv] = true;
                x[bv] = -rhs;
            }
        }

        // Bounded-variable revised simplex loop.
        let mut converged = false;
        const TOL: f64 = 1e-11;

        for _iter in 0..5000 {
            for r in 0..z_cnt {
                for c in 0..z_cnt {
                    b_mat[c * z_cnt + r] = a[basis[c]][r];
                }
            }
            for (cost, &idx) in pi.iter_mut().zip(basis.iter()) {
                *cost = vars[idx].2;
            }
            solve_linear(z_cnt, b_mat, pi)?;

            let mut enter: Option<(usize, f64, bool)> = None;
            let mut best_improve = TOL;
            for (j, &(_, ub, cost, _)) in vars.iter().enumerate() {
                if is_basic[j] || ub <= 1e-12 {
                    continue;
                }
                let mut dot = 0.0;
                for r in 0..z_cnt {
                    dot += pi[r] * a[j][r];
                }
                let rc = cost - dot;
                if !at_upper[j] && rc < -best_improve {
                    best_improve = -rc;
                    enter = Some((j, rc, true));
                } else if at_upper[j] && rc > best_improve {
                    best_improve = rc;
                    enter = Some((j, rc, false));
                }
            }

            let Some((e_idx, _rc, from_lower)) = enter else {
                converged = true;
                break;
            };

            for r in 0..z_cnt {
                for c in 0..z_cnt {
                    b_mat[r * z_cnt + c] = a[basis[c]][r];
                }
            }
            d.copy_from_slice(&a[e_idx]);
            solve_linear(z_cnt, b_mat, d)?;

            let dir = if from_lower { 1.0 } else { -1.0 };
            let ub_e = vars[e_idx].1;
            let mut min_step = ub_e;
            let mut leave_pos: Option<(usize, bool)> = None;

            for r in 0..z_cnt {
                let bv = basis[r];
                let ub_b = vars[bv].1;
                let step_dir = dir * d[r];
                if step_dir > 1e-12 {
                    let step = x[bv] / step_dir;
                    if step < min_step - 1e-13 {
                        min_step = step;
                        leave_pos = Some((r, false));
                    }
                } else if step_dir < -1e-12 {
                    let step = (ub_b - x[bv]) / (-step_dir);
                    if step < min_step - 1e-13 {
                        min_step = step;
                        leave_pos = Some((r, true));
                    }
                }
            }

            min_step = min_step.max(0.0);
            for r in 0..z_cnt {
                x[basis[r]] -= dir * min_step * d[r];
            }
            if from_lower {
                x[e_idx] = min_step;
            } else {
                x[e_idx] = ub_e - min_step;
            }

            if let Some((l_row, leaves_to_upper)) = leave_pos {
                let l_idx = basis[l_row];
                is_basic[l_idx] = false;
                at_upper[l_idx] = leaves_to_upper;
                x[l_idx] = if leaves_to_upper { vars[l_idx].1 } else { 0.0 };
                basis[l_row] = e_idx;
                is_basic[e_idx] = true;
                at_upper[e_idx] = false;
            } else {
                at_upper[e_idx] = from_lower;
            }
        }

        if !converged {
            return Err(ResadeqError::NumericalError(
                "lossy dispatch iteration limit reached".into(),
            ));
        }
        let mut total_cost = 0.0;
        for (j, &(kind, _, _, true_cost)) in vars.iter().enumerate() {
            let val = x[j].max(0.0);
            match kind {
                VarKind::Curtail(z) => self.curtailed_mw[z] = val,
                VarKind::Unserved(z) => {
                    self.unserved_mw[z] = val;
                    total_cost += val * true_cost;
                }
                VarKind::HydroDis(z) => {
                    self.hydro_dispatched_mw[z] = val;
                    total_cost += val * true_cost;
                }
                VarKind::BessDis(z) => {
                    self.battery_discharged_mw[z] = val;
                    total_cost += val * true_cost;
                }
                VarKind::BessCh(z) => self.battery_charged_mw[z] = val,
                VarKind::Line(e) => {
                    self.line_flows_mw[e] = val;
                    total_cost += val * true_cost;
                }
            }
        }

        Ok(total_cost)
    }
}

fn solve_linear(n: usize, a: &mut [f64], b: &mut [f64]) -> ResadeqResult<()> {
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-12 {
            return Err(ResadeqError::NumericalError(
                "singular basis in lossy dispatch simplex".to_string(),
            ));
        }
        if piv != col {
            for c in col..n {
                a.swap(col * n + c, piv * n + c);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let f = a[r * n + col] / diag;
            a[r * n + col] = 0.0;
            for c in (col + 1)..n {
                a[r * n + c] -= f * a[col * n + c];
            }
            b[r] -= f * b[col];
        }
    }
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in (r + 1)..n {
            s -= a[r * n + c] * b[c];
        }
        b[r] = s / a[r * n + r];
    }
    Ok(())
}
