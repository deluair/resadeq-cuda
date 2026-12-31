//! Hourly local-standard-time profiles in the six-column EIA extract format.
use crate::{AdequacySystem, ResadeqError::InvalidInput, ResadeqResult, Zone};

/// Demand and generation kept separately for empirical ELCC profiles.
pub struct Trace {
    /// Hourly demand (MW).
    pub demand: Vec<f64>,
    /// Hourly wind generation (MW).
    pub wind: Vec<f64>,
    /// Hourly solar generation (MW).
    pub solar: Vec<f64>,
}

impl Trace {
    /// Parse one complete non-leap year. Reconstruct a missing component only
    /// when the other component and total determine it uniquely.
    pub fn parse(text: &str) -> ResadeqResult<Self> {
        let mut lines = text.trim_start_matches('\u{feff}').lines();
        if lines.next() != Some("hour_idx,lst_timestamp,demand_mw,wind_mw,solar_mw,vre_mw") {
            return Err(InvalidInput(
                "expected hour_idx,lst_timestamp,demand_mw,wind_mw,solar_mw,vre_mw".into(),
            ));
        }
        let mut out = Self {
            demand: Vec::with_capacity(8760),
            wind: Vec::with_capacity(8760),
            solar: Vec::with_capacity(8760),
        };
        let mut year = None;
        for (month, days) in [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            .into_iter()
            .enumerate()
        {
            for day in 1..=days {
                for hour in 0..24 {
                    let i = out.demand.len();
                    let bad = || {
                        InvalidInput(format!(
                            "CSV row {}: invalid chronology, missing or inconsistent MW",
                            i + 2
                        ))
                    };
                    let mut cols = lines.next().ok_or_else(bad)?.split(',').map(str::trim);
                    if cols.next().and_then(|x| x.parse().ok()) != Some(i) {
                        return Err(bad());
                    }
                    let stamp = cols.next().ok_or_else(bad)?;
                    let y = *year.get_or_insert(
                        stamp
                            .get(..4)
                            .and_then(|s| s.parse::<u32>().ok())
                            .ok_or_else(bad)?,
                    );
                    if y < 1000
                        || (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0))
                        || stamp != format!("{y}-{:02}-{day:02} {hour:02}:00", month + 1)
                    {
                        return Err(bad());
                    }
                    let mut mw = || -> ResadeqResult<Option<f64>> {
                        let s = cols.next().ok_or_else(bad)?;
                        if s.is_empty()
                            || s.eq_ignore_ascii_case("nan")
                            || s.eq_ignore_ascii_case("na")
                            || s.eq_ignore_ascii_case("null")
                        {
                            return Ok(None);
                        }
                        let x = s.parse::<f64>().map_err(|_| bad())?;
                        if !x.is_finite() || x < 0.0 {
                            return Err(bad());
                        }
                        Ok(Some(x))
                    };
                    let d = mw()?.ok_or_else(bad)?;
                    let (w, s, v) = (mw()?, mw()?, mw()?);
                    let (w, s) = match (w, s, v) {
                        (Some(w), Some(s), _) => (w, s),
                        (Some(w), None, Some(v)) => (w, v - w),
                        (None, Some(s), Some(v)) => (v - s, s),
                        _ => return Err(bad()),
                    };
                    if cols.next().is_some()
                        || w < 0.0
                        || s < 0.0
                        || !(w + s).is_finite()
                        || v.is_some_and(|x| (x - (w + s)).abs() > 1e-6)
                    {
                        return Err(bad());
                    }
                    out.demand.push(d);
                    out.wind.push(w);
                    out.solar.push(s);
                }
            }
        }
        if lines.next().is_some() {
            return Err(InvalidInput("unexpected rows after end of year".into()));
        }
        Ok(out)
    }

    /// Build a single-area scenario with a fixed capacity offset.
    pub fn system(&self, firm_capacity_mw: f64) -> AdequacySystem {
        let renewable_mw = self
            .wind
            .iter()
            .zip(&self.solar)
            .map(|(w, s)| w + s)
            .collect();
        AdequacySystem {
            hours_per_year: self.demand.len(),
            zones: vec![Zone {
                id: "trace".into(),
                voll_per_mwh: 10000.,
                firm_capacity_mw,
                load_mw: self.demand.clone(),
                renewable_mw,
                temperature_c: None,
            }],
            thermal_units: vec![],
            storage_units: vec![],
            hydro_units: vec![],
            failure_clusters: vec![],
            lines: vec![],
            weather_years: vec![],
        }
    }
}
