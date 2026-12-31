#!/usr/bin/env python3
"""Vectorized NumPy sequential chronological Monte Carlo baseline for IEEE RTS-79 (10,000 yrs x 8,760h)."""

import argparse
import json
import math

import numpy as np


def build_rts79_load(peak_mw: float = 2850.0) -> np.ndarray:
    h = np.arange(8760, dtype=np.int64)
    day = h // 24
    hod = h % 24
    dow = day % 7
    week = np.minimum(day // 7, 51)

    seasonal = np.where(
        (week >= 46) | (week <= 5),
        0.94 + 0.06 * np.abs(np.cos((week - 50.0) / 6.0)),
        np.where(
            (week >= 21) & (week <= 33),
            0.84 + 0.11 * np.exp(-(((week - 27.0) / 4.5) ** 2)),
            0.70 + 0.10 * np.cos(week * (2.0 * math.pi) / 52.0),
        ),
    )
    day_factor = np.where(
        dow < 5,
        1.0 - 0.015 * np.abs(dow - 2.0),
        np.where(dow == 5, 0.81, 0.77),
    )
    diurnal = np.minimum(
        1.0,
        0.64
        + 0.21 * np.exp(-(((hod - 10.5) / 3.8) ** 2))
        + 0.36 * np.exp(-(((hod - 18.5) / 2.9) ** 2)),
    )
    load = np.minimum(peak_mw, peak_mw * seasonal * day_factor * diurnal)
    load *= peak_mw / np.max(load)
    return load


def simulate_rts79_numpy(n_years: int, seed: int = 20261231) -> dict:
    specs = [
        (5, 12.0, 2940.0, 60.0),
        (4, 20.0, 450.0, 50.0),
        (6, 50.0, 1980.0, 20.0),
        (4, 76.0, 1960.0, 40.0),
        (3, 100.0, 1200.0, 50.0),
        (4, 155.0, 960.0, 40.0),
        (3, 197.0, 950.0, 50.0),
        (1, 350.0, 1150.0, 100.0),
        (2, 400.0, 1100.0, 150.0),
    ]
    caps = []
    p_fail = []
    p_rep = []
    eford = []
    for cnt, cap, mttf, mttr in specs:
        lam = 1.0 / mttf
        mu = 1.0 / mttr
        rate = lam + mu
        f = lam / rate
        dec = 1.0 - math.exp(-rate)
        pf = f * dec
        pr = (1.0 - f) * dec
        for _ in range(cnt):
            caps.append(cap)
            p_fail.append(pf)
            p_rep.append(pr)
            eford.append(f)

    caps_arr = np.array(caps, dtype=np.float64)
    pf_arr = np.array(p_fail, dtype=np.float64)
    pr_arr = np.array(p_rep, dtype=np.float64)
    eford_arr = np.array(eford, dtype=np.float64)
    load = build_rts79_load(2850.0)

    rng = np.random.default_rng(seed)
    batch_size = min(200, n_years)
    n_units = len(caps)
    hours = 8760

    total_lole_any = 0.0
    total_lolh = 0.0
    total_eue = 0.0

    for start in range(0, n_years, batch_size):
        bs = min(batch_size, n_years - start)
        # state: 1 = online, 0 = forced out
        state = (rng.random((bs, n_units)) >= eford_arr[None, :]).astype(np.bool_)
        gen_yr = np.empty((bs, hours), dtype=np.float64)
        for h in range(hours):
            if h > 0:
                u = rng.random((bs, n_units))
                to_out = state & (u < pf_arr[None, :])
                to_on = (~state) & (u < pr_arr[None, :])
                state = (state & (~to_out)) | to_on
            gen_yr[:, h] = state @ caps_arr

        deficit = np.maximum(0.0, load[None, :] - gen_yr)
        lol_mask = deficit > 1e-6
        total_lolh += float(np.sum(lol_mask))
        total_eue += float(np.sum(deficit))
        daily_lol = np.any(lol_mask.reshape(bs, 365, 24), axis=2)
        total_lole_any += float(np.sum(daily_lol))

    return {
        "n_years": n_years,
        "lole_daily_any_hour": total_lole_any / n_years,
        "lolh_hours_per_yr": total_lolh / n_years,
        "eue_mwh_per_yr": total_eue / n_years,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=10000)
    args = parser.parse_args()
    res = simulate_rts79_numpy(args.years)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
