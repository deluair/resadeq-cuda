"""Independent NumPy implementation, vectorized across chronological years."""

import numpy as np


def simulate(residual, years, seed, block, power):
    counter = np.arange(years, dtype=np.uint32) * 8760
    soc = np.full(years, 4 * power, dtype=np.int32)
    totals = np.zeros((3, years), dtype=np.int32)
    days, hours, energy = totals
    threshold = np.full(years, 0xFFFFFFFF // 17, dtype=np.uint32)
    for t, load in enumerate(residual):
        if t % 24 == 0:
            before = hours.copy()
        x = (counter + t) ^ seed
        x = (x ^ (x >> 16)) * 0x7FEB352D
        x = (x ^ (x >> 15)) * 0x846CA68B
        down = (x ^ (x >> 16)) < threshold
        threshold = np.where(down, np.uint32(0xF8000000), np.uint32(0x800000))
        gap = load - np.logical_not(down).astype(np.int32) * block
        discharge = np.minimum(np.clip(gap, 0, power), soc)
        charge = np.minimum(np.clip(-gap, 0, power), 4 * power - soc)
        soc += charge - discharge
        energy += np.maximum(0, gap - discharge)
        hours += gap > discharge
        if t % 24 == 23:
            days += hours > before
    return totals.T
