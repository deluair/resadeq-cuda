# Hourly grid profiles, calendar 2025

VERIFIED 2026-12-31 against US Energy Information Administration Form EIA-930
[January–June](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv)
and [July–December](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv)
balance files. SHA-256 of those downloads in order

```
fac4bb991dfa1dab3b4b35300ccab54ac99be13a40ce91954db8ddafb2816242
1146158b972439db7c7f4cc7d0491e07644ddbf244d03b8ecb44cb2c833d10f1
```

Byte copies of the supplied December 25, 2026 staging snapshot in
`/tmp/sota-data/`. The staging date is the file modification date.
The original extraction date is unrecorded.

| File | EIA authority | Data rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| ercot_hourly_2025.csv | ERCO | 8760 | 6 | 7ff15391e0ea0ff50f24298d3a98f6972095cd49f5e2ae492b4737e8905de84b |
| pjm_hourly_2025.csv | PJM | 8760 | 6 | 3371983e72c79b7cb89eba35afe283fd5b2a920195d5895cc5626bee0bb9aa17 |

For each authority, convert UTC Time at End of Hour to the beginning
of the hour in fixed local standard time (UTC−6 for ERCO, UTC−5 for PJM).
`hour_idx` counts from zero and `lst_timestamp` runs from January 1 00:00
through December 31 23:00. Match `demand_mw`, `wind_mw` and `solar_mw`
to adjusted demand and adjusted net generation from wind and solar
without integrated battery storage. All populated source cells match.
The staging files linearly interpolate missing adjusted values between
the nearest populated hours in each series, ERCOT indices 8112–8135
(December 5) and PJM index 7343 (November 2 at 23:00).
`vre_mw` is wind plus solar. Each row spans one hour, so summing MW
times one hour yields MWh. These series contain no outage observations.
