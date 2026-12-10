# optional rainfall: runoff coefficient, elasticity of flow to rainfall, and the lag between the
# rain and the flow seasons. Needs a catchment area to put flow in mm.
#
# Sankarasubramanian, A., Vogel, R.M., Limbrunner, J.F. (2001). Climate elasticity of streamflow
#   in the United States. Water Resources Research 37(6), 1771-1781.

import numpy as np
import pandas as pd

from . import periods
from .regime import flow_onset


def align(daily, rain_dates, rain_mm):
    # daily rainfall (mm) on the flow's dates; NaN where there is none
    r = pd.Series(np.asarray(rain_mm, dtype=float), index=pd.DatetimeIndex(rain_dates).normalize())
    r = r.groupby(level=0).mean()
    return r.reindex(pd.DatetimeIndex(daily['Date'])).to_numpy()


def annual(daily, rain, start_month=9):
    # rain: daily mm aligned with daily. Years with any missing rain are left out
    d = periods.add_labels(daily, start_month)
    d['Rain'] = rain
    rows = []
    for y in periods.complete_water_years(daily, start_month):
        g = d[d['WaterYear'] == y]
        if g['Rain'].isna().any():
            continue
        rows.append({'WaterYear': y, 'Rainfall (mm)': g['Rain'].sum()})
    return pd.DataFrame(rows)


def elasticity(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    ok = np.isfinite(p) & np.isfinite(q)
    p, q = p[ok], q[ok]
    if p.size < 5 or p.mean() <= 0 or q.mean() <= 0:
        return np.nan
    dp = p - p.mean()
    k = np.abs(dp) > 1e-9
    return float(np.median((q[k] - q.mean()) / dp[k] * p.mean() / q.mean()))


def onset_lag(daily, rain, start_month=9):
    r = daily[['Date']].copy()
    r['Q'] = rain
    r['Interpolated'] = 0.0
    r = r.dropna()
    ro, fo = flow_onset(r, start_month), flow_onset(daily, start_month)
    if ro.empty or fo.empty:
        return pd.DataFrame()
    m = ro.merge(fo, on='WaterYear', suffixes=(' (rain)', ' (flow)'))
    m['Onset lag (days)'] = m['Onset day of water year (flow)'] - m['Onset day of water year (rain)']
    return m[['WaterYear', 'Onset date (rain)', 'Onset date (flow)', 'Onset lag (days)']]
