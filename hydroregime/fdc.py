# flow duration curves and the signatures taken from them

import numpy as np
import pandas as pd

from . import periods

EXCEEDANCE = (1, 5, 10, 20, 30, 50, 70, 80, 90, 95, 99)


def qname(p, unit):
    # Qx is the flow exceeded x% of the time (the hydrology convention), so Q10 is a high flow. Said in
    # full in every header, because it runs the opposite way to an ordinary percentile
    return f'Q{p}, exceeded {p}% of the time ({unit})'


def curve(q):
    # exceedance (%) against flow, Weibull plotting position
    v = np.sort(np.asarray(q, dtype=float)[np.isfinite(q)])[::-1]
    p = np.arange(1, v.size + 1) / (v.size + 1) * 100.0
    return pd.DataFrame({'Exceedance (%)': p, 'Flow': v})


def exceedance_flow(q, p):
    v = np.asarray(q, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 100.0 - p)) if v.size else np.nan


def exceedance_table(daily, unit, scheme=periods.DEFAULT_SCHEME):
    # Qx for the whole record, each month and each season
    d = periods.add_labels(daily, scheme=scheme)
    rows = [{'Period': 'Whole record', **{f'Q{p}': exceedance_flow(d['Q'], p) for p in EXCEEDANCE}}]
    for name in periods.season_order(scheme):
        g = d[d['Season'] == name]
        if len(g):
            rows.append({'Period': name, **{f'Q{p}': exceedance_flow(g['Q'], p) for p in EXCEEDANCE}})
    for m in range(1, 13):
        g = d[d['Month'] == m]
        if len(g):
            rows.append({'Period': periods.MONTHS[m - 1], **{f'Q{p}': exceedance_flow(g['Q'], p) for p in EXCEEDANCE}})
    out = pd.DataFrame(rows)
    out.columns = ['Period'] + [qname(p, unit) for p in EXCEEDANCE]
    return out


def signatures(q, zero_threshold=0.0):
    """Shape of the flow duration curve.

    mid-segment slope: between 33 and 66% exceedance, in natural log space (Sawicz et al. 2011).
    high and low segment shares: the share of total volume carried by the days in the top 2% and
    the bottom 30% of the curve (the segments of Yilmaz et al. 2008, expressed as shares).
    """
    v = np.asarray(q, dtype=float)
    v = v[np.isfinite(v)]
    q33, q66 = exceedance_flow(v, 33), exceedance_flow(v, 66)
    q10, q50, q90 = exceedance_flow(v, 10), exceedance_flow(v, 50), exceedance_flow(v, 90)
    slope = (np.log(q33) - np.log(q66)) / 0.33 if q33 > 0 and q66 > 0 else np.nan
    s = np.sort(v)[::-1]
    total = s.sum()
    n = s.size
    high = s[:max(int(np.ceil(0.02 * n)), 1)].sum() / total if total > 0 else np.nan
    low = s[int(np.floor(0.70 * n)):].sum() / total if total > 0 else np.nan
    return pd.DataFrame([
        ('Mid-segment slope (33 to 66% exceedance)', slope, 'Steeper means flashier, less storage. Blank when Q66 is zero.'),
        ('Share of volume in the top 2% of days', high, 'How much of the flow arrives in the biggest days.'),
        ('Share of volume in the lowest 30% of days', low, 'Low-flow contribution.'),
        ('Q90 / Q50', q90 / q50 if q50 > 0 else np.nan, 'Low-flow index: near 1 for groundwater-fed rivers.'),
        ('Q10 / Q90', q10 / q90 if q90 > 0 else np.nan, 'Range of daily flows. Blank when Q90 is zero.'),
        ('Time flowing (%)', 100.0 * np.mean(v > zero_threshold), 'Days above the no-flow threshold.'),
    ], columns=['Signature', 'Value', 'Meaning'])
