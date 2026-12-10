# water year, seasonal and monthly summaries, in the style of the BoM Hydrologic Reference
# Stations (complete periods only, exceedance percentiles), plus the day-of-year envelope,
# cumulative flow and the timing of annual flow.
#
# percentiles follow the exceedance convention: Q10 is the flow exceeded 10% of the time (the
# 90th percentile of the values), Q90 the flow exceeded 90% of the time.
#
# every table carries PercentInterpolated, the share of days in that period that came from
# filling a gap. A whole-record figure can't tell a year that is 2% interpolated from one that is 80%.

import numpy as np
import pandas as pd

from . import periods, units
from .fdc import qname


def volume_ml(daily, unit):
    # volume per day in ML
    return units.to_mld(daily['Q'].to_numpy(), unit)


def _exceed(v, p):
    return float(np.percentile(v, 100.0 - p))


def annual(daily, unit, start_month=9, area_km2=None, zero_threshold=0.0, baseflow=None):
    """One row per complete water year.

    baseflow: optional {name: daily baseflow array} for BFI columns.
    """
    d = periods.add_labels(daily, start_month)
    d['ML'] = volume_ml(daily, unit)
    for name, b in (baseflow or {}).items():
        d[f'_b_{name}'] = units.to_mld(b, unit)
    rows = []
    for wy in periods.complete_water_years(daily, start_month):
        g = d[d['WaterYear'] == wy]
        q = g['Q'].to_numpy()
        row = {'WaterYear': wy, 'Days': len(g), 'Volume (GL)': g['ML'].sum() / 1000.0,
               f'Mean ({unit})': q.mean(), f'Median ({unit})': np.median(q),
               f'Minimum ({unit})': q.min(), f'Maximum ({unit})': q.max(),
               'Date of maximum': g['Date'].iloc[int(np.argmax(q))],
               qname(10, unit): _exceed(q, 10), qname(50, unit): _exceed(q, 50), qname(90, unit): _exceed(q, 90),
               'No-flow days': int((q <= zero_threshold).sum())}
        if area_km2:
            row['Runoff (mm)'] = g['ML'].sum() / area_km2
        for name in (baseflow or {}):
            tot = g['ML'].sum()
            row[f'BFI {name}'] = g[f'_b_{name}'].sum() / tot if tot > 0 else np.nan
        row['PercentInterpolated'] = 100.0 * g['Interpolated'].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        mean_v = out['Volume (GL)'].mean()
        out['Anomaly (GL)'] = out['Volume (GL)'] - mean_v
    return out


def seasonal(daily, unit, scheme=periods.DEFAULT_SCHEME, area_km2=None):
    d = periods.add_labels(daily, scheme=scheme)
    d['ML'] = volume_ml(daily, unit)
    keep = periods.complete_seasons(daily, scheme)
    rows = []
    for (season, year), g in d.groupby(['Season', 'SeasonYear']):
        if (season, int(year)) not in keep:
            continue
        row = {'SeasonYear': int(year), 'Season': season, 'Days': len(g), 'Volume (ML)': g['ML'].sum(),
               f'Mean ({unit})': g['Q'].mean(), f'Median ({unit})': g['Q'].median()}
        if area_km2:
            row['Runoff (mm)'] = g['ML'].sum() / area_km2
        row['PercentInterpolated'] = 100.0 * g['Interpolated'].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out['Anomaly (ML)'] = out['Volume (ML)'] - out.groupby('Season')['Volume (ML)'].transform('mean')
        out['Season'] = pd.Categorical(out['Season'], periods.season_order(scheme), ordered=True)
        out = out.sort_values(['SeasonYear', 'Season']).reset_index(drop=True)
    return out


def monthly(daily, unit, area_km2=None):
    d = periods.add_labels(daily)
    d['ML'] = volume_ml(daily, unit)
    keep = periods.complete_months(daily)
    rows = []
    for (y, m), g in d.groupby(['Year', 'Month']):
        if (int(y), int(m)) not in keep:
            continue
        row = {'Year': int(y), 'Month': int(m), 'MonthName': periods.MONTHS[int(m) - 1], 'Volume (ML)': g['ML'].sum(),
               f'Mean ({unit})': g['Q'].mean(), f'Median ({unit})': g['Q'].median()}
        if area_km2:
            row['Runoff (mm)'] = g['ML'].sum() / area_km2
        row['PercentInterpolated'] = 100.0 * g['Interpolated'].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out['Anomaly (ML)'] = out['Volume (ML)'] - out.groupby('Month')['Volume (ML)'].transform('mean')
    return out


def distribution(table, by, value, order=None):
    # five-number summary (plus mean) of value grouped by `by`: the numbers behind a box plot
    rows = []
    for key, g in table.groupby(by, observed=True):
        v = g[value].dropna().to_numpy()
        if v.size == 0:
            continue
        rows.append({by: key, 'N': v.size, 'Minimum': v.min(), 'P25': np.percentile(v, 25),
                     'Median': np.median(v), 'Mean': v.mean(), 'P75': np.percentile(v, 75), 'Maximum': v.max()})
    out = pd.DataFrame(rows)
    if order is not None and len(out):
        out[by] = pd.Categorical(out[by], order, ordered=True)
        out = out.sort_values(by)
    return out.reset_index(drop=True)


def day_of_year_envelope(daily, start_month=9, percentiles=(5, 25, 50, 75, 95)):
    # percentiles of flow on each day of the water year across all complete water years
    d = periods.add_labels(daily, start_month)
    d = d[d['WaterYear'].isin(periods.complete_water_years(daily, start_month))]
    d['Day'] = periods.water_year_day(d['Date'], start_month)
    d = d[d['Day'] <= 365]          # the 366th day of leap years is left out
    g = d.groupby('Day')['Q']
    out = pd.DataFrame({'DayOfWaterYear': np.arange(1, 366)})
    for p in percentiles:
        out[f'P{p}'] = g.quantile(p / 100.0).reindex(out['DayOfWaterYear']).to_numpy()
    out['Mean'] = g.mean().reindex(out['DayOfWaterYear']).to_numpy()
    return out


def timing_of_flow(daily, unit, start_month=9, fractions=(0.25, 0.5, 0.75)):
    # the day of each water year by which 25, 50 and 75% of that year's volume has passed
    d = periods.add_labels(daily, start_month)
    d['ML'] = volume_ml(daily, unit)
    rows = []
    for wy in periods.complete_water_years(daily, start_month):
        g = d[d['WaterYear'] == wy]
        c = np.cumsum(g['ML'].to_numpy())
        if c[-1] <= 0:
            continue
        row = {'WaterYear': wy}
        for f in fractions:
            i = min(int(np.searchsorted(c, f * c[-1])), len(g) - 1)
            row[f'Day of {int(f * 100)}% of flow'] = i + 1
            row[f'Date of {int(f * 100)}% of flow'] = g['Date'].iloc[i]
        rows.append(row)
    return pd.DataFrame(rows)


def cumulative(daily, unit, start_month=9):
    # cumulative volume (GL) through each complete water year, day by day (for the plot)
    d = periods.add_labels(daily, start_month)
    d['ML'] = volume_ml(daily, unit)
    d = d[d['WaterYear'].isin(periods.complete_water_years(daily, start_month))]
    d['Day'] = periods.water_year_day(d['Date'], start_month)
    d['Cumulative (GL)'] = d.groupby('WaterYear')['ML'].cumsum() / 1000.0
    return d[['WaterYear', 'Day', 'Date', 'Cumulative (GL)']]


def record_summary(daily, unit, start_month=9, area_km2=None, ann=None):
    q = daily['Q'].to_numpy()
    years = periods.complete_water_years(daily, start_month)
    items = [('First day', daily['Date'].iloc[0].date()), ('Last day', daily['Date'].iloc[-1].date()),
             ('Days', len(daily)), ('Complete water years', len(years)),
             ('Interpolated days (%)', 100.0 * daily['Interpolated'].mean()),
             (f'Mean daily flow ({unit})', q.mean()), (f'Median daily flow ({unit})', np.median(q)),
             (qname(10, unit), _exceed(q, 10)), (qname(50, unit), _exceed(q, 50)), (qname(90, unit), _exceed(q, 90)),
             (f'Highest daily flow ({unit})', q.max()), (f'Lowest daily flow ({unit})', q.min())]
    if ann is not None and len(ann):
        v = ann['Volume (GL)']
        items += [('Mean annual volume (GL)', v.mean()), ('Median annual volume (GL)', v.median()),
                  ('CV of annual volume', v.std(ddof=1) / v.mean() if v.mean() > 0 else np.nan)]
        if area_km2:
            items.append(('Mean annual runoff (mm)', ann['Runoff (mm)'].mean()))
    return pd.DataFrame(items, columns=['Statistic', 'Value'])
