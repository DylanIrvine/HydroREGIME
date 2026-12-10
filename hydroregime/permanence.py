# flow permanence: perennial, intermittent or ephemeral, year by year and by decade (or another
# block of years).
#
# definitions vary between authors and agencies, so both cut-offs are the user's:
#   no-flow day:  daily flow at or below the no-flow threshold (0 is strict; a small positive value
#                 allows for gauges that never read exactly zero)
#   perennial:    no more than `perennial_max` no-flow days a year on average
#   ephemeral:    flowing on no more than `ephemeral_max_flow_pct` % of days
#   intermittent: everything in between
# a block of years is classed on its mean number of no-flow days per year. The share of single
# years in each class is given alongside, because a mean can hide a decade of mixed years.

import numpy as np
import pandas as pd

from . import periods, regime

PERENNIAL, INTERMITTENT, EPHEMERAL = 'Perennial', 'Intermittent', 'Ephemeral'


def classify(no_flow_days, days_in_year, perennial_max=5.0, ephemeral_max_flow_pct=20.0):
    flowing_pct = 100.0 * (days_in_year - no_flow_days) / days_in_year
    if no_flow_days <= perennial_max:
        return PERENNIAL
    if flowing_pct <= ephemeral_max_flow_pct:
        return EPHEMERAL
    return INTERMITTENT


def by_year(daily, start_month=9, zero_threshold=0.0, perennial_max=5.0, ephemeral_max_flow_pct=20.0):
    d = periods.add_labels(daily, start_month)
    years = periods.complete_water_years(daily, start_month)
    ctf = regime.spells(daily['Date'], daily['Q'], zero_threshold, above=False)
    ctf['WaterYear'] = periods.water_year(ctf['Start'], start_month) if len(ctf) else []
    rows = []
    for y in years:
        g = d[d['WaterYear'] == y]
        n0 = int((g['Q'] <= zero_threshold).sum())
        sp = ctf[ctf['WaterYear'] == y] if len(ctf) else ctf
        rows.append({'WaterYear': y, 'No-flow days': n0, 'Flowing (%)': 100.0 * (len(g) - n0) / len(g),
                     'No-flow spells': len(sp), 'Longest no-flow spell (days)': int(sp['Duration (days)'].max()) if len(sp) else 0,
                     'Class': classify(n0, len(g), perennial_max, ephemeral_max_flow_pct),
                     'PercentInterpolated': 100.0 * g['Interpolated'].mean()})
    return pd.DataFrame(rows)


def by_period(yearly, length=10, anchor='decade', perennial_max=5.0, ephemeral_max_flow_pct=20.0, min_years=5):
    if yearly.empty:
        return pd.DataFrame()
    y = yearly.copy()
    y['Period'] = periods.period_of(y['WaterYear'], length, anchor)
    rows = []
    for p, g in y.groupby('Period', sort=False):
        mean0 = g['No-flow days'].mean()
        row = {'Period': p, 'Complete years': len(g), 'Mean no-flow days per year': mean0,
               'Most no-flow days in a year': g['No-flow days'].max(),
               'Longest no-flow spell (days)': g['Longest no-flow spell (days)'].max(),
               'Class': classify(mean0, 365.25, perennial_max, ephemeral_max_flow_pct)}
        for c in (PERENNIAL, INTERMITTENT, EPHEMERAL):
            row[f'{c} years'] = int((g['Class'] == c).sum())
        row['PercentInterpolated'] = g['PercentInterpolated'].mean()
        row['Note'] = f'only {len(g)} complete years' if len(g) < min_years else ''
        rows.append(row)
    return pd.DataFrame(rows)


def whole_record(yearly, perennial_max=5.0, ephemeral_max_flow_pct=20.0):
    if yearly.empty:
        return None
    return classify(yearly['No-flow days'].mean(), 365.25, perennial_max, ephemeral_max_flow_pct)
