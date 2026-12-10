# water years, seasons and longer periods.
#
# conventions:
#   water year label: the calendar year the water year STARTS in. With a September start,
#                     Sep 2024 to Aug 2025 is water year 2024.
#   season label:     the calendar year the season starts in, so (southern) Summer 2024 is Dec 2024 to
#                     Feb 2025 and Wet 2024 is Nov 2024 to Apr 2025.
#   seasons:          a preset for either hemisphere or the wet-dry tropics, or the user's own: names and
#                     the month each starts in (see from_starts).
#   partial periods:  left out. A water year, season or month is reported only when the record
#                     covers all of it (as the BoM Hydrologic Reference Stations do).

import calendar

import numpy as np
import pandas as pd

MONTHS = list(calendar.month_abbr)[1:]

SEASON_SCHEMES = {
    'Southern Hemisphere (Summer = Dec to Feb)': {'Summer': [12, 1, 2], 'Autumn': [3, 4, 5], 'Winter': [6, 7, 8],
                                                  'Spring': [9, 10, 11]},
    'Northern Hemisphere (Winter = Dec to Feb)': {'Winter': [12, 1, 2], 'Spring': [3, 4, 5], 'Summer': [6, 7, 8],
                                                  'Autumn': [9, 10, 11]},
    'Wet and dry, southern tropics (Wet = Nov to Apr)': {'Wet': [11, 12, 1, 2, 3, 4], 'Dry': [5, 6, 7, 8, 9, 10]},
}
DEFAULT_SCHEME = 'Southern Hemisphere (Summer = Dec to Feb)'


def water_year(dates, start_month=9):
    d = pd.DatetimeIndex(dates)
    return np.where(d.month >= start_month, d.year, d.year - 1)


def water_year_day(dates, start_month=9):
    # day of the water year, 1 on the first day
    d = pd.DatetimeIndex(dates)
    wy = water_year(d, start_month)
    start = pd.to_datetime({'year': wy, 'month': start_month, 'day': 1})
    return (d - pd.DatetimeIndex(start)).days.to_numpy() + 1


def from_starts(names, start_months):
    """Seasons from their names and the month each starts in.

    Each season runs from its start month to the month before the next season starts, so the year
    is always covered once. The order given is the order they are reported in.
    """
    names = [str(n).strip() for n in names]
    starts = [int(m) for m in start_months]
    if len(names) < 2:
        raise ValueError('Give at least two seasons.')
    if len(set(names)) < len(names) or any(not n for n in names):
        raise ValueError('Give each season a different name.')
    if len(set(starts)) < len(starts):
        raise ValueError('Two seasons start in the same month.')
    if any(m < 1 or m > 12 for m in starts):
        raise ValueError('Start months run from 1 to 12.')
    by_start = sorted(starts)
    out = {}
    for n, m in zip(names, starts):
        nxt = by_start[(by_start.index(m) + 1) % len(by_start)]
        length = (nxt - m) % 12 or 12
        out[n] = [((m - 1 + i) % 12) + 1 for i in range(length)]
    return out


def resolve(scheme):
    # a preset name, or a dict of {season name: [months]} as from_starts makes
    return scheme if isinstance(scheme, dict) else SEASON_SCHEMES[scheme]


def span_text(months):
    # [12, 1, 2] -> 'Dec to Feb'
    return MONTHS[months[0] - 1] + (f' to {MONTHS[months[-1] - 1]}' if len(months) > 1 else '')


def describe(scheme):
    # 'Summer: Dec to Feb; Autumn: Mar to May ...'
    return '; '.join(f'{n}: {span_text(ms)}' for n, ms in resolve(scheme).items())


def season_labels(dates, scheme=DEFAULT_SCHEME):
    months = resolve(scheme)
    of_month = {m: name for name, ms in months.items() for m in ms}
    d = pd.DatetimeIndex(dates)
    name = np.array([of_month[m] for m in d.month])
    first = np.array([months[n][0] for n in name])
    # a season that wraps the new year belongs to the year of its first month
    year = np.where(d.month < first, d.year - 1, d.year)
    return name, year


def season_order(scheme=DEFAULT_SCHEME):
    return list(resolve(scheme))


def add_labels(daily, start_month=9, scheme=DEFAULT_SCHEME):
    # adds WaterYear, Season, SeasonYear, Year and Month to a frame with a Date column
    out = daily.copy()
    d = pd.DatetimeIndex(out['Date'])
    out['WaterYear'] = water_year(d, start_month)
    out['Season'], out['SeasonYear'] = season_labels(d, scheme)
    out['Year'] = d.year
    out['Month'] = d.month
    return out


def complete_water_years(daily, start_month=9):
    first, last = daily['Date'].min(), daily['Date'].max()
    years = []
    for y in np.unique(water_year(daily['Date'], start_month)):
        s = pd.Timestamp(year=int(y), month=start_month, day=1)
        e = s + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        if s >= first and e <= last:
            years.append(int(y))
    return years


def complete_seasons(daily, scheme=DEFAULT_SCHEME):
    months = resolve(scheme)
    first, last = daily['Date'].min(), daily['Date'].max()
    name, year = season_labels(daily['Date'], scheme)
    keep = set()
    for n, y in set(zip(name, year)):
        s = pd.Timestamp(year=int(y), month=months[n][0], day=1)
        e = s + pd.DateOffset(months=len(months[n])) - pd.Timedelta(days=1)
        if s >= first and e <= last:
            keep.add((n, int(y)))
    return keep


def complete_months(daily):
    first, last = daily['Date'].min(), daily['Date'].max()
    d = pd.DatetimeIndex(daily['Date'])
    keep = set()
    for y, m in set(zip(d.year, d.month)):
        s = pd.Timestamp(year=int(y), month=int(m), day=1)
        e = s + pd.DateOffset(months=1) - pd.Timedelta(days=1)
        if s >= first and e <= last:
            keep.add((int(y), int(m)))
    return keep


def period_of(years, length=10, anchor='decade'):
    # groups water years into blocks. anchor 'decade' gives 1970-1979, 1980-1989 ...;
    # 'record' starts the first block at the first year
    years = np.asarray(years, dtype=int)
    if len(years) == 0:
        return np.array([], dtype=object)
    base = (years.min() // 10) * 10 if anchor == 'decade' else years.min()
    start = base + ((years - base) // length) * length
    return np.array([f'{s}-{s + length - 1}' for s in start], dtype=object)
