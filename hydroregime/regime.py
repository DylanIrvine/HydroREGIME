# the ecological flow regime: magnitude, frequency, duration, timing and rate of change
# (Richter et al. 1996; Poff et al. 1997), spells and pulses, predictability, and the IHA and
# MAG7 index sets.
#
# references
#   Richter, B.D., Baumgartner, J.V., Powell, J., Braun, D.P. (1996). A method for assessing
#     hydrologic alteration within ecosystems. Conservation Biology 10(4), 1163-1174.
#   The Nature Conservancy (2009). Indicators of Hydrologic Alteration version 7.1 user's manual.
#   Archfield, S.A., Kennen, J.G., Carlisle, D.M., Wolock, D.M. (2014). An objective and
#     parsimonious approach for classifying natural flow regimes at a continental scale. River
#     Research and Applications 30(9), 1166-1183.
#   Colwell, R.K. (1974). Predictability, constancy and contingency of periodic phenomena.
#     Ecology 55(5), 1148-1153.
#   Baker, D.B., Richards, R.P., Loftus, T.T., Kramer, J.W. (2004). A new flashiness index.
#     JAWRA 40(2), 503-522.
#   Clausen, B., Biggs, B.J.F. (2000). Flow variables for ecological studies in temperate
#     streams: groupings based on covariance. Journal of Hydrology 237, 184-197.
#   Liebmann, B., Marengo, J.A. (2001). Interannual variability of the rainy season and rainfall
#     in the Brazilian Amazon Basin. Journal of Climate 14, 4308-4318.

import numpy as np
import pandas as pd

from . import periods, units

DAYS_IN_YEAR = 365.25
WINDOWS = (1, 3, 7, 30, 90)


def _runs(flag):
    flag = np.asarray(flag).astype(int)
    tr = np.diff(np.concatenate(([0], flag, [0])))
    return list(zip(np.where(tr == 1)[0], np.where(tr == -1)[0] - 1))


# %% thresholds
HIGH_DEFS = ['Exceedance flow (Qx)', 'Multiple of the median', 'A flow I enter']
LOW_DEFS = ['Exceedance flow (Qx)', 'Fraction of the median', 'A flow I enter']


def threshold(q, how, value):
    # how: 'Exceedance flow (Qx)' with value x in %, 'Multiple of the median' / 'Fraction of the
    # median' with value the multiplier, or 'A flow I enter'
    v = np.asarray(q, dtype=float)
    v = v[np.isfinite(v)]
    if how.startswith('Exceedance'):
        return float(np.percentile(v, 100.0 - value))
    if 'median' in how:
        return float(value * np.median(v))
    return float(value)


# %% spells
def spells(dates, q, level, above=True, merge_gap_days=0, min_days=1, unit='ML/d'):
    """Every spell above (or at and below) a flow level.

    Spells separated by merge_gap_days or fewer are joined into one, which is the usual
    independence rule for flood events. Spells shorter than min_days are dropped.
    Volume is the volume above the level (high spells) or the deficit below it (low spells), in ML.
    """
    dates = pd.DatetimeIndex(dates)
    q = np.asarray(q, dtype=float)
    flag = q > level if above else q <= level
    runs = _runs(flag)
    if merge_gap_days > 0 and runs:
        merged = [list(runs[0])]
        for s, e in runs[1:]:
            if s - merged[-1][1] - 1 <= merge_gap_days:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        runs = [tuple(r) for r in merged]
    rows = []
    ml = units.to_mld(q, unit)
    level_ml = float(units.to_mld(np.array([level]), unit)[0])
    for s, e in runs:
        n = int(e - s + 1)
        if n < min_days:
            continue
        seg = q[s:e + 1]
        i = int(np.argmax(seg) if above else np.argmin(seg))
        vol = np.sum(np.clip(ml[s:e + 1] - level_ml, 0, None)) if above else np.sum(np.clip(level_ml - ml[s:e + 1], 0, None))
        rows.append({'Start': dates[s], 'End': dates[e], 'Duration (days)': n,
                     ('Peak' if above else 'Lowest'): seg[i], ('Date of peak' if above else 'Date of lowest'): dates[s + i],
                     ('Volume above level (ML)' if above else 'Deficit below level (ML)'): vol,
                     'Touches record start': s == 0, 'Touches record end': e == len(q) - 1})
    cols = ['Start', 'End', 'Duration (days)', 'Peak' if above else 'Lowest',
            'Date of peak' if above else 'Date of lowest',
            'Volume above level (ML)' if above else 'Deficit below level (ML)', 'Touches record start',
            'Touches record end']
    return pd.DataFrame(rows, columns=cols)


def annual_spell_stats(events, years, start_month=9, prefix=''):
    # per water year: count, mean and longest duration, total days. A spell belongs to the year it starts in
    out = pd.DataFrame({'WaterYear': years})
    if events.empty:
        for c in ('number', 'mean duration (days)', 'longest (days)', 'total days'):
            out[f'{prefix}{c}'] = 0.0 if c != 'mean duration (days)' else np.nan
        return out
    e = events.copy()
    e['WaterYear'] = periods.water_year(e['Start'], start_month)
    g = e.groupby('WaterYear')['Duration (days)']
    out[f'{prefix}number'] = g.size().reindex(years).fillna(0).to_numpy()
    out[f'{prefix}mean duration (days)'] = g.mean().reindex(years).to_numpy()
    out[f'{prefix}longest (days)'] = g.max().reindex(years).fillna(0).to_numpy()
    out[f'{prefix}total days'] = g.sum().reindex(years).fillna(0).to_numpy()
    return out


# %% per water year building blocks
def _year_frames(daily, start_month):
    d = periods.add_labels(daily, start_month)
    years = periods.complete_water_years(daily, start_month)
    return d, years, {y: d[d['WaterYear'] == y] for y in years}


def moving_extremes(daily, start_month=9, windows=WINDOWS):
    # annual minimum and maximum of the k-day moving mean, inside each complete water year
    d, years, by = _year_frames(daily, start_month)
    rows = []
    for y in years:
        q = by[y]['Q']
        row = {'WaterYear': y}
        for k in windows:
            m = q.rolling(k).mean()
            row[f'{k}-day minimum'] = m.min()
            row[f'{k}-day maximum'] = m.max()
        rows.append(row)
    return pd.DataFrame(rows)


def rate_of_change(daily, start_month=9):
    # IHA group 5: mean of the rises, mean of the falls, number of reversals
    d, years, by = _year_frames(daily, start_month)
    rows = []
    for y in years:
        dq = np.diff(by[y]['Q'].to_numpy())
        sign = np.sign(dq)
        sign = sign[sign != 0]
        rows.append({'WaterYear': y, 'Rise rate': dq[dq > 0].mean() if (dq > 0).any() else 0.0,
                     'Fall rate': dq[dq < 0].mean() if (dq < 0).any() else 0.0,
                     'Reversals': int((np.diff(sign) != 0).sum()) if sign.size > 1 else 0})
    return pd.DataFrame(rows)


def circular_day(days, period=DAYS_IN_YEAR):
    # mean day and concentration (0 spread evenly, 1 always the same day) of a set of days of the year
    days = np.asarray(days, dtype=float)
    days = days[np.isfinite(days)]
    if days.size == 0:
        return np.nan, np.nan
    a = 2.0 * np.pi * (days - 1) / period
    x, y = np.cos(a).mean(), np.sin(a).mean()
    return float((np.arctan2(y, x) % (2 * np.pi)) / (2 * np.pi) * period + 1), float(np.hypot(x, y))


def flow_weighted_seasonality(dates, q):
    # flow-weighted mean day of year and how concentrated flow is in time (0 to 1)
    dates = pd.DatetimeIndex(dates)
    q = np.asarray(q, dtype=float)
    ok = np.isfinite(q) & (q > 0)
    if not ok.any():
        return np.nan, np.nan
    a = 2.0 * np.pi * (dates[ok].dayofyear.to_numpy() - 1) / DAYS_IN_YEAR
    w = q[ok]
    x, y = np.sum(w * np.cos(a)) / w.sum(), np.sum(w * np.sin(a)) / w.sum()
    return float((np.arctan2(y, x) % (2 * np.pi)) / (2 * np.pi) * DAYS_IN_YEAR + 1), float(np.hypot(x, y))


def season_shares(daily, scheme=periods.DEFAULT_SCHEME):
    # share of the record's volume that falls in each season
    names, _ = periods.season_labels(daily['Date'], scheme)
    q = daily['Q'].to_numpy()
    tot = q.sum()
    return {n: (float(q[names == n].sum() / tot) if tot > 0 else np.nan) for n in periods.season_order(scheme)}


# %% Colwell
def colwell(dates, q, n_classes=11, period='month'):
    """Colwell's predictability P = constancy C + contingency M (each 0 to 1).

    Flow classes are powers of two either side of the mean of the non-zero flows, with zero flow
    as its own class, so a constant river lands in one class and scores P = C = 1.
    """
    dates = pd.DatetimeIndex(dates)
    q = np.asarray(q, dtype=float)
    ok = np.isfinite(q)
    q, dates = q[ok], dates[ok]
    nan = {'P': np.nan, 'C': np.nan, 'M': np.nan, 'M/P': np.nan}
    if len(q) < 365 or not (q > 0).any():
        return nan
    if period == 'month':
        t, nt = dates.month.to_numpy() - 1, 12
    else:
        t, nt = np.minimum((dates.dayofyear.to_numpy() - 1) // 7, 51), 52
    mean = float(np.mean(q[q > 0]))
    half = (n_classes - 2) // 2
    edges = mean * 2.0 ** (np.arange(-half, half + 1, dtype=float) + 0.5)
    state = np.clip(np.where(q <= 0, 0, np.digitize(q, edges) + 1), 0, n_classes - 1)
    m = np.zeros((n_classes, nt))
    np.add.at(m, (state, t), 1.0)
    tot = m.sum()

    def h(c):
        p = c[c > 0] / tot
        return float(-np.sum(p * np.log(p)))

    hx, hy, hxy = h(m.sum(axis=0)), h(m.sum(axis=1)), h(m.ravel())
    c = 1.0 - hy / np.log(n_classes)
    mm = (hx + hy - hxy) / np.log(n_classes)
    return {'P': c + mm, 'C': c, 'M': mm, 'M/P': mm / (c + mm) if c + mm > 0 else np.nan}


# %% other single numbers
def richards_baker(q):
    q = np.asarray(q, dtype=float)
    return float(np.abs(np.diff(q)).sum() / q.sum()) if q.sum() > 0 else np.nan


def cv(q):
    q = np.asarray(q, dtype=float)
    return float(q.std(ddof=1) / q.mean()) if q.mean() > 0 else np.nan


def flow_onset(daily, start_month=9):
    # start and end of the flow season each water year by anomalous accumulation (Liebmann and
    # Marengo 2001): the minimum and maximum of the running sum of departures from the year's mean
    d, years, by = _year_frames(daily, start_month)
    rows = []
    for y in years:
        g = by[y]
        v = g['Q'].to_numpy()
        if v.sum() <= 0:
            continue
        a = np.cumsum(v - v.mean())
        i0, i1 = int(np.argmin(a)), int(np.argmax(a))
        if i1 <= i0:
            continue
        rows.append({'WaterYear': y, 'Onset date': g['Date'].iloc[i0], 'Onset day of water year': i0 + 1,
                     'End date': g['Date'].iloc[i1], 'End day of water year': i1 + 1, 'Season length (days)': i1 - i0})
    return pd.DataFrame(rows)


# %% IHA
def iha(daily, start_month=9, low_level=None, high_level=None, zero_threshold=0.0, unit=None):
    """The 33 Indicators of Hydrologic Alteration, one row per complete water year.

    low_level / high_level: pulse thresholds. IHA's defaults are the 25th and 75th percentiles of
    all daily flows (Q75 and Q25 on the exceedance convention), worked out here when not given.
    The base flow index is IHA's own: the 7-day minimum over the mean flow of the year. It is not the
    same thing as the filter BFI.
    """
    q_all = daily['Q'].to_numpy()
    low_level = np.percentile(q_all, 25) if low_level is None else low_level
    high_level = np.percentile(q_all, 75) if high_level is None else high_level
    d, years, by = _year_frames(daily, start_month)
    if not years:
        return pd.DataFrame(), low_level, high_level
    ext = moving_extremes(daily, start_month)
    roc = rate_of_change(daily, start_month)
    # IHA counts a low pulse as below the level, not at it
    low = spells(daily['Date'], q_all, np.nextafter(low_level, -np.inf), above=False)
    high = spells(daily['Date'], q_all, high_level, above=True)
    lows = annual_spell_stats(low, years, start_month, 'Low pulse ')
    highs = annual_spell_stats(high, years, start_month, 'High pulse ')
    rows = []
    for y in years:
        g = by[y]
        row = {'WaterYear': y}
        for m in [((start_month - 1 + i) % 12) + 1 for i in range(12)]:
            row[f'{periods.MONTHS[m - 1]} mean'] = g.loc[g['Month'] == m, 'Q'].mean()
        e = ext[ext['WaterYear'] == y].iloc[0]
        for k in WINDOWS:
            row[f'{k}-day minimum'] = e[f'{k}-day minimum']
        for k in WINDOWS:
            row[f'{k}-day maximum'] = e[f'{k}-day maximum']
        row['Zero-flow days'] = int((g['Q'] <= zero_threshold).sum())
        mean = g['Q'].mean()
        row['Base flow index (7-day min / mean)'] = e['7-day minimum'] / mean if mean > 0 else np.nan
        row['Date of minimum (day of year)'] = int(pd.Timestamp(g['Date'].iloc[int(np.argmin(g['Q']))]).dayofyear)
        row['Date of maximum (day of year)'] = int(pd.Timestamp(g['Date'].iloc[int(np.argmax(g['Q']))]).dayofyear)
        lo, hi = lows[lows['WaterYear'] == y].iloc[0], highs[highs['WaterYear'] == y].iloc[0]
        row['Low pulse count'] = lo['Low pulse number']
        row['Low pulse duration (days)'] = lo['Low pulse mean duration (days)']
        row['High pulse count'] = hi['High pulse number']
        row['High pulse duration (days)'] = hi['High pulse mean duration (days)']
        r = roc[roc['WaterYear'] == y].iloc[0]
        row['Rise rate'], row['Fall rate'], row['Reversals'] = r['Rise rate'], r['Fall rate'], r['Reversals']
        rows.append(row)
    table = pd.DataFrame(rows)
    if unit:
        table = table.rename(columns={c: iha_name_with_unit(c, unit) for c in table.columns})
    return table, float(low_level), float(high_level)


def iha_name_with_unit(name, unit):
    # the unit of each IHA parameter, written into its name
    if name == 'WaterYear' or '(' in name:
        return name
    if name.endswith(' mean') or '-day' in name:
        return f'{name} ({unit})'
    if name in ('Rise rate', 'Fall rate'):
        return f'{name} ({unit} per day)'
    if name in ('Zero-flow days',):
        return f'{name} (days)'
    if name.endswith('count') or name == 'Reversals':
        return f'{name} (per year)'
    return name


IHA_GROUPS = {
    'Group 1: magnitude of monthly flows': lambda c: ' mean' in c and not c.startswith('Base'),
    'Group 2: magnitude and duration of annual extremes': lambda c: ('-day' in c and not c.startswith('Base'))
    or c.startswith(('Zero-flow days', 'Base flow index')),
    'Group 3: timing of annual extremes': lambda c: c.startswith('Date of'),
    'Group 4: frequency and duration of pulses': lambda c: 'pulse' in c,
    'Group 5: rate and frequency of change': lambda c: c.startswith(('Rise rate', 'Fall rate', 'Reversals')),
}


def iha_summary(table):
    # median, 25th and 75th percentiles and coefficient of dispersion of each parameter across years.
    # timing parameters use circular statistics, since day 365 is next to day 1
    rows = []
    for col in table.columns:
        if col == 'WaterYear':
            continue
        group = next((g for g, f in IHA_GROUPS.items() if f(col)), '')
        v = table[col].dropna().to_numpy(dtype=float)
        if v.size == 0:
            rows.append({'Group': group, 'Parameter': col})
            continue
        if col.startswith('Date of'):
            mean_day, conc = circular_day(v)
            rows.append({'Group': group, 'Parameter': col, 'Median': mean_day, 'Note': f'circular mean; concentration {conc:.2f}'})
            continue
        med, p25, p75 = np.median(v), np.percentile(v, 25), np.percentile(v, 75)
        rows.append({'Group': group, 'Parameter': col, 'Median': med, 'P25': p25, 'P75': p75,
                     'Coefficient of dispersion': (p75 - p25) / med if med != 0 else np.nan, 'Mean': v.mean()})
    return pd.DataFrame(rows, columns=['Group', 'Parameter', 'Median', 'P25', 'P75', 'Coefficient of dispersion',
                                       'Mean', 'Note'])


# %% MAG7
def _lmoments(x):
    # first four sample L-moments (unbiased probability-weighted moments)
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    b3 = np.sum((i - 1) * (i - 2) * (i - 3) / ((n - 1) * (n - 2) * (n - 3)) * x) / n
    l1 = b0
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
    return l1, l2, l3, l4


def mag7(daily, start_month=10, unit=''):
    """The 'Magnificent Seven' (Archfield et al. 2014), computed as in USGS EflowStats.

    lam1: mean daily flow (the L-mean); tau2, tau3, tau4: L-CV, L-skewness and L-kurtosis of daily
    flow; ar1: lag-one autocorrelation of the standardised flow after the long-term monthly means
    are removed; amplitude and phase: a sinusoid fitted to the standardised flows, with phase the
    day of the year at which the seasonal signal peaks. All on untransformed flows, as EflowStats does.
    """
    q = daily['Q'].to_numpy(dtype=float)
    dates = pd.DatetimeIndex(daily['Date'])
    l1, l2, l3, l4 = _lmoments(q)
    month = dates.month
    ds = q - pd.Series(q).groupby(month).transform('mean').to_numpy()
    z = (ds - ds.mean()) / ds.std(ddof=1)
    # Yule-Walker AR(1): the lag-one autocorrelation
    ar1 = float(np.sum(z[1:] * z[:-1]) / np.sum(z * z))
    t = dates.dayofyear.to_numpy() / 365.25
    std = (q - q.mean()) / q.std(ddof=1)
    X = np.column_stack([np.ones_like(t), np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
    coef = np.linalg.lstsq(X, std, rcond=None)[0]
    b1, b2 = coef[1], coef[2]
    amplitude = float(np.hypot(b1, b2))
    if b1 > 0:
        phase = 365.25 * ((np.pi / 2) - np.arctan(b2 / b1)) / (2 * np.pi)
    elif b1 < 0:
        phase = 365.25 + 365.25 * ((np.pi / 2) - np.pi - np.arctan(b2 / b1)) / (2 * np.pi)
    else:
        phase = 365.25 if b2 > 0 else (365.25 / 2 if b2 < 0 else np.nan)
    return pd.DataFrame([
        ('lam1', l1, unit, 'Mean daily flow (L-mean)'),
        ('tau2', l2 / l1 if l1 else np.nan, 'none (ratio)', 'L-CV: variability'),
        ('tau3', l3 / l2 if l2 else np.nan, 'none (ratio)', 'L-skewness'),
        ('tau4', l4 / l2 if l2 else np.nan, 'none (ratio)', 'L-kurtosis'),
        ('ar1', ar1, 'none (correlation)', 'Day-to-day persistence after removing the monthly means'),
        ('amplitude', amplitude, 'standard deviations', 'Strength of the seasonal cycle (of standardised flow)'),
        ('phase', float(phase), 'day of the calendar year', 'When the seasonal cycle peaks'),
    ], columns=['Index', 'Value', 'Unit', 'Meaning'])


# %% the whole-record table, grouped by flow regime component
def record_metrics(daily, unit, start_month=9, zero_threshold=0.0, high_level=None, low_level=None,
                   merge_gap_days=5, ann_extremes=None, scheme=periods.DEFAULT_SCHEME):
    q = daily['Q'].to_numpy(dtype=float)
    dates = daily['Date']
    d, years, by = _year_frames(daily, start_month)
    ny = max(len(years), 1)
    med = float(np.median(q))
    rows = []

    def add(component, name, value, note=''):
        rows.append({'Component': component, 'Metric': name, 'Value': value, 'Note': note})

    # magnitude
    add('Magnitude', f'Mean daily flow ({unit})', q.mean())
    add('Magnitude', f'Median daily flow ({unit})', med)
    ext = moving_extremes(daily, start_month) if ann_extremes is None else ann_extremes
    if len(ext):
        for k in (1, 7, 30):
            add('Magnitude', f'Mean annual {k}-day minimum ({unit})', ext[f'{k}-day minimum'].mean())
        for k in (1, 7, 30):
            add('Magnitude', f'Mean annual {k}-day maximum ({unit})', ext[f'{k}-day maximum'].mean())
        add('Magnitude', 'Mean annual 1-day maximum / median flow', ext['1-day maximum'].mean() / med if med > 0 else np.nan,
            'Size of floods relative to typical flow')
    # frequency and duration
    for mult in (1, 3, 7):
        ev = spells(dates, q, mult * med, True, merge_gap_days)
        ev = ev[ev['Start'].isin(d.loc[d['WaterYear'].isin(years), 'Date'])]
        add('Frequency', f'Events above {mult} x median per year', len(ev) / ny,
            'FRE3 (Clausen and Biggs 2000)' if mult == 3 else '')
    if high_level is not None:
        ev = spells(dates, q, high_level, True, merge_gap_days)
        ev = ev[ev['Start'].isin(d.loc[d['WaterYear'].isin(years), 'Date'])]
        add('Frequency', f'High spells per year (above {high_level:.4g} {unit})', len(ev) / ny)
        add('Duration', 'Mean high spell duration (days)', ev['Duration (days)'].mean() if len(ev) else np.nan)
        add('Duration', 'Longest high spell (days)', ev['Duration (days)'].max() if len(ev) else 0)
    if low_level is not None:
        ev = spells(dates, q, low_level, False, 0)
        ev = ev[ev['Start'].isin(d.loc[d['WaterYear'].isin(years), 'Date'])]
        add('Frequency', f'Low spells per year (at or below {low_level:.4g} {unit})', len(ev) / ny)
        add('Duration', 'Mean low spell duration (days)', ev['Duration (days)'].mean() if len(ev) else np.nan)
        add('Duration', 'Longest low spell (days)', ev['Duration (days)'].max() if len(ev) else 0)
    ctf = spells(dates, q, zero_threshold, False, 0)
    ctf_in = ctf[ctf['Start'].isin(d.loc[d['WaterYear'].isin(years), 'Date'])]
    add('Frequency', 'No-flow spells per year', len(ctf_in) / ny, f'Flow at or below {zero_threshold:g} {unit}')
    add('Duration', 'No-flow days per year', float((d.loc[d['WaterYear'].isin(years), 'Q'] <= zero_threshold).sum()) / ny)
    add('Duration', 'Mean no-flow spell duration (days)', ctf_in['Duration (days)'].mean() if len(ctf_in) else 0)
    add('Duration', 'Longest no-flow spell (days)', ctf['Duration (days)'].max() if len(ctf) else 0)
    # timing
    if years:
        dmax = [pd.Timestamp(by[y]['Date'].iloc[int(np.argmax(by[y]['Q']))]).dayofyear for y in years]
        dmin = [pd.Timestamp(by[y]['Date'].iloc[int(np.argmin(by[y]['Q']))]).dayofyear for y in years]
        m, c = circular_day(dmax)
        add('Timing', 'Mean date of annual maximum (day of year)', m, f'concentration {c:.2f} (1 = same day every year)')
        m, c = circular_day(dmin)
        add('Timing', 'Mean date of annual minimum (day of year)', m, f'concentration {c:.2f}')
    m, c = flow_weighted_seasonality(dates, q)
    add('Timing', 'Flow-weighted mean day of year', m)
    add('Timing', 'Seasonality of flow (0 to 1)', c, '0 spread through the year, 1 all on one day')
    for n, share in season_shares(daily, scheme).items():
        add('Timing', f'Share of flow in {n} ({periods.span_text(periods.resolve(scheme)[n])})', share)
    # rate of change
    roc = rate_of_change(daily, start_month)
    if len(roc):
        add('Rate of change', f'Mean rise rate ({unit} per day)', roc['Rise rate'].mean())
        add('Rate of change', f'Mean fall rate ({unit} per day)', roc['Fall rate'].mean())
        add('Rate of change', 'Reversals per year', roc['Reversals'].mean())
    add('Rate of change', 'Richards-Baker flashiness', richards_baker(q))
    # variability and predictability
    add('Variability and predictability', 'CV of daily flow', cv(q))
    col = colwell(dates, q)
    add('Variability and predictability', 'Colwell predictability P (monthly)', col['P'])
    add('Variability and predictability', 'Colwell constancy C', col['C'])
    add('Variability and predictability', 'Colwell contingency M', col['M'])
    add('Variability and predictability', 'M / P', col['M/P'], 'Share of predictability that comes from seasonality')
    return pd.DataFrame(rows)
