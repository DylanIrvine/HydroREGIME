# from a column of dates and a column of flows to a clean, regular daily series.
#
# the steps, in order: drop rows without a date, sort, average any doubled timestamps, treat
# negative flows as missing (optional), put the record on a regular time step, fill gaps by
# straight-line interpolation, and (for sub-daily data) average to daily. Every step that changes
# anything is reported in notes, and every interpolated value is flagged, so the user can see how
# much of each year, season or month was made up.

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import units
from .dates import describe_step

DAY = 86400.0


def seconds(t):
    # datetimes to float seconds, whatever resolution pandas stored them at
    return pd.DatetimeIndex(t).as_unit('ns').asi8 / 1e9


@dataclass
class Prepared:
    daily: pd.DataFrame                  # Date, Q, Interpolated (0 to 1 share of the day), and QmaxInst if sub-daily
    gaps: pd.DataFrame                   # one row per gap that was filled
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    unit: str = 'ML/d'
    step_s: float = DAY
    subdaily: pd.DataFrame | None = None  # Time, Q, Interpolated, on the regular step (None for daily data)
    gap_warn_days: float = 7.0

    @property
    def is_subdaily(self):
        return self.subdaily is not None

    @property
    def percent_interpolated(self):
        return 100.0 * float(self.daily['Interpolated'].mean()) if len(self.daily) else np.nan


def _gap_table(times, valid, step_s, gap_warn_days):
    # times: regular grid; valid: observed at that time. A gap is a run of grid points without a value
    flag = (~valid).astype(int)
    tr = np.diff(np.concatenate(([0], flag, [0])))
    starts = np.where(tr == 1)[0]
    ends = np.where(tr == -1)[0] - 1
    rows = []
    for s, e in zip(starts, ends):
        n = int(e - s + 1)
        days = n * step_s / DAY
        rows.append({'Gap start': times[s], 'Gap end': times[e], 'Missing steps': n,
                     'Length (days)': days, 'Last value before': times[s - 1] if s > 0 else pd.NaT,
                     'First value after': times[e + 1] if e + 1 < len(times) else pd.NaT,
                     f'Longer than {gap_warn_days:g} days': bool(days > gap_warn_days)})
    return pd.DataFrame(rows, columns=['Gap start', 'Gap end', 'Missing steps', 'Length (days)',
                                       'Last value before', 'First value after',
                                       f'Longer than {gap_warn_days:g} days'])


def prepare(dates, values, in_unit='ML/d', out_unit='ML/d', negatives='missing', gap_warn_days=7.0,
            day_start_hour=0, step_s=None):
    """Clean, regularise, interpolate and (if needed) average to daily.

    dates, values : equal-length sequences (dates already parsed)
    negatives     : 'missing' to treat negative flows as gaps, or 'keep'
    day_start_hour: the hour a day starts at when averaging sub-daily data (0 or 9 are usual)
    step_s        : the time step in seconds; None works it out from the most common step
    """
    notes, warnings = [], []
    t = pd.DatetimeIndex(dates)
    q = np.asarray(values, dtype=float)
    if len(t) != len(q):
        raise ValueError('The date and flow columns have different lengths.')

    keep = t.notna()
    if (~keep).sum():
        notes.append(f'{int((~keep).sum()):,} rows without a readable date were dropped.')
    frame = pd.DataFrame({'t': t[keep], 'q': q[keep]})

    if not frame['t'].is_monotonic_increasing:
        notes.append('The rows were not in date order and have been sorted.')
        frame = frame.sort_values('t', kind='stable')

    dup = frame['t'].duplicated(keep=False)
    if dup.any():
        n_times = int(frame.loc[dup, 't'].nunique())
        notes.append(f'{n_times:,} timestamps appear more than once; their flows were averaged.')
        frame = frame.groupby('t', as_index=False)['q'].mean()

    neg = frame['q'] < 0
    if neg.any():
        if negatives == 'missing':
            frame.loc[neg, 'q'] = np.nan
            warnings.append(f'{int(neg.sum()):,} negative flows were treated as missing.')
        else:
            notes.append(f'{int(neg.sum()):,} negative flows were kept as they are.')

    frame['q'] = units.convert(frame['q'].to_numpy(), in_unit, out_unit)
    obs = frame.dropna(subset=['q'])
    if len(obs) < 2:
        raise ValueError('Fewer than two usable flow values.')

    # the time step
    if step_s is None:
        d = np.diff(seconds(frame['t']))
        d = d[d > 0]
        vals, counts = np.unique(d, return_counts=True)
        step_s = float(vals[np.argmax(counts)])
    step_s = float(step_s)
    if step_s > DAY * 1.01:
        raise ValueError(f'The most common time step is {describe_step(step_s)}. HydroREGIME needs daily or '
                         'finer data.')
    if DAY % step_s != 0 and step_s < DAY:
        warnings.append(f'The time step ({describe_step(step_s)}) does not divide evenly into a day.')
    daily_input = step_s >= DAY * 0.99

    if daily_input:
        step_s = DAY
        # a daily record stamped at 09:00 (or any fixed time) is still one value a day
        day = obs['t'].dt.normalize()
        if day.duplicated().any():
            notes.append('Some days had more than one value after dropping the time of day; they were averaged.')
            obs = obs.assign(t=day).groupby('t', as_index=False)['q'].mean()
        else:
            obs = obs.assign(t=day)
        grid = pd.date_range(obs['t'].iloc[0], obs['t'].iloc[-1], freq='D')
    else:
        grid = pd.date_range(obs['t'].iloc[0], obs['t'].iloc[-1], freq=pd.Timedelta(seconds=step_s))

    # values on the grid. Points that coincide with an observation keep it; the rest are
    # interpolated in time between the observations either side
    tg = seconds(grid)
    to = seconds(obs['t'])
    qo = obs['q'].to_numpy()
    qg = np.interp(tg, to, qo)
    pos = np.searchsorted(to, tg)
    exact = (pos < len(to)) & (np.abs(to[np.minimum(pos, len(to) - 1)] - tg) < 1.0)
    off_grid = len(to) - int(exact.sum())
    if off_grid > 0 and not daily_input:
        notes.append(f'{off_grid:,} values were not on the regular {describe_step(step_s)} step; values on the step '
                     'were interpolated from them.')
    valid = exact
    gaps = _gap_table(grid, valid, step_s, gap_warn_days)
    if len(gaps):
        long = gaps.iloc[:, -1].to_numpy(dtype=bool)
        notes.append(f'{len(gaps):,} gaps were filled by linear interpolation '
                     f'({int((~valid).sum()):,} {describe_step(step_s)} steps).')
        if long.any():
            warnings.append(
                f'{int(long.sum())} gaps are longer than {gap_warn_days:g} days (longest '
                f'{gaps["Length (days)"].max():.1f} days). A straight line across a long gap misses any event in it '
                'and smooths the recession, which biases spell, pulse, flashiness and baseflow statistics. '
                'The analyses still run; the interpolated share is reported with every result.')

    interp = (~valid).astype(float)
    if daily_input:
        daily = pd.DataFrame({'Date': grid, 'Q': qg, 'Interpolated': interp})
        sub = None
    else:
        sub = pd.DataFrame({'Time': grid, 'Q': qg, 'Interpolated': interp})
        label = (grid - pd.Timedelta(hours=day_start_hour)).normalize()
        per_day = int(round(DAY / step_s))
        g = sub.assign(Day=label).groupby('Day')
        daily = pd.DataFrame({'Date': g.size().index, 'Q': g['Q'].mean().to_numpy(),
                              'Interpolated': g['Interpolated'].mean().to_numpy(),
                              'QmaxInst': g['Q'].max().to_numpy(), 'n': g.size().to_numpy()})
        part = daily['n'] < per_day
        if part.any():
            notes.append(f'{int(part.sum())} part days at the start or end of the record were dropped from the '
                         'daily series.')
        daily = daily[~part].drop(columns='n').reset_index(drop=True)
        when = 'midnight' if day_start_hour == 0 else f'{day_start_hour:02d}:00'
        notes.append(f'Sub-daily data ({describe_step(step_s)} step) were averaged to daily means, each day '
                     f'starting at {when}. The highest value in each day is kept for the flood peaks.')

    return Prepared(daily=daily.reset_index(drop=True), gaps=gaps, notes=notes, warnings=warnings,
                    unit=out_unit, step_s=step_s, subdaily=sub, gap_warn_days=gap_warn_days)
