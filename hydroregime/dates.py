# reading dates, joining a separate time column, building a clean set of dates from a start and a
# time step, and checking one against the other.
#
# the dates in a flow file are usually the weakest part of it: day and month swapped, a mix of
# formats, Excel serial numbers, a time slipped into some rows, a missing or doubled timestamp.
# so nothing here raises on a messy column. Each function returns what it could read and says
# what it could not, and the app shows the user before anything is calculated.

import datetime as dt
import re

import numpy as np
import pandas as pd

BLANKS = {'', 'nan', 'nat', 'none', 'null', 'na', 'n/a', '-'}
EXCEL_EPOCH = pd.Timestamp('1899-12-30')   # Excel's day 0 (it counts 1900 as a leap year)

DAY_FIRST = 'Day first (31/12/2020)'
MONTH_FIRST = 'Month first (12/31/2020)'
FORMAT = 'A format I type (e.g. %d/%m/%Y %H:%M)'
SERIAL = 'Excel serial numbers (e.g. 44196)'
MODES = [DAY_FIRST, MONTH_FIRST, FORMAT, SERIAL]


def _clean_strings(values):
    s = pd.Series(values, dtype='object').astype('string').str.strip()
    return s.mask(s.isna() | s.str.lower().isin(BLANKS))


def infer_dayfirst(values):
    # True (day first), False (month first) or None (can't tell) from the values themselves
    day_first = month_first = 0
    for value in pd.Series(values).dropna().astype(str).head(5000):
        parts = re.findall(r'\d+', value)[:3]
        if len(parts) < 3:
            continue
        a, b, c = int(parts[0]), int(parts[1]), int(parts[2])
        if a > 31 or c <= 31:      # year first, no vote
            continue
        if a > 12 and b <= 12:
            day_first += 1
        elif b > 12 and a <= 12:
            month_first += 1
    if day_first and not month_first:
        return True
    if month_first and not day_first:
        return False
    return None


def parse(values, mode=DAY_FIRST, date_format=None):
    # returns (DatetimeIndex with NaT where unreadable, number of non-blank values not read)
    raw = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(raw):
        index = pd.DatetimeIndex(raw)
        return index, 0
    if mode == SERIAL:
        number = pd.to_numeric(raw, errors='coerce')
        index = pd.DatetimeIndex(EXCEL_EPOCH + pd.to_timedelta(number, unit='D'))
        unread = int((number.isna() & raw.notna()).sum())
        return index.round('s'), unread
    # Excel cells already read as datetimes sit in an object column next to text; keep them
    s = _clean_strings(raw.map(lambda v: v.isoformat() if isinstance(v, (dt.datetime, pd.Timestamp)) else v))
    if mode == FORMAT and date_format:
        parsed = pd.to_datetime(s, format=date_format, errors='coerce')
    else:
        parsed = pd.to_datetime(s, dayfirst=(mode != MONTH_FIRST), format='mixed', errors='coerce')
        # year-first rows (2020-01-02) must not be read day first: pandas would make that 1 February
        iso = s.str.match(r'^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}').fillna(False).to_numpy(dtype=bool)
        if iso.any():
            parsed = pd.Series(pd.DatetimeIndex(parsed))
            parsed[iso] = pd.to_datetime(s[iso], yearfirst=True, dayfirst=False, format='mixed', errors='coerce').to_numpy()
    index = pd.DatetimeIndex(parsed)
    unread = int((index.isna() & s.notna().to_numpy()).sum())
    return index, unread


def _time_offset(value):
    # one time-of-day value to a Timedelta, or NaT
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, dt.time):
        return pd.Timedelta(hours=value.hour, minutes=value.minute, seconds=value.second)
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        return pd.Timedelta(hours=value.hour, minutes=value.minute, seconds=value.second)
    if isinstance(value, pd.Timedelta):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if 0 <= v < 1:            # Excel stores a time as a fraction of a day
            return pd.Timedelta(days=v).round('s')
        if 0 <= v <= 2400 and v == int(v):   # 930 or 1430 style
            return pd.Timedelta(hours=int(v) // 100, minutes=int(v) % 100)
        return pd.NaT
    text = str(value).strip()
    if text.lower() in BLANKS:
        return pd.NaT
    m = re.match(r'^(\d{1,2})[:.h](\d{2})(?:[:.](\d{2}))?\s*([AaPp][Mm])?$', text)
    if m:
        h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        ampm = (m.group(4) or '').lower()
        if ampm == 'pm' and h < 12:
            h += 12
        if ampm == 'am' and h == 12:
            h = 0
        return pd.Timedelta(hours=h, minutes=mi, seconds=se)
    try:
        t = pd.Timestamp(text)
        return pd.Timedelta(hours=t.hour, minutes=t.minute, seconds=t.second)
    except (ValueError, TypeError):
        return pd.NaT


def join_time(dates, times):
    # dates (any time of day is dropped) plus a separate time-of-day column.
    # returns (DatetimeIndex, number of times not read)
    offsets = pd.Series([_time_offset(v) for v in pd.Series(times)], dtype='timedelta64[ns]')
    base = pd.DatetimeIndex(dates).normalize()
    unread = int((offsets.isna() & pd.Series(times).notna().to_numpy()).sum())
    joined = base + pd.TimedeltaIndex(offsets.fillna(pd.Timedelta(0)))
    return pd.DatetimeIndex(joined), unread


def build(start, step_seconds, n):
    # n dates from start, step_seconds apart
    return pd.DatetimeIndex(pd.Timestamp(start) + pd.to_timedelta(np.arange(int(n)) * float(step_seconds), unit='s'))


def describe_step(seconds):
    s = float(seconds)
    for unit, size in (('day', 86400.0), ('hour', 3600.0), ('minute', 60.0)):
        if s >= size and abs(s / size - round(s / size)) < 1e-9:
            k = int(round(s / size))
            return f'{k} {unit}' + ('s' if k != 1 else '')
    return f'{s:g} seconds'


def step_summary(index):
    # what the time steps in a parsed column look like. index may contain NaT
    index = pd.DatetimeIndex(index)
    good = index[index.notna()]
    out = {'n': int(len(index)), 'n_read': int(len(good)), 'first': None, 'last': None,
           'modal_step_s': np.nan, 'n_backwards': 0, 'n_duplicates': 0, 'n_irregular': 0,
           'steps': pd.DataFrame(columns=['Step', 'Count'])}
    if len(good) < 2:
        return out
    out['first'], out['last'] = good.min(), good.max()
    d = np.diff(good.as_unit('ns').asi8) / 1e9
    out['n_backwards'] = int((d < 0).sum())
    out['n_duplicates'] = int((d == 0).sum())
    positive = d[d > 0]
    if positive.size:
        values, counts = np.unique(np.round(positive, 3), return_counts=True)
        modal = float(values[np.argmax(counts)])
        out['modal_step_s'] = modal
        out['n_irregular'] = int((np.abs(positive - modal) > 0.5).sum())
        order = np.argsort(-counts)[:12]
        out['steps'] = pd.DataFrame({'Step': [describe_step(values[i]) for i in order],
                                     'Count': counts[order].astype(int)})
    return out


def order_hint(values, mode, date_format=None):
    # when a column runs backwards in time, does the other day/month order fix it?
    if mode not in (DAY_FIRST, MONTH_FIRST):
        return None
    other = MONTH_FIRST if mode == DAY_FIRST else DAY_FIRST
    index, _ = parse(values, other)
    good = index[index.notna()]
    if len(good) >= 3 and good.is_monotonic_increasing:
        return f'The dates are in order when read "{other}". Try that setting.'
    return None


def compare(parsed, generated, tolerance_s=1.0):
    # rows where the dates read from the file and the built dates disagree
    parsed = pd.DatetimeIndex(parsed)
    generated = pd.DatetimeIndex(generated)
    n = min(len(parsed), len(generated))
    p, g = parsed[:n], generated[:n]
    diff = (p - g).total_seconds().to_numpy()
    bad = ~np.isfinite(diff) | (np.abs(np.nan_to_num(diff, nan=np.inf)) > tolerance_s)
    rows = np.where(bad)[0]
    table = pd.DataFrame({'Row': rows + 1, 'Date in file': p[rows], 'Built date': g[rows],
                          'Difference (hours)': diff[rows] / 3600.0})
    return table


def first_mismatch_note(table):
    if table.empty:
        return 'The built dates match the file on every row.'
    r = table.iloc[0]
    return (f'{len(table):,} rows differ. The first is row {int(r["Row"])}: the file has '
            f'{r["Date in file"]}, the built series has {r["Built date"]}. A run of differences that '
            'starts at one row usually means a missing or doubled row there.')
