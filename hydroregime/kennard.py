# Kennard et al. (2010) flow regime class, from their classification tree (Fig. 8).
#
# Kennard et al. grouped 830 Australian gauges into 12 classes with a Bayesian mixture model on
# 120 metrics, then fitted a classification tree (CART) that puts a new gauge into a class from
# 12 of those metrics. The tree classed 81.2% of the 830 gauges correctly. This file applies that
# tree, with the metrics calculated as Appendix S1 defines them:
#   - magnitudes are divided by the mean daily flow of the whole record (MDF)
#   - percentiles are read off the flow duration curve (the 75th is the flow exceeded 75% of the time)
#   - monthly metrics use calendar months, averaged or CV'd across years
#   - spells and floods are independent when 7 or more days apart
#   - the 1-year ARI flood is from the partial series
# only the primary split at each node is used (the paper lists competing splits too).
#
# things to keep in mind:
#   - the tree was fitted to unregulated gauges with at least 15 years between 1965 and 2000.
#     A short, regulated or recent record can land in a class for reasons the tree never saw.
#   - a metric close to a split value can tip the result either way. The path through the tree is
#     returned with every value, so close calls can be seen.
#   - the 1-year ARI here is the flow equalled or exceeded by as many independent peaks as there are
#     years (the plain partial series estimate); Kennard et al. don't give their plotting position.
#
# Kennard, M.J., Pusey, B.J., Olden, J.D., Mackay, S.J., Stein, J.L., Marsh, N. (2010).
#   Classification of natural flow regimes in Australia to support environmental flow management.
#   Freshwater Biology 55(1), 171-193.

import numpy as np
import pandas as pd

from . import regime

NAMES = {
    1: 'Stable baseflow',
    2: 'Stable winter baseflow',
    3: 'Stable summer baseflow',
    4: 'Unpredictable baseflow',
    5: 'Unpredictable winter rarely intermittent',
    6: 'Predictable winter intermittent',
    7: 'Unpredictable intermittent',
    8: 'Unpredictable winter intermittent',
    9: 'Predictable winter highly intermittent',
    10: 'Predictable summer highly intermittent',
    11: 'Unpredictable summer highly intermittent',
    12: 'Variable summer extremely intermittent',
}

# short descriptions, paraphrased from the results section of the paper
ABOUT = {
    1: 'Perennial, high baseflow, very constant flow through the year; groundwater fed. Mostly south-east, Tasmania, south-west.',
    2: 'Perennial, high baseflow, winter-dominated. Southern temperate Australia.',
    3: 'Perennial, high baseflow, summer-dominated. Northern Australia (Wet Tropics, Gulf, Timor Sea; Tindall-fed rivers).',
    4: 'Perennial but less predictable, weak seasonality, more variable, larger floods. Southern and eastern Australia.',
    5: 'Winter-dominated, ceases to flow on a few days a year, unpredictable. South-east coastal and upland streams.',
    6: 'Winter-dominated, ceases to flow about 60 days a year, predictable (Mediterranean). Mainly south-west WA.',
    7: 'Intermittent, very unpredictable and variable, flow spread through the year. Eastern coastal fringe.',
    8: 'Winter-dominated, more intermittent and unpredictable. Upper Murray-Darling and south-east Tasmania.',
    9: 'Highly intermittent (often 100-200 no-flow days a year), winter flow, predictable. Inland south-west and Murray-Darling.',
    10: 'Highly intermittent, summer (wet season) flow, predictable. Timor Sea and Gulf of Carpentaria, often large rivers.',
    11: 'Highly intermittent, summer flow but less predictable, flashy, large floods. North-east coast.',
    12: 'Extremely intermittent (over 250 no-flow days a year), dominated by infrequent large floods. Arid and semi-arid.',
}

# (leaf, gauges in the leaf, approximate % of them truly in the predicted class, read off Fig. 8)
LEAVES = {
    'L12': (12, 72, 93), 'L10': (10, 81, 84), 'L11': (11, 110, 80), 'L9': (9, 49, 69), 'L6a': (6, 27, 89),
    'L7': (7, 140, 77), 'L5': (5, 60, 87), 'L8': (8, 11, 91), 'L6b': (6, 24, 88), 'L2': (2, 83, 78),
    'L1a': (1, 13, 92), 'L4': (4, 86, 72), 'L3': (3, 62, 82), 'L1b': (1, 12, 100),
}

# node: (metric, operator, split value, next if true, next if false). True goes to the left branch.
TREE = {
    'root': ('Low flow discharge (75th percentile) / MDF', '<', 0.004, 'n_zero', 'n_cv476'),
    'n_zero': ('Number of zero-flow days per year', '>', 257.4, 'L12', 'n_jun'),
    'n_jun': ('Mean June flow / MDF', '<', 0.09, 'L10', 'n_jul'),
    'n_jul': ('Mean July flow / MDF', '<', 1.33, 'L11', 'n_cv288'),
    'n_cv288': ('CV of daily flow', '>', 2.88, 'L9', 'L6a'),
    'n_cv476': ('CV of daily flow', '>', 4.76, 'L7', 'n_aug'),
    'n_aug': ('Mean August flow / MDF', '>', 1.60, 'n_ari', 'n_cvjun'),
    'n_ari': ('1-year ARI flood (partial series) / MDF', '>', 12.77, 'n_hfs', 'n_max90'),
    'n_hfs': ('High flow spells above the 10th percentile per year', '>', 5.33, 'n_cvjan', 'L6b'),
    'n_cvjan': ('CV of January flow', '<', 1.64, 'L5', 'L8'),
    'n_max90': ('Mean annual maximum 90-day mean / MDF', '>', 2.14, 'L2', 'L1a'),
    'n_cvjun': ('CV of June flow', '>', 0.49, 'L4', 'n_cv108'),
    'n_cv108': ('CV of daily flow', '>', 1.08, 'L3', 'L1b'),
}

INDEPENDENCE_DAYS = 7


def independent_peaks(dates, q, gap_days=INDEPENDENCE_DAYS):
    # largest first; any peak within gap_days of a kept peak is dropped
    q = np.asarray(q, dtype=float)
    n = q.size
    is_peak = np.zeros(n, dtype=bool)
    is_peak[1:-1] = (q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:]) & (q[1:-1] > 0)
    idx = np.where(is_peak)[0]
    idx = idx[np.argsort(-q[idx], kind='stable')]
    taken = np.zeros(n, dtype=bool)
    keep = []
    for i in idx:
        lo, hi = max(i - gap_days + 1, 0), min(i + gap_days, n)
        if not taken[lo:hi].any():
            keep.append(i)
            taken[i] = True
    keep = np.sort(np.array(keep, dtype=int))
    return pd.DatetimeIndex(dates)[keep], q[keep]


def metrics(daily, zero_threshold=0.0):
    """The 12 metrics of the tree, from complete calendar years."""
    d = daily.copy()
    d['Date'] = pd.DatetimeIndex(d['Date'])
    d['Year'] = d['Date'].dt.year
    d['Month'] = d['Date'].dt.month
    counts = d.groupby('Year').size()
    full = [y for y, n in counts.items() if n >= 365]
    d = d[d['Year'].isin(full)]
    q = d['Q'].to_numpy(dtype=float)
    mdf = q.mean()
    ny = len(full)
    out = {'Years used': ny, 'MDF': mdf}
    if ny == 0 or mdf <= 0:
        return out

    out['Low flow discharge (75th percentile) / MDF'] = np.percentile(q, 25) / mdf
    out['Number of zero-flow days per year'] = float((q <= zero_threshold).sum()) / ny
    for m, name in ((1, 'January'), (6, 'June'), (7, 'July'), (8, 'August')):
        monthly = d[d['Month'] == m].groupby('Year')['Q'].mean()
        out[f'Mean {name} flow / MDF'] = monthly.mean() / mdf
        out[f'CV of {name} flow'] = monthly.std(ddof=1) / monthly.mean() if monthly.mean() > 0 else np.nan
    out['CV of daily flow'] = q.std(ddof=1) / mdf

    # 1-year ARI from the partial series: the ny-th largest independent peak
    _, peaks = independent_peaks(d['Date'], q)
    peaks = np.sort(peaks)[::-1]
    out['1-year ARI flood (partial series) / MDF'] = (peaks[ny - 1] / mdf) if peaks.size >= ny else np.nan

    # high flow spells above the flow exceeded 10% of the time, joined when fewer than 7 days apart
    level = np.percentile(q, 90)
    ev = regime.spells(d['Date'], q, level, above=True, merge_gap_days=INDEPENDENCE_DAYS - 1)
    out['High flow spells above the 10th percentile per year'] = len(ev) / ny

    mx90 = d.groupby('Year')['Q'].apply(lambda s: s.rolling(90).mean().max())
    out['Mean annual maximum 90-day mean / MDF'] = mx90.mean() / mdf
    return out


def classify(daily, zero_threshold=0.0, close=0.1):
    """Class number, name, the path through the tree, and the metric table.

    close: a value within this fraction of its split value is flagged as a close call.
    """
    m = metrics(daily, zero_threshold)
    node, path = 'root', []
    while node in TREE:
        name, op, split, yes, no = TREE[node]
        v = m.get(name, np.nan)
        if not np.isfinite(v):
            return None, None, pd.DataFrame(path), m, f'Could not calculate "{name}".'
        passed = v < split if op == '<' else v > split
        near = abs(v - split) <= close * abs(split)
        path.append({'Test': f'{name} {op} {split:g}', 'Value': v, 'Result': 'yes' if passed else 'no',
                     'Close call': 'yes' if near else ''})
        node = yes if passed else no
    cls, n, pct = LEAVES[node]
    note = (f'This branch of the tree held {n} of the 830 gauges; about {pct}% of them were in this class.')
    return cls, NAMES[cls], pd.DataFrame(path), m, note
