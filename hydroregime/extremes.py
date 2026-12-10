# flood and low-flow frequency: annual series fitted by L-moments (Hosking and Wallis 1997).
#
# these are indicative. A flood frequency analysis for design follows Australian Rainfall and
# Runoff (Book 3), which adds censoring of low values, historical floods, rating curve
# uncertainty and Bayesian fitting, none of which is done here. Peaks from daily means are lower
# than instantaneous peaks, often by a lot in small or flashy catchments.
#
# years with zero (floods) or zero 7-day minimum (low flows) are handled with the total
# probability theorem: the distribution is fitted to the non-zero values and combined with the
# probability of a zero.

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gamma as G
from scipy.special import gammaln

from . import periods

ARIS = (2, 5, 10, 20, 50, 100)
DISTRIBUTIONS = ('GEV', 'Gumbel', 'LP3')


def lmoments(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2 if l2 > 0 else 0.0


def fit(x, dist):
    l1, l2, t3 = lmoments(x)
    if dist == 'Gumbel':
        a = l2 / np.log(2)
        return {'dist': dist, 'loc': l1 - 0.5772156649 * a, 'scale': a}
    if dist == 'GEV':
        z = 2.0 / (3.0 + t3) - np.log(2) / np.log(3)
        k = 7.8590 * z + 2.9554 * z * z
        if abs(k) < 1e-6:
            a = l2 / np.log(2)
            return {'dist': 'Gumbel', 'loc': l1 - 0.5772156649 * a, 'scale': a}
        a = l2 * k / ((1 - 2.0 ** (-k)) * G(1 + k))
        return {'dist': dist, 'loc': l1 - a * (1 - G(1 + k)) / k, 'scale': a, 'k': k}
    if dist == 'LP3':
        y = np.log10(x)
        l1, l2, t3 = lmoments(y)
        if abs(t3) < 1e-6:
            return {'dist': dist, 'loc': l1, 'scale': l2 * np.sqrt(np.pi), 'skew': 0.0}
        if abs(t3) >= 1 / 3:
            z = 1 - abs(t3)
            alpha = (0.36067 * z - 0.59567 * z ** 2 + 0.25361 * z ** 3) / (1 - 2.78861 * z + 2.56096 * z ** 2 - 0.77045 * z ** 3)
        else:
            z = 3 * np.pi * t3 * t3
            alpha = (1 + 0.2906 * z) / (z + 0.1882 * z ** 2 + 0.0442 * z ** 3)
        sigma = l2 * np.sqrt(np.pi) * np.sqrt(alpha) * np.exp(gammaln(alpha) - gammaln(alpha + 0.5))
        return {'dist': dist, 'loc': l1, 'scale': sigma, 'skew': np.sign(t3) * 2 / np.sqrt(alpha)}
    raise ValueError(dist)


def quantile(p, F):
    # value with non-exceedance probability F
    F = np.asarray(F, dtype=float)
    if p['dist'] == 'Gumbel':
        return p['loc'] - p['scale'] * np.log(-np.log(F))
    if p['dist'] == 'GEV':
        return p['loc'] + p['scale'] / p['k'] * (1 - (-np.log(F)) ** p['k'])
    return 10.0 ** stats.pearson3.ppf(F, p['skew'], loc=p['loc'], scale=p['scale'])


def _quantiles(values, dist, F, low=False):
    # with zeros handled by total probability. F: non-exceedance of the whole series
    v = np.asarray(values, dtype=float)
    nz = v[v > 0]
    p0 = 1.0 - nz.size / v.size
    if nz.size < 5:
        return np.full(len(F), np.nan)
    par = fit(nz, dist)
    Fs = (np.asarray(F) - p0) / (1 - p0)
    out = np.where(Fs <= 0, 0.0, quantile(par, np.clip(Fs, 1e-9, 1 - 1e-9)))
    return out


def frequency(values, dist='GEV', aris=ARIS, low=False, n_boot=500, seed=1):
    """Quantiles for each ARI with a bootstrap 90% interval.

    low=False: annual maxima, non-exceedance 1 - 1/ARI. low=True: annual minima, non-exceedance 1/ARI.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    aris = np.asarray(aris, dtype=float)
    F = 1.0 / aris if low else 1.0 - 1.0 / aris
    est = _quantiles(v, dist, F, low)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = rng.choice(v, v.size, replace=True)
        try:
            with np.errstate(all='ignore'):
                boots.append(_quantiles(s, dist, F, low))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            continue
    boots = np.array(boots) if boots else np.full((1, len(F)), np.nan)
    with np.errstate(all='ignore'):
        lo, hi = np.nanpercentile(boots, 5, axis=0), np.nanpercentile(boots, 95, axis=0)
    return pd.DataFrame({'ARI (years)': aris.astype(int),
                         'AEP (%)' if not low else 'Probability of a lower annual minimum (%)': 100.0 / aris,
                         'Estimate': est, '5% bound': lo, '95% bound': hi})


def plotting_positions(values, low=False):
    # Cunnane plotting positions, as ARIs
    v = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    n = v.size
    i = np.arange(1, n + 1)
    p = (i - 0.4) / (n + 0.2)          # non-exceedance of the sorted (ascending) values
    ari = 1.0 / p if low else 1.0 / (1.0 - p)
    return pd.DataFrame({'Value': v, 'ARI (years)': ari})


def annual_maxima(daily, start_month=9, instantaneous=False):
    d = periods.add_labels(daily, start_month)
    years = periods.complete_water_years(daily, start_month)
    col = 'QmaxInst' if instantaneous and 'QmaxInst' in d.columns else 'Q'
    rows = []
    for y in years:
        g = d[d['WaterYear'] == y]
        i = int(np.argmax(g[col]))
        rows.append({'WaterYear': y, 'Annual maximum': g[col].iloc[i], 'Date': g['Date'].iloc[i],
                     'PercentInterpolated': 100.0 * g['Interpolated'].mean()})
    return pd.DataFrame(rows)


def annual_minima(daily, start_month=9, window=7):
    d = periods.add_labels(daily, start_month)
    years = periods.complete_water_years(daily, start_month)
    rows = []
    for y in years:
        g = d[d['WaterYear'] == y]
        m = g['Q'].rolling(window).mean()
        i = int(np.nanargmin(m.to_numpy()))
        rows.append({'WaterYear': y, f'{window}-day minimum': m.iloc[i], 'End date': g['Date'].iloc[i],
                     'PercentInterpolated': 100.0 * g['Interpolated'].mean()})
    return pd.DataFrame(rows)


def peaks_over_threshold(dates, q, level, independence_days=5):
    # independent peaks above a level: the largest value in each cluster, clusters split when the
    # flow stays below the level for more than independence_days
    from .regime import spells
    ev = spells(dates, q, level, above=True, merge_gap_days=independence_days)
    return ev[['Date of peak', 'Peak', 'Start', 'End', 'Duration (days)']]
