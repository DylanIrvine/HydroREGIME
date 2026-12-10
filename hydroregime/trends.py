# trend and change-point tests on annual series
#
# Mann, H.B. (1945). Nonparametric tests against trend. Econometrica 13, 245-259.
# Kendall, M.G. (1975). Rank correlation methods. Griffin, London.
# Sen, P.K. (1968). Estimates of the regression coefficient based on Kendall's tau. JASA 63, 1379-1389.
# Yue, S., Pilon, P., Phinney, B., Cavadias, G. (2002). The influence of autocorrelation on the
#   ability to detect trend in hydrological series. Hydrological Processes 16, 1807-1829.
# Pettitt, A.N. (1979). A non-parametric approach to the change-point problem. Applied
#   Statistics 28(2), 126-135.

import numpy as np
import pandas as pd
from scipy import stats


def sen_slope(years, x):
    i, j = np.triu_indices(len(x), k=1)
    dy = years[j] - years[i]
    return float(np.median((x[j] - x[i]) / dy))


def mann_kendall(years, values, alpha=0.05, prewhiten=False):
    years = np.asarray(years, dtype=float)
    x = np.asarray(values, dtype=float)
    ok = np.isfinite(x)
    years, x = years[ok], x[ok]
    n = x.size
    out = {'N': n, 'Kendall tau': np.nan, 'p value': np.nan, 'Sen slope per year': np.nan, 'Trend': 'too few years'}
    if n < 8:
        return out
    slope = sen_slope(years, x)
    out['Sen slope per year'] = slope
    y = x
    if prewhiten:
        # trend-free pre-whitening: remove the trend, remove lag-1 autocorrelation, put the trend back
        detr = x - slope * (years - years[0])
        r1 = np.corrcoef(detr[:-1], detr[1:])[0, 1] if np.std(detr) > 0 else 0.0
        if np.isfinite(r1) and abs(r1) > 0:
            resid = detr[1:] - r1 * detr[:-1]
            y = resid + slope * (years[1:] - years[0])
            n = y.size
    s = float(np.sum(np.triu(np.sign(y[None, :] - y[:, None]), k=1)))
    _, counts = np.unique(y, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - np.sum(counts * (counts - 1) * (2 * counts + 5))) / 18.0
    if var <= 0:
        out['Trend'] = 'no variation'
        return out
    z = (s - np.sign(s)) / np.sqrt(var) if s != 0 else 0.0
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    out.update({'Kendall tau': s / (0.5 * n * (n - 1)), 'p value': p,
                'Trend': ('increasing' if s > 0 else 'decreasing') if p < alpha else 'no significant trend'})
    return out


def pettitt(years, values):
    years = np.asarray(years)
    x = np.asarray(values, dtype=float)
    ok = np.isfinite(x)
    years, x = years[ok], x[ok]
    n = x.size
    if n < 8:
        return {'Change year': None, 'K': np.nan, 'p value': np.nan}
    sgn = np.sign(x[None, :] - x[:, None])     # sgn[i, j] = sign(x_j - x_i)
    U = np.array([sgn[:t + 1, t + 1:].sum() for t in range(n - 1)])
    t = int(np.argmax(np.abs(U)))
    K = float(abs(U[t]))
    p = float(min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2))))
    # the change is after year t: the first year of the new state is years[t + 1]
    return {'Change year': int(years[t + 1]), 'K': K, 'p value': p,
            'Mean before': float(x[:t + 1].mean()), 'Mean after': float(x[t + 1:].mean())}


def table(annual, columns, year_col='WaterYear', alpha=0.05, prewhiten=False):
    rows = []
    for c in columns:
        if c not in annual.columns:
            continue
        v = pd.to_numeric(annual[c], errors='coerce').to_numpy(dtype=float)
        mk = mann_kendall(annual[year_col].to_numpy(), v, alpha, prewhiten)
        pt = pettitt(annual[year_col].to_numpy(), v)
        rows.append({'Series': c, **mk, 'Pettitt change year': pt['Change year'], 'Pettitt p value': pt['p value']})
    return pd.DataFrame(rows)
