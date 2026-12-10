# before and after a date: how much each annual metric changed, and the Range of Variability
# Approach (Richter et al. 1997, 1998).
#
# RVA: the 33rd and 67th percentiles of the 'before' years split each metric into low, middle and
# high categories, each expected to hold a third of the years. The hydrologic alteration of a
# category is (observed - expected) / expected for the 'after' years. 0 means no change; -1 means
# no 'after' year falls in that category.
#
# Richter, B.D., Baumgartner, J.V., Wigington, R., Braun, D.P. (1997). How much water does a river
#   need? Freshwater Biology 37, 231-249.
# Richter, B.D., Baumgartner, J.V., Braun, D.P., Powell, J. (1998). A spatial assessment of
#   hydrologic alteration within a river network. Regulated Rivers 14, 329-340.

import numpy as np
import pandas as pd
from scipy import stats


def compare(yearly, split_year, year_col='WaterYear', min_years=5):
    """yearly: one row per water year, one column per metric. Years before split_year are 'before'."""
    pre = yearly[yearly[year_col] < split_year]
    post = yearly[yearly[year_col] >= split_year]
    notes = []
    if len(pre) < min_years or len(post) < min_years:
        notes.append(f'{len(pre)} years before and {len(post)} after. With fewer than {min_years} on either side '
                     'the comparison means little.')
    rows = []
    for c in yearly.columns:
        if c == year_col:
            continue
        a = pd.to_numeric(pre[c], errors='coerce').dropna().to_numpy(dtype=float)
        b = pd.to_numeric(post[c], errors='coerce').dropna().to_numpy(dtype=float)
        if a.size < 2 or b.size < 2:
            continue
        ma, mb = np.median(a), np.median(b)
        try:
            p = stats.mannwhitneyu(a, b, alternative='two-sided').pvalue
        except ValueError:
            p = np.nan
        lo, hi = np.percentile(a, 33.333), np.percentile(a, 66.667)
        exp = b.size / 3.0
        obs = [(b < lo).sum(), ((b >= lo) & (b <= hi)).sum(), (b > hi).sum()]
        ha = [(o - exp) / exp for o in obs]
        if hi <= lo:
            # no spread before the split (e.g. a median that is always zero): the thirds don't exist
            ha = [np.nan, np.nan, np.nan]
        rows.append({'Metric': c, 'Median before': ma, 'Median after': mb,
                     'Change in median (%)': 100.0 * (mb - ma) / abs(ma) if ma != 0 else np.nan,
                     'Mann-Whitney p': p, 'RVA low limit': lo, 'RVA high limit': hi,
                     'Alteration, low': ha[0], 'Alteration, middle': ha[1], 'Alteration, high': ha[2]})
    out = pd.DataFrame(rows)
    return out, len(pre), len(post), notes
