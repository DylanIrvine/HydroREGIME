# synthetic daily flow records for the tests and the example data

import numpy as np
import pandas as pd


def tropical(years=30, seed=3, start='1980-01-01', baseflow=False, loss=0.25):
    # wet season storms Dec to Mar draining through a quick and a slow store. With baseflow=False the
    # slow store drains to nothing in the dry season (intermittent); with True it never does (perennial)
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=int(years * 365.25), freq='D')
    m = dates.month.to_numpy()
    wet = np.isin(m, [12, 1, 2, 3])
    rain = np.where(rng.random(len(dates)) < np.where(wet, 0.45, 0.02), rng.gamma(0.8, 25.0, len(dates)), 0.0)
    fast = slow = 0.0
    q = np.empty(len(dates))
    loss = 0.0 if baseflow else loss
    for i, r in enumerate(rain):
        fast = 0.55 * fast + 0.6 * r
        slow = 0.985 * slow + 0.25 * r
        q[i] = max(fast * 0.45 + slow * 0.015 - (0 if baseflow else loss), 0.0) + (0.3 if baseflow else 0.0)
    return pd.DataFrame({'Date': dates, 'Flow': q * 100.0})   # ML/d
