# writes example_tropical_river.csv: 31 years of made-up daily flow for a seasonal tropical river,
# with day-first dates, a few gaps and some text where a logger had no value

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from synthetic import tropical

df = tropical(years=31, seed=7, start='1985-09-01', loss=1.5)
out = pd.DataFrame({'Date': df['Date'].dt.strftime('%d/%m/%Y').str.lstrip('0'),
                    'Flow (ML/d)': df['Flow'].round(2).astype(object)})
for start, n in ((900, 3), (2400, 1), (5100, 25), (7300, 5)):
    out.loc[start:start + n - 1, 'Flow (ML/d)'] = ''
out.loc[[3000, 3001], 'Flow (ML/d)'] = '-'
with open(Path(__file__).with_name('example_tropical_river.csv'), 'w', newline='') as f:
    f.write('# Example daily flow record (made up) for HydroREGIME\n')
    out.to_csv(f, index=False)
