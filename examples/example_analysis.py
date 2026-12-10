# HydroREGIME without the app: load a flow record, check the dates, clean it, run everything,
# and write the tables to a workbook and a few figures to png.
#
# install (from the HydroREGIME folder, the one with pyproject.toml in it)
#
#   pip:
#     pip install -e .
#     pip install -e ".[app]"      # also gets streamlit if you want the app as well
#
#   conda:
#     conda create -n hydroregime python=3.11 numpy pandas scipy matplotlib xlsxwriter openpyxl
#     conda activate hydroregime
#     pip install -e . --no-deps
#
# then run this from the examples folder:  python example_analysis.py
# or step through it cell by cell (# %%) in Spyder or VS Code.

# %% imports
from pathlib import Path

import pandas as pd

from hydroregime import analyse, dates, inputs, kennard, outputs, plots, series

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
OUT.mkdir(exist_ok=True)

# %% read the file
# any csv/txt/xlsx. skip_rows is for lines of notes above the column names; lines starting
# with # are skipped anyway in text files
path = HERE / 'example_tropical_river.csv'
raw = inputs.read_table(path.read_bytes(), path.name, skip_rows=0)
print(raw.head())

# %% dates
# day first is the default. If the dates are a mess, look at what step_summary says before going on
d, unread = dates.parse(raw['Date'], dates.DAY_FIRST)
print('dates not read:', unread)
info = dates.step_summary(d)
print('from', info['first'], 'to', info['last'], '| most common step', dates.describe_step(info['modal_step_s']),
      '| backwards steps', info['n_backwards'], '| repeated', info['n_duplicates'])

# if there's a separate time column:
#   d, _ = dates.join_time(d, raw['Time'])
# or build clean dates from the first date and a step, and see where the file disagrees:
built = dates.build('1985-09-01', 86400, len(raw))
print(dates.first_mismatch_note(dates.compare(d, built)))

# %% clean it up
# flows in ML/d here; in_unit and out_unit can be any of units.FLOW (m³/s, L/s, ...)
prep = series.prepare(d, inputs.to_number(raw['Flow (ML/d)']), in_unit='ML/d', out_unit='ML/d', gap_warn_days=7)
for line in prep.notes + prep.warnings:
    print('-', line)
if len(prep.gaps):
    print(prep.gaps.to_string())

# %% run everything
# all the settings, with their defaults, are in analyse.Settings. Water year starts in September here.
s = analyse.Settings(start_month=9, area_km2=1500.0, zero_threshold=0.0, split_year=2000)
R = analyse.run(prep, s)

print(R['record'].to_string(index=False))
b = R['baseflow']
print(f"\nLyne and Hollick: alpha {b['lh']['alpha']:.4f}, BFI {b['lh']['bfi']:.3f} "
      f"(BFI {b['lh_default']['bfi']:.3f} with alpha = 0.925)")
print(f"Eckhardt: a {b['eck']['a']:.4f}, BFImax {b['eck']['bfimax']:.3f}, BFI {b['eck']['bfi']:.3f}")

print('\nflow permanence by decade')
print(R['permanence_periods'].to_string(index=False))

cls, name, path_taken, metrics, note = R['kennard']
print(f'\nKennard et al. (2010) class {cls}: {name}. {note}')
print(path_taken.to_string(index=False))

# %% just one thing on its own
# every function is usable by itself, e.g. the Kennard tree on any frame with Date and Q columns
print(kennard.classify(prep.daily)[1])

# %% figures
for name, fig in {
    'hydrograph': plots.hydrograph(prep.daily, prep.unit, log=True),
    'flow_duration_curve': plots.fdc({'Whole record': R['fdc']}, prep.unit),
    'permanence': plots.permanence(R['permanence_years'], R['permanence_periods']),
    'baseflow': plots.baseflow_plot(prep.daily, prep.unit, b['lh']['baseflow'], b['eck']['baseflow'],
                                    '1998-09-01', '2001-08-31'),
}.items():
    plots.add_watermark(fig)
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')

# %% workbook
settings = pd.DataFrame(list(R['settings'].items()), columns=['Setting', 'Value'])
sheets = {'Water years': R['annual'], 'Flow regime metrics': R['metrics'], 'IHA summary': R['iha_summary'],
          'MAG7': R['mag7'], 'Permanence by period': R['permanence_periods'], 'Trends': R['trends']}
(OUT / 'example_results.xlsx').write_bytes(outputs.workbook(settings, sheets))
print('\nwritten to', OUT)
