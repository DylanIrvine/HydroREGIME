# HydroREGIME
# flow regime statistics for a river hydrograph: summaries, flow duration, baseflow and recessions,
# ecological flow metrics, flow permanence and the Kennard class, floods and low flows, trends and change.
# Run with: streamlit run app.py

import datetime as dt
import io
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

from hydroregime import VERSION as APP_VERSION
from hydroregime import analyse, dates, extremes, fdc, inputs, kennard, outputs, periods, plots, rainfall, regime, run_counter, series, units

# %% page setup

APP_NAME = 'HydroREGIME'
APP_URL = 'https://hydroregime.streamlit.app/'
LOGO = 'logo/HydroREGIME_logo.png'
FAVICON = 'logo/HydroREGIME_icon.png'
EXAMPLE = 'examples/example_tropical_river.csv'

st.set_page_config(page_title=APP_NAME, page_icon=FAVICON)
ss = st.session_state

# %% header

head_text, head_logo = st.columns([3, 1], vertical_alignment='center')
with head_text:
    st.title(APP_NAME)
    st.subheader('Flow regime statistics for a river hydrograph')
    st.write('Dylan Irvine, Charles Darwin University.')
    st.caption(f'Version {APP_VERSION}')
with head_logo:
    try:
        st.image(LOGO, width='stretch')
    except Exception:
        pass

st.markdown(
    'HydroREGIME calculates the statistics that hydrologists and ecologists use to describe a river\'s flow: '
    'water year, seasonal and monthly summaries in the style of the Bureau of Meteorology\'s Hydrologic Reference '
    'Stations, flow duration curves, baseflow separation with the filter parameter taken from the recessions, '
    'the magnitude, frequency, duration, timing and rate of change of flows, flow permanence (perennial, '
    'intermittent or ephemeral) by decade, the Kennard et al. (2010) flow regime class, flood and low-flow '
    'frequency, trends, and the change in every metric before and after a date.\n\n'
    'Load the flow record and check the dates in the sidebar. The analyses are in the tabs below and '
    'update as you change their settings.\n\n'
    'The results are only as good as the record. Gaps are filled by straight lines, and every table says how much '
    'of each period was filled.')

if 'run_count' not in ss:
    ss['run_count'] = run_counter.get_runs()
if ss['run_count'] is not None:
    st.caption(f"This tool has been run {ss['run_count']:,} times.")

with st.expander('**Privacy and data handling**'):
    st.markdown(
        '**Your data**\n'
        '- Everything you upload is held in memory on the server for your session and discarded when it ends. '
        'Nothing is saved to a database or to permanent storage.\n'
        '- The results exist only in the files you download.\n\n'
        '**You**\n'
        '- No login, and no record kept by this app of who you are or where you are.\n'
        '- The only thing recorded is a single running total: the number of records analysed.\n\n'
        '**What this does not cover**\n'
        '- Processing happens on the server that hosts the app. On the public web version your data travel to that '
        'host (which may be outside Australia). The hosting provider and the Streamlit framework may keep their own '
        'logs under their own privacy policies.\n'
        '- If your data are confidential, contact the author about running the app on your own machine.')

with st.expander('**Background: the methods and their assumptions**'):
    st.markdown(
        '**Dates and gaps.** The record is put on a regular time step. Gaps are filled by linear interpolation '
        'between the values either side, whatever their length; gaps longer than the warning length (7 days by '
        'default) are flagged. A straight line across a long gap misses any event inside it and smooths the '
        'recession, which biases spell, pulse, flashiness and baseflow statistics. Sub-daily data are averaged to '
        'daily means; the highest value in each day is kept for flood peaks.\n\n'
        '**Periods.** A water year is labelled by the calendar year it starts in (with a September start, September '
        '2024 to August 2025 is 2024). Water years, seasons and months are reported only when the record covers all '
        'of them. Percentiles follow the exceedance convention: Q10 is the flow exceeded 10% of the time.\n\n'
        '**Baseflow.** The Lyne and Hollick (1979) filter is run forward, backward and forward again (three passes), '
        'with the record reflected at both ends to warm the filter up (Ladson et al. 2013). Its coefficient alpha is '
        '0.925 by convention (Nathan and McMahon 1990), a value chosen to look like manual separations, not derived '
        'from recession theory. Here alpha can instead be taken from the recessions: the chosen quantile (the median '
        'by default) of the daily ratio Q(t)/Q(t-1) on falling limbs at least 5 days long, after dropping the first '
        '2 days after each peak. That redefines alpha as a recession constant, so both values are reported. '
        'The Eckhardt (2005) filter has two parameters: the recession constant a, which really is a recession '
        'constant, and BFImax, the largest baseflow index the aquifer allows. a is taken from the slow end of the '
        'recessions (the 90th percentile of the daily ratio by default) and BFImax from the backward filter of '
        'Collischonn and Fan (2013), run separately on each flowing stretch. On intermittent rivers the backward '
        'filter gives a small BFImax, because the recessions run to zero; Eckhardt (2005) suggested 0.80 for '
        'perennial streams on porous aquifers, 0.50 for ephemeral streams on porous aquifers and 0.25 for perennial '
        'streams on hard rock aquifers. Recession analysis follows Brutsaert and Nieber (1977): -dQ/dt against Q on '
        'log axes, with a power law fitted to the lower envelope.\n\n'
        '**Flow regime metrics.** Grouped by the five components of the natural flow regime (Poff et al. 1997): '
        'magnitude, frequency, duration, timing and rate of change, plus variability and predictability (Colwell '
        '1974, with 11 log2 flow classes). Spells above a level are joined when they are separated by no more than '
        'the independence gap. Timing statistics use circular means, since day 365 is next to day 1. The 33 '
        'Indicators of Hydrologic Alteration (Richter et al. 1996) and the seven statistics of Archfield et al. '
        '(2014) (calculated as in USGS EflowStats) are also given.\n\n'
        '**Flow permanence.** A no-flow day has flow at or below the no-flow threshold. A water year (or the mean of '
        'a block of years) is perennial when it has no more than the set number of no-flow days, ephemeral when it '
        'flows on no more than the set share of days, and intermittent otherwise. Definitions vary, so both limits '
        'can be changed.\n\n'
        '**Kennard class.** Kennard et al. (2010) grouped 830 Australian gauges into 12 flow regime classes and '
        'gave a classification tree that assigns a new gauge to a class from 12 metrics (their Fig. 8; 81% of the '
        '830 gauges correctly classified). The tree is applied here with the metrics defined as in their Appendix '
        'S1. It was built from unregulated gauges with at least 15 years of record between 1965 and 2000, so treat '
        'the class for a regulated, short or recent record with care, and look at the close calls.\n\n'
        '**Floods and low flows.** Annual maxima of daily (and, for sub-daily data, instantaneous) flow and annual '
        'minima of the 7-day mean are fitted by L-moments (Hosking and Wallis 1997), with a bootstrap 90% interval. '
        'Years with zero flow are handled by total probability. These are indicative: design flood estimates follow '
        'Australian Rainfall and Runoff.\n\n'
        '**Trends and change.** Mann-Kendall test with the Sen slope (optionally with trend-free pre-whitening, '
        'Yue et al. 2002), and the Pettitt (1979) change point. Before and after a date: change in the median, '
        'Mann-Whitney test, and the Range of Variability Approach (Richter et al. 1997).')

with st.expander('**How to cite and references**'):
    st.write(
        'This app:\n\n'
        f'Irvine, D.J. ({dt.date.today().year}). {APP_NAME} (version {APP_VERSION}) [Web application]. '
        f'Charles Darwin University. {APP_URL}\n\n'
        'References:\n\n'
        'Archfield, S.A., Kennen, J.G., Carlisle, D.M., Wolock, D.M. (2014). An objective and parsimonious approach '
        'for classifying natural flow regimes at a continental scale. River Research and Applications 30(9), '
        '1166-1183.\n\n'
        'Brutsaert, W., Nieber, J.L. (1977). Regionalized drought flow hydrographs from a mature glaciated plateau. '
        'Water Resources Research 13(3), 637-643.\n\n'
        'Clausen, B., Biggs, B.J.F. (2000). Flow variables for ecological studies in temperate streams: groupings '
        'based on covariance. Journal of Hydrology 237, 184-197.\n\n'
        'Collischonn, W., Fan, F.M. (2013). Defining parameters for Eckhardt\'s digital baseflow filter. '
        'Hydrological Processes 27(18), 2614-2622.\n\n'
        'Colwell, R.K. (1974). Predictability, constancy, and contingency of periodic phenomena. Ecology 55(5), '
        '1148-1153.\n\n'
        'Eckhardt, K. (2005). How to construct recursive digital filters for baseflow separation. Hydrological '
        'Processes 19(2), 507-515.\n\n'
        'Hosking, J.R.M., Wallis, J.R. (1997). Regional frequency analysis: an approach based on L-moments. '
        'Cambridge University Press.\n\n'
        'Kennard, M.J., Pusey, B.J., Olden, J.D., Mackay, S.J., Stein, J.L., Marsh, N. (2010). Classification of '
        'natural flow regimes in Australia to support environmental flow management. Freshwater Biology 55(1), '
        '171-193.\n\n'
        'Ladson, A.R., Brown, R., Neal, B., Nathan, R. (2013). A standard approach to baseflow separation using the '
        'Lyne and Hollick filter. Australasian Journal of Water Resources 17(1), 25-34.\n\n'
        'Lyne, V., Hollick, M. (1979). Stochastic time-variable rainfall-runoff modelling. Institute of Engineers '
        'Australia National Conference, 89-93.\n\n'
        'Nathan, R.J., McMahon, T.A. (1990). Evaluation of automated techniques for base flow and recession '
        'analyses. Water Resources Research 26(7), 1465-1473.\n\n'
        'Pettitt, A.N. (1979). A non-parametric approach to the change-point problem. Applied Statistics 28(2), '
        '126-135.\n\n'
        'Poff, N.L., Allan, J.D., Bain, M.B., Karr, J.R., Prestegaard, K.L., Richter, B.D., Sparks, R.E., Stromberg, '
        'J.C. (1997). The natural flow regime. BioScience 47(11), 769-784.\n\n'
        'Richter, B.D., Baumgartner, J.V., Powell, J., Braun, D.P. (1996). A method for assessing hydrologic '
        'alteration within ecosystems. Conservation Biology 10(4), 1163-1174.\n\n'
        'Richter, B.D., Baumgartner, J.V., Wigington, R., Braun, D.P. (1997). How much water does a river need? '
        'Freshwater Biology 37, 231-249.\n\n'
        'Yue, S., Pilon, P., Phinney, B., Cavadias, G. (2002). The influence of autocorrelation on the ability to '
        'detect trend in hydrological series. Hydrological Processes 16, 1807-1829.')


def tidy(df, sig=4):
    # round floats to a few significant figures for display
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: float(f'{v:.{sig}g}') if np.isfinite(v) else v)
    return out


def table(df, **kw):
    st.dataframe(tidy(df), hide_index=True, width='stretch', **kw)


# %% sidebar 1. the file

SB = st.sidebar
st.markdown('<style>[data-testid="stSidebar"] {min-width: 400px; max-width: 560px;}</style>', unsafe_allow_html=True)
SB.markdown(f'## {APP_NAME} set-up')
SB.caption('Load the record and check the dates here; this is done once. The analyses and their settings are in '
           'the main window.')

SB.header('1. Flow record')
up = SB.file_uploader('Spreadsheet or text file (CSV, TXT, XLSX, XLS)', type=['csv', 'txt', 'xlsx', 'xlsm', 'xls', 'ods'])
# a new upload switches the example off (otherwise the toggle, on by default, would keep the example in use)
up_id = None if up is None else (up.name, up.size)
if up_id is not None and ss.get('last_upload') != up_id:
    ss['use_example'] = False
ss['last_upload'] = up_id
ss.setdefault('use_example', True)
use_example = SB.toggle('Use the example record instead', key='use_example',
                        help='Thirty years of made-up daily flow for a seasonal tropical river, with dates written '
                             'day first and a few gaps.')
if up is not None and not use_example:
    data, name = up.getvalue(), up.name
elif use_example:
    with open(EXAMPLE, 'rb') as f:
        data, name = f.read(), EXAMPLE
else:
    st.info('Load a flow record in the sidebar, or switch on the example record.')
    st.stop()

sheets = inputs.sheet_names(data, name)
sheet = SB.selectbox('Sheet', sheets, key='sheet') if len(sheets) > 1 else (sheets[0] if sheets else None)
c1, c2 = SB.columns(2)
skip = c1.number_input('Rows to skip at the top', min_value=0, value=0, step=1, key='skip',
                       help='Lines of notes above the column names.')
has_header = c2.toggle('First row has column names', value=True, key='header')
try:
    raw = inputs.read_table(data, name, sheet, skip, has_header)
except Exception as exc:
    SB.error(f'Could not read the file: {exc}')
    st.stop()
with SB.expander(f'First rows of the file ({len(raw):,} rows)'):
    st.dataframe(raw.head(12), hide_index=True)

SB.header('2. Columns')
cols = list(raw.columns)
g_date, g_time, g_flow = inputs.guess_columns(raw)
date_col = SB.selectbox('Date (or date and time)', cols, index=cols.index(g_date) if g_date in cols else 0,
                        key=f'date_col_{name}')
time_opts = ['(none: no separate time column)'] + [c for c in cols if c != date_col]
time_col = SB.selectbox('Separate time column', time_opts,
                        index=time_opts.index(g_time) if g_time in time_opts else 0, key=f'time_col_{name}',
                        help='If the date and the time of day are in two columns, choose the time here and they '
                             'are joined.')
time_col = None if time_col.startswith('(none') else time_col
flow_opts = [c for c in cols if c not in (date_col, time_col)]
flow_col = SB.selectbox('Flow', flow_opts, index=flow_opts.index(g_flow) if g_flow in flow_opts else 0,
                        key=f'flow_col_{name}')

# %% sidebar 3. dates

SB.header('3. Dates')
guess = dates.infer_dayfirst(raw[date_col])
modes = dates.MODES
default_mode = dates.MONTH_FIRST if guess is False else dates.DAY_FIRST
if pd.api.types.is_numeric_dtype(raw[date_col]) and raw[date_col].dropna().between(1, 2958465).all():
    default_mode = dates.SERIAL
mode = SB.radio('How the dates are written', modes, index=modes.index(default_mode), key=f'date_mode_{name}',
                help='Ambiguous dates such as 1/2/2020 are read the way chosen here. The choice is checked below: '
                     'dates that run backwards usually mean day and month are swapped.')
if guess is not None:
    SB.caption(f"From the values themselves, the dates look {'day' if guess else 'month'} first.")
fmt = None
if mode == dates.FORMAT:
    fmt = SB.text_input('Format', value='%d/%m/%Y %H:%M', key='date_fmt',
                        help='Python strptime codes: %d day, %m month, %Y four-digit year, %y two-digit year, '
                             '%H hour, %M minute, %S second, %b month name (Jan).')
file_dates, unread = dates.parse(raw[date_col], mode, fmt)
if time_col is not None:
    file_dates, t_unread = dates.join_time(file_dates, raw[time_col])
    if t_unread:
        SB.warning(f'{t_unread:,} times could not be read; those rows are taken as midnight.')

build = SB.toggle('Build the dates from a start and a time step', key='build_dates',
                  help='For a messy or missing date column: give the first date and time and the step between rows, '
                       'and a clean set of dates is made, one per row, and compared with the file.')
built = None
if build:
    first_guess = file_dates[file_dates.notna()][0] if file_dates.notna().any() else pd.Timestamp('2000-01-01')
    c1, c2 = SB.columns(2)
    b_date = c1.date_input('First date', value=first_guess.date(), min_value=dt.date(1800, 1, 1),
                           max_value=dt.date(2100, 12, 31), key='b_date', format='DD/MM/YYYY')
    b_time = c2.time_input('First time', value=first_guess.time(), key='b_time', step=60)
    c1, c2 = SB.columns(2)
    b_step = c1.number_input('Time step', min_value=0.001, value=1.0, key='b_step', format='%g')
    b_unit = c2.selectbox('Unit', list(units.STEP), index=3, key='b_unit')
    built = dates.build(pd.Timestamp.combine(b_date, b_time), b_step * units.STEP[b_unit], len(raw))
    choices = ['The built dates', 'The dates in the file']
    use = SB.radio('Use', choices, key='use_dates', horizontal=True)
    the_dates = built if use == choices[0] else file_dates
else:
    the_dates = file_dates

# %% sidebar 4. units and cleaning

SB.header('4. Units and gaps')
unit_list = list(units.FLOW)
c1, c2 = SB.columns(2)
g_unit = inputs.guess_unit(flow_col)
in_unit = c1.selectbox('Unit in the file', unit_list, index=unit_list.index(g_unit), key=f'in_unit_{name}_{flow_col}',
                       help='Guessed from the column name where it says (e.g. "Discharge (m3/s)"); check it.')
out_unit = c2.selectbox('Unit for results', unit_list, index=0, key='out_unit',
                        help='Every flow in the tables and figures is given in this unit. Volumes are in ML and GL.')
c1, c2 = SB.columns(2)
gap_warn = c1.number_input('Warn about gaps longer than (days)', min_value=1.0, value=7.0, step=1.0, key='gap_warn')
negatives = c2.radio('Negative flows', ['Treat as missing', 'Keep'], key='negatives')
day_start = SB.selectbox('For sub-daily data, a day starts at', [0, 9], format_func=lambda h: f'{h:02d}:00',
                         key='day_start', help='Midnight is usual for flow; 9 am matches the rainfall day.')

SB.header('5. Catchment and periods')
area = SB.number_input('Catchment area (km², optional)', min_value=0.0, value=0.0, step=10.0, key='area',
                       help='Needed for runoff in mm and for the rainfall analyses. Leave at 0 if not known.')
start_month = SB.selectbox('Water year starts in', list(range(1, 13)), index=8,
                           format_func=lambda m: periods.MONTHS[m - 1], key='start_month',
                           help='September suits the wet-dry tropics (the year starts in the dry season). The water '
                                'year is labelled by the year it starts in.')
OWN = 'My own seasons'
scheme_choice = SB.selectbox('Seasons', list(periods.SEASON_SCHEMES) + [OWN], key='scheme',
                             help='Used for the seasonal summaries, the exceedance flows by season and the share of '
                                  'flow in each season.')
scheme = scheme_choice
if scheme_choice == OWN:
    SB.caption('Name each season and give the month it starts. Each runs to the month before the next one starts, '
               'so the whole year is covered once. They are reported in the order of this table.')
    month_names = list(periods.MONTHS)
    ss.setdefault('own_seasons', pd.DataFrame({'Season': ['Summer', 'Autumn', 'Winter', 'Spring'],
                                               'Starts in': ['Dec', 'Mar', 'Jun', 'Sep']}))
    own = SB.data_editor(ss['own_seasons'], num_rows='dynamic', hide_index=True, width='stretch', key='own_ed',
                         column_config={'Season': st.column_config.TextColumn('Season', required=True),
                                        'Starts in': st.column_config.SelectboxColumn('Starts in', options=month_names,
                                                                                      required=True)})
    own = own.dropna()
    try:
        scheme = periods.from_starts(own['Season'], [month_names.index(m) + 1 for m in own['Starts in']])
    except ValueError as exc:
        SB.error(f'{exc} Using the Southern Hemisphere seasons until this is fixed.')
        scheme = periods.DEFAULT_SCHEME
SB.caption(periods.describe(scheme) + '.')

SB.header('6. Rainfall (optional)')
rain_src = SB.radio('Daily rainfall (mm)', ['None', 'A column in the flow file', 'A separate file'], key='rain_src',
                    help='For the runoff coefficient, the elasticity of flow to rainfall and the lag between the rain '
                         'and flow seasons. A HydroSILO or HydroPOINT export works as a separate file.')
rain_dates = rain_vals = None
if rain_src == 'A column in the flow file':
    rc = SB.selectbox('Rainfall column', [c for c in cols if c not in (date_col, time_col, flow_col)], key='rain_col')
    rain_dates, rain_vals = the_dates, inputs.to_number(raw[rc])
elif rain_src == 'A separate file':
    rup = SB.file_uploader('Rainfall file', type=['csv', 'txt', 'xlsx', 'xls'], key='rain_up')
    if rup is not None:
        try:
            rt = inputs.read_table(rup.getvalue(), rup.name)
            c1, c2 = SB.columns(2)
            rdc = c1.selectbox('Date column', list(rt.columns), key='rain_date_col')
            rvc = c2.selectbox('Rainfall column', [c for c in rt.columns if c != rdc], key='rain_val_col')
            rmode = dates.DAY_FIRST if dates.infer_dayfirst(rt[rdc]) is not False else dates.MONTH_FIRST
            rain_dates, _ = dates.parse(rt[rdc], rmode)
            rain_vals = inputs.to_number(rt[rvc])
        except Exception as exc:
            SB.error(f'Could not read the rainfall file: {exc}')

# %% check the dates and prepare the series

flow_raw = inputs.to_number(raw[flow_col])


@st.cache_data(show_spinner='Preparing the record...', max_entries=4)
def prepare(the_dates, flow, in_unit, out_unit, negatives, gap_warn, day_start):
    return series.prepare(the_dates, flow, in_unit, out_unit, 'missing' if negatives == 'Treat as missing' else 'keep',
                          gap_warn, day_start)


summary = dates.step_summary(the_dates)
problems = []
if summary['n_read'] < 2:
    problems.append('Fewer than two dates could be read. Change how the dates are read, or build them from a start '
                    'and a time step.')
try:
    prep = None if problems else prepare(pd.DatetimeIndex(the_dates).as_unit('ns').to_numpy(), flow_raw, in_unit, out_unit, negatives,
                                         gap_warn, day_start)
except ValueError as exc:
    problems.append(str(exc))
    prep = None

# %% settings kept in the session (so the analysis can run before the widgets are drawn)

S_DEFAULTS = analyse.Settings()
DEFAULTS = {
    'zero_thr': 0.0, 'lh_mode': 'From the recessions', 'lh_alpha': S_DEFAULTS.lh_alpha, 'lh_passes': 3,
    'rec_min': S_DEFAULTS.rec_min_length, 'rec_skip': S_DEFAULTS.rec_skip_days, 'rec_q': S_DEFAULTS.rec_quantile,
    'eck_on': True, 'eck_a_mode': 'From the recessions', 'eck_q': S_DEFAULTS.eck_quantile, 'eck_a': S_DEFAULTS.eck_a,
    'bfimax_mode': 'Backward filter (Collischonn and Fan)', 'bfimax': S_DEFAULTS.eck_bfimax,
    'high_how': S_DEFAULTS.high_how, 'high_val': S_DEFAULTS.high_value, 'low_how': S_DEFAULTS.low_how,
    'low_val': S_DEFAULTS.low_value, 'merge_gap': S_DEFAULTS.merge_gap_days,
    'per_max': S_DEFAULTS.perennial_max_days, 'eph_max': S_DEFAULTS.ephemeral_max_flow_pct, 'plen': 10,
    'panchor': 'Calendar decades (1970-1979 ...)', 'flood_dist': 'GEV', 'low_dist': 'LP3',
    'alpha_t': 0.05, 'prewhiten': False, 'split_on': False, 'split_year': None,
}
for k, v in DEFAULTS.items():
    ss.setdefault(k, v)


def current_settings(years):
    split = None
    if ss['split_on'] and years:
        split = int(ss['split_year']) if ss['split_year'] is not None else int(years[len(years) // 2])
    return analyse.Settings(
        start_month=int(start_month), season_scheme=scheme, area_km2=float(area) if area > 0 else None,
        zero_threshold=float(ss['zero_thr']),
        lh_alpha_from_recession=ss['lh_mode'] == 'From the recessions', lh_alpha=float(ss['lh_alpha']),
        lh_passes=int(ss['lh_passes']), rec_min_length=int(ss['rec_min']), rec_skip_days=int(ss['rec_skip']),
        rec_quantile=float(ss['rec_q']), eckhardt=bool(ss['eck_on']),
        eck_a_from_recession=ss['eck_a_mode'] == 'From the recessions', eck_quantile=float(ss['eck_q']),
        eck_a=float(ss['eck_a']), eck_bfimax_backward=ss['bfimax_mode'].startswith('Backward'),
        eck_bfimax=float(ss['bfimax']), high_how=ss['high_how'], high_value=float(ss['high_val']),
        low_how=ss['low_how'], low_value=float(ss['low_val']), merge_gap_days=int(ss['merge_gap']),
        perennial_max_days=float(ss['per_max']), ephemeral_max_flow_pct=float(ss['eph_max']),
        period_length=int(ss['plen']), period_anchor='decade' if ss['panchor'].startswith('Calendar') else 'record',
        flood_dist=ss['flood_dist'], low_dist=ss['low_dist'], trend_alpha=float(ss['alpha_t']),
        prewhiten=bool(ss['prewhiten']), split_year=split)


@st.cache_data(show_spinner='Calculating...', max_entries=6)
def run_all(_prep, key, settings, rain):
    return analyse.run(_prep, settings, rain=rain)


@st.cache_data(max_entries=50)
def count_run(key):
    total = run_counter.increment_runs()
    if total is not None:
        ss['run_count'] = total
    return True


# %% figures

FIGURES = {}
with st.expander('**Figure options** (resolution)'):
    FIGURE_DPI = st.radio('Download resolution (dpi)', [300, 600], horizontal=True, key='dpi')
    st.caption('Each figure has its own download button. "Made using HydroREGIME" sits in a strip below each '
               'figure so it can be cropped off.')


def show(fig, name):
    plots.add_watermark(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=FIGURE_DPI, bbox_inches='tight')
    st.pyplot(fig)
    FIGURES[name] = buffer.getvalue()
    st.download_button(f'Download PNG ({FIGURE_DPI} dpi)', FIGURES[name], file_name=f'{name}.png', mime='image/png',
                       on_click='ignore', key=f'dl_{name}')


# %% tabs

# the tabs wrap onto a second line instead of hiding behind a scroll arrow (the selectors cover the
# older baseweb tabs and the newer ones)
st.markdown('<style>'
            '[data-testid="stTabs"] [role="tablist"], .stTabs [data-baseweb="tab-list"] '
            '{flex-wrap: wrap !important; overflow: visible !important; row-gap: 0.2rem;}'
            '[data-testid="stTabs"] [role="tablist"] > button, .stTabs [data-baseweb="tab-list"] > button '
            '{display: none !important;}'
            '</style>', unsafe_allow_html=True)
TABS = st.tabs(['Data check', 'Summary', 'Flow duration', 'Baseflow', 'Flow regime', 'Permanence and class',
                'Floods and low flows', 'Trends and change', 'Rainfall', 'Downloads'])

with TABS[0]:
    st.subheader('Dates')
    c1, c2, c3 = st.columns(3)
    c1.metric('Rows', f"{summary['n']:,}")
    c2.metric('Dates read', f"{summary['n_read']:,}")
    c3.metric('Most common step', dates.describe_step(summary['modal_step_s']) if np.isfinite(summary['modal_step_s']) else '-')
    if summary['first'] is not None:
        st.write(f"From **{summary['first']}** to **{summary['last']}**.")
    if unread and not (build and ss.get('use_dates') == 'The built dates'):
        st.warning(f'{unread:,} date values could not be read. Change how the dates are read, give a format, or build '
                   'the dates from a start and a time step.')
    if summary['n_backwards']:
        hint = dates.order_hint(raw[date_col], mode, fmt)
        st.warning(f"{summary['n_backwards']:,} steps go backwards in time. " + (hint or 'The rows will be sorted.'))
    if summary['n_duplicates']:
        st.warning(f"{summary['n_duplicates']:,} timestamps are repeated; their flows will be averaged.")
    if summary['n_irregular']:
        st.info(f"{summary['n_irregular']:,} steps differ from the most common step. They are listed below.")
    with st.expander('Time steps in the record'):
        table(summary['steps'])
    if build:
        st.subheader('Built dates against the file')
        cmp = dates.compare(file_dates, built)
        st.write(dates.first_mismatch_note(cmp))
        if len(cmp):
            table(cmp.head(500))
            if len(cmp) > 500:
                st.caption('The first 500 differences are shown.')
    for p in problems:
        st.error(p)
    if prep is None:
        st.stop()

    st.subheader('Cleaning and gaps')
    for n_ in prep.notes:
        st.write('- ' + n_)
    for w_ in prep.warnings:
        st.warning(w_)
    if len(prep.gaps):
        with st.expander(f'Gaps ({len(prep.gaps):,})'):
            table(prep.gaps)
    st.subheader('Hydrograph')
    log_h = st.toggle('Log scale', key='log_h')
    show(plots.hydrograph(prep.daily, prep.unit, log_h, prep.subdaily if prep.is_subdaily else None), 'hydrograph')
    st.caption('Interpolated values are in yellow.')
    st.subheader('Record coverage')
    show(plots.availability(prep.daily, start_month), 'record_coverage')

daily = prep.daily
U = prep.unit
years = periods.complete_water_years(daily, start_month)
if not years:
    st.error('The record does not cover a single complete water year, so most analyses cannot run. Check the dates, '
             'or change the month the water year starts in.')
    st.stop()
if ss['split_year'] is None or ss['split_year'] not in years:
    ss['split_year'] = int(years[len(years) // 2])

rain = rainfall.align(daily, rain_dates, rain_vals) if rain_vals is not None and rain_dates is not None else None
S = current_settings(years)
key = (name, int(pd.util.hash_pandas_object(daily, index=False).sum()), U)
try:
    R = run_all(prep, key, S, None if rain is None else tuple(np.nan_to_num(rain, nan=-1)))
except Exception as exc:
    st.error(f'The analysis failed: {exc}')
    st.stop()
count_run((key, S.zero_threshold))
nb = len(years)

# %% summary
with TABS[1]:
    c1, c2 = st.columns(2)
    vunit = c1.selectbox('Volume unit for the plots', units.VOLUME_TOTALS, index=1, key='vol_unit')
    log_v = c2.toggle('Log scale for the volume plots', key='log_vol',
                      help='Months or seasons with no flow sit on a linear stretch at the bottom of the axis.')
    vf = float(units.ml_to(1.0, vunit))        # ML to the chosen unit
    st.subheader('The record')
    table(R['record'])
    st.subheader('Water years')
    st.caption(f'Complete water years only. Each water year is labelled by the year it starts in: water year 1990 is '
               f'{plots.year_label(1990, start_month)} (starting 1 {periods.MONTHS[start_month - 1]} 1990). Q10 is the '
               'flow exceeded 10% of the time (a high flow), Q90 the flow exceeded 90% of the time (a low flow). '
               'PercentInterpolated is the share of days filled by interpolation.')
    table(R['annual'])
    ann_v = R['annual'].assign(V=R['annual']['Volume (GL)'] * 1000.0 * vf)
    show(plots.annual_bars(ann_v, 'V', f'Annual volume ({vunit})', log=log_v), 'annual_volume')
    st.subheader('Seasons and months')
    order = periods.season_order(scheme)
    if len(R['seasonal']):
        show(plots.boxes(R['seasonal'].assign(V=R['seasonal']['Volume (ML)'] * vf), 'Season', 'V', order,
                         f'Seasonal volume ({vunit})', log=log_v), 'seasonal_volume')
    if len(R['monthly']):
        wy_months = [periods.MONTHS[(start_month - 1 + i) % 12] for i in range(12)]
        show(plots.boxes(R['monthly'].assign(V=R['monthly']['Volume (ML)'] * vf), 'MonthName', 'V', wy_months,
                         f'Monthly volume ({vunit})', log=log_v), 'monthly_volume')
    with st.expander('Seasonal table'):
        table(R['seasonal'])
    with st.expander('Monthly table'):
        table(R['monthly'])
    st.subheader('Flow through the year')
    log_e = st.toggle('Log scale', key='log_env')
    show(plots.envelope(R['envelope'], U, start_month, log_e), 'day_of_year_envelope')
    st.caption('The spread of daily flow on each day of the water year, across all complete water years.')
    hl = st.selectbox('Show a water year in black', [None] + years, key='cum_hl',
                      format_func=lambda y: '(none)' if y is None else plots.year_label(y, start_month))
    show(plots.cumulative(R['cumulative'], start_month, hl, vunit, 1000.0 * vf, log_v), 'cumulative_volume')
    with st.expander('Timing of annual flow (days by which 25, 50 and 75% of the volume has passed)'):
        table(R['timing'])

# %% flow duration
with TABS[2]:
    curves = {'Whole record': R['fdc']}
    if S.split_year is not None:
        curves = {f'Before {S.split_year}': fdc.curve(daily.loc[periods.water_year(daily['Date'], start_month) < S.split_year, 'Q']),
                  f'{S.split_year} on': fdc.curve(daily.loc[periods.water_year(daily['Date'], start_month) >= S.split_year, 'Q'])}
    log_f = st.toggle('Log scale', value=True, key='log_fdc')
    show(plots.fdc(curves, U, log_f), 'flow_duration_curve')
    if S.split_year is not None:
        st.caption('Split at the date set in the Trends and change tab.')
    st.subheader('Exceedance flows')
    table(R['exceedance'])
    st.subheader('Shape of the curve')
    table(R['fdc_signatures'])

# %% baseflow
with TABS[3]:
    bf = R['baseflow']
    with st.expander('**Baseflow settings**', expanded=False):
        st.markdown('**Lyne and Hollick**')
        c1, c2, c3 = st.columns(3)
        c1.radio('Alpha', ['From the recessions', 'Set by hand'], key='lh_mode')
        c2.number_input('Alpha (by hand)', min_value=0.5, max_value=0.999, step=0.005, format='%.3f', key='lh_alpha',
                        disabled=ss['lh_mode'] != 'Set by hand')
        c3.selectbox('Passes', [3, 5, 7, 9], key='lh_passes')
        st.markdown('**Recessions**')
        c1, c2, c3 = st.columns(3)
        c1.number_input('Shortest recession (days)', min_value=3, max_value=30, step=1, key='rec_min')
        c2.number_input('Days dropped after a peak', min_value=0, max_value=10, step=1, key='rec_skip')
        c3.number_input('Quantile of the daily ratio for alpha', min_value=0.05, max_value=0.95, step=0.05,
                        key='rec_q', help='The median by default. Lower quantiles sample the fast part of the '
                                          'recessions, higher ones the slow part.')
        st.markdown('**Eckhardt**')
        st.toggle('Also run the Eckhardt filter', key='eck_on')
        c1, c2 = st.columns(2)
        c1.radio('Recession constant a', ['From the recessions', 'Set by hand'], key='eck_a_mode')
        c1.number_input('Quantile of the daily ratio for a', min_value=0.5, max_value=0.99, step=0.01, key='eck_q',
                        disabled=ss['eck_a_mode'] != 'From the recessions')
        c1.number_input('a (by hand)', min_value=0.5, max_value=0.999, step=0.005, format='%.3f', key='eck_a',
                        disabled=ss['eck_a_mode'] == 'From the recessions')
        c2.radio('BFImax', ['Backward filter (Collischonn and Fan)', 'Set by hand'], key='bfimax_mode')
        c2.number_input('BFImax (by hand)', min_value=0.05, max_value=0.95, step=0.05, key='bfimax',
                        disabled=ss['bfimax_mode'].startswith('Backward'))
    rec = bf['recession']
    lines = []
    if ss['lh_mode'] == 'From the recessions' and np.isfinite(rec['alpha']):
        lines.append(f"Lyne and Hollick alpha from the recessions: **{bf['lh']['alpha']:.4f}** "
                     f"({rec['n_segments']} recessions, {rec['n_ratios']:,} days; daily ratio quartiles "
                     f"{rec['q25']:.4f}, {rec['q50']:.4f}, {rec['q75']:.4f}). BFI **{bf['lh']['bfi']:.3f}**, against "
                     f"**{bf['lh_default']['bfi']:.3f}** with the conventional 0.925.")
        if rec['q75'] - rec['q25'] > 0.1:
            st.warning('The daily recession ratio has a wide spread, so the derived alpha depends on the quantile '
                       'chosen. Report the quartiles with it.')
    else:
        if bf.get('lh_alpha_fallback'):
            st.warning('Too few recession days to derive alpha; 0.925 was used.')
        lines.append(f"Lyne and Hollick alpha **{bf['lh']['alpha']:.4f}**, BFI **{bf['lh']['bfi']:.3f}**.")
    if 'eck' in bf:
        e = bf['eck']
        from hydroregime.baseflow import recession_constant_days
        lines.append(f"Eckhardt: a **{e['a']:.4f}** (recession constant {recession_constant_days(e['a']):.0f} days), "
                     f"BFImax **{e['bfimax']:.3f}**, BFI **{e['bfi']:.3f}**.")
        if S.eck_bfimax_backward and (daily['Q'] <= S.zero_threshold).mean() > 0.01:
            st.info('This river stops flowing, and on intermittent rivers the backward filter gives a small BFImax '
                    'because the recessions run to zero. Consider setting BFImax by hand (Eckhardt 2005: 0.50 for '
                    'ephemeral streams on porous aquifers).')
    for ln in lines:
        st.write(ln)
    wy = st.select_slider('Water years to plot', options=years, value=(years[0], years[min(2, len(years) - 1)]),
                          key='bf_years')
    s0 = pd.Timestamp(year=int(wy[0]), month=start_month, day=1)
    s1 = pd.Timestamp(year=int(wy[1]) + 1, month=start_month, day=1) - pd.Timedelta(days=1)
    log_b = st.toggle('Log scale', key='log_bf')
    how = ('from the recessions' if ss['lh_mode'] == 'From the recessions' and not bf.get('lh_alpha_fallback')
           else 'set by hand' if ss['lh_mode'] == 'Set by hand' else 'default')
    lh_lab = f"Lyne and Hollick: α = {bf['lh']['alpha']:.4f} ({how}), BFI {bf['lh']['bfi']:.3f}"
    eck_lab = None
    if 'eck' in bf:
        eck_lab = (f"Eckhardt: a = {bf['eck']['a']:.4f}, BFImax = {bf['eck']['bfimax']:.3f}, "
                   f"BFI {bf['eck']['bfi']:.3f}")
    show(plots.baseflow_plot(daily, U, bf['lh']['baseflow'], bf['eck']['baseflow'] if 'eck' in bf else None, s0, s1,
                             log_b, lh_lab, eck_lab), 'baseflow')
    st.caption('BFI in the legend is for the whole record, not just the years plotted.')
    bfi_cols = [c for c in R['annual'].columns if c.startswith('BFI')]
    if bfi_cols:
        show(plots.annual_bars(R['annual'], bfi_cols[0], f'Annual {bfi_cols[0]}', colour=plots.LH), 'annual_bfi')
    st.subheader('Recessions')
    ra_ = bf['recession_analysis']
    info = {'ratios': rec.get('ratios'), 'lh': bf['lh']['alpha'], 'eck': bf['eck']['a'] if 'eck' in bf else np.nan}
    show(plots.recession(ra_, info, U), 'recessions')
    if np.isfinite(ra_['b']):
        st.write(f"Lower envelope: -dQ/dt = {ra_['a']:.3g} Q^{ra_['b']:.2f} (R² {ra_['r_squared']:.2f}, "
                 f"{ra_['n_points']:,} points). b near 1 is a linear store (an exponential recession); 1.5 the late "
                 "Boussinesq solution; 3 the early one.")

# %% regime
with TABS[4]:
    with st.expander('**Thresholds**', expanded=True):
        c1, c2 = st.columns(2)
        c1.number_input(f'No-flow threshold ({U})', min_value=0.0, step=0.01, format='%g', key='zero_thr',
                        help='Flow at or below this counts as no flow. 0 is strict; a small value allows for gauges '
                             'that never read exactly zero. Used in every tab.')
        c2.number_input('Spells this close together are one (days)', min_value=0, max_value=30, step=1, key='merge_gap',
                        help='Independence rule for high spells and flood events.')
        c1, c2 = st.columns(2)
        c1.selectbox('High spells: level', regime.HIGH_DEFS, key='high_how')
        c1.number_input('Value', key='high_val', format='%g',
                        help='Exceedance %, multiplier of the median, or a flow, as chosen above.')
        c2.selectbox('Low spells: level', regime.LOW_DEFS, key='low_how')
        c2.number_input('Value', key='low_val', format='%g')
        st.caption(f"High spell level: {R['high_level']:.4g} {U}. Low spell level: {R['low_level']:.4g} {U}.")
    comps = R['metrics']['Component'].unique()
    for comp in comps:
        st.markdown(f'**{comp}**')
        table(R['metrics'][R['metrics']['Component'] == comp].drop(columns='Component'))
    st.subheader('Spells each water year')
    sp = R['annual_spells']
    show(plots.spells_per_year(sp, ['High spells: number', 'Low spells: number', 'No-flow spells: number'],
                               ['High spells', 'Low spells', 'No-flow spells']), 'spells_per_year')
    with st.expander('Spells per water year (table)'):
        table(sp)
    with st.expander(f"Every high spell ({len(R['high_spells']):,})"):
        table(R['high_spells'])
    with st.expander(f"Every no-flow spell ({len(R['no_flow_spells']):,})"):
        table(R['no_flow_spells'])
    st.subheader('Timing')
    tmax = R['ams'][['WaterYear', 'Date']].copy()
    tmax['Day'] = periods.water_year_day(tmax['Date'], start_month)
    show(plots.timing(tmax, 'Date of the annual maximum', start_month), 'timing_of_maximum')
    if len(R['onset']):
        with st.expander('Start and end of the flow season each year (anomalous accumulation)'):
            table(R['onset'])
    st.subheader('Indicators of Hydrologic Alteration')
    st.caption(f"Pulse levels are IHA's defaults: low pulses below {R['iha_levels'][0]:.4g} {U} (25th percentile), "
               f"high pulses above {R['iha_levels'][1]:.4g} {U} (75th percentile). The IHA base flow index is the "
               '7-day minimum over the annual mean, not the filter BFI.')
    table(R['iha_summary'])
    with st.expander('IHA parameters for every water year'):
        table(R['iha'])
    st.subheader('MAG7 (Archfield et al. 2014)')
    table(R['mag7'])
    st.caption('Calculated as in USGS EflowStats, on untransformed daily flows; phase is the day of the year at which '
               'the fitted seasonal cycle peaks.')

# %% permanence
with TABS[5]:
    with st.expander('**Definitions**', expanded=True):
        c1, c2 = st.columns(2)
        c1.number_input('Perennial: at most this many no-flow days a year', min_value=0.0, max_value=365.0, step=1.0,
                        key='per_max', help='One or two no-flow days need not stop a river counting as permanent.')
        c2.number_input('Ephemeral: flowing on at most this % of days', min_value=0.0, max_value=100.0, step=1.0,
                        key='eph_max')
        c1.selectbox('Blocks of years', [5, 10, 15, 20], key='plen')
        c2.radio('Start blocks at', ['Calendar decades (1970-1979 ...)', 'The first year of the record'], key='panchor')
        st.caption(f'No-flow threshold: {S.zero_threshold:g} {U} (set in the Flow regime tab).')
    st.write(f"Whole record: **{R['permanence_record']}**.")
    table(R['permanence_periods'])
    show(plots.permanence(R['permanence_years'], R['permanence_periods'], S.period_length, S.period_anchor), 'flow_permanence')
    with st.expander('Every water year'):
        table(R['permanence_years'])

    st.subheader('Kennard et al. (2010) flow regime class')
    cls, cname, path, kmet, knote = R['kennard']
    if cls is None:
        st.warning(knote)
    else:
        st.markdown(f'### Class {cls}: {cname}')
        st.write(kennard.ABOUT[cls])
        st.caption('The tree was built for Australian rivers and uses calendar months (June, July, August, January), '
                   'so it only makes sense for Australian records.')
        st.caption(knote)
        st.write('The path through the classification tree (Kennard et al. 2010, Fig. 8):')
        table(path)
        if (path['Close call'] == 'yes').any():
            st.warning('At least one value is within 10% of its split. A small change in the record could change the '
                       'class; read the class with the one on the other side of that split in mind.')
        n_k = kmet.get('Years used', 0)
        if n_k < 15:
            st.warning(f'The tree was built from gauges with at least 15 years of record; this record has {n_k} '
                       'complete calendar years.')
    with st.expander('The 12 metrics of the tree'):
        table(pd.DataFrame([(k_, v_) for k_, v_ in kmet.items()], columns=['Metric', 'Value']))
        st.caption('Magnitudes are divided by the mean daily flow (MDF), from complete calendar years, as in Kennard '
                   'et al. (2010) Appendix S1.')

# %% extremes
with TABS[6]:
    c1, c2 = st.columns(2)
    c1.selectbox('Distribution for floods', list(extremes.DISTRIBUTIONS), key='flood_dist')
    c2.selectbox('Distribution for low flows', list(extremes.DISTRIBUTIONS), key='low_dist')
    v0, t0 = units.split(U)
    vols, times = list(units.VOLUME), list(units.TIME)
    c1, c2, c3 = st.columns(3)
    fvol = c1.selectbox('Flow unit: volume', vols, index=vols.index(v0) if v0 in vols else 3, key='fq_vol')
    ftime = c2.selectbox('per', times, index=times.index(t0) if t0 in times else 3, key='fq_time')
    log_q = c3.toggle('Log scale', key='log_fq')
    FU = f'{fvol}/{ftime}'
    ff = float(units.to_rate(1.0, U, fvol, ftime))     # analysis unit to the chosen one

    def in_fu(t, cols):
        out = t.copy()
        for c in cols:
            if c in out:
                out[c] = out[c] * ff
        return out.rename(columns={c: f'{c} ({FU})' for c in cols if c in out})

    st.caption('Indicative only. Fitted by L-moments with a bootstrap 90% interval; not a substitute for a flood '
               'frequency analysis to Australian Rainfall and Runoff.')
    st.subheader('Floods')
    if 'flood_freq' in R:
        show(plots.frequency_plot(extremes.plotting_positions(R['ams']['Annual maximum']), R['flood_freq'], FU,
                                  S.flood_dist, label='Annual maximum daily flow', factor=ff, log=log_q), 'flood_frequency')
        table(in_fu(R['flood_freq'], ['Estimate', '5% bound', '95% bound']))
        if 'flood_freq_inst' in R:
            st.markdown('**From the instantaneous (sub-daily) peaks**')
            show(plots.frequency_plot(extremes.plotting_positions(R['ams_inst']['Annual maximum']), R['flood_freq_inst'],
                                      FU, S.flood_dist, label='Annual maximum instantaneous flow', factor=ff, log=log_q),
                 'flood_frequency_instantaneous')
            table(in_fu(R['flood_freq_inst'], ['Estimate', '5% bound', '95% bound']))
        else:
            st.caption('From daily means. Instantaneous peaks are higher, often by a lot in small or flashy catchments.')
    else:
        st.info('At least 10 complete water years are needed for a frequency analysis.')
    with st.expander('Annual maxima'):
        table(in_fu(R['ams'], ['Annual maximum']))
    st.subheader('Low flows (annual minimum 7-day mean)')
    if 'low_freq' in R and np.isfinite(R['low_freq']['Estimate']).any():
        show(plots.frequency_plot(extremes.plotting_positions(R['amin']['7-day minimum'], low=True), R['low_freq'], FU,
                                  S.low_dist, low=True, label='Annual 7-day minimum', factor=ff, log=log_q),
             'low_flow_frequency')
        table(in_fu(R['low_freq'], ['Estimate', '5% bound', '95% bound']))
    elif len(R['amin']) and (R['amin']['7-day minimum'] <= 0).mean() > 0.5:
        st.info('Most years have a 7-day minimum of zero, so a low-flow frequency curve says little: the river stops '
                'flowing in most years. See the Permanence tab.')
    else:
        st.info('At least 10 complete water years with flow are needed.')
    with st.expander('Annual minima'):
        table(in_fu(R['amin'], ['7-day minimum']))

# %% trends and change
with TABS[7]:
    ym = R['yearly']
    st.subheader('Trends in annual metrics')
    c1, c2 = st.columns(2)
    c1.selectbox('Significance level', [0.01, 0.05, 0.1], key='alpha_t')
    c2.toggle('Trend-free pre-whitening (Yue et al. 2002)', key='prewhiten',
              help='Removes lag-one autocorrelation, which otherwise makes trends look more significant than they are.')
    if nb < 8:
        st.info('At least 8 complete water years are needed for the trend tests.')
    table(R['trends'])
    c1, c2 = st.columns([3, 1])
    pick = c1.selectbox('Plot', [c for c in ym.columns if c != 'WaterYear'], key='trend_pick')
    log_t = c2.toggle('Log scale', key='log_trend')
    tr = R['trends'].set_index('Series')
    show(plots.annual_trend(ym, pick, tr.loc[pick, 'Sen slope per year'] if pick in tr.index else None,
                            S.split_year, tr.loc[pick, 'Pettitt change year'] if pick in tr.index else None, log_t), 'annual_trend')

    st.subheader('Before and after a date')
    st.toggle('Compare the metrics before and after a water year', key='split_on',
              help='For a known change (a dam, an extraction licence, a fire) or a step change seen in the record.')
    if ss['split_on']:
        st.select_slider('First water year of the "after" period', options=years, key='split_year')
        alt, n_pre, n_post, notes = R['alteration']
        st.write(f'{n_pre} water years before, {n_post} from {S.split_year} on.')
        for n_ in notes:
            st.warning(n_)
        table(alt)
        st.caption('Alteration is (observed - expected) / expected for the "after" years in each third of the "before" '
                   'range (the Range of Variability Approach). 0 means no change; -1 means no "after" year in that '
                   'third. The flow duration curves either side of the split are in the Flow duration tab.')
        if len(alt):
            show(plots.rva(alt), 'range_of_variability')

# %% rainfall
with TABS[8]:
    if rain is None:
        st.info('Add daily rainfall in the sidebar for the runoff coefficient, elasticity and onset lag.')
    elif not area:
        st.info('Enter the catchment area in the sidebar to put flow in mm.')
    elif 'rain_annual' not in R:
        st.info('No complete water year has rainfall on every day.')
    else:
        ra = R['rain_annual']
        st.write(f"Elasticity of flow to rainfall: **{R['elasticity']:.2f}** (a 10% change in rainfall gives about a "
                 f"{10 * R['elasticity']:.0f}% change in flow; Sankarasubramanian et al. 2001). Mean runoff coefficient "
                 f"**{ra['Runoff coefficient'].mean():.3f}**.")
        show(plots.rain_runoff(ra), 'rainfall_runoff')
        table(ra)
        if len(R.get('onset_lag', [])):
            st.subheader('Lag between the rain and flow seasons')
            table(R['onset_lag'])

# %% downloads
with TABS[9]:
    prefix = f'HydroREGIME_{str(name).split("/")[-1].rsplit(".", 1)[0]}'
    d_out = daily.copy()
    d_out['WaterYear'] = periods.water_year(d_out['Date'], start_month)
    d_out[f'Baseflow LH ({U})'] = R['baseflow']['lh']['baseflow']
    if 'eck' in R['baseflow']:
        d_out[f'Baseflow Eckhardt ({U})'] = R['baseflow']['eck']['baseflow']
    d_out = d_out.rename(columns={'Q': f'Flow ({U})', 'Interpolated': 'Interpolated share of day',
                                  'QmaxInst': f'Highest instantaneous flow ({U})'})
    settings = [('App', f'{APP_NAME} version {APP_VERSION}'), ('Date run', dt.date.today().isoformat()),
                ('File', str(name).split('/')[-1]), ('Sheet', sheet), ('Date column', date_col), ('Time column', time_col),
                ('Flow column', flow_col), ('Dates read as', mode + (f' ({fmt})' if fmt else '')),
                ('Dates used', ss.get('use_dates', 'The dates in the file') if build else 'The dates in the file'),
                ('Unit in the file', in_unit), ('Unit for results', U), ('Negative flows', negatives),
                ('Gap warning (days)', gap_warn), ('Interpolated days (%)', f'{prep.percent_interpolated:.2f}'),
                ('Catchment area (km²)', area if area else 'not given'),
                ('Water year starts', periods.MONTHS[start_month - 1]), ('Seasons', periods.describe(scheme))]
    wy_end = (pd.Timestamp(2001, start_month, 1) - pd.Timedelta(days=1))
    settings += [
        ('Water year naming', f'Each water year is labelled by the calendar year it STARTS in. Water year 1990 runs '
                              f'from 1 {periods.MONTHS[start_month - 1]} 1990 to {wy_end.day} '
                              f'{periods.MONTHS[wy_end.month - 1]} {1990 if start_month == 1 else 1991}. '
                              'Every WaterYear column in this workbook (and the trend, permanence, flood and low-flow '
                              'tables) uses this.'),
        ('Season naming', 'A season is labelled by the calendar year it starts in, so a season that crosses the new '
                          'year (e.g. December to February) belongs to the year of its first month.'),
        ('Calendar years', 'The Months sheet uses calendar years and months. The Kennard et al. (2010) metrics use '
                           'complete calendar years, as in their paper.'),
        ('Complete periods', 'Water years, seasons and months are reported only when the record covers all of them.'),
    ]
    settings += [(k_, v_) for k_, v_ in R['settings'].items()]
    settings = pd.DataFrame(settings, columns=['Setting', 'Value'])
    cls = R['kennard']
    ari = {'ARI (years)': 'Average Recurrence Interval, ARI (years)',
           'AEP (%)': 'Annual Exceedance Probability, AEP (%)',
           'Probability of a lower annual minimum (%)': 'Chance in any year of a lower 7-day minimum (%)',
           'Estimate': f'Estimate ({U})', '5% bound': f'Lower bound of the 90% interval ({U})',
           '95% bound': f'Upper bound of the 90% interval ({U})'}

    def with_units(t, names):
        return None if t is None else t.rename(columns=names)

    sheets_out = {
        'Record': R['record'], 'Daily': d_out, 'Gaps': prep.gaps, 'Water years': R['annual'], 'Seasons': R['seasonal'],
        'Months': R['monthly'], 'Day of year envelope': with_units(R['envelope'], {c: (f'{c[1:]}th percentile ({U})' if c.startswith('P')
                                                              else f'{c} ({U})')
                                                          for c in R['envelope'].columns if c != 'DayOfWaterYear'}), 'Timing of flow': R['timing'],
        'Exceedance flows': R['exceedance'], 'FDC shape': R['fdc_signatures'], 'Flow regime metrics': R['metrics'],
        'Spells per year': R['annual_spells'], 'High spells': with_units(R['high_spells'], {'Peak': f'Peak ({U})'}),
        'Low spells': with_units(R['low_spells'], {'Lowest': f'Lowest ({U})'}),
        'No-flow spells': with_units(R['no_flow_spells'], {'Lowest': f'Lowest ({U})'}), 'IHA summary': R['iha_summary'], 'IHA by year': R['iha'],
        'MAG7': R['mag7'], 'Permanence by period': R['permanence_periods'],
        'Permanence by year': R['permanence_years'],
        'Kennard class': pd.DataFrame([('Class', cls[0]), ('Name', cls[1]), ('Note', cls[4])], columns=['Item', 'Value']),
        'Kennard tree path': cls[2],
        'Annual maxima': with_units(R['ams'], {'Annual maximum': f'Annual maximum daily flow ({U})'}),
        'Flood frequency': with_units(R.get('flood_freq'), ari),
        'Annual 7-day minima': with_units(R['amin'], {'7-day minimum': f'7-day minimum ({U})'}),
        'Low flow frequency': with_units(R.get('low_freq'), ari),
        'Annual metrics': R['yearly'], 'Trends': R['trends'],
    }
    if 'ams_inst' in R:
        sheets_out['Annual maxima, instantaneous'] = with_units(R['ams_inst'],
                                                                {'Annual maximum': f'Annual maximum instantaneous flow ({U})'})
        sheets_out['Flood frequency, instantaneous'] = with_units(R.get('flood_freq_inst'), ari)
    if 'alteration' in R:
        sheets_out['Before and after'] = R['alteration'][0]
    if 'rain_annual' in R:
        sheets_out['Rainfall and runoff'] = R['rain_annual']
    xlsx = outputs.workbook(settings, sheets_out)
    st.markdown('- **Workbook (.xlsx):** the settings, the cleaned daily record with baseflow, the gaps, and every '
                'table in the app.\n'
                '- **Figures:** every figure as a PNG at the chosen resolution, with its own button under it.\n'
                '- **Everything (.zip):** the workbook and all the figures.')
    st.download_button('Download the workbook (.xlsx)', xlsx, file_name=f'{prefix}.xlsx',
                       mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', on_click='ignore')
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f'{prefix}.xlsx', xlsx)
        for n_, data_ in FIGURES.items():
            archive.writestr(f'{n_}.png', data_)
    st.download_button('Download everything (.zip)', zbuf.getvalue(), file_name=f'{prefix}_outputs.zip',
                       mime='application/zip', type='primary', on_click='ignore')
