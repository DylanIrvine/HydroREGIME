# known-answer tests. Run with: pytest

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hydroregime import (alteration, analyse, baseflow, dates, extremes, inputs, kennard, periods, permanence, regime,
                         series, summaries, trends, units)
from tests.synthetic import tropical


def daily_frame(q, start='2000-09-01'):
    return pd.DataFrame({'Date': pd.date_range(start, periods=len(q), freq='D'), 'Q': np.asarray(q, float),
                         'Interpolated': 0.0})


# %% units and dates
def test_units():
    assert units.convert(1.0, 'm³/s', 'ML/d') == pytest.approx(86.4)
    assert units.convert(1000.0, 'L/s', 'm³/s') == pytest.approx(1.0)
    assert units.convert(86.4, 'ML/d', 'L/s') == pytest.approx(1000.0)
    assert units.convert(1.0, 'ft³/s (cfs)', 'L/s') == pytest.approx(28.316846592)


def test_dates_day_and_month_first():
    v = ['1/02/2020', '2/02/2020', '13/02/2020']
    d, unread = dates.parse(v, dates.DAY_FIRST)
    assert unread == 0 and d[0] == pd.Timestamp('2020-02-01') and d[2] == pd.Timestamp('2020-02-13')
    assert dates.infer_dayfirst(v) is True
    d, _ = dates.parse(['02/01/2020', '02/13/2020'], dates.MONTH_FIRST)
    assert d[1] == pd.Timestamp('2020-02-13')


def test_iso_rows_in_a_day_first_column():
    d, _ = dates.parse(['31/12/2019', '2020-01-02', '3/01/2020'], dates.DAY_FIRST)
    assert list(d) == list(pd.to_datetime(['2019-12-31', '2020-01-02', '2020-01-03']))


def test_dates_excel_serial_and_time_join():
    d, _ = dates.parse([44196, 44197.5], dates.SERIAL)
    assert d[0] == pd.Timestamp('2020-12-31') and d[1] == pd.Timestamp('2021-01-01 12:00')
    base, _ = dates.parse(['1/01/2020', '1/01/2020', '1/01/2020', '1/01/2020'], dates.DAY_FIRST)
    j, unread = dates.join_time(base, ['09:30', 0.75, '2:15 PM', 930])
    assert unread == 0
    assert list(j.strftime('%H:%M')) == ['09:30', '18:00', '14:15', '09:30']


def test_built_dates_find_a_missing_row():
    real = pd.date_range('2020-01-01', periods=10, freq='D').delete(4)   # 5 January is missing
    built = dates.build('2020-01-01', 86400, len(real))
    cmp = dates.compare(real, built)
    assert cmp['Row'].iloc[0] == 5 and len(cmp) == 5


def test_step_summary():
    t = pd.date_range('2020-01-01', periods=100, freq='15min').append(pd.DatetimeIndex(['2020-01-03']))
    s = dates.step_summary(t)
    assert s['modal_step_s'] == 900 and s['n_irregular'] == 1


# %% preparing a series
def test_gap_interpolation_and_warning():
    q = np.arange(30, dtype=float)
    q[10:20] = np.nan
    t = pd.date_range('2020-01-01', periods=30, freq='D')
    p = series.prepare(t, q, gap_warn_days=7)
    assert np.allclose(p.daily['Q'], np.arange(30))
    assert p.daily['Interpolated'].sum() == 10
    assert len(p.gaps) == 1 and p.gaps['Length (days)'].iloc[0] == 10
    assert any('longer than 7 days' in w for w in p.warnings)


def test_missing_rows_are_found_and_filled():
    t = pd.date_range('2020-01-01', periods=20, freq='D').delete([5, 6])
    q = np.arange(20, dtype=float)[np.r_[0:5, 7:20]]
    p = series.prepare(t, q)
    assert len(p.daily) == 20 and p.daily['Q'].iloc[5] == pytest.approx(5.0)


def test_subdaily_to_daily_and_day_start():
    t = pd.date_range('2020-01-01', periods=96 * 4, freq='15min')
    q = np.where(t.hour < 12, 1.0, 3.0)
    p = series.prepare(t, q)
    assert p.is_subdaily and len(p.daily) == 4
    assert np.allclose(p.daily['Q'], 2.0) and np.allclose(p.daily['QmaxInst'], 3.0)
    p9 = series.prepare(t, q, day_start_hour=9)
    # days now run 9 am to 9 am: 3 h at 1, 12 h at 3, then 9 h at 1 (the part days at each end are dropped)
    assert np.allclose(p9.daily['Q'], (12 * 1 + 12 * 3) / 24)


def test_duplicates_negatives_and_units():
    t = pd.DatetimeIndex(['2020-01-01', '2020-01-02', '2020-01-02', '2020-01-03', '2020-01-04'])
    p = series.prepare(t, [1.0, 2.0, 4.0, -1.0, 1.0], in_unit='m³/s', out_unit='ML/d')
    assert p.daily['Q'].iloc[1] == pytest.approx(3.0 * 86.4)
    assert p.daily['Interpolated'].iloc[2] == 1.0     # the negative became a gap


def test_text_flows():
    assert np.isnan(inputs.to_number(['1,200', '-', 'NA', '3.5'])[1])
    assert inputs.to_number(['1,200'])[0] == 1200.0


# %% baseflow
def test_lyne_hollick_constant_flow_is_all_baseflow():
    # away from the ends a constant flow is all baseflow. The filter starts each pass with all of the
    # first value as quickflow (as Ladson et al. 2013 do), and the 30-day reflection doesn't quite wash
    # that out, so the first and last two months or so sit a little low
    r = baseflow.lyne_hollick(np.full(3650, 5.0))
    assert np.allclose(r['baseflow'][120:-120], 5.0, rtol=1e-3)
    assert r['bfi'] > 0.998


def test_recession_alpha_on_an_exponential():
    q = np.concatenate([100 * 0.9 ** np.arange(40)] * 5)
    assert baseflow.recession_alpha(q, quantile=0.5)['alpha'] == pytest.approx(0.9, abs=1e-6)


def test_eckhardt_backward_filter():
    # a pure recession at the filter's own constant is all baseflow
    q = 100 * 0.95 ** np.arange(200)
    assert baseflow.bfimax_backward(q, 0.95) == pytest.approx(1.0)
    r = baseflow.eckhardt(np.full(300, 4.0), 0.97, 0.8)
    assert r['bfi'] == pytest.approx(0.8, abs=0.02)        # steady flow converges on BFImax
    assert np.all(r['baseflow'] <= 4.0 + 1e-12)


# %% regime
def test_spells_and_independence():
    q = np.array([0, 5, 5, 0, 0, 5, 0, 0, 0, 0, 5, 5, 5, 0], float)
    ev = regime.spells(pd.date_range('2020-01-01', periods=len(q)), q, 1.0, True, merge_gap_days=0)
    assert list(ev['Duration (days)']) == [2, 1, 3]
    ev = regime.spells(pd.date_range('2020-01-01', periods=len(q)), q, 1.0, True, merge_gap_days=2)
    assert list(ev['Duration (days)']) == [5, 3]


def test_colwell_and_circular_mean():
    d = pd.date_range('2000-01-01', periods=3650)
    c = regime.colwell(d, np.full(3650, 7.0))
    assert c['P'] == pytest.approx(1.0) and c['C'] == pytest.approx(1.0)
    m, conc = regime.circular_day([360, 6])
    assert (m > 364 or m < 2) and conc > 0.9


def test_mag7_lmoments_of_a_uniform():
    x = np.random.default_rng(1).random(200000)
    l1, l2, l3, l4 = regime._lmoments(x)
    assert l2 / l1 == pytest.approx(1 / 3, abs=0.005) and abs(l3 / l2) < 0.01 and abs(l4 / l2) < 0.01


def test_iha_has_33_parameters():
    p = series.prepare(*tropical(years=6).T.values)
    t, _, _ = regime.iha(p.daily)
    assert t.shape[1] - 1 == 33


# %% periods, summaries, permanence
def test_water_year_label_and_volume():
    assert periods.water_year(pd.DatetimeIndex(['2024-09-01', '2025-08-31']), 9).tolist() == [2024, 2024]
    d = daily_frame(np.full(365 + 365 + 10, 1.0), start='2000-09-01')   # water years 2000 and 2001, then 10 days
    ann = summaries.annual(d, 'ML/d', 9)
    assert list(ann['WaterYear']) == [2000, 2001] and np.allclose(ann['Volume (GL)'], 0.365)
    d = daily_frame(np.full(366 + 365, 1.0), start='2003-09-01')         # water year 2003 holds 29 Feb 2004
    assert summaries.annual(d, 'ML/d', 9)['Days'].tolist() == [366, 365]


def test_permanence_classes():
    assert permanence.classify(0, 365) == permanence.PERENNIAL
    assert permanence.classify(5, 365, perennial_max=5) == permanence.PERENNIAL
    assert permanence.classify(6, 365, perennial_max=5) == permanence.INTERMITTENT
    assert permanence.classify(300, 365, ephemeral_max_flow_pct=20) == permanence.EPHEMERAL


# %% Kennard tree
def test_kennard_constant_flow_is_stable_baseflow():
    cls, name, path, m, note = kennard.classify(daily_frame(np.full(365 * 20, 10.0), '1980-01-01'))
    assert cls == 1 and name == 'Stable baseflow'


def test_kennard_dry_river_is_extremely_intermittent():
    p = series.prepare(*tropical(years=20, loss=2.5).T.values)
    cls, *_ = kennard.classify(p.daily)
    assert cls == 12


def test_kennard_tree_reaches_every_leaf():
    reached = set()

    def walk(node):
        if node in kennard.TREE:
            walk(kennard.TREE[node][3])
            walk(kennard.TREE[node][4])
        else:
            reached.add(node)
    walk('root')
    assert reached == set(kennard.LEAVES)
    assert {v[0] for v in kennard.LEAVES.values()} == set(range(1, 13))


# %% extremes and trends
def test_gev_recovers_quantiles():
    x = stats.genextreme.rvs(-0.1, loc=100, scale=30, size=20000, random_state=2)   # scipy's c = -k (Hosking)
    par = extremes.fit(x, 'GEV')
    for F in (0.5, 0.9, 0.99):
        assert extremes.quantile(par, F) == pytest.approx(stats.genextreme.ppf(F, -0.1, 100, 30), rel=0.03)


def test_lp3_recovers_quantiles():
    y = stats.pearson3.rvs(0.5, loc=2.0, scale=0.3, size=20000, random_state=3)
    par = extremes.fit(10 ** y, 'LP3')
    assert np.log10(extremes.quantile(par, 0.99)) == pytest.approx(stats.pearson3.ppf(0.99, 0.5, 2.0, 0.3), abs=0.03)


def test_mann_kendall_and_pettitt():
    yrs = np.arange(1980, 2010)
    mk = trends.mann_kendall(yrs, 2.0 * yrs + 1)
    assert mk['Sen slope per year'] == pytest.approx(2.0) and mk['Trend'] == 'increasing'
    x = np.r_[np.full(15, 10.0), np.full(15, 20.0)] + np.random.default_rng(0).normal(0, 1, 30)
    assert trends.pettitt(yrs, x)['Change year'] == 1995


def test_rva_no_change_gives_small_alteration():
    rng = np.random.default_rng(4)
    y = pd.DataFrame({'WaterYear': np.arange(1960, 2020), 'M': rng.normal(10, 2, 60)})
    alt, *_ = alteration.compare(y, 1990)
    assert abs(alt['Alteration, middle'].iloc[0]) < 0.5


# %% the whole thing
def test_run_on_the_example():
    raw = inputs.read_table(open('examples/example_tropical_river.csv', 'rb').read(), 'example.csv')
    d, unread = dates.parse(raw['Date'], dates.DAY_FIRST)
    assert unread == 0
    p = series.prepare(d, inputs.to_number(raw['Flow (ML/d)']))
    R = analyse.run(p, analyse.Settings(area_km2=1500.0, split_year=2000), n_boot=50)
    assert R['kennard'][0] == 10
    assert R['permanence_record'] == permanence.INTERMITTENT
    assert len(R['annual']) >= 29


# %% seasons
def test_own_seasons_cover_the_year_once():
    s = periods.from_starts(['Wet', 'Build-up', 'Dry'], [12, 9, 5])
    assert s == {'Wet': [12, 1, 2, 3, 4], 'Build-up': [9, 10, 11], 'Dry': [5, 6, 7, 8]}
    assert sorted(m for ms in s.values() for m in ms) == list(range(1, 13))
    with pytest.raises(ValueError):
        periods.from_starts(['A', 'B'], [3, 3])


def test_season_that_wraps_the_new_year():
    s = periods.from_starts(['Wet', 'Dry'], [11, 5])
    d = daily_frame(np.ones(3 * 365), start='2000-01-01')
    out = summaries.seasonal(d, 'ML/d', s)
    wet = out[out['Season'] == 'Wet']
    # Wet 2000 is Nov 2000 to Apr 2001, which has 181 days
    assert wet['SeasonYear'].tolist() == [2000, 2001] and wet['Volume (ML)'].iloc[0] == pytest.approx(181.0)
    assert periods.season_labels(pd.DatetimeIndex(['2001-02-01']), s)[1][0] == 2000


def test_northern_hemisphere_preset():
    s = 'Northern Hemisphere (Winter = Dec to Feb)'
    assert periods.season_labels(pd.DatetimeIndex(['2001-07-15']), s)[0][0] == 'Summer'


# %% water year naming: labelled by the year it starts in, everywhere
def test_water_years_are_named_by_their_start_year():
    from hydroregime import plots
    d = daily_frame(np.ones(3 * 365 + 1), start='1990-09-01')
    assert summaries.annual(d, 'ML/d', 9)['WaterYear'].tolist() == [1990, 1991, 1992]
    assert extremes.annual_maxima(d, 9)['WaterYear'].tolist() == [1990, 1991, 1992]
    assert permanence.by_year(d, 9)['WaterYear'].tolist() == [1990, 1991, 1992]
    d1 = daily_frame(np.ones(2 * 365), start='1990-01-01')
    assert summaries.annual(d1, 'ML/d', 1)['WaterYear'].tolist() == [1990, 1991]
    assert plots.year_label(1990, 9) == '1990-1991' and plots.year_label(1990, 1) == '1990'


def test_unit_from_the_column_name():
    g = inputs.guess_unit
    assert [g('Discharge (m3/s)'), g('Flow L/s'), g('Q (ML/h)'), g('Flow (ML/day)'), g('Value')] == \
        ['m³/s', 'L/s', 'ML/h', 'ML/d', 'ML/d']


# %% figures on a server where pyplot hands out a bare FigureCanvasBase (Streamlit Cloud, Python 3.14,
# December 2026: "'FigureCanvasBase' object has no attribute 'get_renderer'")
def test_watermark_on_a_bare_canvas():
    import io
    from matplotlib.backend_bases import FigureCanvasBase
    from hydroregime import plots
    fig, ax = plots._fig()
    ax.plot([0, 1], [0, 1])
    FigureCanvasBase(fig)                      # what the server's figures had
    assert not hasattr(fig.canvas, 'get_renderer')
    plots.add_watermark(fig)                   # failed here before the fix
    fig.savefig(io.BytesIO(), format='png')


def test_figures_never_come_from_pyplot():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from hydroregime import plots
    fig, _ = plots._fig()
    assert isinstance(fig.canvas, FigureCanvasAgg)
    src = open(plots.__file__).read()
    assert 'pyplot' not in src.replace('# ', '').split('import')[0] and 'import matplotlib.pyplot' not in src
