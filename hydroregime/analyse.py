# runs every analysis on a prepared daily series. The app and the example script both use this,
# so a result from one can be reproduced with the other.

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import alteration, baseflow, extremes, fdc, kennard, periods, permanence, rainfall, regime, summaries, trends, units


@dataclass
class Settings:
    start_month: int = 9                  # water year starts in September
    season_scheme: str | dict = periods.DEFAULT_SCHEME   # a preset name, or {name: [months]}
    area_km2: float | None = None
    zero_threshold: float = 0.0           # no-flow threshold, in the analysis unit
    # Lyne and Hollick
    lh_alpha_from_recession: bool = True
    lh_alpha: float = baseflow.DEFAULT_ALPHA
    lh_passes: int = 3
    rec_min_length: int = baseflow.RECESSION_MIN_LENGTH
    rec_skip_days: int = baseflow.RECESSION_SKIP_DAYS
    rec_quantile: float = baseflow.RECESSION_QUANTILE
    # Eckhardt
    eckhardt: bool = True
    eck_a_from_recession: bool = True
    eck_quantile: float = baseflow.ECKHARDT_QUANTILE
    eck_a: float = 0.98
    eck_bfimax_backward: bool = True
    eck_bfimax: float = 0.5
    # spells and pulses
    high_how: str = regime.HIGH_DEFS[0]
    high_value: float = 10.0              # Q10
    low_how: str = regime.LOW_DEFS[0]
    low_value: float = 90.0               # Q90
    merge_gap_days: int = 5
    # permanence
    perennial_max_days: float = 5.0
    ephemeral_max_flow_pct: float = 20.0
    period_length: int = 10
    period_anchor: str = 'decade'
    # extremes
    flood_dist: str = 'GEV'
    low_dist: str = 'LP3'
    n_boot: int = 500
    # trends and change
    trend_alpha: float = 0.05
    prewhiten: bool = False
    split_year: int | None = None


def separate_baseflow(q, s):
    out = {}
    rec = baseflow.recession_alpha(q, s.rec_min_length, s.rec_skip_days, s.rec_quantile)
    out['recession'] = rec
    out['recession_analysis'] = baseflow.recession_analysis(q, s.rec_min_length, s.rec_skip_days)
    alpha = rec['alpha'] if (s.lh_alpha_from_recession and np.isfinite(rec['alpha'])) else s.lh_alpha
    out['lh_alpha_fallback'] = s.lh_alpha_from_recession and not np.isfinite(rec['alpha'])
    out['lh'] = baseflow.lyne_hollick(q, alpha=min(alpha, 0.999), passes=s.lh_passes)
    out['lh_default'] = baseflow.lyne_hollick(q, alpha=baseflow.DEFAULT_ALPHA, passes=s.lh_passes)
    if s.eckhardt:
        rec_e = baseflow.recession_alpha(q, s.rec_min_length, s.rec_skip_days, s.eck_quantile)
        a = rec_e['alpha'] if (s.eck_a_from_recession and np.isfinite(rec_e['alpha'])) else s.eck_a
        a = float(np.clip(a, 0.5, 0.9995))
        bfimax = baseflow.bfimax_backward(q, a, s.zero_threshold) if s.eck_bfimax_backward else s.eck_bfimax
        bfimax = float(np.clip(bfimax, 0.01, 0.99))
        out['eck'] = baseflow.eckhardt(q, a, bfimax)
        out['eck_recession'] = rec_e
    return out


def yearly_metrics(ann, iha_table, timing, onset):
    # one row per water year with the annual metrics worth testing for trend or change
    keep = ['WaterYear'] + [c for c in ann.columns if c.startswith(('Volume', 'Mean', 'Median', 'Q10', 'Q50', 'Q90',
                                                                     'Maximum', 'Minimum', 'No-flow', 'Runoff', 'BFI'))]
    y = ann[keep].copy()
    if len(iha_table):
        extra = [c for c in iha_table.columns if c not in y.columns]
        y = y.merge(iha_table[extra], on='WaterYear', how='left') if 'WaterYear' in extra else \
            y.merge(iha_table[['WaterYear'] + extra], on='WaterYear', how='left')
    if len(timing):
        y = y.merge(timing[['WaterYear', 'Day of 50% of flow']], on='WaterYear', how='left')
    if len(onset):
        y = y.merge(onset[['WaterYear', 'Onset day of water year']].rename(
            columns={'Onset day of water year': 'Flow onset (day of water year)'}), on='WaterYear', how='left')
    return y


def run(prep, s=None, rain=None, n_boot=None):
    """All results for a Prepared series. rain: optional daily rainfall (mm) aligned with prep.daily."""
    s = s or Settings()
    daily = prep.daily
    unit = prep.unit
    q = daily['Q'].to_numpy(dtype=float)
    R = {'settings': asdict(s), 'unit': unit}

    # baseflow
    bf = separate_baseflow(q, s)
    R['baseflow'] = bf
    bf_series = {'LH': bf['lh']['baseflow']}
    if 'eck' in bf:
        bf_series['Eckhardt'] = bf['eck']['baseflow']

    # summaries
    ann = summaries.annual(daily, unit, s.start_month, s.area_km2, s.zero_threshold, bf_series)
    R['annual'] = ann
    R['seasonal'] = summaries.seasonal(daily, unit, s.season_scheme, s.area_km2)
    R['monthly'] = summaries.monthly(daily, unit, s.area_km2)
    R['envelope'] = summaries.day_of_year_envelope(daily, s.start_month)
    R['timing'] = summaries.timing_of_flow(daily, unit, s.start_month)
    R['cumulative'] = summaries.cumulative(daily, unit, s.start_month)
    R['record'] = summaries.record_summary(daily, unit, s.start_month, s.area_km2, ann)

    # flow duration
    R['fdc'] = fdc.curve(q)
    R['exceedance'] = fdc.exceedance_table(daily, unit, s.season_scheme)
    R['fdc_signatures'] = fdc.signatures(q, s.zero_threshold)

    # regime
    hi = regime.threshold(q, s.high_how, s.high_value)
    lo = regime.threshold(q, s.low_how, s.low_value)
    R['high_level'], R['low_level'] = hi, lo
    R['high_spells'] = regime.spells(daily['Date'], q, hi, True, s.merge_gap_days, unit=unit)
    R['low_spells'] = regime.spells(daily['Date'], q, lo, False, 0, unit=unit)
    R['no_flow_spells'] = regime.spells(daily['Date'], q, s.zero_threshold, False, 0, unit=unit)
    years = periods.complete_water_years(daily, s.start_month)
    R['years'] = years
    sp = regime.annual_spell_stats(R['high_spells'], years, s.start_month, 'High spells: ')
    sp = sp.merge(regime.annual_spell_stats(R['low_spells'], years, s.start_month, 'Low spells: '), on='WaterYear')
    sp = sp.merge(regime.annual_spell_stats(R['no_flow_spells'], years, s.start_month, 'No-flow spells: '), on='WaterYear')
    R['annual_spells'] = sp
    R['metrics'] = regime.record_metrics(daily, unit, s.start_month, s.zero_threshold, hi, lo, s.merge_gap_days,
                                         scheme=s.season_scheme)
    iha_t, iha_lo, iha_hi = regime.iha(daily, s.start_month, zero_threshold=s.zero_threshold, unit=unit)
    R['iha'], R['iha_levels'] = iha_t, (iha_lo, iha_hi)
    R['iha_summary'] = regime.iha_summary(iha_t) if len(iha_t) else pd.DataFrame()
    R['mag7'] = regime.mag7(daily, unit=unit)
    R['onset'] = regime.flow_onset(daily, s.start_month)

    # permanence and the Kennard-style description
    py = permanence.by_year(daily, s.start_month, s.zero_threshold, s.perennial_max_days, s.ephemeral_max_flow_pct)
    R['permanence_years'] = py
    R['permanence_periods'] = permanence.by_period(py, s.period_length, s.period_anchor, s.perennial_max_days,
                                                   s.ephemeral_max_flow_pct)
    R['permanence_record'] = permanence.whole_record(py, s.perennial_max_days, s.ephemeral_max_flow_pct)
    R['kennard'] = kennard.classify(daily, s.zero_threshold)

    # extremes
    nb = s.n_boot if n_boot is None else n_boot
    ams = extremes.annual_maxima(daily, s.start_month)
    R['ams'] = ams
    if prep.is_subdaily:
        R['ams_inst'] = extremes.annual_maxima(daily, s.start_month, instantaneous=True)
    if len(ams) >= 10:
        R['flood_freq'] = extremes.frequency(ams['Annual maximum'], s.flood_dist, n_boot=nb)
        if prep.is_subdaily:
            R['flood_freq_inst'] = extremes.frequency(R['ams_inst']['Annual maximum'], s.flood_dist, n_boot=nb)
    amin = extremes.annual_minima(daily, s.start_month)
    R['amin'] = amin
    if len(amin) >= 10:
        R['low_freq'] = extremes.frequency(amin['7-day minimum'], s.low_dist, low=True, n_boot=nb)

    # trends, change, alteration
    ym = yearly_metrics(ann, iha_t, R['timing'], R['onset'])
    R['yearly'] = ym
    trend_cols = [c for c in ym.columns if c != 'WaterYear']
    R['trends'] = trends.table(ym, trend_cols, alpha=s.trend_alpha, prewhiten=s.prewhiten)
    if s.split_year is not None:
        R['alteration'] = alteration.compare(ym, s.split_year)

    # rainfall
    if rain is not None and s.area_km2:
        ra = rainfall.annual(daily, rain, s.start_month)
        if len(ra):
            ra = ra.merge(ann[['WaterYear', 'Runoff (mm)']], on='WaterYear')
            ra['Runoff coefficient'] = ra['Runoff (mm)'] / ra['Rainfall (mm)']
            R['rain_annual'] = ra
            R['elasticity'] = rainfall.elasticity(ra['Rainfall (mm)'], ra['Runoff (mm)'])
        R['onset_lag'] = rainfall.onset_lag(daily, rain, s.start_month)
    return R
