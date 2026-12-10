# figures. Every function returns a matplotlib figure; the app adds the badge and the download

import logging
from pathlib import Path

import matplotlib
import matplotlib.image as mimage
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetImage, TextArea

from . import periods

CM = 1.0 / 2.54
BADGE_ICON = Path(__file__).resolve().parents[1] / 'logo' / 'HydroREGIME_badge.png'
BADGE_PT = 14

# the suite's colours
GOLD, TANGELO, CARMINE, SCAMPI, BLUE, GREEN = '#FCB711', '#F37021', '#CC004C', '#6460AA', '#0089D0', '#0DB14B'
FLOW = BLUE
INTERP = GOLD          # interpolated values are yellow across the suite
LH, ECK = TANGELO, SCAMPI
CLASS_COLOURS = {'Perennial': BLUE, 'Intermittent': GOLD, 'Ephemeral': CARMINE}

_have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ['Arial', 'Liberation Sans'] if f in _have), 'DejaVu Sans')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
matplotlib.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': [FONT], 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7,
    'legend.frameon': False, 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.direction': 'inout', 'ytick.direction': 'inout', 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'mathtext.default': 'regular', 'lines.linewidth': 1.0,
})


# %% badge
def add_badge(fig, x, y, transform):
    try:
        img = mimage.imread(BADGE_ICON)
    except (FileNotFoundError, OSError):
        img = None
    parts = [TextArea('Made using HydroREGIME, Dylan Irvine', textprops=dict(fontsize=6, color='0.5'))]
    if img is not None:
        parts.append(OffsetImage(img, zoom=BADGE_PT / img.shape[0]))
    packed = HPacker(children=parts, align='center', pad=0, sep=3)
    fig.add_artist(AnnotationBbox(packed, (x, y), xycoords=transform, box_alignment=(1, 0.5), frameon=False, pad=0,
                                  annotation_clip=False))


def add_watermark(fig):
    # the badge bottom right, in a strip below the plot so it can be cropped off
    if not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    below = fig.transFigure + mtransforms.ScaledTranslation(0, -(BADGE_PT / 2 + 4) / 72, fig.dpi_scale_trans)
    add_badge(fig, box.x1 / width, box.y0 / height, below)


def _fig(w=16.0, h=7.0, ncols=1, nrows=1, **kw):
    # figures are built without pyplot, each with its own Agg canvas. pyplot keeps one backend for the
    # whole server process, and if anything changes it (another session, an environment setting) a
    # pyplot figure can end up with a canvas that can't be measured or drawn here. These can't.
    fig = Figure(figsize=(w * CM, h * CM), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots(nrows, ncols, **kw)
    return fig, ax


def _month_axis(ax, start_month):
    # x axis in days of the water year, labelled with month initials
    starts = [periods.water_year_day(pd.DatetimeIndex([pd.Timestamp(2001 if m >= start_month else 2002, m, 1)]),
                                     start_month)[0] for m in range(1, 13)]
    order = sorted(zip(starts, range(1, 13)))
    ax.set_xticks([s for s, _ in order])
    ax.set_xticklabels([periods.MONTHS[m - 1][0] for _, m in order])
    ax.set_xlim(1, 366)


def _log_ok(v):
    v = np.asarray(v, dtype=float)
    return np.isfinite(v).any() and np.nanmax(v) > 0


def _plain(v, _):
    # tick labels without an offset or a '1e7' above the axis
    return f'{v:,.6g}'


def yaxis(ax, values, log=False):
    # log if asked (and there is something positive to show), otherwise linear from 0 when the data
    # never go below 0. Zeros can't be shown on a log axis, so the bottom is set from the positive values
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if log and _log_ok(v):
        ax.set_yscale('log')
        pos = v[v > 0]
        lo, hi = max(pos.min() * 0.8, pos.max() * 1e-6), pos.max() * 1.25
        ax.set_ylim(lo, hi)
        # plain numbers on the ticks; over less than two decades the minor ticks get labels too
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_plain))
        if hi / lo < 100:
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(_plain))
        else:
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        return
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_plain))
    if v.size and v.min() >= 0:
        ax.set_ylim(bottom=0)


# %% data
def hydrograph(daily, unit, log=False, subdaily=None, title=None):
    fig, ax = _fig(16, 6.5)
    d = daily
    if subdaily is not None:
        ax.plot(subdaily['Time'], subdaily['Q'], color=FLOW, lw=0.5, label='Flow')
        filled = subdaily['Q'].where(subdaily['Interpolated'] > 0)
        ax.plot(subdaily['Time'], filled, color=INTERP, lw=1.0, label='Interpolated')
    else:
        ax.plot(d['Date'], d['Q'], color=FLOW, lw=0.6, label='Flow')
        filled = d['Q'].where(d['Interpolated'] > 0)
        # widen by a day each side so single interpolated days show as a segment
        show = (d['Interpolated'] > 0) | (d['Interpolated'].shift(1) > 0) | (d['Interpolated'].shift(-1) > 0)
        ax.plot(d['Date'], d['Q'].where(show), color=INTERP, lw=1.2, label='Interpolated')
    yaxis(ax, (subdaily if subdaily is not None else d)['Q'], log)
    ax.set_ylabel(f'Flow ({unit})')
    ax.legend(loc='upper right', ncol=2)
    if title:
        ax.set_title(title, loc='left')
    return fig


def availability(daily, start_month=9):
    # every day of the record: observed, interpolated or outside the record, by water year
    d = periods.add_labels(daily, start_month)
    d['Day'] = periods.water_year_day(d['Date'], start_month)
    years = np.arange(d['WaterYear'].min(), d['WaterYear'].max() + 1)
    grid = np.full((len(years), 366), np.nan)
    grid[d['WaterYear'].to_numpy() - years[0], d['Day'].to_numpy() - 1] = np.where(d['Interpolated'] > 0, 1.0, 0.0)
    fig, ax = _fig(16, max(4.0, 0.22 * len(years) + 2.0))
    cmap = matplotlib.colors.ListedColormap([FLOW, INTERP])
    ax.imshow(grid, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest',
              extent=(0.5, 366.5, years[-1] + 0.5, years[0] - 0.5))
    _month_axis(ax, start_month)
    ax.set_ylabel('Water year')
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=FLOW, label='Observed'), Patch(color=INTERP, label='Interpolated'),
                       Patch(facecolor='white', edgecolor='0.6', label='No record')],
              loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3)
    return fig


# %% summaries
def annual_bars(ann, column, ylabel, colour=BLUE, mean_line=True, log=False):
    fig, ax = _fig(16, 6.5)
    ax.bar(ann['WaterYear'], ann[column], color=colour, width=0.8)
    if 'PercentInterpolated' in ann and (ann['PercentInterpolated'] > 0).any():
        heavy = ann[ann['PercentInterpolated'] >= 10]
        if len(heavy):
            ax.bar(heavy['WaterYear'], heavy[column], color='none', edgecolor=INTERP, lw=1.2, width=0.8,
                   label='10% or more interpolated')
    if mean_line:
        ax.axhline(ann[column].mean(), color='0.3', lw=0.8, ls='--', label='Mean')
    yaxis(ax, ann[column], log)
    ax.set_xlabel('Water year')
    ax.set_ylabel(ylabel)
    ax.legend(loc='upper right')
    return fig


def boxes(table, by, value, order, ylabel, log=False):
    fig, ax = _fig(16, 6.5)
    data = [table.loc[table[by] == k, value].dropna().to_numpy() for k in order]
    keep = [i for i, v in enumerate(data) if len(v)]
    bp = ax.boxplot([data[i] for i in keep], tick_labels=[str(order[i]) for i in keep], patch_artist=True, widths=0.6,
                    medianprops=dict(color='black'), flierprops=dict(marker='o', ms=2, mfc='0.4', mec='none'))
    for b in bp['boxes']:
        b.set_facecolor(BLUE)
        b.set_alpha(0.6)
    v = table[value].to_numpy(dtype=float)
    if log and _log_ok(v) and (v <= 0).any():
        # zeros (dry months) can't go on a log axis: linear below the smallest flow, log above it
        ax.set_yscale('symlog', linthresh=float(v[v > 0].min()))
        ax.set_ylim(bottom=0)
    else:
        yaxis(ax, v, log)
    ax.set_ylabel(ylabel)
    return fig


def envelope(env, unit, start_month=9, log=False):
    fig, ax = _fig(16, 7)
    x = env['DayOfWaterYear']
    ax.fill_between(x, env['P5'], env['P95'], color=BLUE, alpha=0.18, lw=0, label='5th to 95th percentile')
    ax.fill_between(x, env['P25'], env['P75'], color=BLUE, alpha=0.4, lw=0, label='25th to 75th percentile')
    ax.plot(x, env['P50'], color='black', lw=1.0, label='Median')
    ax.plot(x, env['Mean'], color=TANGELO, lw=1.8, label='Mean')
    _month_axis(ax, start_month)
    yaxis(ax, env[['P5', 'P95', 'Mean']].to_numpy().ravel(), log)
    ax.set_ylabel(f'Flow ({unit})')
    ax.legend(loc='upper right')
    return fig


def year_label(year, start_month):
    # how a water year is written on the figures: 1990 for a January start, otherwise 1990-1991
    year = int(year)
    return f'{year}' if start_month == 1 else f'{year}-{year + 1}'


def cumulative(cum, start_month=9, highlight=None, volume='GL', factor=1.0, log=False):
    # one grey line per water year, the mean dashed, the wettest and driest years in blue and red, and
    # the user's year in black (as in HydroPOINT)
    fig, ax = _fig(16, 7)
    cum = cum[cum['Day'] <= 365].assign(V=lambda c: c['Cumulative (GL)'] * factor)   # no 29 Feb day
    wide = cum.pivot(index='Day', columns='WaterYear', values='V')
    ax.plot(wide.index, wide.to_numpy(), color='0.8', lw=0.6)
    ax.plot([], [], color='0.8', lw=0.6, label='Each year')
    ax.plot(wide.index, wide.mean(axis=1), color='#808080', lw=1.4, ls='--', label='Mean')
    totals = wide.iloc[-1]
    wet, dry = int(totals.idxmax()), int(totals.idxmin())
    ax.plot(wide.index, wide[wet], color=BLUE, lw=1.6, label=f'Wettest ({year_label(wet, start_month)})')
    ax.plot(wide.index, wide[dry], color=CARMINE, lw=1.6, label=f'Driest ({year_label(dry, start_month)})')
    if highlight is not None and highlight in wide.columns:
        ax.plot(wide.index, wide[highlight], color='black', lw=1.6, label=year_label(highlight, start_month))
    _month_axis(ax, start_month)
    yaxis(ax, cum['V'], log)
    ax.set_ylabel(f'Cumulative volume ({volume})')
    ax.legend(loc='upper left')
    return fig


# %% flow duration
def fdc(curves, unit, log=True):
    # curves: {label: DataFrame from fdc.curve}
    fig, ax = _fig(12, 8)
    colours = [BLUE, CARMINE, GREEN, SCAMPI, TANGELO]
    for (label, c), col in zip(curves.items(), colours):
        ax.plot(c['Exceedance (%)'], c['Flow'], color=col, lw=1.2, label=label)
    yaxis(ax, np.concatenate([c['Flow'].to_numpy() for c in curves.values()]), log)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Time flow is equalled or exceeded (%)')
    ax.set_ylabel(f'Flow ({unit})')
    if len(curves) > 1:
        ax.legend()
    return fig


# %% baseflow
def baseflow_plot(daily, unit, lh=None, eck=None, start=None, end=None, log=False, lh_label=None, eck_label=None):
    d = daily.copy()
    if lh is not None:
        d['LH'] = lh
    if eck is not None:
        d['Eck'] = eck
    if start is not None:
        d = d[(d['Date'] >= pd.Timestamp(start)) & (d['Date'] <= pd.Timestamp(end))]
    fig, ax = _fig(16, 7)
    ax.plot(d['Date'], d['Q'], color=FLOW, lw=0.8, label='Flow')
    if lh is not None:
        ax.fill_between(d['Date'], 0, d['LH'], color=LH, alpha=0.25, lw=0)
        ax.plot(d['Date'], d['LH'], color=LH, lw=1.0, label=lh_label or 'Baseflow, Lyne and Hollick')
    if eck is not None:
        ax.plot(d['Date'], d['Eck'], color=ECK, lw=1.0, ls='--', label=eck_label or 'Baseflow, Eckhardt')
    yaxis(ax, d['Q'], log)
    ax.set_ylabel(f'Flow ({unit})')
    ax.legend(loc='upper left', fontsize=6.5)
    return fig


def recession(rec, ratio_info=None, unit='ML/d'):
    fig, axs = _fig(16, 7, ncols=2)
    ax = axs[0]
    if len(rec['q_mid']):
        ax.loglog(rec['q_mid'], rec['dqdt'], 'o', ms=1.5, mfc='0.55', mec='none', alpha=0.5)
        if len(rec['envelope_q']):
            ax.loglog(rec['envelope_q'], rec['envelope_dqdt'], 's', ms=3, color=TANGELO, label='Lower envelope')
            if np.isfinite(rec['a']):
                xq = np.geomspace(rec['envelope_q'].min(), rec['envelope_q'].max(), 50)
                ax.loglog(xq, rec['a'] * xq ** rec['b'], color='black', lw=1,
                          label=f"-dQ/dt = {rec['a']:.3g} Q^{rec['b']:.2f}")
        ax.legend(loc='upper left')
    ax.set_xlabel(f'Q ({unit})')
    ax.set_ylabel(f'-dQ/dt ({unit} per day)')
    ax = axs[1]
    if ratio_info is not None:
        r = ratio_info.get('ratios')
        if r is not None and len(r):
            ax.hist(r, bins=60, color=BLUE, alpha=0.7)
        for key, col, lab in (('lh', LH, 'LH alpha'), ('eck', ECK, 'Eckhardt a')):
            if np.isfinite(ratio_info.get(key, np.nan)):
                ax.axvline(ratio_info[key], color=col, lw=1.4, label=f'{lab} = {ratio_info[key]:.4f}')
        ax.legend(loc='upper left')
    ax.set_xlabel('Daily recession ratio Q(t) / Q(t-1)')
    ax.set_ylabel('Days')
    return fig


# %% permanence
def permanence(yearly, periods_table=None, length=10, anchor='decade'):
    fig, ax = _fig(16, 7)
    cols = [CLASS_COLOURS[c] for c in yearly['Class']]
    ax.bar(yearly['WaterYear'], yearly['No-flow days'], color=cols, width=0.8)
    from matplotlib.patches import Patch
    handles = [Patch(color=v, label=k) for k, v in CLASS_COLOURS.items() if k in set(yearly['Class'])]
    if periods_table is not None and len(periods_table):
        block = dict(zip(yearly['WaterYear'], periods.period_of(yearly['WaterYear'], length, anchor)))
        for _, r in periods_table.iterrows():
            ys = [y for y, p in block.items() if p == r['Period']]
            a, b = (min(ys), max(ys)) if ys else (int(x) for x in r['Period'].split('-'))
            ax.hlines(r['Mean no-flow days per year'], a - 0.4, b + 0.4, color='black', lw=1.2)
            ax.text((a + b) / 2, r['Mean no-flow days per year'], r['Class'], ha='center', va='bottom', fontsize=6.5)
        handles.append(matplotlib.lines.Line2D([], [], color='black', label='Period mean'))
    ax.set_xlabel('Water year')
    ax.set_ylabel('No-flow days')
    ax.legend(handles=handles, loc='upper left', ncol=4)
    return fig


def timing(yearly_days, label, start_month=9):
    # day of the water year of something, one point per year (e.g. date of the annual maximum)
    fig, ax = _fig(16, 6.5)
    ax.plot(yearly_days['WaterYear'], yearly_days['Day'], 'o', color=BLUE, ms=3.5)
    ax.set_ylim(366, 1)
    starts = [periods.water_year_day(pd.DatetimeIndex([pd.Timestamp(2001 if m >= start_month else 2002, m, 1)]),
                                     start_month)[0] for m in range(1, 13)]
    order = sorted(zip(starts, range(1, 13)))
    ax.set_yticks([s for s, _ in order])
    ax.set_yticklabels([periods.MONTHS[m - 1] for _, m in order])
    ax.set_xlabel('Water year')
    ax.set_title(label, loc='left')
    return fig


def spells_per_year(table, cols, labels, ylabel='Spells per year'):
    fig, ax = _fig(16, 6.5)
    w = 0.8 / len(cols)
    for i, (c, lab, colr) in enumerate(zip(cols, labels, [BLUE, TANGELO, CARMINE])):
        ax.bar(table['WaterYear'] - 0.4 + w * (i + 0.5), table[c], width=w, color=colr, label=lab)
    yaxis(ax, table[cols].to_numpy().ravel())
    ax.set_xlabel('Water year')
    ax.set_ylabel(ylabel)
    ax.legend(loc='upper left', ncol=3)
    return fig


# %% extremes
def frequency_plot(points, fitted, unit, dist, low=False, label='Annual maximum', factor=1.0, log=False):
    fig, ax = _fig(14, 8)
    ax.semilogx(points['ARI (years)'], points['Value'] * factor, 'o', color=BLUE, ms=3.5, label=label)
    allv = [points['Value'].to_numpy() * factor]
    if fitted is not None and len(fitted):
        ax.semilogx(fitted['ARI (years)'], fitted['Estimate'] * factor, color='black', lw=1.2, label=f'{dist} (L-moments)')
        ax.fill_between(fitted['ARI (years)'], fitted['5% bound'] * factor, fitted['95% bound'] * factor, color='0.6',
                        alpha=0.3, lw=0, label='90% bootstrap interval')
        allv.append(fitted[['Estimate', '5% bound', '95% bound']].to_numpy().ravel() * factor)
    yaxis(ax, np.concatenate(allv), log)
    ax.set_xlabel('Average recurrence interval (years)' + (' of a lower minimum' if low else ''))
    ax.set_ylabel(f'Flow ({unit})')
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(loc='upper left' if not low else 'upper right')
    return fig


# %% trends and change
def annual_trend(yearly, column, sen=None, split_year=None, change_year=None, log=False):
    fig, ax = _fig(16, 6.5)
    v = pd.to_numeric(yearly[column], errors='coerce')
    ax.plot(yearly['WaterYear'], v, 'o-', color=BLUE, ms=3, lw=0.8)
    if sen is not None and np.isfinite(sen):
        x = yearly['WaterYear'].to_numpy(dtype=float)
        mid_x, mid_y = np.median(x), np.nanmedian(v)
        ax.plot(x, mid_y + sen * (x - mid_x), color=CARMINE, lw=1.2, label=f'Sen slope {sen:.3g} per year')
    if split_year is not None:
        ax.axvline(split_year - 0.5, color='black', ls='--', lw=0.9, label=f'Split at {split_year}')
    if change_year is not None and change_year != split_year:
        ax.axvline(change_year - 0.5, color=GREEN, ls=':', lw=1.2, label=f'Pettitt change point {change_year}')
    yaxis(ax, v, log)
    ax.set_xlabel('Water year')
    ax.set_ylabel(column)
    ax.legend(loc='upper left')
    return fig


def rva(table):
    # hydrologic alteration of the middle RVA category for each metric
    t = table.dropna(subset=['Alteration, middle'])
    fig, ax = _fig(16, max(6.0, 0.36 * len(t) + 1.5))
    y = np.arange(len(t))
    cols = [CARMINE if abs(v) > 0.67 else (GOLD if abs(v) > 0.33 else GREEN) for v in t['Alteration, middle']]
    ax.barh(y, t['Alteration, middle'], color=cols)
    ax.set_yticks(y)
    ax.set_yticklabels(t['Metric'], fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0, color='black', lw=0.6)
    ax.set_xlim(-1.05, max(1.05, t['Alteration, middle'].max() + 0.1))
    ax.set_xlabel('Hydrologic alteration, middle category (0 none, -1 no year in the pre-split middle range)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREEN, label='low (0 to 0.33)'), Patch(color=GOLD, label='moderate (0.33 to 0.67)'),
                       Patch(color=CARMINE, label='high (over 0.67)')], loc='lower right')
    return fig


def rain_runoff(ra):
    fig, ax = _fig(11, 9)
    ax.plot(ra['Rainfall (mm)'], ra['Runoff (mm)'], 'o', color=BLUE, ms=4)
    for _, r in ra.iterrows():
        ax.annotate(str(int(r['WaterYear'])), (r['Rainfall (mm)'], r['Runoff (mm)']), fontsize=5.5, color='0.4',
                    xytext=(2, 2), textcoords='offset points')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Rainfall (mm)')
    ax.set_ylabel('Runoff (mm)')
    return fig
