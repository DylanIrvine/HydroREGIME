# HydroREGIME

Flow regime statistics for a river hydrograph: the hydrological and ecological statistics, in one place.

Current version: 0.1.4

A Streamlit app and Python package that takes a flow record from any spreadsheet and gives water year,
seasonal and monthly summaries in the style of the Bureau of Meteorology's Hydrologic Reference Stations,
flow duration curves, baseflow separation with the filter parameter taken from the recessions, the
magnitude, frequency, duration, timing and rate of change of flows, flow permanence (perennial,
intermittent or ephemeral) by decade, the Kennard et al. (2010) flow regime class, flood and low-flow
frequency, trends, and the change in every metric before and after a date. It is part of the same suite
as HydroSILO, HydroPOINT, HydroSTITCH, HydroCAPTURE, HydroTHEIS and the Hydrochem Workbench.

The selection of statistics follows the R packages fasstr (workflow and summaries), EflowStats (the
catalogue of indices, the IHA and MAG7 sets) and hydrostats (spells and Colwell's indices), without trying
to reproduce all 171 HIT indices: most of those are redundant (Olden and Poff 2003).

## Using it

The one-off set-up is in the sidebar; the analyses are in tabs in the main window, each with its own
settings, and update as those change.

Sidebar:

1. **Flow record.** CSV, TXT, XLSX, XLS or ODS. The delimiter of a text file is worked out, and lines
   starting with `#` are skipped. Choose the sheet, rows to skip above the column names, and whether there
   is a header row. Uploading a file switches the example off. An example record (31 years of made-up flow for a seasonal tropical river) is built in.
2. **Columns.** The date column, an optional separate time column (joined to the date), and the flow.
3. **Dates.** Day first, month first, a format you type, or Excel serial numbers. The app guesses day or
   month first from the values. **Build the dates from a start and a time step** makes a clean set of dates,
   one per row, from the first date, the first time and the step (seconds, minutes, hours or days), and
   compares them with the file row by row: a run of differences that starts at one row means a missing or
   doubled row there. Either set can then be used.
4. **Units and gaps.** The unit in the file (guessed from the column name where it says, e.g.
   "Discharge (m3/s)") and the unit for results: ML/d, GL/d, m³/s, m³/d, m³/h, L/s,
   L/min, L/h, ML/h, ft³/s, US Mgal/d. Gap warning length (7 days by default), negative flows (missing or
   kept), and for sub-daily data the hour a day starts (midnight or 9 am).
5. **Catchment and periods.** Catchment area (optional, for runoff in mm), the month the water year starts
   (September by default), and the seasons: Southern Hemisphere (summer December to February), Northern
   Hemisphere (winter December to February), wet and dry for the southern tropics (wet November to April), or
   your own. For your own, name each season and give the month it starts; each runs to the month before the
   next one starts, so the year is covered once (e.g. Wet from December, Dry from May, Build-up from
   September).
6. **Rainfall (optional).** A column in the flow file or a separate file (a HydroSILO or HydroPOINT export
   works).

Main window tabs:

- **Data check.** What the dates look like (first and last, the most common step, every step size and how
  often it occurs, steps that go backwards, repeated timestamps), the built dates against the file, what
  cleaning did, the gaps, the hydrograph with interpolated values in yellow, and a year by day-of-year
  picture of the record.
- **Summary.** The record, water years (volume, mean, median, minimum, maximum, Q10, Q50, Q90, no-flow
  days, runoff, BFI), seasonal and monthly volumes, the day-of-year percentile envelope, cumulative volume
  through each water year (every year in grey, the mean dashed, the wettest year in blue, the driest in red
  and a year you choose in black, labelled 1990 for a January start or 1990-1991 otherwise), and the days by which 25, 50 and 75% of each year's flow has passed. Volumes
  can be shown in ML, GL, km³ or m³, on linear or log axes (dry months sit on a short linear stretch at the
  bottom of a log axis, since zero can't go on one).
- **Flow duration.** The curve (before and after a date, if one is set), exceedance flows for the record,
  each season and each month, and the shape of the curve (mid-segment slope, share of volume in the top 2%
  and bottom 30% of days, Q90/Q50, Q10/Q90, time flowing).
- **Baseflow.** Lyne and Hollick (alpha from the recessions or by hand, 3 to 9 passes) and Eckhardt (a from
  the recessions or by hand, BFImax from the backward filter or by hand), the baseflow hydrograph, annual
  BFI, and the recessions: -dQ/dt against Q with the lower envelope, and the distribution of the daily
  recession ratio with the two filter parameters marked.
- **Flow regime.** Metrics grouped by component (magnitude, frequency, duration, timing, rate of change,
  variability and predictability), with user-set high and low spell levels, the no-flow threshold and the
  independence gap. Spells each year, every spell, the date of the annual maximum each year, the start and
  end of the flow season, the 33 Indicators of Hydrologic Alteration, and MAG7.
- **Permanence and class.** Each water year and each block of years (decades by default) classed as
  perennial, intermittent or ephemeral with user-set limits, and the Kennard et al. (2010) class with the
  path taken through their classification tree.
- **Floods and low flows.** Annual maxima (daily, and instantaneous for sub-daily data) and annual 7-day
  minima, fitted with GEV, Gumbel or LP3 by L-moments, with bootstrap 90% intervals, in any volume per time
  unit (for example m³/s or ML/d).
- **Trends and change.** Mann-Kendall and Sen slope (optional pre-whitening) and the Pettitt change point
  for about 60 annual metrics, and a before and after comparison with the Range of Variability Approach.
- **Rainfall.** Runoff coefficient, elasticity of flow to rainfall, and the lag between the rain and flow
  seasons.
- **Figures.** Every flow plot can have a log y axis; linear axes start at 0. The baseflow plot shows the
  fitted alpha (and how it was set), Eckhardt's a and BFImax, and the whole-record BFI of each filter.
- **Downloads.** A workbook (every column header gives its unit; the Settings sheet states how water years,
  seasons and calendar years are named) with the settings, the cleaned daily record with baseflow and every table, each
  figure as a PNG (300 or 600 dpi), or everything as a zip.

## Method notes

- **Dates.** Mixed formats are read row by row. ISO rows (2020-01-02) in a day-first column are read
  year first; pandas would otherwise read them day first (1 February). Excel serial numbers count from
  30 December 1899. A time column can be text (09:30, 9:30 AM), an Excel fraction of a day, or 930.
- **Regular step and gaps.** The most common step is taken as the step. Values on the step are kept;
  anything off it is interpolated in time onto the step. Every gap is filled by linear interpolation,
  however long, and each filled value is flagged. Gaps before the first and after the last value are not
  extrapolated.
- **Sub-daily data** are averaged to daily means (part days at the ends are dropped). The highest value in
  each day is kept for the instantaneous flood series.
- **Periods.** Water years are labelled by the year they start in. A season that crosses the new year is
  labelled by the year it starts in (Wet 2024 is November 2024 to April 2025). Only complete water years, seasons and
  months are reported. Qx follows the exceedance convention (Q10 is
  the flow exceeded 10% of the time, a high flow) and is written out in full in every header; the day-of-year
  envelope uses ordinary percentiles (the 95th percentile is a high flow), also written out.
- **Lyne and Hollick.** Three-pass filter with 30 reflected values at each end (Ladson et al. 2013), run on
  the interpolated record. Each pass starts with all of the first value as quickflow, as in HydroSTITCH, so
  baseflow in the first and last couple of months sits slightly low (on a constant flow, BFI is 0.998 for
  10 years of record). The default alpha from the recessions is the median of Q(t)/Q(t-1) on falling limbs
  of at least 5 days, skipping 2 days after each peak and days falling by less than 0.1%. Both that BFI and
  the BFI with alpha = 0.925 are reported.
- **Eckhardt.** b(k) = [(1 - BFImax) a b(k-1) + (1 - a) BFImax Q(k)] / (1 - a BFImax), b <= Q. a from the
  90th percentile of the daily recession ratio (the slow end of the recessions). BFImax from the backward
  filter of Collischonn and Fan (2013), restarted at the end of each flowing stretch so that one zero-flow
  day does not pin the whole record to zero. On intermittent rivers BFImax still comes out small because
  the recessions run to zero; the app suggests Eckhardt's (2005) typical values instead.
- **Spells.** A high spell is a run of days above the level; spells no more than the independence gap
  apart are joined (5 days by default). Low and no-flow spells are runs at or below the level. A spell
  belongs to the water year it starts in.
- **Colwell.** Monthly, 11 classes of powers of two either side of the mean of the non-zero flows, with
  zero flow as its own class (so a constant river scores P = C = 1).
- **IHA.** The 33 parameters per water year. Pulse levels are IHA's defaults (25th and 75th percentiles
  of all daily flows). Timing parameters are summarised with circular statistics.
- **MAG7** as in USGS EflowStats (calc_magnifSeven): L-moments of untransformed daily flow, AR(1) of the
  standardised flow after removing monthly means, and the amplitude and peak day of a fitted annual sinusoid.
- **Flow permanence.** No-flow days are at or below the no-flow threshold (0 by default). Perennial: no
  more than 5 no-flow days a year on average; ephemeral: flowing on no more than 20% of days; intermittent
  otherwise. Both limits can be changed; definitions vary between authors.
- **Kennard class.** The classification tree of Kennard et al. (2010, Fig. 8), primary splits only, with
  the 12 metrics as defined in their Appendix S1: magnitudes divided by the mean daily flow, flow duration
  percentiles, calendar months, 7-day independence between spells and peaks, and the 1-year ARI flood from
  the partial series (taken as the n-th largest independent peak in n years). Calculated from complete
  calendar years. It is for Australian rivers only: its monthly metrics are June, July, August and January
  flows. The tree classed 81.2% of their 830 gauges correctly; the share of each leaf's gauges
  that were truly in its class (read off their Fig. 8) is reported, and values within 10% of a split are
  flagged.
- **Frequency analysis.** L-moment fits (Hosking and Wallis 1997); LP3 on log10 values. Zero years are
  handled by total probability. Bootstrap of 500 resamples. Cunnane plotting positions. Indicative only.
- **Trends.** Mann-Kendall with the tie correction; Sen slope per year using the actual years; optional
  trend-free pre-whitening (Yue et al. 2002); Pettitt test with its approximate p value.
- **Before and after.** Median change, Mann-Whitney U test, and RVA alteration for the low, middle and
  high thirds of the "before" range (Richter et al. 1997). Metrics with no spread before the split (for
  example a median that is always zero) get no RVA values.

## Running it

```
pip install -r requirements.txt
streamlit run app.py
```

As a package (for scripts):

```
pip install -e .            # or: pip install -e ".[app,test]"
```

`examples/example_analysis.py` runs the whole thing from a script, with install notes for pip and conda
at the top. `examples/make_example.py` writes the example record.

## Figures and servers

The figures are built without pyplot: each is a matplotlib `Figure` with its own Agg canvas. On Streamlit
Cloud (Python 3.14, December 2026) pyplot handed out figures with a bare `FigureCanvasBase`, which can't be
measured for the badge, and every page failed with "'FigureCanvasBase' object has no attribute
'get_renderer'". `tests/test_core.py` checks the badge on such a canvas.

## Checks

`pytest` runs `tests/test_core.py`: unit conversions; day-first, month-first, ISO, Excel serial dates and
joined time columns; built dates finding a missing row; gap filling and the warning; sub-daily averaging
and the 9 am day; repeated timestamps and negative values; Lyne and Hollick and Eckhardt on known cases;
the recession constant of an exponential; spells and the independence rule; Colwell and circular means;
L-moments of a uniform sample; the 33 IHA parameters; water year labels and volumes; permanence classes;
the Kennard tree reaching every leaf, a constant river in Class 1 and a very dry one in Class 12; GEV and
LP3 fits recovering known quantiles; Mann-Kendall, Sen and Pettitt on known series; RVA on an unchanged
series; and a full run on the example record.

## Files

```
app.py                     the Streamlit app
hydroregime/               the package
  inputs.py                reading files, guessing columns, text to numbers
  dates.py                 reading dates, joining times, building and comparing dates
  series.py                cleaning, regular step, interpolation, sub-daily to daily
  units.py                 flow units
  periods.py               water years, seasons, complete periods, blocks of years
  summaries.py             water year, seasonal and monthly summaries, envelope, timing
  fdc.py                   flow duration curve and its signatures
  baseflow.py              Lyne and Hollick, Eckhardt, recessions (from HydroSTITCH, plus Eckhardt)
  regime.py                spells, flow regime metrics, Colwell, IHA, MAG7
  permanence.py            perennial, intermittent or ephemeral
  kennard.py               the Kennard et al. (2010) classification tree
  extremes.py              flood and low-flow frequency
  trends.py                Mann-Kendall, Sen, Pettitt
  alteration.py            before and after, RVA
  rainfall.py              runoff coefficient, elasticity, onset lag
  analyse.py               runs everything (Settings, run)
  plots.py                 figures and the badge
  outputs.py               the workbook
  run_counter.py           run count (Upstash Redis; nothing shown without the secrets)
examples/                  example record, the script that made it, and a worked script
logo/                      logo, icon and badge, and the script that drew them
tests/                     tests and the synthetic records they use
```

## References

Archfield, S.A., Kennen, J.G., Carlisle, D.M., Wolock, D.M. (2014). An objective and parsimonious approach
for classifying natural flow regimes at a continental scale. River Research and Applications 30(9), 1166-1183.

Brutsaert, W., Nieber, J.L. (1977). Regionalized drought flow hydrographs from a mature glaciated plateau.
Water Resources Research 13(3), 637-643.

Collischonn, W., Fan, F.M. (2013). Defining parameters for Eckhardt's digital baseflow filter. Hydrological
Processes 27(18), 2614-2622.

Colwell, R.K. (1974). Predictability, constancy, and contingency of periodic phenomena. Ecology 55(5), 1148-1153.

Eckhardt, K. (2005). How to construct recursive digital filters for baseflow separation. Hydrological
Processes 19(2), 507-515.

Hosking, J.R.M., Wallis, J.R. (1997). Regional frequency analysis: an approach based on L-moments.
Cambridge University Press.

Kennard, M.J., Pusey, B.J., Olden, J.D., Mackay, S.J., Stein, J.L., Marsh, N. (2010). Classification of
natural flow regimes in Australia to support environmental flow management. Freshwater Biology 55(1), 171-193.

Ladson, A.R., Brown, R., Neal, B., Nathan, R. (2013). A standard approach to baseflow separation using the
Lyne and Hollick filter. Australasian Journal of Water Resources 17(1), 25-34.

Lyne, V., Hollick, M. (1979). Stochastic time-variable rainfall-runoff modelling. Institute of Engineers
Australia National Conference, 89-93.

Nathan, R.J., McMahon, T.A. (1990). Evaluation of automated techniques for base flow and recession analyses.
Water Resources Research 26(7), 1465-1473.

Olden, J.D., Poff, N.L. (2003). Redundancy and the choice of hydrologic indices for characterizing
streamflow regimes. River Research and Applications 19(2), 101-121.

Pettitt, A.N. (1979). A non-parametric approach to the change-point problem. Applied Statistics 28(2), 126-135.

Poff, N.L., Allan, J.D., Bain, M.B., Karr, J.R., Prestegaard, K.L., Richter, B.D., Sparks, R.E., Stromberg,
J.C. (1997). The natural flow regime. BioScience 47(11), 769-784.

Richter, B.D., Baumgartner, J.V., Powell, J., Braun, D.P. (1996). A method for assessing hydrologic alteration
within ecosystems. Conservation Biology 10(4), 1163-1174.

Richter, B.D., Baumgartner, J.V., Wigington, R., Braun, D.P. (1997). How much water does a river need?
Freshwater Biology 37, 231-249.

Yue, S., Pilon, P., Phinney, B., Cavadias, G. (2002). The influence of autocorrelation on the ability to
detect trend in hydrological series. Hydrological Processes 16, 1807-1829.

## Licence

Copyright Charles Darwin University. See `LICENSE`.
