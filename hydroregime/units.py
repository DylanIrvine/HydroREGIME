# flow units. everything is converted through m3/s

import numpy as np

# factor to m3/s
FLOW = {
    'ML/d': 1000.0 / 86400.0,
    'GL/d': 1.0e6 / 86400.0,
    'm³/s': 1.0,
    'm³/d': 1.0 / 86400.0,
    'm³/h': 1.0 / 3600.0,
    'L/s': 1.0e-3,
    'L/min': 1.0e-3 / 60.0,
    'L/h': 1.0e-3 / 3600.0,
    'ML/h': 1000.0 / 3600.0,
    'ft³/s (cfs)': 0.028316846592,
    'US Mgal/d': 3785.411784 / 86400.0,
}

# time step units for building dates, in seconds
STEP = {'seconds': 1.0, 'minutes': 60.0, 'hours': 3600.0, 'days': 86400.0}


def convert(q, from_unit, to_unit):
    if from_unit == to_unit:
        return np.asarray(q, dtype=float)
    return np.asarray(q, dtype=float) * FLOW[from_unit] / FLOW[to_unit]


def to_mld(q, unit):
    return convert(q, unit, 'ML/d')


def mld_to_mm(q_mld, area_km2):
    # 1 ML spread over 1 km2 is 1 mm
    return np.asarray(q_mld, dtype=float) / float(area_km2)


# %% building a flow unit from a volume and a time, for the figures
VOLUME = {'L': 1.0e-3, 'kL': 1.0, 'm³': 1.0, 'ML': 1.0e3, 'GL': 1.0e6, 'km³': 1.0e9, 'ft³': 0.028316846592,
          'US gal': 0.003785411784, 'acre-ft': 1233.48183754752}       # m³ in one
TIME = {'s': 1.0, 'min': 60.0, 'h': 3600.0, 'd': 86400.0, 'yr': 365.25 * 86400.0}   # seconds in one
VOLUME_TOTALS = ['ML', 'GL', 'km³', 'm³']                                 # for volumes in the summaries


def split(unit):
    # 'ML/d' -> ('ML', 'd'), as near as the unit allows
    named = {'ft³/s (cfs)': ('ft³', 's'), 'US Mgal/d': ('ML', 'd')}
    if unit in named:
        return named[unit]
    v, t = unit.split('/')
    return v, t


def to_rate(q, from_unit, volume, time):
    # flow in from_unit (a key of FLOW) to volume per time (keys of VOLUME and TIME)
    return np.asarray(q, dtype=float) * FLOW[from_unit] / (VOLUME[volume] / TIME[time])


def ml_to(v, volume):
    # a volume in ML to another volume unit
    return np.asarray(v, dtype=float) * VOLUME['ML'] / VOLUME[volume]
