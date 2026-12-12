"""Historical-window, adjusted estimate and range functions used by the Toronto benchmarks."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '07_Experiment_Outputs/01_Seasonal_Benchmark_2026_10_15'
OUT = ROOT / '07_Experiment_Outputs/03_Seasonal_Window_15min_Pilot_2026_10_17'
MINUTES = np.arange(420, 1140, 15)
SCENARIOS = {'up_1.5x': 1.5, 'up_3x': 3., 'down_2thirds': 2/3, 'down_1third': 1/3}


def profile(table, date, method):
    dates = table.index
    eligible = dates < date
    eligible &= (dates.dayofweek >= 5) == (date.dayofweek >= 5)
    if method == 'recent_56d':
        eligible &= dates >= date-pd.Timedelta(days=56)
        gap = np.abs(dates.month-date.month)
        eligible &= np.minimum(gap, 12-gap) <= 2
    else:
        width = int(method.split('_')[1][:-1])
        eligible &= (dates.year < date.year) & (dates.year >= date.year-8)
        a = pd.to_datetime('2000-'+dates.strftime('%m-%d')).dayofyear
        b = pd.Timestamp('2000-'+date.strftime('%m-%d')).dayofyear
        gap = np.abs(a-b)
        eligible &= np.minimum(gap, 366-gap) <= width
    candidates = table.loc[eligible]
    assert (candidates.index < date).all()
    if method != 'recent_56d': assert (candidates.index.year < date.year).all()
    base = candidates.median().to_numpy(float) if len(candidates) >= 8 else np.full(48, np.nan)
    return base, candidates


def estimate(observed, base):
    """Same estimator as original scale_profile; candidate itself always excluded."""
    predicted = np.full(48, np.nan)
    scale = predicted.copy()
    for j in range(48):
        keep = np.isfinite(observed) & np.isfinite(base) & (base > 0)
        keep[j] = False
        if keep.sum() < 8 or not np.isfinite(base[j]): continue
        scale[j] = np.median(observed[keep]/base[keep])
        predicted[j] = max(0., base[j]*scale[j])
    return predicted, scale


def bounds(pred, low, high):
    return np.maximum(0., np.expm1(np.log1p(pred)+low)), np.maximum(0., np.expm1(np.log1p(pred)+high))
