"""
Gutenberg-Richter b-value computation for acoustic emission data.

The b-value relates the frequency-magnitude distribution of AE events:
    log10(N) = a - b * M
where N is the number of events with amplitude >= M and M is magnitude.

For AE, amplitude in dB is used as a proxy for seismic magnitude:
    M = amplitude_dB / 20

A declining b-value approaching failure is a well-documented precursor to
macroscopic fracture in rock.  Typical pre-failure b values fall from ~1.5
to below 1.0.

References:
  Scholz, C.H. (1968). The frequency-magnitude relation of microfracturing in rock.
      Bull. Seismol. Soc. Am., 58(1), 399–415.
  Shiotani, T. et al. (2001). Evaluation of progressive failure using AE sources.
      Progress in AE, 11, 1–8.
"""

import numpy as np
import pandas as pd


def amplitude_to_magnitude(amplitude_db):
    """Convert AE amplitude (dB) to proxy magnitude."""
    return np.asarray(amplitude_db, dtype=float) / 20.0


def compute_b_value(magnitudes, mag_min=None):
    """
    Maximum-likelihood estimate of b-value (Aki, 1965):
        b = log10(e) / (mean(M) - M_min)

    Parameters
    ----------
    magnitudes : array-like
    mag_min    : float  – minimum completeness magnitude; if None, use min(magnitudes)

    Returns
    -------
    b : float, or np.nan if not enough data
    """
    M = np.asarray(magnitudes, dtype=float)
    M = M[~np.isnan(M)]
    if len(M) < 5:
        return np.nan

    if mag_min is None:
        mag_min = np.min(M)

    M = M[M >= mag_min]
    if len(M) < 5:
        return np.nan

    mean_M = np.mean(M)
    if mean_M - mag_min == 0:
        return np.nan

    b = np.log10(np.e) / (mean_M - mag_min)
    return float(b)


def sliding_b_value(ae_df, window_size=50, step=10, mag_min=None):
    """
    Compute b-value in a sliding window over sorted AE events.

    Parameters
    ----------
    ae_df       : DataFrame with 'time_s' and 'amplitude_db'
    window_size : number of events per window
    step        : number of events to advance per step
    mag_min     : fixed minimum magnitude (use None for adaptive)

    Returns
    -------
    DataFrame with columns: time_centre_s, b_value, n_events
    """
    M_all    = amplitude_to_magnitude(ae_df['amplitude_db'].values)
    times    = ae_df['time_s'].values
    n_total  = len(M_all)

    records = []
    starts  = range(0, n_total - window_size + 1, step)

    for i0 in starts:
        i1   = i0 + window_size
        M_w  = M_all[i0:i1]
        t_w  = times[i0:i1]
        b    = compute_b_value(M_w, mag_min)
        records.append({
            'time_centre_s': float(np.mean(t_w)),
            'b_value':       b,
            'n_events':      window_size,
        })

    return pd.DataFrame(records)


def time_windowed_b_value(ae_df, window_s=5.0, step_s=1.0, mag_min=None):
    """
    Compute b-value in time-based sliding windows.  Preferable when event
    rate is variable across the test duration.
    """
    t     = ae_df['time_s'].values
    M_all = amplitude_to_magnitude(ae_df['amplitude_db'].values)
    t_max = t[-1]
    starts = np.arange(0, t_max - window_s + step_s, step_s)

    records = []
    for t0 in starts:
        t1   = t0 + window_s
        mask = (t >= t0) & (t < t1)
        M_w  = M_all[mask]
        b    = compute_b_value(M_w, mag_min)
        records.append({
            'time_centre_s': t0 + window_s / 2,
            'b_value':       b,
            'n_events':      int(mask.sum()),
        })

    return pd.DataFrame(records)


def detect_b_value_decline(b_df, window=5, decline_threshold=0.3):
    """
    Identify sustained b-value decline — a known precursor to fracture.

    Uses a smoothed rolling mean and flags regions where b-value drops by
    more than `decline_threshold` units over `window` consecutive estimates.

    Returns the b_df with additional 'b_declining' boolean column.
    """
    df = b_df.copy()
    b_smooth = df['b_value'].rolling(window=window, min_periods=2).mean()
    b_smooth = b_smooth.bfill().ffill()

    delta = b_smooth - b_smooth.shift(window)
    df['b_smooth']    = b_smooth
    df['b_declining'] = delta < -decline_threshold
    return df
