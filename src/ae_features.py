"""
Acoustic emission feature extraction.

Computes time-series features from AE hit data using a sliding window:
  - AE hit rate (hits/s)
  - Cumulative AE energy (aJ)
  - Mean amplitude (dB)
  - Dominant frequency shift (kHz)  – if frequency column present

References:
  Grosse, C.U., Ohtsu, M. (Eds.) (2008). Acoustic Emission Testing. Springer.
  Lockner, D. (1993). The role of acoustic emission in the study of rock fracture.
      Int. J. Rock Mech., 30(7), 883-899.
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def compute_hit_rate(ae_df, window_s=1.0, step_s=0.5):
    """
    Sliding-window AE hit rate (hits per second).

    Parameters
    ----------
    ae_df    : DataFrame with 'time_s' column
    window_s : window width in seconds
    step_s   : step size in seconds

    Returns
    -------
    DataFrame with columns: time_centre_s, hit_rate_per_s
    """
    t     = ae_df['time_s'].values
    t_max = t[-1]
    starts = np.arange(0, t_max - window_s + step_s, step_s)

    records = []
    for t0 in starts:
        t1    = t0 + window_s
        count = np.sum((t >= t0) & (t < t1))
        records.append({'time_centre_s': t0 + window_s / 2,
                        'hit_rate_per_s': count / window_s})

    return pd.DataFrame(records)


def compute_cumulative_energy(ae_df):
    """
    Cumulative sum of AE energy over time.

    Returns
    -------
    DataFrame: time_s, cumulative_energy_aJ
    """
    out = ae_df[['time_s', 'energy_aj']].copy()
    out['cumulative_energy_aJ'] = out['energy_aj'].cumsum()
    return out[['time_s', 'cumulative_energy_aJ']]


def compute_mean_amplitude(ae_df, window_s=1.0, step_s=0.5):
    """
    Sliding-window mean amplitude (dB).
    """
    t     = ae_df['time_s'].values
    amp   = ae_df['amplitude_db'].values
    t_max = t[-1]
    starts = np.arange(0, t_max - window_s + step_s, step_s)

    records = []
    for t0 in starts:
        t1   = t0 + window_s
        mask = (t >= t0) & (t < t1)
        if mask.sum() == 0:
            records.append({'time_centre_s': t0 + window_s / 2,
                            'mean_amplitude_dB': np.nan})
        else:
            records.append({'time_centre_s': t0 + window_s / 2,
                            'mean_amplitude_dB': float(np.mean(amp[mask]))})
    return pd.DataFrame(records)


def compute_frequency_shift(ae_df, window_s=2.0, step_s=1.0):
    """
    Sliding-window mean peak frequency (kHz) if the column is present.
    Returns None if frequency data is not available.
    """
    if 'frequency_khz' not in ae_df.columns:
        return None

    t     = ae_df['time_s'].values
    freq  = ae_df['frequency_khz'].values
    t_max = t[-1]
    starts = np.arange(0, t_max - window_s + step_s, step_s)

    records = []
    for t0 in starts:
        t1   = t0 + window_s
        mask = (t >= t0) & (t < t1)
        records.append({
            'time_centre_s': t0 + window_s / 2,
            'mean_freq_kHz': float(np.mean(freq[mask])) if mask.sum() > 0 else np.nan
        })
    return pd.DataFrame(records)


def detect_rate_acceleration(hit_rate_df, threshold_factor=2.5):
    """
    Flag time windows where hit rate exceeds `threshold_factor` * rolling median.
    These sudden accelerations often precede failure by seconds to minutes.

    Returns DataFrame of flagged windows with columns:
        time_centre_s, hit_rate_per_s, is_accelerated
    """
    df = hit_rate_df.copy()
    rolling_med = df['hit_rate_per_s'].rolling(window=10, center=True,
                                               min_periods=3).median()
    rolling_med = rolling_med.fillna(df['hit_rate_per_s'].median())

    df['is_accelerated'] = df['hit_rate_per_s'] > (threshold_factor * rolling_med)
    return df
