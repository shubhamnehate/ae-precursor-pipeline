"""
Data loading utilities for AE waveform/hit data and associated stress-strain records.

Expected AE CSV columns:
    time_s        – event time (seconds)
    amplitude_dB  – peak amplitude in dB (20–100 dB typical range)
    energy_aJ     – energy in attojoules
    duration_us   – hit duration in microseconds
    counts        – ring-down count
    frequency_kHz – peak frequency (optional)

Expected stress-strain CSV columns:
    time_s  – matching time axis
    stress  – axial stress (MPa)
    strain  – axial strain (dimensionless)
"""

import os
import numpy as np
import pandas as pd


def load_ae_data(filepath):
    """
    Load AE hit data from CSV.  Returns cleaned DataFrame with required columns.
    """
    df = _read_file(filepath)
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

    required = {'time_s', 'amplitude_db', 'energy_aj'}
    missing  = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required AE columns: {missing}. Found: {list(df.columns)}")

    # Drop obviously bad rows
    df = df[df['amplitude_db'] > 0].copy()
    df = df[df['energy_aj'] > 0].copy()
    df = df.sort_values('time_s').reset_index(drop=True)

    return df


def load_stress_strain_timed(filepath):
    """
    Load stress-strain data that shares a time axis with AE data.
    """
    df = _read_file(filepath)
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

    required = {'time_s', 'stress', 'strain'}
    missing  = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    df = df.sort_values('time_s').reset_index(drop=True)
    return df


def _read_file(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.xlsx':
        return pd.read_excel(filepath)
    return pd.read_csv(filepath)


def list_sample_datasets():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    out = {}
    for f in os.listdir(data_dir):
        if f.endswith('.csv'):
            key = os.path.splitext(f)[0]
            out[key] = os.path.join(data_dir, f)
    return out
