"""
Tests for ae_features module.
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.ae_features import (
    compute_hit_rate,
    compute_cumulative_energy,
    compute_mean_amplitude,
    detect_rate_acceleration,
)


def make_ae_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    t   = np.sort(rng.uniform(0, 60, n))
    return pd.DataFrame({
        'time_s':       t,
        'amplitude_db': rng.uniform(25, 80, n),
        'energy_aj':    rng.exponential(5, n),
        'duration_us':  rng.uniform(10, 200, n),
        'counts':       rng.integers(1, 20, n),
    })


class TestHitRate:
    def test_output_columns(self):
        df = make_ae_df()
        hr = compute_hit_rate(df, window_s=2.0, step_s=1.0)
        assert 'time_centre_s' in hr.columns
        assert 'hit_rate_per_s' in hr.columns

    def test_non_negative_rate(self):
        df = make_ae_df()
        hr = compute_hit_rate(df, window_s=2.0, step_s=1.0)
        assert (hr['hit_rate_per_s'] >= 0).all()

    def test_step_affects_length(self):
        df = make_ae_df()
        hr1 = compute_hit_rate(df, window_s=2.0, step_s=1.0)
        hr2 = compute_hit_rate(df, window_s=2.0, step_s=0.5)
        assert len(hr2) > len(hr1)

    def test_times_monotone(self):
        df = make_ae_df()
        hr = compute_hit_rate(df, window_s=2.0, step_s=1.0)
        assert (np.diff(hr['time_centre_s'].values) >= 0).all()


class TestCumulativeEnergy:
    def test_monotone_increasing(self):
        df = make_ae_df()
        ce = compute_cumulative_energy(df)
        assert (np.diff(ce['cumulative_energy_aJ'].values) >= 0).all()

    def test_final_equals_sum(self):
        df = make_ae_df()
        ce = compute_cumulative_energy(df)
        assert ce['cumulative_energy_aJ'].iloc[-1] == pytest.approx(
            df['energy_aj'].sum(), rel=1e-6
        )

    def test_columns(self):
        df = make_ae_df()
        ce = compute_cumulative_energy(df)
        assert set(ce.columns) == {'time_s', 'cumulative_energy_aJ'}


class TestMeanAmplitude:
    def test_output_length_positive(self):
        df = make_ae_df()
        ma = compute_mean_amplitude(df, window_s=3.0, step_s=1.0)
        assert len(ma) > 0

    def test_amplitude_in_db_range(self):
        df = make_ae_df()
        ma = compute_mean_amplitude(df, window_s=2.0, step_s=0.5)
        valid = ma['mean_amplitude_dB'].dropna()
        assert (valid >= 0).all()
        assert (valid <= 120).all()


class TestRateAcceleration:
    def test_adds_flag_column(self):
        df = make_ae_df()
        hr = compute_hit_rate(df, window_s=2.0, step_s=1.0)
        hr = detect_rate_acceleration(hr, threshold_factor=2.0)
        assert 'is_accelerated' in hr.columns

    def test_flag_is_boolean(self):
        df = make_ae_df()
        hr = compute_hit_rate(df, window_s=2.0, step_s=1.0)
        hr = detect_rate_acceleration(hr, threshold_factor=2.0)
        assert hr['is_accelerated'].dtype == bool
