"""
Tests for b_value module.
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.b_value import (
    amplitude_to_magnitude,
    compute_b_value,
    sliding_b_value,
    time_windowed_b_value,
    detect_b_value_decline,
)


def make_ae_df(n=300, seed=5):
    rng = np.random.default_rng(seed)
    t   = np.sort(rng.uniform(0, 100, n))
    amp = rng.uniform(30, 90, n)
    return pd.DataFrame({
        'time_s':       t,
        'amplitude_db': amp,
        'energy_aj':    rng.exponential(3, n),
    })


class TestAmplitudeToMagnitude:
    def test_scale_factor(self):
        amp = np.array([40.0, 60.0, 80.0])
        mag = amplitude_to_magnitude(amp)
        np.testing.assert_allclose(mag, amp / 20.0)

    def test_output_shape(self):
        amp = np.ones(50) * 50
        assert amplitude_to_magnitude(amp).shape == (50,)


class TestComputeBValue:
    def test_known_distribution(self):
        # Exponential magnitudes -> b-value should be recoverable
        rng = np.random.default_rng(99)
        b_true = 1.2
        M_min  = 1.5
        M = M_min + rng.exponential(np.log10(np.e) / b_true, 500)
        b_est = compute_b_value(M, mag_min=M_min)
        assert abs(b_est - b_true) < 0.3

    def test_too_few_events_returns_nan(self):
        assert np.isnan(compute_b_value([1.0, 1.5]))

    def test_positive_b(self):
        rng = np.random.default_rng(1)
        M = rng.uniform(1.0, 4.0, 100)
        b = compute_b_value(M)
        assert b > 0

    def test_constant_magnitudes_nan(self):
        M = np.ones(20) * 2.0
        assert np.isnan(compute_b_value(M))


class TestSlidingBValue:
    def test_output_columns(self):
        df = make_ae_df()
        bdf = sliding_b_value(df, window_size=40, step=20)
        assert 'time_centre_s' in bdf.columns
        assert 'b_value' in bdf.columns

    def test_all_times_positive(self):
        df = make_ae_df()
        bdf = sliding_b_value(df, window_size=30, step=15)
        assert (bdf['time_centre_s'] >= 0).all()

    def test_length_reasonable(self):
        df = make_ae_df(n=200)
        bdf = sliding_b_value(df, window_size=50, step=10)
        assert len(bdf) > 0


class TestTimeWindowedBValue:
    def test_returns_dataframe(self):
        df = make_ae_df()
        bdf = time_windowed_b_value(df, window_s=10.0, step_s=2.0)
        assert isinstance(bdf, pd.DataFrame)

    def test_has_n_events_column(self):
        df = make_ae_df()
        bdf = time_windowed_b_value(df, window_s=10.0, step_s=2.0)
        assert 'n_events' in bdf.columns


class TestDetectBValueDecline:
    def test_adds_required_columns(self):
        df = make_ae_df()
        bdf = time_windowed_b_value(df, window_s=10.0, step_s=2.0)
        bdf = detect_b_value_decline(bdf)
        assert 'b_smooth' in bdf.columns
        assert 'b_declining' in bdf.columns

    def test_declining_is_boolean(self):
        df = make_ae_df()
        bdf = time_windowed_b_value(df, window_s=10.0, step_s=2.0)
        bdf = detect_b_value_decline(bdf)
        assert bdf['b_declining'].dtype == bool
