"""
Precursor detection: combines b-value decline and AE rate acceleration to
identify activity windows that likely precede macroscopic failure.

Detection strategy
------------------
1. Compute sliding b-value and flag declining regions.
2. Compute sliding hit rate and flag accelerated regions.
3. Overlap of both flags → high-confidence precursor window.
4. Report the earliest such window as the estimated precursor onset time.

Users can set thresholds manually or rely on the calibrated defaults.
"""

import numpy as np
import pandas as pd


class PrecursorDetector:
    """
    Combined precursor detector using AE rate acceleration and b-value decline.

    Parameters
    ----------
    rate_threshold_factor : float  – hit rate must exceed this * rolling median
    b_decline_threshold   : float  – b-value drop (per `b_window` steps) for flag
    b_window              : int    – rolling window for b-value decline detection
    min_overlap_s         : float  – minimum duration of overlap to report
    """

    def __init__(self,
                 rate_threshold_factor=2.5,
                 b_decline_threshold=0.3,
                 b_window=5,
                 min_overlap_s=2.0):
        self.rate_threshold_factor = rate_threshold_factor
        self.b_decline_threshold   = b_decline_threshold
        self.b_window              = b_window
        self.min_overlap_s         = min_overlap_s

    def detect(self, hit_rate_df, b_value_df):
        """
        Run precursor detection on pre-computed hit-rate and b-value DataFrames.

        Parameters
        ----------
        hit_rate_df : from ae_features.compute_hit_rate()
        b_value_df  : from b_value.sliding_b_value() or time_windowed_b_value()

        Returns
        -------
        dict with keys:
            precursor_detected  : bool
            onset_time_s        : float or None
            end_time_s          : float or None
            duration_s          : float or None
            precursor_windows   : DataFrame
            summary             : str
        """
        rate_flagged = self._flag_rate(hit_rate_df)
        b_flagged    = self._flag_b(b_value_df)

        merged = self._merge_flags(rate_flagged, b_flagged)
        precursor_windows = self._find_overlap_windows(merged)

        if precursor_windows.empty:
            return {
                'precursor_detected': False,
                'onset_time_s':       None,
                'end_time_s':         None,
                'duration_s':         None,
                'precursor_windows':  precursor_windows,
                'summary':            'No precursory activity detected.',
            }

        onset = float(precursor_windows['time_s'].iloc[0])
        end   = float(precursor_windows['time_s'].iloc[-1])
        dur   = end - onset

        if dur < self.min_overlap_s:
            return {
                'precursor_detected': False,
                'onset_time_s':       onset,
                'end_time_s':         end,
                'duration_s':         dur,
                'precursor_windows':  precursor_windows,
                'summary':            f'Short overlap ({dur:.1f}s < threshold). Inconclusive.',
            }

        return {
            'precursor_detected': True,
            'onset_time_s':       onset,
            'end_time_s':         end,
            'duration_s':         dur,
            'precursor_windows':  precursor_windows,
            'summary':            (
                f'Precursory activity detected: onset {onset:.1f}s, '
                f'duration {dur:.1f}s.'
            ),
        }

    # ──────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────

    def _flag_rate(self, df):
        d = df.copy()
        rolling_med = d['hit_rate_per_s'].rolling(window=10, center=True,
                                                   min_periods=3).median()
        rolling_med = rolling_med.fillna(d['hit_rate_per_s'].median())
        d['rate_flag'] = d['hit_rate_per_s'] > (self.rate_threshold_factor * rolling_med)
        d = d.rename(columns={'time_centre_s': 'time_s'})
        return d[['time_s', 'hit_rate_per_s', 'rate_flag']]

    def _flag_b(self, df):
        d = df.copy()
        b_smooth = d['b_value'].rolling(window=self.b_window, min_periods=2).mean()
        b_smooth = b_smooth.bfill().ffill()
        delta = b_smooth - b_smooth.shift(self.b_window)
        d['b_flag'] = delta < -self.b_decline_threshold
        d = d.rename(columns={'time_centre_s': 'time_s'})
        return d[['time_s', 'b_value', 'b_flag']]

    def _merge_flags(self, rate_df, b_df):
        """Merge on nearest time stamp (1-second tolerance)."""
        rate_df = rate_df.sort_values('time_s').reset_index(drop=True)
        b_df    = b_df.sort_values('time_s').reset_index(drop=True)

        merged = pd.merge_asof(rate_df, b_df,
                               on='time_s',
                               tolerance=1.0,
                               direction='nearest')
        merged['both_flag'] = merged['rate_flag'] & merged['b_flag'].fillna(False).astype(bool)
        return merged

    def _find_overlap_windows(self, merged):
        flagged = merged[merged['both_flag']].copy()
        if flagged.empty:
            return flagged

        # Group contiguous flagged windows
        times = flagged['time_s'].values
        gaps  = np.diff(times)
        # Typical step size
        if len(times) > 1:
            typical_step = np.median(np.diff(merged['time_s'].values))
        else:
            typical_step = 1.0

        # Split into segments if gap > 3x typical step
        split_pts = np.where(gaps > 3 * typical_step)[0] + 1
        segments  = np.split(flagged, split_pts)

        # Return the longest continuous segment
        if not segments:
            return pd.DataFrame()
        longest = max(segments, key=len)
        return longest.reset_index(drop=True)
