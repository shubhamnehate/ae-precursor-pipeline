"""
Streamlit dashboard for interactive AE precursor exploration.

Launch:
    streamlit run app/dashboard.py
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data_loader      import load_ae_data, load_stress_strain_timed, list_sample_datasets
from src.ae_features      import (compute_hit_rate, compute_cumulative_energy,
                                   compute_mean_amplitude, detect_rate_acceleration)
from src.b_value          import sliding_b_value, time_windowed_b_value, detect_b_value_decline
from src.precursor_detector import PrecursorDetector
from src.utils            import summary_stats, print_precursor_report

# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title='AE Precursor Dashboard',
    page_icon='📡',
    layout='wide',
)

st.title('Acoustic Emission Precursor Detection')
st.markdown(
    '_Interactive exploration of AE time series and mechanical response '
    'for triaxial compression experiments._'
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.header('Dataset')

sample_datasets = list_sample_datasets()
ae_samples  = {k: v for k, v in sample_datasets.items() if k.startswith('ae_')}
ss_samples  = {k: v for k, v in sample_datasets.items() if k.startswith('ss_')}

use_sample = st.sidebar.checkbox('Use bundled sample dataset', value=True)

if use_sample and ae_samples:
    chosen_ae = st.sidebar.selectbox('AE dataset', sorted(ae_samples.keys()))
    ae_file   = ae_samples[chosen_ae]
    scenario  = chosen_ae.replace('ae_', '')
    ss_key    = f'ss_{scenario}'
    ss_file   = ss_samples.get(ss_key)
else:
    ae_upload = st.sidebar.file_uploader('Upload AE CSV', type=['csv', 'xlsx'])
    ss_upload = st.sidebar.file_uploader('Upload Stress-Strain CSV (optional)', type=['csv', 'xlsx'])
    ae_file   = ae_upload
    ss_file   = ss_upload

st.sidebar.markdown('---')
st.sidebar.header('Feature Parameters')

hr_window = st.sidebar.slider('Hit-rate window (s)', 0.5, 10.0, 1.0, 0.5)
hr_step   = st.sidebar.slider('Hit-rate step (s)',   0.1, 5.0,  0.5, 0.1)
bv_window = st.sidebar.slider('b-value time window (s)', 1.0, 20.0, 5.0, 1.0)
bv_step   = st.sidebar.slider('b-value step (s)',        0.5, 5.0,  1.0, 0.5)

st.sidebar.markdown('---')
st.sidebar.header('Detection Thresholds')
rate_factor = st.sidebar.slider('Rate acceleration factor', 1.5, 5.0, 2.5, 0.1)
b_decline   = st.sidebar.slider('b-value decline threshold', 0.1, 1.0, 0.3, 0.05)
failure_t   = st.sidebar.number_input('Known failure time (s, 0 = unknown)', value=0.0)
failure_time = float(failure_t) if failure_t > 0 else None

# ─── Load data ────────────────────────────────────────────────────────────────

if ae_file is None:
    st.info('Select or upload an AE dataset in the sidebar to get started.')
    st.stop()

try:
    if isinstance(ae_file, str):
        ae_df = load_ae_data(ae_file)
    else:
        ae_df = load_ae_data(ae_file.name)

    ss_df = None
    if ss_file is not None:
        if isinstance(ss_file, str):
            ss_df = load_stress_strain_timed(ss_file)
        else:
            ss_df = load_stress_strain_timed(ss_file.name)
except Exception as e:
    st.error(f'Error loading data: {e}')
    st.stop()

# ─── Summary ──────────────────────────────────────────────────────────────────

stats = summary_stats(ae_df)
c1, c2, c3, c4 = st.columns(4)
c1.metric('Total AE Hits',          f"{stats['n_hits']:,}")
c2.metric('Test Duration (s)',      f"{stats['duration_s']:.1f}")
c3.metric('Mean Hit Rate (hits/s)', f"{stats['mean_rate_per_s']:.1f}")
c4.metric('Total AE Energy (aJ)',   f"{stats['total_energy_aJ']:.1f}")

st.markdown('---')

# ─── Compute features ─────────────────────────────────────────────────────────

with st.spinner('Computing AE features...'):
    hit_rate_df = compute_hit_rate(ae_df, window_s=hr_window, step_s=hr_step)
    hit_rate_df = detect_rate_acceleration(hit_rate_df, threshold_factor=rate_factor)
    cum_energy  = compute_cumulative_energy(ae_df)
    b_df        = time_windowed_b_value(ae_df, window_s=bv_window, step_s=bv_step)
    b_df        = detect_b_value_decline(b_df, window=5, decline_threshold=b_decline)

    detector = PrecursorDetector(
        rate_threshold_factor=rate_factor,
        b_decline_threshold=b_decline,
    )
    result = detector.detect(hit_rate_df, b_df)

# ─── Detection result banner ──────────────────────────────────────────────────

if result['precursor_detected']:
    st.success(
        f"**Precursor detected!**  Onset: {result['onset_time_s']:.1f}s  |  "
        f"Duration: {result['duration_s']:.1f}s  |  {result['summary']}"
    )
    if failure_time:
        lead = failure_time - result['onset_time_s']
        st.info(f"Lead time before failure: **{lead:.1f} s**")
else:
    st.warning(f"No clear precursor detected. {result['summary']}")

st.markdown('---')

# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(
    ['AE Overview', 'Hit Rate & b-value', 'Amplitude & Frequency', 'Raw Data']
)

with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader('Cumulative AE Energy')
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(cum_energy['time_s'], cum_energy['cumulative_energy_aJ'],
                color='darkorange', lw=1.6)
        ax.fill_between(cum_energy['time_s'], cum_energy['cumulative_energy_aJ'],
                        alpha=0.15, color='darkorange')
        if failure_time:
            ax.axvline(failure_time, color='red', lw=1.2, ls='--', label='Failure')
            ax.legend()
        ax.set_xlabel('Time (s)'); ax.set_ylabel('Cumulative Energy (aJ)')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with col2:
        st.subheader('Stress vs Time')
        if ss_df is not None:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(ss_df['time_s'], ss_df['stress'], 'k-', lw=1.5)
            if failure_time:
                ax.axvline(failure_time, color='red', lw=1.2, ls='--', label='Failure')
                ax.legend()
            ax.set_xlabel('Time (s)'); ax.set_ylabel('Stress (MPa)')
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig); plt.close(fig)
        else:
            st.info('No stress-strain data loaded.')

with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader('AE Hit Rate')
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(hit_rate_df['time_centre_s'], hit_rate_df['hit_rate_per_s'],
                color='teal', lw=1.3)
        acc = hit_rate_df[hit_rate_df['is_accelerated']]
        if not acc.empty:
            ax.scatter(acc['time_centre_s'], acc['hit_rate_per_s'],
                       color='red', s=18, zorder=4, label='Accelerated')
            ax.legend()
        if result['precursor_detected']:
            ax.axvspan(result['onset_time_s'], result['end_time_s'],
                       alpha=0.15, color='crimson', label='Precursor')
        if failure_time:
            ax.axvline(failure_time, color='red', lw=1.2, ls='--')
        ax.set_xlabel('Time (s)'); ax.set_ylabel('Hit Rate (hits/s)')
        ax.grid(True, alpha=0.3); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with col2:
        st.subheader('b-value Evolution')
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(b_df['time_centre_s'], b_df['b_value'],
                color='grey', lw=0.8, alpha=0.5, label='Raw')
        ax.plot(b_df['time_centre_s'], b_df['b_smooth'],
                color='royalblue', lw=1.8, label='Smoothed')
        if result['precursor_detected']:
            ax.axvspan(result['onset_time_s'], result['end_time_s'],
                       alpha=0.15, color='crimson', label='Precursor')
        if failure_time:
            ax.axvline(failure_time, color='red', lw=1.2, ls='--', label='Failure')
        ax.axhline(1.0, color='grey', lw=0.7, ls=':')
        ax.set_xlabel('Time (s)'); ax.set_ylabel('b-value')
        ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

with tab3:
    st.subheader('AE Amplitude vs Time')
    fig, ax = plt.subplots(figsize=(10, 3.5))
    sc = ax.scatter(ae_df['time_s'], ae_df['amplitude_db'],
                    c=ae_df['amplitude_db'], cmap='hot_r',
                    s=3, alpha=0.5, vmin=20, vmax=100)
    plt.colorbar(sc, ax=ax, label='Amplitude (dB)')
    if failure_time:
        ax.axvline(failure_time, color='red', lw=1.2, ls='--', label='Failure')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Amplitude (dB)')
    ax.grid(True, alpha=0.3, lw=0.4)
    fig.tight_layout()
    st.pyplot(fig); plt.close(fig)

    if 'frequency_khz' in ae_df.columns:
        st.subheader('AE Frequency Shift vs Time')
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.scatter(ae_df['time_s'], ae_df['frequency_khz'],
                   s=3, alpha=0.4, color='purple')
        if failure_time:
            ax.axvline(failure_time, color='red', lw=1.2, ls='--', label='Failure')
        ax.set_xlabel('Time (s)'); ax.set_ylabel('Frequency (kHz)')
        ax.grid(True, alpha=0.3, lw=0.4)
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

with tab4:
    st.subheader('AE Hit Data (first 500 rows)')
    st.dataframe(ae_df.head(500))
    if ss_df is not None:
        st.subheader('Stress-Strain Data (first 200 rows)')
        st.dataframe(ss_df.head(200))
