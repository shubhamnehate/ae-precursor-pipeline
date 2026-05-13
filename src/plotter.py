"""
Plotting functions for AE precursor pipeline.
Produces publication-quality multi-panel figures.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch

plt.rcParams.update({
    'font.family':     'serif',
    'font.size':       10,
    'axes.labelsize':  11,
    'axes.titlesize':  12,
    'legend.fontsize': 9,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'axes.linewidth':  0.8,
    'lines.linewidth': 1.4,
    'figure.dpi':      150,
})


def plot_ae_overview(ae_df, ss_df=None, save_path=None, show=False):
    """
    Four-panel overview:
      (a) Stress-strain + AE hit overlay
      (b) Cumulative AE energy vs time
      (c) AE amplitude scatter vs time
      (d) AE hit rate time series
    """
    n_panels = 4 if ss_df is not None else 3
    fig, axes = plt.subplots(n_panels, 1, figsize=(9, 3.2 * n_panels), sharex=False)

    t_ae  = ae_df['time_s'].values
    amp   = ae_df['amplitude_db'].values
    E_cum = ae_df['energy_aj'].cumsum().values

    panel = 0

    # Panel 0: Stress and strain vs time (if provided)
    if ss_df is not None:
        ax0 = axes[panel]
        t_ss = ss_df['time_s'].values
        ax0.plot(t_ss, ss_df['stress'].values, 'k-', lw=1.5, label='Stress (MPa)')
        ax0_r = ax0.twinx()
        ax0_r.plot(t_ss, ss_df['strain'].values * 100, color='steelblue',
                   lw=1.0, ls='--', label='Strain (%)')
        ax0.set_ylabel('Stress (MPa)')
        ax0_r.set_ylabel('Strain (%)', color='steelblue')
        ax0.set_title('(a) Stress-Strain vs Time')
        lines0 = ax0.get_lines() + ax0_r.get_lines()
        ax0.legend(lines0, [l.get_label() for l in lines0], loc='upper left')
        panel += 1

    # Panel: Cumulative AE energy
    ax1 = axes[panel]
    ax1.plot(t_ae, E_cum, color='darkorange', lw=1.6)
    ax1.fill_between(t_ae, E_cum, alpha=0.15, color='darkorange')
    ax1.set_ylabel('Cumulative AE Energy (aJ)')
    ax1.set_title('(b) Cumulative AE Energy')
    ax1.grid(True, alpha=0.3, lw=0.5)
    panel += 1

    # Panel: AE amplitude scatter
    ax2 = axes[panel]
    sc = ax2.scatter(t_ae, amp, c=amp, cmap='hot_r', s=4, alpha=0.6,
                     vmin=20, vmax=100)
    plt.colorbar(sc, ax=ax2, label='Amplitude (dB)')
    ax2.set_ylabel('Amplitude (dB)')
    ax2.set_title('(c) AE Hit Amplitude vs Time')
    ax2.grid(True, alpha=0.3, lw=0.5)
    panel += 1

    # Panel: Hit count histogram (proxy for hit rate)
    ax3 = axes[panel]
    n_bins = min(100, len(t_ae) // 5)
    ax3.hist(t_ae, bins=n_bins, color='teal', alpha=0.7)
    ax3.set_ylabel('AE Hits per Bin')
    ax3.set_xlabel('Time (s)')
    ax3.set_title('(d) AE Hit Frequency over Time')
    ax3.grid(True, alpha=0.3, lw=0.5)

    fig.tight_layout(h_pad=0.8)
    _save(fig, save_path, show)
    return fig


def plot_b_value_evolution(b_df, failure_time=None, precursor_result=None,
                           save_path=None, show=False):
    """
    Plot b-value evolution with optional failure-time marker and
    highlighted precursor window.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    t = b_df['time_centre_s'].values
    b = b_df['b_value'].values

    # Raw b-value
    ax.plot(t, b, color='grey', lw=0.8, alpha=0.5, label='b-value (raw)')

    # Smoothed
    if 'b_smooth' in b_df.columns:
        ax.plot(t, b_df['b_smooth'].values, color='royalblue', lw=1.8,
                label='b-value (smoothed)')
    else:
        from scipy.ndimage import uniform_filter1d
        b_sm = uniform_filter1d(np.nan_to_num(b), size=5)
        ax.plot(t, b_sm, color='royalblue', lw=1.8, label='b-value (smoothed)')

    # Highlight declining regions
    if 'b_declining' in b_df.columns:
        declines = b_df[b_df['b_declining']]
        if not declines.empty:
            ax.scatter(declines['time_centre_s'], declines['b_value'],
                       c='red', s=20, zorder=4, label='Declining b-value')

    # Failure time marker
    if failure_time is not None:
        ax.axvline(failure_time, color='red', lw=1.5, ls='--',
                   label=f'Failure (t={failure_time:.1f}s)')

    # Precursor window shading
    if precursor_result and precursor_result.get('precursor_detected'):
        t0 = precursor_result['onset_time_s']
        t1 = precursor_result['end_time_s']
        ax.axvspan(t0, t1, alpha=0.15, color='red', label='Precursor window')

    # Reference lines
    ax.axhline(1.0, color='grey', lw=0.8, ls=':', alpha=0.6)
    ax.axhline(1.5, color='grey', lw=0.8, ls=':', alpha=0.6)
    ax.text(ax.get_xlim()[0], 1.02, 'b=1.0', fontsize=8, color='grey')
    ax.text(ax.get_xlim()[0], 1.52, 'b=1.5', fontsize=8, color='grey')

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('b-value')
    ax.set_title('Gutenberg-Richter b-value Evolution')
    ax.legend(loc='upper right', framealpha=0.85)
    ax.grid(True, alpha=0.3, lw=0.5)
    fig.tight_layout()
    _save(fig, save_path, show)
    return fig


def plot_precursor_summary(ae_df, hit_rate_df, b_df, ss_df,
                           precursor_result, failure_time=None,
                           save_path=None, show=False):
    """
    Three-panel summary figure for a single experiment:
      Top:    Stress + AE hit overlay
      Middle: AE hit rate with acceleration flags
      Bottom: b-value evolution with precursor window
    """
    fig = plt.figure(figsize=(10, 9))
    gs  = gridspec.GridSpec(3, 1, hspace=0.45)

    # ── Panel 1: Stress with AE hit rug ─────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    if ss_df is not None:
        ax1.plot(ss_df['time_s'], ss_df['stress'], 'k-', lw=1.6, label='Stress')
    ax1_r = ax1.twinx()
    ax1_r.scatter(ae_df['time_s'], ae_df['amplitude_db'], s=3, alpha=0.4,
                  color='darkorange', label='AE hits')
    ax1.set_ylabel('Stress (MPa)')
    ax1_r.set_ylabel('Amplitude (dB)', color='darkorange')
    ax1.set_title('Stress-Time with AE Hit Overlay')
    if failure_time:
        ax1.axvline(failure_time, color='red', lw=1.2, ls='--')

    # ── Panel 2: Hit rate ────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    hr  = hit_rate_df
    ax2.plot(hr['time_centre_s'], hr['hit_rate_per_s'], color='teal', lw=1.4)
    if 'is_accelerated' in hr.columns:
        acc = hr[hr['is_accelerated']]
        ax2.scatter(acc['time_centre_s'], acc['hit_rate_per_s'],
                    color='red', s=18, zorder=4, label='Accelerated rate')
    ax2.set_ylabel('AE Hit Rate (hits/s)')
    ax2.set_title('AE Hit Rate Time Series')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3, lw=0.5)
    if failure_time:
        ax2.axvline(failure_time, color='red', lw=1.2, ls='--')

    # ── Panel 3: b-value ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    b_smooth = b_df['b_smooth'] if 'b_smooth' in b_df.columns else b_df['b_value']
    ax3.plot(b_df['time_centre_s'], b_df['b_value'], color='grey', lw=0.8, alpha=0.5)
    ax3.plot(b_df['time_centre_s'], b_smooth, color='royalblue', lw=1.8,
             label='b-value (smoothed)')
    if precursor_result and precursor_result.get('precursor_detected'):
        t0 = precursor_result['onset_time_s']
        t1 = precursor_result['end_time_s']
        ax3.axvspan(t0, t1, alpha=0.2, color='crimson', label='Precursor window')
    ax3.set_ylabel('b-value')
    ax3.set_xlabel('Time (s)')
    ax3.set_title('b-value Evolution')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3, lw=0.5)
    if failure_time:
        ax3.axvline(failure_time, color='red', lw=1.2, ls='--', label='Failure')

    fig.suptitle('AE Precursor Detection Summary', fontsize=13, y=1.01)
    _save(fig, save_path, show)
    return fig


def _save(fig, path, show):
    if path:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        fig.savefig(path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
