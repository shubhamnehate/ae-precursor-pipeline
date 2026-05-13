import os
import json
import numpy as np
import pandas as pd


def print_precursor_report(precursor_result, b_df=None, failure_time=None):
    sep = '─' * 55
    print(sep)
    print('  AE Precursor Detection Report')
    print(sep)
    detected = precursor_result.get('precursor_detected', False)
    print(f"  Precursor detected  : {'YES' if detected else 'NO'}")
    if detected:
        print(f"  Onset time          : {precursor_result['onset_time_s']:.2f} s")
        print(f"  End time            : {precursor_result['end_time_s']:.2f} s")
        print(f"  Duration            : {precursor_result['duration_s']:.2f} s")
        if failure_time is not None:
            lead = failure_time - precursor_result['onset_time_s']
            print(f"  Lead time to failure: {lead:.2f} s")
    print(f"  Summary : {precursor_result['summary']}")

    if b_df is not None and 'b_value' in b_df.columns:
        valid_b = b_df['b_value'].dropna()
        if not valid_b.empty:
            print(sep)
            print(f"  b-value stats  :  mean={valid_b.mean():.3f}  "
                  f"min={valid_b.min():.3f}  max={valid_b.max():.3f}")
    print(sep)


def save_results_json(precursor_result, output_dir='results', label='experiment'):
    os.makedirs(output_dir, exist_ok=True)
    safe = label.replace(' ', '_').replace('/', '-')
    path = os.path.join(output_dir, f"{safe}_precursor_result.json")

    out = {k: (float(v) if isinstance(v, (np.floating, float, np.integer)) else
               bool(v) if isinstance(v, (bool, np.bool_)) else
               str(v) if not isinstance(v, (str, type(None))) else v)
           for k, v in precursor_result.items()
           if not isinstance(v, pd.DataFrame)}

    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    return path


def interpolate_to_time_axis(ae_df, ss_df, feature_col, ae_time_col='time_s'):
    """
    Interpolate an AE time-series feature onto the stress-strain time axis.
    Useful for direct overlay in plots.
    """
    t_ae  = ae_df[ae_time_col].values
    feat  = ae_df[feature_col].values
    t_ss  = ss_df['time_s'].values

    t_min = max(t_ae[0], t_ss[0])
    t_max = min(t_ae[-1], t_ss[-1])
    mask  = (t_ss >= t_min) & (t_ss <= t_max)

    feat_interp = np.interp(t_ss[mask], t_ae, feat)
    return t_ss[mask], feat_interp


def summary_stats(ae_df):
    """Quick diagnostic stats for a loaded AE dataset."""
    t  = ae_df['time_s'].values
    return {
        'n_hits':           len(ae_df),
        'duration_s':       float(t[-1] - t[0]),
        'mean_rate_per_s':  float(len(ae_df) / (t[-1] - t[0])) if t[-1] > t[0] else 0,
        'amp_mean_dB':      float(ae_df['amplitude_db'].mean()),
        'amp_max_dB':       float(ae_df['amplitude_db'].max()),
        'total_energy_aJ':  float(ae_df['energy_aj'].sum()),
    }
