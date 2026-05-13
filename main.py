#!/usr/bin/env python3
"""
Acoustic Emission Precursor Detection Pipeline – command-line entry point.

Usage:
  # Analyse single experiment (AE only)
  python main.py --ae data/ae_rock_5MPa.csv --label "Rock 5MPa"

  # Analyse with simultaneous stress-strain data
  python main.py --ae data/ae_rock_5MPa.csv --ss data/ss_rock_5MPa.csv \
                 --failure-time 80 --label "Rock 5MPa"

  # Analyse all bundled sample datasets
  python main.py --all-samples

  # Launch Streamlit dashboard
  streamlit run app/dashboard.py
"""

import argparse
import os
import sys

from src.data_loader        import load_ae_data, load_stress_strain_timed, list_sample_datasets
from src.ae_features        import (compute_hit_rate, compute_mean_amplitude,
                                    compute_cumulative_energy, detect_rate_acceleration)
from src.b_value            import time_windowed_b_value, detect_b_value_decline
from src.precursor_detector import PrecursorDetector
from src.plotter            import (plot_ae_overview, plot_b_value_evolution,
                                    plot_precursor_summary)
from src.utils              import print_precursor_report, save_results_json, summary_stats


FAILURE_TIMES = {
    'ae_rock_5MPa':  80.0,
    'ae_rock_30MPa': 95.0,
    'ae_rock_50MPa': 110.0,
}


def run_pipeline(ae_path, ss_path=None, label='Experiment',
                 failure_time=None, output_dir='results',
                 rate_factor=2.5, b_decline=0.3,
                 hr_window=1.0, hr_step=0.5,
                 bv_window=5.0, bv_step=1.0):

    print(f"\n[*] Processing: {label}")

    ae_df = load_ae_data(ae_path)
    ss_df = load_stress_strain_timed(ss_path) if ss_path else None

    stats = summary_stats(ae_df)
    print(f"    {stats['n_hits']} AE events  |  "
          f"duration {stats['duration_s']:.1f}s  |  "
          f"mean rate {stats['mean_rate_per_s']:.1f} hits/s")

    # Feature extraction
    hit_rate_df  = compute_hit_rate(ae_df, window_s=hr_window, step_s=hr_step)
    hit_rate_df  = detect_rate_acceleration(hit_rate_df, threshold_factor=rate_factor)
    b_df         = time_windowed_b_value(ae_df, window_s=bv_window, step_s=bv_step)
    b_df         = detect_b_value_decline(b_df, window=5, decline_threshold=b_decline)

    # Detection
    detector = PrecursorDetector(
        rate_threshold_factor=rate_factor,
        b_decline_threshold=b_decline,
    )
    result = detector.detect(hit_rate_df, b_df)

    print_precursor_report(result, b_df, failure_time=failure_time)

    # Figures
    safe = label.replace(' ', '_')
    os.makedirs(output_dir, exist_ok=True)

    plot_ae_overview(
        ae_df, ss_df=ss_df,
        save_path=os.path.join(output_dir, f'{safe}_overview.png')
    )
    plot_b_value_evolution(
        b_df, failure_time=failure_time, precursor_result=result,
        save_path=os.path.join(output_dir, f'{safe}_bvalue.png')
    )
    plot_precursor_summary(
        ae_df, hit_rate_df, b_df, ss_df, result,
        failure_time=failure_time,
        save_path=os.path.join(output_dir, f'{safe}_summary.png')
    )

    json_path = save_results_json(result, output_dir=output_dir, label=label)
    print(f"    Results saved to {json_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description='AE Precursor Detection Pipeline'
    )
    parser.add_argument('--ae',           help='Path to AE CSV file')
    parser.add_argument('--ss',           help='Path to stress-strain CSV (optional)')
    parser.add_argument('--label',        default='Experiment', help='Experiment label')
    parser.add_argument('--failure-time', type=float, default=None,
                        help='Known failure time in seconds (for plot annotation)')
    parser.add_argument('--output-dir',   default='results')
    parser.add_argument('--all-samples',  action='store_true',
                        help='Run pipeline on all bundled sample datasets')
    parser.add_argument('--rate-factor',  type=float, default=2.5)
    parser.add_argument('--b-decline',    type=float, default=0.3)
    args = parser.parse_args()

    if args.all_samples:
        datasets = list_sample_datasets()
        ae_datasets = {k: v for k, v in datasets.items() if k.startswith('ae_')}
        if not ae_datasets:
            print("No sample CSVs found. Run: python data/generate_samples.py")
            sys.exit(1)
        for key, ae_path in sorted(ae_datasets.items()):
            scenario = key.replace('ae_', '')
            ss_key   = f'ss_{scenario}'
            ss_path  = datasets.get(ss_key)
            ft       = FAILURE_TIMES.get(key)
            label    = scenario.replace('_', ' ').replace('MPa', ' MPa')
            run_pipeline(
                ae_path, ss_path=ss_path, label=label,
                failure_time=ft, output_dir=args.output_dir,
                rate_factor=args.rate_factor, b_decline=args.b_decline,
            )

    elif args.ae:
        run_pipeline(
            args.ae, ss_path=args.ss, label=args.label,
            failure_time=args.failure_time, output_dir=args.output_dir,
            rate_factor=args.rate_factor, b_decline=args.b_decline,
        )

    else:
        parser.print_help()
        sys.exit(0)


if __name__ == '__main__':
    main()
