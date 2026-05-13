"""
Generate synthetic AE and stress-strain datasets that mimic real triaxial
compression experiment data.

Three scenarios:
  1. rock_5MPa  – brittle failure under low confining pressure (5 MPa)
  2. rock_30MPa – semi-brittle at moderate confinement (30 MPa)
  3. rock_50MPa – approaching ductile at higher confinement (50 MPa)

Each dataset includes:
  - ae_<name>.csv     : AE hit records (time, amplitude, energy, frequency)
  - ss_<name>.csv     : timed stress-strain data

Run:
    python data/generate_samples.py
"""

import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(2024)

OUTPUT_DIR = os.path.dirname(__file__)

DURATION = 120.0   # test duration in seconds


def failure_time(scenario):
    return {'rock_5MPa': 80.0, 'rock_30MPa': 95.0, 'rock_50MPa': 110.0}[scenario]


def gen_ae_hits(scenario):
    """
    Simulate AE hit catalogue.  Events follow three phases:
      1. Background (low rate)
      2. Pre-failure acceleration (hits cluster near failure time)
      3. Post-failure ringdown
    """
    ft   = failure_time(scenario)
    # Phase durations
    t_bg_end   = 0.7 * ft
    t_acc_end  = ft
    t_post_end = DURATION

    # Background hits
    n_bg  = {'rock_5MPa': 400, 'rock_30MPa': 600, 'rock_50MPa': 900}[scenario]
    t_bg  = rng.uniform(0, t_bg_end, n_bg)

    # Accelerating pre-failure AE (rate increases quadratically toward failure)
    n_pre  = {'rock_5MPa': 800, 'rock_30MPa': 600, 'rock_50MPa': 500}[scenario]
    u      = rng.power(3, n_pre)            # biased toward 1 (near failure)
    t_pre  = t_bg_end + u * (t_acc_end - t_bg_end)

    # Post-failure ringdown
    n_post = {'rock_5MPa': 200, 'rock_30MPa': 300, 'rock_50MPa': 200}[scenario]
    t_post = rng.uniform(ft, t_post_end, n_post)

    t_all  = np.sort(np.concatenate([t_bg, t_pre, t_post]))

    # Amplitudes: larger during acceleration and failure
    def amplitude(t):
        phase_factor = np.where(t < t_bg_end, 1.0,
                       np.where(t < t_acc_end,
                                1.0 + 1.2 * (t - t_bg_end) / (t_acc_end - t_bg_end),
                                0.8))
        base = rng.uniform(25, 65, size=len(t))
        return np.clip(base * phase_factor + rng.normal(0, 3, len(t)), 20, 99)

    amp = amplitude(t_all)

    # Energy: correlated with amplitude (roughly proportional to A^2)
    energy = 0.01 * amp**2 * (1 + rng.exponential(0.5, len(t_all)))

    # Duration (us): log-normal, loosely correlated with amplitude
    duration = np.exp(rng.normal(2.5 + amp / 80, 0.4))

    # Counts: integer, correlated with duration
    counts = np.maximum(1, (duration / 20 * rng.uniform(0.5, 2.0, len(t_all))).astype(int))

    # Frequency: decreases toward failure (known spectral shift)
    freq_base = {'rock_5MPa': 200, 'rock_30MPa': 180, 'rock_50MPa': 160}[scenario]
    freq = freq_base - 60 * np.clip((t_all - t_bg_end) / ft, 0, 1)
    freq += rng.normal(0, 15, len(t_all))
    freq = np.clip(freq, 50, 350)

    df = pd.DataFrame({
        'time_s':        np.round(t_all, 4),
        'amplitude_db':  np.round(amp, 2),
        'energy_aj':     np.round(energy, 4),
        'duration_us':   np.round(duration, 2),
        'counts':        counts,
        'frequency_khz': np.round(freq, 2),
    })

    path = os.path.join(OUTPUT_DIR, f'ae_{scenario}.csv')
    df.to_csv(path, index=False)
    print(f"  Saved: {path}  ({len(df)} events)")


def gen_stress_strain(scenario):
    """
    Generate timed stress-strain record on same time axis as AE data.
    """
    n    = 600
    t    = np.linspace(0, DURATION, n)
    ft   = failure_time(scenario)

    E_MPa = {'rock_5MPa': 45_000, 'rock_30MPa': 35_000, 'rock_50MPa': 25_000}[scenario]
    UCS   = {'rock_5MPa': 120.0,  'rock_30MPa': 180.0,  'rock_50MPa': 220.0}[scenario]
    eps_f = {'rock_5MPa': 0.005,  'rock_30MPa': 0.012,  'rock_50MPa': 0.025}[scenario]

    strain_rate = eps_f / ft   # strain/s
    strain = strain_rate * np.minimum(t, ft)

    eps_y = UCS * 0.85 / E_MPa
    stress = np.where(
        strain <= eps_y,
        E_MPa * strain,
        UCS * (1 - 0.5 * (strain - eps_y) / (eps_f - eps_y))
    )
    # Post-failure
    fail_mask = t > ft
    post_drop = np.where(
        scenario == 'rock_5MPa',
        UCS * np.exp(-20 * (t[fail_mask] - ft)),
        UCS * 0.4 * np.exp(-5 * (t[fail_mask] - ft))
    )
    stress[fail_mask] = post_drop
    stress = np.clip(stress + rng.normal(0, 0.5, n), 0, None)
    strain = np.clip(strain + rng.normal(0, 0.00005, n), 0, None)

    df = pd.DataFrame({
        'time_s': np.round(t, 4),
        'stress': np.round(stress, 4),
        'strain': np.round(strain, 7),
    })

    path = os.path.join(OUTPUT_DIR, f'ss_{scenario}.csv')
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")


if __name__ == '__main__':
    scenarios = ['rock_5MPa', 'rock_30MPa', 'rock_50MPa']
    print("Generating AE sample datasets...")
    for s in scenarios:
        gen_ae_hits(s)
        gen_stress_strain(s)
    print("Done.")
