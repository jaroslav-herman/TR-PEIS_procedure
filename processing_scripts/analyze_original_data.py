#!/usr/bin/env python3
"""
Step 1 of the TR-PEIS processing pipeline: analyze the ORIGINAL (non-interpolated)
TR-PEIS data file and produce diagnostic plots.

Reads a raw TR-PEIS ``*_PEIS.txt`` file (tab-delimited EC-Lab export with
columns such as ``Tech``, ``time/s``, ``startTime/s``, ``freq/Hz``,
``Re(Z)/Ohm``, ``-Im(Z)/Ohm``, ``Ewe/V``, ``I/mA``) and creates, in the given
output directory:

Current plots (current evolution of the raw data):
  - <name>_all_frequencies_current_vs_time_ordered_by_Tech.png
      current vs absolute time, one line per Tech
  - <name>_combined_current.png
      current vs absolute time, one line per frequency
  - <name>_current_vs_tech_offset_<...>s.png
      current vs Tech number at fixed time offsets from each Tech start

Frequency_analysis/ (only for frequencies measured in 2+ Techs, i.e. the
repeated frequencies used later for the drift error):
  - <name>_nyquist_freq_<f>Hz_split_by_Tech.png   Nyquist plot per Tech
  - <name>_current_vs_time_freq_<f>Hz_split_by_Tech.png  current vs time from
    Tech start, per Tech

Time-resolved drift std of the repeated frequencies (3-sigma outlier removal,
interpolation-free nearest-neighbor pairing of raw points between Techs):
  - std_correct_time_resolved_3sigma.csv   full per-frequency diagnostics
  - mean_std_vs_frequency_3sigma.png        mean relative std vs frequency
    (colored by Tech span) + Savitzky-Golay smoothed drift trend in log10(f)
  - mean_std_vs_tech_span_3sigma.png        mean relative std vs Tech span
  - std_vs_time_plots/std_vs_time_freq_<f>Hz_techspan_<s>.png
    relative std vs time (with 3-sigma outliers marked) and |Z| evolution
    per Tech, one PNG per repeated frequency

Usage:
    python analyze_original_data.py <input_PEIS_file> <output_dir>
        [--time-end SECONDS] [--skip-first-techs N] [--max-tech N]
        [--offsets 5,10,15,20,25]

Options:
    --time-end          end of the common relative-time grid used for the std
                        analysis in seconds (default: auto = shortest common
                        relative time across the kept Techs, 0.1 s grid)
    --skip-first-techs  drop Techs with Tech number < N (dataset-specific;
                        default 0 = keep all)
    --max-tech          keep only Techs with Tech number <= N (default: none)
    --offsets           comma-separated time offsets (s from Tech start) for
                        the current-vs-Tech plot (default: 5,10,15,20,25)

Example:
    python analyze_original_data.py "C:\\data\\trpeis_at_1,46V_100p_PEIS.txt" "C:\\data\\output"

Requires: numpy, pandas, matplotlib, scipy.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import interpolate
from scipy.signal import savgol_filter


def sanitize_filename(name):
    """Make a string safe for use in file names."""
    if name.lower().endswith('.txt'):
        name = name.rsplit('.', 1)[0]
    return name.replace(',', '_').replace(' ', '_').replace('#', '_')


def load_peis(path):
    """Load a raw TR-PEIS PEIS text file (tab-delimited) and add the
    per-Tech relative time column 'time_relative' (s from Tech start)."""
    df = pd.read_csv(path, sep='\\t')
    df['time_relative'] = df['time/s'] - df.groupby('Tech')['time/s'].transform('min')
    return df


def tech_order_and_starts(data):
    """Return (ordered list of Techs, {Tech: startTime/s})."""
    tech_order, seen = [], set()
    for tech in data['Tech']:
        if tech not in seen:
            seen.add(tech)
            tech_order.append(tech)
    starts = {}
    for tech in tech_order:
        td = data[data['Tech'] == tech]
        if len(td) > 0 and 'startTime/s' in td:
            starts[tech] = td['startTime/s'].iloc[0]
    return tech_order, starts


def plot_current_by_tech(data, tech_order, out_dir, basename):
    plt.figure(figsize=(14, 8))
    for i, tech in enumerate(tech_order):
        td = data[data['Tech'] == tech].sort_values('time/s')
        if len(td) < 2:
            continue
        freq = td['freq/Hz'].iloc[0]
        plt.plot(td['time/s'], td['I/mA'], '-', color=f'C{i % 10}',
                 linewidth=1.5, label=f'Tech {tech}: {freq:.2f} Hz', alpha=0.7)
    plt.xlabel('Time / s', fontsize=12)
    plt.ylabel('Current / mA', fontsize=12)
    plt.title('Current vs. Time for All Frequency Cycles (Ordered by Tech)', fontsize=14)
    plt.grid(True, alpha=0.3)
    handles, labels = plt.gca().get_legend_handles_labels()
    if len(labels) > 20:  # keep the legend readable for many Techs
        idx = [0, len(labels) // 4, len(labels) // 2, 3 * len(labels) // 4, -1]
        handles = [handles[i] for i in idx]
        labels = [labels[i] for i in idx]
    plt.legend(handles=handles, labels=labels, bbox_to_anchor=(1.05, 1),
               loc='upper left', fontsize=8)
    plt.savefig(os.path.join(out_dir, f'{basename}_all_frequencies_current_vs_time_ordered_by_Tech.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_combined_current(data, out_dir, basename):
    plt.figure(figsize=(14, 8))
    for i, freq in enumerate(np.sort(data['freq/Hz'].unique())):
        fd = data[data['freq/Hz'] == freq].sort_values('time/s')
        if len(fd) < 2:
            continue
        plt.plot(fd['time/s'], fd['I/mA'], '-', color=f'C{i % 10}',
                 linewidth=1.5, label=f'{freq:.2f} Hz', alpha=0.7)
    plt.xlabel('Time / s', fontsize=12)
    plt.ylabel('I / mA', fontsize=12)
    plt.title('Current Evolution for All Frequencies', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.savefig(os.path.join(out_dir, f'{basename}_combined_current.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_current_vs_tech_offset(data, tech_order, starts, offsets, out_dir, basename):
    plot_data = {off: [] for off in offsets}
    for tech in tech_order:
        if tech not in starts:
            continue
        start = starts[tech]
        td = data[data['Tech'] == tech].sort_values('time/s')
        for off in offsets:
            target = start + off
            idx = int(np.argmin(np.abs(td['time/s'] - target)))
            if abs(td['time/s'].iloc[idx] - target) < 1.0:
                plot_data[off].append({'Tech': tech, 'I/mA': td['I/mA'].iloc[idx]})
    plt.figure(figsize=(14, 8))
    for i, off in enumerate(offsets):
        if not plot_data[off]:
            continue
        df_off = pd.DataFrame(plot_data[off]).sort_values('Tech')
        plt.plot(df_off['Tech'], df_off['I/mA'], '-o', color=f'C{i % 10}',
                 linewidth=2, markersize=6, label=f't + {off:.0f} s',
                 markerfacecolor='none', markeredgewidth=1.5)
    plt.xlabel('Tech Number', fontsize=12)
    plt.ylabel('Current / mA', fontsize=12)
    plt.title('Current vs Tech Number at Specific Time Offsets from Tech Start', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    suffix = '_'.join(f'{off:.0f}' for off in offsets)
    plt.savefig(os.path.join(out_dir, f'{basename}_current_vs_tech_offset_{suffix}s.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_frequency_analysis(data, out_dir, basename):
    """Per repeated frequency: Nyquist and current-vs-time, split by Tech."""
    freq_dir = os.path.join(out_dir, 'Frequency_analysis')
    os.makedirs(freq_dir, exist_ok=True)
    tech_freq = {t: data[data['Tech'] == t]['freq/Hz'].iloc[0] for t in data['Tech'].unique()}
    freq_techs = {}
    for tech, freq in tech_freq.items():
        freq_techs.setdefault(freq, []).append(tech)
    repeated = {f: sorted(ts) for f, ts in freq_techs.items() if len(ts) >= 2}
    print(f'Frequencies measured in 2+ Techs: {len(repeated)}')
    for freq in sorted(repeated):
        techs = repeated[freq]
        fstr = f'{freq:.4f}Hz'
        series = [(t, data[data['Tech'] == t].copy()) for t in techs]

        plt.figure(figsize=(10, 8))
        for i, (tech, td) in enumerate(series):
            plt.plot(td['Re(Z)/Ohm'], td['-Im(Z)/Ohm'], '-', color=f'C{i % 10}',
                     linewidth=1.5, alpha=0.8, label=f'Tech {tech}')
        plt.xlabel('Re(Z) / Ohm'); plt.ylabel('-Im(Z) / Ohm')
        plt.title(f'Nyquist Plot - {freq:.4f} Hz (split by Tech)', fontsize=14)
        plt.grid(True, alpha=0.3); plt.legend(fontsize=9); plt.tight_layout()
        plt.savefig(os.path.join(freq_dir, f'{basename}_nyquist_freq_{fstr}_split_by_Tech.png'), dpi=300)
        plt.close()

        plt.figure(figsize=(12, 7))
        for i, (tech, td) in enumerate(series):
            plt.plot(td['time_relative'], td['I/mA'], '-', color=f'C{i % 10}',
                     linewidth=1.5, alpha=0.8, label=f'Tech {tech}')
        plt.xlabel('Time from Tech start / s'); plt.ylabel('Current / mA')
        plt.title(f'Current vs Time - {freq:.4f} Hz (split by Tech)', fontsize=14)
        plt.grid(True, alpha=0.3); plt.legend(fontsize=9); plt.tight_layout()
        plt.savefig(os.path.join(freq_dir, f'{basename}_current_vs_time_freq_{fstr}_split_by_Tech.png'), dpi=300)
        plt.close()
        print(f'  {freq:.4f} Hz: saved nyquist + current_vs_time')


def std_analysis(df, time_grid, out_dir):
    """Time-resolved drift std of repeated frequencies (3-sigma filtered).

    Interpolation-free: raw points of each Tech are paired with the
    nearest-in-time raw point of every other Tech (|dt| <= 0.15 s); the
    ddof=1 std of two values is |a-b|/sqrt(2). Pair statistics are mapped onto
    the common time grid (the statistic, not the data, is interpolated).
    """
    tech_freq = {t: df[df['Tech'] == t]['freq/Hz'].iloc[0] for t in df['Tech'].unique()}
    freq_techs = {}
    for tech, freq in tech_freq.items():
        freq_techs.setdefault(freq, []).append(tech)

    tol = 0.15
    info_list = []
    for freq in sorted(freq_techs):
        techs = sorted(freq_techs[freq])
        if len(techs) < 2:
            continue
        span = max(techs) - min(techs)
        series = {}
        for t in techs:
            td = df[df['Tech'] == t]
            series[int(t)] = (td['time_relative'].to_numpy(),
                              td['Re(Z)/Ohm'].to_numpy(),
                              td['-Im(Z)/Ohm'].to_numpy())
        abs_z_per_tech = []
        for tr, re, im in series.values():
            re_g = interpolate.interp1d(tr, re, kind='linear', fill_value='extrapolate')(time_grid)
            im_g = interpolate.interp1d(tr, im, kind='linear', fill_value='extrapolate')(time_grid)
            abs_z_per_tech.append(np.sqrt(re_g ** 2 + im_g ** 2))

        mids, sre, sim, sz = [], [], [], []
        ids = sorted(series)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                x0, re0, im0 = series[ids[i]]
                x1, re1, im1 = series[ids[j]]
                near = np.clip(np.searchsorted(x1, x0), 1, len(x1) - 1)
                left = np.abs(x1[near - 1] - x0) <= np.abs(x1[near] - x0)
                near = np.where(left, near - 1, near)
                ok = np.abs(x1[near] - x0) <= tol
                if not np.any(ok):
                    continue
                mids.append((x0[ok] + x1[near[ok]]) / 2.0)
                sre.append(np.abs(re0[ok] - re1[near[ok]]) / np.sqrt(2.0))
                sim.append(np.abs(im0[ok] - im1[near[ok]]) / np.sqrt(2.0))
                sz.append((np.sqrt(re0[ok] ** 2 + im0[ok] ** 2)
                            + np.sqrt(re1[near[ok]] ** 2 + im1[near[ok]] ** 2)) / 2.0)
        if not mids:
            continue
        order = np.argsort(np.concatenate(mids))
        mid = np.concatenate(mids)[order]
        std_re = np.interp(time_grid, mid, np.concatenate(sre)[order])
        std_im = np.interp(time_grid, mid, np.concatenate(sim)[order])
        abs_std = (std_re + std_im) / 2.0
        mean_z = np.interp(time_grid, mid, np.concatenate(sz)[order])
        rel_std = np.where(mean_z > 1e-12, abs_std / mean_z * 100, 0)

        mean_rel = np.nanmean(rel_std)
        sigma_rel = np.nanstd(rel_std, ddof=1)
        mask = np.abs(rel_std - mean_rel) < 3 * sigma_rel  # 3-sigma cut
        clean = rel_std[mask]
        info_list.append({
            'freq': freq, 'n_techs': len(techs),
            'techs_str': ', '.join(str(int(t)) for t in techs), 'tech_span': span,
            'n_outliers': int(np.sum(~mask)), 'outlier_threshold_pct': 3 * sigma_rel,
            'mean_z_ohm': float(np.mean(mean_z)), 'mean_std_ohm': float(np.mean(abs_std)),
            'mean_std_pct': float(mean_rel),
            'mean_std_pct_3sigma': float(np.mean(clean)) if len(clean) else mean_rel,
            'max_std_pct': float(np.max(rel_std)), 'min_std_pct': float(np.min(rel_std)),
            'std_of_std_pct': float(sigma_rel), 'rel_std_time': rel_std,
            'outlier_mask': mask, 'abs_z_per_tech': abs_z_per_tech, 'techs': techs,
        })

    if not info_list:
        print('No repeated frequencies (each frequency measured once) -- std analysis not applicable.')
        return
    info_list.sort(key=lambda x: x['freq'], reverse=True)

    std_df = pd.DataFrame([{
        'Frequency_Hz': i['freq'], 'N_Techs': i['n_techs'], 'Techs': i['techs_str'],
        'Tech_span': i['tech_span'], 'N_time_points': len(time_grid),
        'N_outliers': i['n_outliers'],
        'Outlier_threshold_pct': round(i['outlier_threshold_pct'], 6),
        'Mean_Z_Ohm': round(i['mean_z_ohm'], 6),
        'Mean_std_Ohm': round(i['mean_std_ohm'], 10),
        'Mean_std_pct': round(i['mean_std_pct'], 6),
        'Mean_std_pct_3sigma': round(i['mean_std_pct_3sigma'], 6),
        'Max_std_pct': round(i['max_std_pct'], 6),
        'Min_std_pct': round(i['min_std_pct'], 6),
        'Std_of_std_pct': round(i['std_of_std_pct'], 6),
    } for i in info_list])
    std_df.to_csv(os.path.join(out_dir, 'std_correct_time_resolved_3sigma.csv'), index=False)
    print('Saved: std_correct_time_resolved_3sigma.csv')

    # Savitzky-Golay smoothed drift-trend curve across ALL frequencies (log10 f)
    rep = std_df.sort_values('Frequency_Hz')
    x_rep = np.log10(rep['Frequency_Hz'].to_numpy())
    y_rep = rep['Mean_std_pct_3sigma'].to_numpy()
    w = min(7, len(x_rep) if len(x_rep) % 2 == 1 else len(x_rep) - 1)
    w = max(w, 5)
    y_smooth = savgol_filter(y_rep, w, 2) if len(x_rep) >= w else y_rep
    all_freqs = np.sort(df['freq/Hz'].unique())
    curve = np.interp(np.log10(all_freqs), x_rep, y_smooth)

    plt.figure(figsize=(12, 8))
    plt.scatter(std_df['Frequency_Hz'], std_df['Mean_std_pct_3sigma'],
                c=std_df['Tech_span'], cmap='viridis', s=50, zorder=3)
    cbar = plt.colorbar(); cbar.set_label('Tech Span')
    plt.plot(all_freqs, curve, 'k--', lw=1.8, zorder=2,
             label=f'Drift trend, smoothed (SG w={w}, p=2 in log f)')
    plt.xscale('log')
    plt.xlabel('Frequency / Hz'); plt.ylabel('Mean Relative Std, 3-sigma filtered (%)')
    plt.title('Mean Std vs Frequency (3-sigma filtered, colored by Tech Span)\n'
              '+ between-Tech drift trend smoothed across frequency')
    plt.grid(True, alpha=0.3, which='both'); plt.legend(fontsize=10); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'mean_std_vs_frequency_3sigma.png'), dpi=300)
    plt.close()
    print('Saved: mean_std_vs_frequency_3sigma.png')

    plt.figure(figsize=(12, 8))
    plt.scatter(std_df['Tech_span'], std_df['Mean_std_pct_3sigma'],
                c=std_df['Frequency_Hz'], cmap='viridis', s=50, norm=mcolors.LogNorm())
    cbar = plt.colorbar(); cbar.set_label('Frequency / Hz (log scale)')
    plt.xlabel('Tech Span'); plt.ylabel('Mean Relative Std, 3-sigma filtered (%)')
    plt.title('Mean Std vs Tech Span (3-sigma filtered, log colormap)')
    plt.grid(True, alpha=0.3, which='both'); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'mean_std_vs_tech_span_3sigma.png'), dpi=300)
    plt.close()
    print('Saved: mean_std_vs_tech_span_3sigma.png')

    std_dir = os.path.join(out_dir, 'std_vs_time_plots')
    os.makedirs(std_dir, exist_ok=True)
    for info in info_list:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        ax1.plot(time_grid, info['rel_std_time'], 'o-', alpha=0.5, markersize=3,
                 label='Relative Std (%)')
        out = ~info['outlier_mask']
        if np.any(out):
            ax1.plot(time_grid[out], info['rel_std_time'][out], 'rx', markersize=6,
                     label=f"Outliers ({info['n_outliers']})")
        ax1.axhline(y=info['mean_std_pct_3sigma'], color='k', linestyle='--',
                    label=f"3-sigma filtered mean: {info['mean_std_pct_3sigma']:.4f}%")
        ax1.set_ylabel('Relative Std (%)')
        ax1.set_title(f"Std vs Time - {info['freq']:.4f} Hz (Techs: {info['techs_str']}, span={info['tech_span']})")
        ax1.legend(); ax1.grid(True, alpha=0.3)
        for i, tech in enumerate(info['techs']):
            ax2.plot(time_grid, info['abs_z_per_tech'][i], alpha=0.7, linewidth=1.2,
                     label=f'Tech {int(tech)}')
        ax2.set_xlabel('Time from Tech start / s'); ax2.set_ylabel('|Z| / Ohm')
        ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        fname = f"std_vs_time_freq_{info['freq']:.4f}Hz_techspan_{info['tech_span']}.png"
        plt.savefig(os.path.join(std_dir, fname), dpi=300)
        plt.close()
    print(f'Saved: {len(info_list)} std_vs_time_plots')


def main():
    ap = argparse.ArgumentParser(
        description='Analyze original (non-interpolated) TR-PEIS data: current plots, '
                    'per-frequency plots for repeated frequencies, and time-resolved '
                    'drift std of repeated frequencies (3-sigma filtered).')
    ap.add_argument('input_file', help='raw TR-PEIS PEIS text file (tab-delimited)')
    ap.add_argument('output_dir', help='directory where all outputs are written')
    ap.add_argument('--time-end', type=float, default=None,
                    help='end of the std-analysis time grid in s (default: auto, '
                         'shortest common relative time across kept Techs)')
    ap.add_argument('--skip-first-techs', type=int, default=0,
                    help='drop Techs with Tech number < N (default: 0 = keep all)')
    ap.add_argument('--max-tech', type=int, default=None,
                    help='keep only Techs with Tech number <= N (default: none)')
    ap.add_argument('--offsets', default='5,10,15,20,25',
                    help='comma-separated time offsets (s from Tech start) for the '
                         'current-vs-Tech plot (default: 5,10,15,20,25)')
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    basename = sanitize_filename(os.path.basename(args.input_file))
    offsets = [float(x) for x in args.offsets.split(',')]

    print('=' * 70)
    print('TR-PEIS original-data analysis')
    print('=' * 70)
    print(f'Input:  {args.input_file}')
    print(f'Output: {args.output_dir}')

    data = load_peis(args.input_file)
    print(f'Loaded {len(data)} rows, columns: {list(data.columns)}')

    if args.skip_first_techs > 0:
        n0 = data['Tech'].nunique()
        data = data[data['Tech'] >= args.skip_first_techs].copy()
        print(f'Skipping first {args.skip_first_techs} Techs: {n0} -> {data["Tech"].nunique()} Techs kept')
    if args.max_tech is not None:
        n0 = data['Tech'].nunique()
        data = data[data['Tech'] <= args.max_tech].copy()
        print(f'Keeping Techs <= {args.max_tech}: {n0} -> {data["Tech"].nunique()} Techs kept')

    tech_order, starts = tech_order_and_starts(data)
    print(f'Found {len(tech_order)} unique Techs')

    print('\nCurrent plots...')
    plot_current_by_tech(data, tech_order, args.output_dir, basename)
    plot_combined_current(data, args.output_dir, basename)
    plot_current_vs_tech_offset(data, tech_order, starts, offsets, args.output_dir, basename)
    print('  saved 3 current plots')

    print('\nFrequency analysis (repeated frequencies)...')
    plot_frequency_analysis(data, args.output_dir, basename)

    print('\nDrift std analysis (repeated frequencies, 3-sigma)...')
    if args.time_end is not None:
        time_end = args.time_end
    else:
        t_max = data.groupby('Tech')['time_relative'].max().min()
        time_end = float(np.floor(t_max * 10) / 10)
    time_grid = np.arange(0.1, time_end, 0.1)
    print(f'Time grid: 0.1 s .. {time_end:.1f} s ({len(time_grid)} points)')
    std_analysis(data, time_grid, args.output_dir)

    print('\n' + '=' * 70)
    print('Complete!')
    print('=' * 70)


if __name__ == '__main__':
    main()
