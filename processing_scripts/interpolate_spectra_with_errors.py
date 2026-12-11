#!/usr/bin/env python3
"""
Step 2 of the TR-PEIS processing pipeline: interpolate the raw TR-PEIS data
onto a common time grid and estimate a per-point error for every interpolated
spectrum, ready for weighted fitting in eisyFIT.

For every (Tech, frequency) time series the series is interpolated onto a common
relative-time grid with EACH selected method:

  linear  piecewise-linear interpolation (np.interp) of the raw points
  smooth  linear sampling of a Savitzky-Golay smoothed curve (the curve does
          NOT pass through the raw points)

(PCHIP is intentionally not included in this public pipeline.)

Per-point error model (4 error "modes" are later built from these columns in
create_eisyfit_project.py):

  err_interp   interpolation-noise error: RMS of leave-one-out residuals of the
               raw points (each raw point vs the method's own curve rebuilt
               without it) within a +/-0.5 s window, floored at 0.01 % of the
               interpolated value. Same definition for both methods.
  err_drift    long-term drift error across Techs, computed from RAW data only
               (nearest-neighbor pairing of raw points between Techs,
               |dt| <= 0.15 s; pair std = |a-b|/sqrt(2); 2-sigma cut vs a
               rolling-median trend). Repeated frequencies (measured in 2+
               Techs) use their own time-resolved std; once-measured
               frequencies get the relative std of the repeated frequencies at
               the same time slice, fitted as a robust STRAIGHT LINE in
               log10(f) (iterative MAD-based outlier rejection) and scaled by
               |Z|.
  err          total error = sqrt(err_drift^2 + err_interp^2), floored at
               0.1 % of |Z| so every value is positive and finite.

Reconstructed spectra (one spectrum per time slice, averaging same-frequency
points across Techs) are exported per method.

Outputs, under <output_dir>/<method>/ for each method:
    <name>_<method>_reconstructed_spectra_with_errors.csv   kept points with
        all error columns (cycle_number, time/s, freq/Hz, Re(Z)/Ohm,
        -Im(Z)/Ohm, err Re(Z)/Ohm, err -Im(Z)/Ohm, err_interp ..., err_drift ...,
        n_techs, optional <Ewe>/V, <I>/mA)
    <name>_<method>_cut_points_2sigma.csv                   cut outlier points
    plots/freq_<f>Hz_<method>_Re_Im_I.png   Re, -Im, I vs time: raw points per
        Tech + interpolated curve per Tech (several frequencies)
    plots/mean_std_vs_frequency_3sigma_t<t>s.png   drift std vs frequency at
        selected time slices + the robust line used for non-repeated freqs
Under <output_dir>/error_comparison/:
    error_comparison_interp_vs_drift_<method>.png
    error_scatter_drift_vs_interp_<method>.png
    error_vs_time_<method>.png

<name> is the input file base name (any file name works; it is sanitized for
use in output file names).

Usage:
    python interpolate_spectra_with_errors.py <input_PEIS_file> <output_dir>
        [--methods linear,smooth] [--time-start S] [--time-end S] [--time-step S]
        [--skip-first-techs N] [--max-tech N]

Options:
    --methods           comma-separated interpolation methods, subset of
                        "linear,smooth" (default: linear,smooth)
    --time-start        first grid time in s from Tech start (default: 0.1)
    --time-end          last grid time in s (default: auto = shortest common
                        relative time across the kept Techs)
    --time-step         grid step in s (default: 0.1)
    --skip-first-techs  drop Techs with Tech number < N (default: 0 = keep all)
    --max-tech          keep only Techs with Tech number <= N (default: none)

Example:
    python interpolate_spectra_with_errors.py "C:\\data\\trpeis_at_1,46V_100p_PEIS.txt" "C:\\data\\interpolation"

The CSVs produced here are the direct input for create_eisyfit_project.py:
pass the same <output_dir> and the input file base name <name> to it.

Requires: numpy, pandas, matplotlib, scipy.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# ============================================================================
# CONFIGURATION (defaults; all overridable via command line)
# ============================================================================

SMOOTH_WINDOW = 5        # rolling-mean window for sigma(t) smoothing
TREND_WINDOW = 7         # rolling-median window for the outlier trend
CUT_N_SIGMA = 2.0        # cut points whose std is > 2 sigma above the trend
ERR_FLOOR_REL = 0.001    # total error floor as fraction of |Z| (0.1 %)
INTERP_ERR_WINDOW = 0.5  # half-window (s) for leave-one-out residual RMS
INTERP_ERR_FLOOR_REL = 1e-4  # interp-noise floor as fraction of |value| (0.01 %)
SG_WINDOW = 11           # Savitzky-Golay window in raw points (odd)
SG_POLY = 3              # Savitzky-Golay polynomial order
ERR_OUTLIER_SIGMA = 3.0  # robust cut (MAD-sigmas) rejecting outlier repeated freqs from the std-vs-logf line
ERR_ROBUST_ITERS = 3     # iterations of outlier rejection + line re-fit
PLOT_TIMES_S = [2, 3, 4, 6, 8, 10, 20, 30]  # time slices for the std-vs-freq plots (clipped to the grid)
N_PLOT_FREQS = 6         # number of frequencies for the Re/-Im/I vs time plots


def sanitize_filename(name):
    """Make a string safe for use in file names."""
    if name.lower().endswith('.txt'):
        name = name.rsplit('.', 1)[0]
    return name.replace(',', '_').replace(' ', '_').replace('#', '_')


def rolling_mean(y, window):
    return pd.Series(y, dtype=float).rolling(window, center=True, min_periods=1).mean().to_numpy()


def rolling_median(y, window):
    return pd.Series(y, dtype=float).rolling(window, center=True, min_periods=1).median().to_numpy()


def robust_line_logf(x, y):
    """Fit y = a*x + b (x = log10 freq) and iteratively reject points whose
    residual is > ERR_OUTLIER_SIGMA * (1.4826*MAD) from the line.

    Returns (a, b, keep_mask). Outlier repeated frequencies are excluded from
    the fit so they do not distort the trend line used to error non-repeated
    frequencies."""
    keep = np.ones(len(x), dtype=bool)
    a = b = 0.0
    for _ in range(ERR_ROBUST_ITERS):
        if keep.sum() < 2:
            keep = np.ones(len(x), dtype=bool)
        a, b = np.polyfit(x[keep], y[keep], 1)
        resid = y - (a * x + b)
        r = resid[keep]
        med = np.median(r)
        mad = np.median(np.abs(r - med))
        scale = 1.4826 * mad if mad > 0 else float(np.std(r))
        if scale <= 0:
            break
        new_keep = np.abs(resid) <= ERR_OUTLIER_SIGMA * scale
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if keep.sum() < 2:
        keep = np.ones(len(x), dtype=bool)
    a, b = np.polyfit(x[keep], y[keep], 1)
    return a, b, keep


def line_trend_logf(x, y, xq):
    """Robust line trend y(x) (x = log10 freq) evaluated at xq -- the drift
    error estimate for non-repeated frequencies (a fitted straight line in
    log10(f), not point-to-point interpolation)."""
    a, b, _ = robust_line_logf(x, y)
    return a * xq + b


def savgol_window(n):
    """Largest odd Savitzky-Golay window <= n (and <= SG_WINDOW), at least 5."""
    w = min(SG_WINDOW, n)
    if w % 2 == 0:
        w -= 1
    return max(w, 5 if n >= 5 else n - (1 - n % 2))


def smooth_series(times_rel, values):
    """Savitzky-Golay smoothed copy of a raw series (same x positions)."""
    order = np.argsort(times_rel, kind='stable')
    x, y = times_rel[order], values[order]
    w = savgol_window(len(x))
    if len(x) <= SG_POLY or w <= SG_POLY:
        return x, y
    return x, savgol_filter(y, w, SG_POLY)


def interp_series(method, t_grid, times_rel, values):
    """Interpolate one series onto t_grid; NaN outside the measured range."""
    order = np.argsort(times_rel, kind='stable')
    x, y = times_rel[order], values[order]
    if method == 'linear':
        return np.interp(t_grid, x, y, left=np.nan, right=np.nan)
    if method == 'smooth':
        xs, ys = smooth_series(times_rel, values)
        return np.interp(t_grid, xs, ys, left=np.nan, right=np.nan)
    raise ValueError(f'unknown interpolation method: {method!r} (use linear or smooth)')


def loo_residuals(method, times_rel, values):
    """Leave-one-out residuals of the raw points against the method's own
    curve: residual of point i = y_i minus the method's curve rebuilt WITHOUT
    point i, evaluated at x_i. Same error definition for every method."""
    order = np.argsort(times_rel, kind='stable')
    x, y = times_rel[order], values[order]
    x_u, first_idx = np.unique(x, return_index=True)
    y_u = y[first_idx]
    n = len(x_u)
    resid = np.zeros(n)
    if n < 3:
        return x_u, resid
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        if method == 'linear':
            f = np.interp(x_u[i], x_u[mask], y_u[mask])
        elif method == 'smooth':
            _, ys = smooth_series(x_u[mask], y_u[mask])
            f = np.interp(x_u[i], x_u[mask], ys)
        else:
            raise ValueError(f'unknown interpolation method: {method!r}')
        resid[i] = y_u[i] - f
    return x_u, resid


def interp_noise_error(method, t_grid, times_rel, values):
    """RMS of leave-one-out residuals within +/-INTERP_ERR_WINDOW of each grid
    point, floored at INTERP_ERR_FLOOR_REL * |interpolated value| (LOORMS)."""
    x_u, resid = loo_residuals(method, times_rel, values)
    y_grid = interp_series(method, t_grid, times_rel, values)
    err = np.full(len(t_grid), np.nan)
    r2 = resid ** 2
    for j, t in enumerate(t_grid):
        m = np.abs(x_u - t) <= INTERP_ERR_WINDOW
        err[j] = np.sqrt(np.mean(r2[m])) if np.any(m) else 0.0
    floor = INTERP_ERR_FLOOR_REL * np.abs(y_grid)
    return np.where(np.isfinite(y_grid), np.maximum(err, floor), np.nan)


def raw_pair_sigma(df_peis, freq, tol=0.15):
    """Interpolation-free drift std for a repeated frequency: nearest-neighbor
    pairing of raw points between Techs (|dt| <= tol), pair std = |a-b|/sqrt(2).
    Returns (mid_times, std_re, std_im) of all pairs, or None."""
    techs = sorted(df_peis[df_peis['freq/Hz'] == freq]['Tech'].unique())
    series = {}
    for t in techs:
        s = df_peis[(df_peis['Tech'] == t) & (df_peis['freq/Hz'] == freq)].sort_values('time/s')
        if len(s) < 2:
            continue
        tr = s['time/s'].to_numpy() - s['time/s'].iloc[0]
        series[int(t)] = (tr, s['Re(Z)/Ohm'].to_numpy(), s['-Im(Z)/Ohm'].to_numpy())
    mids, sre, sim = [], [], []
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
    if not mids:
        return None
    order = np.argsort(np.concatenate(mids))
    return (np.concatenate(mids)[order], np.concatenate(sre)[order], np.concatenate(sim)[order])


def process_method(method, df_peis, times, basename, out_dir, plot_times):
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"=" * 70}\nMETHOD: {method}\n{"=" * 70}')

    # --- interpolate every (Tech, freq) series on the common grid ---
    techs = np.sort(df_peis['Tech'].unique())
    rows = []
    for tech in techs:
        tech_data = df_peis[df_peis['Tech'] == tech]
        for freq in np.sort(tech_data['freq/Hz'].unique()):
            fd = tech_data[tech_data['freq/Hz'] == freq].sort_values('time/s')
            if len(fd) < 2:
                continue
            times_rel = fd['time/s'].to_numpy() - fd['time/s'].iloc[0]
            cols = {'Re(Z)/Ohm': fd['Re(Z)/Ohm'].to_numpy(),
                    '-Im(Z)/Ohm': fd['-Im(Z)/Ohm'].to_numpy()}
            if 'Ewe/V' in fd:
                cols['<Ewe>/V'] = fd['Ewe/V'].to_numpy()
            if 'I/mA' in fd:
                cols['<I>/mA'] = fd['I/mA'].to_numpy()
            interp, err = {}, {}
            for cname, vals in cols.items():
                interp[cname] = interp_series(method, times, times_rel, vals)
                err[cname] = interp_noise_error(method, times, times_rel, vals)
            for j, t in enumerate(times):
                if np.isnan(interp['Re(Z)/Ohm'][j]) or np.isnan(interp['-Im(Z)/Ohm'][j]):
                    continue
                row = {'cycle_number': j + 1, 'time/s': float(t), 'freq/Hz': float(freq),
                       'Tech': int(tech),
                       'Re(Z)/Ohm': interp['Re(Z)/Ohm'][j], '-Im(Z)/Ohm': interp['-Im(Z)/Ohm'][j],
                       'err_interp Re(Z)/Ohm': err['Re(Z)/Ohm'][j],
                       'err_interp -Im(Z)/Ohm': err['-Im(Z)/Ohm'][j]}
                if '<Ewe>/V' in cols:
                    row['<Ewe>/V'] = interp['<Ewe>/V'][j]
                if '<I>/mA' in cols:
                    row['<I>/mA'] = interp['<I>/mA'][j]
                    row['err_interp <I>/mA'] = err['<I>/mA'][j]
                rows.append(row)
    df_pts = pd.DataFrame(rows)
    print(f'Interpolated points (per Tech): {len(df_pts)}')

    # --- reconstructed spectra: average same-frequency points within a cycle ---
    agg = {'Re(Z)/Ohm': 'mean', '-Im(Z)/Ohm': 'mean', 'Tech': 'nunique',
           'err_interp Re(Z)/Ohm': lambda s: np.sqrt(np.mean(s ** 2)),
           'err_interp -Im(Z)/Ohm': lambda s: np.sqrt(np.mean(s ** 2))}
    if '<Ewe>/V' in df_pts:
        agg['<Ewe>/V'] = 'mean'
    if '<I>/mA' in df_pts:
        agg['<I>/mA'] = 'mean'
        agg['err_interp <I>/mA'] = lambda s: np.sqrt(np.mean(s ** 2))
    df_spec = (df_pts.groupby(['cycle_number', 'time/s', 'freq/Hz'], as_index=False)
               .agg(agg).rename(columns={'Tech': 'n_techs'}))
    df_spec['|Z|/Ohm'] = np.sqrt(df_spec['Re(Z)/Ohm'] ** 2 + df_spec['-Im(Z)/Ohm'] ** 2)
    df_spec = df_spec.sort_values(['cycle_number', 'time/s', 'freq/Hz'],
                                  ascending=[True, True, False]).reset_index(drop=True)
    print(f'Reconstructed spectrum points (cycle, freq): {len(df_spec)}')

    # --- time-resolved drift std across Techs for repeated frequencies (raw pairs) ---
    freq_tech_count = df_pts.groupby('freq/Hz')['Tech'].nunique()
    repeated_freqs = sorted(f for f, n in freq_tech_count.items() if n >= 2)
    print(f'Repeated frequencies (>=2 Techs): {len(repeated_freqs)}')

    sigma_smooth = {}
    cut_keys = set()
    for freq in repeated_freqs:
        pair = raw_pair_sigma(df_peis, freq)
        if pair is None:
            sigma_re = np.full(len(times), np.nan)
            sigma_im = np.full(len(times), np.nan)
        else:
            mid, sre, sim = pair
            sigma_re = np.interp(times, mid, sre)
            sigma_im = np.interp(times, mid, sim)
        sigma_smooth[freq] = (rolling_mean(sigma_re, SMOOTH_WINDOW),
                              rolling_mean(sigma_im, SMOOTH_WINDOW))
        combined = (sigma_re + sigma_im) / 2.0
        resid = combined - rolling_median(combined, TREND_WINDOW)
        rstd = np.nanstd(resid, ddof=1)
        cut = np.zeros(len(times), dtype=bool)
        if np.isfinite(rstd) and rstd > 0:
            cut = resid > CUT_N_SIGMA * rstd
        for j in range(len(times)):
            if cut[j] and np.isfinite(combined[j]):
                cut_keys.add((freq, j + 1))

    # --- per-point errors: drift std + interpolation noise ---
    # method-independent reference |Z| from the RAW data
    ref_z = {}
    for freq in df_spec['freq/Hz'].unique():
        xs, zs = [], []
        for t in sorted(df_peis[df_peis['freq/Hz'] == freq]['Tech'].unique()):
            s = df_peis[(df_peis['Tech'] == t) & (df_peis['freq/Hz'] == freq)].sort_values('time/s')
            if len(s) < 2:
                continue
            tr = s['time/s'].to_numpy() - s['time/s'].iloc[0]
            xs.append(tr)
            zs.append(np.sqrt(s['Re(Z)/Ohm'].to_numpy() ** 2 + s['-Im(Z)/Ohm'].to_numpy() ** 2))
        if xs:
            x = np.concatenate(xs)
            z = np.concatenate(zs)
            order = np.argsort(x, kind='stable')
            ref_z[freq] = np.interp(times, x[order], z[order])

    err_re = np.full(len(df_spec), np.nan)
    err_im = np.full(len(df_spec), np.nan)
    drift_re_col = np.full(len(df_spec), np.nan)
    drift_im_col = np.full(len(df_spec), np.nan)
    cut_flag = np.zeros(len(df_spec), dtype=bool)
    for idx, r in df_spec.iterrows():
        freq, cycle, z_abs = r['freq/Hz'], int(r['cycle_number']), r['|Z|/Ohm']
        floor = ERR_FLOOR_REL * z_abs
        j = cycle - 1
        z_ref = ref_z.get(freq, np.full(len(times), z_abs))[j]
        floor_drift = ERR_FLOOR_REL * z_ref
        if freq in sigma_smooth and np.isfinite(sigma_smooth[freq][0][j]):
            drift_re, drift_im = sigma_smooth[freq][0][j], sigma_smooth[freq][1][j]
        else:
            rep_at_t = [(f, sigma_smooth[f][0][j], sigma_smooth[f][1][j])
                        for f in repeated_freqs
                        if np.isfinite(sigma_smooth[f][0][j]) and np.isfinite(sigma_smooth[f][1][j])]
            if rep_at_t:
                rep_at_t.sort(key=lambda t: t[0])
                x = np.log10([f for f, _, _ in rep_at_t])
                y_re = np.array([sr / ref_z[f][j] for f, sr, _ in rep_at_t])
                y_im = np.array([si / ref_z[f][j] for f, _, si in rep_at_t])
                drift_re = max(line_trend_logf(x, y_re, np.log10(freq)) * z_ref, floor_drift)
                drift_im = max(line_trend_logf(x, y_im, np.log10(freq)) * z_ref, floor_drift)
            else:
                drift_re = drift_im = floor_drift
        if (freq, cycle) in cut_keys:
            cut_flag[idx] = True
        err_re[idx] = max(np.sqrt(drift_re ** 2 + r['err_interp Re(Z)/Ohm'] ** 2), floor)
        err_im[idx] = max(np.sqrt(drift_im ** 2 + r['err_interp -Im(Z)/Ohm'] ** 2), floor)
        drift_re_col[idx] = max(drift_re, floor_drift)
        drift_im_col[idx] = max(drift_im, floor_drift)

    df_spec['err Re(Z)/Ohm'] = err_re
    df_spec['err -Im(Z)/Ohm'] = err_im
    df_spec['err_drift Re(Z)/Ohm'] = drift_re_col
    df_spec['err_drift -Im(Z)/Ohm'] = drift_im_col
    df_spec['cut_2sigma'] = cut_flag
    df_kept = df_spec[~df_spec['cut_2sigma']].drop(columns=['cut_2sigma'])
    df_cut = df_spec[df_spec['cut_2sigma']].drop(columns=['cut_2sigma'])

    cols_main = ['cycle_number', 'time/s', 'freq/Hz', 'Re(Z)/Ohm', '-Im(Z)/Ohm',
                 'err Re(Z)/Ohm', 'err -Im(Z)/Ohm',
                 'err_interp Re(Z)/Ohm', 'err_interp -Im(Z)/Ohm',
                 'err_drift Re(Z)/Ohm', 'err_drift -Im(Z)/Ohm', 'n_techs']
    if '<Ewe>/V' in df_spec:
        cols_main.append('<Ewe>/V')
    if '<I>/mA' in df_spec:
        cols_main += ['<I>/mA', 'err_interp <I>/mA']

    out_main = os.path.join(out_dir, f'{basename}_{method}_reconstructed_spectra_with_errors.csv')
    out_cut = os.path.join(out_dir, f'{basename}_{method}_cut_points_2sigma.csv')
    df_kept[cols_main].to_csv(out_main, index=False, float_format='%.6f')
    df_cut[cols_main].to_csv(out_cut, index=False, float_format='%.6f')
    print(f'Kept {len(df_kept)} / {len(df_spec)} points (cut {len(df_cut)} at >{CUT_N_SIGMA:.0f} sigma)')
    print(f'Saved: {out_main}')
    print(f'Saved: {out_cut}')

    # --- plots ---
    plots_dir = os.path.join(out_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    # per-time-slice graphs: repeated-freq drift std at time t + robust line used
    all_freqs_f = np.sort(df_peis['freq/Hz'].unique())
    for t_target in plot_times:
        j = int(np.argmin(np.abs(times - t_target)))
        pts = []
        for f in repeated_freqs:
            if (np.isfinite(sigma_smooth[f][0][j]) and np.isfinite(sigma_smooth[f][1][j])
                    and np.isfinite(ref_z.get(f, np.full(len(times), np.nan))[j])):
                rel = ((sigma_smooth[f][0][j] + sigma_smooth[f][1][j]) / 2.0) / ref_z[f][j] * 100
                pts.append((f, rel))
        if not pts:
            continue
        pts.sort()
        xf = np.log10([p[0] for p in pts])
        yf = np.array([p[1] for p in pts])
        a, b, keep = robust_line_logf(xf, yf)
        curve = a * np.log10(all_freqs_f) + b
        plt.figure(figsize=(12, 8))
        plt.scatter(10 ** xf, yf, s=50, zorder=3, label=f'Repeated freqs at t = {times[j]:.1f} s')
        if np.any(~keep):
            plt.scatter(10 ** xf[~keep], yf[~keep], s=120, facecolor='none',
                        edgecolor='red', lw=2, zorder=4,
                        label=f'outliers rejected from line ({int((~keep).sum())}, >{ERR_OUTLIER_SIGMA:g} MAD-sigma)')
        plt.plot(all_freqs_f, curve, 'k--', lw=1.8, zorder=2,
                 label=f'Robust line fit std vs log10 f (a={a:.3f}, b={b:.3f}) - used for errors')
        plt.xscale('log')
        plt.xlabel('Frequency / Hz'); plt.ylabel('Drift std at this time slice (%)')
        plt.title(f'Drift std vs frequency at t = {times[j]:.1f} s after Tech start\n'
                  'smoothed curve = error estimate for non-repeated frequencies')
        plt.grid(True, alpha=0.3, which='both'); plt.legend(fontsize=10); plt.tight_layout()
        tname = f'{times[j]:.0f}' if abs(times[j] - round(times[j])) < 1e-9 else f'{times[j]:.1f}'
        plt.savefig(os.path.join(plots_dir, f'mean_std_vs_frequency_3sigma_t{tname}s.png'), dpi=200)
        plt.close()
        print(f'  plot saved: mean_std_vs_frequency_3sigma_t{tname}s.png')

    # Re, -Im, I vs time for several (log-spaced) frequencies
    available = sorted(df_peis['freq/Hz'].unique())
    logf = np.log10(available)
    picks = np.unique(np.linspace(0, len(available) - 1, min(N_PLOT_FREQS, len(available))).round().astype(int))
    for pi in picks:
        freq = available[pi]
        fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True)
        for tech in techs:
            td = df_peis[(df_peis['Tech'] == tech) & (df_peis['freq/Hz'] == freq)].sort_values('time/s')
            if len(td) < 2:
                continue
            times_rel = td['time/s'].to_numpy() - td['time/s'].iloc[0]
            color = f'C{int(tech) % 10}'
            axes[0].plot(times_rel, td['Re(Z)/Ohm'], 'o', ms=3, color=color, alpha=0.5)
            axes[1].plot(times_rel, td['-Im(Z)/Ohm'], 'o', ms=3, color=color, alpha=0.5)
            axes[2].plot(times_rel, td['I/mA'], 'o', ms=3, color=color, alpha=0.5)
            axes[0].plot(times, interp_series(method, times, times_rel, td['Re(Z)/Ohm'].to_numpy()),
                         '-', lw=1.2, color=color, label=f'Tech {int(tech)}')
            axes[1].plot(times, interp_series(method, times, times_rel, td['-Im(Z)/Ohm'].to_numpy()),
                         '-', lw=1.2, color=color)
            axes[2].plot(times, interp_series(method, times, times_rel, td['I/mA'].to_numpy()),
                         '-', lw=1.2, color=color)
        axes[0].set_ylabel('Re(Z) / Ohm')
        axes[1].set_ylabel('-Im(Z) / Ohm')
        axes[2].set_ylabel('I / mA')
        axes[2].set_xlabel('Time from Tech start / s')
        axes[0].set_title(f'{freq:.4f} Hz - {method} interpolation (markers: original, lines: interpolated)')
        axes[0].legend(fontsize=8)
        for ax in axes:
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, f'freq_{freq:.4f}Hz_{method}_Re_Im_I.png'), dpi=200)
        plt.close(fig)
        print(f'  plot saved: freq_{freq:.4f}Hz_{method}_Re_Im_I.png')
    return len(df_kept), len(df_cut)


def plot_error_comparison(base_dir, method, basename):
    """Diagnostic: compare err_interp (LOORMS) vs err_drift vs total error."""
    csv_path = os.path.join(base_dir, method, f'{basename}_{method}_reconstructed_spectra_with_errors.csv')
    if not os.path.exists(csv_path):
        print(f'  error comparison: missing {csv_path}, skipped')
        return
    out_dir = os.path.join(base_dir, 'error_comparison')
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    z = np.sqrt(df['Re(Z)/Ohm'] ** 2 + df['-Im(Z)/Ohm'] ** 2)
    df['rel_interp_pct'] = (df['err_interp Re(Z)/Ohm'] + df['err_interp -Im(Z)/Ohm']) / 2 / z * 100
    df['rel_drift_pct'] = (df['err_drift Re(Z)/Ohm'] + df['err_drift -Im(Z)/Ohm']) / 2 / z * 100
    df['rel_total_pct'] = (df['err Re(Z)/Ohm'] + df['err -Im(Z)/Ohm']) / 2 / z * 100
    g = df.groupby('freq/Hz').agg(
        interp=('rel_interp_pct', 'mean'), drift=('rel_drift_pct', 'mean'),
        total=('rel_total_pct', 'mean'), n_techs=('n_techs', 'first')).reset_index().sort_values('freq/Hz')

    rep = g[g['n_techs'] >= 2]
    xr = np.log10(rep['freq/Hz'].to_numpy())
    yr = rep['drift'].to_numpy()
    a, b, keep = robust_line_logf(xr, yr)
    allf = np.sort(df['freq/Hz'].unique())
    trend = a * np.log10(allf) + b

    g_rep = g[g['n_techs'] >= 2]
    g_non = g[g['n_techs'] < 2]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    a1.plot(g['freq/Hz'], g['interp'], 'o-', label='interpolation error (LOORMS)')
    a1.plot(g_non['freq/Hz'], g_non['drift'], '^-', color='tab:orange',
            label='drift error, non-repeated freqs (from robust line)')
    a1.scatter(g_rep['freq/Hz'], g_rep['drift'], s=60, color='tab:orange', zorder=3,
               label='drift error, repeated freqs (measured)')
    if np.any(~keep):
        a1.scatter(10 ** xr[~keep], yr[~keep], s=140, facecolor='none', edgecolor='red', lw=2,
                   zorder=5, label=f'rejected outliers ({int((~keep).sum())}, >{ERR_OUTLIER_SIGMA:g} MAD-sigma)')
    a1.plot(allf, trend, 'r--', lw=2, zorder=4,
            label=f'robust line fit drift vs log10 f (a={a:.3f}, b={b:.3f}) - trend used for errors')
    a1.plot(g['freq/Hz'], g['total'], 'k:', label='total sqrt(drift^2+interp^2)')
    a1.set_xscale('log'); a1.set_ylabel('mean relative error (%)')
    a1.set_title(f'{method}: interpolation vs repeated-frequency errors vs frequency')
    a1.grid(True, alpha=0.3, which='both'); a1.legend(fontsize=9)
    g_s = g.sort_values('freq/Hz')
    a2.plot(g_s['freq/Hz'], trend / g_s['interp'].to_numpy(), 'o-', color='purple')
    a2.axhline(1, color='k', ls=':', lw=1)
    a2.set_xscale('log'); a2.set_xlabel('Frequency / Hz')
    a2.set_ylabel('interpolated drift / interp ratio (used errors only)')
    a2.grid(True, alpha=0.3, which='both')
    fig.tight_layout()
    p1 = os.path.join(out_dir, f'error_comparison_interp_vs_drift_{method}.png')
    fig.savefig(p1, dpi=200); plt.close(fig)
    print(f'  saved {p1}')

    is_rep = df['n_techs'] >= 2
    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(df.loc[~is_rep, 'rel_interp_pct'], df.loc[~is_rep, 'rel_drift_pct'],
                    c=np.log10(df.loc[~is_rep, 'freq/Hz']), s=8, alpha=0.5, label='non-repeated freq')
    ax.scatter(df.loc[is_rep, 'rel_interp_pct'], df.loc[is_rep, 'rel_drift_pct'],
               c=np.log10(df.loc[is_rep, 'freq/Hz']), s=12, alpha=0.8, marker='s', label='repeated freq')
    lim = max(df['rel_interp_pct'].max(), df['rel_drift_pct'].max()) * 1.1
    ax.plot([0, lim], [0, lim], 'k--', lw=1)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('interpolation error LOORMS (%)'); ax.set_ylabel('repeated-frequency drift error (%)')
    ax.set_title(f'{method}: point-wise drift vs interpolation error (color = log10 freq)')
    ax.grid(True, alpha=0.3, which='both'); ax.legend(fontsize=10)
    cb = plt.colorbar(sc, ax=ax); cb.set_label('log10(freq / Hz)')
    fig.tight_layout()
    p2 = os.path.join(out_dir, f'error_scatter_drift_vs_interp_{method}.png')
    fig.savefig(p2, dpi=200); plt.close(fig)
    print(f'  saved {p2}')

    fig, ax = plt.subplots(figsize=(12, 7))
    for f_t in [3.0, 100.0, 20000.0]:
        f = allf[np.argmin(np.abs(np.log10(allf) - np.log10(f_t)))]
        d = df[np.isclose(df['freq/Hz'], f)].sort_values('time/s')
        ax.plot(d['time/s'], d['rel_interp_pct'], '-', alpha=0.8, label=f'interp {f:.2f} Hz')
        ax.plot(d['time/s'], d['rel_drift_pct'], '--', alpha=0.8, label=f'drift {f:.2f} Hz')
    ax.set_xlabel('time/s (cycle time)'); ax.set_ylabel('relative error (%)')
    ax.set_title(f'{method}: errors vs time at selected frequencies')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p3 = os.path.join(out_dir, f'error_vs_time_{method}.png')
    fig.savefig(p3, dpi=200); plt.close(fig)
    print(f'  saved {p3}')


def main():
    ap = argparse.ArgumentParser(
        description='Interpolate TR-PEIS data onto a common time grid (linear and/or '
                    'smooth/Savitzky-Golay) and estimate per-point errors '
                    '(interpolation noise LOORMS + drift std across Techs + total) '
                    'for weighted eisyFIT fitting.')
    ap.add_argument('input_file', help='raw TR-PEIS PEIS text file (tab-delimited)')
    ap.add_argument('output_dir', help='base output directory; per-method results go to '
                                       '<output_dir>/<method>/')
    ap.add_argument('--methods', default='linear,smooth',
                    help='comma-separated methods, subset of "linear,smooth" (default: linear,smooth)')
    ap.add_argument('--time-start', type=float, default=0.1, help='first grid time in s (default: 0.1)')
    ap.add_argument('--time-end', type=float, default=None,
                    help='last grid time in s (default: auto = shortest common relative time across kept Techs)')
    ap.add_argument('--time-step', type=float, default=0.1, help='grid step in s (default: 0.1)')
    ap.add_argument('--skip-first-techs', type=int, default=0,
                    help='drop Techs with Tech number < N (default: 0 = keep all)')
    ap.add_argument('--max-tech', type=int, default=None,
                    help='keep only Techs with Tech number <= N (default: none)')
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    bad = [m for m in methods if m not in ('linear', 'smooth')]
    if bad or not methods:
        ap.error(f'unknown method(s): {bad}; choose from linear, smooth')

    basename = sanitize_filename(os.path.basename(args.input_file))
    os.makedirs(args.output_dir, exist_ok=True)

    print(f'Input:  {args.input_file}')
    print(f'Output base: {args.output_dir}')
    print(f'Methods: {methods}')

    df_peis = pd.read_csv(args.input_file, sep='\\t')
    if args.skip_first_techs > 0:
        n0 = df_peis['Tech'].nunique()
        df_peis = df_peis[df_peis['Tech'] >= args.skip_first_techs].copy()
        print(f'Skipping first {args.skip_first_techs} Techs: {n0} -> {df_peis["Tech"].nunique()} Techs kept')
    if args.max_tech is not None:
        n0 = df_peis['Tech'].nunique()
        df_peis = df_peis[df_peis['Tech'] <= args.max_tech].copy()
        print(f'Keeping Techs <= {args.max_tech}: {n0} -> {df_peis["Tech"].nunique()} Techs kept')

    if args.time_end is not None:
        time_end = args.time_end
    else:
        df_rel = df_peis.copy()
        df_rel['time_relative'] = df_rel['time/s'] - df_rel.groupby('Tech')['time/s'].transform('min')
        time_end = float(np.floor(df_rel.groupby('Tech')['time_relative'].max().min() / args.time_step) * args.time_step)
    num_points = int(round((time_end - args.time_start) / args.time_step)) + 1
    times = np.linspace(args.time_start, time_end, num_points)
    print(f'Time grid: {args.time_start}s to {time_end:.1f}s, step={args.time_step}s ({num_points} points)')

    plot_times = [t for t in PLOT_TIMES_S if t <= time_end] or [float(times[len(times) // 2])]

    for method in methods:
        process_method(method, df_peis, times, basename, os.path.join(args.output_dir, method), plot_times)
    for method in methods:
        plot_error_comparison(args.output_dir, method, basename)
    print('\nComplete!')


if __name__ == '__main__':
    main()
