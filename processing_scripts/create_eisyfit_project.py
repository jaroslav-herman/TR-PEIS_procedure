#!/usr/bin/env python3
"""
Step 3 of the TR-PEIS processing pipeline: create the eisyFIT project(s) ready
to fit, one per interpolation method, each containing FOUR datasets that differ
only in how the per-point errors are used as fit weights.

For each method, the reconstructed-spectra CSV produced by
interpolate_spectra_with_errors.py
(<base_dir>/<method>/<name>_<method>_reconstructed_spectra_with_errors.csv)
is imported as FOUR datasets, all with circuit R0-L0-p(R1,CPE1)-p(R2,CPE2):

  Errors label | weights
  -------------+------------------------------------------------------
  none         | no weights (all 1.0)
  interp       | err_interp Re/-Im columns (interpolation noise only)
  repeated     | err_drift Re/-Im columns (repeated-frequency drift std only)
  both         | err Re/-Im columns (total sqrt(drift^2+interp^2))

Each dataset is fitted at the reference cycle first (cycle 100 by default);
its fitted parameters become the initials for a batch fit of ALL spectra.
Per method the script saves, next to the CSV:
  <name>_<method>_4errors.eisfit.json.gz    project with the 4 datasets
  <name>_<method>_4errors_fit_export.csv     combined fit-parameters export
                                            (column 'Errors' = error mode)

Usage:
    python create_eisyfit_project.py <base_dir> <name>
        [--methods linear,smooth] [--reference-cycle 100] [--fit-timeout 120]
        [--eisyfit-path PATH_TO_eisyFIT]

Arguments:
    base_dir        output base directory of interpolate_spectra_with_errors.py
                    (contains <method>/ subfolders with the CSVs)
    name            base name of the input PEIS file (sanitized the same way as
                    in interpolate_spectra_with_errors.py), e.g.
                    trpeis_at_1,46V_100p_PEIS
    --methods       comma-separated methods to process, subset of
                    "linear,smooth" (default: linear,smooth)
    --reference-cycle  cycle number fitted first for the initial parameters
                    (default: 100)
    --fit-timeout   per-fit timeout in seconds (default: 120)
    --eisyfit-path  path to the eisyFIT source checkout (default: environment
                    variable EISYFIT_PATH, else C:\\Users\\...\\Python\\eisyFIT)

Example:
    python create_eisyfit_project.py "C:\\data\\interpolation" "trpeis_at_1,46V_100p_PEIS"

Requires: the eisyFIT package importable from --eisyfit-path (its own virtual
environment), plus numpy.
"""

import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(
        description='Create eisyFIT projects ready to fit from the reconstructed-spectra '
                    'CSVs of interpolate_spectra_with_errors.py: per method, 4 datasets '
                    '(Errors = none/interp/repeated/both) with weights from the error '
                    'columns, circuit R0-L0-p(R1,CPE1)-p(R2,CPE2), reference-cycle '
                    'initials, batch fit of all spectra.')
    ap.add_argument('base_dir', help='output base directory of interpolate_spectra_with_errors.py')
    ap.add_argument('name', help='base name of the input PEIS file (as sanitized by '
                                   'interpolate_spectra_with_errors.py)')
    ap.add_argument('--methods', default='linear,smooth',
                    help='comma-separated methods, subset of "linear,smooth" (default: linear,smooth)')
    ap.add_argument('--reference-cycle', type=int, default=100,
                    help='cycle fitted first for initial parameters (default: 100)')
    ap.add_argument('--fit-timeout', type=float, default=120.0,
                    help='per-fit timeout in s (default: 120)')
    ap.add_argument('--eisyfit-path', default=None,
                    help='path to the eisyFIT source checkout (default: EISYFIT_PATH env var, '
                         'else C:\\Users\\Herman\\Python\\eisyFIT)')
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    bad = [m for m in methods if m not in ('linear', 'smooth')]
    if bad or not methods:
        ap.error(f'unknown method(s): {bad}; choose from linear, smooth')

    eisyfit_path = args.eisyfit_path or os.environ.get(
        'EISYFIT_PATH', r'C:\Users\Herman\Python\eisyFIT')
    sys.path.insert(0, eisyfit_path)

    import numpy as np

    from eis_services import (
        FitOptions,
        SpectrumFitTarget,
        batch_fit_spectra,
        circuit_parameters,
        fit_cycle_with_timeout,
        import_weights_from_errors,
        load_cycle,
        load_projects_for_file,
    )
    from eis_model import ParameterValue
    from eis_project import export_fit_parameters_for_states, save_project_file

    # error mode -> (Errors label, Re error column, Im error column); None cols = no weights
    ERROR_MODES = [
        ('none', None, None),
        ('interp', 'err_interp Re(Z)/Ohm', 'err_interp -Im(Z)/Ohm'),
        ('repeated', 'err_drift Re(Z)/Ohm', 'err_drift -Im(Z)/Ohm'),
        ('both', 'err Re(Z)/Ohm', 'err -Im(Z)/Ohm'),
    ]

    CIRCUIT = 'R0-L0-p(R1,CPE1)-p(R2,CPE2)'
    REFERENCE_CYCLE = args.reference_cycle
    FIT_TIMEOUT = args.fit_timeout
    BASE_DIR = Path(args.base_dir)
    NAME = args.name

    def build_dataset(csv_path, errors_label, re_col, im_col):
        """Import the CSV as one dataset with the target circuit, metadata and weights."""
        loaded_list = load_projects_for_file(csv_path, 1, 'working', CIRCUIT)
        if not loaded_list:
            raise RuntimeError(f'No datasets loaded from {csv_path}')
        loaded = loaded_list[0]
        state = loaded.state
        state.circuit = CIRCUIT
        default_params = circuit_parameters(CIRCUIT)
        state.default_parameters = default_params

        cycles = sorted(spectrum.cycle for spectrum in loaded.spectra)
        time_by_cycle = (
            loaded.dataframe.groupby('cycle_number')['time/s'].first().to_dict()
            if 'time/s' in loaded.dataframe.columns else {}
        )
        for cycle_number in cycles:
            cycle = load_cycle(loaded.dataframe, cycle_number, state.control)
            if cycle_number in time_by_cycle:
                cycle.time_s = float(time_by_cycle[cycle_number])
            cycle.circuit = CIRCUIT
            cycle.parameters = [
                ParameterValue(p.name, p.unit, p.initial, p.lower, p.upper, None, p.fixed)
                for p in default_params
            ]
            cycle.custom_metadata['Errors'] = errors_label
            if re_col is not None:
                weights, skipped = import_weights_from_errors(
                    loaded.dataframe, cycle_number, cycle.frequency_hz,
                    real_column=re_col, imaginary_column=im_col,
                )
                cycle.set_point_weights(weights)
                if skipped:
                    print(f'  [{errors_label}] cycle {cycle_number}: {skipped} points with '
                          f'non-finite errors got weight 1.0')
            state.cycles[cycle_number] = cycle
        print(f'[{errors_label}] prepared {len(cycles)} cycles, weights='
              f'{re_col or "none (all 1.0)"}')
        return loaded

    def fit_reference_initials(loaded):
        state = loaded.state
        cycle = state.cycles[REFERENCE_CYCLE]
        params = state.parameters_for(REFERENCE_CYCLE)
        result = fit_cycle_with_timeout(cycle, CIRCUIT, params, FIT_TIMEOUT,
                                        FitOptions(method='least_squares'))
        if not result.converged:
            print(f'  warning: cycle {REFERENCE_CYCLE} fit did not converge (rmse={result.rmse:.3g})')
        fitted = np.asarray(result.fitted_parameters, dtype=float)
        initials = [
            ParameterValue(p.name, p.unit, float(v), p.lower, p.upper, None, p.fixed)
            for p, v in zip(params, fitted)
        ]
        print(f'  cycle {REFERENCE_CYCLE} fitted initials: '
              + ', '.join(f'{p.name}={v:.4g}' for p, v in zip(initials, fitted)))
        return initials

    def batch_fit_all(loaded, initials):
        targets = [
            SpectrumFitTarget(loaded=loaded, cycle=c, label=f'cycle {c}')
            for c in sorted(spectrum.cycle for spectrum in loaded.spectra)
        ]
        report = batch_fit_spectra(
            targets, initials,
            use_target_initial_parameters=False,
            initial_circuit=CIRCUIT,
            fit_timeout_seconds=FIT_TIMEOUT,
            fit_options=FitOptions(method='least_squares'),
        )
        applied, failed = 0, []
        for result in report.fits:
            if result.fit is None:
                failed.append(f"cycle {getattr(result, 'label', '?')}: {result.error}")
                continue
            cycle = result.fit.cycle
            cycle.parameters = result.fit.parameters
            cycle.fit_parameters = np.asarray(result.fit.fitted_parameters, dtype=float)
            cycle.fit_frequency_hz = result.fit.fit_frequency_hz
            cycle.fit_impedance = result.fit.fit_impedance
            cycle.fit_at_data_impedance = result.fit.fit_at_data_impedance
            cycle.fit_provenance = dict(result.fit.fit_provenance or {})
            result.loaded.state.cycles[cycle.cycle] = cycle
            applied += 1
        print(f'  batch fit applied={applied} failed={len(failed)} stopped={report.stopped}')
        for f in failed[:5]:
            print(f'    FAILED {f}')
        return applied

    for method in methods:
        data_dir = BASE_DIR / method
        csv_path = data_dir / f'{NAME}_{method}_reconstructed_spectra_with_errors.csv'
        print('=' * 70)
        print(f'METHOD: {method}  ({csv_path})')
        print('=' * 70)
        if not csv_path.exists():
            print(f'  SKIP: {csv_path} not found')
            continue

        datasets = []
        for label, re_col, im_col in ERROR_MODES:
            print(f'\nDataset Errors={label}')
            loaded = build_dataset(str(csv_path), label, re_col, im_col)
            initials = fit_reference_initials(loaded)
            batch_fit_all(loaded, initials)
            datasets.append((f'{csv_path}::working#{label}', loaded.state, loaded.dataframe))

        project_path = data_dir / f'{NAME}_{method}_4errors.eisfit.json.gz'
        export_path = data_dir / f'{NAME}_{method}_4errors_fit_export.csv'
        print(f'\nSaving project: {project_path}')
        save_project_file(datasets[0][1], project_path, datasets=datasets)
        print(f'Exporting fit parameters: {export_path}')
        rows = export_fit_parameters_for_states([d[1] for d in datasets], export_path)
        print(f'Exported {rows} fitted spectra rows for method {method}.')
    print('\nDone.')


if __name__ == '__main__':
    main()
