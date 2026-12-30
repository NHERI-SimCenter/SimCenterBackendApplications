"""
Write uq_results.json from the files the UCSD engine leaves in the run directory.

UCSD_UQ.py calls create_results() when the analysis finishes. For a remote job, where
the analysis is started by the job itself, run this file afterwards:

    python ucsd_results.py <workflow input file> <run directory>

All the methods of this engine are Bayesian calibrations. They differ in the files
they write: see POSTERIOR_FILES.
"""

import json
import sys
from pathlib import Path

# the helper is in ../common, in both the source and the installed directories
sys.path.append(str(Path(__file__).resolve().parent.parent / 'common'))

import uq_results_helper as helper  # noqa: E402

RESULT_TYPE = 'bayesianCalibration'

# the file with the posterior samples, by uqType
POSTERIOR_FILES = {
    'Transitional Markov chain Monte Carlo': 'dakotaTab.out',
    'Metropolis Within Gibbs Sampler': 'posterior_samples_table.out',
}


def create_results(run_dir, workflow_input):
    """
    Write uq_results.json in run_dir.

    Problems are reported in uq_results.json and not raised, so that they cannot stop
    a workflow that would otherwise have completed.
    """
    run_dir = Path(run_dir)

    # results of an earlier run must not be mistaken for the results of this one
    (run_dir / helper.RESULTS_FILE).unlink(missing_ok=True)

    uq_type = workflow_input['UQ'].get('uqType')
    if uq_type not in POSTERIOR_FILES:
        print(f'{helper.RESULTS_FILE} not written: no support yet for {uq_type}')  # noqa: T201
        return

    # the engine reports errors in this file only, it does not return an error code
    error_file = run_dir / 'UCSD_UQ.err'
    if error_file.exists():
        error = error_file.read_text(encoding='utf-8', errors='replace').strip()
        if error:
            helper.write_failure(run_dir, RESULT_TYPE, error)
            return

    variables = {rv['name'] for rv in workflow_input['randomVariables']}
    # the files after the first are not written by all the methods
    file_names = {
        'posteriorSamples': POSTERIOR_FILES[uq_type],
        'priorSamples': 'dakotaTabPrior.out',
        'modelRuns': 'modelRuns.out',
    }
    try:
        tables = {
            table_name: _read_table(run_dir / file_name, variables)
            for table_name, file_name in file_names.items()
            if table_name == 'posteriorSamples' or (run_dir / file_name).exists()
        }
    except (OSError, ValueError) as e:
        message = f'Could not read the UCSD results: {e!r}'
        helper.write_failure(run_dir, RESULT_TYPE, message)
        return

    summary = helper.summarize_columns(tables['posteriorSamples'], 1)
    helper.write_results(run_dir, RESULT_TYPE, summary, tables)


def _read_table(path, variables):
    """Return the table in a file. The parameters come first, then the outputs."""
    names, rows = helper.read_table_file(path)
    num_inputs = sum(
        name in variables or name.endswith('.CovMultiplier') for name in names
    )
    return helper.make_table(['Run #', *names], rows, num_inputs)


if __name__ == '__main__':
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit('usage: ucsd_results.py <workflow input file> <run directory>')
    with Path(sys.argv[1]).open(encoding='utf-8') as f:
        create_results(sys.argv[2], json.load(f))
