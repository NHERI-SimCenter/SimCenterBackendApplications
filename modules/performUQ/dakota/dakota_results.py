"""
Write uq_results.json from the files Dakota leaves in the run directory.

DakotaUQ.py calls create_results() when Dakota finishes. For a remote job, where
Dakota is started by the job itself, run this file afterwards:

    python dakota_results.py <workflow input file> <run directory>

There is one _read function for each type of analysis. It returns the summary and
the tables. To support another type, write its function and add it to ANALYSES.
"""

import json
import math
import re
import sys
from pathlib import Path

# the helper is in ../common, in both the source and the installed directories
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'common'))

import uq_results_helper as helper  # noqa: E402

# the table that dakotaTab.out is, for each forward propagation method
FORWARD_TABLES = {
    'Monte Carlo': 'modelRuns',
    'LHS': 'modelRuns',
    'Gaussian Process Regression': 'surrogatePredictions',
    'Polynomial Chaos Expansion': 'surrogatePredictions',
}


def check_input(workflow_input):
    """Return what is wrong with the input, '' if nothing: Dakota itself would not say."""
    uq_data = workflow_input['UQ']
    method_data = uq_data.get('samplingMethodData', {})
    if (
        uq_data.get('uqType') != 'Sensitivity Analysis'
        or method_data.get('method') != 'Polynomial Chaos Expansion'
    ):
        return ''

    n = len(workflow_input['randomVariables'])
    matrix = workflow_input.get('correlationMatrix', [])
    if any(value != 0 for i, value in enumerate(matrix) if i % (n + 1) != 0):
        return (
            'Polynomial Chaos Expansion cannot be used for the sensitivity of '
            'correlated random variables.'
        )

    num_variables = sum(
        rv['distribution'].lower() != 'constant'
        for rv in workflow_input['randomVariables']
    )
    order = method_data['polynomialOrder']
    num_terms = math.comb(num_variables + order, order)
    if order < 1 or method_data['samples'] <= num_terms:
        return (
            f'A polynomial of order {order} in {num_variables} random variables has '
            f'{num_terms} terms: the order must be at least 1 and there must be more '
            'samples than terms, preferably twice as many.'
        )
    return ''


def write_input_error(run_dir, workflow_input, message):
    """Write uq_results.json for an analysis that is not run."""
    result_type = ANALYSES[workflow_input['UQ']['uqType']][0]
    helper.write_failure(Path(run_dir), result_type, message)


def create_results(run_dir, workflow_input, *, run_success=True, screen_output=''):
    """
    Write uq_results.json in run_dir.

    Problems are reported in uq_results.json and not raised, so that they cannot stop
    a workflow that would otherwise have completed. screen_output is what a failed
    Dakota wrote to the screen: the reason is not always in dakota.err.
    """
    run_dir = Path(run_dir)

    # results of an earlier run must not be mistaken for the results of this one
    (run_dir / helper.RESULTS_FILE).unlink(missing_ok=True)

    uq_data = workflow_input['UQ']
    uq_type = uq_data.get('uqType')
    if uq_type not in ANALYSES:
        print(f'{helper.RESULTS_FILE} not written: no support yet for {uq_type}')  # noqa: T201
        return
    result_type, read_results = ANALYSES[uq_type]

    if not run_success:
        error = helper.read_messages(run_dir) or screen_output.strip()
        error = helper.add_model_error(run_dir, error or 'Dakota failed')
        helper.write_failure(run_dir, result_type, error)
        return

    try:
        summary, tables = read_results(run_dir, uq_data)
    except (OSError, ValueError, KeyError) as e:
        message = f'Could not read the Dakota results: {e!r}'
        error = helper.add_model_error(run_dir, helper.read_messages(run_dir))
        helper.write_failure(run_dir, result_type, f'{message}\n{error}'.strip())
        return

    # Dakota can write warnings and still complete
    warnings = helper.read_messages(run_dir)
    status = {'message': warnings} if warnings else {}
    helper.write_results(run_dir, result_type, summary, tables, **status)


def _read_forward(run_dir, uq_data):
    """Forward propagation: the statistics of each output."""
    table_name = FORWARD_TABLES[uq_data['samplingMethodData']['method']]
    table = _read_samples(run_dir, 'dakotaTab.out')
    summary = helper.summarize_columns(table, 1 + table['nrv'])
    return summary, {table_name: table}


def _read_sensitivity(run_dir, uq_data):  # noqa: ARG001
    """Sensitivity analysis: the Sobol indices of each output."""
    lines = _read_lines(run_dir / 'dakota.out')
    table = _read_samples(run_dir, 'dakotaTab.out')
    headings = table['headings']
    inputs = headings[1 : 1 + table['nrv']]
    ending = " Sobol' indices:"

    summary = []
    for i, line in enumerate(lines):
        if not line.endswith(ending):
            continue
        name = line[: -len(ending)].strip()
        # no value for an index Dakota does not give
        first_order = dict.fromkeys(inputs)
        total = dict.fromkeys(inputs)
        # an output that is the same in all runs has no indices: those Dakota gives are noise
        column = table['data'][headings.index(name) :: table['numCol']]
        rows = lines[i + 2 :] if len(set(column)) > 1 else []
        # after a line of headings, one line for each input: main total name,
        # or main name if the method does not give the total ones
        for row in rows:
            words = row.split()
            if row.endswith(ending) or len(words) not in (2, 3):
                break
            first_order[words[-1]] = float(words[0])
            if len(words) == 3:  # noqa: PLR2004
                total[words[-1]] = float(words[1])
        summary.append({'name': name, 'firstOrder': first_order, 'total': total})

    if not summary:
        msg = 'dakota.out has no Sobol indices'
        raise ValueError(msg)
    return summary, {'modelRuns': table}


def _read_reliability(run_dir, uq_data):  # noqa: ARG001
    """Reliability analysis: the probability of exceeding each response level."""
    lines = _read_lines(run_dir / 'dakota.out')
    start = 'Complementary Cumulative Distribution Function (CCDF) for '

    summary = []
    for i, line in enumerate(lines):
        if not line.startswith(start):
            continue
        levels = []
        # after two lines of headings, one line for each level
        for row in lines[i + 3 :]:
            # columns are 19 wide, and are blank if the method does not give them
            columns = [row[j : j + 19].strip() for j in (0, 19, 38, 57)]
            try:
                levels.append([float(c) if c else None for c in columns])
            except ValueError:
                break
            if not any(columns):
                levels.pop()
                break
        summary.append(
            {
                'name': line[len(start) :].strip().rstrip(':'),
                'responseLevel': [level[0] for level in levels],
                'probability': [level[1] for level in levels],
                # global reliability only gives the general index, in the last column
                'reliabilityIndex': [
                    level[2] if level[2] is not None else level[3]
                    for level in levels
                ],
            }
        )

    if not summary:
        msg = 'dakota.out has no response levels'
        raise ValueError(msg)
    return summary, {'modelRuns': _read_model_runs(run_dir)}


def _read_calibration(run_dir, uq_data):  # noqa: ARG001
    """Parameter estimation and optimization: the best value of each parameter."""
    lines = _read_lines(run_dir / 'dakota.out')
    starts = [
        i for i, line in enumerate(lines) if line.startswith('<<<<< Best parameters')
    ]
    if not starts:
        msg = 'dakota.out has no best parameters'
        raise ValueError(msg)

    summary = []
    for row in lines[starts[-1] + 1 :]:
        words = row.split()
        if len(words) != 2:  # noqa: PLR2004
            break
        summary.append({'name': words[1], 'best_value': float(words[0])})

    return summary, {'modelRuns': _read_model_runs(run_dir)}


def _read_bayesian(run_dir, uq_data):  # noqa: ARG001
    """Bayesian calibration: the statistics of the posterior samples."""
    posterior = _read_samples(run_dir, 'dakota_mcmc_tabular.dat')
    tables = {
        'posteriorSamples': posterior,
        'modelRuns': _read_model_runs(run_dir),
    }
    return helper.summarize_columns(posterior, 1), tables


# uqType in the input file: resultType in uq_results.json, function that reads it
ANALYSES = {
    'Forward Propagation': ('forward', _read_forward),
    'Sensitivity Analysis': ('sensitivity', _read_sensitivity),
    'Reliability Analysis': ('reliability', _read_reliability),
    'Parameters Estimation': ('calibration', _read_calibration),
    'Optimization': ('optimization', _read_calibration),
    'Inverse Problem': ('bayesianCalibration', _read_bayesian),
}


def _read_samples(run_dir, file_name):
    """Return the table of a Dakota tabular file, whose last columns are outputs."""
    names, rows = helper.read_table_file(run_dir / file_name)
    outputs = _read_output_names(run_dir / 'dakota.in')
    num_inputs = len(names) - len(outputs)
    # when calibrating a field, Dakota adds the number of the experiment to the name
    if any(
        name not in (output, f'{output}_1')
        for name, output in zip(names[num_inputs:], outputs)
    ):
        msg = f'{file_name} does not end with the outputs {outputs}'
        raise ValueError(msg)

    headings = ['Run #', *names[:num_inputs], *outputs]
    return helper.make_table(headings, rows, num_inputs)


def _read_model_runs(run_dir):
    """
    Return the table of all the model runs, from dakota.out.

    dakotaTab.out is not used as it leaves out the runs made for the gradients, holds
    residuals instead of outputs when calibrating, and does not always exist.
    """
    parameters = {}  # by evaluation number, a list of [value, name]
    responses = {}
    duplicates = set()  # evaluations for which Dakota reused an earlier run

    values = None  # the list being read, if any
    number = 0
    for line in _read_lines(run_dir / 'dakota.out'):
        match = re.match(
            r'(Parameters|Active response data) for evaluation (\d+):', line
        )
        if match:
            number = int(match[2])
            results = parameters if match[1] == 'Parameters' else responses
            values = results.setdefault(number, [])
        elif line.startswith('Duplication detected'):
            duplicates.add(number)
        elif line.startswith('Active set vector'):
            pass
        elif values is not None:
            words = line.split(maxsplit=1)
            if len(words) == 2:  # noqa: PLR2004
                values.append(words)
            else:
                values = None

    outputs = _read_output_names(run_dir / 'dakota.in')
    inputs = []
    rows = []
    for number in sorted(parameters):
        if number in duplicates or number not in responses:
            continue
        inputs = inputs or [name for _, name in parameters[number]]
        row = [helper.to_value(v) for v, _ in parameters[number] + responses[number]]
        rows.append([number, *row])
    if not rows:
        msg = 'dakota.out has no model runs'
        raise ValueError(msg)

    return helper.make_table(['Run #', *inputs, *outputs], rows, len(inputs))


def _read_output_names(path):
    """
    Return the names of the outputs, in order, from the Dakota input file.

    A field output has a name for each of its values: stress_1, stress_2, ...
    """
    text = path.read_text(encoding='utf-8')
    # 'descriptors' is also used for the inputs, the outputs are the last ones
    matches = re.findall(r"descriptors\s*=\s*((?:'[^']*'\s*)+)", text)
    if not matches:
        msg = f'{path.name} has no response_descriptors'
        raise ValueError(msg)
    names = re.findall(r"'([^']*)'", matches[-1])

    # Dakota requires the fields to be after the scalars
    match = re.search(r'^\s*lengths\s*=\s*([\d ]+)', text, re.MULTILINE)
    lengths = [int(n) for n in match[1].split()] if match else []
    num_scalars = len(names) - len(lengths)
    outputs = names[:num_scalars]
    for name, length in zip(names[num_scalars:], lengths):
        outputs.extend(f'{name}_{i + 1}' for i in range(length))
    return outputs


def _read_lines(path):
    return path.read_text(encoding='utf-8', errors='replace').splitlines()


if __name__ == '__main__':
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit('usage: dakota_results.py <workflow input file> <run directory>')
    with Path(sys.argv[1]).open(encoding='utf-8') as f:
        create_results(sys.argv[2], json.load(f))
