"""
Write uq_results.json from the files SimCenterUQ leaves in the run directory.

SimCenterUQ.py calls create_results() when the analysis finishes. For a remote job,
where the analysis is started by the job itself, run this file afterwards:

    python simcenteruq_results.py <workflow input file> <run directory>

There is one _read function for each type of analysis. It returns the summary, the
tables, and anything to be added to the status. To support another type, write its
function and add it to ANALYSES.
"""

import csv
import json
import math
import sys
from pathlib import Path

# the helper is in ../common, in both the source and the installed directories
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'common'))

import uq_results_helper as helper  # noqa: E402


def create_results(run_dir, workflow_input, *, run_success=True):
    """
    Write uq_results.json in run_dir.

    Problems are reported in uq_results.json and not raised, so that they cannot stop
    a workflow that would otherwise have completed.
    """
    run_dir = Path(run_dir)

    # results of an earlier run, or of the Dakota run that PLoM makes to obtain its
    # data, must not be mistaken for the results of this one
    (run_dir / helper.RESULTS_FILE).unlink(missing_ok=True)

    uq_type = workflow_input['UQ'].get('uqType')
    if uq_type not in ANALYSES:
        print(f'{helper.RESULTS_FILE} not written: no support yet for {uq_type}')  # noqa: T201
        return
    result_type, read_results = ANALYSES[uq_type]

    if not run_success:
        error = _read_error(run_dir) or 'SimCenterUQ failed, see logFileSimUQ.txt'
        helper.write_failure(run_dir, result_type, error)
        return

    try:
        summary, tables, status = read_results(run_dir, workflow_input)
    except (OSError, ValueError, KeyError, IndexError) as e:
        message = f'Could not read the SimCenterUQ results: {e!r}'
        error = _read_error(run_dir)
        helper.write_failure(run_dir, result_type, f'{message}\n{error}'.strip())
        return

    helper.write_results(run_dir, result_type, summary, tables, **status)


def _read_forward(run_dir, workflow_input):
    """Forward propagation: the statistics of each output."""
    names, rows = helper.read_table_file(run_dir / 'dakotaTab.out')
    variables = {rv['name'] for rv in workflow_input['randomVariables']}
    num_inputs = sum(1 for name in names if name in variables)
    table = helper.make_table(['Run #', *names], rows, num_inputs)
    tables = {'modelRuns': table}

    method = workflow_input['UQ']['samplingMethodData']['method']
    if method != 'Multi-fidelity Monte Carlo':
        return helper.summarize_columns(table, 1 + num_inputs), tables, {}

    # the method combines the models, and estimates only these two statistics
    estimates = _read_json(run_dir / 'dakota.out')['QoI']
    summary = [
        {
            'name': name,
            'mean': mean,
            'stdDev': std_dev,
            'skewness': None,
            'kurtosis': None,
        }
        for name, mean, std_dev in zip(
            estimates['qoiNames'],
            estimates['mean'],
            estimates['standardDeviation'],
        )
    ]
    return summary, tables, {}


def _read_sensitivity(run_dir, workflow_input):  # noqa: ARG001
    """Sensitivity analysis: the Sobol indices of each output."""
    # dakota.out has sections, each with a title that starts with *
    sections = {}
    title = ''
    for line in (run_dir / 'dakota.out').read_text(encoding='utf-8').splitlines():
        if line.startswith('* '):
            title = 'indices' if line.startswith('* Sm(') else line[2:]
            sections[title] = []
        else:
            sections[title].append(line.strip())

    # an input is a random variable, or a group of them: name1,name2
    inputs = sections['input names']
    summary = []
    for name, line in zip(sections['output names'], sections['indices']):
        values = [float(v) for v in line.split()]
        summary.append(
            {
                'name': name,
                'firstOrder': dict(zip(inputs, values[: len(inputs)])),
                'total': dict(zip(inputs, values[len(inputs) :])),
            }
        )

    if sections['data generation'][0] == 'Import Data Files':
        return summary, {}, {}  # the user has the data, no model was run

    names, rows = helper.read_table_file(run_dir / 'dakotaTab.out')
    num_inputs = len(names) - int(sections['number of outputs'][0])
    table = helper.make_table(['Run #', *names], rows, num_inputs)
    return summary, {'modelRuns': table}, {}


def _read_surrogate(run_dir, workflow_input):  # noqa: ARG001
    """Surrogate: how well it fits each output, and its parameters."""
    results = _read_json(run_dir / 'dakota.out')
    inputs = results['xlabels']
    outputs = results['ylabels']

    summary = []
    for name in outputs:
        nugget = results['valNugget'].get(name)
        if results['doMultiFidelity']:  # low and high fidelity
            nugget = [results['valNugget1'][name], results['valNugget2'][name]]
        summary.append(
            {
                'name': name,
                'NRMSE': _to_number(results['valNRMSE'][name]),
                'R2': _to_number(results['valR2'][name]),
                'corrCoeff': _to_number(results['valCorrCoeff'][name]),
                'nugget': nugget,
                'modelParameters': results['modelInfo'].get(name),
            }
        )

    columns = [results['xExact'][name] for name in inputs]
    columns += [results['yExact'][name] for name in outputs]
    tables = {'modelRuns': _make_table(inputs, outputs, columns)}

    # this file repeats the model runs before the predictions
    names, rows = helper.read_table_file(run_dir / 'surrogateTab.out')
    first = len(inputs) + len(outputs)
    tables['surrogatePredictions'] = helper.make_table(
        ['Run #', *names[first:]], [row[:1] + row[1 + first :] for row in rows], 0
    )

    return summary, tables, {'terminationCode': results['terminationCode']}


def _read_plom(run_dir, workflow_input):  # noqa: ARG001
    """PLoM: the results of its two steps, PCA and KDE."""
    results = _read_json(run_dir / 'dakota.out')
    fields = ('pcaComp', 'pcaError', 'pcaEigen', 'kdeComp', 'kdeEigen')
    summary = {field: results[field] for field in fields}

    inputs, input_columns = _read_csv(run_dir / 'inputTab.out')
    outputs, output_columns = _read_csv(run_dir / 'outputTab.out')
    columns = input_columns + output_columns
    if results['logTransform']:  # these two files then hold logarithms
        columns = [[math.exp(v) for v in column] for column in columns]
    tables = {'modelRuns': _make_table(inputs, outputs, columns)}

    columns = [*results['xPredict'].values(), *results['yPredict'].values()]
    if columns:
        tables['generatedSamples'] = _make_table(inputs, outputs, columns)

    return summary, tables, {}


# uqType in the input file: resultType in uq_results.json, function that reads it
ANALYSES = {
    'Forward Propagation': ('forward', _read_forward),
    'Sensitivity Analysis': ('sensitivity', _read_sensitivity),
    'Train GP Surrogate Model': ('surrogate', _read_surrogate),
    'PLoM Model': ('plom', _read_plom),
}


def _make_table(inputs, outputs, columns):
    """Return a table from its columns, numbering the runs from 1."""
    rows = [[i + 1, *values] for i, values in enumerate(zip(*columns))]
    return helper.make_table(['Run #', *inputs, *outputs], rows, len(inputs))


def _read_csv(path):
    """Return the names and the columns of a csv file."""
    with path.open(encoding='utf-8', newline='') as f:
        rows = [row for row in csv.reader(f) if row]
    # when PLoM runs the model, the first name starts with the % of a Dakota file
    names = [name.strip().lstrip('%') for name in rows[0]] if rows else []
    columns = [[helper.to_value(v) for v in column] for column in zip(*rows[1:])]
    return names, columns


def _read_json(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def _to_number(value):
    """Return value, or None for the text 'null' that surrogateBuild.py writes."""
    return value if helper.is_valid_number(value) else None


def _read_error(run_dir):
    """Return the text of dakota.err, which SimCenterUQ also uses."""
    path = run_dir / 'dakota.err'
    if not path.exists():
        return ''
    return path.read_text(encoding='utf-8', errors='replace').strip()


if __name__ == '__main__':
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit(
            'usage: simcenteruq_results.py <workflow input file> <run directory>'
        )
    create_results(sys.argv[2], _read_json(Path(sys.argv[1])))
