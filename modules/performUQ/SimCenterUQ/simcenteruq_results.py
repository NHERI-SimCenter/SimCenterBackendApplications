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

# data of the user with more values than this is not copied to uq_results.json
MAX_IMPORTED_VALUES = 10_000_000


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
        # SimCenterUQ also uses dakota.err
        error = helper.read_messages(run_dir)
        error = helper.add_model_error(
            run_dir, error or 'SimCenterUQ failed, see logFileSimUQ.txt'
        )
        helper.write_failure(run_dir, result_type, error)
        return

    try:
        summary, tables, status = read_results(run_dir, workflow_input)
    except (OSError, ValueError, KeyError, IndexError) as e:
        message = f'Could not read the SimCenterUQ results: {e!r}'
        error = helper.add_model_error(run_dir, helper.read_messages(run_dir))
        helper.write_failure(run_dir, result_type, f'{message}\n{error}'.strip())
        return

    warnings = helper.read_messages(run_dir)
    if warnings:
        message = f'{status.get("message", "")}\n{warnings}'.strip()
        status = {**status, 'message': message}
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
        failed = sum(1 for row in rows if any(_is_nan(v) for v in row))
        status = {}
        if failed:
            status['message'] = (
                f'{failed} of {len(rows)} runs gave NaN and are left out of the '
                'statistics'
            )
        return helper.summarize_columns(table, 1 + num_inputs), tables, status

    summary, models, status = _read_multi_fidelity(run_dir)
    tables['models'] = models
    return summary, tables, status


def _read_multi_fidelity(run_dir):
    """
    Multi-fidelity Monte Carlo: it combines the models to estimate only the mean
    and the standard deviation of the first one, the high-fidelity model.
    """  # noqa: D205
    results = _read_json(run_dir / 'dakota.out')
    estimates = results['QoI']
    names = estimates['qoiNames']
    models = results['Info']['models']
    high, low = models['model1'], models['model2']

    summary = []
    negative_variance = []
    large_variability = []
    for i, name in enumerate(names):
        std_dev = estimates['standardDeviation'][i]
        if not std_dev:  # 0 or null, the estimate of the variance was negative
            std_dev = math.sqrt(high['modelVar'][i])
            negative_variance.append(name)
        if abs(low['mean_diff'][i]) > 0.3 * math.sqrt(low['modelVar'][i]):
            large_variability.append(name)
        summary.append(
            {
                'name': name,
                'mean': estimates['mean'][i],
                'stdDev': std_dev,
                'skewness': None,
                'kurtosis': None,
                'speedUp_mean': estimates['speedUp'][i],
                'speedUp_variance': estimates['speedUp'][i + len(names)],
            }
        )

    messages = []
    if results['Log_transform']:
        messages.append('The mean and stdDev are of the logarithm of the outputs.')
    if negative_variance:
        messages.append(
            'Warning: the estimate of the variance was negative, the stdDev shown is '
            f'that of the high-fidelity runs: {", ".join(negative_variance)}.'
        )
    if large_variability:
        messages.append(
            'Warning: may not be accurate, as the model variability is very large: '
            f'{", ".join(large_variability)}.'
        )

    rows = []
    for i in range(1, len(models) + 1):
        model = models[f'model{i}']
        num_runs = model['nPilot'] + model['nAdd']
        rows.append([i, num_runs, model['cost_sec_per_sim']])
    table = helper.make_table(
        ['Model', 'Number of runs', 'Seconds per run'], rows, 0
    )

    status = {'elapsedTime': results['AnalysisTime_sec']}
    if messages:
        status['message'] = '\n'.join(messages)
    return summary, table, status


def _read_sensitivity(run_dir, workflow_input):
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

    status = {'elapsedTime': float(sections['elapsed time:'][0].split()[0])}
    if sections['PCA'][0] == 'yes':
        status['pca'] = {
            'numComponents': int(sections['number of PCA components'][0]),
            'varianceRatio': float(
                sections['proportion of variance explained by PCA'][0]
            ),
        }

    if sections['data generation'][0] == 'Import Data Files':
        num_outputs = int(sections['number of outputs'][0])
        # the aggregated ones, if any, are first
        outputs = sections['output names'][-num_outputs:]
        return summary, _read_imported_data(workflow_input, outputs), status

    names, rows = helper.read_table_file(run_dir / 'dakotaTab.out')
    num_inputs = len(names) - int(sections['number of outputs'][0])
    table = helper.make_table(['Run #', *names], rows, num_inputs)
    return summary, {'modelRuns': table}, status


def _read_imported_data(workflow_input, outputs):
    """
    Return the tables if the user gave the data, and no model was run.

    There is no table if a file is binary, or if there are too many values.
    """
    method_data = workflow_input['UQ']['samplingMethodData']
    if 'bin' in (method_data['inpFiletype'], method_data['outFiletype']):
        return {}

    inputs = [rv['name'] for rv in workflow_input['randomVariables']]
    input_rows = _read_data_file(method_data['inpFile'])
    output_rows = _read_data_file(method_data['outFile'])
    if len(input_rows) * (len(inputs) + len(outputs)) > MAX_IMPORTED_VALUES:
        return {}

    rows = [[i + 1, *x, *y] for i, (x, y) in enumerate(zip(input_rows, output_rows))]
    table = helper.make_table(['Run #', *inputs, *outputs], rows, len(inputs))
    return {'modelRuns': table}


def _read_surrogate(run_dir, workflow_input):  # noqa: ARG001
    """Surrogate: how well it fits each output, and its parameters."""
    results = _read_json(run_dir / 'dakota.out')
    inputs = results['xlabels']
    outputs = results['ylabels']

    summary = []
    for name, varying_nugget in zip(outputs, results['doStochastic']):
        nugget = results['valNugget'].get(name)
        if results['doMultiFidelity']:  # low and high fidelity
            nugget = [results['valNugget1'][name], results['valNugget2'][name]]
        summary.append(
            {
                'name': name,
                'NRMSE': _to_number(results['valNRMSE'][name]),
                'R2': _to_number(results['valR2'][name]),
                'corrCoeff': _to_number(results['valCorrCoeff'][name]),
                'IQratio': _to_number(results['valIQratio'][name]),
                'normalityPValue': _to_number(results['valPval'][name]),
                'nugget': nugget,
                'heteroscedastic': varying_nugget,
                'modelParameters': results['modelInfo'].get(name),
            }
        )

    columns = [results['xExact'][name] for name in inputs]
    columns += [results['yExact'][name] for name in outputs]
    tables = {'modelRuns': _make_table(inputs, outputs, columns)}

    # this file repeats the model runs before the predictions
    names, rows = helper.read_table_file(run_dir / 'surrogateTab.out')
    first = len(inputs) + len(outputs)
    headings = ['Run #', *names[first:]]
    rows = [row[:1] + row[1 + first :] for row in rows]

    # the 50% prediction interval, which is not in that file
    for key, ending in (('yPredict_PI_lb', 'q25'), ('yPredict_PI_ub', 'q75')):
        headings += [f'{name}.{ending}_w_mnoise' for name in outputs]
        columns = [results[key][name] for name in outputs]
        rows = [[*row, *values] for row, values in zip(rows, zip(*columns))]
    tables['surrogatePredictions'] = helper.make_table(headings, rows, 0)

    high_fidelity = results['highFidelityInfo']
    status = {
        'terminationCode': results['terminationCode'],
        'trainingSamples': high_fidelity['valSamp'],
        'modelSimulations': high_fidelity['valSim'],
        'targetNRMSE': high_fidelity['thrNRMSE'],
        'logTransform': results['doLogtransform'],
        'elapsedTime': results['valTime'],
    }
    if results['doMultiFidelity']:
        low_fidelity = results['lowFidelityInfo']
        status['trainingSamplesLF'] = low_fidelity['valSamp']
        status['modelSimulationsLF'] = low_fidelity['valSim']

    return summary, tables, status


def _read_plom(run_dir, workflow_input):  # noqa: ARG001
    """PLoM: the results of its two steps, PCA and KDE."""
    results = _read_json(run_dir / 'dakota.out')
    summary = {
        'PCA_components': results['pcaComp'],
        'KDE_components': results['kdeComp'],
    }

    inputs, input_columns = _read_csv(run_dir / 'inputTab.out')
    outputs, output_columns = _read_csv(run_dir / 'outputTab.out')
    columns = input_columns + output_columns
    if results['logTransform']:  # these two files then hold logarithms
        columns = [[math.exp(v) for v in column] for column in columns]
    tables = {'modelRuns': _make_table(inputs, outputs, columns)}

    columns = [*results['xPredict'].values(), *results['yPredict'].values()]
    if columns:
        tables['generatedSamples'] = _make_table(inputs, outputs, columns)

    # how the number of components was chosen, one row for each possible component.
    # The first PCA error is that without any, and eigenvalues not used are left out
    errors = results['pcaError'][1:]
    eigenvalues = results['pcaEigen'] + [None] * len(errors)
    rows = [[i + 1, *values] for i, values in enumerate(zip(eigenvalues, errors))]
    tables['principalComponents'] = helper.make_table(
        ['Component', 'Eigenvalue', 'PCA error'], rows, 0
    )
    if results['kdeEigen']:
        rows = [[i + 1, value] for i, value in enumerate(results['kdeEigen'])]
        tables['diffusionMaps'] = helper.make_table(
            ['Component', 'Eigenvalue'], rows, 0
        )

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


def _read_data_file(path):
    """Return the rows of a file of numbers separated by commas, spaces or tabs."""
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    rows = [
        line.replace(',', ' ').split() for line in lines if not line.startswith('%')
    ]
    return [[helper.to_value(v) for v in row] for row in rows if row]


def _read_json(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def _is_nan(value):
    return isinstance(value, float) and math.isnan(value)


def _to_number(value):
    """Return value, or None for the text 'null' that surrogateBuild.py writes."""
    return value if helper.is_valid_number(value) else None


if __name__ == '__main__':
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit(
            'usage: simcenteruq_results.py <workflow input file> <run directory>'
        )
    create_results(sys.argv[2], _read_json(Path(sys.argv[1])))
