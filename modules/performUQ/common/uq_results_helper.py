"""
Functions shared by the UQ engines to write uq_results.json.

uq_results.json holds what the desktop applications save under "uqResults":

    resultType  the type of analysis, e.g. "forward"
    status      "completed" or "failed", and the reason if it failed
    summary     the answers, one entry per quantity of interest
    data        the tables, by name, e.g. "modelRuns"

Nothing here depends on the engine. Only the standard library is used.
"""

import json
import math
import re
from pathlib import Path

RESULTS_FILE = 'uq_results.json'

# what OpenSees writes when it starts, it says nothing about the model
OPENSEES_BANNER = (
    'OpenSees -- Open System',
    'Pacific Earthquake Engineering Research Center',
    'Version ',
    '(c) Copyright',
    'All Rights Reserved',
    '(Copyright and Disclaimer',
)


def is_valid_number(value):
    """Return True if value is a number, and not NaN or infinite."""
    return isinstance(value, (int, float)) and math.isfinite(value)


def calculate_statistics(name, values):
    """
    Return the summary entry (mean, stdDev, skewness, kurtosis) of one column.

    Values that are not valid numbers (failed runs) are ignored. The formulas are
    those of the desktop applications (ResultsDataChart::getStatistics): stdDev
    divides by n-1, skewness and kurtosis are corrected for bias if n > 3, and the
    kurtosis of a normal distribution is 3. A statistic that is not defined, e.g.
    the skewness of a constant, is None (null in the file).
    """
    x = [v for v in values if is_valid_number(v)]
    n = len(x)
    stats = {
        'name': name,
        'mean': None,
        'stdDev': None,
        'skewness': None,
        'kurtosis': None,
    }
    if n == 0:
        return stats

    mean = sum(x) / n
    sum2 = sum((v - mean) ** 2 for v in x)
    sum3 = sum((v - mean) ** 3 for v in x)
    sum4 = sum((v - mean) ** 4 for v in x)

    stats['mean'] = mean
    stats['stdDev'] = math.sqrt(sum2 / (n - 1)) if n > 1 else 0.0

    variance = sum2 / n
    if variance > 0:
        skewness = sum3 / (n * variance**1.5)
        kurtosis = sum4 / (n * variance**2)
        if n > 3:  # noqa: PLR2004
            skewness *= math.sqrt(n * (n - 1)) / (n - 2)
            kurtosis = (n - 1) / ((n - 2) * (n - 3)) * (
                (n + 1) * kurtosis - 3 * (n - 1)
            ) + 3
        stats['skewness'] = skewness
        stats['kurtosis'] = kurtosis

    return stats


def summarize_columns(table, first_column):
    """Return the summary entries of the columns of a table from first_column on."""
    num_columns = table['numCol']
    return [
        calculate_statistics(table['headings'][i], table['data'][i::num_columns])
        for i in range(first_column, num_columns)
    ]


def read_table_file(path):
    """
    Read a table that an engine wrote as text, one run on each line.

    Returns the names of the columns, and the rows. A row is the run number followed
    by a value for each name. The first line of the file is the heading, in which the
    run number is called eval_id, idx or just %. The interface column is left out.
    """
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    file_name = Path(path).name
    if not lines:
        msg = f'{file_name} is empty'
        raise ValueError(msg)

    headings = lines[0].split()
    first = 2 if headings[1:2] == ['interface'] else 1

    rows = []
    for line in lines[1:]:
        words = line.split()
        if not words:
            continue
        if len(words) != len(headings):
            msg = f'{file_name}: run {words[0]} is incomplete'
            raise ValueError(msg)
        rows.append([int(float(words[0]))] + [to_value(w) for w in words[first:]])
    if not rows:
        msg = f'{file_name} has no runs'
        raise ValueError(msg)

    return headings[first:], rows


def to_value(word):
    """Return word as an int or a float, or unchanged if it is not a number."""
    for number_type in (int, float):
        try:
            return number_type(word)
        except ValueError:
            pass
    return None if word == '-' else word


def append_runs(path, names, inputs, outputs):
    """
    Add model runs to a file that read_table_file can read.

    inputs and outputs have a row for each run, names is for the columns of both.
    """
    path = Path(path)
    first = 1
    if path.exists():
        with path.open(encoding='utf-8') as f:
            first = sum(1 for _ in f)  # the heading is counted as the first is run 1
    with path.open('a', encoding='utf-8') as f:
        if first == 1 and f.tell() == 0:
            f.write('\t'.join(['eval_id', *names]) + '\n')
        for i, (x, y) in enumerate(zip(inputs, outputs)):
            f.write('\t'.join(str(v) for v in [first + i, *x, *y]) + '\n')


def make_table(headings, rows, num_inputs):
    """
    Return a table in the layout the desktop applications use.

    The first column is the run number, the next num_inputs columns are the inputs
    and the remaining columns are the outputs. The values are stored row by row.
    """
    data = []
    for row in rows:
        if len(row) != len(headings):
            msg = f'row {row[:1]} has {len(row)} values, expected {len(headings)}'
            raise ValueError(msg)
        data.extend(_to_json_value(v) for v in row)

    return {
        'headings': headings,
        'numRow': len(rows),
        'numCol': len(headings),
        'nrv': num_inputs,
        'data': data,
    }


def read_messages(run_dir, file_name='dakota.err'):
    """
    Return the errors and warnings an engine wrote to a file, '' if there are none.

    A line that is repeated, e.g. a warning in each iteration, is given only once.
    """
    path = Path(run_dir) / file_name
    if not path.exists():
        return ''
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    return '\n'.join(dict.fromkeys(line.rstrip() for line in lines if line.strip()))


def add_model_error(run_dir, message, max_lines=15):
    """
    Return message with what the model wrote, if message names a run that failed.

    The run is named by its directory, e.g. workdir.4. The model writes to
    workflow.err there; the last lines are used as they are where a script stopped.
    """
    match = re.search(r'workdir\.\d+', message)
    if match is None:
        return message
    path = Path(run_dir) / match.group() / 'workflow.err'
    if not path.exists():
        return message

    lines = [
        line.rstrip()
        for line in path.read_text(encoding='utf-8', errors='replace').splitlines()
        if line.strip() and not line.strip().startswith(OPENSEES_BANNER)
    ]
    if not lines:
        return message
    text = '\n'.join(lines[-max_lines:])
    return f'{message}\nThe model in {match.group()} wrote:\n{text}'


def write_results(run_dir, result_type, summary, tables, **status):
    """
    Write uq_results.json for an analysis that completed.

    Any other arguments are added to the status, e.g. terminationCode='count', or
    message='...' for a warning the user should see with the results.

    If every model run failed there are no results: the analysis failed too.
    """
    runs = tables.get('modelRuns')
    if runs and _all_runs_failed(runs):
        message = f'All {runs["numRow"]} runs gave NaN, e.g. workdir.1'
        write_failure(run_dir, result_type, add_model_error(run_dir, message))
        return

    results = {
        'resultType': result_type,
        'status': {'state': 'completed', **status},
        'summary': _to_json_value(summary),
        'data': tables,
    }
    _write_file(run_dir, results)


def write_failure(run_dir, result_type, message):
    """Write uq_results.json for an analysis that failed, giving the reason."""
    results = {
        'resultType': result_type,
        'status': {'state': 'failed', 'message': message},
        'summary': [],
        'data': {},
    }
    _write_file(run_dir, results)


def _all_runs_failed(table):
    """Return True if no run in the table has a value for any output."""
    n = table['numCol']
    first = 1 + table['nrv']
    return first < n and all(
        value is None for i in range(first, n) for value in table['data'][i::n]
    )


def _to_json_value(item):
    """Return item with None for NaN and infinity, which JSON does not have."""
    if isinstance(item, dict):
        return {key: _to_json_value(value) for key, value in item.items()}
    if isinstance(item, list):
        return [_to_json_value(value) for value in item]
    if isinstance(item, float) and not math.isfinite(item):
        return None
    return item


def _write_file(run_dir, results):
    path = Path(run_dir) / RESULTS_FILE
    path.write_text(_to_text(results) + '\n', encoding='utf-8')


def _to_text(item, indent=0):
    """Return item as JSON text, with each table row on a line of its own."""
    inner = ' ' * (indent + 4)
    end = '\n' + ' ' * indent

    if isinstance(item, dict) and item:
        lines = []
        for key, value in item.items():
            if key == 'data' and 'numCol' in item:
                text = _rows_to_text(value, item['numCol'], indent + 4)
            else:
                text = _to_text(value, indent + 4)
            lines.append(f'{inner}{json.dumps(key)}: {text}')
        return '{\n' + ',\n'.join(lines) + end + '}'

    if isinstance(item, list) and any(isinstance(v, dict) for v in item):
        lines = [inner + _to_text(v, indent + 4) for v in item]
        return '[\n' + ',\n'.join(lines) + end + ']'

    return json.dumps(item, allow_nan=False)


def _rows_to_text(data, num_columns, indent):
    lines = []
    for i in range(0, len(data), num_columns):
        row = data[i : i + num_columns]
        text = ', '.join(json.dumps(v, allow_nan=False) for v in row)
        lines.append(' ' * (indent + 4) + text)
    return '[\n' + ',\n'.join(lines) + '\n' + ' ' * indent + ']'
