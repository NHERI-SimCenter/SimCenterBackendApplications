#!/usr/bin/env python3
"""Run an example with the backend only, and check the uq_results.json it writes.

Usage:
    python run_example.py <example directory> --app-dir <dir> --work-dir <dir> [options]

    e.g. python run_example.py quoFEM/Examples/qfem-0001 --app-dir . --work-dir /tmp/ci

This does what the desktop applications do when RUN is pressed:

  1. create <work-dir>/tmp.SimCenter/templatedir (an existing <work-dir>/tmp.SimCenter
     is deleted) and copy the files in the example's src directory there
     together with those in the directories the input file refers to; in the main script
     of an OpenSeesInput building model, comment out the psets of random variables
  2. write the input file there as scInput.json
  3. run qWHALE.py (quoFEM) or sWHALE.py (EE-UQ, WE-UQ, HydroUQ) on it

and then compares tmp.SimCenter/uq_results.json with the reference, which is
<example directory>/out/uq_results.json unless --reference is given. For the examples
of PBE use run_pbe_example.py, which also checks the damage and loss results.

<app-dir> is the directory that contains the installed "applications" directory.
The programs the example needs (dakota, OpenSees) must be on the PATH, and the python
running this script must have the packages the backend needs. R2D is not supported.

Exit code 0 = pass, 1 = fail, 2 = the example could not be set up.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import compareUQResults

CURRENT_DIR = '{Current_Dir}'
# file names the desktop applications (not quoFEM) add to every input they run; the
# backend finds the random variables and the outputs through rvFiles and edpFiles
DEFAULT_VALUES = {
    'workflowInput': 'scInput.json',
    'filenameAIM': 'AIM.json',
    'filenameEVENT': 'EVENT.json',
    'filenameSAM': 'SAM.json',
    'filenameEDP': 'EDP.json',
    'filenameSIM': 'SIM.json',
    'driverFile': 'driver',
    'filenameDL': 'BIM.json',
    'workflowOutput': 'EDP.json',
    'rvFiles': ['AIM.json', 'SAM.json', 'EVENT.json', 'SIM.json'],
    'edpFiles': ['EDP.json'],
}
OLD_NAMES = {'UQ_Method': 'UQ', 'StructuralInformation': 'Modeling'}


def resolve_paths(item, directory):
    """Replace a leading {Current_Dir} in all strings, as RelativePathResolver.cpp does."""
    if isinstance(item, dict):
        return {k: resolve_paths(v, directory) for k, v in item.items()}
    if isinstance(item, list):
        return [resolve_paths(v, directory) for v in item]
    if isinstance(item, str) and item.strip().startswith(CURRENT_DIR):
        relative = item.strip()[len(CURRENT_DIR) :].lstrip('/\\')
        return (directory / relative).resolve().as_posix()
    return item


def find_input_directories(item):
    """Return the directories the input refers to: those given, and those of files given."""
    if isinstance(item, dict):
        item = list(item.values())
    if isinstance(item, list):
        return [d for v in item for d in find_input_directories(v)]
    if isinstance(item, str) and os.path.isabs(item) and os.path.exists(item):
        path = Path(item)
        return [path if path.is_dir() else path.parent]
    return []


def find_opensees_models(item):
    """Return the main script of each OpenSeesInput building model in the input."""
    if isinstance(item, list):
        return [f for v in item for f in find_opensees_models(v)]
    if not isinstance(item, dict):
        return []
    if item.get('Application') == 'OpenSeesInput':
        return [item['ApplicationData']['fileName']]
    return [f for v in item.values() for f in find_opensees_models(v)]


def comment_out_psets(script, names):
    """Comment out "pset name value" for the random variables, as OpenSeesParser.cpp does.

    Otherwise the script would replace the sampled values with its own.
    """
    lines = script.read_text(encoding='utf-8').splitlines()
    for i, line in enumerate(lines):
        words = line.split()
        if words[:1] == ['pset'] and words[1:2] and words[1] in names:
            lines[i] = '#' + line
    script.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def set_up(src_dir, app_dir, work_dir):
    """Create the run directory. Returns the run directory and the input file in it."""
    with (src_dir / 'input.json').open(encoding='utf-8') as f:
        data = json.load(f)
    data = resolve_paths(data, src_dir)
    # e.g. src/model1, or the src directory of another example. Found before the
    # application and run directories are added to the input.
    directories = [
        d
        for key, value in data.items()
        if key not in ('runDir', 'workingDir', 'localAppDir', 'remoteAppDir')
        for d in find_input_directories(value)
    ]
    # the desktop applications still read these old names, the backend does not
    for old, new in OLD_NAMES.items():
        if old in data and new not in data:
            raise ValueError(
                f'input.json uses the old name "{old}": rename it "{new}"'
            )
    for name in ('Applications', 'UQ'):
        if name not in data:
            raise ValueError(f'input.json has no "{name}" entry')
    if 'FEM' not in data['Applications']:
        data['DefaultValues'] = dict(DEFAULT_VALUES)
        if 'DL' in data['Applications']:  # PBE
            data['DefaultValues']['filenameDL'] = 'AIM.json'

    run_dir = work_dir / 'tmp.SimCenter'
    data['runDir'] = run_dir.as_posix()
    data['workingDir'] = work_dir.as_posix()
    data['localAppDir'] = app_dir.as_posix()
    data['remoteAppDir'] = app_dir.as_posix()
    data['runType'] = 'runningLocal'
    data['WorkflowType'] = 'Building Simulation'

    if run_dir.exists():
        shutil.rmtree(run_dir)
    template_dir = run_dir / 'templatedir'
    shutil.copytree(src_dir, template_dir)
    (template_dir / 'input.json').unlink()
    # hierarchical calibration: this has a directory for each dataset, which are kept
    datasets = data['UQ'].get('Calibration Datasets Directory')
    if datasets:
        shutil.copytree(datasets, template_dir, dirs_exist_ok=True)
        directories = [d for d in directories if not d.is_relative_to(datasets)]
    for directory in dict.fromkeys(directories):
        for file in directory.iterdir():
            if file.is_file() and file.name != 'input.json':
                shutil.copy(file, template_dir)

    names = [rv['name'] for rv in data.get('randomVariables', [])]
    for script in find_opensees_models(data):
        comment_out_psets(template_dir / script, names)

    input_file = template_dir / 'scInput.json'
    with input_file.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
    return run_dir, input_file


def run_workflow(app_dir, run_dir, input_file):
    """Run qWHALE.py or sWHALE.py. Returns its exit code; its output goes to workflow.log."""
    with input_file.open(encoding='utf-8') as f:
        applications = json.load(f)['Applications']
    script = 'qWHALE.py' if 'FEM' in applications else 'sWHALE.py'

    workflow_dir = app_dir / 'applications' / 'Workflow'
    command = [
        sys.executable,
        str(workflow_dir / script),
        'runningLocal',
        str(input_file),
        str(workflow_dir / 'WorkflowApplications.json'),
    ]

    # the backend starts "python3" or "python" itself: make that this python
    env = dict(os.environ)
    env['PATH'] = os.path.dirname(sys.executable) + os.pathsep + env['PATH']

    print(f'running {script}', flush=True)
    # whale deletes files in the run directory when it starts, so log next to it
    with (run_dir.parent / 'workflow.log').open('w', encoding='utf-8') as log:
        return subprocess.run(
            command,
            cwd=run_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def run_example(example, app_dir, work_dir):
    """Set up and run an example. Returns the run directory.

    Raises RuntimeError if the workflow fails.
    """
    app_dir = app_dir.resolve()
    print(f'=== {example.name}', flush=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    run_dir, input_file = set_up(example / 'src', app_dir, work_dir.resolve())
    exit_code = run_workflow(app_dir, run_dir, input_file)
    if exit_code != 0:
        raise RuntimeError(f'the workflow ended with exit code {exit_code}')
    return run_dir


def check_uq_results(run_dir, reference, stat_rtol, strict):
    """Compare uq_results.json with the reference. Returns 0 if they agree, or else 1."""
    results = run_dir / 'uq_results.json'
    if not results.exists():
        raise RuntimeError('no uq_results.json')
    status = json.loads(results.read_text(encoding='utf-8'))['status']
    if status['state'] != 'completed':
        raise RuntimeError(f'the analysis failed: {status.get("message")}')
    if not reference.exists():
        print(
            f'FAIL: there is no reference {reference}\nthe results are in {results}'
        )
        return 1
    return compareUQResults.compare(
        reference, results, 1e-5, 1e-8, stat_rtol, strict, quiet=False
    )


def print_failure(error, work_dir):
    """Print why a run failed, and the end of the log of the workflow."""
    log = work_dir / 'workflow.log'
    print(f'FAIL: {error}. End of {log}:')
    print(
        '\n'.join(
            log.read_text(encoding='utf-8', errors='replace').splitlines()[-25:]
        )
    )


def create_parser(description):
    """Return the parser for the arguments that the scripts share."""
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        'example', type=Path, help='example directory, e.g. Examples/qfem-0001'
    )
    p.add_argument(
        '--app-dir',
        type=Path,
        required=True,
        help='directory containing "applications"',
    )
    p.add_argument(
        '--work-dir', type=Path, required=True, help='directory to run in'
    )
    p.add_argument(
        '--stat-rtol', type=float, default=0.01, help='see compareUQResults.py'
    )
    p.add_argument('--strict', action='store_true', help='see compareUQResults.py')
    return p


def main():
    p = create_parser(__doc__)
    p.add_argument(
        '--reference', type=Path, help='default: <example>/out/uq_results.json'
    )
    a = p.parse_args()
    example = a.example.resolve()
    reference = a.reference or example / 'out' / 'uq_results.json'

    try:
        run_dir = run_example(example, a.app_dir, a.work_dir)
        return check_uq_results(run_dir, reference, a.stat_rtol, a.strict)
    except (OSError, ValueError) as e:
        print(f'ERROR: could not set up the example: {e}')
        return 2
    except RuntimeError as e:
        print_failure(e, a.work_dir)
        return 1


if __name__ == '__main__':
    sys.exit(main())
