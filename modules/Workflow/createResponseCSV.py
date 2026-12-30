# noqa: D100, INP001

#
# Code to write response.csv file given the input and uq_results.json files
#
# PBE runs it when the results of a remote job are back, before it runs Pelicun.
#

# Written fmk
# date: 08/24

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from whale.main import create_response_csv


def main(input_file):  # noqa: D103
    input_file = Path(input_file).resolve()
    run_dir = input_file.parent

    try:
        with input_file.open(encoding='utf-8') as f:
            data = json.load(f)

        # a remote job runs Dakota itself, so uq_results.json is still to be written.
        # PBE copies only dakotaTab.out to run_dir, dakota.in is still in templatedir
        if not (run_dir / 'uq_results.json').exists():
            if not (run_dir / 'dakota.in').exists():
                shutil.copy(run_dir / 'templatedir' / 'dakota.in', run_dir)
            dakota_results = (
                Path(__file__).resolve().parent.parent
                / 'performUQ'
                / 'dakota'
                / 'dakota_results.py'
            )
            subprocess.run(  # noqa: S603
                [sys.executable, dakota_results, input_file, run_dir], check=True
            )

        dl_app = data.get('Applications', {}).get('DL', {})
        is_coupled = dl_app.get('ApplicationData', {}).get('coupled_EDP')
        create_response_csv(run_dir, sort_by_event=is_coupled)

    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        print(f'Error createResponseCSV.py: {e}')  # noqa: T201


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--inputFile', type=str, default='AIM.json', help='Path to the input file'
    )
    args = parser.parse_args()

    main(args.inputFile)
