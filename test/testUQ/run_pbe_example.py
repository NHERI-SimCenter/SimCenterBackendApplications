#!/usr/bin/env python3
"""Run a PBE example with the backend only, and check the losses it writes to DL.json.

Usage:
    python run_pbe_example.py <example directory> --app-dir <dir> --work-dir <dir> [options]

    e.g. python run_pbe_example.py PBE/Examples/pbdl-0001 --app-dir . --work-dir /tmp/ci

This runs the example as run_example.py does, and then compares the files the run
writes in tmp.SimCenter with the references in <example directory>/out:

  DL.json          damage and loss results, from pelicun. Always compared.
  uq_results.json  compared if a UQ analysis was run. It is not when the user provides
                   the demands.
  REDi_output/redi_summary_stats.json, ATC138_output/summary.json
                   statistics of the recovery times. Compared if REDi or ATC-138 was
                   run. The references are in the same subdirectories of out.

A file that is in only one of the two places is a failure.

The options and exit codes are those of run_example.py.
"""

import json
import sys

import compareUQResults
import run_example

RECOVERY_FILES = (
    'REDi_output/redi_summary_stats.json',
    'ATC138_output/summary.json',
)


def get_values(item, name=''):
    """Return the values in DL.json by name; a list has one value per realization."""
    if not isinstance(item, dict):
        return {name: item if isinstance(item, list) else [item]}
    values = {}
    for key, value in item.items():
        values.update(get_values(value, f'{name}.{key}' if name else key))
    return values


def compare_losses(reference, results, stat_rtol, strict):
    """Compare two DL.json files: value by value, or else by mean and std."""
    # NaN, e.g. no damage state as the building collapsed, is read as None
    ref, run = (
        get_values(
            json.loads(f.read_text(encoding='utf-8'), parse_constant=lambda _: None)
        )
        for f in (reference, results)
    )
    if {k: len(v) for k, v in ref.items()} != {k: len(v) for k, v in run.items()}:
        print('FAIL: DL.json: not the same entries or number of realizations')
        return 1

    def close(a, b, rtol):
        if compareUQResults.is_number(a) and compareUQResults.is_number(b):
            return compareUQResults.close(a, b, rtol, 1e-8)
        return a == b

    differ = [
        k for k in ref if not all(close(a, b, 1e-5) for a, b in zip(run[k], ref[k]))
    ]
    if not differ:
        print(f'PASS: DL.json: {sum(map(len, ref.values()))} values match')
        return 0

    def same_statistics(k):
        a, b = ([v for v in values[k] if v is not None] for values in (run, ref))
        if not all(map(compareUQResults.is_number, a + b)):
            return False
        stats = zip(compareUQResults.mean_std(a), compareUQResults.mean_std(b))
        return close(len(a), len(b), stat_rtol) and all(
            close(x, y, stat_rtol) for x, y in stats
        )

    bad = [k for k in differ if strict or not same_statistics(k)]
    if bad:
        print(f'FAIL: DL.json: these differ: {bad}')
        return 1
    print(
        f'PASS (statistics): DL.json: mean and std within stat-rtol={stat_rtol}: {differ}'
    )
    return 0


def compare_recovery(name, reference, results, stat_rtol, strict):
    """Compare two files of statistics of recovery times: all of them, or mean and std."""
    ref, run = (
        get_values(json.loads(f.read_text(encoding='utf-8')))
        for f in (reference, results)
    )
    if ref.keys() != run.keys():
        print(f'FAIL: {name}: not the same entries')
        return 1

    def same(k, rtol):
        a, b = run[k][0], ref[k][0]
        if compareUQResults.is_number(a) and compareUQResults.is_number(b):
            return compareUQResults.close(a, b, rtol, 1e-8)
        return a == b

    differ = [k for k in ref if not same(k, 1e-5)]
    if not differ:
        print(f'PASS: {name}: {len(ref)} values match')
        return 0
    # percentiles can jump when a few realizations change, mean and std do not
    bad = [
        k for k in differ if k.endswith(('.mean', '.std')) and not same(k, stat_rtol)
    ]
    if strict or bad:
        print(f'FAIL: {name}: these differ: {bad or differ}')
        return 1
    print(f'PASS (statistics): {name}: mean and std within stat-rtol={stat_rtol}')
    return 0


def main():
    p = run_example.create_parser(__doc__)
    a = p.parse_args()
    example = a.example.resolve()
    references = example / 'out'

    try:
        run_dir = run_example.run_example(example, a.app_dir, a.work_dir)

        result = 0
        name = 'uq_results.json'
        if (run_dir / name).exists() or (references / name).exists():
            result = run_example.check_uq_results(
                run_dir, references / name, a.stat_rtol, a.strict
            )

        losses = run_dir / 'DL.json'
        if not losses.exists():
            raise RuntimeError('no DL.json')
        reference = references / 'DL.json'
        if not reference.exists():
            print(
                f'FAIL: there is no reference {reference}\nthe results are in {losses}'
            )
            return 1
        result = max(
            result, compare_losses(reference, losses, a.stat_rtol, a.strict)
        )

        for name in RECOVERY_FILES:
            files = (references / name, run_dir / name)
            exist = [f.exists() for f in files]
            if all(exist):
                result = max(
                    result, compare_recovery(name, *files, a.stat_rtol, a.strict)
                )
            elif any(exist):
                print(f'FAIL: there is no {files[exist.index(False)]}')
                result = 1
        return result
    except (OSError, ValueError) as e:
        print(f'ERROR: could not set up the example: {e}')
        return 2
    except RuntimeError as e:
        run_example.print_failure(e, a.work_dir)
        return 1


if __name__ == '__main__':
    sys.exit(main())
