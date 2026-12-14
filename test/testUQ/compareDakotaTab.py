#!/usr/bin/env python3
"""Compare a dakotaTab.out from a test run against a reference one.

Usage:
    python compareDakotaTab.py <reference/dakotaTab.out> <run/dakotaTab.out> [options]

Exit code 0 = pass, 1 = fail, 2 = could not read a file.

Works for the tab files written by Dakota (%eval_id interface ...) and by
SimCenterUQ (idx ...). Non-numeric columns (eval_id, interface, idx) are ignored
and the remaining columns are matched by name, so column order may differ.

Two levels of check:
  1. sample by sample: every value within --rtol / --atol of the reference.
     Seeded runs on the platform the reference came from should pass this.
  2. if 1 fails (another platform / compiler gives slightly different numerics),
     the mean and standard deviation of every column must be within --stat-rtol
     of the reference. Reported as a PASS with a warning. --strict disables this.

Reference results were produced on a Mac; Linux and Windows runs are expected
to sometimes need level 2.

Standard library only, so it can run in any CI python.
"""

import argparse
import math
import sys

SKIP_COLUMNS = {'%eval_id', 'eval_id', 'interface', 'idx', '%idx', 'MultiModel'}


def read_tab(path):
    """Return (column names, list of rows of floats) for the numeric columns."""
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        raise ValueError(f'{path}: empty file')

    header = lines[0].split()
    rows = [ln.split() for ln in lines[1:]]
    rows = [r for r in rows if len(r) == len(header)]

    keep = []
    for j, name in enumerate(header):
        if name in SKIP_COLUMNS:
            continue
        try:
            for r in rows:
                float(r[j])
        except ValueError:
            continue  # non-numeric column (e.g. interface id)
        keep.append(j)

    names = [header[j] for j in keep]
    data = [[float(r[j]) for j in keep] for r in rows]
    return names, data


def mean_std(values):
    n = len(values)
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return m, math.sqrt(var)


def close(a, b, rtol, atol):
    return abs(a - b) <= atol + rtol * abs(b)


def compare(ref_path, run_path, rtol, atol, stat_rtol, strict, quiet):
    try:
        ref_names, ref = read_tab(ref_path)
        run_names, run = read_tab(run_path)
    except (OSError, ValueError) as e:
        print(f'ERROR: {e}')
        return 2

    def log(msg):
        if not quiet:
            print(msg)

    # columns
    missing = [c for c in ref_names if c not in run_names]
    extra = [c for c in run_names if c not in ref_names]
    if missing:
        print(f'FAIL: columns missing from run: {missing}')
        return 1
    if extra:
        log(f'note: extra columns in run (ignored): {extra}')

    # rows
    if len(ref) != len(run):
        print(f'FAIL: number of samples differs: reference {len(ref)}, run {len(run)}')
        return 1
    if not ref:
        print('FAIL: reference has no samples')
        return 1

    idx = [run_names.index(c) for c in ref_names]
    run = [[r[i] for i in idx] for r in run]

    # level 1: sample by sample
    worst = {}
    for i, (rr, rn) in enumerate(zip(ref, run)):
        for j, name in enumerate(ref_names):
            a, b = rn[j], rr[j]
            if not close(a, b, rtol, atol):
                rel = abs(a - b) / max(abs(b), atol)
                if name not in worst or rel > worst[name][0]:
                    worst[name] = (rel, i + 1, b, a)

    if not worst:
        print(f'PASS: {len(ref)} samples x {len(ref_names)} columns match (rtol={rtol}, atol={atol})')
        return 0

    log(f'sample-by-sample differences beyond rtol={rtol}, atol={atol}:')
    for name, (rel, row, b, a) in worst.items():
        log(f'  {name:20s} worst rel diff {rel:.3e} at sample {row}: reference {b!r}, run {a!r}')

    if strict:
        print('FAIL: samples differ (--strict)')
        return 1

    # level 2: statistics
    stat_fail = []
    log(f'checking column mean and std within stat-rtol={stat_rtol}:')
    for j, name in enumerate(ref_names):
        m0, s0 = mean_std([r[j] for r in ref])
        m1, s1 = mean_std([r[j] for r in run])
        ok_m = close(m1, m0, stat_rtol, atol)
        ok_s = close(s1, s0, stat_rtol, atol)
        flag = 'ok ' if ok_m and ok_s else 'BAD'
        log(f'  {flag} {name:20s} mean {m0:.6g} -> {m1:.6g}   std {s0:.6g} -> {s1:.6g}')
        if not (ok_m and ok_s):
            stat_fail.append(name)

    if stat_fail:
        print(f'FAIL: statistics differ for {stat_fail}')
        return 1

    print('PASS (statistics): samples differ, but mean/std of all columns match '
          f'within {stat_rtol}; likely platform numerics')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('reference', help='expected dakotaTab.out (e.g. Examples/qfem-0001/out/dakotaTab.out)')
    p.add_argument('run', help='dakotaTab.out produced by the test run')
    p.add_argument('--rtol', type=float, default=1e-5, help='relative tolerance per sample (default 1e-5)')
    p.add_argument('--atol', type=float, default=1e-8, help='absolute tolerance (default 1e-8)')
    p.add_argument('--stat-rtol', type=float, default=0.01,
                   help='relative tolerance on column mean/std (default 0.01)')
    p.add_argument('--strict', action='store_true', help='require sample-by-sample match')
    p.add_argument('-q', '--quiet', action='store_true', help='only print the verdict')
    a = p.parse_args(argv)
    return compare(a.reference, a.run, a.rtol, a.atol, a.stat_rtol, a.strict, a.quiet)


if __name__ == '__main__':
    sys.exit(main())
