#!/usr/bin/env python3
"""Compare the "uqResults" of a test run against a reference run.

Usage:
    python compareUQResults.py <reference/runSave.json> <run.json> [options]

Exit code 0 = pass, 1 = fail, 2 = could not read a file.

The files are the .json a SimCenter tool (quoFEM, ...) saves after a run: the
results tab writes its results into the "uqResults" object (resultType, summary,
spreadsheet, sobols, ...). A file holding just the uqResults object also works.
Nothing here depends on the UQ engine or method, so every results widget is
covered:

  - resultType must be the same (a failed run saves "NONE" or nothing).
  - "summary" lists are matched by entry "name" (order does not matter).
  - "spreadsheet" (the per-sample table) must have the same headings, rows and
    columns; values compared cell by cell, the "Run #" column ignored.
  - every other key is compared by walking both trees: same keys, same list
    lengths, same strings and bools, numbers within tolerance.
  - free text / run dependent keys are skipped (see SKIP_KEYS).

Two levels of check on the numbers:
  1. every value within --rtol / --atol of the reference.
     A seeded run on the platform the reference came from should pass this.
  2. if 1 fails (another platform / compiler gives slightly different numerics),
     each summary value and the mean and std of each spreadsheet column must be
     within --stat-rtol of the reference. Reported as a PASS with a warning.
     --strict disables this.

Reference results were produced on a Mac; Linux and Windows runs are expected
to sometimes need level 2.

Standard library only, so it can run in any CI python.
"""

import argparse
import json
import math
import sys

# keys not compared: free text (copy of dakota.out) and values that change run to run
# (ElapsedTime, elapsedTime, valTime: run times; valTime is the GP surrogate training time;
#  dirPLoM, inpData, outData: absolute paths in PLoM results, differ per machine/run dir;
#  message: the text of the warnings of an analysis that completed)
SKIP_KEYS = {'general', 'message', 'ElapsedTime', 'elapsedTime', 'valTime', 'dirPLoM', 'inpData', 'outData'}

# spreadsheet columns not compared
SKIP_COLUMNS = {'Run #', ''}


def load_uq_results(path):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f'{path}: not a JSON object')
    if 'uqResults' in data:
        data = data['uqResults']
        if not isinstance(data, dict):
            raise ValueError(f'{path}: "uqResults" is not an object')
    elif 'resultType' not in data:
        raise ValueError(f'{path}: no "uqResults" entry (were results saved after the run?)')
    return data


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def close(a, b, rtol, atol):
    return abs(a - b) <= atol + rtol * abs(b)


def rel_diff(a, b, atol):
    return abs(a - b) / max(abs(b), atol)


def mean_std(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return m, math.sqrt(var)


class Comparison:
    def __init__(self, rtol, atol, stat_rtol):
        self.rtol = rtol
        self.atol = atol
        self.stat_rtol = stat_rtol
        self.errors = []        # structural differences: always a FAIL
        self.value_diffs = []   # (path, ref, run) numbers beyond rtol (non spreadsheet)
        self.sheet_diffs = {}   # column -> (worst rel, row, ref, run)
        self.sheet_cols = None  # (names, ref columns, run columns) for level 2
        self.num_compared = 0
        self.cells_compared = 0

    # ------------------------------------------------------------- generic walk
    def walk(self, ref, run, path):
        if is_number(ref):
            if not is_number(run):
                self.errors.append(f'{path}: reference is a number {ref!r}, run has {run!r}')
                return
            self.num_compared += 1
            if not close(run, ref, self.rtol, self.atol):
                self.value_diffs.append((path, ref, run))
            return

        if type(ref) is not type(run):
            self.errors.append(f'{path}: reference is {type(ref).__name__}, run is {type(run).__name__}')
            return

        if isinstance(ref, dict):
            for key in ref:
                if key in SKIP_KEYS:
                    continue
                sub = f'{path}.{key}' if path else key
                if key not in run:
                    self.errors.append(f'{sub}: missing from run')
                elif key == 'spreadsheet':
                    self.spreadsheet(ref[key], run[key], sub)
                elif key == 'summary' and self.named_list(ref[key]) and self.named_list(run[key]):
                    self.summary(ref[key], run[key], sub)
                else:
                    self.walk(ref[key], run[key], sub)
            for key in run:
                if key not in ref and key not in SKIP_KEYS:
                    sub = f'{path}.{key}' if path else key
                    self.errors.append(f'{sub}: in run but not in reference')
            return

        if isinstance(ref, list):
            if len(ref) != len(run):
                self.errors.append(f'{path}: reference has {len(ref)} entries, run has {len(run)}')
                return
            for i, (a, b) in enumerate(zip(ref, run)):
                self.walk(a, b, f'{path}[{i}]')
            return

        if ref != run:  # strings, bools, null
            self.errors.append(f'{path}: reference {ref!r}, run {run!r}')

    # ------------------------------------------------------------- summary
    @staticmethod
    def named_list(v):
        return isinstance(v, list) and all(isinstance(e, dict) and 'name' in e for e in v)

    def summary(self, ref, run, path):
        run_by_name = {e['name']: e for e in run}
        ref_names = [e['name'] for e in ref]
        for e in ref:
            name = e['name']
            if name not in run_by_name:
                self.errors.append(f'{path}[{name}]: missing from run')
                continue
            self.walk(e, run_by_name[name], f'{path}[{name}]')
        for name in run_by_name:
            if name not in ref_names:
                self.errors.append(f'{path}[{name}]: in run but not in reference')

    # ------------------------------------------------------------- spreadsheet
    @staticmethod
    def sheet_table(sheet, path):
        """Return (headings, rows) of a spreadsheet object."""
        try:
            ncol = int(sheet['numCol'])
            nrow = int(sheet['numRow'])
            data = sheet['data']
        except (KeyError, TypeError, ValueError):
            raise ValueError(f'{path}: needs numCol, numRow and data')
        heads = list(sheet.get('headings', []))[:ncol]
        heads += [f'col{j}' for j in range(len(heads), ncol)]
        if len(data) != nrow * ncol:
            raise ValueError(f'{path}: data has {len(data)} values, numRow*numCol = {nrow * ncol}')
        rows = [data[i * ncol:(i + 1) * ncol] for i in range(nrow)]
        return heads, rows

    def spreadsheet(self, ref, run, path):
        try:
            ref_heads, ref_rows = self.sheet_table(ref, path + ' (reference)')
            run_heads, run_rows = self.sheet_table(run, path + ' (run)')
        except ValueError as e:
            self.errors.append(str(e))
            return

        # other entries in the spreadsheet object (isSurrogate, nrv, ...)
        for key in ref:
            if key in ('data', 'headings', 'numRow', 'numCol') or key in SKIP_KEYS:
                continue
            if key not in run:
                self.errors.append(f'{path}.{key}: missing from run')
            else:
                self.walk(ref[key], run[key], f'{path}.{key}')

        cols = [h for h in ref_heads if h not in SKIP_COLUMNS]
        missing = [h for h in cols if h not in run_heads]
        if missing:
            self.errors.append(f'{path}: columns missing from run: {missing}')
            return
        if len(ref_rows) != len(run_rows):
            self.errors.append(f'{path}: reference has {len(ref_rows)} rows, run has {len(run_rows)}')
            return

        ref_idx = [ref_heads.index(h) for h in cols]
        run_idx = [run_heads.index(h) for h in cols]
        ref_cols, run_cols = [], []
        for name, i0, i1 in zip(cols, ref_idx, run_idx):
            c0, c1 = [], []
            for r, (row0, row1) in enumerate(zip(ref_rows, run_rows)):
                a, b = row1[i1], row0[i0]
                if not (is_number(a) and is_number(b)):
                    if a != b:
                        self.errors.append(f'{path}[{name}] row {r + 1}: reference {b!r}, run {a!r}')
                    continue
                c0.append(b)
                c1.append(a)
                self.cells_compared += 1
                if not close(a, b, self.rtol, self.atol):
                    rel = rel_diff(a, b, self.atol)
                    if name not in self.sheet_diffs or rel > self.sheet_diffs[name][0]:
                        self.sheet_diffs[name] = (rel, r + 1, b, a)
            ref_cols.append(c0)
            run_cols.append(c1)
        self.sheet_cols = (path, cols, ref_cols, run_cols)


def compare(ref_path, run_path, rtol, atol, stat_rtol, strict, quiet):
    try:
        ref = load_uq_results(ref_path)
        run = load_uq_results(run_path)
    except (OSError, ValueError) as e:
        print(f'ERROR: {e}')
        return 2

    def log(msg):
        if not quiet:
            print(msg)

    ref_type = ref.get('resultType')
    run_type = run.get('resultType')
    if run_type in (None, 'NONE'):
        print(f'FAIL: run has no results (resultType {run_type!r}); reference {ref_type!r}')
        return 1
    if ref_type != run_type:
        print(f'FAIL: resultType differs: reference {ref_type!r}, run {run_type!r}')
        return 1

    c = Comparison(rtol, atol, stat_rtol)
    c.walk(ref, run, '')

    if c.errors:
        print(f'FAIL: {ref_type}: results differ in structure or text:')
        for e in c.errors[:25]:
            print(f'  {e}')
        if len(c.errors) > 25:
            print(f'  ... and {len(c.errors) - 25} more')
        return 1

    what = f'{c.num_compared} values'
    if c.cells_compared:
        what += f' + spreadsheet {c.cells_compared} cells'

    if not c.value_diffs and not c.sheet_diffs:
        print(f'PASS: {ref_type}: {what} match (rtol={rtol}, atol={atol})')
        return 0

    log(f'differences beyond rtol={rtol}, atol={atol}:')
    for path, b, a in c.value_diffs:
        log(f'  {path:40s} rel diff {rel_diff(a, b, atol):.3e}: reference {b!r}, run {a!r}')
    for name, (rel, row, b, a) in c.sheet_diffs.items():
        log(f'  spreadsheet {name:28s} worst rel diff {rel:.3e} at row {row}: reference {b!r}, run {a!r}')

    if strict:
        print(f'FAIL: {ref_type}: values differ (--strict)')
        return 1

    # level 2: values within stat-rtol, spreadsheet columns by mean / std
    bad = []
    log(f'checking within stat-rtol={stat_rtol}:')
    for path, b, a in c.value_diffs:
        ok = close(a, b, stat_rtol, atol)
        log(f'  {"ok " if ok else "BAD"} {path:40s} {b:.6g} -> {a:.6g}')
        if not ok:
            bad.append(path)

    if c.sheet_diffs and c.sheet_cols:
        path, cols, ref_cols, run_cols = c.sheet_cols
        for name, c0, c1 in zip(cols, ref_cols, run_cols):
            if name not in c.sheet_diffs:
                continue
            m0, s0 = mean_std(c0)
            m1, s1 = mean_std(c1)
            ok = close(m1, m0, stat_rtol, atol) and close(s1, s0, stat_rtol, atol)
            log(f'  {"ok " if ok else "BAD"} {path}[{name}] mean {m0:.6g} -> {m1:.6g}   std {s0:.6g} -> {s1:.6g}')
            if not ok:
                bad.append(f'{path}[{name}]')

    if bad:
        print(f'FAIL: {ref_type}: differ beyond stat-rtol={stat_rtol}: {bad}')
        return 1

    print(f'PASS (statistics): {ref_type}: values differ beyond rtol={rtol} but are within '
          f'stat-rtol={stat_rtol}; likely platform numerics')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('reference', help='expected results (e.g. Examples/qfem-0001/out/runSave.json)')
    p.add_argument('run', help='.json saved by the test run')
    p.add_argument('--rtol', type=float, default=1e-5, help='relative tolerance per value (default 1e-5)')
    p.add_argument('--atol', type=float, default=1e-8, help='absolute tolerance (default 1e-8)')
    p.add_argument('--stat-rtol', type=float, default=0.01,
                   help='relative tolerance for level 2: summary values, column mean/std (default 0.01)')
    p.add_argument('--strict', action='store_true', help='require every value within --rtol')
    p.add_argument('-q', '--quiet', action='store_true', help='only print the verdict')
    a = p.parse_args(argv)
    return compare(a.reference, a.run, a.rtol, a.atol, a.stat_rtol, a.strict, a.quiet)


if __name__ == '__main__':
    sys.exit(main())
