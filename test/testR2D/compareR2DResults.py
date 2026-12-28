#!/usr/bin/env python3
"""Compare the R2D_results.geojson of an R2D run against a reference run.

Usage:
    python compareR2DResults.py <reference.geojson> <run.geojson> --realizations N [options]

Exit code 0 = pass, 1 = fail, 2 = could not read a file.

Damage and loss (pelicun) samples are not seeded in R2D, so two good runs differ.
  - same assets, and all properties not starting with R2Dres_ the same (--rtol)
  - R2Dres_mean_X: difference within --z standard errors, for each asset and for the
    total over assets. Standard errors come from R2Dres_std_X and --realizations
    (the smaller number of realizations used by any asset type)
  - R2Dres_std_X: total over assets within --std-rtol
  - R2Dres_MostLikelyCriticalDamageState: only checked to be there, can change run to run
  - any other R2Dres_ property: only checked to be there, with a note

Standard library only.
"""

import argparse
import json
import math
import sys

PRE = 'R2Dres_'
STATE = PRE + 'MostLikelyCriticalDamageState'


def load(path):
    with open(path, encoding='utf-8') as f:
        features = json.load(f)['features']
    assets = {}
    for ft in features:
        p = ft['properties']
        key = tuple(str(p.get(k)) for k in ('assetType', 'type', 'AIM_id'))
        if key in assets:
            raise ValueError(f'{path}: asset {key} is there twice')
        assets[key] = p
    return assets


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def same(a, b, rtol):
    if is_number(a) and is_number(b):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12)
    return a == b


def compare(ref, run, n, z, std_rtol, rtol):
    errors = []
    notes = set()
    if not ref:
        return ['reference has no assets'], notes
    if ref.keys() != run.keys():
        return [f'assets differ: missing {sorted(ref.keys() - run.keys())}, '
                f'extra {sorted(run.keys() - ref.keys())}'], notes

    means, stds = {}, {}
    for key, p in ref.items():
        q = run[key]
        if p.keys() != q.keys():
            errors.append(f'{key}: properties differ: {sorted(p.keys() ^ q.keys())}')
            continue
        for k, a in p.items():
            b = q[k]
            if not k.startswith(PRE):
                if not same(a, b, rtol):
                    errors.append(f'{key} {k}: {b}, reference {a}')
            elif k.startswith(PRE + 'mean_'):
                s = k.replace('mean_', 'std_', 1)
                if not all(is_number(v) and math.isfinite(v)
                           for v in (a, b, p.get(s), q.get(s))):
                    errors.append(f'{key} {k}: mean or std not a finite number')
                    continue
                var = (p[s] ** 2 + q[s] ** 2) / n
                if abs(a - b) > z * math.sqrt(var) + 1e-9 * abs(a):
                    errors.append(f'{key} {k}: {b:.6g}, reference {a:.6g}, more than '
                                  f'{z} standard errors ({math.sqrt(var):.3g}) apart')
                m = means.setdefault(k, [0.0, 0.0, 0.0])
                t = stds.setdefault(s, [0.0, 0.0])
                m[0] += a
                m[1] += b
                m[2] += var
                t[0] += p[s]
                t[1] += q[s]
            elif not k.startswith(PRE + 'std_') and k != STATE:
                notes.add(f'{k} not compared')

    for k, (a, b, var) in means.items():
        ok = abs(a - b) <= z * math.sqrt(var) + 1e-9 * abs(a)
        print(f'  total {k}: {b:.6g}, reference {a:.6g}')
        if not ok:
            errors.append(f'total {k}: {b:.6g}, reference {a:.6g}, more than '
                          f'{z} standard errors ({math.sqrt(var):.3g}) apart')
    for k, (a, b) in stds.items():
        if not math.isclose(a, b, rel_tol=std_rtol):
            errors.append(f'total {k}: {b:.6g}, reference {a:.6g}, differ more than {std_rtol}')
    if not means:
        errors.append(f'no {PRE}mean_ results in the reference')
    return errors, notes


def main():
    ap = argparse.ArgumentParser(description='Compare R2D_results.geojson files')
    ap.add_argument('reference')
    ap.add_argument('run')
    ap.add_argument('--realizations', type=int, required=True)
    ap.add_argument('--z', type=float, default=5.0)
    ap.add_argument('--std-rtol', type=float, default=0.4)
    ap.add_argument('--rtol', type=float, default=1e-6)
    args = ap.parse_args()
    if args.realizations < 1:
        ap.error('--realizations must be positive')
    try:
        ref, run = load(args.reference), load(args.run)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f'ERROR: {e}')
        return 2
    print(f'{len(ref)} assets in reference, {len(run)} in run')
    errors, notes = compare(ref, run, args.realizations, args.z, args.std_rtol, args.rtol)
    for note in sorted(notes):
        print(f'  note: {note}')
    for e in errors[:20]:
        print(f'  DIFF {e}')
    print('FAIL' if errors else 'PASS')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
