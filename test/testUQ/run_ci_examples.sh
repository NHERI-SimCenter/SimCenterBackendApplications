#!/bin/bash
# Run the examples of one desktop application with the backend only, and check the results.
#
# Usage: run_ci_examples.sh <Examples directory> <app dir> <work dir>
#
#   e.g. run_ci_examples.sh ../quoFEM/Examples . /tmp/ci
#
# Runs the examples listed in <Examples directory>/ExamplesCI.txt, except those in
# backendExamplesSkipCI.txt there (if it exists). Both files have one example per line,
# blank lines and # comments are ignored. ExamplesCI.txt can have options after the name:
#
#   pbdl-0004 --stat-rtol 0.03   # why
#
# The examples of PBE (pbdl-*) are run with run_pbe_example.py, all others with
# run_example.py: see there for <app dir> and what must be on the PATH.
# Exit code 0 = all passed, 1 = at least one failed.

set -uo pipefail
[ $# -eq 3 ] || { sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 1; }
examples=$1; app_dir=$2; work_dir=$3
here=$(cd "$(dirname "$0")" && pwd)

read_list() { tr -d '\r' < "$1" | sed -e 's/#.*//' -e '/^[[:space:]]*$/d'; }

list=$(read_list "$examples/ExamplesCI.txt")
[ -n "$list" ] || { echo "::error::no examples in $examples/ExamplesCI.txt"; exit 1; }
skip=""
skip_file="$examples/backendExamplesSkipCI.txt"
[ ! -f "$skip_file" ] || skip=$(read_list "$skip_file" | awk '{print $1}')

passed=""; failed=""; skipped=""
# list read on fd 3 so an example cannot consume it from stdin
while read -r example options <&3; do
  if grep -qxF -- "$example" <<< "$skip"; then
    echo "$example: SKIPPED (backendExamplesSkipCI.txt)"
    skipped="$skipped $example"
    continue
  fi
  script=run_example.py
  case "$example" in pbdl-*) script=run_pbe_example.py ;; esac

  echo "::group::$example $options"
  start=$SECONDS
  # shellcheck disable=SC2086  # the options are separate words
  if python "$here/$script" "$examples/$example" --app-dir "$app_dir" \
       --work-dir "$work_dir/$example" $options; then
    result=PASS; passed="$passed $example"
  else
    result=FAIL; failed="$failed $example"
  fi
  echo "::endgroup::"
  echo "$example: $result after $((SECONDS - start)) s"
  [ "$result" = PASS ] || echo "::error::$example failed, see its log"
done 3<<< "$list"

echo
echo "Passed: ${passed:- none}"
echo "Skipped:${skipped:- none}"
echo "Failed: ${failed:- none}"
[ -z "$failed" ]
