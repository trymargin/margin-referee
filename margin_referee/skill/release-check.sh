#!/bin/sh
# Stops a release when a planted mistake newly gets through, or when that could not be checked.
#   sh release-check.sh [jobs.jsonl] [last-report.json]
# jobs.jsonl lists every job: {"name": "quotes", "cases": "quotes.jsonl", "run": "python3 see_list.py"}
# Keep both files in the repository. The first run has no earlier report, so every miss not yet accepted stops it.
last=${2:-margin/last-report.json}
# One line a release, so "it blocks too often" and "it is too slow" can be counted: add "real": true or
# false to a line that stopped you, once you know.
note() { printf '{"date": "%s", "exit": %s, "seconds": %s}\n' "$(date +%Y-%m-%d)" "$1" "$2" >>"$(dirname "$last")/history.jsonl"; }

# MARGIN_OFF=1 skips it: a release never depends on Margin. It says so, because a skipped check is not a pass.
jobs=${1:-margin/jobs.jsonl}
case "$MARGIN_OFF" in ""|0|false|no|off) skip= ;; *) skip=1 ;; esac
if [ -n "$skip" ]; then
  note '"off"' 0
  echo "margin: SKIPPED, MARGIN_OFF is set. Nothing was checked." >&2
  exit 0
fi

started=$(date +%s)
if [ -s "$last" ]; then set -- --against "$last"; else set --; fi
margin-referee job --jobs "$jobs" "$@" --json >"$last.new"
code=$?
took=$(($(date +%s) - started))
note "$code" "$took"
echo "margin: $took seconds" >&2
# 1: something new gets through. 2, or anything else: nothing was shown. Neither is a pass.
if [ "$code" -ne 0 ]; then
  echo "Release stopped (margin-referee exit $code). The report is in $last.new" >&2
  if grep -q '"no_longer_listed": \[$' "$last.new"; then
    echo "A job in $last is no longer in $jobs. Put it back, or if you meant to remove it, delete $last: the next run starts a new one." >&2
  fi
  exit "$code"
fi
# Only a clean run becomes the report the next release is compared with.
mv "$last.new" "$last"
