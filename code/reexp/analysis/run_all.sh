#!/usr/bin/env bash
# Rebuild the analysis outputs from reexp/results: collect -> stats -> cross-stage tables -> tests -> verdicts.
# Usage (from the Ultralytics repository root): bash reexp/analysis/run_all.sh
set -e
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}
for arch in yolo11 rtdetr; do
    $PY reexp/analysis/collect.py --arch $arch
    $PY reexp/analysis/stats.py --arch $arch
    $PY reexp/analysis/cross_stage.py --arch $arch
done
$PY reexp/analysis/extra_tests.py --arch yolo11 rtdetr
$PY reexp/analysis/verdicts.py
$PY reexp/analysis/make_appendix_table.py
