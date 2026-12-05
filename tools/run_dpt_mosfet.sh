#!/usr/bin/env bash
# Run the slow 2-D template "Circuit: double-pulse test, Si power MOSFET"
# (tens of minutes on two cores) and keep everything it makes in one folder,
# ./dpt_mosfet_run/ - the switching numbers (t_d, t_r, t_f, E_on, E_off,
# peaks), the waveforms (transient.csv, transient.png), the results file
# (File -> Open results), the run's log and timing.
#
# Usage, in the SemiSim folder (WSL or Linux):
#     bash tools/run_dpt_mosfet.sh            # all cores
#     bash tools/run_dpt_mosfet.sh 4          # 4 threads
#     PYTHON=python3.12 bash tools/run_dpt_mosfet.sh
# Leave the window open until it prints "Done" (Ctrl+C stops it).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
OUT=dpt_mosfet_run
NAME="Circuit: double-pulse test, Si power MOSFET"
THREADS=${1:-$(nproc)}
mkdir -p "$OUT"
{
  echo "start:   $(date)"
  echo "machine: $(uname -srm), $(nproc) CPUs, $THREADS threads"
  echo "python:  $($PY --version 2>&1)"
  echo "version: $(git log -1 --oneline 2>/dev/null || echo 'not a git checkout')"
} | tee "$OUT/run_info.txt"
$PY semibuild.py 2>&1 | tail -n 1 | tee -a "$OUT/run_info.txt"
start=$(date +%s)
$PY semiagent.py transient "$NAME" -o "$OUT" --threads "$THREADS" --assess 2>&1 | tee "$OUT/run_log.txt"
end=$(date +%s)
echo "wall time: $(( (end - start) / 60 )) min $(( (end - start) % 60 )) s" | tee -a "$OUT/run_info.txt"
echo
echo "Done. The numbers are above and in $OUT/params.json; the waveforms in $OUT/transient.png."
echo "To share them, send $OUT/params.json, $OUT/run_log.txt, $OUT/run_info.txt and $OUT/transient.png."
