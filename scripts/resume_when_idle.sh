#!/bin/bash
# Wait until other projects' training/evaluation jobs are gone and memory/disk have recovered
# (continuously for 10 minutes), then finish the download and run the experiment queue.
cd "$(dirname "$0")/.." && source .venv/bin/activate
export PYTHONUNBUFFERED=1
OTHERS='training\.train --arch|robovla\.(train|eval)|eval_commands\.py|evaluate_attribution\.py|check_parity\.py|finetune\.sh|run_experiments\.sh (baselines|seg|more)'
quiet=0; n=0
while [ $quiet -lt 10 ]; do
  jobs=$(pgrep -f "$OTHERS" | wc -l | tr -d ' ')
  free=$(memory_pressure 2>/dev/null | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
  disk=$(df -g . | awk 'NR==2 {print $4}')
  if [ "$jobs" -eq 0 ] && [ "${free:-0}" -ge 45 ] && [ "${disk:-0}" -ge 9 ]; then quiet=$((quiet+1)); else quiet=0; fi
  [ $((n % 30)) -eq 0 ] && echo "$(date '+%d %b %H:%M') waiting: $jobs other job processes, ${free}% memory free, ${disk} GB disk"
  n=$((n+1)); /bin/sleep 60
done
echo "$(date '+%d %b %H:%M') machine idle: resuming download"
python scripts/acquire.py --workers 3 > experiments/acquire.log 2>&1
echo "$(date '+%d %b %H:%M') $(tail -1 experiments/acquire.log | cut -c1-120)"
grep -q "done; failures: \[\]" experiments/acquire.log || { echo "download incomplete; not training on a partial cohort"; exit 1; }
exec ./scripts/run_experiments.sh
