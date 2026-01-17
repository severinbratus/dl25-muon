#!/usr/bin/env bash
set -euo pipefail

RUN_SH="${1:-run.sh}"
CONFIGS="${2:-configs.tsv}"
START_IDX="${3:-0}"
END_IDX="${4:-}"

N=$(wc -l < "$CONFIGS")
LAST=$((N-1))
if [[ -z "${END_IDX}" ]]; then END_IDX="$LAST"; fi

prev_jobid=""
for ((i=START_IDX; i<=END_IDX; i++)); do
  if [[ -z "$prev_jobid" ]]; then
    jobid=$(sbatch --parsable --array="$i" "$RUN_SH")
  else
    jobid=$(sbatch --parsable --dependency="afterany:${prev_jobid}" --array="$i" "$RUN_SH")
  fi
  echo "Submitted index $i as job $jobid"
  prev_jobid="$jobid"
done
 
