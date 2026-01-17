#!/usr/bin/env bash
set -euo pipefail

RUN_SH="${1:-runarray.sh}"          # path to your slurm script
CONFIGS="${2:-configs.tsv}"    # manifest, one config per line
SLEEP_MIN="${3:-20}"           # minutes between submissions
START_IDX="${4:-0}"            # first index to submit
END_IDX="${5:-}"               # optional last index (inclusive); empty = auto

if [[ ! -f "$RUN_SH" ]]; then
  echo "ERROR: cannot find $RUN_SH" >&2
  exit 1
fi
if [[ ! -f "$CONFIGS" ]]; then
  echo "ERROR: cannot find $CONFIGS" >&2
  exit 1
fi

N=$(wc -l < "$CONFIGS")
LAST=$((N-1))

if [[ -z "${END_IDX}" ]]; then
  END_IDX="$LAST"
fi

if (( START_IDX < 0 || START_IDX > LAST )); then
  echo "ERROR: START_IDX out of range (0..$LAST)" >&2
  exit 1
fi
if (( END_IDX < START_IDX || END_IDX > LAST )); then
  echo "ERROR: END_IDX out of range ($START_IDX..$LAST)" >&2
  exit 1
fi

echo "Submitting indices ${START_IDX}..${END_IDX} from ${CONFIGS} using ${RUN_SH}"
echo "Sleeping ${SLEEP_MIN} minutes between submissions."

for ((i=START_IDX; i<=END_IDX; i++)); do
  echo "[$(date)] Submitting index $i"
  jobid=$(sbatch --parsable --array="$i" "$RUN_SH")
  echo "[$(date)] Submitted job $jobid (task $i). Sleeping..."
  sleep "$((SLEEP_MIN*60))"
done

echo "Done."
 
