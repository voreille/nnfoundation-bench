#!/usr/bin/env bash
# Faster extraction on an idle host: split each model's samples over several processes per
# GPU (`nnfb-features extract --shard k/n`; organ tasks split by scan), then fit the
# whole-crop and ROI probes of every model in parallel, for TASK and its derived tasks,
# and copy the results to the shared folder. Host only. Resumable: rerun to finish.
#
#   scripts/extract_sharded.sh totalseg_ct_organs curia2_3p 2>&1 | tee outputs/logs/sharded.log
#
# Arguments: TASK, then the models to extract (none: probes only).
# Settings (environment variables):
#   GPUS="0 1"        GPUs to use
#   PER_GPU=4         extract processes per GPU and model
#   THREADS=8         CPU threads per process (OMP / MKL / torch)
#   PROBE_MODELS="dinov2 dinov2_3p curia curia_3p curia2 curia2_3p"
#                     models to probe (probes that already have results are skipped)
#   SHARED=/home/shared/nnfoundation-bench/results/lluis   ("" skips the copy)
set -uo pipefail

TASK=${1:?usage: extract_sharded.sh TASK [MODEL...]}
shift
MODELS=("$@")
GPUS=${GPUS:-"0 1"}
PER_GPU=${PER_GPU:-4}
THREADS=${THREADS:-8}
PROBE_MODELS=${PROBE_MODELS:-"dinov2 dinov2_3p curia curia_3p curia2 curia2_3p"}
SHARED=${SHARED-/home/shared/nnfoundation-bench/results/lluis}
POOLINGS=(--pooling mean --pooling roi_mean)

cd "$(dirname "$0")/.."
: "${NNFB_DATA_DIR:?set NNFB_DATA_DIR (the shared data root)}"
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
read -ra GPU_LIST <<< "$GPUS"
N=$((PER_GPU * ${#GPU_LIST[@]}))
LOGS=outputs/logs/$TASK
mkdir -p "$LOGS"
FAILED=0

tasks_of() {  # TASK and the tasks that reuse its features
  echo "$1"
  case $1 in
    hecktor22_rfs_ct | hecktor22_rfs_pet | totalseg_*_organs) echo "${1}_official" ;;
    stoic_severe) echo stoic_covid ;;  # same 2000 scans: its feature folders are links
  esac
}

probe_kind() {  # survival tasks fit Cox probes (D46)
  case $1 in upenn_os_* | hecktor22_rfs_*) echo cox ;; *) echo logreg ;; esac
}

has_results() {
  compgen -G "outputs/results/$1/${2}_frozen_${3}_$(probe_kind "$1")/fold*/metrics.json" > /dev/null
}

for model in "${MODELS[@]}"; do
  echo "== extract $TASK / $model: $N processes ($(date '+%a %H:%M'))"
  pids=()
  for k in $(seq 1 "$N"); do
    gpu=${GPU_LIST[$(((k - 1) % ${#GPU_LIST[@]}))]}
    uv run nnfb-features extract "$TASK" --model "$model" --device "cuda:$gpu" --shard "$k/$N" \
      > "$LOGS/features_${model}_shard${k}of${N}.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "   FAILED shard $((i + 1))/$N ($LOGS/features_${model}_shard$((i + 1))of${N}.log)"; FAILED=1; }
  done
  # Check: a plain extract finds nothing left to do (and finishes any gap).
  uv run nnfb-features extract "$TASK" --model "$model" --device "cuda:${GPU_LIST[0]}" \
    >> "$LOGS/features_$model.log" 2>&1 || { echo "   FAILED extract $TASK / $model"; FAILED=1; }
  grep "cases to extract" "$LOGS/features_$model.log" | tail -1 | sed 's/.* - /   /'
done

echo "== probes ($(date '+%a %H:%M'))"
if [[ $TASK == stoic_severe ]]; then
  for model in $PROBE_MODELS; do
    dst=$NNFB_DATA_DIR/processed/stoic_covid/features/$model
    [[ -e $dst || ! -d $NNFB_DATA_DIR/processed/stoic_severe/features/$model ]] \
      || ln -s "../../stoic_severe/features/$model" "$dst"
  done
fi
pids=() names=()
for task in $(tasks_of "$TASK"); do
  for model in $PROBE_MODELS; do
    if has_results "$task" "$model" mean && has_results "$task" "$model" roi_mean; then
      echo "   probe $task / $model: done already"
      continue
    fi
    echo "   probe $task / $model"
    uv run nnfb-features probe "$task" --model "$model" "${POOLINGS[@]}" \
      >> "outputs/logs/$task/probe_$model.log" 2>&1 &
    pids+=($!) names+=("$task/$model")
  done
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "   FAILED probe ${names[$i]}"; FAILED=1; }
done
echo "== probes done ($(date '+%a %H:%M'))"

if [[ -n $SHARED ]]; then
  umask 002
  for task in $(tasks_of "$TASK"); do
    rsync -a --no-owner --chmod=Dg+rwxs,Fg+rw "outputs/results/$task" "$SHARED/" \
      && echo "   copied $task to $SHARED" || FAILED=1
  done
fi
exit $FAILED
