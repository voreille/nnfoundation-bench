#!/usr/bin/env bash
# 2D slice encoders (DINOv2, Curia, Curia-2; axial and 3 planes) on every task that lacks
# them, with the two poolings kept for the comparison: whole crop (`mean`) and ROI
# (`roi_mean`). Host only, meant to run unattended (e.g. over a weekend):
#
#   scripts/run_slice_encoders.sh 2>&1 | tee outputs/logs/slice_encoders.log
#
# Per task: extract the six models on two GPUs (three per GPU, one after the other; the
# extract step writes every pooling in one pass and skips cases already done), then probe
# whole crop and ROI. Derived tasks reuse the parent's features and only get probes:
# `<task>_official` (feature link made by `nnfb-data prepare`) and `stoic_covid` (the
# same 2000 scans as `stoic_severe`; its feature folders are linked here).
# A failed extraction or probe is logged and skipped, the run goes on; rerun to retry.
# Probes that already have results are not refitted. Order: the binary and survival
# tasks first, then MRI organs, then CT organs (~71k samples, the longest by far).
#
# Settings (environment variables):
#   GPUS="0 1"           two GPUs: GPU 1 takes the axial models, GPU 2 the 3-plane ones
#   TASKS="..."          override the task list (parents only; derived tasks follow)
#   SHARED=/home/shared/nnfoundation-bench/results/lluis
#                        results are copied there at the end ("" skips the copy)
set -uo pipefail

GPUS=${GPUS:-"0 1"}
TASKS=${TASKS:-"hecktor_hpv_pet_gtvp brats_gbm_t1c brats_gbm_t1n brats_gbm_t2f brats_gbm_t2w
  upenn_os_t1 upenn_os_t1gd upenn_os_t2 upenn_os_flair hecktor22_rfs_ct hecktor22_rfs_pet
  stoic_severe lld_mmri_malignant_dwi totalseg_mri_organs totalseg_ct_organs"}
SHARED=${SHARED-/home/shared/nnfoundation-bench/results/lluis}
POOLINGS=(--pooling mean --pooling roi_mean)
AXIAL=(dinov2 curia curia2)
PLANES=(dinov2_3p curia_3p curia2_3p)

cd "$(dirname "$0")/.."
: "${NNFB_DATA_DIR:?set NNFB_DATA_DIR (the shared data root)}"
PROCESSED=$NNFB_DATA_DIR/processed
read -ra GPU_LIST <<< "$GPUS"
FAILED=()

derived() {  # tasks that reuse TASK's features
  case $1 in
    hecktor22_rfs_ct | hecktor22_rfs_pet | totalseg_*_organs) echo "${1}_official" ;;
    stoic_severe) echo stoic_covid ;;
  esac
}

probe_kind() {  # survival tasks fit Cox probes (D46)
  case $1 in upenn_os_* | hecktor22_rfs_*) echo cox ;; *) echo logreg ;; esac
}

models_for() {  # LLD DWI only misses DINOv2 3 planes (features already extracted)
  if [[ $1 == lld_mmri_malignant_dwi ]]; then echo dinov2_3p; else echo "${AXIAL[*]} ${PLANES[*]}"; fi
}

extract_queue() {  # extract models one after the other on one GPU
  local task=$1 gpu=$2; shift 2
  for model in "$@"; do
    echo "   extract $task / $model on cuda:$gpu"
    if ! uv run nnfb-features extract "$task" --model "$model" --device "cuda:$gpu" \
        >> "outputs/logs/$task/features_$model.log" 2>&1; then
      echo "   FAILED extract $task / $model (outputs/logs/$task/features_$model.log)"
      echo "$task/$model" >> "outputs/logs/slice_encoders_failed_extract.txt"
    fi
  done
}

has_results() {  # any metrics.json for this task / model / pooling
  compgen -G "outputs/results/$1/${2}_frozen_${3}_$(probe_kind "$1")/fold*/metrics.json" > /dev/null
}

probe_task() {
  local task=$1 model=$2
  if has_results "$task" "$model" mean && has_results "$task" "$model" roi_mean; then
    echo "   probe $task / $model: done already"
    return
  fi
  echo "   probe $task / $model"
  uv run nnfb-features probe "$task" --model "$model" "${POOLINGS[@]}" \
    >> "outputs/logs/$task/probe_$model.log" 2>&1 \
    || { echo "   FAILED probe $task / $model"; FAILED+=("probe $task/$model"); }
}

rm -f outputs/logs/slice_encoders_failed_extract.txt
for task in $TASKS; do
  echo "== $task ($(date '+%a %H:%M'))"
  mkdir -p "outputs/logs/$task"
  read -ra MODELS <<< "$(models_for "$task")"
  if [[ $task == lld_mmri_malignant_dwi ]]; then
    extract_queue "$task" "${GPU_LIST[0]}" "${MODELS[@]}"
  else
    extract_queue "$task" "${GPU_LIST[0]}" "${AXIAL[@]}" &
    extract_queue "$task" "${GPU_LIST[1]:-${GPU_LIST[0]}}" "${PLANES[@]}" &
    wait
  fi
  for model in "${MODELS[@]}"; do
    probe_task "$task" "$model"
  done
  for sub in $(derived "$task"); do
    mkdir -p "outputs/logs/$sub"
    if [[ $sub == stoic_covid ]]; then
      for model in "${MODELS[@]}"; do
        dst=$PROCESSED/stoic_covid/features/$model
        [[ -e $dst ]] || ln -s "../../stoic_severe/features/$model" "$dst"
      done
    fi
    for model in "${MODELS[@]}"; do
      probe_task "$sub" "$model"
    done
  done
done

if [[ -n $SHARED ]]; then
  echo "== Copy results to $SHARED"
  umask 002
  rsync -a --no-owner --chmod=Dg+rwxs,Fg+rw outputs/results/ "$SHARED"/ \
    || FAILED+=("copy to $SHARED")
fi

echo "== Finished $(date '+%a %H:%M')"
if [[ -s outputs/logs/slice_encoders_failed_extract.txt ]]; then
  echo "Failed extractions:"; sed 's/^/  /' outputs/logs/slice_encoders_failed_extract.txt
fi
for f in "${FAILED[@]}"; do echo "FAILED: $f"; done
[[ ${#FAILED[@]} -eq 0 && ! -s outputs/logs/slice_encoders_failed_extract.txt ]]
