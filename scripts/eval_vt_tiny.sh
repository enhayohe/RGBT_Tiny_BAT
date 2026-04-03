#!/usr/bin/env bash
set -euo pipefail

# VT-Tiny-MOT-SOT evaluation helper.
# Usage: ./scripts/eval_vt_tiny.sh [pixel|norm]
#  pixel: standard precision (20px) / success metrics (default)
#  norm : normalized precision / NPR metrics

MODE="${1:-pixel}"
case "$MODE" in
  pixel) NORM_FLAG=false; LABEL="Pixel" ;;
  norm)  NORM_FLAG=true;  LABEL="Normalized" ;;
  *) echo "Unknown mode: $MODE (use pixel|norm)" >&2; exit 1 ;;
esac

ROOT_DIR="/root/BAT"
SCRIPT_SRC="$ROOT_DIR/run_tracker_performance_evaluation.m"
TMP_SCRIPT="$ROOT_DIR/.run_tracker_performance_evaluation_${MODE}.m"

# Ensure evaluator consumes the latest VT-Tiny test outputs.
SRC_RESULTS="$ROOT_DIR/RGBT_workspace/results/VT-Tiny-MOT-SOT/rgbt"
DST_RESULTS="$ROOT_DIR/tracking_results/BAT_tracking_result"

if [ -d "$SRC_RESULTS" ]; then
  mkdir -p "$DST_RESULTS"
  rsync -a --delete "$SRC_RESULTS/" "$DST_RESULTS/"
  echo "[INFO] Synced VT-Tiny results: $SRC_RESULTS -> $DST_RESULTS"
else
  echo "[WARN] Source results not found: $SRC_RESULTS"
fi

# Avoid libgomp warnings from invalid thread env values.
if ! [[ "${OMP_NUM_THREADS:-1}" =~ ^[0-9]+$ ]] || [ "${OMP_NUM_THREADS:-1}" -lt 1 ]; then
  export OMP_NUM_THREADS=1
fi
if ! [[ "${MKL_NUM_THREADS:-1}" =~ ^[0-9]+$ ]] || [ "${MKL_NUM_THREADS:-1}" -lt 1 ]; then
  export MKL_NUM_THREADS=1
fi

# Create a temporary copy with the desired norm_dst flag.
sed -E "s/^norm_dst = .*/norm_dst = ${NORM_FLAG};/" "$SCRIPT_SRC" > "$TMP_SCRIPT"
trap 'rm -f "$TMP_SCRIPT"' EXIT

cd "$ROOT_DIR"
echo "[INFO] Running evaluation ($LABEL precision)..."
octave --quiet --eval "cd('$ROOT_DIR'); run('$TMP_SCRIPT');" || { echo "[ERROR] Octave evaluation failed" >&2; exit 1; }

echo "[INFO] Extracting metrics..."
if [ "$NORM_FLAG" = true ]; then
  octave --quiet --eval "load('tmp_mat/aveSuccessRatePlot_1alg_error_OPE.mat'); curve=squeeze(mean(ave_success_rate_plot,2)); printf('NPR@0.20=%.4f\n', curve(21)); printf('Normalized Precision AUC=%.4f\n', mean(curve));" 
else
  octave --quiet --eval "load('tmp_mat/aveSuccessRatePlot_1alg_error_OPE.mat'); curve=squeeze(mean(ave_success_rate_plot,2)); printf('Precision@20px=%.4f\n', curve(21)); printf('Precision AUC=%.4f\n', mean(curve));" 
fi
octave --quiet --eval "load('tmp_mat/aveSuccessRatePlot_1alg_overlap_OPE.mat'); curve=squeeze(mean(ave_success_rate_plot,2)); printf('Success@0.5=%.4f\n', curve(11)); printf('Success AUC=%.4f\n', mean(curve));"

echo "[INFO] Figures are in res_fig/, mats in tmp_mat/."
