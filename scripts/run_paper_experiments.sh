#!/usr/bin/env bash
# Train and evaluate every configuration reported in the paper (3 seeds each).
# Usage: bash scripts/run_paper_experiments.sh [sets...]   default: 4 5 6 7
#   4, 5, 6, 7  the configurations of the corresponding paper table
#   core        only what the ordinal conclusions rest on (45 runs): the RT-DETR-L focal-loss
#               baseline, and for YOLOv8l and RT-DETR-L psi in {0.1, 0.3, 0.5} with K=1,
#               psi=0.5 with K=2, and every lambda.
#   vfl         RT-DETR-L baseline with Ultralytics' default varifocal loss
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT=${PROJECT:-runs}
SETS=${*:-"4 5 6 7"}

train_eval() {
  python tools/train.py --project "$PROJECT" "$@"
}

for t in $SETS; do
  case $t in
    4) for m in yolov8n yolov8l yolov8x yolo11n yolo11l yolo11x rtdetr-l rtdetr-x; do
         train_eval --model "$m.pt"
       done ;;
    5) for m in yolov8l rtdetr-l; do
         for psi in 0.1 0.3 0.5 1.0 2.0; do
           train_eval --model "$m.pt" --sigma "$psi" --k_neighbors 1
         done
       done ;;
    6) for m in yolov8l rtdetr-l; do
         train_eval --model "$m.pt" --sigma 0.5 --k_neighbors 2   # K=1 is the psi=0.5 row of Table 3
       done ;;
    7) for m in yolov8l rtdetr-l; do
         for lam in 0.05 0.1 0.2; do
           train_eval --model "$m.pt" --alpha "$lam" --k_neighbors 0
         done
       done ;;
    core) train_eval --model rtdetr-l.pt
          for m in yolov8l rtdetr-l; do
            for psi in 0.1 0.3 0.5; do
              train_eval --model "$m.pt" --sigma "$psi" --k_neighbors 1
            done
            train_eval --model "$m.pt" --sigma 0.5 --k_neighbors 2
            for lam in 0.05 0.1 0.2; do
              train_eval --model "$m.pt" --alpha "$lam" --k_neighbors 0
            done
          done ;;
    vfl) train_eval --model rtdetr-l.pt --rtdetr_default_loss ;;
    *) echo "Unknown set $t" >&2; exit 1 ;;
  esac
done

# Evaluate every run that has weights but no evaluation yet
for run in "$PROJECT"/*/*/; do
  if compgen -G "$run/training*/weights/best.pt" > /dev/null && ! compgen -G "$run/validation/val_*/ordinal_metrics.json" > /dev/null; then
    python tools/evaluate.py --run_dir "$run"
  fi
done

python tools/aggregate_results.py --results "$PROJECT"
