# llava-work/scripts/run_baseline_experiments.sh
#!/bin/bash

# Usage: bash run_baseline_experiments.sh
# Runs preflight → VQA eval → Captioning eval, fully logged.
# Change MODEL_PATH for compression experiments in Weeks 4-7.

set -e

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
DRIVE="/content/drive/MyDrive/vlm_compression"
SCRIPTS="/content/compression-multimodal-study/llava-work/scripts"
LOG_FILE="$DRIVE/logs/run_$TIMESTAMP.log"
MODEL_PATH="llava-hf/llava-1.5-7b-hf"   # ← change this for compression runs

mkdir -p "$DRIVE/logs"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "========================================"
echo "  BASELINE EVALUATION"
echo "  Model:   $MODEL_PATH"
echo "  Started: $(date)"
echo "  Log:     $LOG_FILE"
echo "========================================"

# Step 1: Preflight
echo -e "\n[1/3] Preflight check..."
python "$SCRIPTS/preflight_check.py"

# Step 2: VQA
echo -e "\n[2/3] VQA Evaluation (~2 hours)..."
python "$SCRIPTS/evaluate_vqa.py" \
    --model  "$MODEL_PATH" \
    --data   "$DRIVE/data/vqa_val_5k" \
    --output "$DRIVE/results/baseline_vqa.json"

echo "  ✅ VQA done: $(date)"

# Step 3: Captioning
echo -e "\n[3/3] Captioning Evaluation (~2.5 hours)..."
python "$SCRIPTS/evaluate_captioning.py" \
    --model  "$MODEL_PATH" \
    --data   "$DRIVE/data/coco_val_5k" \
    --output "$DRIVE/results/baseline_captioning.json"

echo "  ✅ Captioning done: $(date)"

echo -e "\n========================================"
echo "  ✅ ALL DONE"
echo "  Finished: $(date)"
echo "  Results: $DRIVE/results/"
echo "========================================"