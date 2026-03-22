#!/bin/bash

# Master script to run baseline experiments with full logging

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="../logs"
mkdir -p $LOG_DIR

LOG_FILE="$LOG_DIR/baseline_run_$TIMESTAMP.log"

echo "=========================================="
echo "BASELINE EVALUATION RUN"
echo "Started: $(date)"
echo "Log file: $LOG_FILE"
echo "=========================================="

# Redirect all output to log file AND console
exec > >(tee -a "$LOG_FILE") 2>&1

# Activate environment
source ../../compression_env/bin/activate

# Run preflight check
echo -e "\n[PREFLIGHT CHECK]"
python preflight_check.py

if [ $? -ne 0 ]; then
    echo "❌ Preflight check failed. Aborting."
    exit 1
fi

# Run VQA evaluation
echo -e "\n=========================================="
echo "[1/2] VQA EVALUATION"
echo "=========================================="
echo "Started: $(date)"

python evaluate_vqa.py \
    --model "llava-hf/llava-1.5-7b-hf" \
    --data "../../shared/data/vqa_val_5k" \
    --output "../results/baseline_vqa.json"

VQA_EXIT_CODE=$?

if [ $VQA_EXIT_CODE -eq 0 ]; then
    echo "✅ VQA evaluation completed successfully"
    echo "Finished: $(date)"
else
    echo "❌ VQA evaluation failed with exit code $VQA_EXIT_CODE"
    exit 1
fi

# Run Captioning evaluation
echo -e "\n=========================================="
echo "[2/2] CAPTIONING EVALUATION"
echo "=========================================="
echo "Started: $(date)"

python evaluate_captioning.py \
    --model "llava-hf/llava-1.5-7b-hf" \
    --data "../../shared/data/coco_val_5k" \
    --output "../results/baseline_captioning.json"

CAP_EXIT_CODE=$?

if [ $CAP_EXIT_CODE -eq 0 ]; then
    echo "✅ Captioning evaluation completed successfully"
    echo "Finished: $(date)"
else
    echo "❌ Captioning evaluation failed with exit code $CAP_EXIT_CODE"
    exit 1
fi

# Final summary
echo -e "\n=========================================="
echo "BASELINE EVALUATION COMPLETE"
echo "=========================================="
echo "Finished: $(date)"
echo "Log saved to: $LOG_FILE"
echo ""
echo "Results:"
echo "  VQA:        ../results/baseline_vqa.json"
echo "  Captioning: ../results/baseline_captioning.json"
echo "=========================================="