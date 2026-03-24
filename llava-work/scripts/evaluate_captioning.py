"""
Image Captioning Evaluation Script for LLaVA (Production Version with Error Handling)

This script evaluates LLaVA on image captioning with:
- Automatic error recovery
- Checkpoint saving every 500 samples
- Resume capability
- Detailed logging

Usage:
    python evaluate_captioning.py --max-samples 10          # Test on 10 samples
    python evaluate_captioning.py                            # Full evaluation (5000 samples)
    python evaluate_captioning.py --resume checkpoint.json   # Resume from checkpoint
"""
# PATH FIX — evaluate_captioning.py and evaluate_vqa.py
# =========================================================
# THE BUG:
#   Function default:  data_path = "../../shared/data/coco_val_5k"
#                                   ↑ This is a LOCAL relative path
#                                     It doesn't exist on Colab
#
# THE FIX:
#   Function default:  data_path = "/content/drive/MyDrive/vlm_compression/data/coco_val_5k"
#                                   ↑ This is the actual Drive path on Colab
#
# BOTH scripts had this same bug in the function signature defaults.
# Fix both files below and replace them in your repo.
# =========================================================


# ─────────────────────────────────────────────────────────
# FIXED: llava-work/scripts/evaluate_captioning.py
# ─────────────────────────────────────────────────────────

"""
llava-work/scripts/evaluate_captioning.py
Image Captioning Evaluation for LLaVA-1.5-7B.
Written locally. Runs on Colab Pro.
Metrics: BLEU-1/2/3/4, CIDEr, SPICE
"""

import torch
from transformers import LlavaForConditionalGeneration, AutoProcessor
from datasets import load_from_disk
from tqdm import tqdm
import json, argparse, os, sys
from datetime import datetime
from pycocoevalcap.bleu.bleu   import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice


DRIVE = "/content/drive/MyDrive/vlm_compression"


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def compute_metrics(gts: dict, res: dict) -> dict:
    scores = {}
    for scorer, name in [(Bleu(4),"BLEU"), (Cider(),"CIDEr"), (Spice(),"SPICE")]:
        print(f"  Computing {name}...")
        score, _ = scorer.compute_score(gts, res)
        if name == "BLEU":
            for i, s in enumerate(score, 1):
                scores[f"BLEU-{i}"] = s
        else:
            scores[name] = score
    return scores


def evaluate_captioning(
    model_path:       str = "llava-hf/llava-1.5-7b-hf",
    data_path:        str = f"{DRIVE}/data/coco_val_5k",       # ← FIXED (was ../../shared/...)
    output_file:      str = f"{DRIVE}/results/baseline_captioning.json",  # ← FIXED
    max_samples:      int = None,
    checkpoint_every: int = 500,
) -> dict:

    print("=" * 70)
    print("IMAGE CAPTIONING EVALUATION — LLaVA-1.5-7B")
    print("=" * 70)

    # ── Verify dataset path exists before loading model ────────────────
    # (saves waiting 1 min for model load only to fail on dataset)
    if not os.path.exists(data_path):
        print(f"\n❌ Dataset not found: {data_path}")
        print(f"   Your datasets are at: {DRIVE}/data/")
        print(f"   Available:")
        data_dir = f"{DRIVE}/data"
        if os.path.exists(data_dir):
            for d in os.listdir(data_dir):
                print(f"     {d}")
        else:
            print(f"     {data_dir} does not exist — run download_datasets.py first")
        sys.exit(1)

    # ── 1. Load Model ──────────────────────────────────────────────────
    print(f"\n[1/5] Loading model: {model_path}")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()
    print(f"✓ Model loaded | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ── 2. Load Dataset ────────────────────────────────────────────────
    print(f"\n[2/5] Loading dataset: {data_path}")
    dataset = load_from_disk(data_path)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    print(f"✓ {len(dataset)} samples loaded")

    # ── 3. Inference ───────────────────────────────────────────────────
    print(f"\n[3/5] Generating captions (~2s/sample)...")
    gts, res, all_results, errors = {}, {}, [], []

    for idx, sample in enumerate(tqdm(dataset, desc="Captioning eval")):
        try:
            image = sample['image']

            if 'captions' in sample:
                captions_gt = sample['captions']
            elif 'caption' in sample:
                c = sample['caption']
                captions_gt = c if isinstance(c, list) else [c]
            else:
                errors.append({"index": idx, "error": "no caption field"})
                continue

            prompt = "USER: <image>\nDescribe this image in detail.\nASSISTANT:"
            inputs = processor(prompt, image, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=100, do_sample=False)

            caption_pred = processor.decode(out[0], skip_special_tokens=True)
            if "ASSISTANT:" in caption_pred:
                caption_pred = caption_pred.split("ASSISTANT:")[-1].strip()

            gts[idx] = captions_gt
            res[idx] = [caption_pred]
            all_results.append({
                "index":                 idx,
                "captions_ground_truth": captions_gt,
                "caption_predicted":     caption_pred
            })

            if (idx + 1) % checkpoint_every == 0:
                ckpt = output_file.replace('.json', f'_ckpt_{idx+1}.json')
                save_json({"processed": idx+1, "predictions": all_results}, ckpt)
                print(f"\n  💾 Checkpoint @ {idx+1} samples")

        except Exception as e:
            errors.append({"index": idx, "error": str(e)})
            print(f"\n  ⚠ Error @ {idx}: {e} — skipping")
            continue

    # ── 4. Metrics ─────────────────────────────────────────────────────
    print(f"\n[4/5] Computing metrics ({len(gts)} samples)...")
    scores = compute_metrics(gts, res)
    print(f"\n  Scores:")
    for k, v in scores.items():
        print(f"    {k:<10}: {v:.4f}")
    print(f"  Errors skipped: {len(errors)}")

    # ── 5. Save ────────────────────────────────────────────────────────
    print(f"\n[5/5] Saving → {output_file}")
    save_json({
        "model":       model_path,
        "dataset":     data_path,
        "timestamp":   datetime.now().isoformat(),
        "num_samples": len(gts),
        "num_errors":  len(errors),
        "scores":      scores,
        "errors":      errors,
        "predictions": all_results
    }, output_file)
    print(f"✓ Saved to Google Drive\n")
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",        default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--data",         default=f"{DRIVE}/data/coco_val_5k")
    p.add_argument("--output",       default=f"{DRIVE}/results/baseline_captioning.json")
    p.add_argument("--max-samples",  type=int, default=None)
    args = p.parse_args()

    scores = evaluate_captioning(
        model_path=args.model,
        data_path=args.data,
        output_file=args.output,
        max_samples=args.max_samples,
    )
    print("\nFinal captioning scores:")
    for k, v in scores.items():
        print(f"  {k}: {v:.4f}")


# ─────────────────────────────────────────────────────────
# FIXED: llava-work/scripts/evaluate_vqa.py
# (same bug, same fix — shown for completeness)
# ─────────────────────────────────────────────────────────

"""
llava-work/scripts/evaluate_vqa.py
VQA Evaluation for LLaVA-1.5-7B.
Written locally. Runs on Colab Pro.
"""

import torch
from transformers import LlavaForConditionalGeneration, AutoProcessor
from datasets import load_from_disk
from tqdm import tqdm
import json, argparse, os, sys
from datetime import datetime


DRIVE = "/content/drive/MyDrive/vlm_compression"


def save_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def evaluate_vqa(
    model_path:       str = "llava-hf/llava-1.5-7b-hf",
    data_path:        str = f"{DRIVE}/data/vqa_val_5k",          # ← FIXED
    output_file:      str = f"{DRIVE}/results/baseline_vqa.json", # ← FIXED
    max_samples:      int = None,
    checkpoint_every: int = 500,
) -> float:

    print("=" * 70)
    print("VQA EVALUATION — LLaVA-1.5-7B")
    print("=" * 70)

    # ── Verify dataset path before loading model ───────────────────────
    if not os.path.exists(data_path):
        print(f"\n❌ Dataset not found: {data_path}")
        print(f"   Your datasets are at: {DRIVE}/data/")
        data_dir = f"{DRIVE}/data"
        if os.path.exists(data_dir):
            print(f"   Available:")
            for d in os.listdir(data_dir):
                print(f"     {d}")
        else:
            print(f"   Run download_datasets.py first")
        sys.exit(1)

    # ── 1. Load Model ──────────────────────────────────────────────────
    print(f"\n[1/5] Loading model: {model_path}")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()
    print(f"✓ Model loaded | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ── 2. Load Dataset ────────────────────────────────────────────────
    print(f"\n[2/5] Loading dataset: {data_path}")
    dataset = load_from_disk(data_path)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    print(f"✓ {len(dataset)} samples loaded")

    # ── 3. Inference ───────────────────────────────────────────────────
    print(f"\n[3/5] Running inference (~1.5s/sample)...")
    results, errors = [], []
    correct = total = 0

    for idx, sample in enumerate(tqdm(dataset, desc="VQA eval")):
        try:
            image     = sample['image']
            question  = sample['question']
            answer_gt = (sample.get('multiple_choice_answer')
                         or sample.get('answer', ''))

            prompt = f"USER: <image>\n{question}\nASSISTANT:"
            inputs = processor(prompt, image, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=50, do_sample=False)

            answer_pred = processor.decode(output[0], skip_special_tokens=True)
            if "ASSISTANT:" in answer_pred:
                answer_pred = answer_pred.split("ASSISTANT:")[-1].strip()

            is_correct = answer_pred.lower().strip() == answer_gt.lower().strip()
            correct += int(is_correct)
            total   += 1

            results.append({
                "index":               idx,
                "question":            question,
                "answer_ground_truth": answer_gt,
                "answer_predicted":    answer_pred,
                "correct":             is_correct
            })

            if (idx + 1) % checkpoint_every == 0:
                ckpt = output_file.replace('.json', f'_ckpt_{idx+1}.json')
                save_json({"partial_accuracy": 100.0*correct/total,
                           "processed": total, "predictions": results}, ckpt)
                print(f"\n  💾 Checkpoint @ {idx+1} | running acc: "
                      f"{100.0*correct/total:.2f}%")

        except Exception as e:
            errors.append({"index": idx, "error": str(e)})
            print(f"\n  ⚠ Error @ {idx}: {e} — skipping")
            continue

    # ── 4. Metrics ─────────────────────────────────────────────────────
    accuracy = 100.0 * correct / total if total else 0.0
    print(f"\n[4/5] Results:")
    print(f"  Total:    {total}")
    print(f"  Correct:  {correct}")
    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  Errors:   {len(errors)}")

    # ── 5. Save ────────────────────────────────────────────────────────
    print(f"\n[5/5] Saving → {output_file}")
    save_json({
        "model":       model_path,
        "dataset":     data_path,
        "timestamp":   datetime.now().isoformat(),
        "num_samples": total,
        "num_errors":  len(errors),
        "correct":     correct,
        "accuracy":    accuracy,
        "errors":      errors,
        "predictions": results
    }, output_file)
    print(f"✓ Saved to Google Drive\n")
    return accuracy


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",       default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--data",        default=f"{DRIVE}/data/vqa_val_5k")
    p.add_argument("--output",      default=f"{DRIVE}/results/baseline_vqa.json")
    p.add_argument("--max-samples", type=int, default=None)
    args = p.parse_args()

    acc = evaluate_vqa(
        model_path=args.model,
        data_path=args.data,
        output_file=args.output,
        max_samples=args.max_samples,
    )
    print(f"\nFinal VQA accuracy: {acc:.2f}%")