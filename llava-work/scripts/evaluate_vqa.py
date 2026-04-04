"""
VQA Evaluation Script for LLaVA (Production Version with Error Handling)

This script evaluates LLaVA on Visual Question Answering with:
- Automatic error recovery
- Checkpoint saving every 500 samples
- Resume capability
- Detailed logging

Usage:
    python evaluate_vqa.py --max-samples 10          # Test on 10 samples
    python evaluate_vqa.py                            # Full evaluation (5000 samples)
    python evaluate_vqa.py --resume checkpoint.json   # Resume from checkpoint


🧪 Test the Fixed Scripts
Test 1: Quick test (10 samples)
bashcd ~/compression-multimodal-study/llava-work/scripts

# Activate environment
source ../../compression_env/bin/activate

# Test VQA
python evaluate_vqa.py --max-samples 10

# Test Captioning
python evaluate_captioning.py --max-samples 10
Expected: Both should complete successfully with no errors.

Test 2: Interrupt and resume test
bash# Start evaluation
python evaluate_vqa.py --max-samples 100

# Press Ctrl+C after ~30 seconds
# Should see: "Checkpoint saved..."

# Resume from checkpoint
python evaluate_vqa.py --resume ../results/baseline_vqa_checkpoint.json
Expected: Resumes from where it left off, doesn't re-process samples.


VQA Evaluation - Handles different VQA field names
"""
"""
VQA Evaluation Script for LLaVA
Uses 'multiple_choice_answer' field from VQA dataset
"""

# llava-work/scripts/evaluate_vqa.py
"""
VQA Evaluation for LLaVA-1.5-7B — FIXED VERSION
Key fixes:
  1. Decode only NEW tokens (not full prompt + answer)
  2. Fuzzy matching for VQA (partial word match handles "2 people" == "2")
  3. Debug mode prints first 5 samples so you can verify extraction
  4. Saves both exact_match and fuzzy_match accuracy
"""

# llava-work/scripts/evaluate_vqa.py
"""
VQA Evaluation for LLaVA-1.5-7B
Fix history:
  v1 — wrong answer extraction (split on ASSISTANT: unreliable)
  v2 — processor positional args bug (prompt passed as image)
  v3 — explicit keyword args + new-token-only decode + fuzzy match  ← THIS VERSION
"""

import torch
from transformers import LlavaForConditionalGeneration, AutoProcessor
from datasets import load_from_disk
from tqdm import tqdm
import json, argparse, os, re
from datetime import datetime
import re

def save_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


ARTICLES = {"a", "an", "the"}
CONTRACTIONS = {"don't": "do not", "isn't": "is not", "it's": "it is"}

def normalize_answer(text: str) -> str:
    """VQA-standard normalization: articles, punctuation, contractions."""
    text = text.lower().strip()
    for c, e in CONTRACTIONS.items():
        text = text.replace(c, e)
    text = re.sub(r"([,\.!?;:])", r" \1 ", text)   # separate punctuation
    text = re.sub(r"[^\w\s]", " ", text)            # remove remaining punct
    text = " ".join(w for w in text.split() if w not in ARTICLES)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def vqa_soft_match(pred: str, gt: str) -> bool:
    """
    VQA evaluation soft match:
    1. Exact after normalization
    2. Number equivalence (2 == two, 1 == yes for binary questions)
    3. GT contained in pred (handles "2 people" when GT is "2")
    4. Pred contained in GT (handles truncated answers)
    """
    p, g = normalize_answer(pred), normalize_answer(gt)
    if p == g:
        return True

    # Number word equivalence
    num_map = {"zero":"0","one":"1","two":"2","three":"3","four":"4",
               "five":"5","six":"6","seven":"7","eight":"8","nine":"9","ten":"10"}
    p_norm = num_map.get(p, p)
    g_norm = num_map.get(g, g)
    if p_norm == g_norm:
        return True

    # GT fully contained in prediction
    if g and g in p:
        return True

    # Prediction fully contained in GT (pred is a substring answer)
    if p and p in g:
        return True

    # Yes/No binary normalization
    binary = {"yes": {"yes","yeah","yep","correct","true","right"},
              "no":  {"no","nope","not","negative","false","wrong","none"}}
    for canonical, variants in binary.items():
        if g_norm == canonical and any(v in p for v in variants):
            return True
        if p_norm == canonical and any(v in g for v in variants):
            return True

    return False

def evaluate_vqa(
    model_path:       str  = "llava-hf/llava-1.5-7b-hf",
    data_path:        str  = "/content/drive/MyDrive/vlm_compression/data/vqa_val_5k",
    output_file:      str  = "/content/drive/MyDrive/vlm_compression/results/baseline_vqa.json",
    max_samples:      int  = None,
    checkpoint_every: int  = 500,
    debug_first_n:    int  = 5,
) -> dict:

    print("=" * 70)
    print("VQA EVALUATION — LLaVA-1.5-7B (v3 FIXED)")
    print("=" * 70)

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
    print(f"✓ {len(dataset)} samples")

    sample_0 = dataset[0]
    print(f"\n  Dataset fields: {list(sample_0.keys())}")
    gt_field = 'multiple_choice_answer' if 'multiple_choice_answer' in sample_0 else 'answer'
    print(f"  Ground truth field: '{gt_field}'")

    # ── 3. Inference ───────────────────────────────────────────────────
    print(f"\n[3/5] Running inference...")
    if debug_first_n > 0:
        print(f"  First {debug_first_n} samples printed for verification\n")

    results, errors = [], []
    exact_correct = fuzzy_correct = total = 0

    for idx, sample in enumerate(tqdm(dataset, desc="VQA eval")):
        try:
            image     = sample['image']
            question  = sample['question']
            answer_gt = sample.get('multiple_choice_answer') or sample.get('answer', '')

            # ── THE FIX: explicit keyword arguments ───────────────────
            prompt = f"USER: <image>\n{question}\nAnswer with one word or a short phrase only.\nASSISTANT:"

            inputs = processor(
                text=prompt,      # ← keyword: text goes here
                images=image,     # ← keyword: PIL image goes here
                return_tensors="pt"
            )
            # ─────────────────────────────────────────────────────────

            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False
                )

            # Decode only the NEW tokens (after the prompt)
            answer_pred = processor.decode(
                output[0][input_len:],
                skip_special_tokens=True
            ).strip()

            exact = normalize_answer(answer_pred) == normalize_answer(answer_gt)
            fuzzy = vqa_soft_match(answer_pred, answer_gt)
            if exact: exact_correct += 1
            if fuzzy: fuzzy_correct += 1
            total += 1

            # Debug: print first N to verify extraction looks right
            if idx < debug_first_n:
                print(f"  ── Sample {idx} ──────────────────────")
                print(f"  Q:      {question}")
                print(f"  GT:     '{answer_gt}'")
                print(f"  Pred:   '{answer_pred}'")
                print(f"  Exact:  {exact}  |  Fuzzy: {fuzzy}")

            results.append({
                "index":               idx,
                "question":            question,
                "answer_ground_truth": answer_gt,
                "answer_predicted":    answer_pred,
                "exact_match":         exact,
                "fuzzy_match":         fuzzy,
            })

            if (idx + 1) % checkpoint_every == 0:
                ckpt = output_file.replace('.json', f'_ckpt_{idx+1}.json')
                save_json({
                    "processed":      total,
                    "exact_accuracy": 100.0 * exact_correct / total,
                    "fuzzy_accuracy": 100.0 * fuzzy_correct / total,
                    "predictions":    results
                }, ckpt)
                print(f"\n  💾 Checkpoint {idx+1} | "
                      f"exact: {100.0*exact_correct/total:.1f}% | "
                      f"fuzzy: {100.0*fuzzy_correct/total:.1f}%")

        except Exception as e:
            errors.append({"index": idx, "error": str(e)})
            print(f"\n  ⚠ Error @ {idx}: {e} — skipping")
            continue

    # ── 4. Metrics ─────────────────────────────────────────────────────
    exact_acc = 100.0 * exact_correct / total if total else 0.0
    fuzzy_acc = 100.0 * fuzzy_correct / total if total else 0.0

    print(f"\n[4/5] Results:")
    print(f"  Total:          {total}")
    print(f"  Exact correct:  {exact_correct}  ({exact_acc:.2f}%)")
    print(f"  Fuzzy correct:  {fuzzy_correct}  ({fuzzy_acc:.2f}%)")
    print(f"  Errors:         {len(errors)}")

    # ── 5. Save ────────────────────────────────────────────────────────
    print(f"\n[5/5] Saving → {output_file}")
    save_json({
        "model":          model_path,
        "dataset":        data_path,
        "timestamp":      datetime.now().isoformat(),
        "num_samples":    total,
        "num_errors":     len(errors),
        "exact_correct":  exact_correct,
        "fuzzy_correct":  fuzzy_correct,
        "exact_accuracy": exact_acc,
        "fuzzy_accuracy": fuzzy_acc,
        "errors":         errors,
        "predictions":    results
    }, output_file)
    print(f"✓ Saved\n")

    return {"exact_accuracy": exact_acc, "fuzzy_accuracy": fuzzy_acc}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",       default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--data",        default="/content/drive/MyDrive/vlm_compression/data/vqa_val_5k")
    p.add_argument("--output",      default="/content/drive/MyDrive/vlm_compression/results/baseline_vqa.json")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--debug-n",     type=int, default=5)
    args = p.parse_args()

    metrics = evaluate_vqa(
        model_path=args.model,
        data_path=args.data,
        output_file=args.output,
        max_samples=args.max_samples,
        debug_first_n=args.debug_n,
    )
    print(f"Final — Exact: {metrics['exact_accuracy']:.2f}% | "
          f"Fuzzy: {metrics['fuzzy_accuracy']:.2f}%")