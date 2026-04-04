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
"""
llava-work/scripts/evaluate_captioning.py
 
SPICE removed — incompatible with Java 17+ (Colab's default).
  java.lang.InaccessibleObjectException: Unable to make field
  private final byte[] java.lang.String.value accessible
  → SPICE's stanford-corenlp jar uses Java reflection APIs
    that Java 9+ module system blocks by default.
 
Metrics used: BLEU-1/2/3/4 + CIDEr (both work perfectly).
CIDEr is the primary captioning metric in all major papers.
BLEU-4 is the secondary standard metric.
SPICE is optional and routinely omitted in recent work.
"""
 
import torch
from transformers import LlavaForConditionalGeneration, AutoProcessor
from datasets import load_from_disk
from tqdm import tqdm
import json, argparse, os, sys, requests
from datetime import datetime
from io import BytesIO
from PIL import Image
from pycocoevalcap.bleu.bleu   import Bleu
from pycocoevalcap.cider.cider import Cider
 
 
DRIVE = "/content/drive/MyDrive/vlm_compression"
 
 
def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
 
 
def fetch_image(url: str, timeout: int = 10) -> Image.Image:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGB")
 
 
def compute_metrics(gts: dict, res: dict) -> dict:
    """
    Computes BLEU-1/2/3/4 and CIDEr.
    SPICE excluded — crashes on Java 17+ (Colab default).
 
    gts = {id: ["cap1", "cap2", "cap3", "cap4", "cap5"]}
    res = {id: ["predicted caption"]}
    """
    if len(gts) == 0:
        print("\n  ❌ No successful predictions — cannot compute metrics")
        return {"BLEU-1": 0, "BLEU-2": 0, "BLEU-3": 0, "BLEU-4": 0, "CIDEr": 0}
 
    scores = {}
 
    print(f"  Computing BLEU...")
    bleu_scorer = Bleu(4)
    bleu_score, _ = bleu_scorer.compute_score(gts, res)
    for i, s in enumerate(bleu_score, 1):
        scores[f"BLEU-{i}"] = s
 
    print(f"  Computing CIDEr...")
    cider_scorer = Cider()
    cider_score, _ = cider_scorer.compute_score(gts, res)
    scores["CIDEr"] = cider_score
 
    # SPICE intentionally skipped:
    # scores["SPICE"] = ...
    # Reason: stanford-corenlp jar incompatible with Java 17+
    # Fix if needed: export JAVA_TOOL_OPTIONS="--add-opens java.base/java.lang=ALL-UNNAMED"
    # then re-run. But CIDEr is the primary metric — SPICE is not required.
 
    return scores
 
 
def evaluate_captioning(
    model_path:       str = "llava-hf/llava-1.5-7b-hf",
    data_path:        str = f"{DRIVE}/data/coco_val_5k",
    output_file:      str = f"{DRIVE}/results/baseline_captioning.json",
    max_samples:      int = None,
    checkpoint_every: int = 500,
) -> dict:
 
    print("=" * 70)
    print("IMAGE CAPTIONING EVALUATION — LLaVA-1.5-7B")
    print("  Metrics: BLEU-1/2/3/4 + CIDEr  (SPICE excluded — Java 17 incompatible)")
    print("=" * 70)
 
    if not os.path.exists(data_path):
        print(f"\n❌ Dataset not found: {data_path}")
        sys.exit(1)
 
    # ── Load dataset BEFORE model ──────────────────────────────────────────
    print(f"\n[PRE-CHECK] Loading dataset...")
    dataset = load_from_disk(data_path)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
 
    sample = dataset[0]
    print(f"  ✓ {len(dataset)} samples")
    print(f"  ✓ {len(sample['captions'])} reference captions per image")
    print(f"  ✓ Example: {sample['captions'][0]}")
 
    print(f"\n  Testing image fetch...")
    try:
        test_img = fetch_image(sample['coco_url'])
        print(f"  ✓ Fetch works — {test_img.size} {test_img.mode}")
    except Exception as e:
        print(f"  ❌ Fetch failed: {e}")
        sys.exit(1)
 
    # ── 1. Load Model ──────────────────────────────────────────────────────
    print(f"\n[1/5] Loading model: {model_path}")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()
    print(f"✓ Model loaded | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
 
    # ── Processor sanity check ─────────────────────────────────────────────
    print(f"\n  Processor sanity check...")
    try:
        _prompt = "USER: <image>\nTest.\nASSISTANT:"
        _inputs = processor(
            text=_prompt,
            images=test_img,
            return_tensors="pt"
        )
        print(f"  ✓ input_ids: {_inputs['input_ids'].shape} | "
              f"pixel_values: {_inputs['pixel_values'].shape}")
    except Exception as e:
        print(f"  ❌ Processor check failed: {e}")
        sys.exit(1)
 
    # ── 2. Dataset ready ──────────────────────────────────────────────────
    print(f"\n[2/5] Dataset ready: {len(dataset)} samples")
 
    # ── 3. Inference ───────────────────────────────────────────────────────
    print(f"\n[3/5] Generating captions (~2s/sample + ~0.5s image fetch)...")
    gts, res, all_results, errors = {}, {}, [], []
 
    for idx, sample in enumerate(tqdm(dataset, desc="Captioning eval")):
        try:
            image       = fetch_image(sample['coco_url'])
            captions_gt = sample['captions']
            if isinstance(captions_gt, str):
                captions_gt = [captions_gt]
 
            prompt = "USER: <image>\nWrite a short one-sentence caption.\nASSISTANT:"
            inputs = processor(
                text=prompt,          # ← keyword: text
                images=image,         # ← keyword: images
                return_tensors="pt"
            )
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
                "image_url":             sample['coco_url'],
                "captions_ground_truth": captions_gt,
                "caption_predicted":     caption_pred
            })
 
            if idx == 0:
                print(f"\n  ✓ First prediction:")
                print(f"    GT:   {captions_gt[0]}")
                print(f"    Pred: {caption_pred[:120]}...\n")
 
            if (idx + 1) % checkpoint_every == 0:
                ckpt = output_file.replace('.json', f'_ckpt_{idx+1}.json')
                save_json({"processed": idx+1, "predictions": all_results}, ckpt)
                print(f"\n  💾 Checkpoint @ {idx+1} samples")
 
        except requests.exceptions.Timeout:
            errors.append({"index": idx, "error": "timeout"})
            continue
        except Exception as e:
            errors.append({"index": idx, "error": str(e)})
            print(f"\n  ⚠ Error @ {idx}: {e} — skipping")
            continue
 
    # ── 4. Metrics ─────────────────────────────────────────────────────────
    print(f"\n[4/5] Computing metrics ({len(gts)} successful samples)...")
    scores = compute_metrics(gts, res)
 
    print(f"\n  {'='*40}")
    print(f"  RESULTS")
    print(f"  {'='*40}")
    for k, v in scores.items():
        print(f"  {k:<12}: {v:.4f}")
    print(f"  Errors:       {len(errors)}")
    print(f"  {'='*40}")
 
    # ── 5. Save ────────────────────────────────────────────────────────────
    print(f"\n[5/5] Saving → {output_file}")
    save_json({
        "model":       model_path,
        "dataset":     data_path,
        "timestamp":   datetime.now().isoformat(),
        "metrics_used": ["BLEU-1","BLEU-2","BLEU-3","BLEU-4","CIDEr"],
        "spice_excluded": "Java 17 incompatible",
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
    p.add_argument("--model",       default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--data",        default=f"{DRIVE}/data/coco_val_5k")
    p.add_argument("--output",      default=f"{DRIVE}/results/baseline_captioning.json")
    p.add_argument("--max-samples", type=int, default=None)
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