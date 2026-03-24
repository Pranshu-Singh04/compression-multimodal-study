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
from datasets import load_from_disk
 
DRIVE = "/content/drive/MyDrive/vlm_compression"
dataset = load_from_disk(f"{DRIVE}/data/coco_val_5k")
 
print("=== DATASET STRUCTURE ===")
print(f"Type:    {type(dataset)}")
print(f"Length:  {len(dataset)}")
print(f"\nColumn names: {dataset.column_names}")
 
print("\n=== FIRST SAMPLE (all keys) ===")
sample = dataset[0]
for key, val in sample.items():
    if key == 'image':
        print(f"  {key}: <PIL Image {val.size}>")
    elif isinstance(val, list) and len(val) > 3:
        print(f"  {key}: {val[:3]} ... ({len(val)} items)")
    else:
        print(f"  {key}: {val}")
 
# This output tells you the EXACT field names to use in the eval script
 
 
# ══════════════════════════════════════════════════════════════
# STEP 2 — Fixed evaluate_captioning.py
# Replace your current file with this entire script
# ══════════════════════════════════════════════════════════════
 
"""
llava-work/scripts/evaluate_captioning.py
 
Image Captioning Evaluation for LLaVA-1.5-7B
Fixes:
  1. Auto-detects image field name (not hardcoded as 'image')
  2. Auto-detects caption field name (handles all COCO variants)
  3. Guards against empty gts/res before calling metrics
  4. Shows dataset fields before starting so failures are obvious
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
 
 
def inspect_dataset(dataset) -> dict:
    """
    Looks at the first sample and finds the correct field names
    for image and captions regardless of which COCO variant was downloaded.
    Returns dict with keys: image_field, caption_field
    """
    sample = dataset[0]
    cols   = dataset.column_names
 
    print(f"\n  Dataset columns: {cols}")
    for key, val in sample.items():
        if hasattr(val, 'size'):     # PIL Image
            print(f"  {key}: PIL Image {val.size}")
        elif isinstance(val, list):
            print(f"  {key}: list of {len(val)} → first: {val[0]}")
        else:
            print(f"  {key}: {str(val)[:80]}")
 
    # ── Find image field ────────────────────────────────────────
    # HuggingFaceM4/COCO uses 'image' but some variants use 'img'
    image_field = None
    for candidate in ['image', 'img', 'pixel_values']:
        if candidate in cols:
            image_field = candidate
            break
 
    if image_field is None:
        print(f"\n❌ Cannot find image field in columns: {cols}")
        print("   Expected one of: 'image', 'img', 'pixel_values'")
        sys.exit(1)
 
    # ── Find caption field ──────────────────────────────────────
    # HuggingFaceM4/COCO 2014_captions uses 'sentences_raw' (list of strings)
    # Some variants use 'captions', 'caption', 'sentences'
    caption_field = None
    # Check in priority order — most specific first
    for candidate in ['sentences_raw', 'captions', 'caption', 'sentences', 'text']:
        if candidate in cols:
            # Verify it actually contains caption strings
            val = sample[candidate]
            if isinstance(val, list) and len(val) > 0 and isinstance(val[0], str):
                caption_field = candidate
                break
            elif isinstance(val, str) and len(val) > 5:
                caption_field = candidate
                break
 
    if caption_field is None:
        print(f"\n❌ Cannot find caption field in columns: {cols}")
        print("   Expected one of: 'sentences_raw', 'captions', 'caption', 'sentences'")
        print("   Run the inspection cell above to see what fields exist")
        sys.exit(1)
 
    print(f"\n  ✓ Image field:   '{image_field}'")
    print(f"  ✓ Caption field: '{caption_field}'")
 
    return {"image_field": image_field, "caption_field": caption_field}
 
 
def extract_captions(sample, caption_field) -> list:
    """
    Extracts a list of caption strings from a sample,
    regardless of how they are nested in the dataset.
    """
    val = sample[caption_field]
 
    if isinstance(val, list):
        result = []
        for item in val:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                # some variants: [{'raw': '...', 'tokens': [...]}]
                for subkey in ['raw', 'caption', 'text', 'sentence']:
                    if subkey in item:
                        result.append(item[subkey])
                        break
        return result if result else [str(val[0])]
 
    elif isinstance(val, str):
        return [val]
 
    return [str(val)]
 
 
def compute_metrics(gts: dict, res: dict) -> dict:
    """
    gts = {id: ["cap1", "cap2", ...]}   reference captions
    res = {id: ["predicted caption"]}   model prediction
    Includes guard against empty inputs.
    """
    if len(gts) == 0:
        print("\n  ❌ No successful predictions — cannot compute metrics")
        print("     All samples failed with errors — check error messages above")
        return {"BLEU-1": 0, "BLEU-2": 0, "BLEU-3": 0, "BLEU-4": 0,
                "CIDEr": 0, "SPICE": 0}
 
    scores = {}
    for scorer, name in [(Bleu(4), "BLEU"), (Cider(), "CIDEr"), (Spice(), "SPICE")]:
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
    data_path:        str = f"{DRIVE}/data/coco_val_5k",
    output_file:      str = f"{DRIVE}/results/baseline_captioning.json",
    max_samples:      int = None,
    checkpoint_every: int = 500,
) -> dict:
 
    print("=" * 70)
    print("IMAGE CAPTIONING EVALUATION — LLaVA-1.5-7B")
    print("=" * 70)
 
    # ── Verify dataset path BEFORE loading model (saves ~15 min on failure) ──
    if not os.path.exists(data_path):
        print(f"\n❌ Dataset not found: {data_path}")
        data_dir = f"{DRIVE}/data"
        if os.path.exists(data_dir):
            print(f"   Available datasets:")
            for d in os.listdir(data_dir):
                print(f"     {d}")
        else:
            print(f"   Run download_datasets.py first")
        sys.exit(1)
 
    # ── Load dataset FIRST to inspect fields before loading model ──────────
    print(f"\n[PRE-CHECK] Inspecting dataset structure...")
    dataset = load_from_disk(data_path)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
 
    fields = inspect_dataset(dataset)
    image_field   = fields["image_field"]
    caption_field = fields["caption_field"]
    print(f"  {len(dataset)} samples ready\n")
 
    # ── 1. Load Model ──────────────────────────────────────────────────────
    print(f"[1/5] Loading model: {model_path}")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()
    print(f"✓ Model loaded | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
 
    # ── 2. Dataset already loaded above ───────────────────────────────────
    print(f"\n[2/5] Dataset: {data_path}")
    print(f"✓ {len(dataset)} samples | image='{image_field}' | captions='{caption_field}'")
 
    # ── 3. Inference ───────────────────────────────────────────────────────
    print(f"\n[3/5] Generating captions (~2s/sample)...")
    gts, res, all_results, errors = {}, {}, [], []
 
    for idx, sample in enumerate(tqdm(dataset, desc="Captioning eval")):
        try:
            # Use detected field names — not hardcoded 'image'
            image       = sample[image_field]
            captions_gt = extract_captions(sample, caption_field)
 
            if not captions_gt:
                errors.append({"index": idx, "error": "empty captions list"})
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
 
    # ── 4. Metrics ─────────────────────────────────────────────────────────
    print(f"\n[4/5] Computing metrics ({len(gts)} successful samples)...")
    scores = compute_metrics(gts, res)
    print(f"\n  Scores:")
    for k, v in scores.items():
        print(f"    {k:<10}: {v:.4f}")
    print(f"  Errors skipped: {len(errors)}")
 
    if len(errors) > 0:
        print(f"\n  First 3 errors:")
        for e in errors[:3]:
            print(f"    Sample {e['index']}: {e['error']}")
 
    # ── 5. Save ────────────────────────────────────────────────────────────
    print(f"\n[5/5] Saving → {output_file}")
    save_json({
        "model":         model_path,
        "dataset":       data_path,
        "image_field":   image_field,
        "caption_field": caption_field,
        "timestamp":     datetime.now().isoformat(),
        "num_samples":   len(gts),
        "num_errors":    len(errors),
        "scores":        scores,
        "errors":        errors,
        "predictions":   all_results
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
 