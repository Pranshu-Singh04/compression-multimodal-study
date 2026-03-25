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
from pycocoevalcap.spice.spice import Spice
 
 
DRIVE = "/content/drive/MyDrive/vlm_compression"
 
 
def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
 
 
def fetch_image(url: str, timeout: int = 10) -> Image.Image:
    """
    Downloads image from URL and returns PIL Image.
    Your dataset stores coco_url like:
      http://images.cocodataset.org/val2017/000000397133.jpg
    These are public — no auth needed.
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGB")
 
 
def compute_metrics(gts: dict, res: dict) -> dict:
    if len(gts) == 0:
        print("\n  ❌ No successful predictions — cannot compute metrics")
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
 
    # ── Verify dataset path ────────────────────────────────────────────────
    if not os.path.exists(data_path):
        print(f"\n❌ Dataset not found: {data_path}")
        sys.exit(1)
 
    # ── Load + inspect dataset BEFORE loading model ────────────────────────
    print(f"\n[PRE-CHECK] Loading dataset...")
    dataset = load_from_disk(data_path)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
 
    # Confirm the fields we need exist
    cols = dataset.column_names
    assert 'coco_url'  in cols, f"Expected 'coco_url' in {cols}"
    assert 'captions'  in cols, f"Expected 'captions' in {cols}"
 
    sample = dataset[0]
    print(f"  ✓ {len(dataset)} samples")
    print(f"  ✓ Image source:   coco_url  (fetched per sample)")
    print(f"  ✓ Caption field:  captions  (list of {len(sample['captions'])})")
    print(f"  ✓ Example URL:    {sample['coco_url']}")
    print(f"  ✓ Example caption: {sample['captions'][0]}")
 
    # ── Test one image fetch before loading the model ──────────────────────
    print(f"\n  Testing image fetch...")
    try:
        test_img = fetch_image(sample['coco_url'])
        print(f"  ✓ Image fetch works — got {test_img.size} image")
    except Exception as e:
        print(f"  ❌ Image fetch failed: {e}")
        print(f"     Check Colab internet access")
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
 
    # ── 2. Dataset ────────────────────────────────────────────────────────
    print(f"\n[2/5] Dataset ready: {len(dataset)} samples")
 
    # ── 3. Inference ───────────────────────────────────────────────────────
    print(f"\n[3/5] Generating captions...")
    print(f"  Note: each sample fetches image from COCO servers (~0.5s extra)")
    gts, res, all_results, errors = {}, {}, [], []
 
    for idx, sample in enumerate(tqdm(dataset, desc="Captioning eval")):
        try:
            # Fetch image from URL
            image = fetch_image(sample['coco_url'])
 
            # Ground truth captions — already a list of strings
            captions_gt = sample['captions']
            if isinstance(captions_gt, str):
                captions_gt = [captions_gt]
 
            # Generate caption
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
                "image_url":             sample['coco_url'],
                "captions_ground_truth": captions_gt,
                "caption_predicted":     caption_pred
            })
 
            # Checkpoint every N samples
            if (idx + 1) % checkpoint_every == 0:
                ckpt = output_file.replace('.json', f'_ckpt_{idx+1}.json')
                save_json({"processed": idx+1, "predictions": all_results}, ckpt)
                print(f"\n  💾 Checkpoint @ {idx+1} samples")
 
        except requests.exceptions.Timeout:
            errors.append({"index": idx, "error": "image fetch timeout"})
            print(f"\n  ⚠ Timeout @ {idx} ({sample['coco_url']}) — skipping")
            continue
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
 
    # ── 5. Save ────────────────────────────────────────────────────────────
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
 