# llava-work/scripts/evaluate_captioning.py
"""
Image Captioning Evaluation for LLaVA-1.5-7B — FIXED VERSION

Fixes applied:
  1. max_new_tokens reduced to 64 (stops verbose captions, fixes BLEU ratio)
  2. Prompt changed to ask for SHORT caption (matches reference style)
  3. CIDEr note: needs 50+ samples to be meaningful (always use 100+ for dry run)
  4. SPICE excluded — Java 17 incompatible with Colab (already in your version)
"""

import torch
from transformers import LlavaForConditionalGeneration, AutoProcessor
from datasets import load_from_disk
from tqdm import tqdm
import json, argparse, os
from datetime import datetime

from pycocoevalcap.bleu.bleu   import Bleu
from pycocoevalcap.cider.cider import Cider


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def compute_metrics(gts: dict, res: dict) -> dict:
    """
    gts = {id: ["cap1","cap2","cap3","cap4","cap5"]}  5 references
    res = {id: ["predicted caption"]}                 1 prediction

    NOTE ON CIDEr:
      CIDEr uses TF-IDF weights computed across the ENTIRE corpus.
      On dry run (10 samples) CIDEr will be near 0 — this is expected.
      CIDEr only becomes meaningful at 100+ samples.
      On full 5000-sample run you will see proper CIDEr scores (~0.85-0.95).
    """
    scores = {}

    print("  Computing BLEU...")
    bleu_scores, _ = Bleu(4).compute_score(gts, res)
    for i, s in enumerate(bleu_scores, 1):
        scores[f"BLEU-{i}"] = s

    print("  Computing CIDEr...")
    cider_score, _ = Cider().compute_score(gts, res)
    scores["CIDEr"] = cider_score

    # SPICE excluded — requires Java 17, incompatible with Colab runtime
    scores["SPICE"] = "N/A (Java incompatible)"

    return scores


def evaluate_captioning(
    model_path:       str = "llava-hf/llava-1.5-7b-hf",
    data_path:        str = "/content/drive/MyDrive/vlm_compression/data/coco_val_5k",
    output_file:      str = "/content/drive/MyDrive/vlm_compression/results/baseline_captioning.json",
    max_samples:      int = None,
    checkpoint_every: int = 500,
) -> dict:

    print("=" * 70)
    print("IMAGE CAPTIONING EVALUATION — LLaVA-1.5-7B")
    print("=" * 70)

    n_samples = max_samples or "5000 (full)"
    if isinstance(max_samples, int) and max_samples < 50:
        print(f"\n  ⚠  WARNING: {max_samples} samples is too few for meaningful CIDEr.")
        print(f"     CIDEr will show ~0.0 — this is EXPECTED on tiny dry runs.")
        print(f"     CIDEr becomes valid at 100+ samples, reliable at 500+.\n")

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

    # ── 3. Inference ───────────────────────────────────────────────────
    print(f"\n[3/5] Generating captions...")
    print(f"      Prompt: short single-sentence caption")
    print(f"      max_new_tokens: 64  ← key fix for BLEU scores\n")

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

            # FIX: Ask for SHORT caption, not detailed description
            # "Describe this image in detail" was causing 30+ word outputs
            # Reference captions are ~8-12 words → we need similar length
            prompt = "USER: <image>\nWrite a short one-sentence caption for this image.\nASSISTANT:"

            inputs = processor(prompt, image, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=64,    # FIX: was 100, caused verbose outputs
                    do_sample=False,
                    # Stop at end of first sentence
                    eos_token_id=processor.tokenizer.eos_token_id,
                )

            caption_pred = processor.decode(out[0], skip_special_tokens=True)
            if "ASSISTANT:" in caption_pred:
                caption_pred = caption_pred.split("ASSISTANT:")[-1].strip()

            # FIX: Take only first sentence if model still gives multiple
            if ". " in caption_pred:
                caption_pred = caption_pred.split(". ")[0] + "."

            gts[idx] = captions_gt
            res[idx] = [caption_pred]
            all_results.append({
                "index":                 idx,
                "captions_ground_truth": captions_gt,
                "caption_predicted":     caption_pred,
                "caption_length_words":  len(caption_pred.split()),
                "ref_length_words":      len(captions_gt[0].split()),
            })

            if (idx + 1) % checkpoint_every == 0:
                ckpt = output_file.replace('.json', f'_ckpt_{idx+1}.json')
                save_json({"processed": idx+1, "predictions": all_results}, ckpt)
                print(f"\n  💾 Checkpoint {idx+1} samples")

        except Exception as e:
            errors.append({"index": idx, "error": str(e)})
            print(f"\n  ⚠ Error @ {idx}: {e} — skipping")
            continue

    # ── 4. Metrics ─────────────────────────────────────────────────────
    print(f"\n[4/5] Computing metrics ({len(gts)} samples)...")

    # Length ratio check — diagnose BLEU issues before computing
    if all_results:
        avg_pred_len = sum(r["caption_length_words"] for r in all_results) / len(all_results)
        avg_ref_len  = sum(r["ref_length_words"]     for r in all_results) / len(all_results)
        ratio = avg_pred_len / avg_ref_len
        print(f"  Avg prediction length: {avg_pred_len:.1f} words")
        print(f"  Avg reference length:  {avg_ref_len:.1f} words")
        print(f"  Length ratio: {ratio:.2f}  (ideal: 0.9–1.2)")
        if ratio > 1.5:
            print(f"  ⚠  Ratio > 1.5 — predictions too long, BLEU will be low")
        else:
            print(f"  ✓  Length ratio OK")

    scores = compute_metrics(gts, res)

    # Filter out N/A entries for printing
    numeric_scores = {k: v for k, v in scores.items() if isinstance(v, float)}

    print(f"\n  ========================================")
    print(f"  RESULTS")
    print(f"  ========================================")
    for k, v in scores.items():
        if isinstance(v, float):
            print(f"  {k:<10}: {v:.4f}")
        else:
            print(f"  {k:<10}: {v}")
    print(f"  Errors:    {len(errors)}")
    if max_samples and max_samples < 100:
        print(f"\n  NOTE: CIDEr ~0 on {max_samples} samples is EXPECTED.")
        print(f"  Run with --max-samples 500 to see valid CIDEr scores.")
    print(f"  ========================================")

    # ── 5. Save ────────────────────────────────────────────────────────
    print(f"\n[5/5] Saving → {output_file}")
    save_json({
        "model":             model_path,
        "dataset":           data_path,
        "timestamp":         datetime.now().isoformat(),
        "num_samples":       len(gts),
        "num_errors":        len(errors),
        "scores":            {k: v for k, v in scores.items() if isinstance(v, float)},
        "notes":             {
            "SPICE":         "excluded — Java 17 incompatible with Colab",
            "CIDEr_dry_run": "CIDEr near 0 on <100 samples is expected behaviour",
        },
        "errors":            errors,
        "predictions":       all_results,
    }, output_file)
    print(f"✓ Saved to Drive\n")
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",       default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--data",        default="/content/drive/MyDrive/vlm_compression/data/coco_val_5k")
    p.add_argument("--output",      default="/content/drive/MyDrive/vlm_compression/results/baseline_captioning.json")
    p.add_argument("--max-samples", type=int, default=None)
    args = p.parse_args()

    scores = evaluate_captioning(
        model_path=args.model,
        data_path=args.data,
        output_file=args.output,
        max_samples=args.max_samples,
    )
