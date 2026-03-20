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
import json
import argparse
from datetime import datetime
import os
import gc

# Import caption evaluation metrics
try:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.spice.spice import Spice
except ImportError:
    print("❌ pycocoevalcap not found!")
    print("Installing now...")
    os.system("pip install pycocoevalcap")
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.spice.spice import Spice


def save_checkpoint(all_results, gts, res, errors, checkpoint_file):
    """Save intermediate results to checkpoint."""
    checkpoint_data = {
        "num_processed": len(all_results),
        "predictions": all_results,
        "ground_truths": gts,
        "generated_captions": res,
        "errors": errors,
        "timestamp": datetime.now().isoformat()
    }
    with open(checkpoint_file, 'w') as f:
        json.dump(checkpoint_data, f, indent=2)


def load_checkpoint(checkpoint_file):
    """Load checkpoint if exists."""
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file) as f:
            return json.load(f)
    return None


def evaluate_captioning(
    model_path="llava-hf/llava-1.5-7b-hf",
    data_path="../../shared/data/coco_val_5k",
    output_file="../results/baseline_captioning.json",
    max_samples=None,
    resume_from=None
):
    """
    Evaluate a model on image captioning with error handling and checkpointing.
    
    Args:
        model_path: HuggingFace model ID or local path
        data_path: Path to COCO dataset
        output_file: Where to save results
        max_samples: If set, only evaluate first N samples
        resume_from: Path to checkpoint file to resume from
    
    Returns:
        scores: Dictionary with BLEU-4, CIDEr, SPICE scores
    """
    
    print("="*70)
    print("IMAGE CAPTIONING EVALUATION")
    print("="*70)
    
    # Initialize tracking variables
    all_results = []
    gts = {}
    res = {}
    errors = []
    start_idx = 0
    
    # Load checkpoint if resuming
    if resume_from is not None and os.path.exists(resume_from):
        print(f"\n📂 Resuming from checkpoint: {resume_from}")
        checkpoint_data = load_checkpoint(resume_from)
        all_results = checkpoint_data.get('predictions', [])
        gts = {int(k): v for k, v in checkpoint_data.get('ground_truths', {}).items()}
        res = {int(k): v for k, v in checkpoint_data.get('generated_captions', {}).items()}
        errors = checkpoint_data.get('errors', [])
        start_idx = len(all_results)
        print(f"   ✓ Resuming from sample {start_idx}")
    
    # ========== STEP 1: LOAD MODEL ==========
    print(f"\n[1/5] Loading model: {model_path}")
    
    try:
        model = LlavaForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(model_path)
        model.eval()
        print("✓ Model loaded successfully")
        
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        print("   Possible solutions:")
        print("   1. Check internet connection")
        print("   2. Try: pip install --upgrade transformers")
        print("   3. Check model name is correct")
        return None
    
    # ========== STEP 2: LOAD DATASET ==========
    print(f"\n[2/5] Loading COCO dataset from {data_path}")
    
    try:
        dataset = load_from_disk(data_path)
        
        if max_samples is not None:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            print(f"✓ Using subset: {len(dataset)} samples")
        else:
            print(f"✓ Loaded {len(dataset)} samples")
            
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        print(f"   Make sure dataset exists at: {data_path}")
        print(f"   Run download script first!")
        return None
    
    # ========== STEP 3: RUN INFERENCE ==========
    print(f"\n[3/5] Generating captions...")
    if start_idx > 0:
        print(f"   Skipping first {start_idx} samples (already processed)")
    print("Progress bar below:\n")
    
    # Checkpoint file path
    checkpoint_file = output_file.replace('.json', '_checkpoint.json')
    
    # Loop through all samples
    for idx, sample in enumerate(tqdm(dataset, desc="Generating captions")):
        
        # Skip already processed samples
        if idx < start_idx:
            continue
        
        try:
            # Get data from sample
            image = sample['image']
            
            # Get ground truth captions
            if 'captions' in sample:
                captions_gt = sample['captions']
            elif 'caption' in sample:
                captions_gt = [sample['caption']]
            else:
                print(f"\n⚠️  Warning: No captions found for sample {idx}")
                errors.append({
                    "index": idx,
                    "error": "No captions in sample"
                })
                continue
            
            # ===== PREPARE PROMPT =====
            prompt = "USER: <image>\nDescribe this image in detail.\nASSISTANT:"
            
            # ===== PROCESS INPUTS =====
            inputs = processor(prompt, image, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            # ===== GENERATE CAPTION =====
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=False
                )
            
            # ===== DECODE CAPTION =====
            caption_pred = processor.decode(output[0], skip_special_tokens=True)
            
            if "ASSISTANT:" in caption_pred:
                caption_pred = caption_pred.split("ASSISTANT:")[-1].strip()
            
            # ===== STORE IN PYCOCOEVALCAP FORMAT =====
            gts[idx] = captions_gt
            res[idx] = [caption_pred]
            
            # Save individual result
            all_results.append({
                "index": idx,
                "captions_ground_truth": captions_gt,
                "caption_predicted": caption_pred
            })
            
            # ===== CHECKPOINT EVERY 500 SAMPLES =====
            if (idx + 1) % 500 == 0:
                save_checkpoint(all_results, gts, res, errors, checkpoint_file)
                print(f"\n💾 Checkpoint saved at sample {idx + 1}")
                
                # Clear GPU cache periodically
                torch.cuda.empty_cache()
                gc.collect()
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Evaluation interrupted by user!")
            print(f"   Saving checkpoint to: {checkpoint_file}")
            save_checkpoint(all_results, gts, res, errors, checkpoint_file)
            print(f"   To resume, run: python evaluate_captioning.py --resume {checkpoint_file}")
            return None
            
        except Exception as e:
            # If error occurs, log it and continue
            error_info = {
                "index": idx,
                "error": str(e)
            }
            errors.append(error_info)
            print(f"\n⚠️  Error on sample {idx}: {e}")
            print(f"   Continuing with next sample...")
            continue
    
    # ========== STEP 4: COMPUTE METRICS ==========
    print(f"\n[4/5] Computing metrics...")
    
    if len(gts) == 0:
        print("❌ No samples were processed!")
        return None
    
    print("This may take a minute...\n")
    
    # Initialize scorers
    scorers = [
        (Bleu(4), "BLEU"),
        (Cider(), "CIDEr"),
        (Spice(), "SPICE")
    ]
    
    scores = {}
    
    try:
        for scorer, method in scorers:
            print(f"Computing {method}...")
            score, _ = scorer.compute_score(gts, res)
            
            if method == "BLEU":
                scores["BLEU-1"] = score[0]
                scores["BLEU-2"] = score[1]
                scores["BLEU-3"] = score[2]
                scores["BLEU-4"] = score[3]
            else:
                scores[method] = score
        
    except Exception as e:
        print(f"❌ Error computing metrics: {e}")
        print("   Results will be saved without metrics")
        scores = {"error": str(e)}
    
    # ===== PRINT RESULTS =====
    print(f"\n{'='*70}")
    print(f"RESULTS:")
    print(f"{'='*70}")
    print(f"Total samples: {len(gts)}")
    print(f"Errors: {len(errors)}")
    
    if "error" not in scores:
        print(f"\nScores:")
        for metric, value in scores.items():
            print(f"  {metric}: {value:.3f}")
    
    print(f"{'='*70}\n")
    
    # ========== STEP 5: SAVE RESULTS ==========
    print(f"[5/5] Saving results to {output_file}")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    output_data = {
        "model": model_path,
        "dataset": data_path,
        "timestamp": datetime.now().isoformat(),
        "num_samples": len(gts),
        "num_errors": len(errors),
        "scores": scores,
        "errors": errors,
        "predictions": all_results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"✓ Results saved!")
    
    # Clean up checkpoint file if successful
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        print(f"✓ Checkpoint file cleaned up")
    
    print()
    
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLaVA on Captioning")
    
    parser.add_argument(
        "--model",
        type=str,
        default="llava-hf/llava-1.5-7b-hf",
        help="Model path or HuggingFace ID"
    )
    
    parser.add_argument(
        "--data",
        type=str,
        default="../../shared/data/coco_val_5k",
        help="Path to COCO dataset"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="../results/baseline_captioning.json",
        help="Output file for results"
    )
    
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Max samples to evaluate (for testing)"
    )
    
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint file"
    )
    
    args = parser.parse_args()
    
    # Run evaluation
    scores = evaluate_captioning(
        model_path=args.model,
        data_path=args.data,
        output_file=args.output,
        max_samples=args.max_samples,
        resume_from=args.resume
    )
    
    if scores is not None and "error" not in scores:
        print("✅ Final scores:")
        for metric, value in scores.items():
            print(f"  {metric}: {value:.3f}")
    else:
        print(f"❌ Evaluation failed or was interrupted")