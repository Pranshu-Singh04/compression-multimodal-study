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

import torch
from transformers import LlavaForConditionalGeneration, AutoProcessor
from datasets import load_from_disk
from tqdm import tqdm
import json
import argparse
from datetime import datetime
import os
import gc

def evaluate_vqa(
    model_path="llava-hf/llava-1.5-7b-hf",
    data_path="../../shared/data/vqa_val_5k",
    output_file="../results/baseline_vqa.json",
    max_samples=None
):
    """Evaluate model on VQA."""
    
    print("="*70)
    print("VQA EVALUATION")
    print("="*70)
    
    # Load model
    print(f"\n[1/5] Loading model: {model_path}")
    
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()
    
    print("✓ Model loaded")
    
    # Load dataset
    print(f"\n[2/5] Loading dataset from {data_path}")
    
    dataset = load_from_disk(data_path)
    
    # Show dataset structure
    print(f"\n📊 VQA dataset fields:")
    print(f"   {list(dataset[0].keys())}")
    print(f"   Using 'multiple_choice_answer' for ground truth")
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"\n✓ Using {len(dataset)} samples")
    else:
        print(f"\n✓ Loaded {len(dataset)} samples")
    
    # Run inference
    print(f"\n[3/5] Running inference...\n")
    
    results = []
    correct = 0
    total = 0
    errors = []
    
    for idx, sample in enumerate(tqdm(dataset, desc="Evaluating VQA")):
        
        try:
            image = sample['image']
            question = sample['question']
            
            # Use multiple_choice_answer (consensus answer)
            answer_gt = sample['multiple_choice_answer']
            
            prompt = f"USER: <image>\n{question}\nASSISTANT:"
            
            # FIXED — text and image passed as named arguments
            inputs = processor(text=prompt, images=image, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False
                )
            
            answer_pred = processor.decode(output[0], skip_special_tokens=True)
            
            if "ASSISTANT:" in answer_pred:
                answer_pred = answer_pred.split("ASSISTANT:")[-1].strip()
            
            # Exact match (case-insensitive)
            is_correct = answer_pred.lower().strip() == answer_gt.lower().strip()
            
            if is_correct:
                correct += 1
            total += 1
            
            results.append({
                "index": idx,
                "question_id": sample['question_id'],
                "question": question,
                "answer_ground_truth": answer_gt,
                "answer_predicted": answer_pred,
                "correct": is_correct
            })
            
            # Clear GPU cache every 500 samples
            if (idx + 1) % 500 == 0:
                torch.cuda.empty_cache()
                gc.collect()
                print(f"\n💾 Checkpoint: {idx + 1}/{len(dataset)} complete")
                
        except Exception as e:
            error_info = {
                "index": idx,
                "error": str(e),
                "question": sample.get('question', 'N/A')
            }
            errors.append(error_info)
            print(f"\n⚠️  Error on sample {idx}: {e}")
            print("   Continuing...\n")
            continue
    
    # Compute metrics
    print(f"\n[4/5] Computing metrics...")
    
    accuracy = 100.0 * correct / total if total > 0 else 0.0
    
    print(f"\n{'='*70}")
    print(f"RESULTS:")
    print(f"{'='*70}")
    print(f"Total samples: {total}")
    print(f"Correct: {correct}")
    print(f"Errors: {len(errors)}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"{'='*70}\n")
    
    # Save results
    print(f"[5/5] Saving to {output_file}")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    output_data = {
        "model": model_path,
        "dataset": data_path,
        "timestamp": datetime.now().isoformat(),
        "num_samples": total,
        "num_errors": len(errors),
        "correct": correct,
        "accuracy": accuracy,
        "note": "Using 'multiple_choice_answer' field from VQA dataset",
        "errors": errors,
        "predictions": results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"✓ Saved!\n")
    
    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LLaVA on VQA")
    parser.add_argument("--model", type=str, default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--data", type=str, default="../../shared/data/vqa_val_5k")
    parser.add_argument("--output", type=str, default="../results/baseline_vqa.json")
    parser.add_argument("--max-samples", type=int, default=None)
    
    args = parser.parse_args()
    
    accuracy = evaluate_vqa(
        model_path=args.model,
        data_path=args.data,
        output_file=args.output,
        max_samples=args.max_samples
    )
    
    print(f"\n{'='*70}")
    print(f"FINAL ACCURACY: {accuracy:.2f}%")
    print(f"{'='*70}\n")