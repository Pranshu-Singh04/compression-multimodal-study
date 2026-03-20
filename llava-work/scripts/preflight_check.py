"""
Pre-flight checklist before running full evaluation.
Checks all requirements are met.

exec run baseline exp 
chmod +x run_baseline_experiments.sh

✅ FINAL PRE-DAY 5 CHECKLIST
Before running the full experiments, verify:
bashcd ~/compression-multimodal-study/llava-work/scripts

# 1. Test GPU memory
python test_gpu_memory.py

# 2. Run preflight check
python preflight_check.py

# 3. Run dry run (100 samples)
./run_dry_run.sh

# 4. If all pass, you're ready!
If ALL tests pass, you're safe to run Day 5! 🎯

"""

import os
import sys
import torch
from transformers import AutoProcessor

print("="*60)
print("PRE-FLIGHT CHECKLIST")
print("="*60)

checks_passed = 0
checks_failed = 0

# Check 1: GPU available
print("\n[1/6] Checking GPU availability...")
if torch.cuda.is_available():
    print(f"  ✅ GPU available: {torch.cuda.get_device_name(0)}")
    print(f"     Total memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    checks_passed += 1
else:
    print("  ❌ No GPU found!")
    checks_failed += 1

# Check 2: Datasets exist
print("\n[2/6] Checking datasets...")
vqa_path = "../../shared/data/vqa_val_5k"
coco_path = "../../shared/data/coco_val_5k"

if os.path.exists(vqa_path):
    print(f"  ✅ VQA dataset found: {vqa_path}")
    checks_passed += 1
else:
    print(f"  ❌ VQA dataset missing: {vqa_path}")
    checks_failed += 1

if os.path.exists(coco_path):
    print(f"  ✅ COCO dataset found: {coco_path}")
    checks_passed += 1
else:
    print(f"  ❌ COCO dataset missing: {coco_path}")
    checks_failed += 1

# Check 3: Results directory exists
print("\n[3/6] Checking results directory...")
results_dir = "../results"
if not os.path.exists(results_dir):
    os.makedirs(results_dir)
    print(f"  ✅ Created results directory: {results_dir}")
    checks_passed += 1
else:
    print(f"  ✅ Results directory exists: {results_dir}")
    checks_passed += 1

# Check 4: Disk space
print("\n[4/6] Checking disk space...")
import shutil
stat = shutil.disk_usage(".")
free_gb = stat.free / (1024**3)
print(f"  Free disk space: {free_gb:.2f} GB")
if free_gb > 10:
    print(f"  ✅ Sufficient disk space")
    checks_passed += 1
else:
    print(f"  ⚠️  Low disk space! Recommended: >10 GB")
    checks_failed += 1

# Check 5: Required packages
print("\n[5/6] Checking required packages...")
required_packages = [
    "transformers", "torch", "datasets", 
    "PIL", "pycocoevalcap", "tqdm"
]

all_packages_ok = True
for package in required_packages:
    try:
        __import__(package)
        print(f"  ✅ {package}")
    except ImportError:
        print(f"  ❌ {package} NOT INSTALLED")
        all_packages_ok = False

if all_packages_ok:
    checks_passed += 1
else:
    checks_failed += 1

# Check 6: Model accessible
print("\n[6/6] Checking model accessibility...")
try:
    processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
    print("  ✅ Model accessible from HuggingFace")
    checks_passed += 1
except Exception as e:
    print(f"  ❌ Cannot access model: {e}")
    checks_failed += 1

# Final verdict
print("\n" + "="*60)
print("CHECKLIST SUMMARY")
print("="*60)
print(f"Passed: {checks_passed}/6")
print(f"Failed: {checks_failed}/6")

if checks_failed == 0:
    print("\n✅ ALL CHECKS PASSED!")
    print("You are ready to run full evaluation.")
    sys.exit(0)
else:
    print("\n❌ SOME CHECKS FAILED!")
    print("Fix the issues above before running full evaluation.")
    sys.exit(1)