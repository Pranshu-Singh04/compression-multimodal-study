"""Test if everything is installed correctly."""

import sys
print(f"Python version: {sys.version}")

# Test PyTorch
import torch
print(f"\n✓ PyTorch version: {torch.__version__}")
print(f"✓ CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✓ CUDA version: {torch.version.cuda}")
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")

# Test Transformers
import transformers
print(f"\n✓ Transformers version: {transformers.__version__}")

# Test other packages
import PIL
import datasets
import matplotlib
import seaborn
import tqdm

print("\n✓ PIL (Pillow) installed")
print("✓ Datasets installed")
print("✓ Matplotlib installed")
print("✓ Seaborn installed")
print("✓ tqdm installed")

print("\n✅ All packages installed successfully!")