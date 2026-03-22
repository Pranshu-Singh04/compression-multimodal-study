# LOCAL: python blip-work/scripts/test_blip.py

import sys, torch
sys.path.insert(0, '.')
from blip_loader import BLIPLoader
from PIL import Image
import requests

blip = BLIPLoader(device="cuda")
blip.load()
blip.count_parameters()
blip.analyze_cross_attention()

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
img = Image.open(requests.get(url, stream=True).raw).convert("RGB")
caption = blip.caption_image(img)
print(f"\nBLIP caption: '{caption}'")
print(f"VRAM after BLIP: {torch.cuda.memory_allocated()/1e9:.2f} GB")