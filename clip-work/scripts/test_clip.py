# LOCAL: python clip-work/scripts/test_clip.py

import sys, torch
sys.path.insert(0, '.')
from clip_loader import CLIPLoader
from PIL import Image
import requests

clip = CLIPLoader(device="cuda")
clip.load()
clip.count_parameters()

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
img = Image.open(requests.get(url, stream=True).raw).convert("RGB")
texts = ["a photo of cats", "a photo of dogs", "two cats sleeping"]
i_emb = clip.encode_images([img])
t_emb = clip.encode_texts(texts)
sims  = (i_emb @ t_emb.T).squeeze()
print("CLIP similarity scores:")
for t, s in zip(texts, sims):
    print(f"  '{t}': {s:.4f}")
print(f"VRAM after CLIP: {torch.cuda.memory_allocated()/1e9:.2f} GB")