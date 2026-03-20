# write_clip_loader.py
# Run this from the root: python write_clip_loader.py
# It writes the correct clip_loader.py directly — no copy-paste issues

content = '''import torch
from transformers import CLIPModel, CLIPProcessor
import numpy as np
from PIL import Image


class CLIPLoader:
    def __init__(self, device="cuda"):
        self.device = device
        self.model_name = "openai/clip-vit-base-patch32"
        self.model = None
        self.processor = None

    def load(self):
        print(f"[CLIP] Loading {self.model_name} ...")
        self.model = CLIPModel.from_pretrained(self.model_name)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        vram = torch.cuda.memory_allocated()/1e9 if torch.cuda.is_available() else 0
        size = sum(p.numel() for p in self.model.parameters()) * 4 / 1e6
        print(f"[CLIP] Ready | FP32 size: {size:.0f} MB | VRAM: {vram:.2f} GB")

    def count_parameters(self):
        components = {
            "vision_encoder":    self.model.vision_model,
            "text_encoder":      self.model.text_model,
            "vision_projection": self.model.visual_projection,
            "text_projection":   self.model.text_projection,
        }
        total = sum(p.numel() for p in self.model.parameters())
        print(f"\\n{chr(61)*52}\\n  CLIP Parameter Breakdown\\n{chr(61)*52}")
        for name, module in components.items():
            n = sum(p.numel() for p in module.parameters())
            print(f"  {name:<25} {n:>12,}   {100*n/total:>4.1f}%")
        print(f"  {chr(45)*46}\\n  TOTAL {total:>31,}\\n{chr(61)*52}\\n")

    def encode_images(self, images, batch_size=64):
        all_emb = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            inp = self.processor(images=batch, return_tensors="pt", padding=True)
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with torch.no_grad():
                e = self.model.get_image_features(**inp)
                e = e / e.norm(dim=-1, keepdim=True)
            all_emb.append(e.cpu())
        return torch.cat(all_emb, dim=0)

    def encode_texts(self, texts, batch_size=256):
        all_emb = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inp = self.processor(
                text=batch, return_tensors="pt",
                padding=True, truncation=True
            )
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with torch.no_grad():
                e = self.model.get_text_features(**inp)
                e = e / e.norm(dim=-1, keepdim=True)
            all_emb.append(e.cpu())
        return torch.cat(all_emb, dim=0)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\\nDevice: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    loader = CLIPLoader(device=device)
    loader.load()
    loader.count_parameters()

    print("Creating dummy image...")
    arr = (np.random.rand(224, 224, 3) * 255).astype("uint8")
    img = Image.fromarray(arr)

    texts = ["a photo of cats", "a photo of dogs", "a city street"]

    print("Encoding image...")
    img_emb = loader.encode_images([img])
    print(f"  shape: {img_emb.shape}")

    print("Encoding texts...")
    txt_emb = loader.encode_texts(texts)
    print(f"  shape: {txt_emb.shape}")

    sims = (img_emb @ txt_emb.T).squeeze()
    print("\\nSimilarity scores:")
    for t, s in zip(texts, sims.tolist()):
        print(f"  {s:+.4f}  {t}")

    if device == "cuda":
        print(f"\\nVRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("\\n[OK] CLIP loader working!")
'''

output_path = "clip-work/clip_loader.py"

with open(output_path, "w", encoding="utf-8") as f:
    f.write(content)

print(f"Written to {output_path}")

# Verify the critical line is there
with open(output_path, "r") as f:
    lines = f.readlines()

for i, line in enumerate(lines, 1):
    if "get_image_features" in line or "get_text_features" in line:
        print(f"  Line {i}: {line.strip()}  ✅")