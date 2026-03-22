# clip-work/scripts/clip_loader.py
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from typing import Dict


class CLIPLoader:
    """
    Loads openai/clip-vit-base-patch32.
    Runs locally on RTX 4060 (uses ~0.6 GB VRAM in FP32).

    Architecture — Dual Encoder (independent):
      Image → ViT-B/32 (12L, 12H, d=768) → proj → 512-dim
      Text  → Transformer (12L, 8H, d=512) → proj → 512-dim
      Both projected to shared 512-dim space, aligned via contrastive loss.

    KEY: Encoders are INDEPENDENT — no cross-attention.
         Compression of vision encoder does NOT affect text encoder.
         This is the fundamental difference from BLIP.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model_name = "openai/clip-vit-base-patch32"
        self.model = None
        self.processor = None

    def load(self):
        print(f"[CLIP] Loading {self.model_name}...")
        print("  (Downloads ~600MB on first run, cached after)")
        self.model = CLIPModel.from_pretrained(self.model_name)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.model.to(self.device).eval()
        vram = torch.cuda.memory_allocated() / 1e9
        print(f"[CLIP] Ready | VRAM: {vram:.2f} GB")

    def get_components(self) -> Dict[str, nn.Module]:
        return {
            "vision_encoder":    self.model.vision_model,
            "text_encoder":      self.model.text_model,
            "vision_projection": self.model.visual_projection,  # 768→512
            "text_projection":   self.model.text_projection,    # 512→512
        }

    def count_parameters(self) -> Dict[str, int]:
        components = self.get_components()
        total = sum(p.numel() for p in self.model.parameters())
        counts = {}
        print(f"\n{'='*50}")
        print(f"  CLIP Parameter Breakdown")
        print(f"{'='*50}")
        for name, module in components.items():
            n = sum(p.numel() for p in module.parameters())
            counts[name] = n
            print(f"  {name:<25} {n:>12,}  ({100*n/total:.1f}%)")
        print(f"  {'─'*43}")
        print(f"  {'TOTAL':<25} {total:>12,}")
        print(f"  FP32 size: {total*4/1e6:.0f} MB")
        print(f"{'='*50}\n")
        return counts

    def encode_images(self, images: list, batch_size: int = 32) -> torch.Tensor:
        all_emb = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            inputs = self.processor(
                images=batch,
                return_tensors="pt",
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                # Fix: only pass pixel_values to vision model, extract pooler_output
                vision_outputs = self.model.vision_model(
                    pixel_values=inputs["pixel_values"]
                )
                emb = self.model.visual_projection(vision_outputs.pooler_output)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            all_emb.append(emb.cpu())
        return torch.cat(all_emb, dim=0)

    def encode_texts(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        all_emb = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = self.processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                # Fix: explicit text model call then projection
                text_outputs = self.model.text_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )
                emb = self.model.text_projection(text_outputs.pooler_output)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            all_emb.append(emb.cpu())
        return torch.cat(all_emb, dim=0)
    
    def get_attention_head_info(self) -> dict:
        vc = self.model.config.vision_config
        tc = self.model.config.text_config
        return {
            "vision": {
                "layers":   vc.num_hidden_layers,
                "heads":    vc.num_attention_heads,
                "hidden":   vc.hidden_size,
                "head_dim": vc.hidden_size // vc.num_attention_heads,
                "ffn_dim":  vc.intermediate_size,
            },
            "text": {
                "layers":   tc.num_hidden_layers,
                "heads":    tc.num_attention_heads,
                "hidden":   tc.hidden_size,
                "head_dim": tc.hidden_size // tc.num_attention_heads,
                "ffn_dim":  tc.intermediate_size,
            }
        }

if __name__ == "__main__":
    import requests
    from PIL import Image

    # ── Load model ────────────────────────────────────────
    loader = CLIPLoader(device="cuda")
    loader.load()
    loader.count_parameters()

    # ── Attention head structure ──────────────────────────
    heads = loader.get_attention_head_info()
    print("\nAttention Head Structure:")
    for modality, info in heads.items():
        print(f"  [{modality}]")
        for k, v in info.items():
            print(f"    {k}: {v}")

    # ── Quick inference test ──────────────────────────────
    print("\nRunning inference test...")
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    try:
        img = Image.open(requests.get(url, stream=True).raw).convert("RGB")
        print("✓ Test image loaded")
    except Exception:
        img = Image.new("RGB", (224, 224), color=(100, 100, 100))
        print("⚠ No internet — using blank image")

    texts = ["a photo of cats", "a photo of dogs", "two cats sleeping"]

    img_emb = loader.encode_images([img])
    txt_emb = loader.encode_texts(texts)
    sims    = (img_emb @ txt_emb.T).squeeze()

    print("\nSimilarity Scores:")
    for text, score in zip(texts, sims.tolist()):
        print(f"  {score:.4f}  '{text}'")

    import torch
    print(f"\nVRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print("\n✅ CLIPLoader working correctly!")