# blip-work/blip_loader.py
"""
BLIP Model Loader + Test
Run: python blip_loader.py
Expected: parameter table + cross-attention analysis + caption + VRAM
"""
 
import torch
import torch.nn as nn
from transformers import BlipProcessor, BlipForConditionalGeneration
from typing import Dict, List, Tuple
 
 
class BLIPLoader:
    """
    Loads Salesforce/blip-image-captioning-base.
    Runs on RTX 4060: ~0.9 GB VRAM in FP32.
 
    Architecture (Encoder-Decoder with Cross-Attention):
      Image → ViT-B (12L, 12H, d=768) → patch tokens [K, V]
                                                ↓ cross-attn × 12 layers
      Text  → BERT-Decoder (12L) → Q ───────────┘ → next token
 
    KEY DIFFERENCE FROM CLIP:
      Text decoder reads vision features at EVERY decoder layer via cross-attn.
      Pruning vision encoder changes K,V → error propagates through 12 layers.
      BLIP is MORE sensitive to vision-side compression than CLIP.
 
    Three training objectives:
      ITC — contrastive (like CLIP, aligns global embeddings)
      ITM — binary matching (fine-grained vision-language check)
      LM  — autoregressive captioning (conditioned on image)
    """
 
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model_name = "Salesforce/blip-image-captioning-base"
        self.model = None
        self.processor = None
 
    def load(self):
        print(f"[BLIP] Loading {self.model_name} ...")
        print("       (~900MB download on first run, cached after)")
        self.processor = BlipProcessor.from_pretrained(self.model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32
        )
        self.model.to(self.device)
        self.model.eval()
        vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
        size = sum(p.numel() for p in self.model.parameters()) * 4 / 1e6
        print(f"[BLIP] Ready | FP32 size: {size:.0f} MB | VRAM used: {vram:.2f} GB")
 
    def get_components(self) -> Dict[str, nn.Module]:
        return {
            "vision_encoder": self.model.vision_model,
            "text_decoder":   self.model.text_decoder,
        }
 
    def count_parameters(self) -> Dict[str, int]:
        components = self.get_components()
        total = sum(p.numel() for p in self.model.parameters())
        counts = {}
        print(f"\n{'='*52}")
        print(f"  BLIP Parameter Breakdown")
        print(f"{'='*52}")
        print(f"  {'Component':<25} {'Params':>12}   {'%':>5}")
        print(f"  {'-'*46}")
        for name, module in components.items():
            n = sum(p.numel() for p in module.parameters())
            counts[name] = n
            print(f"  {name:<25} {n:>12,}   {100*n/total:>4.1f}%")
        print(f"  {'-'*46}")
        print(f"  {'TOTAL':<25} {total:>12,}   100.0%")
        print(f"  FP32 disk size: ~{total*4/1e6:.0f} MB")
        print(f"{'='*52}\n")
        counts["total"] = total
        return counts
 
    def analyze_cross_attention(self) -> List[Tuple[str, int]]:
        """
        Find all cross-attention layers in the text decoder.
        These are the vision→language bridge.
        Each layer reads image features as K,V.
        """
        ca_layers = []
        for name, module in self.model.named_modules():
            if hasattr(module, 'crossattention'):
                n = sum(p.numel() for p in module.crossattention.parameters())
                ca_layers.append((name, n))
 
        total_ca  = sum(n for _, n in ca_layers)
        total_all = sum(p.numel() for p in self.model.parameters())
 
        print(f"  BLIP Cross-Attention Bridge Analysis")
        print(f"  {'─'*48}")
        print(f"  Number of CA layers:    {len(ca_layers)}")
        print(f"  Params per CA layer:    {ca_layers[0][1]/1e6:.2f}M  (approx)")
        print(f"  Total CA params:        {total_ca/1e6:.1f}M")
        print(f"  CA % of model:          {100*total_ca/total_all:.1f}%")
        print(f"  {'─'*48}")
        print(f"  ⚠  Vision encoder pruning propagates error through")
        print(f"     ALL {len(ca_layers)} cross-attention layers during generation.")
        print(f"     This is why BLIP degrades faster than CLIP")
        print(f"     under the same vision-side pruning ratio.\n")
 
        return ca_layers
 
    def caption_image(self, pil_image, max_length: int = 50) -> str:
        """Generate a caption for a PIL image."""
        inp = self.processor(
            images=pil_image, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_length=max_length)
        return self.processor.decode(out[0], skip_special_tokens=True)
 
    def get_vision_cls_token(self, pil_image) -> torch.Tensor:
        """
        Extract CLS token from vision encoder.
        Shape: [1, 768] — used for ITC retrieval.
        """
        inp = self.processor(
            images=pil_image, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.model.vision_model(
                pixel_values=inp["pixel_values"]
            )
        return out.last_hidden_state[:, 0, :]   # CLS token
 
 
# ─────────────────────────────────────────────────────────────────────
# THIS IS WHAT WAS MISSING — nothing ran without this block
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import requests
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

    loader = BLIPLoader(device=device)
    loader.load()
    loader.count_parameters()
    loader.analyze_cross_attention()

    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    print("Loading test image...")
    try:
        img = Image.open(requests.get(url, stream=True, timeout=10).raw).convert("RGB")
    except Exception as e:
        print(f"No internet ({e}), using dummy image")
        import numpy as np
        img = Image.fromarray((np.random.rand(224,224,3)*255).astype("uint8"))

    caption = loader.caption_image(img)
    print(f"\nBLIP Caption: '{caption}'")

    if device == "cuda":
        print(f"VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("\n✅ BLIP loader working!")