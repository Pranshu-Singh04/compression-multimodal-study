import torch
import torch.nn as nn
from transformers import BlipProcessor, BlipForConditionalGeneration
from typing import Dict
from PIL import Image
import requests
 
 
class BLIPLoader:
    """
    Loads Salesforce/blip-image-captioning-base.
    Runs locally on RTX 4060 (~0.9 GB VRAM in FP32).
 
    Architecture — Encoder-Decoder with Cross-Attention:
      Image  → ViT-B (12L, 12H, d=768) → [patch tokens as K,V]
                                                  ↓ cross-attn × 12 layers
      Text   → BERT-Decoder (12L) → Q ───────────┘ → tokens → caption output
 
    KEY DIFFERENCE FROM CLIP:
      Text decoder READS vision features via cross-attention every layer.
      Pruning vision encoder → K,V matrices change →
      error propagates through all 12 cross-attention layers.
      BLIP is MORE sensitive to vision-side compression than CLIP.
    """
 
    MODEL_ID = "Salesforce/blip-image-captioning-base"
 
    def __init__(self, device: str = None):
        # Auto-detect GPU/CPU — no crash if CUDA not available
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        print(f"[BLIP] Using device: {self.device}")
        self.model     = None
        self.processor = None
 
    def load(self):
        print(f"[BLIP] Loading {self.MODEL_ID}...")
        print(f"       (~900MB on first run, cached after)")
 
        self.processor = BlipProcessor.from_pretrained(self.MODEL_ID)
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.MODEL_ID,
            torch_dtype=torch.float32   # explicit — avoids dtype mismatch bugs
        )
        self.model.to(self.device).eval()
 
        if self.device == "cuda":
            vram = torch.cuda.memory_allocated() / 1e9
            print(f"[BLIP] Ready | VRAM: {vram:.2f} GB")
        else:
            print(f"[BLIP] Ready | Running on CPU")
 
    def get_components(self) -> Dict[str, nn.Module]:
        if self.model is None:
            raise RuntimeError("Call .load() before .get_components()")
        return {
            "vision_encoder": self.model.vision_model,
            "text_decoder":   self.model.text_decoder,
        }
 
    def count_parameters(self) -> Dict[str, int]:
        if self.model is None:
            raise RuntimeError("Call .load() first")
        components = self.get_components()
        total      = sum(p.numel() for p in self.model.parameters())
        counts     = {}
 
        print(f"\n{'='*52}")
        print(f"  BLIP Parameter Breakdown ({self.MODEL_ID})")
        print(f"{'='*52}")
        print(f"  {'Component':<25} {'Params':>12}  {'%':>6}")
        print(f"  {'─'*45}")
        for name, module in components.items():
            n            = sum(p.numel() for p in module.parameters())
            counts[name] = n
            print(f"  {name:<25} {n:>12,}  {100*n/total:>5.1f}%")
        print(f"  {'─'*45}")
        print(f"  {'TOTAL':<25} {total:>12,}")
        print(f"  FP32 size: {total * 4 / 1e6:.0f} MB")
        print(f"{'='*52}\n")
        counts["total"] = total
        return counts
 
    def caption_image(self, pil_image, max_length: int = 50) -> str:
        """Generate a caption for a single PIL image."""
        if self.model is None:
            raise RuntimeError("Call .load() first")
        inp = self.processor(images=pil_image, return_tensors="pt")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            out = self.model.generate(**inp, max_length=max_length)
        return self.processor.decode(out[0], skip_special_tokens=True)
 
    def analyze_cross_attention(self):
        """
        Count cross-attention params — the vision to language bridge.
        These are what make BLIP more compression-sensitive than CLIP.
        """
        if self.model is None:
            raise RuntimeError("Call .load() first")
 
        ca_layers = []
        for name, module in self.model.named_modules():
            if hasattr(module, 'crossattention'):
                n = sum(p.numel() for p in module.crossattention.parameters())
                ca_layers.append((name, n))
 
        if not ca_layers:
            print("  No cross-attention layers found.")
            return ca_layers
 
        total_ca  = sum(n for _, n in ca_layers)
        total_all = sum(p.numel() for p in self.model.parameters())
 
        print(f"\n  {'='*52}")
        print(f"  BLIP Cross-Attention Bridge")
        print(f"  {'='*52}")
        print(f"  Layers found:     {len(ca_layers)}")
        print(f"  Params per layer: {ca_layers[0][1] / 1e6:.2f}M (approx)")
        print(f"  Total CA params:  {total_ca / 1e6:.1f}M")
        print(f"  Pct of model:     {100 * total_ca / total_all:.1f}%")
        print(f"  {'─'*52}")
        print(f"  Vision pruning error propagates through")
        print(f"  ALL {len(ca_layers)} cross-attention layers.")
        print(f"  {'='*52}\n")
        return ca_layers
 
 
# ─────────────────────────────────────────────────────────────────────
# Run this file directly to verify everything works:
#   python blip_loader.py
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
 
    print("\n" + "="*60)
    print("  BLIP LOADER TEST")
    print("="*60)
 
    # Step 1: Load model
    loader = BLIPLoader()       # auto-detects CUDA or CPU
    loader.load()
 
    # Step 2: Parameter breakdown
    counts = loader.count_parameters()
 
    # Step 3: Cross-attention analysis
    loader.analyze_cross_attention()
 
    # Step 4: Caption a real image
    print("  Testing caption generation...")
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    try:
        img = Image.open(requests.get(url, stream=True).raw).convert("RGB")
        print("  Test image loaded from web")
    except Exception:
        # Fallback: blank image if no internet
        img = Image.new("RGB", (224, 224), color=(100, 149, 237))
        print("  No internet — using blank test image")
 
    caption = loader.caption_image(img)
    print(f"\n  Generated caption: '{caption}'")
 
    # Step 5: Final summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Model:          {loader.MODEL_ID}")
    print(f"  Device:         {loader.device}")
    print(f"  Total params:   {counts['total']:,}")
    print(f"  Vision encoder: {counts['vision_encoder']:,}  "
          f"({100*counts['vision_encoder']/counts['total']:.1f}%)")
    print(f"  Text decoder:   {counts['text_decoder']:,}  "
          f"({100*counts['text_decoder']/counts['total']:.1f}%)")
    if loader.device == "cuda":
        print(f"  VRAM used:      {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"{'='*60}")
    print(f"\n  BLIPLoader working correctly!\n")