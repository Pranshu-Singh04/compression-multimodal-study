import torch
import torch.nn as nn
from transformers import CLIPModel, BlipForQuestionAnswering

def count_components(model, component_map):
    results = []
    total = sum(p.numel() for p in model.parameters())
    for name, module in component_map.items():
        params = sum(p.numel() for p in module.parameters())
        results.append({
            "component": name,
            "params": params,
            "params_M": round(params / 1e6, 2),
            "pct": round(100 * params / total, 1)
        })
    return results, total

# --- CLIP ---
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_map = {
    "vision_encoder":      clip.vision_model,
    "text_encoder":        clip.text_model,
    "vision_projection":   clip.visual_projection,
    "text_projection":     clip.text_projection,
}
clip_rows, clip_total = count_components(clip, clip_map)

# --- BLIP ---
blip = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
blip_map = {
    "vision_encoder":    blip.vision_model,
    "text_encoder":      blip.text_encoder,
    "text_decoder":      blip.text_decoder,
}
blip_rows, blip_total = count_components(blip, blip_map)

# --- Print unified table ---
print(f"\n{'Model':<8} {'Component':<22} {'Params (M)':>10} {'% Total':>8}")
print("-" * 54)
for r in clip_rows:
    print(f"{'CLIP':<8} {r['component']:<22} {r['params_M']:>10.1f} {r['pct']:>7.1f}%")
print(f"{'':8} {'TOTAL':<22} {clip_total/1e6:>10.1f}")

print()
for r in blip_rows:
    print(f"{'BLIP':<8} {r['component']:<22} {r['params_M']:>10.1f} {r['pct']:>7.1f}%")
print(f"{'':8} {'TOTAL':<22} {blip_total/1e6:>10.1f}")

# LLaVA numbers come from your existing analyze_components.py output
print("\nLLaVA: Vision=303M (4.4%), MLP=17M (0.2%), LLM=7.03B (95.4%), Total=7.35B")
print("\nSave this output to docs/component_breakdown_results.txt")