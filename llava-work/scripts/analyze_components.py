# llava-work/scripts/analyze_components.py
# Run on Colab — requires LLaVA loaded

import torch, json
from transformers import LlavaForConditionalGeneration
import matplotlib.pyplot as plt

print("=" * 65)
print("LLaVA-1.5-7B COMPONENT ANALYSIS")
print("=" * 65)

model = LlavaForConditionalGeneration.from_pretrained(
    "llava-hf/llava-1.5-7b-hf",
    torch_dtype=torch.float16, device_map="auto"
)

components = {
    "Vision Tower (ViT-L/14@336)": model.vision_tower,
    "MLP Connector (2-layer)":     model.multi_modal_projector,
    "Language Model (Vicuna-7B)":  model.language_model,
}

total  = sum(p.numel() for p in model.parameters())
stats  = {}

print(f"\n  {'Component':<35} {'Params':>15}  {'%':>6}")
print(f"  {'─'*58}")
for name, module in components.items():
    n = sum(p.numel() for p in module.parameters())
    stats[name] = n
    note = {
        "Vision Tower (ViT-L/14@336)": "⚠ small but may be bottleneck",
        "MLP Connector (2-layer)":     "✗ skip — 0.2%, too risky",
        "Language Model (Vicuna-7B)":  "✓ PRIMARY TARGET (quantize)",
    }[name]
    print(f"  {name:<35} {n:>15,}  {100*n/total:>5.1f}%  {note}")

print(f"  {'─'*58}")
print(f"  {'TOTAL':<35} {total:>15,}  100.0%")
print(f"  BF16 size: {total*2/1e9:.1f} GB")

# Save
out = "/content/drive/MyDrive/vlm_compression/results/component_analysis.json"
with open(out, 'w') as f:
    json.dump({"total": total,
               "components": {k: {"params": v, "pct": round(100*v/total,2)}
                               for k, v in stats.items()}}, f, indent=2)
print(f"\nSaved to {out}")

# Pie chart
fig, ax = plt.subplots(figsize=(8, 6))
ax.pie(list(stats.values()), labels=list(stats.keys()),
       autopct='%1.1f%%', colors=['#3498db','#e74c3c','#2ecc71'],
       startangle=90)
ax.set_title('LLaVA Parameter Distribution', fontsize=13, fontweight='bold')
plt.tight_layout()
fig_path = "/content/drive/MyDrive/vlm_compression/figures/component_breakdown.png"
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
print(f"Figure saved to {fig_path}")