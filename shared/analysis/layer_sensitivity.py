import torch
import torch.nn as nn
from transformers import CLIPModel, BlipForQuestionAnswering
import json, os

def analyze_layers(model, model_name):
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            W = module.weight.data
            row = {
                "model":    model_name,
                "layer":    name,
                "shape":    list(W.shape),
                "mean_abs": round(W.abs().mean().item(), 5),
                "std":      round(W.std().item(), 5),
                "sparsity_potential": round(
                    (W.abs() < 0.01).float().mean().item(), 5
                ),
            }
            row["sensitivity_tier"] = (
                "HIGH" if row["sparsity_potential"] < 0.05 else
                "MED"  if row["sparsity_potential"] < 0.15 else
                "LOW"
            )
            rows.append(row)
    return rows

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
blip = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

all_rows = analyze_layers(clip, "CLIP") + analyze_layers(blip, "BLIP")

# Print sorted by sparsity_potential ascending (most protected first)
all_rows.sort(key=lambda x: x["sparsity_potential"])

print(f"\n{'Model':<6} {'Layer':<55} {'Sp.Pot':>6} {'Tier':<5}")
print("-" * 80)
for r in all_rows[:20]:  # top 20 most protected
    print(f"{r['model']:<6} {r['layer'][:54]:<55} {r['sparsity_potential']:>6.3f} {r['sensitivity_tier']:<5}")

print("\n--- Top 10 pruning candidates (lowest sensitivity) ---")
for r in sorted(all_rows, key=lambda x: x["sparsity_potential"], reverse=True)[:10]:
    print(f"{r['model']:<6} {r['layer'][:54]:<55} {r['sparsity_potential']:>6.3f} {r['sensitivity_tier']:<5}")

os.makedirs("results/baselines", exist_ok=True)
with open("results/baselines/layer_sensitivity.json", "w") as f:
    json.dump(all_rows, f, indent=2)
print("\nSaved to results/baselines/layer_sensitivity.json")