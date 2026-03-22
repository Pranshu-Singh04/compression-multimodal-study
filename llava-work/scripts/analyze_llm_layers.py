# llava-work/scripts/analyze_llm_layers.py
# Run on Colab

import torch, pandas as pd
from transformers import LlavaForConditionalGeneration

model = LlavaForConditionalGeneration.from_pretrained(
    "llava-hf/llava-1.5-7b-hf",
    torch_dtype=torch.float16, device_map="auto"
)

rows = []
for i, layer in enumerate(model.language_model.model.layers):
    total  = sum(p.numel() for p in layer.parameters())
    attn_n = sum(p.numel() for p in layer.self_attn.parameters())
    mlp_n  = sum(p.numel() for p in layer.mlp.parameters())
    rows.append({
        "Layer":     i,
        "Total_M":   round(total/1e6, 1),
        "Attn_M":    round(attn_n/1e6, 1),
        "MLP_M":     round(mlp_n/1e6, 1),
        "Attn_%":    round(100*attn_n/total, 1),
        "MLP_%":     round(100*mlp_n/total, 1),
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
print(f"\nMLP is {df['MLP_%'].mean():.0f}% of each layer on average")
print("→ MLP layers are the better pruning target (more redundancy than attention)")

df.to_csv("/content/drive/MyDrive/vlm_compression/results/llm_layer_breakdown.csv",
          index=False)
print("Saved CSV.")