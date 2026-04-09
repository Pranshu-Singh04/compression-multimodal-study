# shared/analysis/tsne_only.py
# Run this once — metrics already saved, just need the figures

import torch, json, os
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from transformers import CLIPModel, CLIPProcessor
from datasets import load_from_disk
import requests
from io import BytesIO
from PIL import Image

# Load saved metrics
with open("results/baselines/embedding_metrics_baseline.json") as f:
    metrics = json.load(f)
print("Loaded metrics:", json.dumps(metrics, indent=2))

# We need the actual embedding tensors for t-SNE
# Re-encode just 200 samples (faster, enough for t-SNE visualization)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

dataset = load_from_disk(
    r"C:\Users\Pranshu\Documents\compression-multimodal-study\shared\data\coco_val_5k"
)
dataset = dataset.select(range(200))  # 200 is enough for t-SNE

def fetch_image(url):
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return Image.open(BytesIO(r.content)).convert("RGB")

image_embs = []
with torch.no_grad():
    for i, item in enumerate(dataset):
        if i % 20 == 0: print(f"  {i}/200", end="\r")
        try:
            img = fetch_image(item["coco_url"])
            img_inputs = processor(images=img, return_tensors="pt").to(device)
            vision_out = model.vision_model(pixel_values=img_inputs["pixel_values"])
            img_feat = model.visual_projection(vision_out.pooler_output)
            image_embs.append(img_feat.detach().cpu())
        except:
            continue

image_embs = F.normalize(torch.cat(image_embs), dim=-1)
print(f"\nEncoded {len(image_embs)} images for t-SNE")

# t-SNE — fix: use max_iter instead of n_iter (scikit-learn >= 1.2)
import sklearn
print(f"scikit-learn version: {sklearn.__version__}")

tsne_kwargs = dict(n_components=2, random_state=42, perplexity=30)
try:
    tsne = TSNE(**tsne_kwargs, max_iter=1000)   # sklearn >= 1.2
except TypeError:
    tsne = TSNE(**tsne_kwargs, n_iter=1000)     # sklearn < 1.2

print("Running t-SNE...")
coords = tsne.fit_transform(image_embs.numpy())

os.makedirs("figures", exist_ok=True)

plt.figure(figsize=(8, 6))
plt.scatter(coords[:, 0], coords[:, 1], alpha=0.5, s=12,
            c="steelblue", edgecolors="none")
plt.title(f"CLIP image embeddings — baseline (200 COCO val images)")
plt.xlabel("t-SNE dim 1")
plt.ylabel("t-SNE dim 2")
plt.tight_layout()
plt.savefig("figures/clip_embeddings_baseline.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/clip_embeddings_baseline.png")

# Similarity histogram using saved metrics
# Reconstruct matched/unmatched arrays for the histogram
# from the full 493-sample run — approximate with current 200 sample run
txt_inputs_list = []
with torch.no_grad():
    ds2 = load_from_disk(
        r"C:\Users\Pranshu\Documents\compression-multimodal-study\shared\data\coco_val_5k"
    ).select(range(200))
    text_embs = []
    for item in ds2:
        cap = item["captions"]
        if isinstance(cap, list): cap = cap[0]
        try:
            txt_in = processor(text=cap, return_tensors="pt",
                               padding=True, truncation=True, max_length=77).to(device)
            text_out = model.text_model(input_ids=txt_in["input_ids"],
                                        attention_mask=txt_in["attention_mask"])
            txt_feat = model.text_projection(text_out.pooler_output)
            text_embs.append(txt_feat.detach().cpu())
        except:
            continue

N = min(len(image_embs), len(text_embs))
image_embs = image_embs[:N]
text_embs  = F.normalize(torch.cat(text_embs)[:N], dim=-1)

sim_matrix    = image_embs @ text_embs.T
matched_sim   = sim_matrix.diag()
mask          = ~torch.eye(N, dtype=bool)
unmatched_sim = sim_matrix[mask]

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(matched_sim.numpy(),   bins=40, alpha=0.7,
        label="Matched pairs",   color="#2196F3")
ax.hist(unmatched_sim.numpy(), bins=40, alpha=0.4,
        label="Unmatched pairs", color="#FF5722")
ax.axvline(matched_sim.mean().item(),   color="#1565C0", linestyle="--",
           linewidth=1.5, label=f"Mean matched = {matched_sim.mean().item():.3f}")
ax.axvline(unmatched_sim.mean().item(), color="#BF360C", linestyle="--",
           linewidth=1.5, label=f"Mean unmatched = {unmatched_sim.mean().item():.3f}")
ax.set_xlabel("Cosine similarity")
ax.set_ylabel("Count")
ax.set_title(f"Image-text cosine similarity (alignment gap = {metrics['alignment_gap']:.3f})")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("figures/clip_similarity_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/clip_similarity_distribution.png")
print("\n✅ Done. All figures saved.")