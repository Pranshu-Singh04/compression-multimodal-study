"""
shared/analysis/embedding_analysis.py
 
Embedding quality analysis for CLIP baseline.
Uses local coco_val_5k — fetches images from coco_url at runtime.
 
Key fix: model.vision_model() and model.text_model() return
BaseModelOutputWithPooling objects. Must extract .pooler_output
and pass through visual_projection / text_projection explicitly.
Never call .cpu() directly on the output object.
 
Outputs:
  results/baselines/embedding_metrics_baseline.json
  figures/clip_embeddings_baseline.png
  figures/clip_similarity_distribution.png
"""
 
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
from datasets import load_from_disk
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import requests
from io import BytesIO
from PIL import Image
import json, os


with open('results/baselines/embedding_metrics_baseline.json') as f:
    metrics = json.load(f)
print('Metrics already saved:', metrics)
 
# ── Device ────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
 
# ── Load CLIP ─────────────────────────────────────────────────────────────
print("Loading CLIP...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("CLIP loaded\n")
 
# ── Load dataset ──────────────────────────────────────────────────────────
DATASET_PATH = r"C:\Users\Pranshu\Documents\compression-multimodal-study\shared\data\coco_val_5k"
print(f"Loading dataset from: {DATASET_PATH}")
dataset = load_from_disk(DATASET_PATH)
dataset = dataset.select(range(min(500, len(dataset))))
print(f"Dataset: {len(dataset)} samples")
print(f"Fields:  {dataset.column_names}\n")
 
# Field names confirmed from your output
URL_FIELD     = "coco_url"
CAPTION_FIELD = "captions"
 
sample0 = dataset[0]
cap0 = sample0[CAPTION_FIELD]
if isinstance(cap0, list):
    cap0 = cap0[0]
print(f"Example caption : {cap0}")
print(f"Example URL     : {sample0[URL_FIELD]}\n")
 
 
# ── Image fetch helper ────────────────────────────────────────────────────
def fetch_image(url: str, timeout: int = 10) -> Image.Image:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return Image.open(BytesIO(r.content)).convert("RGB")
 
 
# ── Encode ────────────────────────────────────────────────────────────────
# FIX: vision_model() and text_model() return BaseModelOutputWithPooling.
# Extract .pooler_output (a plain tensor), then pass through the
# projection heads to get the final 512-d CLIP embeddings.
# Never call .cpu() on the output object itself.
 
print("Encoding 500 image-caption pairs (fetching images from COCO URLs)...")
print("Expected time: ~15-20 minutes on home connection\n")
 
image_embs, text_embs = [], []
failed = 0
 
with torch.no_grad():
    for i, item in enumerate(dataset):
 
        if i % 50 == 0:
            pct = 100 * i // len(dataset)
            print(f"  [{pct:3d}%] {i}/{len(dataset)}  |  encoded: {len(image_embs)}  failed: {failed}")
 
        cap = item[CAPTION_FIELD]
        if isinstance(cap, list):
            cap = cap[0]
 
        try:
            # Fetch image
            img = fetch_image(item[URL_FIELD])
 
            # --- IMAGE EMBEDDING ---
            # processor returns pixel_values: [1, 3, 224, 224]
            img_inputs = processor(images=img, return_tensors="pt").to(device)
 
            # vision_model returns BaseModelOutputWithPooling
            # .pooler_output shape: [1, 768]
            vision_out = model.vision_model(
                pixel_values=img_inputs["pixel_values"]
            )
            # visual_projection: [1, 768] → [1, 512]
            img_feat = model.visual_projection(vision_out.pooler_output)
 
            # --- TEXT EMBEDDING ---
            txt_inputs = processor(
                text=cap,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(device)
 
            # text_model returns BaseModelOutputWithPooling
            # .pooler_output shape: [1, 512]
            text_out = model.text_model(
                input_ids=txt_inputs["input_ids"],
                attention_mask=txt_inputs["attention_mask"]
            )
            # text_projection: [1, 512] → [1, 512]
            txt_feat = model.text_projection(text_out.pooler_output)
 
            # .detach().cpu() on the tensor — NOT on the output object
            image_embs.append(img_feat.detach().cpu())
            text_embs.append(txt_feat.detach().cpu())
 
        except requests.exceptions.Timeout:
            failed += 1
            print(f"  Timeout @ {i} — skipping")
            continue
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  Error @ {i}: {e}")
            continue
 
print(f"\nDone. Encoded: {len(image_embs)}  |  Failed: {failed}")
 
if len(image_embs) == 0:
    print("ERROR: No samples encoded. Check internet connection to images.cocodataset.org")
    raise SystemExit(1)
 
# ── Normalize ─────────────────────────────────────────────────────────────
image_embs = F.normalize(torch.cat(image_embs), dim=-1)   # [N, 512]
text_embs  = F.normalize(torch.cat(text_embs),  dim=-1)   # [N, 512]
N = image_embs.shape[0]
print(f"Embedding tensors: {image_embs.shape}")
 
# ── Cosine similarity analysis ─────────────────────────────────────────────
sim_matrix    = image_embs @ text_embs.T            # [N, N]
matched_sim   = sim_matrix.diag()                   # matched pairs (diagonal)
mask          = ~torch.eye(N, dtype=bool)
unmatched_sim = sim_matrix[mask]                    # all off-diagonal
 
metrics = {
    "n_samples":             N,
    "mean_matched_cosine":   round(matched_sim.mean().item(),   4),
    "std_matched_cosine":    round(matched_sim.std().item(),    4),
    "mean_unmatched_cosine": round(unmatched_sim.mean().item(), 4),
    "std_unmatched_cosine":  round(unmatched_sim.std().item(),  4),
    "alignment_gap":         round(
        (matched_sim.mean() - unmatched_sim.mean()).item(), 4
    ),
    "min_matched":           round(matched_sim.min().item(), 4),
    "max_matched":           round(matched_sim.max().item(), 4),
}
 
print("\n" + "=" * 48)
print("EMBEDDING ANALYSIS — RESULTS")
print("=" * 48)
for k, v in metrics.items():
    print(f"  {k:<30}: {v}")
print("=" * 48)
print("\nExpected healthy ranges for CLIP ViT-B/32:")
print("  mean_matched_cosine   : 0.28 – 0.35")
print("  mean_unmatched_cosine : 0.02 – 0.08")
print("  alignment_gap         : 0.20 – 0.32")
 
# ── Save metrics ──────────────────────────────────────────────────────────
os.makedirs("results/baselines", exist_ok=True)
out_path = "results/baselines/embedding_metrics_baseline.json"
with open(out_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\nSaved: {out_path}")
 
# ── t-SNE ─────────────────────────────────────────────────────────────────
print("\nRunning t-SNE on image embeddings (~60s)...")
tsne   = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
coords = tsne.fit_transform(image_embs.numpy())   # [N, 2]
 
os.makedirs("figures", exist_ok=True)
 
plt.figure(figsize=(8, 6))
plt.scatter(coords[:, 0], coords[:, 1],
            alpha=0.5, s=12, c="steelblue", edgecolors="none")
plt.title(f"CLIP image embeddings — baseline ({N} COCO val images)")
plt.xlabel("t-SNE dim 1")
plt.ylabel("t-SNE dim 2")
plt.tight_layout()
plt.savefig("figures/clip_embeddings_baseline.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/clip_embeddings_baseline.png")
 
# ── Similarity histogram ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(matched_sim.numpy(),   bins=40, alpha=0.7,
        label="Matched pairs",   color="#2196F3")
ax.hist(unmatched_sim.numpy(), bins=40, alpha=0.4,
        label="Unmatched pairs", color="#FF5722")
ax.axvline(matched_sim.mean().item(),   color="#1565C0",
           linestyle="--", linewidth=1.5,
           label=f"Mean matched = {matched_sim.mean().item():.3f}")
ax.axvline(unmatched_sim.mean().item(), color="#BF360C",
           linestyle="--", linewidth=1.5,
           label=f"Mean unmatched = {unmatched_sim.mean().item():.3f}")
ax.set_xlabel("Cosine similarity")
ax.set_ylabel("Count")
ax.set_title(
    f"Image-text cosine similarity (alignment gap = {metrics['alignment_gap']:.3f})"
)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("figures/clip_similarity_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/clip_similarity_distribution.png")
 
print("\n✅ embedding_analysis.py complete.")
print("Add alignment_gap value to docs/compression_strategy.md")