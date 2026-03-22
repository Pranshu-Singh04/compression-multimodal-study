"""
shared/download_datasets.py

Downloads all datasets needed for CLIP, BLIP, and LLaVA evaluation.
Run this ONCE on Colab Pro. Saves to Google Drive.

Datasets:
  - Flickr30k test   → used by CLIP (retrieval) + BLIP (retrieval)
  - VQA val 5k       → used by LLaVA (VQA)
  - COCO val 5k      → used by BLIP (captioning) + LLaVA (captioning)

Total storage: ~4-5 GB on Google Drive
"""

from datasets import load_dataset
from pathlib import Path

# ── Google Drive base path ─────────────────────────────────────────────
BASE = Path("/content/drive/MyDrive/vlm_compression/data")
BASE.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("DATASET DOWNLOAD")
print(f"Saving to: {BASE}")
print("=" * 60)


def download_flickr30k():
    save_path = BASE / "flickr30k_test"
    if save_path.exists():
        print(f"\n[1/4] Flickr30k already exists — skipping")
        return
    print(f"\n[1/4] Downloading Flickr30k (~4 GB)...")
    # lmms-lab/flickr30k — clean Parquet format, no loading script
    ds = load_dataset("lmms-lab/flickr30k", split="test")
    ds.save_to_disk(str(save_path))
    print(f"  ✓ {len(ds)} examples saved")


def download_flickr30k_mini():
    save_path = BASE / "flickr30k_mini_200"
    if save_path.exists():
        print(f"\n[2/4] Flickr30k mini already exists — skipping")
        return
    print(f"\n[2/4] Creating Flickr30k mini (200 images)...")
    ds = load_dataset("lmms-lab/flickr30k", split="test")
    mini = ds.select(range(200))
    mini.save_to_disk(str(save_path))
    print(f"  ✓ 200 examples saved")

def download_vqav2_5k():
    save_path = BASE / "vqa_val_5k"
    if save_path.exists():
        print(f"\n[3/4] VQAv2 already exists — skipping")
        return
    print(f"\n[3/4] Downloading VQAv2 val (5k questions)...")
    ds = load_dataset(
        "lmms-lab/VQAv2",
        split="validation[:5000]",
        trust_remote_code=True
    )
    ds.save_to_disk(str(save_path))
    print(f"  ✓ {len(ds)} examples saved to {save_path}")


def download_coco_captions_5k():
    save_path = BASE / "coco_val_5k"
    if save_path.exists():
        print(f"\n[4/4] COCO Captions already exists — skipping")
        return
    print(f"\n[4/4] Downloading COCO Captions val (5k)...")
    ds = load_dataset(
        "phiyodr/coco2017",
        split="validation[:5000]"
    )
    ds.save_to_disk(str(save_path))
    print(f"  ✓ {len(ds)} examples saved to {save_path}")


def verify_downloads():
    """Check all datasets are present and print sizes."""
    print(f"\n{'='*60}")
    print("VERIFICATION")
    print("="*60)
    datasets = {
        "flickr30k_test":    "CLIP retrieval + BLIP retrieval",
        "flickr30k_mini_200":"Quick smoke tests",
        "vqa_val_5k":        "LLaVA VQA evaluation",
        "coco_val_5k":       "BLIP captioning + LLaVA captioning",
    }
    all_ok = True
    for name, used_by in datasets.items():
        path = BASE / name
        if path.exists():
            # Count files as proxy for examples
            n = len(list(path.iterdir()))
            print(f"  ✅ {name:<25} ({n} files) → {used_by}")
        else:
            print(f"  ❌ {name:<25} MISSING → {used_by}")
            all_ok = False

    if all_ok:
        print(f"\n✅ All datasets ready!")
    else:
        print(f"\n❌ Some datasets missing — re-run script")


if __name__ == "__main__":
    download_flickr30k()
    download_flickr30k_mini()
    download_vqav2_5k()
    download_coco_captions_5k()
    verify_downloads()
    print("\nDone! Datasets saved to Google Drive.")
    print("These will persist across Colab sessions.")