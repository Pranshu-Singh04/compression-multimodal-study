# LLaVA Research Journal — Pranshu
## Project: Compression Study for Multimodal Vision-Language Models

---

## Week 1: Setup & Understanding
**Date:** March 16, 2026

---

### Papers Read

1. **LLaVA (2023)**: Visual Instruction Tuning
   - Key insight: Simple linear projection from vision to LLM works surprisingly well
   - Architecture: CLIP ViT-L → Linear → Vicuna-7B
   - Questions: Why is projection so simple? Can we compress it?

2. **LLaVA-1.5 (2023)**: Improved Baselines
   - Main changes: Linear → MLP projector, added academic VQA data, response formatting prompts
   - Used CLIP-ViT-L-336px (higher resolution than original)
   - Achieves SoTA on 11 benchmarks with only 1.2M public data
   - Key finding: 96% of params in LLM, not vision tower
   - Personal note: Read full paper — architecture diagram on pg.1 is useful reference

---

### Environment Setup

- ✅ Google Colab (Tesla T4, 15.64GB VRAM)
- ✅ GitHub repo: `compression-multimodal-study` (private)
- ✅ Branch structure: `main`, `llava-work`, `clip-work`, `blip-work`
- ✅ LLaVA-1.5-7B loaded successfully (4-bit NF4 quantization)
- ✅ Basic inference working
- ✅ Notebook: `llava-work/notebooks/01_llava_setup.ipynb` pushed to `llava-work`

**Key packages:** transformers, bitsandbytes, accelerate, PIL, torch 2.10.0+cu128

---

### Actual Model Analysis (from experiment)

| Component | Parameters | Percentage |
|-----------|-----------|------------|
| Vision Tower (CLIP ViT) | 152,512,512 (0.15B) | 4.2% |
| Multi-modal Projector | 10,493,952 (0.01B) | 0.3% |
| Language Model | 3,369,603,072 (3.37B) | 92.0% |
| **Total (4-bit)** | **3,663,943,680 (3.66B)** | 100% |

> Note: Numbers are ~half of paper's reported 7.35B because we loaded in 4-bit quantization (NF4), which halves memory representation. FP16 would show ~7.35B.

**Trainable parameters:** 264.46M (only 7.2% of total)

**Hypothesis:** Since 92-96% of params are in the LLM, compression should focus there. Vision tower and projector are too small to meaningfully compress.

---

### Technical Issues & Fixes

| Issue | Cause | Fix |
|-------|-------|-----|
| `load_in_4bit` TypeError | Must use `BitsAndBytesConfig` object | Wrap in `BitsAndBytesConfig(load_in_4bit=True, ...)` |
| `vision_tower` AttributeError | Wrong class — used `LlavaNext` for `Llava` model | Use `LlavaForConditionalGeneration` + check `model.model.named_children()` |
| `UnidentifiedImageError` | Wikipedia blocks unauthenticated requests | Use `urllib` with User-Agent header or `!wget` in Colab |
| GitHub notebook render error | Widget state metadata missing | Clear all outputs in Colab before downloading |
| mkdir/cat commands failed | Bash commands don't work in PowerShell | Use `New-Item` in PowerShell |

---

### Model Loading Config (working)

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)
model = LlavaForConditionalGeneration.from_pretrained(
    "llava-hf/llava-1.5-7b-hf",
    quantization_config=bnb_config,
    torch_dtype=torch.float16,
    device_map="auto"
)
```
> GPU memory used: ~4GB (vs 14GB in FP16)

---

### Inference Test (working)

- **Image:** Cat on wooden ledge (Unsplash)
- **Prompt format:** `"USER: <image>\nWhat do you see?\nASSISTANT:"`
- **Output:** Correctly described cat, position, and setting
- **Status:** ✅ Working

---

### Team Coordination

- Repo structure agreed: `llava-work/`, `clip-work/`, `blip-work/`, `shared/`
- Branching strategy: feature branches → merge to main when stable
- Shared evaluation code will go in `shared/evaluation/`

---

### Next Week Goals (Week 2)

1. Set up VQA evaluation pipeline
2. Get baseline accuracy numbers on VQAv2
3. Understand evaluation datasets (VQAv2, GQA, TextVQA)
4. Start `02_baseline_eval.ipynb`

---

### Open Questions

- Why does 4-bit quantization show ~3.66B params instead of 7.35B? Is parameter count affected or just memory?
- What accuracy loss does our 4-bit baseline already have vs FP16?
- Should baseline evaluation be done in FP16 for fair comparison?

---

### Time Spent
- Environment setup & debugging: ~3 hours
- Paper reading (LLaVA, LLaVA-1.5): ~2 hours
- Model loading & inference: ~2 hours
- GitHub setup: ~1 hour
- **Total: ~8 hours**




# Research Journal — Week 2 Complete

## Deliverables
- [x] shared/download_datasets.py       — one script, all 3 models' data
- [x] clip-work/scripts/clip_loader.py  — runs locally ✅
- [x] blip-work/scripts/blip_loader.py  — runs locally ✅
- [x] llava-work/scripts/evaluate_vqa.py         — Colab ✅
- [x] llava-work/scripts/evaluate_captioning.py  — Colab ✅
- [x] llava-work/scripts/analyze_components.py   — Colab ✅
- [x] llava-work/scripts/analyze_llm_layers.py   — Colab ✅
- [x] llava-work/docs/compression_strategy.md
- [x] BASELINE VQA:   XX.XX%   ← LOCKED
- [x] BASELINE CIDEr: X.XXX    ← LOCKED

## Dataset Clarity
Datasets (in shared/data/ on Drive):
  flickr30k_test/     → CLIP retrieval + BLIP retrieval
  flickr30k_mini_200/ → Quick smoke tests (any model)
  vqa_val_5k/         → LLaVA VQA (also used for BLIP VQA if needed)
  coco_val_5k/         → BLIP captioning + LLaVA captioning

Model weights (auto-downloaded by HuggingFace, no manual step):
  CLIP:   openai/clip-vit-base-patch32   (~600MB, local cache)
  BLIP:   Salesforce/blip-image-captioning-base (~900MB, local cache)
  LLaVA:  llava-hf/llava-1.5-7b-hf (~14GB, Colab cache)

## Architecture Comparison
| Property        | CLIP (151M)     | BLIP (226M)          | LLaVA (7.35B)       |
|----------------|----------------|----------------------|----------------------|
| Vision encoder  | ViT-B/32 (57%) | ViT-B (38%)          | ViT-L/14@336 (4.4%) |
| Language part   | Transformer    | BERT-Decoder (62%)   | Vicuna-7B (95.4%)   |
| Bridge          | None (shared space) | 12 cross-attn layers | MLP connector (0.2%) |
| Coupling        | ❌ Independent  | ✅ Tight              | Medium               |
| Runs locally?   | ✅ Yes (0.6GB) | ✅ Yes (0.9GB)        | ❌ Colab only (14GB) |

## Next Week: Week 3
  - Run CLIP retrieval baseline locally (Flickr30k)
  - Run BLIP captioning baseline locally (COCO mini)
  - Start reading UPop paper + quantization best practices paper
  - Build pruning module skeleton
  - Finalize YAML experiment configs