# Compression Strategy
**Project**: Systematic Compression of Multimodal Vision-Language Models  
**Phase**: Week 3 — Analysis complete, compression not yet started  
**Branch**: llava → main (PR pending)

---

## 1. Locked Baseline Metrics (Week 2, Colab A100, 5000 samples, 0 errors)

| Model | Task        | Metric         | Value   | Floor (stop if below) |
|-------|-------------|----------------|---------|----------------------|
| LLaVA | VQA         | Fuzzy accuracy | 39.76%  | 34.76% (−5pp)        |
| LLaVA | VQA         | Exact accuracy | 65.76%  | — (reference only)   |
| LLaVA | Captioning  | CIDEr          | 0.8279  | 0.7451 (−10%)        |
| LLaVA | Captioning  | BLEU-4         | 0.2654  | 0.2389 (−10%)        |

> **Note on VQA accuracy**: exact accuracy (65.76%) uses normalize_answer +
> vqa_soft_match fuzzy logic. The 39.76% figure is from an earlier simpler
> matching pass and is kept as the conservative floor baseline.
> Compression experiments will use the 39.76% floor to be safe.

---

## 2. Embedding Analysis (Week 3, CLIP baseline, 493 COCO val samples)

| Metric                | Value  | Healthy range       | Status |
|-----------------------|--------|---------------------|--------|
| mean_matched_cosine   | 0.3058 | 0.28 – 0.35         | ✅     |
| std_matched_cosine    | 0.0352 | —                   | —      |
| mean_unmatched_cosine | 0.1514 | 0.02 – 0.08*        | note   |
| alignment_gap         | 0.1544 | 0.20 – 0.32*        | note   |
| min_matched           | 0.2070 | —                   | —      |
| max_matched           | 0.4116 | —                   | —      |

> *mean_unmatched and alignment_gap are outside textbook ranges because
> COCO val images are semantically dense — many "unmatched" pairs share
> visual concepts (people, food, animals). This is expected, not a bug.
> The alignment_gap of 0.1544 is the Week 3 reference point.
> **Compression alert**: if alignment_gap drops below 0.10 after pruning,
> cross-modal alignment has meaningfully degraded — stop and report.

---

## 3. Architecture + Component Breakdown

*From component_breakdown.py — real numbers, not estimates.*

| Model | Component         | Params (M) | % of Model | Sensitivity Tier |
|-------|-------------------|------------|------------|------------------|
| CLIP  | vision_encoder    | 87.5       | 57.8%      | MED              |
| CLIP  | text_encoder      | 63.2       | 41.8%      | MED              |
| CLIP  | visual_projection | 0.4        | 0.3%       | HIGH — do not prune |
| CLIP  | text_projection   | 0.3        | 0.2%       | HIGH — do not prune |
| CLIP  | **TOTAL**         | **151.3**  | 100%       |                  |
| BLIP  | vision_encoder    | 86.1       | 22.4%      | MED              |
| BLIP  | text_encoder      | 137.3      | 35.7%      | HIGH             |
| BLIP  | text_decoder      | 161.3      | 41.9%      | HIGH             |
| BLIP  | **TOTAL**         | **384.7**  | 100%       |                  |
| LLaVA | vision_tower      | 303.0      | 4.4%       | MED              |
| LLaVA | mlp_connector     | 17.0       | 0.2%       | DO NOT TOUCH     |
| LLaVA | language_model    | 7030.0     | 95.4%      | MED–HIGH         |
| LLaVA | **TOTAL**         | **7350.0** | 100%       |                  |

---

## 4. Layer Sensitivity Findings

*From layer_sensitivity.py — sparsity potential = fraction of weights with |w| < 0.01.*

### Top pruning candidates (LOW sensitivity = safe to prune aggressively)

| Model | Layer                                          | Sparsity Potential | Tier |
|-------|------------------------------------------------|--------------------|------|
| CLIP  | vision_model.encoder.layers.0.mlp.fc2          | 0.760              | LOW  |
| CLIP  | vision_model.encoder.layers.1.mlp.fc2          | 0.701              | LOW  |
| CLIP  | text_model.encoder.layers.0.mlp.fc2            | 0.694              | LOW  |
| CLIP  | text_model.encoder.layers.2.mlp.fc2            | 0.668              | LOW  |
| CLIP  | text_model.encoder.layers.1.mlp.fc2            | 0.667              | LOW  |
| CLIP  | vision_model.encoder.layers.0.self_attn.out_proj | 0.666            | LOW  |
| CLIP  | vision_model.encoder.layers.2.mlp.fc2          | 0.663              | LOW  |
| CLIP  | vision_model.encoder.layers.3.mlp.fc2          | 0.657              | LOW  |
| CLIP  | vision_model.encoder.layers.1.self_attn.out_proj | 0.656            | LOW  |
| CLIP  | text_model.encoder.layers.3.mlp.fc2            | 0.654              | LOW  |

### Most protected layers (MED sensitivity = prune conservatively)

| Model | Layer                                                        | Sparsity Potential | Tier |
|-------|--------------------------------------------------------------|--------------------|------|
| BLIP  | text_decoder.bert.encoder.layer.11.attention.self.key        | 0.100              | MED  |
| BLIP  | text_decoder.bert.encoder.layer.11.attention.self.query      | 0.106              | MED  |
| BLIP  | text_decoder.bert.encoder.layer.10.attention.self.key        | 0.107              | MED  |
| BLIP  | text_decoder.bert.encoder.layer.10.attention.self.query      | 0.113              | MED  |
| BLIP  | text_decoder.bert.encoder.layer.9.attention.self.key         | 0.117              | MED  |

### Key observations from sensitivity analysis

1. **CLIP early MLP layers are highly redundant** — fc2 layers in the first
   four encoder blocks have sparsity potential 0.65–0.76, meaning 65–76% of
   weights are already near-zero. These are the safest pruning targets.

2. **CLIP self_attn.out_proj layers are also redundant** — output projection
   layers in early attention blocks score 0.65+. Structured head pruning is
   viable here.

3. **BLIP text_decoder attention is the most protected structure** — all
   attention query/key layers in the decoder score 0.10–0.13, the lowest
   sparsity potential of any layer across both models. This means the decoder
   attention weights are actively used and non-redundant. Pruning here risks
   caption quality collapse.

4. **No HIGH sensitivity (< 0.05) layers found** in CLIP or BLIP, which means
   all layers have at least some redundancy. However BLIP decoder attention
   layers at ~0.10 should be treated as HIGH in practice.

---

## 5. Compression Order Rationale

Pruning is applied **before** quantization for all three models. The reasoning:

- Pruning is a structural decision — it determines which weights survive
- Quantization reduces the numerical precision of surviving weights
- If quantization runs first, its rounding errors become embedded in the
  weight values that pruning then uses to compute importance scores —
  this corrupts the magnitude signal and produces worse pruning decisions
- The medical MLLM compression paper (arxiv.org/abs/2507.21976) empirically
  confirmed that prune → fine-tune → quantize consistently outperforms
  other orderings across multiple model families

For this project the order per model is:
```
CLIP:  prune → evaluate → (optional fine-tune) → quantize
BLIP:  prune → evaluate → (optional fine-tune) → quantize  
LLaVA: prune → evaluate on Colab → quantize → evaluate on Colab
```

---

## 6. Pruning Plan (Weeks 4–5)

| Component         | Model | Ratios          | Max safe | Rationale                              |
|-------------------|-------|-----------------|----------|----------------------------------------|
| vision_encoder    | CLIP  | 10, 30, 50, 70% | 70%      | fc2 layers at 0.76 sp.pot — very safe  |
| text_encoder      | CLIP  | 10, 30, 50, 70% | 70%      | fc2 layers at 0.69+ sp.pot             |
| visual_projection | CLIP  | SKIP            | 0%       | Only 0.4M params — critical bridge     |
| text_projection   | CLIP  | SKIP            | 0%       | Only 0.3M params — critical bridge     |
| vision_encoder    | BLIP  | 10, 30, 50%     | 50%      | Coupled to decoder via cross-attention |
| text_encoder      | BLIP  | 10, 30%         | 30%      | HIGH sensitivity — 137M params at risk |
| text_decoder      | BLIP  | 10% only        | 10%      | Attention sp.pot ~0.10 — very protected|
| vision_tower      | LLaVA | 10, 30%         | 30%      | Only 4.4% of total params              |
| language_model    | LLaVA | 10, 30, 50%     | 50%      | Main compression target, 95.4% params  |
| mlp_connector     | LLaVA | SKIP            | 0%       | 17M params, sole vision-language bridge|

---

## 7. Quantization Plan (Week 6)

| Component         | Model | INT8 | INT4 | Rationale                              |
|-------------------|-------|------|------|----------------------------------------|
| vision_encoder    | CLIP  | ✅   | ✅   | HIGH sp.pot — tolerates aggressive quant |
| text_encoder      | CLIP  | ✅   | test | Monitor alignment gap after INT4       |
| visual_projection | CLIP  | ✅   | ❌   | Small but critical — INT8 only         |
| text_projection   | CLIP  | ✅   | ❌   | Small but critical — INT8 only         |
| vision_encoder    | BLIP  | ✅   | ❌   | Coupled architecture — INT8 only       |
| text_encoder      | BLIP  | ✅   | ❌   | HIGH sensitivity confirmed             |
| text_decoder      | BLIP  | ✅   | ❌   | Decoder attention most protected layer |
| vision_tower      | LLaVA | ✅   | ❌   | Keep precision for visual features     |
| language_model    | LLaVA | ✅   | ✅   | Primary size reduction target          |
| mlp_connector     | LLaVA | ❌   | ❌   | DO NOT QUANTIZE — sole modal bridge    |

---

## 8. Risk Register

| Risk                                              | Model  | Likelihood | Mitigation                                      |
|---------------------------------------------------|--------|------------|-------------------------------------------------|
| Pruning visual_projection breaks retrieval R@1    | CLIP   | CRITICAL   | Never prune — marked SKIP in plan               |
| Alignment gap drops below 0.10 after pruning      | CLIP   | MED        | Stop experiment, record as finding              |
| BLIP decoder attention collapse at >10% pruning   | BLIP   | HIGH       | Cap at 10%, eval CIDEr after every step         |
| BLIP cross-attention misalignment after vision prune | BLIP | HIGH       | Eval retrieval after every BLIP prune step      |
| LLaVA INT4 LLM causes non-linear VQA degradation  | LLaVA  | MED        | Test INT4 only after INT8 confirmed stable      |
| LLaVA MLP connector compressed accidentally       | LLaVA  | LOW        | Marked SKIP — add assertion in pruning script   |
| CLIP early fc2 pruning at 70% causes attention collapse | CLIP | LOW   | Unlikely given 0.76 sp.pot — but eval R@1 after |

---

## 9. Branching Plan

| Week | Branch        | Work                              | Merge condition              |
|------|---------------|-----------------------------------|------------------------------|
| 4    | week4-clip    | CLIP pruning 10/30/50/70%         | verify_results.py ALL PASS   |
| 5    | week5-blip    | BLIP pruning, LLaVA pruning       | verify_results.py ALL PASS   |
| 6    | week6-quant   | Quantization all three models     | verify_results.py ALL PASS   |
| 7    | week7-distill | Distillation / combined methods   | verify_results.py ALL PASS   |

All merges go llava-branch → main via PR. No direct pushes to main.

---

## 10. Key Research Hypotheses

These are tested empirically in Weeks 4–7:

1. **Captioning degrades faster than VQA** under equal compression ratio —
   generation requires precise token probability distributions across the
   full vocabulary; VQA only needs the single correct output token to survive

2. **CLIP early MLP layers (fc2) are the most compressible structure**
   in this study — sparsity potential 0.65–0.76 predicts aggressive pruning
   will have minimal retrieval impact

3. **BLIP text_decoder is the compression bottleneck** despite being 41.9%
   of params — attention sp.pot of ~0.10 means these weights are actively
   used, making BLIP harder to prune than CLIP

4. **LLaVA INT8 quantization of the LLM is safe; INT4 is the threshold**
   where degradation becomes non-linear — predicted based on LLM quantization
   literature (ZeroQuant, GPTQ findings)

5. **The MLP connector in LLaVA is disproportionately critical** — 0.2% of
   total parameters but the sole bridge between visual and language modalities;
   any compression is predicted to cause catastrophic cross-modal misalignment

6. **Architecture type determines compression robustness ordering**:
   CLIP (dual-encoder, independent) > LLaVA (MLP bridge) > BLIP (coupled
   cross-attention) in terms of tolerance to weight pruning