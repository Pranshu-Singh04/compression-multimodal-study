# LLaVA-1.5-7B Compression Strategy

**Date**: Week 2
**Baseline VQA**:    XX.XX%   ← fill in from Day 5 results
**Baseline BLEU-4**: X.XXX    ← fill in
**Baseline CIDEr**:  X.XXX    ← fill in

## Component Breakdown (from analyze_components.py)
| Component        | Params | %    | Compression Plan          |
|-----------------|--------|------|---------------------------|
| Vision Tower    | 303M   | 4.4% | Light pruning 10-30% only |
| MLP Connector   | 17M    | 0.2% | DO NOT COMPRESS           |
| Language Model  | 7.03B  | 95.4%| INT8 first, then INT4     |

## Week 4–7 Experiment Matrix
### Pruning (Week 4)
  - LLM only: 10%, 30%, 50%
  - Vision only: 10%, 30%, 50%
  - Both: 30%

### Quantization (Week 5–6)
  - LLM INT8 → expect ~2× compression, <2% accuracy drop
  - LLM INT4 → expect ~4× compression, 3-5% drop (threshold to watch)
  - Vision INT8 → test sensitivity

## Key Research Hypotheses
1. Captioning degrades faster than VQA under same compression
   (generation needs precise token probs; VQA just needs the right word)
2. Vision encoder is bottleneck despite being only 4.4% of params
3. LLM INT8 is safe; INT4 is where degradation becomes non-linear
4. BLIP (coupled) more sensitive to vision pruning than CLIP (independent)