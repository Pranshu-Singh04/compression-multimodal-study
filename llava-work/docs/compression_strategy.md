# LLaVA-1.5-7B Compression Strategy

**Date**: Week 3
**Baseline VQA Exact**:  65.76%
**Baseline VQA Fuzzy**:  69.40%
**Baseline BLEU-4**:     0.2625
**Baseline CIDEr**:      0.8189
**Samples**: 5000 | **Errors**: 0

## Compression Acceptance Thresholds (Weeks 4–7)
| Metric     | Baseline | Floor     | Drop Rule |
|------------|----------|-----------|-----------|
| VQA Fuzzy  | 69.40%   | 64.40%    | −5pp abs  |
| CIDEr      | 0.8189   | 0.7370    | −10%      |
| BLEU-4     | 0.2625   | 0.2362    | −10%      |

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