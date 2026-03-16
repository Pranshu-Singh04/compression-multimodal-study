## Members
- Pranshu Singh: LLaVA ([actuallypranshu@gmail.com])
- Shaurya Pathak: CLIP ([email])
- Rishita: BLIP ([email])

## Evaluation Protocol

### Datasets
- **VQA**: VQAv2 validation set, first 5000 samples
- **Captioning**: COCO Captions validation set, first 5000 samples
- **Retrieval**: Flickr30k test set, full 5000 samples

### Metrics
- **VQA**: Accuracy (exact match)
- **Captioning**: BLEU-4, CIDEr, SPICE
- **Retrieval**: R@1, R@5, R@10 (image→text and text→image)

### Compression Configurations
- **Pruning**: Global magnitude pruning at 10%, 30%, 50%
- **Quantization**: INT8 (all), INT4 (if hardware supports)
- **Distillation**: Use existing smaller models

### Hardware
- Person 1: Colab Pro (A100)

## Communication
- **Weekly sync**: In person
- **Code review**: GitHub PRs

## Week 1 Deliverables (Due: [23/3/2026])
- [ ] Model loads successfully
- [ ] Basic inference works
- [ ] Architecture documented
- [ ] GitHub setup complete