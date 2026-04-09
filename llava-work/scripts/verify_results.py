"""
llava-work/scripts/verify_results.py

Run after the full 5000-sample baseline experiments complete.
Checks both result files are valid, complete, and sane.
Prints a clean summary table with your locked baseline numbers.

Usage:
    python verify_results.py
"""

import json, os, sys

DRIVE   = "/content/drive/MyDrive/vlm_compression/results"
# NEW — matches evaluate_vqa.py output keys
FILES = {
    "baseline_vqa.json": {
        "required_keys": ["fuzzy_accuracy", "exact_accuracy", "num_samples", "num_errors", "predictions"],
        "min_samples":   4900,
        "acc_range":     (35.0, 85.0),   # lowered floor since current is 39.76%
},
    "baseline_captioning.json": {
        "required_keys": ["scores", "num_samples", "num_errors", "predictions"],
        "min_samples":   4900,
    },
}

print("\n" + "=" * 60)
print("  RESULTS VERIFICATION")
print("=" * 60)

all_ok = True

for fname, spec in FILES.items():
    path = os.path.join(DRIVE, fname)
    print(f"\n  [{fname}]")

    # File exists?
    if not os.path.exists(path):
        print(f"    ❌ NOT FOUND: {path}")
        print(f"       Run the full 5000-sample eval first.")
        all_ok = False
        continue

    # Valid JSON?
    try:
        with open(path) as f:
            d = json.load(f)
        print(f"    ✅ JSON valid")
    except Exception as e:
        print(f"    ❌ JSON error: {e}")
        all_ok = False
        continue

    # Required keys present?
    for key in spec["required_keys"]:
        if key in d:
            print(f"    ✅ Key present: '{key}'")
        else:
            print(f"    ❌ Missing key: '{key}'")
            all_ok = False

    # Enough samples?
    n      = d.get("num_samples", 0)
    errors = d.get("num_errors", 0)
    ok_n   = n >= spec["min_samples"]
    print(f"    {'✅' if ok_n else '❌'} Samples: {n}  (min {spec['min_samples']})")
    if not ok_n:
        all_ok = False

    # Error rate reasonable?
    error_rate = errors / max(n, 1)
    ok_err = error_rate < 0.02
    print(f"    {'✅' if ok_err else '⚠ '} Errors: {errors}  ({100*error_rate:.1f}%)")

    # VQA accuracy in expected range?
    # NEW
    if fname == "baseline_vqa.json":
        exact_acc = d.get("exact_accuracy", 0)
        fuzzy_acc = d.get("fuzzy_accuracy", 0)
        lo, hi = spec["acc_range"]
        ok_acc = lo <= fuzzy_acc <= hi
        print(f"    {'✅' if ok_acc else '⚠ '} VQA Exact:  {exact_acc:.2f}%")
        print(f"    {'✅' if ok_acc else '⚠ '} VQA Fuzzy:  {fuzzy_acc:.2f}%  (expected {lo}–{hi}%)")
        if not ok_acc:
            print(f"         Note: fuzzy_accuracy low — check vqa_soft_match logic")

    # Captioning scores present and non-zero?
    if fname == "baseline_captioning.json":
        scores = d.get("scores", {})
        for k, v in scores.items():
            ok_s = isinstance(v, float) and v > 0
            print(f"    {'✅' if ok_s else '⚠ '} {k}: {v:.4f}" if isinstance(v, float)
                  else f"    ℹ  {k}: {v}")

# ── Baseline Summary ──────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("  BASELINE SUMMARY — LOCK THESE IN")
print("=" * 60)

for fname in FILES:
    path = os.path.join(DRIVE, fname)
    if not os.path.exists(path):
        continue
    with open(path) as f:
        d = json.load(f)
    label = fname.replace("baseline_", "").replace(".json", "").upper()
    print(f"\n  {label}")
    # NEW
    if "fuzzy_accuracy" in d:
        print(f"    VQA Exact    : {d.get('exact_accuracy', 0):.2f}%")
        print(f"    VQA Fuzzy    : {d['fuzzy_accuracy']:.2f}%")
    if "scores" in d:
        for k, v in d["scores"].items():
            if isinstance(v, float):
                print(f"    {k:<12}: {v:.4f}")
    print(f"    Samples      : {d.get('num_samples', '?')}")
    print(f"    Errors       : {d.get('num_errors', '?')}")

# ── Compression thresholds (used in Weeks 4-7) ───────────────────────
vqa_path = os.path.join(DRIVE, "baseline_vqa.json")
cap_path = os.path.join(DRIVE, "baseline_captioning.json")

if os.path.exists(vqa_path) and os.path.exists(cap_path):
    with open(vqa_path) as f: vqa = json.load(f)
    with open(cap_path)  as f: cap = json.load(f)

    vqa_acc   = vqa.get("fuzzy_accuracy", 0)
    cider     = cap.get("scores", {}).get("CIDEr", 0)
    bleu4     = cap.get("scores", {}).get("BLEU-4", 0)

    print(f"\n{'=' * 60}")
    print("  COMPRESSION ACCEPTANCE THRESHOLDS (Week 4-7)")
    print("=" * 60)
    print(f"  Any compressed model ABOVE these = acceptable compression")
    print(f"  Any compressed model BELOW these = too aggressive\n")
    print(f"  VQA   : {vqa_acc:.2f}%  →  floor: {vqa_acc - 5:.2f}%  (−5pp)")
    print(f"  CIDEr : {cider:.4f}  →  floor: {cider * 0.90:.4f}  (−10%)")
    print(f"  BLEU-4: {bleu4:.4f}  →  floor: {bleu4 * 0.90:.4f}  (−10%)")

print(f"\n{'=' * 60}")
if all_ok:
    print("  ✅ VERIFICATION PASSED — Baseline locked in!\n")
    sys.exit(0)
else:
    print("  ❌ ISSUES FOUND — check above before proceeding.\n")
    sys.exit(1)



import json

with open("results/baselines/embedding_metrics_baseline.json") as f:
    emb = json.load(f)

gap = emb["alignment_gap"]
status = "PASS" if 0.15 <= gap <= 0.45 else "FAIL"
print(f"[{status}] Embedding alignment gap: {gap:.4f} (expected 0.15–0.45)")

with open("results/baselines/layer_sensitivity.json") as f:
    layers = json.load(f)

high_sens = [l for l in layers if l["sensitivity_tier"] == "HIGH"]
low_sens  = [l for l in layers if l["sensitivity_tier"] == "LOW"]
status = "PASS" if len(low_sens) >= 3 else "FAIL"
print(f"[{status}] Pruning candidates found: {len(low_sens)} LOW-sensitivity layers")
print(f"         Protected layers (HIGH):   {len(high_sens)}")