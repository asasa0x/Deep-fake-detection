"""
Focused False Negative Audit Script
DeepFake Image Detection FYP

Analyzes the 273 False Negatives and 52 Uncertain Fake samples from the
21,698-sample test evaluation (backend/audit_reports/test_predictions_detailed.csv).
"""

import csv
from collections import Counter
from pathlib import Path
import numpy as np

def run_fn_audit():
    pred_path = Path("backend/audit_reports/test_predictions_detailed.csv")
    assert pred_path.exists(), f"Predictions file not found at {pred_path}"

    with open(pred_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Total evaluated samples: {len(rows):,}")

    fake_rows = [r for r in rows if int(r["ground_truth_label"]) == 1]
    print(f"Total Ground-Truth FAKE samples: {len(fake_rows):,}")

    # Breakdown by prediction outcome for Ground-Truth FAKES:
    tp_rows = [r for r in fake_rows if r["prediction"] == "FAKE"]
    fn_rows = [r for r in fake_rows if r["prediction"] == "REAL"]
    unc_rows = [r for r in fake_rows if r["prediction"] == "UNCERTAIN"]

    print(f"\n1. OUTCOME BREAKDOWN FOR GROUND-TRUTH FAKES:")
    print(f"   True Positives  (FAKE -> FAKE)     : {len(tp_rows):,} ({len(tp_rows)/len(fake_rows)*100:.2f}%)")
    print(f"   False Negatives (FAKE -> REAL)     : {len(fn_rows):,} ({len(fn_rows)/len(fake_rows)*100:.2f}%)")
    print(f"   Uncertain Band  (FAKE -> UNCERTAIN): {len(unc_rows):,} ({len(unc_rows)/len(fake_rows)*100:.2f}%)")

    # 2. Source Prefix Breakdown for False Negatives vs True Positives
    all_prefixes = Counter(r["source_prefix"] for r in fake_rows)
    fn_prefixes = Counter(r["source_prefix"] for r in fn_rows)
    tp_prefixes = Counter(r["source_prefix"] for r in tp_rows)
    unc_prefixes = Counter(r["source_prefix"] for r in unc_rows)

    print(f"\n2. MANIPULATION SOURCE PREFIX BREAKDOWN:")
    print(f"   {'Prefix':<12} | {'Total':<8} | {'TP (Caught)':<12} | {'FN (Missed)':<12} | {'FN Rate (%)':<12}")
    print("-" * 65)
    for pfx, total_count in all_prefixes.most_common():
        fn_count = fn_prefixes.get(pfx, 0)
        tp_count = tp_prefixes.get(pfx, 0)
        fn_rate = (fn_count / total_count) * 100.0
        print(f"   {pfx:<12} | {total_count:<8} | {tp_count:<12} | {fn_count:<12} | {fn_rate:<10.2f}%")

    # 3. Probability Distribution for False Negatives
    fn_fake_probs = [float(r["fake_probability"]) for r in fn_rows]
    fn_confidences = [float(r["confidence"]) for r in fn_rows]

    print(f"\n3. FALSE NEGATIVE PROBABILITY DISTRIBUTION (Fake Probabilities):")
    print(f"   Mean Fake Probability: {np.mean(fn_fake_probs):.2f}%")
    print(f"   Median Fake Probability: {np.median(fn_fake_probs):.2f}%")
    print(f"   Min Fake Probability: {np.min(fn_fake_probs):.2f}%")
    print(f"   Max Fake Probability: {np.max(fn_fake_probs):.2f}%")
    print(f"   Std Dev: {np.std(fn_fake_probs):.2f}%")

    # Buckets of Fake Probability among FN:
    b_0_5 = sum(1 for p in fn_fake_probs if p <= 5.0)
    b_5_15 = sum(1 for p in fn_fake_probs if 5.0 < p <= 15.0)
    b_15_25 = sum(1 for p in fn_fake_probs if 15.0 < p <= 25.0)
    b_25_35 = sum(1 for p in fn_fake_probs if 25.0 < p <= 35.0)

    print(f"\n   Probability Buckets for Missed Deepfakes (Threshold <= 35.0%):")
    print(f"   - Extremely Confident Real (p_fake <= 5.0%) : {b_0_5} ({b_0_5/len(fn_rows)*100:.1f}%)")
    print(f"   - Strongly Confident Real (5% < p_fake <= 15%): {b_5_15} ({b_5_15/len(fn_rows)*100:.1f}%)")
    print(f"   - Moderately Confident Real (15% < p_fake <= 25%): {b_15_25} ({b_15_25/len(fn_rows)*100:.1f}%)")
    print(f"   - Near-Threshold Boundary (25% < p_fake <= 35%): {b_25_35} ({b_25_35/len(fn_rows)*100:.1f}%)")

    # 4. Impact of Threshold Sensitivity
    print(f"\n4. THRESHOLD SENSITIVITY SIMULATION ON GROUND-TRUTH FAKES:")
    candidate_real_thresholds = [0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]
    print(f"   {'Real Thresh':<12} | {'New FN Count':<14} | {'Moved to UNCERTAIN':<20} | {'FN Reduction (%)':<16}")
    print("-" * 70)
    base_fn = len(fn_rows)
    for rt in candidate_real_thresholds:
        # If fake_prob <= rt -> REAL (FN), else if fake_prob < 0.78 -> UNCERTAIN, else FAKE (TP)
        sim_fn = sum(1 for r in fake_rows if float(r["fake_probability"]) / 100.0 <= rt)
        moved_to_unc = base_fn - sim_fn
        reduction = (moved_to_unc / base_fn) * 100.0
        print(f"   {rt:<12.2f} | {sim_fn:<14} | {moved_to_unc:<20} | {reduction:<14.1f}%")

    # 5. Crop Strategy & Face Alignment in False Negatives vs True Positives
    fn_strategies = Counter(r["crop_strategy"] for r in fn_rows)
    tp_strategies = Counter(r["crop_strategy"] for r in tp_rows)
    print(f"\n5. CROP STRATEGY BREAKDOWN:")
    print(f"   {'Strategy':<30} | {'In True Positives':<18} | {'In False Negatives':<18}")
    print("-" * 70)
    for strat in set(list(fn_strategies.keys()) + list(tp_strategies.keys())):
        print(f"   {strat:<30} | {tp_strategies.get(strat, 0):<18} | {fn_strategies.get(strat, 0):<18}")

    # 6. Sample False Negative Entries
    print(f"\n6. SAMPLE FALSE NEGATIVE ENTRIES:")
    for i, r in enumerate(fn_rows[:8], 1):
        print(f"   #{i}: {r['filepath']} | Pfx: {r['source_prefix']} | RealProb: {r['real_probability']}% | FakeProb: {r['fake_probability']}% | Strat: {r['crop_strategy']}")

if __name__ == "__main__":
    run_fn_audit()
