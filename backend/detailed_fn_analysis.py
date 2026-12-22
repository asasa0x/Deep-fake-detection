import csv
import os
import cv2
import numpy as np
from pathlib import Path

# Paths
base_dir = Path("backend")
csv_path = base_dir / "audit_reports" / "test_predictions_detailed.csv"
dataset_dir = base_dir / "DF-DATASET" / "Cleaned"
uploads_dir = base_dir / "debug_uploads"

# 1. Load CSV data
fn_records = []
tp_records = []
all_fake_records = []
all_real_records = []

with open(csv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        gt_class = row["ground_truth_class"]
        pred = row["prediction"]
        if gt_class.lower() == "fake":
            all_fake_records.append(row)
            if pred == "REAL":
                fn_records.append(row)
            elif pred == "FAKE":
                tp_records.append(row)
        elif gt_class.lower() == "real":
            all_real_records.append(row)

print("="*70)
print(f"TEST DATASET AUDIT SUMMARY")
print(f"Total FAKE samples: {len(all_fake_records)}")
print(f"  - True Positives (FAKE): {len(tp_records)} ({len(tp_records)/len(all_fake_records)*100:.2f}%)")
print(f"  - False Negatives (REAL): {len(fn_records)} ({len(fn_records)/len(all_fake_records)*100:.2f}%)")
print(f"  - Uncertain: {len(all_fake_records) - len(tp_records) - len(fn_records)} ({(len(all_fake_records) - len(tp_records) - len(fn_records))/len(all_fake_records)*100:.2f}%)")
print(f"Total REAL samples: {len(all_real_records)}")

# 2. Source prefix analysis
prefix_breakdown = {}
for r in all_fake_records:
    pfx = r["source_prefix"]
    if pfx not in prefix_breakdown:
        prefix_breakdown[pfx] = {"total": 0, "tp": 0, "fn": 0, "unc": 0}
    prefix_breakdown[pfx]["total"] += 1
    if r["prediction"] == "FAKE":
        prefix_breakdown[pfx]["tp"] += 1
    elif r["prediction"] == "REAL":
        prefix_breakdown[pfx]["fn"] += 1
    else:
        prefix_breakdown[pfx]["unc"] += 1

print("\n"+"="*70)
print(f"{'Source Prefix':<15} | {'Total':<8} | {'Caught (TP)':<12} | {'Missed (FN)':<12} | {'FN Rate %':<10} | {'Uncertain':<10}")
print("-"*70)
for pfx, d in prefix_breakdown.items():
    fn_rate = (d['fn'] / d['total']) * 100
    print(f"{pfx:<15} | {d['total']:<8} | {d['tp']:<12} | {d['fn']:<12} | {fn_rate:<10.2f} | {d['unc']:<10}")

# 3. Probability distribution of False Negatives
probs = [float(r["fake_probability"]) for r in fn_records]
confidences = [float(r["confidence"]) for r in fn_records]
print("\n"+"="*70)
print("FALSE NEGATIVE PROBABILITY PROFILE:")
print(f"  Fake Probability Min: {min(probs):.4f}%")
print(f"  Fake Probability Max: {max(probs):.4f}%")
print(f"  Fake Probability Mean: {np.mean(probs):.4f}%")
print(f"  Fake Probability Median: {np.median(probs):.4f}%")
print(f"  Fake Probability Std: {np.std(probs):.4f}%")

bins = [
    ("< 0.01% (Practically 0)", lambda p: p < 0.01),
    ("0.01% - 1.00%", lambda p: 0.01 <= p < 1.0),
    ("1.00% - 5.00%", lambda p: 1.0 <= p < 5.0),
    ("5.00% - 15.00%", lambda p: 5.0 <= p < 15.0),
    ("15.00% - 25.00%", lambda p: 15.0 <= p < 25.0),
    ("25.00% - 35.00% (Borderline)", lambda p: 25.0 <= p <= 35.0),
]
print("\nDistribution across probability bins:")
for name, fn in bins:
    count = sum(1 for p in probs if fn(p))
    pct = count / len(probs) * 100
    print(f"  - {name:<30}: {count:3d} ({pct:5.2f}%)")

# 4. Physical image property analysis
print("\n"+"="*70)
print("IMAGE PROPERTY ANALYSIS (FSD FN vs FSD TP vs FSG TP):")

def analyze_subset(records, name, max_check=200):
    widths, heights, areas, laps, brights, color_stds = [], [], [], [], [], []
    checked = 0
    for r in records[:max_check]:
        fp = dataset_dir / r["filepath"]
        if not fp.exists():
            continue
        img = cv2.imread(str(fp))
        if img is None:
            continue
        checked += 1
        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
        areas.append(w * h)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laps.append(cv2.Laplacian(gray, cv2.CV_64F).var())
        brights.append(np.mean(gray))
        color_stds.append(np.std(img))
    
    if checked == 0:
        print(f"  [{name}] No images found on disk at {dataset_dir}!")
        return
    print(f"\n  [{name}] ({checked} images inspected):")
    print(f"    Resolution Width : min={min(widths)}, max={max(widths)}, mean={np.mean(widths):.1f}")
    print(f"    Resolution Height: min={min(heights)}, max={max(heights)}, mean={np.mean(heights):.1f}")
    print(f"    Resolution Area  : mean={np.mean(areas):,.0f} px")
    print(f"    Laplacian Var    : min={min(laps):.1f}, max={max(laps):.1f}, mean={np.mean(laps):.1f} (Sharpness)")
    print(f"    Mean Brightness  : {np.mean(brights):.1f}")
    print(f"    Color Std Dev    : {np.mean(color_stds):.1f}")

fsd_fns = [r for r in fn_records if r["source_prefix"] == "FSD"]
fsd_tps = [r for r in tp_records if r["source_prefix"] == "FSD"]
fsg_tps = [r for r in tp_records if r["source_prefix"] == "FSG"]

analyze_subset(fsd_fns, "FSD Missed (False Negatives)", max_check=270)
analyze_subset(fsd_tps, "FSD Caught (True Positives)", max_check=270)
analyze_subset(fsg_tps, "FSG Caught (True Positives)", max_check=270)

# 5. Crop strategy & Faces count analysis
print("\n"+"="*70)
print("CROP STRATEGY & FACES DETECTED:")
crop_fn = {}
faces_fn = {}
for r in fn_records:
    cs = r["crop_strategy"]
    fc = r["faces_count"]
    crop_fn[cs] = crop_fn.get(cs, 0) + 1
    faces_fn[fc] = faces_fn.get(fc, 0) + 1

crop_tp = {}
for r in tp_records:
    cs = r["crop_strategy"]
    crop_tp[cs] = crop_tp.get(cs, 0) + 1

print("Crop Strategies in False Negatives:", crop_fn)
print("Crop Strategies in True Positives :", crop_tp)
print("Faces Count in False Negatives    :", faces_fn)

# 6. Threshold Sensitivity & Trade-Off Analysis
print("\n"+"="*70)
print("THRESHOLD SENSITIVITY & TRADE-OFF SIMULATION:")
# We want to test what happens if REAL_THRESHOLD is decreased from 0.35 down to 0.05
# A lower REAL threshold turns some FNs into UNCERTAIN (safer!)
# But what does it do to TRUE REALS? It might turn valid Real images into UNCERTAIN (reducing Real recall)
real_probs_for_reals = [float(r["fake_probability"]) for r in all_real_records]

print(f"{'Threshold':<10} | {'FN Count':<10} | {'FN->UNC':<10} | {'FN Elim %':<12} | {'Real Retained %':<16} | {'Real->UNC':<10}")
print("-" * 75)
for th in [0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]:
    # Under current logic: if fake_prob <= th => REAL; elif fake_prob >= 0.78 => FAKE; else UNCERTAIN
    new_fn = sum(1 for p in probs if p <= th)
    moved_to_unc = len(fn_records) - new_fn
    elim_pct = (moved_to_unc / len(fn_records)) * 100
    
    # Real impact
    reals_still_real = sum(1 for p in real_probs_for_reals if p <= th)
    reals_to_unc = len(all_real_records) - reals_still_real
    real_retained_pct = (reals_still_real / len(all_real_records)) * 100
    
    print(f"{th:<10.2f} | {new_fn:<10d} | {moved_to_unc:<10d} | {elim_pct:<12.1f}% | {real_retained_pct:<16.2f}% | {reals_to_unc:<10d}")

# 7. Check User Uploads in debug_uploads
print("\n"+"="*70)
print("USER UPLOADS IN backend/debug_uploads:")
if uploads_dir.exists():
    for f in uploads_dir.iterdir():
        if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
            print(f"  - Found: {f.name} ({f.stat().st_size} bytes)")
else:
    print("  No debug_uploads directory found.")
