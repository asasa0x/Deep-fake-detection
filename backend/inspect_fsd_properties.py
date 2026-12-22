import csv
import os
import cv2
import numpy as np

csv_path = 'backend/audit_reports/test_predictions_detailed.csv'

fn_samples = []
tp_samples = []
all_fakes = []

with open(csv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        gt_class = row['ground_truth_class']
        pred = row['prediction']
        if gt_class == 'FAKE':
            all_fakes.append(row)
            if pred == 'REAL':
                fn_samples.append(row)
            elif pred == 'FAKE':
                tp_samples.append(row)

print(f"Total Fakes: {len(all_fakes)}")
print(f"Total FNs (FAKE -> REAL): {len(fn_samples)}")
print(f"Total TPs (FAKE -> FAKE): {len(tp_samples)}")

# Check prefixes across all fakes
prefix_stats = {}
for row in all_fakes:
    pfx = row['source_prefix']
    if pfx not in prefix_stats:
        prefix_stats[pfx] = {'total': 0, 'tp': 0, 'fn': 0, 'uncertain': 0}
    prefix_stats[pfx]['total'] += 1
    if row['prediction'] == 'FAKE':
        prefix_stats[pfx]['tp'] += 1
    elif row['prediction'] == 'REAL':
        prefix_stats[pfx]['fn'] += 1
    else:
        prefix_stats[pfx]['uncertain'] += 1

print("\n--- DETAILED PREFIX BREAKDOWN ---")
for pfx, counts in prefix_stats.items():
    fn_rate = (counts['fn'] / counts['total']) * 100
    print(f"Prefix: {pfx:10} | Total: {counts['total']:5} | TP: {counts['tp']:5} | FN: {counts['fn']:4} ({fn_rate:5.2f}%) | Uncertain: {counts['uncertain']:3}")

# Check faces_count and crop_strategy for FNs
fn_faces_count = {}
for row in fn_samples:
    fc = row['faces_count']
    fn_faces_count[fc] = fn_faces_count.get(fc, 0) + 1
print(f"\nFaces count in FN samples: {fn_faces_count}")

fn_crop_strat = {}
for row in fn_samples:
    cs = row['crop_strategy']
    fn_crop_strat[cs] = fn_crop_strat.get(cs, 0) + 1
print(f"Crop strategy in FN samples: {fn_crop_strat}")

# Check where the image files reside on disk
first_fn_file = fn_samples[0]['filepath']
print(f"\nExample FN filepath: {first_fn_file}")

possible_roots = ['c:/Users/Malik Asasa/Desktop/fyp', 'dataset', 'data', '']
resolved_root = None
for root in possible_roots:
    cand = os.path.normpath(os.path.join(root, first_fn_file))
    if os.path.exists(cand):
        resolved_root = root
        print(f"Resolved root: {resolved_root} (found {cand})")
        break

if not resolved_root:
    # Try searching for the basename
    base = os.path.basename(first_fn_file)
    print(f"Searching for basename {base}...")
    for root_dir, dirs, files in os.walk('.'):
        if base in files:
            print(f"Found {base} at {os.path.join(root_dir, base)}")
            resolved_root = root_dir
            break

# If files can be found, compute image stats
def analyze_images(samples, max_n=200):
    resolutions = []
    laplacians = []
    brightnesses = []
    found = 0
    for s in samples[:max_n]:
        fp = s['filepath']
        target_path = None
        if os.path.exists(fp):
            target_path = fp
        elif resolved_root:
            cand = os.path.join(resolved_root, fp)
            if os.path.exists(cand):
                target_path = cand
        if target_path:
            img = cv2.imread(target_path)
            if img is not None:
                found += 1
                h, w = img.shape[:2]
                resolutions.append((w, h))
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                laplacians.append(cv2.Laplacian(gray, cv2.CV_64F).var())
                brightnesses.append(float(np.mean(gray)))
    return found, resolutions, laplacians, brightnesses

fn_found, fn_res, fn_lap, fn_bri = analyze_images(fn_samples)
print(f"\nFN images analyzed on disk: {fn_found}/{len(fn_samples)}")
if fn_found > 0:
    widths = [r[0] for r in fn_res]
    heights = [r[1] for r in fn_res]
    print(f"  Widths: min={min(widths)}, max={max(widths)}, mean={np.mean(widths):.1f}")
    print(f"  Heights: min={min(heights)}, max={max(heights)}, mean={np.mean(heights):.1f}")
    print(f"  Laplacian Var (sharpness): min={min(fn_lap):.1f}, max={max(fn_lap):.1f}, mean={np.mean(fn_lap):.1f}")
    print(f"  Brightness: min={min(fn_bri):.1f}, max={max(fn_bri):.1f}, mean={np.mean(fn_bri):.1f}")

# Also compare with TP samples
tp_found, tp_res, tp_lap, tp_bri = analyze_images(tp_samples)
print(f"\nTP images analyzed on disk: {tp_found}/{len(tp_samples)}")
if tp_found > 0:
    widths = [r[0] for r in tp_res]
    heights = [r[1] for r in tp_res]
    print(f"  Widths: min={min(widths)}, max={max(widths)}, mean={np.mean(widths):.1f}")
    print(f"  Heights: min={min(heights)}, max={max(heights)}, mean={np.mean(heights):.1f}")
    print(f"  Laplacian Var (sharpness): min={min(tp_lap):.1f}, max={max(tp_lap):.1f}, mean={np.mean(tp_lap):.1f}")
    print(f"  Brightness: min={min(tp_bri):.1f}, max={max(tp_bri):.1f}, mean={np.mean(tp_bri):.1f}")
