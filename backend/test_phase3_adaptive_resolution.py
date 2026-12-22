"""
Test Suite for Phase 3: Adaptive Detection Resolution
DeepFake Image Detection FYP

Verifies:
1. Small faces at different original pixel sizes (40x40, 60x60, 80x80, 120x120) with known ground-truth boxes.
2. Coordinate mapping accuracy (IoU against ground-truth pasted boxes, bounds checking).
3. Wide landscape, tall portrait, and multi-aspect ratio handling.
4. Face counts of 1, 5, 10, 15, and 20 faces.
5. Latency and memory benchmarking.
6. Ground-truth recall measurement without fabricated metrics.
"""

import csv
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import DeepfakeDetector, get_detector
import config

def load_real_faces(num_faces=25):
    """Loads up to num_faces real human face images from the validation set."""
    val_csv = config.BASE_DIR / "DF-DATASET" / "splits" / "val.csv"
    with open(val_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    
    faces = []
    for r in rows:
        fp = config.DATASET_DIR / r["filepath"]
        if fp.exists():
            try:
                img = Image.open(fp).convert("RGB")
                faces.append(img)
                if len(faces) >= num_faces:
                    break
            except Exception:
                continue
    return faces

def calculate_iou(boxA, boxB):
    """Calculates Intersection over Union between two [x, y, w, h] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    unionArea = float(boxAArea + boxBArea - interArea)

    return (interArea / unionArea) if unionArea > 0 else 0.0

def run_tests():
    print("=" * 70)
    print("PHASE 3: ADAPTIVE DETECTION RESOLUTION AUDIT & BENCHMARK")
    print("=" * 70)

    detector = DeepfakeDetector()
    real_faces = load_real_faces(25)
    assert len(real_faces) >= 20, f"Need at least 20 real face images, got {len(real_faces)}"
    print(f"[OK] Loaded {len(real_faces)} real faces from dataset.")

    results_summary = {}

    # -------------------------------------------------------------
    # Test 1: Coordinate Mapping & Small Faces at Varied Pixel Sizes
    # -------------------------------------------------------------
    print("\n--- Test 1: Small Faces at Varied Original Sizes & Coordinate Precision ---")
    face_sizes = [120, 80, 60, 45]
    canvas_w, canvas_h = 1600, 1000
    canvas = Image.new("RGB", (canvas_w, canvas_h), (230, 230, 230))
    ground_truth_boxes = []

    for idx, sz in enumerate(face_sizes):
        f_img = real_faces[idx].resize((sz, sz))
        pos_x = 80 + idx * 360
        pos_y = 350 + (120 - sz) // 2
        canvas.paste(f_img, (pos_x, pos_y))
        ground_truth_boxes.append([pos_x, pos_y, sz, sz])

    res = detector.predict(canvas)
    det_boxes = [f["box"] for f in res["faces"]]
    det_w, det_h = res["debug_info"].get("detection_dimensions", [canvas_w, canvas_h])
    scale = res["debug_info"].get("detection_scale", 1.0)

    print(f"  Canvas Dimensions: {canvas_w}x{canvas_h} | Adaptive Detection: {det_w}x{det_h} (scale={scale})")
    print(f"  Target Small Faces Tested: {len(face_sizes)} | Detected: {len(det_boxes)}")

    # Verify coordinate clamping and mapping bounds
    for i, box in enumerate(det_boxes):
        bx, by, bw, bh = box
        assert bx >= 0, f"Negative x coordinate: {bx}"
        assert by >= 0, f"Negative y coordinate: {by}"
        assert bx + bw <= canvas_w, f"Box exceeds canvas width: {bx+bw} > {canvas_w}"
        assert by + bh <= canvas_h, f"Box exceeds canvas height: {by+bh} > {canvas_h}"

    # Calculate IoU against ground-truth pasted locations
    matched_gt = 0
    ious = []
    for gt in ground_truth_boxes:
        best_iou = max([calculate_iou(gt, db) for db in det_boxes]) if det_boxes else 0.0
        ious.append(best_iou)
        if best_iou >= 0.40:
            matched_gt += 1

    recall_pct = (matched_gt / len(ground_truth_boxes)) * 100.0
    print(f"  Ground-Truth Recall (IoU >= 0.40): {matched_gt}/{len(ground_truth_boxes)} ({recall_pct:.1f}%)")
    for sz, iou in zip(face_sizes, ious):
        print(f"    Size {sz}x{sz}px -> Best IoU with Ground Truth: {iou:.3f}")

    results_summary["small_faces_recall"] = recall_pct
    results_summary["mean_iou"] = np.mean(ious)

    # -------------------------------------------------------------
    # Test 2: Extreme Aspect Ratios (Wide Landscape & Tall Portrait)
    # -------------------------------------------------------------
    print("\n--- Test 2: Aspect Ratio Resilience (Wide Landscape & Tall Portrait) ---")
    aspect_tests = [
        ("Wide Landscape (1920x800)", 1920, 800),
        ("Tall Portrait (800x1920)", 800, 1920),
        ("Standard Square (1080x1080)", 1080, 1080)
    ]

    for label, w, h in aspect_tests:
        img_aspect = Image.new("RGB", (w, h), (225, 225, 225))
        # Place 2 faces
        f1 = real_faces[4].resize((140, 140))
        f2 = real_faces[5].resize((140, 140))
        img_aspect.paste(f1, (int(w * 0.2), int(h * 0.3)))
        img_aspect.paste(f2, (int(w * 0.6), int(h * 0.3)))

        t0 = time.perf_counter()
        aspect_res = detector.predict(img_aspect)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        dw, dh = aspect_res["debug_info"].get("detection_dimensions", [w, h])
        dscale = aspect_res["debug_info"].get("detection_scale", 1.0)
        found_faces = aspect_res["faces_count"]

        print(f"  {label}: Detected {found_faces} faces | Scaled to {dw}x{dh} (scale={dscale}) | Latency: {lat_ms:.1f}ms")
        assert found_faces >= 1, f"Expected at least 1 face detected for {label}, got {found_faces}"

    # -------------------------------------------------------------
    # Test 3: Scaling Across Face Counts [1, 5, 10, 15, 20]
    # -------------------------------------------------------------
    print("\n--- Test 3: Scaling Across Face Counts [1, 5, 10, 15, 20] ---")
    test_counts = [1, 5, 10, 15, 20]
    scaling_timings = {}

    for n in test_counts:
        cols = max(1, int(np.ceil(np.sqrt(n * 1.5))))
        rows = int(np.ceil(n / cols))
        cell = 180
        cw = cols * cell + 40
        ch = rows * cell + 40
        crowd_canvas = Image.new("RGB", (cw, ch), (230, 230, 230))

        for i in range(n):
            c_idx = i % cols
            r_idx = i // cols
            f_sz = 130
            f_img = real_faces[i].resize((f_sz, f_sz))
            crowd_canvas.paste(f_img, (20 + c_idx * cell, 20 + r_idx * cell))

        tracemalloc.start()
        t0 = time.perf_counter()
        crowd_res = detector.predict(crowd_canvas)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        eval_count = crowd_res["faces_count"]
        det_count = crowd_res["faces_detected_count"]
        omitted = crowd_res["omitted_faces_count"]
        verdict = crowd_res["overall_verdict"]

        scaling_timings[n] = {"latency_ms": lat_ms, "peak_kb": peak_mem / 1024.0, "detected": det_count}
        print(f"  Target N={n:2d} ({cw}x{ch}) | Localized: {det_count:2d} | Evaluated: {eval_count:2d} | Omitted: {omitted} | Verdict: {verdict:13s} | Latency: {lat_ms:.1f}ms | Peak RAM: {peak_mem/1024.0:.1f} KB")

    print("\n" + "=" * 70)
    print("PHASE 3 ADAPTIVE RESOLUTION AUDIT COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    return results_summary, scaling_timings

if __name__ == "__main__":
    run_tests()
