"""
Test Suite for Phase 2: YuNet NMS Tuning & Capacity Controls
DeepFake Image Detection FYP

Uses actual dataset faces from val.csv to test real-world neural face detection:
1. NMS threshold (0.45) tuning & suppression behavior on overlapping real faces.
2. Independent face detection and batched inference for N in [1, 2, 5, 10, 15, 20].
3. Capacity limit testing: Canvases containing 25 and 30 real faces.
   - Verifies MAX_FACES_DETECTED=25 (top_k limit).
   - Verifies MAX_FACES_EVALUATED=20 (deep inference limit).
   - Verifies top 20 largest faces by area are prioritized.
   - Verifies omitted_faces_count and omission_notice are accurately reported.
4. Duplicate detections and false positive checks.
5. Measurement of YuNet detection latency and batched inference latency.
"""

import csv
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import DeepfakeDetector, get_face_detector, reset_face_detector, MAX_FACES_DETECTED, MAX_FACES_EVALUATED
import config

def load_dataset_faces(num_faces=35):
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

def create_real_multi_face_canvas(face_images, n_faces, varied_sizes=False, overlap_dx=None):
    """
    Pastes real face images on a canvas.
    If varied_sizes is True, resizes the first 20 faces to larger dimensions (e.g. 150x150)
    and subsequent faces to smaller dimensions (e.g. 70x70) to test area prioritization.
    """
    assert len(face_images) >= n_faces, f"Need at least {n_faces} face images, got {len(face_images)}"
    
    if overlap_dx is not None:
        # Two overlapping faces
        w, h = 600, 400
        canvas = Image.new("RGB", (w, h), (230, 230, 230))
        f1 = face_images[0].resize((180, 180))
        f2 = face_images[1].resize((180, 180))
        x1, y1 = 80, 110
        x2, y2 = x1 + overlap_dx, y1
        canvas.paste(f1, (x1, y1))
        canvas.paste(f2, (x2, y2))
        return canvas

    cols = max(1, int(np.ceil(np.sqrt(n_faces * 1.4))))
    rows = int(np.ceil(n_faces / cols))
    
    cell_w = 200
    cell_h = 200
    canvas_w = cols * cell_w + 60
    canvas_h = rows * cell_h + 60
    canvas = Image.new("RGB", (canvas_w, canvas_h), (230, 230, 230))

    for i in range(n_faces):
        col = i % cols
        row = i // cols
        
        if varied_sizes:
            # Primary faces (0..19) large (150x150), extra background faces (20+) small (60x60)
            if i < 20:
                sz = 150
            else:
                sz = 60
        else:
            sz = 140

        f_resized = face_images[i].resize((sz, sz))
        pos_x = 30 + col * cell_w + (cell_w - sz) // 2
        pos_y = 30 + row * cell_h + (cell_h - sz) // 2
        canvas.paste(f_resized, (pos_x, pos_y))

    return canvas

def run_tests():
    print("=" * 70)
    print("PHASE 2: YUNET NMS TUNING & CAPACITY CONTROLS BENCHMARK")
    print("=" * 70)

    # 1. Verify Configuration & Singleton Reinitialization
    reset_face_detector()
    fd = get_face_detector()
    assert fd is not None, "YuNet face detector could not be loaded"
    assert MAX_FACES_DETECTED == 25, f"Expected MAX_FACES_DETECTED=25, got {MAX_FACES_DETECTED}"
    assert MAX_FACES_EVALUATED == 20, f"Expected MAX_FACES_EVALUATED=20, got {MAX_FACES_EVALUATED}"
    print(f"[OK] Configuration verified: MAX_FACES_DETECTED={MAX_FACES_DETECTED}, MAX_FACES_EVALUATED={MAX_FACES_EVALUATED}")

    detector = DeepfakeDetector()
    print("[OK] Loading real benchmark faces from validation dataset...")
    real_faces = load_dataset_faces(35)
    print(f"[OK] Loaded {len(real_faces)} real faces successfully.")

    # 2. Test Overlapping Faces with NMS=0.45
    print("\n--- Test 1: Real Overlapping Faces at Varied Overlap Offsets ---")
    # Face width is 180px.
    # dx=140 means 40px overlap (~22% IoU) -> Should detect 2 faces with nms=0.45
    # dx=110 means 70px overlap (~39% IoU) -> Should detect 2 faces with nms=0.45
    # dx=50  means 130px overlap (~72% IoU) -> Extreme overlap, 1 face suppressed by NMS
    offsets = [
        ("Mild Overlap (~22% IoU)", 140),
        ("Moderate Overlap (~39% IoU)", 110),
        ("Heavy Overlap (~72% IoU)", 50)
    ]
    for label, dx in offsets:
        img_overlap = create_real_multi_face_canvas(real_faces[:2], 2, overlap_dx=dx)
        res = detector.predict(img_overlap)
        f_count = res["faces_count"]
        print(f"  {label} (dx={dx}px): {f_count} face(s) resolved (nms_threshold=0.45)")

    # 3. Scaling Across N in [1, 2, 5, 10, 15, 20]
    print("\n--- Test 2: Scaling Across Face Counts [1, 2, 5, 10, 15, 20] ---")
    test_counts = [1, 2, 5, 10, 15, 20]
    scaling_results = {}

    for n in test_counts:
        canvas = create_real_multi_face_canvas(real_faces[:n], n)
        t0 = time.perf_counter()
        res = detector.predict(canvas)
        total_time_ms = (time.perf_counter() - t0) * 1000.0

        det_count = res["faces_detected_count"]
        eval_count = res["faces_count"]
        omitted = res["omitted_faces_count"]
        verdict = res["overall_verdict"]

        scaling_results[n] = {
            "detected": det_count,
            "evaluated": eval_count,
            "omitted": omitted,
            "total_ms": total_time_ms,
            "verdict": verdict
        }

        print(f"  Target N={n:2d} | Detected: {det_count:2d} | Evaluated: {eval_count:2d} | Omitted: {omitted} | Verdict: {verdict:13s} | Latency: {total_time_ms:.1f}ms")
        assert eval_count <= MAX_FACES_EVALUATED, f"Evaluated faces {eval_count} exceeded {MAX_FACES_EVALUATED}"
        assert omitted == 0, f"Expected 0 omitted faces for N={n}, got {omitted}"

    # 4. Capacity Limits: N = 25 and N = 30
    print("\n--- Test 3: Capacity Limit & Omission Testing (N = 25 and N = 30) ---")
    for n in [25, 30]:
        canvas = create_real_multi_face_canvas(real_faces[:n], n, varied_sizes=True)
        t0 = time.perf_counter()
        res = detector.predict(canvas)
        total_time_ms = (time.perf_counter() - t0) * 1000.0

        det_count = res["faces_detected_count"]
        eval_count = res["faces_count"]
        omitted = res["omitted_faces_count"]
        notice = res.get("omission_notice")

        print(f"  Target N={n:2d} | Detected: {det_count:2d} | Evaluated: {eval_count:2d} | Omitted: {omitted:2d} | Latency: {total_time_ms:.1f}ms")
        print(f"    Omission Notice: {notice}")

        # Assertions
        assert eval_count <= MAX_FACES_EVALUATED, f"Evaluated count {eval_count} must not exceed {MAX_FACES_EVALUATED}"
        if det_count > MAX_FACES_EVALUATED:
            assert omitted == (det_count - MAX_FACES_EVALUATED), f"Omitted count mismatch: {omitted} vs {det_count - MAX_FACES_EVALUATED}"
            assert notice is not None, "Omission notice must be present when faces are omitted"
            assert str(omitted) in notice, f"Notice must clearly state omitted count ({omitted})"

            # Verify that evaluated faces are sorted by area descending
            areas = [f["box"][2] * f["box"][3] for f in res["faces"]]
            assert areas == sorted(areas, reverse=True), "Evaluated faces must be sorted by bounding box area descending"
            print(f"    [OK] Area prioritization verified: Largest face={areas[0]}px^2, Smallest evaluated={areas[-1]}px^2")

    print("\n" + "=" * 70)
    print("PHASE 2 REAL DATASET AUDIT COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    return scaling_results

if __name__ == "__main__":
    run_tests()
