"""
Investigation script for 3-face detection failure
DeepFake Image Detection FYP
"""

import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from detector import DeepfakeDetector, YUNET_MODEL_PATH

def investigate_image(img_path: Path):
    print("=" * 75)
    print(f"INVESTIGATING IMAGE: {img_path.name}")
    print("=" * 75)
    
    pil_img = Image.open(img_path).convert("RGB")
    w, h = pil_img.size
    print(f"Original Dimensions: {w} x {h} (aspect ratio: {w/h:.3f})")

    # 1. Run standard current detector
    det = DeepfakeDetector()
    res = det.predict(img_path)
    print(f"\n1. STANDARD DETECTOR PREDICTION:")
    print(f"   Faces Count Detected : {res.get('faces_detected_count')}")
    print(f"   Faces Count Evaluated: {res.get('faces_count')}")
    print(f"   Overall Verdict      : {res.get('overall_verdict')}")
    print(f"   Omitted Faces Count  : {res.get('omitted_faces_count')}")
    print(f"   Detection Scale      : {res.get('debug_info', {}).get('detection_scale')}")
    print(f"   Detection Dimensions : {res.get('debug_info', {}).get('detection_dimensions')}")

    for f in res.get("faces", []):
        print(f"   - Face #{f['face_id']}: box={f['box']}, result={f['result']}, fake_prob={f['fake_probability']:.2f}%")

    # 2. Inspect YuNet Raw Output WITHOUT Thresholding or NMS
    # Load raw cv2 image
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Let's test at different score thresholds and NMS thresholds
    print(f"\n2. YUNET DETECTIONS AT VARYING SCORE THRESHOLDS:")
    thresholds_to_test = [0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.20, 0.10, 0.05]
    
    for st in thresholds_to_test:
        raw_fd = cv2.FaceDetectorYN.create(
            model=str(YUNET_MODEL_PATH),
            config="",
            input_size=(w, h),
            score_threshold=st,
            nms_threshold=0.45,
            top_k=50
        )
        _, faces = raw_fd.detect(cv_img)
        count = len(faces) if faces is not None else 0
        print(f"   Score Threshold = {st:.2f} (NMS=0.45): {count} face(s) detected")

    # 3. Inspect ALL raw detections with score_threshold=0.05, nms_threshold=1.0 (NO NMS)
    print(f"\n3. RAW PROPOSALS (score_threshold=0.05, nms_threshold=1.0):")
    raw_fd_no_nms = cv2.FaceDetectorYN.create(
        model=str(YUNET_MODEL_PATH),
        config="",
        input_size=(w, h),
        score_threshold=0.05,
        nms_threshold=1.0,
        top_k=50
    )
    _, all_faces = raw_fd_no_nms.detect(cv_img)
    if all_faces is not None:
        print(f"   Total raw proposals found: {len(all_faces)}")
        # Sort by confidence descending
        sorted_proposals = sorted(all_faces, key=lambda f: float(f[-1]), reverse=True)
        for i, f in enumerate(sorted_proposals[:10], 1):
            fx, fy, fw, fh = f[:4].astype(int)
            conf = float(f[-1])
            print(f"   Candidate #{i}: box=[{fx}, {fy}, {fw}, {fh}], confidence={conf:.4f} ({conf*100:.2f}%)")
    else:
        print("   No raw proposals found at 0.05!")

    # 4. Also check if resolution scaling affects it:
    print(f"\n4. TESTING DIFFERENT RESOLUTION SCALES (score_threshold=0.55, nms=0.45):")
    scales = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    for sc in scales:
        sw = int(w * sc)
        sh = int(h * sc)
        scaled_img = cv2.resize(cv_img, (sw, sh))
        scale_fd = cv2.FaceDetectorYN.create(
            model=str(YUNET_MODEL_PATH),
            config="",
            input_size=(sw, sh),
            score_threshold=0.55,
            nms_threshold=0.45,
            top_k=25
        )
        _, sc_faces = scale_fd.detect(scaled_img)
        count = len(sc_faces) if sc_faces is not None else 0
        scores = [f"{float(f[-1]):.2f}" for f in sc_faces] if sc_faces is not None else []
        print(f"   Scale {sc:.2f} ({sw}x{sh}): {count} faces detected -> scores: {scores}")

if __name__ == "__main__":
    img1 = Path("backend/debug_uploads/20261125_021144_428384_multi_face.jpg")
    img2 = Path("backend/debug_uploads/20261124_233212_068389_group3.jpg")
    if img1.exists():
        investigate_image(img1)
    if img2.exists():
        investigate_image(img2)
