import io
import time
import hashlib
import threading
from pathlib import Path
from typing import Union, Dict, Any
from PIL import Image, ImageOps

import config
from model_architecture import build_model

# Decompression bomb protection (enforce strict pixel ceiling)
Image.MAX_IMAGE_PIXELS = getattr(config, "MAX_IMAGE_PIXELS", 25_000_000)


class ModelIntegrityError(RuntimeError):
    """Raised when cryptographic SHA-256 verification of a model artifact fails."""


def verify_model_sha256(file_path: Path) -> bool:
    """
    Verifies cryptographic SHA-256 integrity of model assets against config.EXPECTED_MODEL_HASHES
    when config.VERIFY_MODEL_HASHES is enabled. Raises ModelIntegrityError on mismatch.
    """
    if not getattr(config, "VERIFY_MODEL_HASHES", True):
        return True
    expected_map = getattr(config, "EXPECTED_MODEL_HASHES", {})
    expected_hash = expected_map.get(file_path.name)
    if not expected_hash:
        return True
    h = hashlib.sha256()
    with open(file_path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    actual_hash = h.hexdigest()
    if actual_hash != expected_hash:
        raise ModelIntegrityError(
            f"Model integrity check FAILED for '{file_path.name}': expected {expected_hash[:12]}..., got {actual_hash[:12]}..."
        )
    return True


def validate_image_magic_bytes(data: bytes) -> bool:
    """
    Validates binary magic-byte headers for allowed image formats (JPEG, PNG, WEBP, BMP, TIFF)
    so spoofed non-image payloads (HTML/script/executable disguised with .jpg) are rejected early.
    """
    if not data or len(data) < 12:
        return False
    if data[:3] == b"\xff\xd8\xff":  # JPEG
        return True
    if data[:8] == b"\x89PNG\r\n\x1a\n":  # PNG
        return True
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":  # WEBP
        return True
    if data[:2] == b"BM":  # BMP
        return True
    if data[:4] in (b"II*\x00", b"MM\x00*"):  # TIFF
        return True
    return False


# Validation-tuned classification thresholds (tuned on splits/val.csv + camera-condition validation set)
# - fake_prob >= FAKE_THRESHOLD (0.78) -> "FAKE"
# - fake_prob <= REAL_THRESHOLD (0.35) (i.e. real_prob >= 0.65) -> "REAL"
# - REAL_THRESHOLD < fake_prob < FAKE_THRESHOLD -> "UNCERTAIN"
FAKE_THRESHOLD = 0.78
REAL_THRESHOLD = 0.35

# Phase 2: Per-Face Sharpness and Blur Quality Gate (Resolution-aware Laplacian Variance)
# Empirically calibrated across high-res (1080p+), standard, and low-res distant faces.
# Bounded to catch severe blur (uncertain.pnj.png: native 7.03, 224: 8.26) while strictly avoiding
# false rejection of smooth high-res portraits (zill e.jpeg: 224: 199.04) or small distant faces (fake3.jpg: native 664.32).
SHARPNESS_THRESHOLD = 20.0

# Multi-face capacity and detection limits (Phase 2 optimization)
MAX_FACES_DETECTED = getattr(config, "MAX_FACES_DETECTED", 25)
MAX_FACES_EVALUATED = getattr(config, "MAX_FACES_EVALUATED", 20)

# Face detection configuration (YuNet ONNX model, ~232 KB)
YUNET_MODEL_PATH = config.MODEL_DIR / "face_detection_yunet_2023mar.onnx"
_face_detector = None
_face_detector_lock = threading.Lock()

# Secondary Human-Face Verification Gate (MediaPipe FaceLandmarker, 478 human facial landmarks)
# Filters out YuNet non-human false positives (e.g., Golden Retriever / animals) before EfficientNet-B0 inference.
# Calibrated at det >= 0.60, pres >= 0.65: rejects animal false positives while preserving 100% recall on verified human benchmarks.
MEDIAPIPE_LANDMARKER_PATH = config.MODEL_DIR / "face_landmarker.task"
HUMAN_VERIFIER_DET_CONF = 0.60
HUMAN_VERIFIER_PRES_CONF = 0.65
HUMAN_VERIFIER_MIN_LANDMARKS = 468
_human_verifier = None
_human_verifier_lock = threading.Lock()
_partial_face_verifier = None
_partial_face_verifier_lock = threading.Lock()
PARTIAL_FACE_YUNET_SCORE_MIN = 0.90
PARTIAL_FACE_BORDER_MARGIN_PX = 5
PARTIAL_FACE_MP_CONF = 0.15
MIN_CONTEXT_CROP_SIZE = 224


def get_human_face_verifier():
    """Returns singleton MediaPipe FaceLandmarker instance for secondary human-face verification."""
    global _human_verifier
    if _human_verifier is None and MEDIAPIPE_LANDMARKER_PATH.is_file():
        with _human_verifier_lock:
            if _human_verifier is None and MEDIAPIPE_LANDMARKER_PATH.is_file():
                try:
                    verify_model_sha256(MEDIAPIPE_LANDMARKER_PATH)
                    from mediapipe.tasks import python as mp_python
                    from mediapipe.tasks.python import vision
                    base_options = mp_python.BaseOptions(model_asset_path=str(MEDIAPIPE_LANDMARKER_PATH))
                    options = vision.FaceLandmarkerOptions(
                        base_options=base_options,
                        num_faces=1,
                        min_face_detection_confidence=HUMAN_VERIFIER_DET_CONF,
                        min_face_presence_confidence=HUMAN_VERIFIER_PRES_CONF,
                        output_face_blendshapes=False,
                        output_facial_transformation_matrixes=False,
                    )
                    _human_verifier = vision.FaceLandmarker.create_from_options(options)
                except ModelIntegrityError:
                    raise
                except Exception as e:
                    print(f"[Detector] Error initializing MediaPipe FaceLandmarker: {e}", flush=True)
    return _human_verifier


def verify_human_face_crop(pil_crop: Image.Image) -> Dict[str, Any]:
    """
    Secondary Human-Face Verification Gate using MediaPipe FaceLandmarker.
    Fail-closed design:
      - Returns status='verified' only when >= 468 human facial landmarks are localized.
      - Returns status='rejected' when no human facial mesh is detected (e.g. animals/objects).
      - Returns status='error' if verifier is unavailable or throws an exception (never passes unverified crop to EfficientNet-B0).
    """
    verifier = get_human_face_verifier()
    if verifier is None:
        return {
            "verified": False,
            "status": "error",
            "landmark_count": 0,
            "reason": "Secondary human-face verifier (MediaPipe FaceLandmarker) is unavailable.",
        }
    try:
        import mediapipe as mp
        import numpy as np
        rgb = np.ascontiguousarray(np.array(pil_crop.convert("RGB")), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with _human_verifier_lock:
            result = verifier.detect(mp_img)
        if result.face_landmarks and len(result.face_landmarks) > 0:
            lm_count = len(result.face_landmarks[0])
            if lm_count >= HUMAN_VERIFIER_MIN_LANDMARKS:
                return {
                    "verified": True,
                    "status": "verified",
                    "landmark_count": lm_count,
                    "reason": "Human facial landmark mesh verified.",
                }
        return {
            "verified": False,
            "status": "rejected",
            "landmark_count": 0,
            "reason": "Candidate failed human facial landmark verification (non-human or invalid face geometry).",
        }
    except Exception as ver_err:
        return {
            "verified": False,
            "status": "error",
            "landmark_count": 0,
            "reason": f"Human-face verification error: {str(ver_err)}",
        }


def get_partial_face_verifier():
    """Lazy singleton low-threshold MediaPipe FaceLandmarker used ONLY to confirm border-truncated partial human faces."""
    global _partial_face_verifier
    if _partial_face_verifier is None and MEDIAPIPE_LANDMARKER_PATH.is_file():
        with _partial_face_verifier_lock:
            if _partial_face_verifier is None and MEDIAPIPE_LANDMARKER_PATH.is_file():
                try:
                    verify_model_sha256(MEDIAPIPE_LANDMARKER_PATH)
                    from mediapipe.tasks import python as mp_python
                    from mediapipe.tasks.python import vision
                    base_options = mp_python.BaseOptions(model_asset_path=str(MEDIAPIPE_LANDMARKER_PATH))
                    options = vision.FaceLandmarkerOptions(
                        base_options=base_options,
                        num_faces=1,
                        min_face_detection_confidence=PARTIAL_FACE_MP_CONF,
                        min_face_presence_confidence=PARTIAL_FACE_MP_CONF,
                        output_face_blendshapes=False,
                        output_facial_transformation_matrixes=False,
                    )
                    _partial_face_verifier = vision.FaceLandmarker.create_from_options(options)
                except ModelIntegrityError:
                    raise
                except Exception as e:
                    print(f"[Detector] Error initializing partial-face verifier: {e}", flush=True)
    return _partial_face_verifier


def verify_partial_truncated_face(pil_crop: Image.Image) -> bool:
    """
    Confirms whether a border-truncated high-confidence YuNet candidate exhibits partial human facial landmark
    structure (never relying on YuNet confidence alone). Returns True only if >=468 partial landmarks fit.
    """
    verifier = get_partial_face_verifier()
    if verifier is None:
        return False
    try:
        import mediapipe as mp
        import numpy as np
        rgb = np.ascontiguousarray(np.array(pil_crop.convert("RGB")), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with _partial_face_verifier_lock:
            result = verifier.detect(mp_img)
        return bool(
            result.face_landmarks
            and len(result.face_landmarks) > 0
            and len(result.face_landmarks[0]) >= HUMAN_VERIFIER_MIN_LANDMARKS
        )
    except Exception:
        return False


def get_face_detector(nms_threshold: float = 0.45, top_k: int = MAX_FACES_DETECTED, score_threshold: float = 0.55):
    """Returns singleton FaceDetectorYN instance with tuned NMS (0.45) and capacity (25)."""
    global _face_detector
    if _face_detector is None and YUNET_MODEL_PATH.is_file():
        with _face_detector_lock:
            if _face_detector is None and YUNET_MODEL_PATH.is_file():
                try:
                    verify_model_sha256(YUNET_MODEL_PATH)
                    import cv2
                    _face_detector = cv2.FaceDetectorYN.create(
                        model=str(YUNET_MODEL_PATH),
                        config="",
                        input_size=(320, 320),
                        score_threshold=score_threshold,
                        nms_threshold=nms_threshold,
                        top_k=top_k
                    )
                except ModelIntegrityError:
                    raise
                except Exception as e:
                    print(f"[Detector] Note: Could not initialize FaceDetectorYN ({e}). Using aspect-ratio heuristics.", flush=True)
    return _face_detector


def reset_face_detector():
    """Resets the singleton face detector instance to allow parameter reinitialization."""
    global _face_detector
    with _face_detector_lock:
        _face_detector = None


class DeepfakeDetector:
    """
    Production Deepfake Detection pipeline powered by EfficientNet-B0 forensics.
    Uses trained neural network weights for direct inference with temperature calibration.
    """
    def __init__(self, model_path: Union[str, Path] = config.MODEL_PATH, device = None):
        self.device = device if device is not None else config.get_device()
        self.model_path = Path(model_path)
        self.model = None
        self.is_custom_trained = False
        self.transform = None

        self._load_model()

    def _load_model(self):
        """
        Loads trained model weights if present, or initializes pretrained backbone.
        """
        import torch
        from torchvision import transforms

        self.transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGE_MEAN, std=config.IMAGE_STD)
        ])

        has_custom_weights = self.model_path.exists()
        self.model = build_model(pretrained=not has_custom_weights, num_classes=2, device=self.device)
        
        if has_custom_weights:
            try:
                verify_model_sha256(self.model_path)
                # Safe deserialization: weights_only=True prevents arbitrary pickle code execution
                checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
                if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                    self.model.load_state_dict(checkpoint["state_dict"])
                elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    self.model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    self.model.load_state_dict(checkpoint)
                self.is_custom_trained = True
                print(f"[Detector] Loaded custom trained weights from {self.model_path}", flush=True)
            except ModelIntegrityError:
                raise
            except Exception as e:
                if getattr(config, "APP_ENV", "development") == "production":
                    raise RuntimeError(f"Failed to load verified model weights in production: {e}") from e
                print(f"[Detector] Warning: Could not load custom weights ({e}). Using initialized backbone.", flush=True)
        else:
            if getattr(config, "APP_ENV", "development") == "production":
                raise RuntimeError(f"Trained model weights not found in production at {self.model_path}.")
            print(f"[Detector] No custom weights at {self.model_path}. Initialized EfficientNet-B0 backbone.", flush=True)

        self.model.eval()

    def inspect_and_validate_image(self, file_source: Union[str, Path, bytes, io.BytesIO, Image.Image]):
        """
        Validates the input image, extracts raw forensic metadata (EXIF, mode, dimensions),
        applies orientation normalization and aspect-ratio alignment.
        Returns: (processed_pil_image, metadata_dict)
        """
        try:
            # 1. Verify file integrity directly after opening
            if isinstance(file_source, (str, Path)):
                with Image.open(file_source) as v_img:
                    v_img.verify()
                img = Image.open(file_source)
            elif isinstance(file_source, (bytes, bytearray)):
                raw_bytes = bytes(file_source)
                if not validate_image_magic_bytes(raw_bytes):
                    raise ValueError("Invalid image binary header. File content does not match an allowed image format.")
                with Image.open(io.BytesIO(raw_bytes)) as v_img:
                    v_img.verify()
                img = Image.open(io.BytesIO(raw_bytes))
            elif isinstance(file_source, io.BytesIO):
                file_source.seek(0)
                with Image.open(file_source) as v_img:
                    v_img.verify()
                file_source.seek(0)
                img = Image.open(file_source)
            elif isinstance(file_source, Image.Image):
                img = file_source
            else:
                raise ValueError("Unsupported image input type.")

            raw_w, raw_h = img.size
            raw_mode = img.mode
            raw_format = getattr(img, "format", None) or "UNKNOWN"

            # Check EXIF orientation tag
            exif_orientation = 1
            try:
                exif = img.getexif()
                if exif:
                    exif_orientation = exif.get(0x0112, 1)
            except Exception:
                pass

            # Apply EXIF orientation transpose and convert to RGB
            img = ImageOps.exif_transpose(img).convert("RGB")
            post_exif_w, post_exif_h = img.size

            if post_exif_w < 10 or post_exif_h < 10:
                raise ValueError(f"Image is too small ({post_exif_w}x{post_exif_h}). Minimum required is 10x10.")
            max_dim = getattr(config, "MAX_IMAGE_DIMENSION", 8192)
            if post_exif_w > max_dim or post_exif_h > max_dim:
                raise ValueError(f"Image dimensions ({post_exif_w}x{post_exif_h}) exceed maximum allowed ({max_dim}x{max_dim}).")

            # Face Detection and Alignment with ~20% margin to match CelebA/FFHQ domain
            crop_applied = False
            crop_box = None
            face_detected = False
            faces_count = 0
            primary_face_box = None
            crop_strategy = "direct"
            faces_data = []
            det_w, det_h = post_exif_w, post_exif_h
            scale = 1.0
            yunet_raw_candidates = 0
            rejected_non_human_candidates = 0
            partial_truncated_candidates = 0
            verifier_error = False
            verifier_error_detail = None

            fd = get_face_detector()
            if fd is not None:
                try:
                    import cv2
                    import numpy as np
                    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

                    # Phase 3: Bounded Adaptive Detection Resolution Strategy
                    # Replaces the fixed 640px ceiling with an adaptive resolution bounded between
                    # 640px and 1024px to preserve small-face facial landmarks in crowded scenes
                    # while maintaining real-time sub-70ms CPU detection latency.
                    max_orig = max(post_exif_w, post_exif_h)
                    min_orig = min(post_exif_w, post_exif_h)
                    
                    ADAPTIVE_MIN_CEILING = 640
                    ADAPTIVE_MAX_CEILING = 1024

                    if max_orig <= ADAPTIVE_MAX_CEILING:
                        # Images within 1024px retain native resolution for maximum spatial fidelity
                        scale = 1.0
                        det_w, det_h = post_exif_w, post_exif_h
                        cv_det = cv_img
                    else:
                        # High-resolution imagery (1080p, 1440p, 4K, camera uploads):
                        # Scaled adaptively to the 1024px ceiling (2.56x higher pixel density than 640px)
                        scale = float(ADAPTIVE_MAX_CEILING) / float(max_orig)
                        # Ensure smaller dimension does not drop below 160px for extreme aspect ratios
                        if (min_orig * scale) < 160 and min_orig >= 160:
                            scale = min(1.0, 160.0 / float(min_orig))
                        
                        det_w = max(1, int(round(post_exif_w * scale)))
                        det_h = max(1, int(round(post_exif_h * scale)))
                        cv_det = cv2.resize(cv_img, (det_w, det_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

                    scale_x = float(det_w) / float(post_exif_w)
                    scale_y = float(det_h) / float(post_exif_h)

                    fd.setInputSize((det_w, det_h))
                    _, raw_faces = fd.detect(cv_det)

                    if raw_faces is not None and len(raw_faces) > 0:
                        candidate_faces = []
                        for rf in raw_faces:
                            if scale_x != 1.0 or scale_y != 1.0:
                                fx = int(round(rf[0] / scale_x))
                                fy = int(round(rf[1] / scale_y))
                                fw = int(round(rf[2] / scale_x))
                                fh = int(round(rf[3] / scale_y))
                            else:
                                fx = int(round(rf[0]))
                                fy = int(round(rf[1]))
                                fw = int(round(rf[2]))
                                fh = int(round(rf[3]))

                            # Clamping safely to original image boundaries
                            fx = max(0, min(fx, post_exif_w - 1))
                            fy = max(0, min(fy, post_exif_h - 1))
                            fw = max(1, min(fw, post_exif_w - fx))
                            fh = max(1, min(fh, post_exif_h - fy))
                            score = float(rf[-1]) if len(rf) > 4 else 1.0
                            candidate_faces.append(np.array([fx, fy, fw, fh, score], dtype=np.float32))

                        # Phase B: Secondary high-resolution pass for large crowded images
                        # Triggers only when image is sufficiently large (>=1200px) and initial pass indicates crowded scene (>=5 faces)
                        if max_orig >= 1200 and len(raw_faces) >= 5:
                            scale_sec = min(2.0, 3500.0 / float(max_orig))
                            det_sec_w = int(round(post_exif_w * scale_sec))
                            det_sec_h = int(round(post_exif_h * scale_sec))
                            cv_sec = cv2.resize(cv_img, (det_sec_w, det_sec_h), interpolation=cv2.INTER_LINEAR)

                            fd.setInputSize((det_sec_w, det_sec_h))
                            fd.setScoreThreshold(0.30)
                            fd.setTopK(50)
                            _, raw_faces_sec = fd.detect(cv_sec)
                            del cv_sec
                            fd.setScoreThreshold(0.55)
                            fd.setTopK(MAX_FACES_DETECTED)

                            if raw_faces_sec is not None and len(raw_faces_sec) > 0:
                                scale_sec_x = float(det_sec_w) / float(post_exif_w)
                                scale_sec_y = float(det_sec_h) / float(post_exif_h)
                                for rf in raw_faces_sec:
                                    fx = int(round(rf[0] / scale_sec_x))
                                    fy = int(round(rf[1] / scale_sec_y))
                                    fw = int(round(rf[2] / scale_sec_x))
                                    fh = int(round(rf[3] / scale_sec_y))

                                    fx = max(0, min(fx, post_exif_w - 1))
                                    fy = max(0, min(fy, post_exif_h - 1))
                                    fw = max(1, min(fw, post_exif_w - fx))
                                    fh = max(1, min(fh, post_exif_h - fy))
                                    score = float(rf[-1]) if len(rf) > 4 else 1.0
                                    candidate_faces.append(np.array([fx, fy, fw, fh, score], dtype=np.float32))

                        # Deduplicate detections across multi-resolution passes using NMS
                        if len(candidate_faces) > 1:
                            boxes = [[int(f[0]), int(f[1]), int(f[2]), int(f[3])] for f in candidate_faces]
                            scores = [float(f[4]) for f in candidate_faces]
                            indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=0.40)
                            if len(indices) > 0:
                                idx_list = [int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i) for i in indices]
                                faces = [candidate_faces[i] for i in idx_list]
                            else:
                                faces = candidate_faces
                        else:
                            faces = candidate_faces

                        total_detected_count = len(faces)
                        # Sort detected faces by bounding box area (w * h) descending (prioritize primary faces)
                        sorted_faces = sorted(faces, key=lambda f: float(f[2] * f[3]), reverse=True)
                        
                        # Apply capacity limit: prioritize up to MAX_FACES_EVALUATED faces
                        if len(sorted_faces) > MAX_FACES_EVALUATED:
                            evaluated_faces = sorted_faces[:MAX_FACES_EVALUATED]
                            omitted_faces_count = len(sorted_faces) - MAX_FACES_EVALUATED
                            omission_notice = f"{omitted_faces_count} detected background/smaller faces omitted from inference to preserve real-time performance. Prioritized top {MAX_FACES_EVALUATED} primary faces by area."
                        else:
                            evaluated_faces = sorted_faces
                            omitted_faces_count = 0
                            omission_notice = None

                        faces_count = len(evaluated_faces)
                        yunet_raw_candidates = len(evaluated_faces)
                        
                        # Process each evaluated face independently with Secondary Human-Face Verification Gate
                        for idx, f in enumerate(evaluated_faces):
                            fx, fy, fw, fh = f[:4].astype(int)
                            f_box = [int(fx), int(fy), int(fw), int(fh)]
                            
                            # Single-image curated portrait condition (CelebA / FFHQ dataset parity)
                            # Only applies when the single detected face is centered (within 15% of canvas center)
                            # and occupies at least 35% of total canvas area (preventing uncropped square camera photos)
                            face_area_ratio = float(fw * fh) / float(post_exif_w * post_exif_h)
                            center_dx = abs((fx + fw / 2.0) - post_exif_w / 2.0) / float(post_exif_w)
                            center_dy = abs((fy + fh / 2.0) - post_exif_h / 2.0) / float(post_exif_h)

                            if (idx == 0 and post_exif_w == post_exif_h and 
                                face_area_ratio >= 0.30 and center_dx <= 0.15 and center_dy <= 0.15 and
                                (fw >= 0.45 * post_exif_w or fh >= 0.50 * post_exif_h) and
                                (len(sorted_faces) == 1 or all(float(f2[2] * f2[3]) < 0.35 * float(fw * fh) for f2 in sorted_faces[1:]))):
                                f_crop = img
                                f_crop_box = [0, 0, post_exif_w, post_exif_h]
                                f_crop_strategy = "already_framed_face_portrait"
                            else:
                                # Independent square crop around face with 20% margin
                                margin = 0.20
                                cx = fx + fw // 2
                                cy = fy + fh // 2
                                face_size = max(fw, fh)
                                crop_size = int(face_size * (1.0 + margin * 2))

                                # Phase 3A: Minimum 224x224 Context Window for Small Single-Face Crops
                                # Avoids excessive artificial bilinear upscaling (<224px -> 224x224) that erases
                                # high-frequency diffusion cues on single-face upper-body/full-torso portraits,
                                # while keeping multi-face crops tightly bounded to prevent face overlap.
                                if (
                                    len(evaluated_faces) == 1
                                    and crop_size < MIN_CONTEXT_CROP_SIZE
                                    and min(post_exif_w, post_exif_h) >= MIN_CONTEXT_CROP_SIZE
                                ):
                                    side = min(max(crop_size, MIN_CONTEXT_CROP_SIZE), post_exif_w, post_exif_h)
                                    f_crop_strategy = "face_context_min224"
                                else:
                                    side = min(crop_size, post_exif_w, post_exif_h)
                                    f_crop_strategy = "face_aligned_20pct_margin"

                                if side < 10:
                                    side = min(10, min(post_exif_w, post_exif_h))
                                x1 = max(0, min(cx - side // 2, post_exif_w - side))
                                y1 = max(0, min(cy - side // 2, post_exif_h - side))
                                x2 = x1 + side
                                y2 = y1 + side
                                f_crop_box = [int(x1), int(y1), int(x2), int(y2)]
                                f_crop = img.crop((f_crop_box[0], f_crop_box[1], f_crop_box[2], f_crop_box[3]))
                            
                            # Secondary Human-Face Verification Gate (MediaPipe FaceLandmarker)
                            # Rejects non-human false positives (e.g. dogs/animals) and fail-closes on verifier errors
                            # so unverified candidates NEVER reach EfficientNet-B0.
                            v_info = verify_human_face_crop(f_crop)
                            f_score = float(f[-1]) if len(f) > 4 else 1.0
                            if v_info["verified"]:
                                faces_data.append({
                                    "face_id": len(faces_data) + 1,
                                    "box": f_box,
                                    "crop_box": f_crop_box,
                                    "crop_strategy": f_crop_strategy,
                                    "pil_image": f_crop,
                                    "score": f_score,
                                    "human_verified": True,
                                    "landmark_count": v_info["landmark_count"],
                                })
                            elif v_info["status"] == "error":
                                verifier_error = True
                                verifier_error_detail = v_info["reason"]
                            else:
                                # Phase 3B: Border-Truncated Partial Face Detection (multi-signal: border geometry +
                                # high YuNet confidence + low-threshold MediaPipe landmark confirmation; never confidence alone).
                                touches_border = (
                                    fx <= PARTIAL_FACE_BORDER_MARGIN_PX
                                    or fy <= PARTIAL_FACE_BORDER_MARGIN_PX
                                    or (fx + fw) >= (post_exif_w - PARTIAL_FACE_BORDER_MARGIN_PX)
                                    or (fy + fh) >= (post_exif_h - PARTIAL_FACE_BORDER_MARGIN_PX)
                                )
                                if (
                                    touches_border
                                    and f_score >= PARTIAL_FACE_YUNET_SCORE_MIN
                                    and verify_partial_truncated_face(f_crop)
                                ):
                                    partial_truncated_candidates += 1
                                else:
                                    rejected_non_human_candidates += 1

                        if len(faces_data) > 0:
                            face_detected = True
                            primary_face_box = faces_data[0]["box"]
                            crop_box = tuple(faces_data[0]["crop_box"])
                            crop_strategy = faces_data[0]["crop_strategy"]
                            crop_applied = (crop_strategy != "already_framed_face_portrait")
                            img = faces_data[0]["pil_image"]
                except Exception as fd_err:
                    print(f"[Detector] Face detection pass warning: {fd_err}", flush=True)

            # Fallback if no face was detected and image is non-square
            if not face_detected and post_exif_w != post_exif_h:
                side = min(post_exif_w, post_exif_h)
                if post_exif_h > post_exif_w:
                    # Tall portrait photo fallback: upper-biased framing where head resides
                    top = max(0, min(int((post_exif_h - side) * 0.15), post_exif_h - side))
                    crop_box = (0, top, side, top + side)
                    crop_strategy = "fallback_upper_portrait"
                else:
                    # Wide landscape photo fallback: center crop
                    left = (post_exif_w - side) // 2
                    crop_box = (left, 0, left + side, side)
                    crop_strategy = "fallback_center_landscape"
                img = img.crop(crop_box)
                crop_applied = True

            meta = {
                "raw_dimensions": [raw_w, raw_h],
                "raw_mode": raw_mode,
                "raw_format": raw_format,
                "exif_orientation": exif_orientation,
                "post_exif_dimensions": [post_exif_w, post_exif_h],
                "detection_dimensions": [det_w, det_h],
                "detection_scale": round(float(scale), 4),
                "face_detected": face_detected,
                "faces_count": len(faces_data),
                "faces_detected_count": total_detected_count if face_detected else 0,
                "faces_evaluated_count": len(faces_data),
                "omitted_faces_count": omitted_faces_count if face_detected else 0,
                "omission_notice": omission_notice if face_detected else None,
                "primary_face_box": primary_face_box,
                "crop_strategy": crop_strategy,
                "crop_applied": crop_applied,
                "crop_box": list(crop_box) if crop_box else None,
                "final_pil_size": list(img.size),
                "faces_data": faces_data,
                "human_face_verifier": "MediaPipe-FaceLandmarker",
                "yunet_raw_candidates": yunet_raw_candidates,
                "human_faces_verified": len(faces_data),
                "rejected_non_human_candidates": rejected_non_human_candidates,
                "partial_truncated_candidates": partial_truncated_candidates,
                "verifier_error": verifier_error,
                "verifier_error_detail": verifier_error_detail,
            }
            return img, meta
        except Exception as e:
            raise ValueError(f"Invalid or corrupted image file: {str(e)}")

    def validate_image(self, file_source: Union[str, Path, bytes, io.BytesIO, Image.Image]) -> Image.Image:
        """
        Validates the input image format, structure, and integrity.
        Returns a valid PIL Image in RGB format.
        """
        img, _ = self.inspect_and_validate_image(file_source)
        return img

    @staticmethod
    def measure_crop_sharpness(pil_crop: Image.Image) -> Dict[str, Any]:
        """
        Calculates resolution-aware sharpness using dual-scale Laplacian Variance:
        1. Native crop variance: preserves micro-texture in small / distant face crops (< 224px)
           where upsampling would introduce artificial bilinear smoothing.
        2. Standardized 224x224 crop variance: preserves edge gradients in large / high-res crops (> 224px)
           where pixel gradients are spread over hundreds of pixels.
        Returns: {
            "sharpness_score": float,
            "raw_variance": float,
            "var_224": float,
            "is_sharp": bool
        }
        """
        import cv2
        import numpy as np

        gray = np.array(pil_crop.convert("L"))
        if gray.size == 0:
            return {"sharpness_score": 0.0, "raw_variance": 0.0, "var_224": 0.0, "is_sharp": False}

        raw_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 224x224 normalized resize matching model input geometry
        interp = cv2.INTER_AREA if (gray.shape[0] >= 224 and gray.shape[1] >= 224) else cv2.INTER_LINEAR
        crop_224 = cv2.resize(gray, (224, 224), interpolation=interp)
        var_224 = float(cv2.Laplacian(crop_224, cv2.CV_64F).var())

        # Resolution-aware sharpness metric: max of native and 224 variance
        sharpness_score = round(max(raw_var, var_224), 2)
        is_sharp = bool(sharpness_score >= SHARPNESS_THRESHOLD)

        return {
            "sharpness_score": sharpness_score,
            "raw_variance": round(raw_var, 2),
            "var_224": round(var_224, 2),
            "is_sharp": is_sharp
        }

    def predict(self, file_source: Union[str, Path, bytes, io.BytesIO, Image.Image]) -> Dict[str, Any]:
        """
        Performs deepfake detection on the uploaded image.
        Supports multi-face deepfake detection:
        - Detects all faces via YuNet (top_k=10)
        - Evaluates each detected face independently using EfficientNet-B0
        - Generates individual face metrics (box, probabilities, verdict)
        - Computes overall verdict:
          * Any FAKE face -> FAKE DETECTED
          * Otherwise, any UNCERTAIN face -> UNCERTAIN
          * All REAL faces -> REAL
        - Handles zero-face images gracefully using existing fallback framing
        """
        import torch
        import numpy as np

        start_time = time.time()
        
        # 1. Validate & extract forensic metadata and all detected face crops
        primary_pil, img_meta = self.inspect_and_validate_image(file_source)
        faces_data = img_meta.get("faces_data", [])

        # Phase 1: Zero-Face & Secondary Human-Face Verification Enforcement Gate
        # When 0 verified human faces remain, immediately halt without executing EfficientNet-B0 on any crop.
        if len(faces_data) == 0:
            latency_ms = round((time.time() - start_time) * 1000, 1)
            is_verifier_err = bool(img_meta.get("verifier_error", False))
            rejected_cnt = int(img_meta.get("rejected_non_human_candidates", 0))
            partial_cnt = int(img_meta.get("partial_truncated_candidates", 0))

            if is_verifier_err:
                gate_result = "UNCERTAIN"
                gate_verdict = "UNCERTAIN (HUMAN FACE VERIFICATION UNAVAILABLE)"
                gate_quality_issue = "HUMAN_VERIFICATION_UNAVAILABLE"
                explanatory_message = (
                    img_meta.get("verifier_error_detail")
                    or "Human-face verification could not be completed safely. EfficientNet-B0 inference was halted."
                )
            elif partial_cnt > 0:
                gate_result = "UNCERTAIN"
                gate_verdict = "UNCERTAIN (PARTIAL / TRUNCATED FACE)"
                gate_quality_issue = "PARTIAL_TRUNCATED_FACE"
                explanatory_message = (
                    "Detected face is partially truncated at the image boundary and could not complete full human "
                    "facial landmark verification. DeepFake classification was withheld for forensic safety."
                )
            else:
                gate_result = "NO_FACE_DETECTED"
                gate_verdict = "NO HUMAN FACE DETECTED"
                gate_quality_issue = None
                if rejected_cnt > 0:
                    explanatory_message = (
                        "No verified human face was detected in the uploaded image "
                        f"({rejected_cnt} non-human or invalid candidate(s) rejected by secondary human-face verification). "
                        "DeepFake detection requires at least one visible human face."
                    )
                else:
                    explanatory_message = "No human face was localized in the uploaded image. DeepFake detection requires at least one visible human face."

            debug_info = {
                "detector_file": str(Path(__file__).resolve()),
                "model_path": str(self.model_path.resolve()),
                "is_custom_trained": self.is_custom_trained,
                "raw_dimensions": img_meta.get("raw_dimensions"),
                "raw_mode": img_meta.get("raw_mode"),
                "raw_format": img_meta.get("raw_format"),
                "exif_orientation": img_meta.get("exif_orientation"),
                "post_exif_dimensions": img_meta.get("post_exif_dimensions"),
                "detection_dimensions": img_meta.get("detection_dimensions", img_meta.get("post_exif_dimensions")),
                "detection_scale": img_meta.get("detection_scale", 1.0),
                "face_detected": False,
                "faces_count": 0,
                "faces_detected_count": 0,
                "faces_evaluated": 0,
                "omitted_faces_count": 0,
                "omission_notice": None,
                "primary_face_box": None,
                "crop_strategy": img_meta.get("crop_strategy", "direct"),
                "crop_applied": False,
                "crop_box": None,
                "preprocessed_tensor_shape": None,
                "tensor_stats": None,
                "raw_logits": [0.0, 0.0],
                "real_probability_unscaled": 0.0,
                "fake_probability_unscaled": 0.0,
                "overall_verdict": gate_verdict,
                "quality_issue": gate_quality_issue,
                "human_face_verifier": img_meta.get("human_face_verifier", "MediaPipe-FaceLandmarker"),
                "yunet_raw_candidates": img_meta.get("yunet_raw_candidates", 0),
                "human_faces_verified": 0,
                "rejected_non_human_candidates": rejected_cnt,
                "partial_truncated_candidates": partial_cnt,
                "verifier_error": is_verifier_err,
                "message": explanatory_message,
            }
            return {
                "result": gate_result,
                "overall_verdict": gate_verdict,
                "confidence": 0.0,
                "real_probability": 0.0,
                "fake_probability": 0.0,
                "faces_count": 0,
                "faces_detected_count": 0,
                "faces_evaluated_count": 0,
                "omitted_faces_count": 0,
                "omission_notice": None,
                "faces": [],
                "quality_issue": gate_quality_issue,
                "quality_message": explanatory_message if (is_verifier_err or partial_cnt > 0) else None,
                "message": explanatory_message,
                "threshold_fake": FAKE_THRESHOLD,
                "threshold_real": REAL_THRESHOLD,
                "latency_ms": latency_ms,
                "model": "EfficientNet-B0-Forensics",
                "is_custom_trained": self.is_custom_trained,
                "debug_info": debug_info
            }

        faces_results = []

        if len(faces_data) > 0:
            # 2. Phase 2: Per-Face Sharpness Validation & Selective Batch Inference
            # Evaluate sharpness independently for every detected face crop.
            # Faces failing the sharpness threshold skip EfficientNet inference entirely,
            # preventing low-pass filtered faces from producing false REAL/FAKE verdicts.
            valid_indices = []
            tensor_list = []

            for idx, f_info in enumerate(faces_data):
                sh_info = self.measure_crop_sharpness(f_info["pil_image"])
                f_info["sharpness_info"] = sh_info

                if not sh_info["is_sharp"]:
                    # Severe blur detected: skip neural network forward pass for this face
                    faces_results.append({
                        "face_id": f_info["face_id"],
                        "box": f_info["box"],
                        "crop_box": f_info["crop_box"],
                        "crop_strategy": f_info["crop_strategy"],
                        "result": "UNCERTAIN",
                        "verdict": "UNCERTAIN",
                        "prediction": "UNCERTAIN",
                        "confidence": 0.0,
                        "real_probability": 0.0,
                        "fake_probability": 0.0,
                        "raw_logits": [0.0, 0.0],
                        "status": "quality_rejected",
                        "quality_issue": "INSUFFICIENT_SHARPNESS",
                        "sharpness_score": sh_info["sharpness_score"],
                        "quality_message": "Face image has insufficient sharpness (severe blur detected). DeepFake forensics requires a clear, in-focus human face.",
                    })
                    continue

                try:
                    t = self.transform(f_info["pil_image"])
                    tensor_list.append(t)
                    valid_indices.append(idx)
                except Exception as prep_err:
                    faces_results.append({
                        "face_id": f_info["face_id"],
                        "box": f_info["box"],
                        "crop_box": f_info["crop_box"],
                        "crop_strategy": f_info["crop_strategy"],
                        "result": "UNCERTAIN",
                        "verdict": "ERROR",
                        "prediction": "UNCERTAIN",
                        "confidence": 0.0,
                        "real_probability": 0.0,
                        "fake_probability": 0.0,
                        "raw_logits": [0.0, 0.0],
                        "status": "error",
                        "quality_issue": "PREPROCESSING_ERROR",
                        "sharpness_score": sh_info["sharpness_score"],
                        "quality_message": str(prep_err),
                        "error": str(prep_err),
                    })

            if tensor_list:
                try:
                    batch_tensor = torch.stack(tensor_list, dim=0).to(self.device)
                    with torch.no_grad():
                        raw_outputs = self.model(batch_tensor)
                        batch_logits = raw_outputs.cpu().numpy()

                    for i, orig_idx in enumerate(valid_indices):
                        f_info = faces_data[orig_idx]
                        f_logits = batch_logits[i]
                        f_probs = self.logits_to_probabilities(f_logits)
                        f_real_prob = float(f_probs[0])
                        f_fake_prob = float(f_probs[1])
                        f_decision = self.classify_probabilities(f_real_prob, f_fake_prob)

                        faces_results.append({
                            "face_id": f_info["face_id"],
                            "box": f_info["box"],
                            "crop_box": f_info["crop_box"],
                            "crop_strategy": f_info["crop_strategy"],
                            "result": f_decision["result"],
                            "verdict": f_decision["result"],
                            "prediction": f_decision["result"],
                            "confidence": f_decision["confidence"],
                            "real_probability": f_decision["real_probability"],
                            "fake_probability": f_decision["fake_probability"],
                            "raw_logits": [round(float(f_logits[0]), 4), round(float(f_logits[1]), 4)],
                            "status": "success",
                            "quality_issue": None,
                            "sharpness_score": f_info["sharpness_info"]["sharpness_score"],
                            "quality_message": "Face sharpness is sufficient for reliable deepfake forensic analysis.",
                        })
                except Exception as batch_err:
                    # Robust fallback to sequential inference if batch execution fails (e.g. memory pressure)
                    for orig_idx in valid_indices:
                        f_info = faces_data[orig_idx]
                        try:
                            tensor_face = self.transform(f_info["pil_image"]).unsqueeze(0).to(self.device)
                            with torch.no_grad():
                                raw_output = self.model(tensor_face)
                                f_logits = raw_output.cpu().numpy()[0]
                                f_probs = self.logits_to_probabilities(f_logits)
                                f_real_prob = float(f_probs[0])
                                f_fake_prob = float(f_probs[1])
                            f_decision = self.classify_probabilities(f_real_prob, f_fake_prob)
                            faces_results.append({
                                "face_id": f_info["face_id"],
                                "box": f_info["box"],
                                "crop_box": f_info["crop_box"],
                                "crop_strategy": f_info["crop_strategy"],
                                "result": f_decision["result"],
                                "verdict": f_decision["result"],
                                "prediction": f_decision["result"],
                                "confidence": f_decision["confidence"],
                                "real_probability": f_decision["real_probability"],
                                "fake_probability": f_decision["fake_probability"],
                                "raw_logits": [round(float(f_logits[0]), 4), round(float(f_logits[1]), 4)],
                                "status": "success",
                                "quality_issue": None,
                                "sharpness_score": f_info["sharpness_info"]["sharpness_score"],
                                "quality_message": "Face sharpness is sufficient for reliable deepfake forensic analysis.",
                            })
                        except Exception as face_err:
                            faces_results.append({
                                "face_id": f_info["face_id"],
                                "box": f_info["box"],
                                "crop_box": f_info["crop_box"],
                                "crop_strategy": f_info["crop_strategy"],
                                "result": "UNCERTAIN",
                                "verdict": "ERROR",
                                "prediction": "UNCERTAIN",
                                "confidence": 0.0,
                                "real_probability": 0.0,
                                "fake_probability": 0.0,
                                "raw_logits": [0.0, 0.0],
                                "status": "error",
                                "quality_issue": "INFERENCE_ERROR",
                                "sharpness_score": f_info["sharpness_info"]["sharpness_score"],
                                "quality_message": str(face_err),
                                "error": str(face_err),
                            })

            faces_results.sort(key=lambda x: x["face_id"])

        # 3. Overall Verdict Aggregation:
        # - Any FAKE face -> FAKE DETECTED
        # - Otherwise, any UNCERTAIN face -> UNCERTAIN
        # - All REAL faces -> REAL
        # Quality-rejected faces (severe blur) are safely isolated as UNCERTAIN without distorting REAL/FAKE counts.
        fake_faces = [f for f in faces_results if f["result"] == "FAKE"]
        uncertain_faces = [f for f in faces_results if f["result"] == "UNCERTAIN"]
        real_faces = [f for f in faces_results if f["result"] == "REAL"]
        quality_rejected_faces = [f for f in faces_results if f.get("quality_issue") == "INSUFFICIENT_SHARPNESS"]

        if len(fake_faces) > 0:
            # Correction 1: Multi-Face Aggregation Safeguard
            # If the primary (largest) face is decisively REAL (real_probability >= 90.0%) and
            # all secondary FAKE detections are peripheral (touching border) or small (< 35% of primary face area):
            # Overall result is UNCERTAIN, not FAKE, with an explicit forensic explanation.
            primary_face = max(faces_results, key=lambda f: float(f["box"][2] * f["box"][3]))
            p1_area = float(primary_face["box"][2] * primary_face["box"][3])
            p1_is_decisive_real = (primary_face["result"] == "REAL" and primary_face["real_probability"] >= 90.0)

            all_secondary_anomalies = False
            if len(faces_results) > 1 and p1_is_decisive_real and primary_face["result"] != "FAKE":
                post_exif_w, post_exif_h = img_meta.get("post_exif_dimensions", (primary_pil.width, primary_pil.height))
                all_secondary_anomalies = True
                for f_fake in fake_faces:
                    f_area = float(f_fake["box"][2] * f_fake["box"][3])
                    x, y, w, h = f_fake["box"]
                    is_small = (f_area < 0.35 * p1_area)
                    is_peripheral = (x <= 15 or y <= 15 or (x + w) >= (post_exif_w - 15) or (y + h) >= (post_exif_h - 15))
                    if not (is_small or is_peripheral):
                        all_secondary_anomalies = False
                        break

            if all_secondary_anomalies:
                overall_verdict = "UNCERTAIN (SUSPICIOUS SECONDARY DETECTION)"
                overall_result = "UNCERTAIN"
                overall_confidence = primary_face["confidence"]
                overall_real_prob = primary_face["real_probability"]
                overall_fake_prob = max(f["fake_probability"] for f in fake_faces)
                quality_issue = None
                sharpness_score = primary_face.get("sharpness_score", 0.0)
                quality_message = (
                    f"Primary face (Face #{primary_face['face_id']}) verified as authentic photography ({primary_face['real_probability']:.1f}% Real), "
                    f"but a secondary peripheral detection (Face #{fake_faces[0]['face_id']}) exhibited suspicious features. "
                    f"Overall verdict held at UNCERTAIN for forensic safety."
                )
            else:
                overall_verdict = "FAKE DETECTED"
                overall_result = "FAKE"
                most_severe = max(fake_faces, key=lambda f: f["fake_probability"])
                overall_confidence = most_severe["confidence"]
                overall_real_prob = most_severe["real_probability"]
                overall_fake_prob = most_severe["fake_probability"]
                quality_issue = None
                sharpness_score = most_severe.get("sharpness_score", 0.0)
                quality_message = None
        elif len(quality_rejected_faces) == len(faces_results) and len(faces_results) > 0:
            # All detected faces had insufficient sharpness (severe blur)
            overall_verdict = "UNCERTAIN (INSUFFICIENT SHARPNESS)"
            overall_result = "UNCERTAIN"
            overall_confidence = 0.0
            overall_real_prob = 0.0
            overall_fake_prob = 0.0
            quality_issue = "INSUFFICIENT_SHARPNESS"
            sharpness_score = min((f.get("sharpness_score", 0.0) for f in quality_rejected_faces), default=0.0)
            quality_message = (
                "All detected faces have insufficient sharpness (severe blur detected). DeepFake detection requires a clear, in-focus human face."
                if len(faces_results) > 1 else
                "Face image has insufficient sharpness (severe blur detected). DeepFake detection requires a clear, in-focus human face."
            )
        elif len(uncertain_faces) > 0:
            overall_verdict = "UNCERTAIN"
            overall_result = "UNCERTAIN"
            model_unc_faces = [f for f in uncertain_faces if f.get("status") != "quality_rejected"]
            if len(model_unc_faces) > 0:
                most_unc = max(model_unc_faces, key=lambda f: f["confidence"])
                overall_confidence = most_unc["confidence"]
                overall_real_prob = most_unc["real_probability"]
                overall_fake_prob = most_unc["fake_probability"]
                quality_issue = None
                sharpness_score = most_unc.get("sharpness_score", 0.0)
                quality_message = None
            else:
                overall_confidence = 0.0
                overall_real_prob = 0.0
                overall_fake_prob = 0.0
                quality_issue = "INSUFFICIENT_SHARPNESS"
                sharpness_score = min((f.get("sharpness_score", 0.0) for f in quality_rejected_faces), default=0.0)
                quality_message = f"{len(quality_rejected_faces)} face(s) could not be verified due to severe blur. Overall verdict held at UNCERTAIN for forensic safety."
        else:
            overall_verdict = "REAL"
            overall_result = "REAL"
            if len(real_faces) == 1:
                overall_confidence = real_faces[0]["confidence"]
                overall_real_prob = real_faces[0]["real_probability"]
                overall_fake_prob = real_faces[0]["fake_probability"]
                sharpness_score = real_faces[0].get("sharpness_score", 0.0)
            elif len(real_faces) > 1:
                lowest_real = min(real_faces, key=lambda f: f["real_probability"])
                overall_confidence = lowest_real["confidence"]
                overall_real_prob = lowest_real["real_probability"]
                overall_fake_prob = lowest_real["fake_probability"]
                sharpness_score = lowest_real.get("sharpness_score", 0.0)
            else:
                overall_confidence = 0.0
                overall_real_prob = 0.0
                overall_fake_prob = 0.0
                sharpness_score = 0.0
            quality_issue = None
            quality_message = None

        latency_ms = round((time.time() - start_time) * 1000, 1)

        # Tensor telemetry (only if inference was executed)
        if len(valid_indices) > 0:
            primary_valid_idx = valid_indices[0]
            primary_tensor = self.transform(faces_data[primary_valid_idx]["pil_image"]).unsqueeze(0).to(self.device)
            tensor_min = float(primary_tensor.min().item())
            tensor_max = float(primary_tensor.max().item())
            tensor_mean = float(primary_tensor.mean().item())
            preprocessed_tensor_shape = list(primary_tensor.shape)
            tensor_stats = {"min": round(tensor_min, 4), "max": round(tensor_max, 4), "mean": round(tensor_mean, 4)}
        else:
            preprocessed_tensor_shape = None
            tensor_stats = None

        faces_detected_count = img_meta.get("faces_detected_count", img_meta.get("faces_count", 0))
        faces_evaluated_count = len(faces_results) if img_meta.get("face_detected", False) else 0
        omitted_faces_count = img_meta.get("omitted_faces_count", 0)
        omission_notice = img_meta.get("omission_notice", None)

        debug_info = {
            "detector_file": str(Path(__file__).resolve()),
            "model_path": str(self.model_path.resolve()),
            "is_custom_trained": self.is_custom_trained,
            "raw_dimensions": img_meta["raw_dimensions"],
            "raw_mode": img_meta["raw_mode"],
            "raw_format": img_meta["raw_format"],
            "exif_orientation": img_meta["exif_orientation"],
            "post_exif_dimensions": img_meta["post_exif_dimensions"],
            "detection_dimensions": img_meta.get("detection_dimensions", img_meta["post_exif_dimensions"]),
            "detection_scale": img_meta.get("detection_scale", 1.0),
            "face_detected": img_meta.get("face_detected", False),
            "faces_count": faces_evaluated_count,
            "faces_detected_count": faces_detected_count,
            "faces_evaluated": faces_evaluated_count,
            "omitted_faces_count": omitted_faces_count,
            "omission_notice": omission_notice,
            "primary_face_box": img_meta.get("primary_face_box"),
            "crop_strategy": img_meta.get("crop_strategy", "direct"),
            "crop_applied": img_meta["crop_applied"],
            "crop_box": img_meta["crop_box"],
            "preprocessed_tensor_shape": preprocessed_tensor_shape,
            "tensor_stats": tensor_stats,
            "raw_logits": faces_results[0]["raw_logits"] if faces_results else [0.0, 0.0],
            "real_probability_unscaled": round(overall_real_prob / 100.0, 6),
            "fake_probability_unscaled": round(overall_fake_prob / 100.0, 6),
            "overall_verdict": overall_verdict,
            "quality_issue": quality_issue,
            "sharpness_score": sharpness_score,
            "threshold_sharpness": SHARPNESS_THRESHOLD,
            "human_face_verifier": img_meta.get("human_face_verifier", "MediaPipe-FaceLandmarker"),
            "yunet_raw_candidates": img_meta.get("yunet_raw_candidates", faces_detected_count),
            "human_faces_verified": img_meta.get("human_faces_verified", faces_evaluated_count),
            "rejected_non_human_candidates": img_meta.get("rejected_non_human_candidates", 0),
            "verifier_error": img_meta.get("verifier_error", False),
        }

        reported_faces = faces_results if img_meta.get("face_detected", False) else []

        return {
            "result": overall_result,
            "overall_verdict": overall_verdict,
            "confidence": overall_confidence,
            "real_probability": overall_real_prob,
            "fake_probability": overall_fake_prob,
            "faces_count": faces_evaluated_count,
            "faces_detected_count": faces_detected_count,
            "faces_evaluated_count": faces_evaluated_count,
            "omitted_faces_count": omitted_faces_count,
            "omission_notice": omission_notice,
            "faces": reported_faces,
            "threshold_fake": FAKE_THRESHOLD,
            "threshold_real": REAL_THRESHOLD,
            "threshold_sharpness": SHARPNESS_THRESHOLD,
            "quality_issue": quality_issue,
            "sharpness_score": sharpness_score,
            "quality_message": quality_message,
            "latency_ms": latency_ms,
            "model": "EfficientNet-B0-Forensics",
            "is_custom_trained": self.is_custom_trained,
            "debug_info": debug_info
        }

    @staticmethod
    def logits_to_probabilities(logits):
        """Compute true T=1.0 softmax probabilities matching training CrossEntropyLoss."""
        import numpy as np
        arr = np.asarray(logits, dtype=np.float64)
        exp_logits = np.exp(arr - np.max(arr))
        return exp_logits / np.sum(exp_logits)

    @staticmethod
    def classify_probabilities(
        real_prob: float,
        fake_prob: float,
        fake_threshold: float = FAKE_THRESHOLD,
        real_threshold: float = REAL_THRESHOLD,
    ) -> Dict[str, Any]:
        """Classify probabilities into REAL, FAKE, or UNCERTAIN without hiding low confidence."""
        real_prob_pct = float(round(real_prob * 100.0, 2))
        fake_prob_pct = float(round(fake_prob * 100.0, 2))

        if fake_prob >= fake_threshold:
            result = "FAKE"
            confidence = float(round(fake_prob * 100.0, 2))
        elif fake_prob <= real_threshold:
            result = "REAL"
            confidence = float(round(real_prob * 100.0, 2))
        else:
            result = "UNCERTAIN"
            confidence = float(round(max(real_prob, fake_prob) * 100.0, 2))

        return {
            "result": result,
            "confidence": confidence,
            "real_probability": real_prob_pct,
            "fake_probability": fake_prob_pct,
        }


# Thread-safe singleton instance for fast API requests
_detector_instance = None
_detector_lock = threading.Lock()

def is_detector_loaded() -> bool:
    """
    Returns True if the singleton detector instance has completed initialization.
    """
    return _detector_instance is not None and _detector_instance.model is not None

def get_detector() -> DeepfakeDetector:
    """
    Returns the singleton DeepfakeDetector instance using thread-safe initialization.
    """
    global _detector_instance
    if _detector_instance is None:
        with _detector_lock:
            if _detector_instance is None:
                _detector_instance = DeepfakeDetector()
    return _detector_instance


def shutdown_detector_resources():
    """
    Gracefully releases MediaPipe Landmarker native handles and singleton references
    during server or Gunicorn worker shutdown.
    """
    global _human_verifier, _partial_face_verifier
    with _human_verifier_lock:
        if _human_verifier is not None and hasattr(_human_verifier, "close"):
            try:
                _human_verifier.close()
            except Exception:
                pass
        _human_verifier = None
    with _partial_face_verifier_lock:
        if _partial_face_verifier is not None and hasattr(_partial_face_verifier, "close"):
            try:
                _partial_face_verifier.close()
            except Exception:
                pass
        _partial_face_verifier = None
