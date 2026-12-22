"""
Configuration module for Deepfake Detection Backend.
Provides path resolution, hardware acceleration selection,
and server settings for the deepfake detection service.
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent

# Dataset paths
DATASET_DIR = Path(os.getenv("DF_DATASET_DIR", BASE_DIR / "DF-DATASET" / "Cleaned"))

def get_dataset_subfolder(base_path: Path, target_names: list[str]) -> Path:
    if not base_path.exists():
        return base_path / target_names[0]
    for child in base_path.iterdir():
        if child.is_dir() and child.name.lower() in [n.lower() for n in target_names]:
            return child
    return base_path / target_names[0]

REAL_DIR = get_dataset_subfolder(DATASET_DIR, ["Real", "real", "REAL"])
FAKE_DIR = get_dataset_subfolder(DATASET_DIR, ["Fake", "fake", "FAKE"])

# Model paths
MODEL_DIR = BASE_DIR / "model"
PRIMARY_MODEL_PATH = MODEL_DIR / "experiments" / "efficientnet_b0_new_best.pth"
INFERENCE_MODEL_PATH = MODEL_DIR / "experiments" / "efficientnet_b0_new_best_inference.pth"
MODEL_PATH = Path(
    os.getenv(
        "DF_MODEL_PATH",
        PRIMARY_MODEL_PATH if PRIMARY_MODEL_PATH.exists() else INFERENCE_MODEL_PATH,
    )
)

# Server configuration (0.0.0.0 + PORT for Render compatibility)
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
SERVER_HOST = os.getenv("HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("PORT", 5000))
DEBUG_MODE = os.getenv("FLASK_DEBUG", "0") == "1"
ENABLE_LOCAL_HTTPS = os.getenv("ENABLE_LOCAL_HTTPS", "1" if APP_ENV != "production" else "0") == "1"
CERTS_DIR = BASE_DIR / "certs"

# Security, CORS, Rate Limiting, Proxy & Admin Auth Configuration
_DEFAULT_ORIGINS = (
    "https://127.0.0.1:5000,https://localhost:5000,"
    "http://127.0.0.1:5000,http://localhost:5000,http://127.0.0.1:5500,http://localhost:5500"
)
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", _DEFAULT_ORIGINS).split(",") if o.strip() and o.strip() != "*"
]
ADMIN_API_TOKEN = os.getenv("ADMIN_API_TOKEN", "")
SAVE_DEBUG_UPLOADS = os.getenv("SAVE_DEBUG_UPLOADS", "0") == "1"
TRUST_PROXY = os.getenv("TRUST_PROXY", "0") == "1"
FORCE_HTTPS = os.getenv("FORCE_HTTPS", "1" if APP_ENV == "production" else "0") == "1"
REDIS_URL = os.getenv("REDIS_URL", "").strip()
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60"))
AUTH_MAX_FAILURES = int(os.getenv("AUTH_MAX_FAILURES", "5"))
AUTH_LOCKOUT_SEC = int(os.getenv("AUTH_LOCKOUT_SEC", "300"))


def validate_production_config() -> dict:
    """
    Validates security-critical settings for production readiness.
    Returns {'env': str, 'valid': bool, 'errors': list[str], 'warnings': list[str]}.
    """
    errors = []
    warnings = []
    is_prod = (APP_ENV == "production")

    if is_prod:
        if DEBUG_MODE:
            errors.append("FLASK_DEBUG must be disabled (0) in production.")
        if SAVE_DEBUG_UPLOADS:
            errors.append("SAVE_DEBUG_UPLOADS must be disabled (0) in production.")
        if not VERIFY_MODEL_HASHES:
            errors.append("VERIFY_MODEL_HASHES must be enabled (1) in production.")
        if not MODEL_PATH.is_file():
            errors.append(f"Primary/inference model file not found at {MODEL_PATH.name}.")
        if not (MODEL_DIR / "face_detection_yunet_2023mar.onnx").is_file():
            errors.append("YuNet face detector asset (face_detection_yunet_2023mar.onnx) is missing.")
        if not (MODEL_DIR / "face_landmarker.task").is_file():
            errors.append("MediaPipe verifier asset (face_landmarker.task) is missing.")
        if not ALLOWED_ORIGINS:
            errors.append("ALLOWED_ORIGINS must define at least one explicit HTTPS origin in production.")
        elif any(not o.startswith("https://") or "localhost" in o or "127.0.0.1" in o for o in ALLOWED_ORIGINS):
            errors.append("ALLOWED_ORIGINS in production must use explicit https:// non-localhost origins.")
        if not ADMIN_API_TOKEN or len(ADMIN_API_TOKEN) < 24:
            errors.append("ADMIN_API_TOKEN must be configured with at least 24 characters in production.")
        if not REDIS_URL:
            warnings.append("REDIS_URL is not configured; rate limiting will use per-process memory fallback.")
        if not TRUST_PROXY:
            warnings.append("TRUST_PROXY is disabled; enable TRUST_PROXY=1 when deployed behind an HTTPS reverse proxy.")
        if not FORCE_HTTPS:
            warnings.append("FORCE_HTTPS is disabled in production.")

    return {
        "env": APP_ENV,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }

# Upload and image safety parameters
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "16"))
MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024  # 16 MB default max upload size
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "25000000"))  # 25 MP decompression bomb limit
MAX_IMAGE_DIMENSION = int(os.getenv("MAX_IMAGE_DIMENSION", "8192"))  # Max width or height in px

# Cryptographic Model Asset Integrity (SHA-256 verification before loading)
VERIFY_MODEL_HASHES = os.getenv("VERIFY_MODEL_HASHES", "1") == "1"
EXPECTED_MODEL_HASHES = {
    "efficientnet_b0_new_best.pth": "8eec7fd7c9f2fa9cfc016e0a550017118b859123df34caea99dc86c1abd4cb94",
    "efficientnet_b0_new_best_inference.pth": "e363828c90cada584ff91117162683c8b39644d37a82d9c97217d71d0d7a8e68",
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}

# Hardware Device Selection (Lazy-loaded to keep startup instantaneous)
_DEVICE = None

def get_device():
    global _DEVICE
    if _DEVICE is None:
        import torch
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE

def __getattr__(name: str):
    if name == "DEVICE":
        return get_device()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

# Image preprocessing standards
IMAGE_SIZE = (224, 224)
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

# Multi-face detection and capacity limits
MAX_FACES_DETECTED = 25   # Maximum faces YuNet localizes via top_k
MAX_FACES_EVALUATED = 20  # Maximum primary faces passed to deep neural network inference

# Ensure model directory exists
MODEL_DIR.mkdir(parents=True, exist_ok=True)
