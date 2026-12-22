"""
Hardened Flask API Application for Deepfake Detection System.
Provides REST API endpoints for image deepfake analysis, health status,
and authenticated diagnostics. Fully compatible with the Vanilla JS Frontend.
"""

import atexit
import hmac
import sys
import time
import uuid
import threading
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from functools import wraps
from flask import Flask, request, jsonify, send_from_directory, redirect
from flask_cors import CORS
from werkzeug.middleware.proxy_fix import ProxyFix

# Ensure stdout handles UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config
from detector import (
    get_detector,
    is_detector_loaded,
    shutdown_detector_resources,
    validate_image_magic_bytes,
)

DEBUG_UPLOADS_DIR = (config.BASE_DIR / "debug_uploads").resolve()
FRONTEND_DIR = (config.BASE_DIR.parent / "Frontend").resolve()

# Blocked sensitive extensions/segments on static routes (prevents model/source/secret downloads)
BLOCKED_STATIC_EXTENSIONS = {
    ".pth", ".onnx", ".task", ".py", ".pyc", ".env", ".example", ".csv", ".bat", ".sh", ".log",
    ".sqlite", ".db", ".yml", ".yaml", ".conf", ".crt", ".pem", ".key", ".p12", ".pfx",
}
BLOCKED_FILENAMES = {"procfile", "requirements.txt", "render.yaml", "dockerfile"}
BLOCKED_PATH_SEGMENTS = {"backend", "model", "certs", "df-dataset", "debug_uploads", "uploads", ".git", ".vscode", "audit_reports"}

# Initialize Flask application (serves Frontend static files directly)
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

# Conditional Reverse-Proxy Trust (ProxyFix activates ONLY when TRUST_PROXY=1)
_raw_wsgi_app = app.wsgi_app
_proxy_wsgi_app = ProxyFix(_raw_wsgi_app, x_for=1, x_proto=1, x_host=1, x_port=1)


def _conditional_proxy_wsgi(environ, start_response):
    if config.TRUST_PROXY:
        return _proxy_wsgi_app(environ, start_response)
    return _raw_wsgi_app(environ, start_response)


app.wsgi_app = _conditional_proxy_wsgi

# Strict CORS allowlist (no wildcard '*')
CORS(
    app,
    resources={
        r"/detect": {"origins": config.ALLOWED_ORIGINS, "methods": ["POST", "OPTIONS"]},
        r"/api/*": {"origins": config.ALLOWED_ORIGINS, "methods": ["GET", "POST", "OPTIONS"]},
        r"/health": {"origins": config.ALLOWED_ORIGINS, "methods": ["GET", "OPTIONS"]},
    },
)

# Thread-safe in-memory sliding-window rate limiter, optional shared Redis client & brute-force protection
_rate_limit_lock = threading.Lock()
_detect_requests: dict[str, deque] = defaultdict(deque)
_auth_failures: dict[str, deque] = defaultdict(deque)
_auth_lockouts: dict[str, float] = {}
_redis_client = None
_redis_init_attempted = False


def _get_redis_client():
    """
    Lazy-initializes a shared Redis client when config.REDIS_URL is configured.
    Returns None safely if Redis is unconfigured or unavailable (falling back to in-memory limiting).
    """
    global _redis_client, _redis_init_attempted
    if not config.REDIS_URL:
        return None
    if _redis_client is not None:
        return _redis_client
    if _redis_init_attempted:
        return None
    with _rate_limit_lock:
        if _redis_client is not None or _redis_init_attempted:
            return _redis_client
        _redis_init_attempted = True
        try:
            import redis
            client = redis.Redis.from_url(
                config.REDIS_URL,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
                decode_responses=True,
            )
            client.ping()
            _redis_client = client
        except Exception as redis_err:
            app.logger.warning(f"Redis unavailable ({redis_err}); falling back to in-memory rate limiting.")
            _redis_client = None
    return _redis_client


def enforce_production_config():
    """Validates production configuration at startup; raises RuntimeError in production if invalid."""
    report = config.validate_production_config()
    for w in report["warnings"]:
        app.logger.warning(f"[CONFIG_WARNING] {w}")
    if not report["valid"]:
        raise RuntimeError("Insecure production configuration: " + "; ".join(report["errors"]))
    return report


def _get_client_ip() -> str:
    """
    Extracts client IP safely. Only trusts X-Forwarded-For when config.TRUST_PROXY is enabled
    to prevent attackers from spoofing headers to bypass rate limits.
    """
    if config.TRUST_PROXY:
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if forwarded:
            return forwarded
    return request.remote_addr or "unknown"


def _check_rate_limit(client_ip: str) -> tuple[bool, int]:
    """
    Shared Redis rate limiter (when REDIS_URL is configured and reachable) with automatic
    safe fallback to thread-safe in-memory sliding-window limiter.
    Returns (allowed, retry_after_sec).
    """
    window = config.RATE_LIMIT_WINDOW_SEC
    limit = config.RATE_LIMIT_REQUESTS

    r_client = _get_redis_client()
    if r_client is not None:
        try:
            bucket = int(time.time() // window)
            key = f"df:rl:detect:{client_ip}:{bucket}"
            pipe = r_client.pipeline()
            pipe.incr(key)
            pipe.expire(key, window + 1)
            count, _ = pipe.execute()
            if int(count) > limit:
                retry_after = max(1, window - int(time.time() % window))
                return False, retry_after
            return True, 0
        except Exception as redis_err:
            app.logger.warning(f"Redis rate-limit fallback triggered: {redis_err}")

    now = time.monotonic()
    with _rate_limit_lock:
        q = _detect_requests[client_ip]
        while q and (now - q[0]) > window:
            q.popleft()
        if len(q) >= limit:
            retry_after = max(1, int(window - (now - q[0])) + 1)
            return False, retry_after
        q.append(now)
        return True, 0


def shutdown_app_resources():
    """Gracefully closes Redis connection pools and AI detector/verifier native handles."""
    global _redis_client, _redis_init_attempted
    with _rate_limit_lock:
        if _redis_client is not None and hasattr(_redis_client, "close"):
            try:
                _redis_client.close()
            except Exception:
                pass
        _redis_client = None
        _redis_init_attempted = False
    shutdown_detector_resources()


atexit.register(shutdown_app_resources)


def _reset_security_state_for_tests():
    """Resets in-memory rate-limit, lockout trackers, and cached Redis handle (used by automated tests)."""
    global _redis_client, _redis_init_attempted
    with _rate_limit_lock:
        _detect_requests.clear()
        _auth_failures.clear()
        _auth_lockouts.clear()
        _redis_client = None
        _redis_init_attempted = False


def _is_admin_authenticated() -> tuple[bool, int, str]:
    """
    Validates X-Admin-Token header using constant-time comparison with brute-force lockout.
    Returns (is_valid, http_status_code, error_message).
    """
    client_ip = _get_client_ip()
    now = time.monotonic()

    with _rate_limit_lock:
        lockout_until = _auth_lockouts.get(client_ip, 0.0)
        if now < lockout_until:
            return False, 429, "Too many failed authentication attempts. Please try again later."

    expected_token = config.ADMIN_API_TOKEN
    if not expected_token:
        return False, 403, "Administrative endpoint is disabled (ADMIN_API_TOKEN not configured)."

    provided_token = request.headers.get("X-Admin-Token", "")
    if provided_token and hmac.compare_digest(provided_token, expected_token):
        with _rate_limit_lock:
            _auth_failures.pop(client_ip, None)
            _auth_lockouts.pop(client_ip, None)
        return True, 200, ""

    # Record failed attempt for brute-force protection
    with _rate_limit_lock:
        q = _auth_failures[client_ip]
        while q and (now - q[0]) > config.AUTH_LOCKOUT_SEC:
            q.popleft()
        q.append(now)
        if len(q) >= config.AUTH_MAX_FAILURES:
            _auth_lockouts[client_ip] = now + config.AUTH_LOCKOUT_SEC
            return False, 429, "Too many failed authentication attempts. Account temporarily locked."

    return False, 401, "Unauthorized. Valid X-Admin-Token header required."


def require_admin_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        ok, status_code, err_msg = _is_admin_authenticated()
        if not ok:
            return jsonify({"error": err_msg}), status_code
        return fn(*args, **kwargs)
    return wrapper


@app.before_request
def security_request_guard():
    """
    Enforces:
    1. Path traversal & sensitive file blocking on all routes.
    2. Cross-origin CSRF protection on POST requests when Origin header is present.
    """
    raw_path = request.path or "/"
    lower_path = raw_path.lower()

    # Block path traversal and sensitive model/source/config file extensions
    if ".." in lower_path or "%2e" in lower_path or "\\" in raw_path:
        return jsonify({"error": "Forbidden path."}), 403

    parts = [p.lower() for p in raw_path.strip("/").split("/") if p]
    if any(seg in BLOCKED_PATH_SEGMENTS for seg in parts):
        return jsonify({"error": "Access denied."}), 403

    suffix = Path(lower_path).suffix
    fname = Path(lower_path).name
    if suffix in BLOCKED_STATIC_EXTENSIONS or fname.startswith(".env") or fname in BLOCKED_FILENAMES:
        return jsonify({"error": "Access denied."}), 403

    # Enforce HTTPS in production (exempt GET /health for internal container HTTP probes)
    if config.APP_ENV == "production" and config.FORCE_HTTPS and not request.is_secure:
        if raw_path == "/health" and request.method == "GET":
            pass
        elif request.method in ("GET", "HEAD"):
            return redirect(request.url.replace("http://", "https://", 1), code=301)
        else:
            return jsonify({"error": "HTTPS is required in production."}), 403

    # Cross-origin CSRF check for POST requests when browser sends Origin header
    if request.method == "POST":
        origin = request.headers.get("Origin", "").strip()
        if origin:
            same_origin = request.host_url.rstrip("/")
            if origin != same_origin and origin not in config.ALLOWED_ORIGINS:
                return jsonify({"error": "Cross-origin request blocked by security policy."}), 403


@app.after_request
def add_security_headers(response):
    """Attaches hardened HTTP security headers to every response."""
    allow_same_origin_frame = request.path == "/demo_animation.html"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN" if allow_same_origin_frame else "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    connect_origins = ["'self'", "https://api.emailjs.com"]
    for orig in config.ALLOWED_ORIGINS:
        if orig not in connect_origins:
            connect_origins.append(orig)
    connect_src = " ".join(connect_origins)
    frame_ancestors = "'self'" if allow_same_origin_frame else "'none'"

    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://unpkg.com https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: blob:; "
        "frame-src 'self'; "
        f"connect-src {connect_src}; "
        f"frame-ancestors {frame_ancestors}; "
        "base-uri 'self';"
    )
    if request.path.startswith("/detect") or request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    is_https = request.is_secure or (
        config.TRUST_PROXY and request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower() == "https"
    )
    if is_https:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


def warmup_detector_async():
    """
    Spawns a background daemon thread to load PyTorch & model weights
    concurrently without blocking the Flask server startup.
    """
    thread = threading.Thread(target=get_detector, name="ModelWarmupDaemon", daemon=True)
    thread.start()
    return thread


@app.route("/", methods=["GET"])
def index():
    """Root endpoint serving the Frontend UI (index.html)."""
    if (FRONTEND_DIR / "index.html").is_file():
        return send_from_directory(str(FRONTEND_DIR), "index.html")
    return jsonify({
        "status": "online",
        "service": "Deepfake Detection AI Engine",
        "endpoint": "POST /detect"
    }), 200


@app.route("/api/status", methods=["GET"])
def api_status():
    """Public JSON service status endpoint (non-sensitive summary only)."""
    return jsonify({
        "status": "online",
        "service": "Deepfake Detection AI Engine",
        "backbone": "EfficientNet-B0 Forensics",
        "model_loaded": is_detector_loaded(),
        "endpoint": "POST /detect"
    }), 200


@app.route("/health", methods=["GET"])
def health():
    """Minimal public health check endpoint (no internal path or dataset leakage)."""
    return jsonify({
        "status": "healthy",
        "model_loaded": is_detector_loaded(),
    }), 200


@app.route("/api/diagnostics", methods=["GET"])
@require_admin_auth
def admin_diagnostics():
    """Protected administrative diagnostics endpoint requiring valid X-Admin-Token."""
    loaded = is_detector_loaded()
    is_custom = False
    if loaded:
        d = get_detector()
        is_custom = d.is_custom_trained
    elif config.MODEL_PATH.exists():
        is_custom = True

    return jsonify({
        "status": "healthy",
        "app_env": config.APP_ENV,
        "device": str(config.DEVICE),
        "model_loaded": loaded,
        "is_custom_trained": is_custom,
        "verify_model_hashes": config.VERIFY_MODEL_HASHES,
        "save_debug_uploads": config.SAVE_DEBUG_UPLOADS,
        "trust_proxy": config.TRUST_PROXY,
        "rate_limit_backend": "redis" if _get_redis_client() is not None else "memory",
        "rate_limit": f"{config.RATE_LIMIT_REQUESTS}/{config.RATE_LIMIT_WINDOW_SEC}s",
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "production_config_valid": config.validate_production_config()["valid"],
    }), 200


@app.route("/detect", methods=["POST"])
def detect():
    """
    Main hardened detection endpoint consumed by Frontend (script.js).
    Accepts multipart/form-data with 'image' field.
    """
    client_ip = _get_client_ip()
    allowed, retry_after = _check_rate_limit(client_ip)
    if not allowed:
        resp = jsonify({"error": "Rate limit exceeded. Please slow down and try again shortly."})
        resp.headers["Retry-After"] = str(retry_after)
        return resp, 429

    try:
        if "image" not in request.files and "file" not in request.files:
            return jsonify({"error": "No image file provided. Please upload an image using the 'image' field."}), 400

        file = request.files.get("image") or request.files.get("file")

        if not file or not file.filename:
            return jsonify({"error": "No file selected. Please select a valid image."}), 400

        # Validate file extension
        ext = Path(file.filename).suffix.lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            return jsonify({
                "error": f"Unsupported file type '{ext}'. Allowed formats: {', '.join(sorted(config.ALLOWED_EXTENSIONS))}"
            }), 400

        # Read image content in memory
        image_bytes = file.read()
        if len(image_bytes) == 0:
            return jsonify({"error": "Uploaded file is empty."}), 400
        if len(image_bytes) > config.MAX_CONTENT_LENGTH:
            return jsonify({"error": f"File size exceeds maximum permitted limit ({config.MAX_UPLOAD_MB}MB)."}), 413

        # Validate real binary magic bytes (not just filename extension or MIME type)
        if not validate_image_magic_bytes(image_bytes):
            return jsonify({"error": "Invalid image content. File binary signature does not match an allowed image format."}), 400

        # Optional local debug upload saving (disabled by default; uses randomized UUID4 filename & path confinement)
        if config.SAVE_DEBUG_UPLOADS:
            try:
                DEBUG_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                safe_rand_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:12]}{ext}"
                target_path = (DEBUG_UPLOADS_DIR / safe_rand_name).resolve()
                if target_path.is_relative_to(DEBUG_UPLOADS_DIR):
                    with open(target_path, "wb") as f_out:
                        f_out.write(image_bytes)
            except Exception as save_err:
                app.logger.warning(f"Could not save debug upload: {save_err}")

        # Perform Deepfake Detection strictly in-memory (no temporary files left on disk)
        detector = get_detector()
        prediction = detector.predict(image_bytes)

        # Sanitize debug_info for public API responses (strip internal absolute server filesystem paths)
        raw_dbg = dict(prediction.get("debug_info", {}))
        public_dbg = {
            k: v for k, v in raw_dbg.items()
            if k not in ("detector_file", "model_path")
        }

        faces = prediction.get("faces", [])
        faces_count = prediction.get("faces_count", 0)
        overall_verdict = prediction.get("overall_verdict", prediction.get("result"))

        response_payload = {
            "result": prediction["result"],
            "overall_verdict": overall_verdict,
            "confidence": prediction["confidence"],
            "real_probability": prediction["real_probability"],
            "fake_probability": prediction["fake_probability"],
            "faces_count": faces_count,
            "faces_detected_count": prediction.get("faces_detected_count", faces_count),
            "faces_evaluated_count": prediction.get("faces_evaluated_count", len(faces)),
            "omitted_faces_count": prediction.get("omitted_faces_count", 0),
            "omission_notice": prediction.get("omission_notice"),
            "faces": faces,
            "threshold_fake": prediction.get("threshold_fake"),
            "threshold_real": prediction.get("threshold_real"),
            "threshold_sharpness": prediction.get("threshold_sharpness"),
            "quality_issue": prediction.get("quality_issue"),
            "sharpness_score": prediction.get("sharpness_score"),
            "quality_message": prediction.get("quality_message"),
            "latency_ms": prediction["latency_ms"],
            "model": prediction["model"],
            "is_custom_trained": prediction.get("is_custom_trained"),
            "debug_info": public_dbg,
        }
        if "message" in prediction:
            response_payload["message"] = prediction["message"]

        return jsonify(response_payload), 200

    except ValueError as val_err:
        return jsonify({"error": str(val_err)}), 400
    except Exception as err:
        app.logger.error(f"Detection error: {err}", exc_info=True)
        return jsonify({"error": "Internal server error during image analysis."}), 500


# Error Handlers (safe messages, zero stack trace exposure)
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": f"File size exceeds maximum permitted limit ({config.MAX_UPLOAD_MB}MB)"}), 413


@app.errorhandler(429)
def too_many_requests(error):
    return jsonify({"error": "Rate limit exceeded. Please try again later."}), 429


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error occurred"}), 500


# Validate production configuration at import time (fail-fast only in APP_ENV=production)
enforce_production_config()

if __name__ == "__main__":
    print(f"[*] Deepfake Detection Backend Server running on http://{config.SERVER_HOST}:{config.SERVER_PORT}")
    app.run(host=config.SERVER_HOST, port=config.SERVER_PORT, debug=config.DEBUG_MODE)
