"""
Production Gunicorn Configuration for DeepFake Detection Backend.
Designed for CPU-efficient container deployments (e.g., Render / Docker) with
fork-safe AI model warmup and graceful resource shutdown.
"""

import os

# Bind address & port
bind = f"{os.getenv('HOST', '0.0.0.0')}:{os.getenv('PORT', '5000')}"

# Worker & concurrency model:
# Default 1 worker x 2 gthreads respects 512 MB RAM containers (~400 MB per PyTorch/MediaPipe worker).
# Increase WEB_CONCURRENCY only with proportional RAM + managed REDIS_URL for shared rate limiting.
workers = int(os.getenv("WEB_CONCURRENCY", "1"))
worker_class = "gthread"
threads = int(os.getenv("GUNICORN_THREADS", "2"))

# Timeouts & keepalive
timeout = int(os.getenv("GUNICORN_TIMEOUT", "120"))
graceful_timeout = int(os.getenv("GUNICORN_GRACEFUL_TIMEOUT", "30"))
keepalive = int(os.getenv("GUNICORN_KEEPALIVE", "5"))

# Prevent memory leaks over long uptime while jittering worker recycles
max_requests = int(os.getenv("GUNICORN_MAX_REQUESTS", "1000"))
max_requests_jitter = int(os.getenv("GUNICORN_MAX_REQUESTS_JITTER", "100"))

# CRITICAL: Do NOT preload PyTorch / OpenCV / MediaPipe XNNPACK C++ thread pools before fork()
preload_app = False

# Container-friendly logging to stdout/stderr
accesslog = "-"
errorlog = "-"
loglevel = os.getenv("GUNICORN_LOG_LEVEL", "info")
forwarded_allow_ips = "*" if os.getenv("TRUST_PROXY", "0") == "1" else "127.0.0.1"


def post_fork(server, worker):
    """Warm up EfficientNet-B0, YuNet, and SHA-256 verification inside the forked worker."""
    try:
        from app import warmup_detector_async
        warmup_detector_async()
        server.log.info("Worker %s spawned; async AI detector warmup started.", worker.pid)
    except Exception as exc:
        server.log.error("Worker %s warmup failed: %s", worker.pid, exc)


def worker_exit(server, worker):
    """Gracefully close Redis connections and MediaPipe native handles on shutdown."""
    try:
        from app import shutdown_app_resources
        shutdown_app_resources()
        server.log.info("Worker %s exited; runtime resources released.", worker.pid)
    except Exception as exc:
        server.log.warning("Worker %s shutdown cleanup warning: %s", worker.pid, exc)
