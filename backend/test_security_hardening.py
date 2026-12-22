"""
Automated Security Hardening Test Suite for DeepFake Detection FYP.
Verifies authentication, brute-force lockout, upload validation, decompression-bomb
& dimension limits, rate limiting, CORS/CSRF, HTTP security headers, path traversal,
model download protection, SHA-256 integrity, safe deserialization, and XSS sanitization.
"""

import io
import os
import sys
import tempfile
from pathlib import Path
from PIL import Image
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import app as app_mod
import detector as det_mod


@pytest.fixture(autouse=True)
def reset_security_state():
    app_mod._reset_security_state_for_tests()
    yield
    app_mod._reset_security_state_for_tests()


@pytest.fixture
def client():
    app_mod.app.config["TESTING"] = True
    with app_mod.app.test_client() as c:
        yield c


def _make_valid_png_bytes(width=64, height=64):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 130, 140)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# A. Authentication, Authorization & Brute-Force Protection
# ---------------------------------------------------------------------------

def test_admin_diagnostics_disabled_without_token(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_API_TOKEN", "")
    resp = client.get("/api/diagnostics")
    assert resp.status_code == 403


def test_admin_diagnostics_rejects_invalid_token_and_locks_out(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_API_TOKEN", "super-secret-test-token-12345")
    monkeypatch.setattr(config, "AUTH_MAX_FAILURES", 3)
    for _ in range(2):
        r = client.get("/api/diagnostics", headers={"X-Admin-Token": "wrong-token"})
        assert r.status_code == 401
    # 3rd failure triggers brute-force lockout (429)
    r3 = client.get("/api/diagnostics", headers={"X-Admin-Token": "wrong-token"})
    assert r3.status_code == 429
    # Even valid token is locked out while window is active
    r4 = client.get("/api/diagnostics", headers={"X-Admin-Token": "super-secret-test-token-12345"})
    assert r4.status_code == 429


def test_admin_diagnostics_accepts_valid_token(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_API_TOKEN", "super-secret-test-token-12345")
    resp = client.get("/api/diagnostics", headers={"X-Admin-Token": "super-secret-test-token-12345"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert "verify_model_hashes" in data


# ---------------------------------------------------------------------------
# B. File Upload Protection
# ---------------------------------------------------------------------------

def test_upload_rejects_spoofed_magic_bytes(client):
    payload = b"<html><script>alert('xss')</script></html>"
    resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(payload), "evil.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "binary signature" in resp.get_json()["error"].lower()


def test_upload_rejects_disallowed_extension(client):
    resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(b"<svg onload=alert(1)>"), "payload.svg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_upload_rejects_empty_file(client):
    resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(b""), "empty.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_upload_rejects_oversized_dimensions(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_DIMENSION", 100)
    big_png = _make_valid_png_bytes(150, 150)
    resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(big_png), "too_wide.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "exceed maximum allowed" in resp.get_json()["error"].lower()


def test_upload_does_not_persist_debug_files_by_default(client, monkeypatch):
    monkeypatch.setattr(config, "SAVE_DEBUG_UPLOADS", False)
    before = set(os.listdir(app_mod.DEBUG_UPLOADS_DIR)) if app_mod.DEBUG_UPLOADS_DIR.exists() else set()
    png_bytes = _make_valid_png_bytes(64, 64)
    resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(png_bytes), "in_memory_only.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    after = set(os.listdir(app_mod.DEBUG_UPLOADS_DIR)) if app_mod.DEBUG_UPLOADS_DIR.exists() else set()
    assert before == after


# ---------------------------------------------------------------------------
# C. API Security: Headers, CORS, CSRF, Rate Limiting, Safe Errors
# ---------------------------------------------------------------------------

def test_security_headers_present(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "frame-ancestors 'none'" in resp.headers.get("Content-Security-Policy", "")
    assert "Permissions-Policy" in resp.headers
    # Public /health must not leak internal dataset_exists
    assert "dataset_exists" not in resp.get_json()

    # Main page stays locked with XFO=DENY, while embedded live demo allows SAMEORIGIN only
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.headers.get("X-Frame-Options") == "DENY"
    assert "frame-src 'self'" in root_resp.headers.get("Content-Security-Policy", "")
    demo_resp = client.get("/demo_animation.html")
    assert demo_resp.status_code == 200
    assert demo_resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert "frame-ancestors 'self'" in demo_resp.headers.get("Content-Security-Policy", "")


def test_csrf_blocks_untrusted_cross_origin_post(client):
    png_bytes = _make_valid_png_bytes(64, 64)
    resp = client.post(
        "/detect",
        headers={"Origin": "https://malicious-attacker.example"},
        data={"image": (io.BytesIO(png_bytes), "test.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 403
    assert resp.headers.get("Access-Control-Allow-Origin") != "*"


def test_rate_limiting_enforced_on_detect(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_REQUESTS", 3)
    monkeypatch.setattr(config, "RATE_LIMIT_WINDOW_SEC", 60)
    png_bytes = _make_valid_png_bytes(64, 64)
    for _ in range(3):
        r = client.post(
            "/detect",
            data={"image": (io.BytesIO(png_bytes), "rl.png")},
            content_type="multipart/form-data",
        )
        assert r.status_code == 200
    r4 = client.post(
        "/detect",
        data={"image": (io.BytesIO(png_bytes), "rl.png")},
        content_type="multipart/form-data",
    )
    assert r4.status_code == 429
    assert "Retry-After" in r4.headers


def test_public_detect_strips_internal_filesystem_paths(client):
    png_bytes = _make_valid_png_bytes(64, 64)
    resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(png_bytes), "path_check.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    dbg = resp.get_json().get("debug_info", {})
    assert "detector_file" not in dbg
    assert "model_path" not in dbg
    assert resp.headers.get("Cache-Control", "").startswith("no-store")


def test_internal_500_does_not_leak_exception_text(client, monkeypatch):
    def boom(_):
        raise RuntimeError("SENSITIVE_INTERNAL_SECRET_TRACE_XYZ")

    class FakeDet:
        predict = staticmethod(boom)

    monkeypatch.setattr(app_mod, "get_detector", lambda: FakeDet())
    png_bytes = _make_valid_png_bytes(64, 64)
    resp = client.post(
        "/detect",
        data={"image": (io.BytesIO(png_bytes), "err.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 500
    body = resp.get_json()["error"]
    assert "SENSITIVE_INTERNAL_SECRET_TRACE_XYZ" not in body


# ---------------------------------------------------------------------------
# D & E. Model Integrity, Safe Deserialization, Path Traversal & Model Blocking
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_path", [
    "/../backend/app.py",
    "/%2e%2e/backend/config.py",
    "/backend/model/experiments/efficientnet_b0_new_best.pth",
    "/backend/model/experiments/efficientnet_b0_new_best_inference.pth",
    "/face_detection_yunet_2023mar.onnx",
    "/face_landmarker.task",
    "/.env",
    "/.env.example",
    "/Procfile",
    "/gunicorn.conf.py",
    "/backend/config.py",
    "/backend/certs/server.key",
    "/certs/local_dev_ca.key",
    "/server.crt",
    "/local_dev_ca.pem",
])
def test_blocks_path_traversal_and_sensitive_files(client, bad_path):
    resp = client.get(bad_path)
    assert resp.status_code == 403


def test_model_sha256_integrity_passes_and_detects_tampering():
    assert det_mod.verify_model_sha256(config.PRIMARY_MODEL_PATH) is True
    assert det_mod.verify_model_sha256(config.INFERENCE_MODEL_PATH) is True
    assert det_mod.verify_model_sha256(det_mod.YUNET_MODEL_PATH) is True
    assert det_mod.verify_model_sha256(det_mod.MEDIAPIPE_LANDMARKER_PATH) is True

    # Simulate tampered checkpoint named efficientnet_b0_new_best.pth or inference checkpoint
    with tempfile.TemporaryDirectory() as td:
        for fname in ("efficientnet_b0_new_best.pth", "efficientnet_b0_new_best_inference.pth"):
            fake_ckpt = Path(td) / fname
            fake_ckpt.write_bytes(b"tampered weights payload")
            with pytest.raises(det_mod.ModelIntegrityError, match="integrity check FAILED"):
                det_mod.verify_model_sha256(fake_ckpt)

        # Ensure DeepfakeDetector.__init__ fails closed on tampered checkpoint (does NOT silently load random weights)
        tampered = Path(td) / "efficientnet_b0_new_best_inference.pth"
        with pytest.raises(det_mod.ModelIntegrityError, match="integrity check FAILED"):
            det_mod.DeepfakeDetector(model_path=tampered)


def test_torch_load_uses_weights_only_true():
    src = Path(det_mod.__file__).read_text(encoding="utf-8")
    assert "torch.load(self.model_path, map_location=self.device, weights_only=True)" in src


def test_frontend_xss_sanitizer_present():
    js_path = Path(config.BASE_DIR).parent / "Frontend" / "script.js"
    src = js_path.read_text(encoding="utf-8")
    assert "function escapeHtml(" in src
    assert "escapeHtml(face.face_id)" in src
    assert "escapeHtml(err &&" in src


# ---------------------------------------------------------------------------
# F. Production Config Validation, Shared Redis Rate Limiter & Proxy/HTTPS
# ---------------------------------------------------------------------------

def test_production_config_validation_rejects_insecure_settings(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "DEBUG_MODE", True)
    monkeypatch.setattr(config, "SAVE_DEBUG_UPLOADS", True)
    monkeypatch.setattr(config, "VERIFY_MODEL_HASHES", False)
    monkeypatch.setattr(config, "ALLOWED_ORIGINS", ["http://localhost:5000"])
    monkeypatch.setattr(config, "ADMIN_API_TOKEN", "short")

    report = config.validate_production_config()
    assert report["valid"] is False
    assert len(report["errors"]) == 5
    with pytest.raises(RuntimeError, match="Insecure production configuration"):
        app_mod.enforce_production_config()


def test_production_config_validation_passes_hardened_settings(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "DEBUG_MODE", False)
    monkeypatch.setattr(config, "SAVE_DEBUG_UPLOADS", False)
    monkeypatch.setattr(config, "VERIFY_MODEL_HASHES", True)
    monkeypatch.setattr(config, "ALLOWED_ORIGINS", ["https://deepfake.example.com"])
    monkeypatch.setattr(config, "ADMIN_API_TOKEN", "A" * 32)
    monkeypatch.setattr(config, "REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setattr(config, "TRUST_PROXY", True)
    monkeypatch.setattr(config, "FORCE_HTTPS", True)

    report = config.validate_production_config()
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["warnings"] == []


def test_shared_redis_rate_limiting_and_safe_fallback(client, monkeypatch):
    import fakeredis
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(config, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(config, "RATE_LIMIT_WINDOW_SEC", 60)
    monkeypatch.setattr(app_mod, "_get_redis_client", lambda: fake_r)

    png_bytes = _make_valid_png_bytes(64, 64)
    assert client.post("/detect", data={"image": (io.BytesIO(png_bytes), "a.png")}, content_type="multipart/form-data").status_code == 200
    assert client.post("/detect", data={"image": (io.BytesIO(png_bytes), "b.png")}, content_type="multipart/form-data").status_code == 200
    r3 = client.post("/detect", data={"image": (io.BytesIO(png_bytes), "c.png")}, content_type="multipart/form-data")
    assert r3.status_code == 429

    # Simulate Redis failure -> safe fallback to in-memory limiter (must not crash 500)
    class BrokenRedis:
        def pipeline(self):
            raise ConnectionError("Redis connection lost")

    monkeypatch.setattr(app_mod, "_get_redis_client", lambda: BrokenRedis())
    r_fb = client.post("/detect", data={"image": (io.BytesIO(png_bytes), "fb.png")}, content_type="multipart/form-data")
    assert r_fb.status_code == 200


def test_spoofed_x_forwarded_for_ignored_when_trust_proxy_disabled(client, monkeypatch):
    monkeypatch.setattr(config, "TRUST_PROXY", False)
    monkeypatch.setattr(config, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(config, "RATE_LIMIT_WINDOW_SEC", 60)
    png_bytes = _make_valid_png_bytes(64, 64)

    # Attacker rotates X-Forwarded-For on every request — must STILL hit rate limit
    assert client.post("/detect", headers={"X-Forwarded-For": "1.1.1.1"}, data={"image": (io.BytesIO(png_bytes), "1.png")}, content_type="multipart/form-data").status_code == 200
    assert client.post("/detect", headers={"X-Forwarded-For": "2.2.2.2"}, data={"image": (io.BytesIO(png_bytes), "2.png")}, content_type="multipart/form-data").status_code == 200
    r3 = client.post("/detect", headers={"X-Forwarded-For": "3.3.3.3"}, data={"image": (io.BytesIO(png_bytes), "3.png")}, content_type="multipart/form-data")
    assert r3.status_code == 429


def test_hsts_header_emitted_behind_trusted_https_proxy(client, monkeypatch):
    monkeypatch.setattr(config, "TRUST_PROXY", True)
    resp = client.get("/health", headers={"X-Forwarded-Proto": "https"})
    assert resp.status_code == 200
    assert "max-age=31536000" in resp.headers.get("Strict-Transport-Security", "")


def test_production_https_enforcement_and_health_exemption(client, monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "FORCE_HTTPS", True)
    monkeypatch.setattr(config, "TRUST_PROXY", True)

    # Internal HTTP /health probe remains accessible (200)
    r_health = client.get("/health", headers={"X-Forwarded-Proto": "http"})
    assert r_health.status_code == 200

    # Plain HTTP GET / redirects 301 to https://
    r_get = client.get("/", headers={"X-Forwarded-Proto": "http"})
    assert r_get.status_code == 301
    assert r_get.headers.get("Location", "").startswith("https://")

    # Plain HTTP POST /detect rejected with 403
    png_bytes = _make_valid_png_bytes(64, 64)
    r_post = client.post(
        "/detect",
        headers={"X-Forwarded-Proto": "http"},
        data={"image": (io.BytesIO(png_bytes), "http_block.png")},
        content_type="multipart/form-data",
    )
    assert r_post.status_code == 403

    # Trusted HTTPS request succeeds cleanly
    r_https = client.post(
        "/detect",
        headers={"X-Forwarded-Proto": "https"},
        data={"image": (io.BytesIO(png_bytes), "https_ok.png")},
        content_type="multipart/form-data",
    )
    assert r_https.status_code == 200


def test_gunicorn_config_and_wsgi_lifecycle():
    import runpy
    from wsgiref.validate import validator

    gconf_path = Path(config.BASE_DIR) / "gunicorn.conf.py"
    ns = runpy.run_path(str(gconf_path))
    assert ns["workers"] >= 1
    assert ns["worker_class"] == "gthread"
    assert ns["threads"] >= 1
    assert ns["preload_app"] is False
    assert ns["timeout"] >= 60
    assert ns["graceful_timeout"] >= 15
    assert callable(ns["post_fork"])
    assert callable(ns["worker_exit"])

    # Verify WSGI app interface strictly complies with PEP 3333 via wsgiref.validate
    validated_wsgi = validator(app_mod.app.wsgi_app)
    from werkzeug.test import Client
    wsgi_client = Client(validated_wsgi)
    resp = wsgi_client.get("/health")
    try:
        assert resp.status_code == 200
        _ = resp.get_data()
    finally:
        resp.close()

    # Verify graceful shutdown cleans up safely without raising
    app_mod.shutdown_app_resources()


def test_local_tls_cert_generation_and_san_coverage():
    import types
    from unittest.mock import patch
    from cryptography import x509
    import tls_cert

    with tempfile.TemporaryDirectory() as td:
        srv_crt, srv_key, ca_crt, lan_ips = tls_cert.ensure_local_tls_certs(Path(td))
        assert srv_crt.is_file()
        assert srv_key.is_file()
        assert ca_crt.is_file()

        cert = x509.load_pem_x509_certificate(srv_crt.read_bytes())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        dns_names = set(san.get_values_for_type(x509.DNSName))
        ip_strs = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
        assert "localhost" in dns_names
        assert "127.0.0.1" in ip_strs
        for ip in lan_ips:
            assert ip in ip_strs

        # Verify trust-check helper handles trusted, untrusted, and missing certs safely
        with patch.object(tls_cert.sys, "platform", "win32"):
            with patch.object(tls_cert.subprocess, "run") as mock_run:
                mock_run.return_value = types.SimpleNamespace(returncode=0)
                assert tls_cert.is_ca_trusted_in_windows(ca_crt) is True
                mock_run.return_value = types.SimpleNamespace(returncode=2)
                assert tls_cert.is_ca_trusted_in_windows(ca_crt) is False
            assert tls_cert.is_ca_trusted_in_windows(Path(td) / "missing.crt") is False


def test_threaded_tls_server_ignores_stalled_sockets_and_serves_https():
    import json
    import socket
    import ssl
    import threading
    import urllib.request
    import run as run_mod
    import tls_cert

    with tempfile.TemporaryDirectory() as td:
        srv_crt, srv_key, ca_crt, _ = tls_cert.ensure_local_tls_certs(Path(td))
        server = run_mod.create_server("127.0.0.1", 0, app_mod.app, ssl_context_paths=(str(srv_crt), str(srv_key)))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        stalled_sockets = []
        try:
            # Open 3 raw TCP sockets without sending ClientHello (reproduces Chrome preconnect stall)
            for _ in range(3):
                stalled_sockets.append(socket.create_connection(("127.0.0.1", port), timeout=2.0))

            # Genuine HTTPS request must still succeed quickly without timing out behind stalled sockets
            ctx = ssl.create_default_context(cafile=str(ca_crt))
            with urllib.request.urlopen(f"https://127.0.0.1:{port}/health", context=ctx, timeout=4.0) as resp:
                assert resp.status == 200
                assert "max-age=31536000" in resp.headers.get("Strict-Transport-Security", "")
                body = json.loads(resp.read().decode("utf-8"))
                assert body["status"] == "healthy"

            # Verify duplicate bind to the same port fails cleanly on Windows SO_EXCLUSIVEADDRUSE
            if sys.platform == "win32":
                with pytest.raises((OSError, SystemExit)):
                    run_mod.create_server("127.0.0.1", port, app_mod.app, ssl_context_paths=(str(srv_crt), str(srv_key)))
        finally:
            for s in stalled_sockets:
                try:
                    s.close()
                except OSError:
                    pass
            server.shutdown()
            server.server_close()

