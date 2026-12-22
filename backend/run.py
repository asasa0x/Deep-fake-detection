"""
Entrypoint script for Deepfake Detection Backend.
Starts the Flask server (with encrypted local HTTPS/TLS enabled by default)
for frontend communication and deepfake analysis.
"""

import argparse
import os
import socket
import ssl
import subprocess
import sys
from pathlib import Path

# Ensure stdout handles UTF-8 cleanly
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from werkzeug.serving import WSGIRequestHandler, ThreadedWSGIServer, load_ssl_context
from app import app, warmup_detector_async
from tls_cert import ensure_local_tls_certs, is_ca_trusted_in_windows


class AppRequestHandler(WSGIRequestHandler):
    """Dedicated HTTP/1.1 handler so keep-alive sockets work without mutating global defaults."""
    protocol_version = "HTTP/1.1"


class ThreadedAppWSGIServer(ThreadedWSGIServer):
    """
    Threaded WSGI server that accepts raw TCP sockets on the main loop
    and performs the TLS handshake inside each per-connection worker thread.
    Prevents stalled/preconnect browser sockets from freezing accept() for other requests,
    and enforces SO_EXCLUSIVEADDRUSE on Windows to reject duplicate port-5000 bindings.
    """

    allow_reuse_address = sys.platform != "win32"

    def __init__(self, host: str, port: int, wsgi_app, tls_context: ssl.SSLContext | None = None):
        self._tls_context = tls_context
        try:
            super().__init__(host, port, wsgi_app, handler=AppRequestHandler, ssl_context=None)
        except (OSError, SystemExit) as exc:
            print(
                f"\n[ERROR] Cannot bind {host}:{port} ({exc}). "
                "Another server window/process is already running on this port — close it first.",
                file=sys.stderr,
                flush=True,
            )
            raise
        # Expose tls_context AFTER listening socket creation so WSGIRequestHandler
        # sets wsgi.url_scheme = 'https' while accept() stays non-blocking on raw TCP.
        self.ssl_context = tls_context

    def server_bind(self):
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request_thread(self, request, client_address):
        tls_sock = request
        if self._tls_context is not None:
            try:
                request.settimeout(10.0)
                tls_sock = self._tls_context.wrap_socket(
                    request,
                    server_side=True,
                    do_handshake_on_connect=True,
                )
                tls_sock.settimeout(120.0)
            except (ssl.SSLError, OSError, TimeoutError, EOFError):
                self.shutdown_request(request)
                return
        super().process_request_thread(tls_sock, client_address)


def create_server(host: str, port: int, wsgi_app, ssl_context_paths: tuple[str, str] | None = None) -> ThreadedAppWSGIServer:
    """Builds the hardened local HTTP/HTTPS WSGI server with TLS 1.2+ minimum."""
    tls_ctx = None
    if ssl_context_paths is not None:
        tls_ctx = load_ssl_context(ssl_context_paths[0], ssl_context_paths[1])
        tls_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ThreadedAppWSGIServer(host, port, wsgi_app, tls_context=tls_ctx)


def start(force_http: bool = False):
    use_https = config.ENABLE_LOCAL_HTTPS and not force_http and config.APP_ENV != "production"
    ssl_paths = None
    lan_ips: list[str] = []
    ca_crt = None

    if use_https:
        try:
            srv_crt, srv_key, ca_crt, lan_ips = ensure_local_tls_certs(config.CERTS_DIR)
            ssl_paths = (str(srv_crt), str(srv_key))
        except Exception as tls_err:
            print(f"[!] Warning: Could not initialize local HTTPS certs ({tls_err}); falling back to HTTP.", flush=True)
            use_https = False

    trusted = is_ca_trusted_in_windows(ca_crt) if (use_https and ca_crt) else None
    if (
        use_https
        and trusted is False
        and sys.platform == "win32"
        and sys.stdin.isatty()
        and sys.stdout.isatty()
        and os.environ.get("DF_SKIP_TRUST_PROMPT", "0") != "1"
    ):
        print("[TLS] First-time HTTPS setup: trusting Local Dev CA in Windows...", flush=True)
        print("[TLS] Click YES on the Windows security popup to trust local/LAN HTTPS.", flush=True)
        try:
            subprocess.run(["certutil", "-user", "-addstore", "Root", str(ca_crt)], check=False)
            trusted = is_ca_trusted_in_windows(ca_crt)
        except OSError:
            pass

    scheme = "https" if use_https else "http"
    print("=" * 65, flush=True)
    print("[*] Deepfake Detection AI Backend Server", flush=True)
    print(f"    - Local URL         : {scheme}://127.0.0.1:{config.SERVER_PORT}", flush=True)
    print(f"    - Localhost URL     : {scheme}://localhost:{config.SERVER_PORT}", flush=True)
    for ip in lan_ips:
        print(f"    - LAN HTTPS URL     : {scheme}://{ip}:{config.SERVER_PORT}", flush=True)
    status = "Custom Trained Weights" if config.MODEL_PATH.exists() else "Pretrained Backbone"
    print(f"    - Model State       : {status}", flush=True)
    if use_https:
        print("    - TLS Mode          : HTTPS Enabled (Non-blocking Threaded SAN TLS)", flush=True)
        if trusted is True:
            print("    - Browser Trust     : Trusted (Local Dev CA installed)", flush=True)
        elif trusted is False:
            print("    [!] ACTION REQUIRED : Local Dev CA is NOT trusted by Windows yet.", flush=True)
            print("    - Fix Chrome Warning: Run backend\\trust_local_ca.bat (click YES once)", flush=True)
        else:
            print("    - Remove Chrome Warn: Run backend\\trust_local_ca.bat once", flush=True)
    print("    - Status            : Server online (background model warmup active)", flush=True)
    print("=" * 65, flush=True)

    try:
        server = create_server(config.SERVER_HOST, config.SERVER_PORT, app, ssl_context_paths=ssl_paths)
    except (OSError, SystemExit):
        sys.exit(1)

    # Warm up model asynchronously AFTER binding port cleanly
    warmup_detector_async()
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepFake Detection Backend Server")
    parser.add_argument("--http", action="store_true", help="Disable local TLS and run over plain HTTP")
    args = parser.parse_args()
    start(force_http=args.http)
