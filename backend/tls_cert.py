"""
Local HTTPS / TLS Certificate Helper for DeepFake Detection Development Server.
Generates a Local Development Root CA and a SAN-enabled server certificate
(localhost, 127.0.0.1, ::1, and active LAN IPv4 addresses such as 192.168.x.x)
so local Flask runs over encrypted HTTPS rather than plaintext HTTP.
"""

import argparse
import ipaddress
import os
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def get_local_lan_ipv4s() -> list[str]:
    """Discovers active non-loopback IPv4 addresses bound to this host."""
    ips: set[str] = set()
    try:
        # Probe default outbound interface IP without transmitting packets
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addr = info[4][0]
            if addr and not addr.startswith("127.") and not addr.startswith("169.254."):
                ips.add(addr)
    except OSError:
        pass

    return sorted(ips)


def _restrict_key_permissions(key_path: Path) -> None:
    """Restricts private key file permissions where supported by the OS."""
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass


def _server_cert_covers_ips(cert_path: Path, expected_ips: list[str]) -> bool:
    """Checks whether existing server.crt is valid, unexpired (>7d remaining), and includes all current LAN IPs."""
    if not cert_path.is_file():
        return False
    try:
        from cryptography import x509

        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        now = datetime.now(timezone.utc)
        not_after = cert.not_valid_after_utc if hasattr(cert, "not_valid_after_utc") else cert.not_valid_after.replace(tzinfo=timezone.utc)
        if not_after < (now + timedelta(days=7)):
            return False

        san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        existing_ips = {str(ip) for ip in san_ext.get_values_for_type(x509.IPAddress)}
        existing_dns = set(san_ext.get_values_for_type(x509.DNSName))
        if "localhost" not in existing_dns or "127.0.0.1" not in existing_ips:
            return False
        for ip in expected_ips:
            if ip not in existing_ips:
                return False
        return True
    except Exception:
        return False


def ensure_local_tls_certs(cert_dir: Path) -> tuple[Path, Path, Path, list[str]]:
    """
    Ensures a valid Local Dev CA (`local_dev_ca.crt`) and SAN-enabled server certificate
    (`server.crt` / `server.key`) exist in `cert_dir`.
    Returns: (server_crt_path, server_key_path, ca_crt_path, lan_ips)
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    cert_dir = Path(cert_dir).resolve()
    cert_dir.mkdir(parents=True, exist_ok=True)

    ca_crt_path = cert_dir / "local_dev_ca.crt"
    ca_key_path = cert_dir / "local_dev_ca.key"
    srv_crt_path = cert_dir / "server.crt"
    srv_key_path = cert_dir / "server.key"

    lan_ips = get_local_lan_ipv4s()
    now = datetime.now(timezone.utc)

    # 1. Load or create Local Dev Root CA (so trusting CA once works across LAN IP updates)
    ca_valid = False
    if ca_crt_path.is_file() and ca_key_path.is_file():
        try:
            ca_cert = x509.load_pem_x509_certificate(ca_crt_path.read_bytes())
            ca_key = serialization.load_pem_private_key(ca_key_path.read_bytes(), password=None)
            ca_exp = ca_cert.not_valid_after_utc if hasattr(ca_cert, "not_valid_after_utc") else ca_cert.not_valid_after.replace(tzinfo=timezone.utc)
            if ca_exp > (now + timedelta(days=30)):
                ca_valid = True
        except Exception:
            ca_valid = False

    if not ca_valid:
        ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        ca_name = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, "DeepFake Detection FYP Local Dev CA"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "DeepFake Detection FYP"),
        ])
        ca_cert = (
            x509.CertificateBuilder()
            .subject_name(ca_name)
            .issuer_name(ca_name)
            .public_key(ca_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=730))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=True,
                    crl_sign=True,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256())
        )
        ca_key_path.write_bytes(
            ca_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        _restrict_key_permissions(ca_key_path)
        ca_crt_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
        ca_valid = False  # Force leaf regeneration with new CA

    # 2. Regenerate Server Leaf Cert if missing, expiring, CA rotated, or new LAN IP appeared
    if not ca_valid or not srv_key_path.is_file() or not _server_cert_covers_ips(srv_crt_path, lan_ips):
        srv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        san_entries: list[x509.GeneralName] = [
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
            x509.IPAddress(ipaddress.ip_address("::1")),
        ]
        for ip_str in lan_ips:
            try:
                san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
            except ValueError:
                pass

        srv_name = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "DeepFake Detection FYP Local Server"),
        ])
        ca_ski = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())
        srv_cert = (
            x509.CertificateBuilder()
            .subject_name(srv_name)
            .issuer_name(ca_cert.subject)
            .public_key(srv_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=True,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(srv_key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
            .sign(ca_key, hashes.SHA256())
        )
        srv_key_path.write_bytes(
            srv_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        _restrict_key_permissions(srv_key_path)
        srv_crt_path.write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))

    return srv_crt_path, srv_key_path, ca_crt_path, lan_ips


def is_ca_trusted_in_windows(ca_crt_path: Path) -> bool | None:
    """
    Read-only check whether the exact Local Dev CA certificate thumbprint
    is installed in Windows Current User Trusted Root store.
    Returns True/False on Windows, or None on non-Windows/unavailable check.
    """
    if sys.platform != "win32":
        return None
    ca_path = Path(ca_crt_path)
    if not ca_path.is_file():
        return False
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes

        ca_cert = x509.load_pem_x509_certificate(ca_path.read_bytes())
        thumbprint = ca_cert.fingerprint(hashes.SHA1()).hex()
        proc = subprocess.run(
            ["certutil", "-user", "-store", "Root", thumbprint],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Dev HTTPS TLS Certificate Utility")
    parser.add_argument(
        "--check-trust",
        action="store_true",
        help="Check whether Local Dev CA is trusted in Windows Current User Root store (exits 2 if untrusted).",
    )
    args = parser.parse_args()

    default_dir = Path(__file__).resolve().parent / "certs"
    s_crt, s_key, ca_crt, ips = ensure_local_tls_certs(default_dir)
    print(f"[TLS] CA Certificate    : {ca_crt}")
    print(f"[TLS] Server Certificate: {s_crt}")
    print(f"[TLS] LAN SAN IPs       : {ips}")
    if args.check_trust:
        trusted = is_ca_trusted_in_windows(ca_crt)
        print(f"[TLS] Windows Root Trust: {trusted}")
        sys.exit(2 if trusted is False else 0)
