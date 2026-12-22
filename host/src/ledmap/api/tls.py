"""Self-signed LAN HTTPS certificate generator and companion uvicorn TLS server.

iOS Safari requires HTTPS for navigator.mediaDevices.getUserMedia(). Running a
companion HTTPS listener on :8443 sharing the exact same FastAPI `app` lets any
iPhone scan the Studio QR code and stream its camera with zero app install.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import socket
import ssl
import subprocess
from pathlib import Path
from typing import Any

import uvicorn


def discover_local_ips() -> list[str]:
    ips: list[str] = []
    try:
        out = subprocess.check_output(["ifconfig"], text=True, timeout=2)
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("inet "):
                ip = line.split()[1]
                if not ip.startswith("127.") and not ip.startswith("169.254."):
                    if ip not in ips:
                        ips.append(ip)
    except Exception:
        pass
    if not ips:
        try:
            ip = socket.gethostbyname(socket.gethostname())
            if ip and not ip.startswith("127."):
                ips.append(ip)
        except Exception:
            pass
    return ips


def ensure_self_signed_cert(tls_dir: Path, ips: list[str] | None = None) -> tuple[Path, Path]:
    """Ensure a valid self-signed TLS cert/key covering all current LAN IPs + localhost."""
    tls_dir.mkdir(parents=True, exist_ok=True)
    cert_path = tls_dir / "studio-cert.pem"
    key_path = tls_dir / "studio-key.pem"
    meta_path = tls_dir / "san-meta.json"

    san_ips = sorted(set((ips if ips is not None else discover_local_ips()) + ["127.0.0.1"]))
    hostname = socket.gethostname()

    if cert_path.exists() and key_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("ips") == san_ips and meta.get("hostname") == hostname:
                return cert_path, key_path
        except Exception:
            pass

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("openssl binary not found on PATH")

    san_entries = ["DNS:localhost"]
    if hostname and hostname != "localhost":
        san_entries.append(f"DNS:{hostname}")
        if not hostname.endswith(".local"):
            san_entries.append(f"DNS:{hostname}.local")
    for ip in san_ips:
        san_entries.append(f"IP:{ip}")

    cfg_path = tls_dir / "openssl.cnf"
    cfg_path.write_text(
        "\n".join(
            [
                "[req]",
                "default_bits = 2048",
                "prompt = no",
                "default_md = sha256",
                "x509_extensions = v3_req",
                "distinguished_name = dn",
                "",
                "[dn]",
                "CN = LEDMap Studio LAN",
                "O = dotfun",
                "",
                "[v3_req]",
                "basicConstraints = CA:FALSE",
                "keyUsage = digitalSignature, keyEncipherment",
                "extendedKeyUsage = serverAuth",
                f"subjectAltName = {','.join(san_entries)}",
                "",
            ]
        )
    )

    base = [openssl, "req", "-x509", "-nodes", "-days", "825", "-out", str(cert_path), "-config", str(cfg_path)]
    # Keep the key when the LAN addresses change: the macOS launcher pins it.
    kept = key_path.exists() and subprocess.run(base + ["-key", str(key_path)], capture_output=True).returncode == 0
    if not kept:
        subprocess.run(
            base + ["-newkey", "rsa:2048", "-keyout", str(key_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    meta_path.write_text(json.dumps({"ips": san_ips, "hostname": hostname}, indent=2))
    return cert_path, key_path


def cert_sha256_hex(cert_path: Path) -> str | None:
    """Return lowercase SHA-256 hex digest of a PEM certificate's DER bytes, or None."""
    try:
        pem_text = cert_path.read_text(encoding="utf-8")
        der = ssl.PEM_cert_to_DER_cert(pem_text)
        return hashlib.sha256(der).hexdigest()
    except Exception:
        return None


class HttpsSidecar:
    """Runs an HTTPS uvicorn listener alongside the main HTTP Studio server."""

    def __init__(self, app: Any, tls_dir: Path, port: int = 8443, host: str | None = None) -> None:
        self.app = app
        self.tls_dir = tls_dir
        self.port = port
        self.host = host
        self.bind_host: str = ""
        self.cert_sha256: str | None = None
        self.server: uvicorn.Server | None = None
        self.task: asyncio.Task[None] | None = None
        self.active = False

    def resolved_host(self) -> str:
        if self.host is not None:
            raw = self.host
        else:
            raw = os.environ.get("LEDMAP_HTTPS_BIND_HOST") or os.environ.get("LEDMAP_BIND_HOST", "127.0.0.1")
        return raw.strip() or "127.0.0.1"

    async def start(self) -> bool:
        if os.environ.get("LEDMAP_DISABLE_HTTPS") == "1":
            self.active = False
            return False
        bind_host = self.resolved_host()
        self.bind_host = bind_host
        # Skip if port is already bound on the target interface
        probe_host = "127.0.0.1" if bind_host == "0.0.0.0" else ("::1" if bind_host == "::" else bind_host)
        family = socket.AF_INET6 if ":" in probe_host else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex((probe_host, self.port)) == 0:
                    self.cert_sha256 = cert_sha256_hex(self.tls_dir / "studio-cert.pem")
                    self.active = True
                    return True
        except OSError:
            pass
        try:
            cert_path, key_path = ensure_self_signed_cert(self.tls_dir)
            self.cert_sha256 = cert_sha256_hex(cert_path)
            config = uvicorn.Config(
                self.app,
                host=bind_host,
                port=self.port,
                ssl_certfile=str(cert_path),
                ssl_keyfile=str(key_path),
                lifespan="off",
                log_level="warning",
            )
            server = uvicorn.Server(config)
            server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            self.server = server
            self.task = asyncio.create_task(server.serve())
            self.active = True
            return True
        except Exception:
            self.active = False
            return False

    async def stop(self) -> None:
        if self.server:
            self.server.should_exit = True
        if self.task:
            try:
                await asyncio.wait_for(self.task, timeout=2.5)
            except Exception:
                self.task.cancel()
        self.active = False
