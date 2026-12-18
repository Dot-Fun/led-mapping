"""Unlimited Camera Fleet Manager: macOS local bridge + Wi-Fi mDNS + UDP :8089 beacon + USB ADB."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np
from zeroconf import ServiceBrowser, ServiceListener, Zeroconf

from ledmap.models import CameraIntrinsics, CameraNode

_FQDN_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$",
    re.ASCII,
)
_LOOPBACK_BIND_HOSTS = frozenset({"", "127.0.0.1", "::1", "localhost"})


def configured_public_origin() -> str | None:
    """Return the validated HTTPS public origin from `LEDMAP_PUBLIC_ORIGIN`, or None."""
    raw = os.environ.get("LEDMAP_PUBLIC_ORIGIN", "").strip()
    if not raw or not raw.isascii() or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw):
        return None
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme.lower() != "https"
        or "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.netloc.endswith(":")
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or (port is not None and not (1 <= port <= 65535))
    ):
        return None
    host = (parsed.hostname or "").lower()
    if not host or host == "localhost" or host.endswith(".localhost"):
        return None
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        if len(host) > 253 or not _FQDN_RE.fullmatch(host):
            return None
        host_fmt = host
    else:
        if addr.is_loopback or addr.is_unspecified:
            return None
        host_fmt = f"[{addr.compressed}]" if addr.version == 6 else addr.compressed
    return f"https://{host_fmt}" if port in (None, 443) else f"https://{host_fmt}:{port}"


def _detect_lan_ipv4() -> str:
    """Detect best local LAN IPv4 cross-platform (UDP route probe -> ip / ifconfig / hostname)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("1.1.1.1", 80))
            route_ip = s.getsockname()[0]
            if route_ip and not route_ip.startswith(("127.", "169.254.", "100.")):
                return route_ip
        finally:
            s.close()
    except Exception:
        pass
    raw_ips: list[str] = []
    try:
        raw_ips.extend(str(i[4][0]) for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except Exception:
        pass
    for cmd_name, args in (("ip", ["-4", "-o", "addr", "show"]), ("ifconfig", [])):
        binary = shutil.which(cmd_name)
        if not binary:
            continue
        try:
            for ln in subprocess.check_output([binary, *args], text=True, timeout=2.0).splitlines():
                parts = ln.split()
                if "inet" in parts and parts.index("inet") + 1 < len(parts):
                    raw_ips.append(parts[parts.index("inet") + 1])
        except Exception:
            pass
    ips: list[str] = []
    for candidate in raw_ips:
        try:
            addr = ipaddress.IPv4Address(candidate.removeprefix("addr:").split("/", 1)[0])
        except ValueError:
            continue
        if not (addr.is_loopback or addr.is_link_local or addr.is_unspecified) and str(addr) not in ips:
            ips.append(str(addr))
    return next((i for i in ips if ipaddress.IPv4Address(i).is_private), None) or (ips[0] if ips else "127.0.0.1")


class _AndroidCamListener(ServiceListener):
    def __init__(self, on_found: Any) -> None:
        self._on_found = on_found

    def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        self._handle(zc, type_, name)

    def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        self._handle(zc, type_, name)

    def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        pass

    def _handle(self, zc: Zeroconf, type_: str, name: str) -> None:
        info = zc.get_service_info(type_, name, timeout=1500)
        if not info:
            return
        addrs = info.parsed_addresses()
        if not addrs:
            return
        self._on_found(addrs[0], info.port)


class _UdpBeaconProtocol(asyncio.DatagramProtocol):
    def __init__(self, on_beacon: Any) -> None:
        self._on_beacon = on_beacon

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            payload = json.loads(data.decode("utf-8"))
            msg_type = payload.get("type")
            if msg_type in ("ledcam_beacon", "ledcam_macos_host"):
                # Prefer the actual UDP packet source IP over payload["ip"]: phones with
                # VPN/cellular active can advertise an unreachable 10.x/100.x address in JSON.
                ip = addr[0] or payload.get("ip")
                port = int(payload.get("port", 8088 if msg_type == "ledcam_beacon" else 8781))
                self._on_beacon(ip, port, payload)
        except Exception:
            pass


@dataclass
class _WebCamSession:
    camera_id: str
    cmd_queue: asyncio.Queue[dict[str, Any]] = field(default_factory=asyncio.Queue)
    pending_captures: dict[str, asyncio.Future[tuple[np.ndarray, int]]] = field(default_factory=dict)
    latest_jpeg: bytes | None = None
    latest_preview_jpeg: bytes | None = None
    latest_ts_ns: int = 0
    latest_seq: int = 0


class CameraFleetManager:
    """Manages an arbitrary number of local macOS, Android, iOS, and browser Web Cam nodes."""

    def __init__(
        self,
        macos_cam_port: int = 8781,
        udp_beacon_port: int = 8089,
        profiles_path: Path | None = None,
    ) -> None:
        self.macos_cam_port = macos_cam_port
        self.udp_beacon_port = udp_beacon_port
        self.profiles_path = profiles_path
        self.cameras: dict[str, CameraNode] = {}
        self.calibrated_profiles: dict[str, CameraIntrinsics] = {}
        self._webcams: dict[str, _WebCamSession] = {}

        self._macos_proc: subprocess.Popen[bytes] | None = None
        self._zc: Zeroconf | None = None
        self._browser: ServiceBrowser | None = None
        self._udp_transport: asyncio.DatagramTransport | None = None
        self._adb_ports: dict[str, int] = {}
        self._next_adb_port = 18088
        self._loop: asyncio.AbstractEventLoop | None = None
        self._bg_task: asyncio.Task[None] | None = None
        try:
            self._studio_port = int(os.environ.get("LEDMAP_PORT", "8780") or "8780")
        except ValueError:
            self._studio_port = 8780
        self._studio_host_url: str = self._detect_studio_host_url(port=self._studio_port)
        self._client = httpx.AsyncClient(
            timeout=8.0,
            headers={"X-Studio-Host": self._studio_host_url},
        )

        self._load_profiles()

    def set_lan_https_fallback(self, port: int, cert_sha256: str | None) -> None:
        """Advertise the companion LAN HTTPS sidecar port and cert fingerprint to mobile nodes."""
        if cert_sha256 and 1 <= port <= 65535:
            self._client.headers["X-Studio-Lan-Port"] = str(port)
            self._client.headers["X-Studio-Cert-Sha256"] = cert_sha256
        else:
            self._client.headers.pop("X-Studio-Lan-Port", None)
            self._client.headers.pop("X-Studio-Cert-Sha256", None)

    @staticmethod
    def _detect_studio_host_url(port: int = 8780) -> str:
        # 1. Prefer validated deployment-configured HTTPS public origin (e.g. Tailscale Serve).
        public_origin = configured_public_origin()
        if public_origin:
            return public_origin

        # 2. Only advertise a LAN HTTP origin when explicitly bound to a non-loopback host.
        bind_host = os.environ.get("LEDMAP_BIND_HOST", "").strip()
        if bind_host.lower() in _LOOPBACK_BIND_HOSTS:
            return f"http://127.0.0.1:{port}"

        try:
            addr = ipaddress.ip_address(bind_host)
        except ValueError:
            addr = None

        if addr is not None:
            if addr.is_loopback:
                return f"http://127.0.0.1:{port}"
            if not addr.is_unspecified:
                return f"http://[{addr}]:{port}" if addr.version == 6 else f"http://{addr}:{port}"

        return f"http://{_detect_lan_ipv4()}:{port}"

    def _load_profiles(self) -> None:
        if self.profiles_path and self.profiles_path.exists():
            try:
                raw = json.loads(self.profiles_path.read_text())
                for k, v in raw.items():
                    self.calibrated_profiles[k] = CameraIntrinsics(**v)
            except Exception:
                pass

    def save_calibrated_profile(self, camera_id: str, intrinsics: CameraIntrinsics) -> None:
        self.calibrated_profiles[camera_id] = intrinsics
        if camera_id in self.cameras:
            self.cameras[camera_id].intrinsics = intrinsics
        if self.profiles_path:
            self.profiles_path.parent.mkdir(parents=True, exist_ok=True)
            data = {k: v.model_dump() for k, v in self.calibrated_profiles.items()}
            self.profiles_path.write_text(json.dumps(data, indent=2))

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._start_macos_bridge()
        # Wait up to 2.0s for local macos-cam bridge to bind its port
        for _ in range(20):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", self.macos_cam_port)) == 0:
                    break
            await asyncio.sleep(0.1)
        self._start_mdns()
        await self._start_udp_listener()
        await self.refresh_all()
        self._bg_task = asyncio.create_task(self._periodic_refresh())

    async def stop(self) -> None:
        if self._bg_task:
            self._bg_task.cancel()
        if self._udp_transport:
            self._udp_transport.close()
        if self._zc:
            try:
                self._zc.close()
            except Exception:
                pass
        if self._macos_proc and self._macos_proc.poll() is None:
            self._macos_proc.terminate()
        await self._client.aclose()

    def _start_macos_bridge(self) -> None:
        repo_root = Path(__file__).resolve().parents[4]
        candidates = [
            repo_root / "macos-cam" / ".build" / "release" / "macos-cam",
            repo_root / "macos-cam" / ".build" / "debug" / "macos-cam",
        ]
        binary = next((p for p in candidates if p.exists() and os.access(p, os.X_OK)), None)
        if not binary:
            return
        # Check if already listening
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", self.macos_cam_port)) == 0:
                return
        try:
            self._macos_proc = subprocess.Popen(
                [str(binary), "--port", str(self.macos_cam_port), "--headless"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

    def _start_mdns(self) -> None:
        try:
            self._zc = Zeroconf()
            self._browser = ServiceBrowser(
                self._zc,
                "_ledcam._tcp.local.",
                _AndroidCamListener(self._on_mdns_found),
            )
        except Exception:
            pass

    async def _start_udp_listener(self) -> None:
        if not self._loop:
            return
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            sock.bind(("", self.udp_beacon_port))
            self._udp_transport, _ = await self._loop.create_datagram_endpoint(
                lambda: _UdpBeaconProtocol(self._on_udp_beacon),
                sock=sock,
            )
        except Exception:
            pass

    def _on_mdns_found(self, ip: str, port: int) -> None:
        if self._loop:
            asyncio.run_coroutine_threadsafe(
                self.register_http_camera(f"http://{ip}:{port}", transport="wifi"),
                self._loop,
            )

    def _on_udp_beacon(self, ip: str, port: int, payload: dict[str, Any]) -> None:
        if not self._loop:
            return
        if payload.get("type") == "ledcam_macos_host":
            host_name = str(payload.get("host_name", ip))
            asyncio.run_coroutine_threadsafe(
                self.poll_macos_cameras(base=f"http://{ip}:{port}", host_label=host_name, transport="wifi"),
                self._loop,
            )
        else:
            asyncio.run_coroutine_threadsafe(
                self.register_http_camera(f"http://{ip}:{port}", transport="wifi"),
                self._loop,
            )

    async def _periodic_refresh(self) -> None:
        while True:
            await asyncio.sleep(5.0)
            try:
                await self.poll_macos_cameras()
                await self.poll_adb_cameras()
                now = time.time()
                for cam in self.cameras.values():
                    if cam.transport == "wifi" and (now - cam.last_seen) > 20.0:
                        cam.online = False
                    elif cam.transport == "browser" and (now - cam.last_seen) > 25.0:
                        cam.online = False
            except Exception:
                pass

    async def refresh_enabled_info(self) -> None:
        """Concurrently refresh /info (orientation, intrinsics, gravity_cam) on every online camera.

        Called at the start of each scan round so cameras moved or rotated between rounds
        always record fresh per-round intrinsics and gravity vectors—on Wi-Fi, Tailscale, USB, or local Mac.
        """
        http_cams = [
            c
            for c in self.cameras.values()
            if c.online and c.platform != "macos"
        ]
        coros: list[Any] = [self.poll_macos_cameras()]
        for c in http_cams:
            coros.append(self.register_http_camera(c.base_url, transport=c.transport))
        await asyncio.gather(*coros, return_exceptions=True)

    async def refresh_all(self) -> list[CameraNode]:
        http_cams = [
            c
            for c in self.cameras.values()
            if c.platform != "macos" and c.transport in ("wifi", "manual")
        ]
        await asyncio.gather(
            self.poll_macos_cameras(),
            self.poll_adb_cameras(),
            *(self.register_http_camera(c.base_url, transport=c.transport) for c in http_cams),
            return_exceptions=True,
        )
        return self.list_cameras()

    async def poll_macos_cameras(
        self,
        base: str | None = None,
        host_label: str | None = None,
        transport: str = "local",
    ) -> None:
        base = (base or f"http://127.0.0.1:{self.macos_cam_port}").rstrip("/")
        # Avoid duplicating local macOS bridge when our own LAN broadcast echoes back
        if transport == "wifi":
            try:
                host_ip = base.split("://", 1)[-1].split(":", 1)[0]
                local_ips = {"127.0.0.1", "localhost"}
                for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                    local_ips.add(info[4][0])
                out = subprocess.check_output(["ifconfig"], text=True, timeout=1.5)
                for line in out.splitlines():
                    ln = line.strip()
                    if ln.startswith("inet "):
                        local_ips.add(ln.split()[1])
                if host_ip in local_ips:
                    return
                if host_label and host_label.lower().rstrip(".local") == socket.gethostname().lower().rstrip(".local"):
                    return
            except Exception:
                pass
        try:
            r = await self._client.get(f"{base}/devices", timeout=2.0)
            if r.status_code != 200:
                return
            for d in r.json().get("devices", []):
                raw_uid = str(d.get("unique_id", d["id"]))
                # Never add a remote Wi-Fi alias for a camera unique_id already hosted locally
                if transport == "wifi" and any(
                    c.transport == "local" and c.device_param == raw_uid for c in self.cameras.values()
                ):
                    continue
                cid = str(d["id"]) if transport == "local" else f"macos:{host_label or base}:{raw_uid}"
                display_name = str(d.get("name", cid))
                if host_label and transport == "wifi":
                    display_name = f"{host_label} — {display_name}"
                intr = self.calibrated_profiles.get(cid)
                if intr is None and "intrinsics" in d:
                    intr = CameraIntrinsics(**d["intrinsics"])
                prev = self.cameras.get(cid)
                self.cameras[cid] = CameraNode(
                    id=cid,
                    name=display_name,
                    model=str(d.get("model", "")),
                    platform="macos",
                    transport=transport,  # type: ignore[arg-type]
                    base_url=base,
                    device_param=raw_uid,
                    width=int(d.get("width", 1920)),
                    height=int(d.get("height", 1080)),
                    online=True,
                    enabled=prev.enabled if prev is not None else True,
                    supports_manual_exposure=bool(d.get("supports_manual_exposure", False)),
                    config_locked_by_other_app=bool(d.get("config_locked_by_other_app", False)),
                    intrinsics=intr,
                    last_seen=time.time(),
                )
        except Exception:
            pass

    async def poll_adb_cameras(self) -> None:
        if not shutil.which("adb"):
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                "adb", "devices", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
            )
            out, _ = await proc.communicate()
            lines = out.decode("utf-8", errors="ignore").splitlines()[1:]
            serials = [ln.split()[0] for ln in lines if len(ln.split()) >= 2 and ln.split()[1] == "device"]
            for serial in serials:
                local_port = self._adb_ports.get(serial)
                if local_port is None:
                    local_port = self._next_adb_port
                    self._next_adb_port += 1
                    self._adb_ports[serial] = local_port
                fwd = await asyncio.create_subprocess_exec(
                    "adb", "-s", serial, "forward", f"tcp:{local_port}", "tcp:8788",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
                )
                await fwd.wait()
                await self.register_http_camera(f"http://127.0.0.1:{local_port}", transport="usb_adb")
        except Exception:
            pass

    async def register_http_camera(self, base_url: str, transport: str = "wifi") -> CameraNode | None:
        base_url = base_url.rstrip("/")
        try:
            r = await self._client.get(f"{base_url}/info", timeout=2.0)
            if r.status_code != 200:
                return None
            d = r.json()
            cid = str(d.get("id", base_url))
            prev = self.cameras.get(cid)
            # Prefer Wi-Fi over USB if already known, or update URL if transport changed
            if prev and prev.transport == "wifi" and transport == "usb_adb" and (time.time() - prev.last_seen) < 8.0:
                return prev

            intr = self.calibrated_profiles.get(cid)
            if intr is None and "intrinsics" in d:
                intr = CameraIntrinsics(**d["intrinsics"])

            raw_platform = str(d.get("platform", "")).lower()
            platform = raw_platform if raw_platform in ("android", "ios") else "http"

            node = CameraNode(
                id=cid,
                name=str(d.get("name", cid)),
                model=str(d.get("model", "")),
                platform=platform,  # type: ignore[arg-type]
                transport=transport,  # type: ignore[arg-type]
                base_url=base_url,
                width=int(d.get("width", 1920)),
                height=int(d.get("height", 1080)),
                hardware_level=str(d.get("hardware_level", "")),
                battery=int(d.get("battery", -1)),
                online=True,
                enabled=prev.enabled if prev is not None else True,
                supports_manual_exposure=bool(d.get("supports_manual_exposure", False)),
                supports_manual_focus=bool(d.get("supports_manual_focus", False)),
                ev_min=int(d.get("ev_min", -12)),
                ev_max=int(d.get("ev_max", 12)),
                exposure_min_ns=int(d.get("exposure_min_ns", 100_000)),
                exposure_max_ns=int(d.get("exposure_max_ns", 100_000_000)),
                iso_min=int(d.get("iso_min", 50)),
                iso_max=int(d.get("iso_max", 3200)),
                current_config=dict(d.get("current_config", {})),
                intrinsics=intr,
                gravity_cam=d.get("gravity_cam"),
                last_seen=time.time(),
            )
            self.cameras[cid] = node
            return node
        except Exception:
            return None

    def list_cameras(self) -> list[CameraNode]:
        return sorted(self.cameras.values(), key=lambda c: (c.platform != "macos", c.name.lower()))

    def get_enabled_cameras(self) -> list[CameraNode]:
        return [c for c in self.list_cameras() if c.enabled and c.online]

    def set_enabled(self, camera_id: str, enabled: bool) -> CameraNode | None:
        c = self.cameras.get(camera_id)
        if c:
            c.enabled = enabled
        return c

    def _query_suffix(self, cam: CameraNode) -> str:
        return f"?device={cam.device_param}" if cam.device_param else ""

    def register_webcam(
        self,
        camera_id: str,
        name: str,
        model: str = "Browser Camera",
        platform: str = "web",
        width: int = 1280,
        height: int = 720,
        intrinsics: dict[str, Any] | None = None,
        gravity_cam: list[float] | None = None,
    ) -> CameraNode:
        cid = camera_id.strip() or f"web:{uuid.uuid4().hex[:6]}"
        prev = self.cameras.get(cid)
        intr = self.calibrated_profiles.get(cid)
        if intr is None and intrinsics:
            intr = CameraIntrinsics(**intrinsics)
        plat = platform if platform in ("ios", "android", "web") else "web"
        node = CameraNode(
            id=cid,
            name=name or cid,
            model=model,
            platform=plat,  # type: ignore[arg-type]
            transport="browser",
            base_url=f"browser://{cid}",
            width=max(1, int(width)),
            height=max(1, int(height)),
            hardware_level="WEB_SAFARI" if plat == "ios" else "WEB_RTC",
            online=True,
            enabled=prev.enabled if prev is not None else True,
            supports_manual_exposure=False,
            supports_manual_focus=False,
            intrinsics=intr,
            gravity_cam=gravity_cam,
            last_seen=time.time(),
        )
        self.cameras[cid] = node
        if cid not in self._webcams:
            self._webcams[cid] = _WebCamSession(camera_id=cid)
        return node

    def pause_webcam(self, camera_id: str) -> None:
        cam = self.cameras.get(camera_id)
        if not cam or cam.transport != "browser":
            raise KeyError(camera_id)
        session = self._webcams.get(camera_id)
        if session and session.pending_captures:
            raise RuntimeError("Waiting for a camera capture")
        # Detach the queue so a lingering long poll can't take the next session's first frame.
        self._webcams.pop(camera_id, None)
        cam.online = False

    async def poll_webcam_command(self, camera_id: str, timeout: float = 15.0) -> dict[str, Any] | None:
        sess = self._webcams.get(camera_id)
        cam = self.cameras.get(camera_id)
        if not sess or not cam:
            return None
        cam.online = True
        cam.last_seen = time.time()
        try:
            cmd = await asyncio.wait_for(sess.cmd_queue.get(), timeout=timeout)
            cam.last_seen = time.time()
            return cmd
        except asyncio.TimeoutError:
            cam.last_seen = time.time()
            return {"cmd": "noop"}

    def submit_webcam_frame(
        self,
        camera_id: str,
        req_id: str,
        jpeg_bytes: bytes,
        timestamp_ns: int = 0,
        width: int = 0,
        height: int = 0,
    ) -> bool:
        sess = self._webcams.get(camera_id)
        cam = self.cameras.get(camera_id)
        if not sess or not cam:
            return False
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False
        ts = timestamp_ns or time.monotonic_ns()
        cam.width = width or img.shape[1]
        cam.height = height or img.shape[0]
        cam.online = True
        cam.last_seen = time.time()
        sess.latest_jpeg = jpeg_bytes
        sess.latest_ts_ns = ts
        sess.latest_seq += 1

        fut = sess.pending_captures.pop(req_id, None)
        if fut is not None and not fut.done():
            fut.set_result((img, ts))
        else:
            # Resolve oldest waiting capture if req_id wasn't matched
            for k, pending in list(sess.pending_captures.items()):
                sess.pending_captures.pop(k, None)
                if not pending.done():
                    pending.set_result((img, ts))
                    break
        return True

    def submit_webcam_preview(
        self,
        camera_id: str,
        jpeg_bytes: bytes,
        width: int = 0,
        height: int = 0,
        gravity_cam: list[float] | None = None,
    ) -> bool:
        sess = self._webcams.get(camera_id)
        cam = self.cameras.get(camera_id)
        if not sess or not cam:
            return False
        sess.latest_preview_jpeg = jpeg_bytes
        if sess.latest_jpeg is None:
            sess.latest_jpeg = jpeg_bytes
        if width > 0 and height > 0:
            cam.width = width
            cam.height = height
        if gravity_cam and len(gravity_cam) == 3:
            cam.gravity_cam = gravity_cam
        cam.online = True
        cam.last_seen = time.time()
        return True

    def get_webcam_latest_jpeg(self, camera_id: str, preview: bool = True) -> bytes | None:
        sess = self._webcams.get(camera_id)
        if not sess:
            return None
        return (sess.latest_preview_jpeg or sess.latest_jpeg) if preview else (sess.latest_jpeg or sess.latest_preview_jpeg)

    async def configure_camera(self, camera_id: str, config: dict[str, Any]) -> dict[str, Any]:
        cam = self.cameras.get(camera_id)
        if not cam:
            raise KeyError(f"Unknown camera: {camera_id}")
        if cam.transport == "browser":
            sess = self._webcams.get(camera_id)
            if sess:
                await sess.cmd_queue.put({"cmd": "config", "config": dict(config)})
            cam.current_config.update({k: v for k, v in config.items() if k != "ok"})
            return {"ok": True, "browser_best_effort": True, **config}
        url = f"{cam.base_url}/config{self._query_suffix(cam)}"
        r = await self._client.post(url, json=config, timeout=4.0)
        res = r.json()
        if isinstance(res, dict):
            cam.current_config.update({k: v for k, v in res.items() if k != "ok"})
        return res

    async def lock_all_for_leds(self) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for cam in self.get_enabled_cameras():
            try:
                if cam.platform in ("android", "ios"):
                    prev_fd = (
                        cam.current_config.get("focus_distance")
                        if cam.current_config.get("manual_focus")
                        else None
                    )
                    res = await self.configure_camera(cam.id, {"led_preset": True})
                    if prev_fd is not None and abs(float(prev_fd) - 0.35) > 1e-3:
                        res = await self.configure_camera(
                            cam.id, {"manual_focus": True, "focus_distance": float(prev_fd)}
                        )
                    results[cam.id] = res
                else:
                    results[cam.id] = await self.configure_camera(
                        cam.id, {"ae_lock": True, "awb_lock": True, "af_lock": True}
                    )
            except Exception as e:
                results[cam.id] = {"ok": False, "error": str(e)}
        return results

    async def capture_single(self, cam: CameraNode) -> tuple[np.ndarray, int]:
        """Grab one fresh BGR frame + nanosecond capture timestamp."""
        if cam.transport == "browser":
            sess = self._webcams.get(cam.id)
            if not sess:
                raise RuntimeError(f"Browser camera session missing: {cam.id}")
            loop = asyncio.get_running_loop()
            req_id = uuid.uuid4().hex[:10]
            fut: asyncio.Future[tuple[np.ndarray, int]] = loop.create_future()
            sess.pending_captures[req_id] = fut
            await sess.cmd_queue.put({"cmd": "capture", "req_id": req_id})
            try:
                return await asyncio.wait_for(fut, timeout=6.0)
            finally:
                sess.pending_captures.pop(req_id, None)

        sep = "&" if cam.device_param else "?"
        url = f"{cam.base_url}/capture{self._query_suffix(cam)}{sep}fresh=1"
        r = await self._client.get(url, timeout=6.0)
        r.raise_for_status()
        arr = np.frombuffer(r.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to decode JPEG from {cam.id}")
        ts = int(r.headers.get("X-Capture-Timestamp-Ns", "0"))
        cam.width = img.shape[1]
        cam.height = img.shape[0]
        return img, ts

    async def capture_all_enabled(self) -> dict[str, tuple[np.ndarray, int]]:
        """Trigger fresh JPEG capture concurrently across all enabled cameras."""
        cams = self.get_enabled_cameras()
        if not cams:
            return {}
        coros = [self.capture_single(c) for c in cams]
        results = await asyncio.gather(*coros, return_exceptions=True)
        out: dict[str, tuple[np.ndarray, int]] = {}
        for cam, res in zip(cams, results):
            if isinstance(res, Exception):
                continue
            out[cam.id] = res
        return out
