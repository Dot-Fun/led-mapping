"""Performant, lock-aware mDNS + WLED /json/nodes discovery for LAN controllers."""
from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Awaitable, Callable, Iterable

import httpx
from zeroconf import ServiceBrowser, ServiceListener, Zeroconf

from ledmap.models import LEDDescriptor, WLEDController

logger = logging.getLogger("ledmap.wled.discovery")


def _norm_mac(mac: str) -> str:
    return (mac or "").strip().lower().replace(":", "").replace("-", "")


def _controller_key(mac: str, ip: str) -> str:
    nmac = _norm_mac(mac)
    return nmac if nmac else ip.strip()


def _subnet_prefix(ip: str) -> str:
    parts = ip.strip().split(".")
    return ".".join(parts[:3]) if len(parts) == 4 else ""


class _WLEDListener(ServiceListener):
    def __init__(self, on_candidate: Callable[[str, str], None]) -> None:
        self._on_candidate = on_candidate

    def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        self._handle(zc, type_, name)

    def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        self._handle(zc, type_, name)

    def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
        pass

    def _handle(self, zc: Zeroconf, type_: str, name: str) -> None:
        instance = name.replace(f".{type_}", "")
        linst = instance.lower()
        is_wled_type = "_wled." in type_.lower()
        if not is_wled_type and not any(tok in linst for tok in ("wled", "ammo", "perl", "esp")):
            info = zc.get_service_info(type_, name, timeout=1000)
            if not info:
                return
            server = (info.server or "").lower()
            if not any(tok in server for tok in ("wled", "ammo", "perl", "esp")):
                return
        else:
            info = zc.get_service_info(type_, name, timeout=1500)
            if not info:
                return
        addrs = info.parsed_addresses()
        if not addrs:
            return
        # Prefer IPv4 addresses for WLED HTTP / DDP
        ipv4 = [a for a in addrs if ":" not in a]
        target_ip = ipv4[0] if ipv4 else addrs[0]
        self._on_candidate(instance, target_ip)


class WLEDRegistry:
    """Maintains the live list of WLED controllers on the local network.

    Three-tier discovery when watching (active scene unlocked):
      1. Passive event-driven mDNS (`_wled._tcp.local.` + `_http._tcp.local.`).
      2. Dynamic WLED `/json/nodes` gossip (~1 seed GET per discovered `/24` subnet every 5 s).
      3. Lightweight heartbeat of already-known controllers every 10 s (60 s offline debounce).

    When stopped (active scene locked), mDNS browsers and discovery/voice-alert tasks are
    shut down while an optional silent locked-scene liveness probe can keep known saved
    project controllers' reachability and IPs fresh without discovering unknown boxes.
    """

    def __init__(
        self,
        *,
        gossip_interval_sec: float = 5.0,
        heartbeat_interval_sec: float = 10.0,
        offline_miss_threshold: int = 9,
        locked_liveness_interval_sec: float = 45.0,
        locked_offline_miss_threshold: int = 2,
        startup_warmup_sec: float = 3.5,
        enable_mdns: bool = True,
    ) -> None:
        self.controllers: dict[str, WLEDController] = {}
        self.forgotten: set[str] = set()  # MACs (or ids) the user deleted; discovery skips them
        self.gossip_interval_sec = gossip_interval_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.offline_miss_threshold = max(1, int(offline_miss_threshold))
        self.locked_liveness_interval_sec = max(1.0, float(locked_liveness_interval_sec))
        self.locked_offline_miss_threshold = max(1, int(locked_offline_miss_threshold))
        self.startup_warmup_sec = max(0.0, float(startup_warmup_sec))
        self.enable_mdns = enable_mdns

        self.on_controller_online: Callable[[WLEDController, bool], Awaitable[None] | None] | None = None
        self.on_controller_offline: Callable[[WLEDController], Awaitable[None] | None] | None = None
        self.on_online_baseline_changed: Callable[[list[str]], Awaitable[None] | None] | None = None
        self.default_selected_fn: Callable[[WLEDController, bool], bool] | None = None

        self._zc: Zeroconf | None = None
        self._browsers: list[ServiceBrowser] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending_ips: set[str] = set()
        self._watching: bool = False
        self._armed: bool = False
        self._online_keys: set[str] = set()
        self._missed_checks: dict[str, int] = {}
        self._last_uptime: dict[str, int] = {}
        self._gossip_task: asyncio.Task[None] | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._arm_task: asyncio.Task[None] | None = None
        self._locked_liveness_task: asyncio.Task[None] | None = None
        self._http_client: httpx.AsyncClient | None = None

    @property
    def is_watching(self) -> bool:
        return self._watching

    @property
    def is_armed(self) -> bool:
        return self._armed

    def online_macs_snapshot(self) -> list[str]:
        return sorted(self._online_keys)

    def seed_known_baseline(
        self,
        controllers: list[WLEDController] | None = None,
        online_macs: list[str] | None = None,
        *,
        mark_seeded_offline: bool = False,
    ) -> None:
        """Seed saved scene controllers (for locked playback) & last-known-online MAC baseline."""
        if controllers:
            for c in controllers:
                # A scene that names a controller wants it, even if the user deleted it earlier
                self.forgotten.discard(_norm_mac(c.mac) or c.id)
                existing_id = self._find_existing_id(c.mac, c.ip, c.id)
                if existing_id is None:
                    copy = c.model_copy(deep=True)
                    if mark_seeded_offline:
                        copy.online = False
                    self.controllers[c.id] = copy
        if online_macs:
            for m in online_macs:
                nm = _norm_mac(m)
                if nm:
                    self._online_keys.add(nm)

    def start(self, loop: asyncio.AbstractEventLoop, *, armed_immediately: bool = False) -> None:
        """Start passive mDNS + dynamic `/json/nodes` gossip + known-box heartbeat."""
        self.stop_locked_liveness()
        if self._watching:
            return
        self._loop = loop
        self._watching = True
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=2.5)

        if armed_immediately or self.startup_warmup_sec <= 0:
            self._armed = True
        else:
            self._armed = False
            self._arm_task = loop.create_task(self._arm_after_warmup(), name="wled-arm")

        if self.enable_mdns:
            try:
                self._zc = Zeroconf()
                listener = _WLEDListener(self._on_mdns_candidate)
                self._browsers = [
                    ServiceBrowser(self._zc, "_wled._tcp.local.", listener),
                    ServiceBrowser(self._zc, "_http._tcp.local.", listener),
                ]
            except Exception as exc:
                logger.debug("mDNS startup error: %r", exc)
                self._zc = None
                self._browsers = []

        self._gossip_task = loop.create_task(self._gossip_loop(), name="wled-gossip")
        self._heartbeat_task = loop.create_task(self._heartbeat_loop(), name="wled-heartbeat")

    def stop_locked_liveness(self) -> None:
        """Cancel any active locked-scene background liveness probe task."""
        task = self._locked_liveness_task
        self._locked_liveness_task = None
        if task is not None and not task.done():
            task.cancel()

    def start_locked_liveness(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        controller_ids_fn: Callable[[], Iterable[str]] | None = None,
        should_probe_fn: Callable[[], bool] | None = None,
        on_change: Callable[[], Awaitable[None] | None] | None = None,
    ) -> None:
        """Start silent background liveness probes for known saved controllers while locked.

        Never starts mDNS, never discovers unknown controllers, and never speaks voice alerts.
        `is_watching` remains False.
        """
        self.stop_locked_liveness()
        self._loop = loop
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=2.5)
        self._locked_liveness_task = loop.create_task(
            self._locked_liveness_loop(
                controller_ids_fn=controller_ids_fn,
                should_probe_fn=should_probe_fn,
                on_change=on_change,
            ),
            name="wled-locked-liveness",
        )

    def stop(self) -> None:
        """Completely stop mDNS & background tasks while preserving known controllers & baseline."""
        self._watching = False
        self.stop_locked_liveness()
        for attr in ("_arm_task", "_gossip_task", "_heartbeat_task"):
            task = getattr(self, attr, None)
            setattr(self, attr, None)
            if task is not None and not task.done():
                task.cancel()
        try:
            if self._zc:
                self._zc.close()
        except Exception:
            pass
        self._zc = None
        self._browsers = []

    async def aclose(self) -> None:
        self.stop()
        if self._http_client is not None and not self._http_client.is_closed:
            try:
                await self._http_client.aclose()
            except Exception:
                pass
        self._http_client = None

    async def _arm_after_warmup(self) -> None:
        try:
            await asyncio.sleep(self.startup_warmup_sec)
            if self._watching:
                self._armed = True
                await self._emit_baseline_changed()
        except asyncio.CancelledError:
            pass

    def _on_mdns_candidate(self, instance: str, ip: str) -> None:
        if not self._watching or not self._loop:
            return
        if ip not in self._pending_ips:
            self._pending_ips.add(ip)
            asyncio.run_coroutine_threadsafe(self.probe_ip(ip, hint_id=instance), self._loop)

    def _find_existing_id(self, mac: str, ip: str, hint_id: str | None) -> str | None:
        nmac = _norm_mac(mac)
        if nmac:
            for cid, c in self.controllers.items():
                if _norm_mac(c.mac) == nmac:
                    return cid
        if hint_id and hint_id in self.controllers:
            existing_mac = _norm_mac(self.controllers[hint_id].mac)
            if not nmac or not existing_mac or existing_mac == nmac:
                return hint_id
        if ip:
            for cid, c in self.controllers.items():
                if c.ip == ip and (not nmac or not _norm_mac(c.mac)):
                    return cid
        return None

    async def _emit_baseline_changed(self) -> None:
        cb = self.on_online_baseline_changed
        if cb is None:
            return
        try:
            res = cb(self.online_macs_snapshot())
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.debug("on_online_baseline_changed callback error: %r", exc)

    async def _emit_controller_online(self, ctrl: WLEDController, is_new_event: bool) -> None:
        cb = self.on_controller_online
        if cb is None:
            return
        try:
            res = cb(ctrl, is_new_event)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.debug("on_controller_online callback error: %r", exc)

    async def _emit_controller_offline(self, ctrl: WLEDController) -> None:
        cb = self.on_controller_offline
        if cb is None:
            return
        try:
            res = cb(ctrl)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.debug("on_controller_offline callback error: %r", exc)

    async def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None and not self._http_client.is_closed:
            return self._http_client, False
        return httpx.AsyncClient(timeout=5.0), True

    async def probe_ip(
        self,
        ip: str,
        hint_id: str | None = None,
        *,
        allow_announce: bool = True,
        mark_offline_on_error: bool = True,
        known_only_ids: set[str] | None = None,
        unforget: bool = False,
    ) -> WLEDController | None:
        client, owns_client = await self._get_client()
        try:
            r = await client.get(f"http://{ip}/json/info", timeout=5.0)
            if r.status_code != 200:
                return None
            data = r.json()
            if not isinstance(data, dict) or "leds" not in data:
                return None

            mac = str(data.get("mac", ""))
            existing_id = self._find_existing_id(mac, ip, hint_id)
            if known_only_ids is not None and (existing_id is None or existing_id not in known_only_ids):
                return None
            cid = existing_id or hint_id or (f"wled-{_norm_mac(mac)[-6:]}" if len(_norm_mac(mac)) >= 6 else f"wled-{ip}")
            forget_key = _norm_mac(mac) or cid
            if unforget:
                self.forgotten.discard(forget_key)
            elif forget_key in self.forgotten:
                return None
            prev = self.controllers.get(cid)
            led_count = int(data.get("leds", {}).get("count", 0))

            key = _controller_key(mac, ip)
            was_online = key in self._online_keys
            prev_online = bool(prev.online) if prev is not None else False
            ip_changed = bool(prev is not None and prev.ip != ip)
            try:
                uptime = int(data.get("uptime", -1))
            except (TypeError, ValueError):
                uptime = -1
            prev_uptime = self._last_uptime.get(key)
            rebooted = bool(uptime >= 0 and prev_uptime is not None and uptime < prev_uptime)
            if uptime >= 0:
                self._last_uptime[key] = uptime
            self._missed_checks[key] = 0
            self._online_keys.add(key)

            # Avoid hammering /json/cfg on every 10s heartbeat for busy cross-VLAN ESP32s;
            # fetch /json/cfg only on first sight, missing bus_lengths, length change, or reboot.
            need_cfg = (
                prev is None
                or not prev.bus_lengths
                or prev.led_count != led_count
                or rebooted
            )
            max_pin_leds = 0
            bus_lengths: list[int] = []
            if need_cfg:
                try:
                    rcfg = await client.get(f"http://{ip}/json/cfg", timeout=3.0)
                    if rcfg.status_code == 200:
                        buses = ((rcfg.json().get("hw") or {}).get("led") or {}).get("ins") or []
                        for b in buses:
                            try:
                                blen = int(b.get("len", 0))
                                if blen > 0:
                                    bus_lengths.append(blen)
                                    max_pin_leds = max(max_pin_leds, blen)
                            except (TypeError, ValueError):
                                pass
                except Exception:
                    pass
            if max_pin_leds <= 0 and prev is not None and prev.max_pin_leds > 0:
                max_pin_leds = prev.max_pin_leds
            if not bus_lengths and prev is not None and prev.bus_lengths:
                bus_lengths = list(prev.bus_lengths)

            is_new_event = bool(allow_announce and self._armed and not was_online)

            if prev is not None:
                selected = prev.selected
                # If a controller went offline and newly reconnected, or wasn't seen before, keep its
                # existing selection unless it was never part of a baseline and default_selected_fn says True
                bridge_only = prev.bridge_only
            else:
                if self.default_selected_fn is not None:
                    stub = WLEDController(
                        id=cid,
                        name=str(data.get("name", cid)),
                        ip=ip,
                        led_count=led_count,
                        mac=mac,
                    )
                    selected = bool(self.default_selected_fn(stub, is_new_event))
                else:
                    selected = True
                bridge_only = False

            ctrl = WLEDController(
                id=cid,
                name=str(data.get("name", cid)),
                ip=ip,
                led_count=led_count,
                version=str(data.get("ver", "")),
                arch=str(data.get("arch", "esp32")),
                online=True,
                selected=selected,
                mac=mac,
                bridge_only=bridge_only,
                max_pin_leds=max_pin_leds,
                bus_lengths=bus_lengths,
            )
            self.controllers[cid] = ctrl

            if not was_online or not prev_online or ip_changed or rebooted:
                await self._emit_baseline_changed()
                await self._emit_controller_online(ctrl, is_new_event)

            return ctrl
        except Exception:
            if mark_offline_on_error and hint_id and hint_id in self.controllers:
                self.controllers[hint_id].online = False
            return None
        finally:
            self._pending_ips.discard(ip)
            if owns_client:
                try:
                    await client.aclose()
                except Exception:
                    pass

    async def poll_nodes_gossip_once(self) -> list[WLEDController]:
        """Query `/json/nodes` on at most one controller per discovered `/24` subnet."""
        seeds_by_subnet: dict[str, WLEDController] = {}
        for c in self.controllers.values():
            sub = _subnet_prefix(c.ip)
            if not sub:
                continue
            prev = seeds_by_subnet.get(sub)
            if prev is None or (c.online and not prev.online):
                seeds_by_subnet[sub] = c

        if not seeds_by_subnet:
            return []

        client, owns_client = await self._get_client()
        discovered: list[WLEDController] = []
        try:
            peer_ips: set[str] = set()
            online_ips = {c.ip for c in self.controllers.values() if c.online and _controller_key(c.mac, c.ip) in self._online_keys}

            async def _fetch_nodes(seed: WLEDController) -> None:
                try:
                    r = await client.get(f"http://{seed.ip}/json/nodes", timeout=2.0)
                    if r.status_code != 200:
                        return
                    nodes = r.json().get("nodes") or []
                    for node in nodes:
                        if not isinstance(node, dict):
                            continue
                        nip = str(node.get("ip") or "").strip()
                        if nip and nip not in online_ips and nip not in self._pending_ips:
                            peer_ips.add(nip)
                except Exception:
                    pass

            await asyncio.gather(*(_fetch_nodes(s) for s in seeds_by_subnet.values()))

            if peer_ips:
                results = await asyncio.gather(
                    *(self.probe_ip(ip) for ip in sorted(peer_ips)),
                    return_exceptions=True,
                )
                for res in results:
                    if isinstance(res, WLEDController):
                        discovered.append(res)
            return discovered
        finally:
            if owns_client:
                try:
                    await client.aclose()
                except Exception:
                    pass

    async def heartbeat_known_once(self) -> None:
        """Probe already-known controllers and apply offline debounce before clearing online baseline."""
        known = list(self.controllers.values())
        if not known:
            return

        async def _check_one(c: WLEDController) -> None:
            key = _controller_key(c.mac, c.ip)
            res = await self.probe_ip(c.ip, hint_id=c.id, mark_offline_on_error=False)
            if res is None:
                misses = self._missed_checks.get(key, 0) + 1
                self._missed_checks[key] = misses
                if misses >= self.offline_miss_threshold:
                    was_actually_online = key in self._online_keys
                    if c.online or was_actually_online:
                        c.online = False
                        self._online_keys.discard(key)
                        logger.info(
                            "WLED offline after %d missed checks: %s (%s)",
                            misses,
                            c.name,
                            c.ip,
                        )
                        await self._emit_baseline_changed()
                        if was_actually_online and self._armed:
                            await self._emit_controller_offline(c)

        await asyncio.gather(*(_check_one(c) for c in known), return_exceptions=True)

    async def probe_known_liveness_once(
        self,
        controller_ids: Iterable[str] | None = None,
        *,
        check_nodes_for_ip_change: bool = True,
    ) -> bool:
        """Silently probe known saved controllers without mDNS, unknown discovery, or voice alerts.

        Updates `online`, `ip`, and `uptime` for known controllers (including `/json/nodes` IP
        recovery if a known MAC moved to a new DHCP IP) and returns True if any target's
        reachability, IP, or reboot state changed.
        """
        if controller_ids is not None:
            allowed_ids = {cid for cid in controller_ids if cid in self.controllers}
        else:
            allowed_ids = set(self.controllers.keys())
        targets = [self.controllers[cid] for cid in sorted(allowed_ids)]
        if not targets:
            return False

        before: dict[str, tuple[bool, str, int | None]] = {
            c.id: (c.online, c.ip, self._last_uptime.get(_controller_key(c.mac, c.ip)))
            for c in targets
        }

        async def _probe_target(c: WLEDController) -> tuple[str, WLEDController | None]:
            if not c.ip.strip():
                return c.id, None
            res = await self.probe_ip(
                c.ip,
                hint_id=c.id,
                allow_announce=False,
                mark_offline_on_error=False,
                known_only_ids=allowed_ids,
            )
            return c.id, res

        direct_results = await asyncio.gather(
            *(_probe_target(c) for c in targets),
            return_exceptions=True,
        )
        responded_ids: set[str] = set()
        for item in direct_results:
            if isinstance(item, tuple):
                cid, res = item
                if isinstance(res, WLEDController):
                    responded_ids.add(res.id)
                    responded_ids.add(cid)

        missed_ids = {c.id for c in targets if c.id not in responded_ids}

        # If any known saved controller with a MAC failed its direct probe, check `/json/nodes`
        # on reachable saved controllers to recover DHCP IP changes without ever adding unknown boxes.
        if check_nodes_for_ip_change and missed_ids and responded_ids:
            missed_with_mac = [
                self.controllers[cid]
                for cid in missed_ids
                if cid in self.controllers and _norm_mac(self.controllers[cid].mac)
            ]
            if missed_with_mac:
                seeds_by_subnet: dict[str, WLEDController] = {}
                for cid in responded_ids:
                    c = self.controllers.get(cid)
                    if c is None:
                        continue
                    sub = _subnet_prefix(c.ip)
                    if sub and sub not in seeds_by_subnet:
                        seeds_by_subnet[sub] = c

                if seeds_by_subnet:
                    client, owns_client = await self._get_client()
                    try:
                        responded_ips = {
                            self.controllers[cid].ip
                            for cid in responded_ids
                            if cid in self.controllers and self.controllers[cid].ip
                        }
                        peer_ips: set[str] = set()

                        async def _fetch_nodes(seed: WLEDController) -> None:
                            try:
                                r = await client.get(f"http://{seed.ip}/json/nodes", timeout=2.0)
                                if r.status_code != 200:
                                    return
                                nodes = r.json().get("nodes") or []
                                for node in nodes:
                                    if not isinstance(node, dict):
                                        continue
                                    nip = str(node.get("ip") or "").strip()
                                    if nip and nip not in responded_ips and nip not in self._pending_ips:
                                        peer_ips.add(nip)
                            except Exception:
                                pass

                        await asyncio.gather(*(_fetch_nodes(s) for s in seeds_by_subnet.values()))

                        if peer_ips:
                            peer_results = await asyncio.gather(
                                *(
                                    self.probe_ip(
                                        ip,
                                        allow_announce=False,
                                        mark_offline_on_error=False,
                                        known_only_ids=missed_ids,
                                    )
                                    for ip in sorted(peer_ips)
                                ),
                                return_exceptions=True,
                            )
                            for res in peer_results:
                                if isinstance(res, WLEDController) and res.id in missed_ids:
                                    missed_ids.discard(res.id)
                                    responded_ids.add(res.id)
                    finally:
                        if owns_client:
                            try:
                                await client.aclose()
                            except Exception:
                                pass

        # Silently apply offline debounce for still-unreachable saved controllers (zero voice alerts).
        for cid in sorted(missed_ids):
            c = self.controllers.get(cid)
            if c is None:
                continue
            key = _controller_key(c.mac, c.ip)
            misses = self._missed_checks.get(key, 0) + 1
            self._missed_checks[key] = misses
            if misses >= self.locked_offline_miss_threshold:
                was_actually_online = key in self._online_keys
                if c.online or was_actually_online:
                    c.online = False
                    self._online_keys.discard(key)
                    logger.info(
                        "WLED silently marked offline while locked after %d missed checks: %s (%s)",
                        misses,
                        c.name,
                        c.ip,
                    )
                    await self._emit_baseline_changed()

        changed = False
        for cid, (prev_online, prev_ip, prev_uptime) in before.items():
            cur = self.controllers.get(cid)
            if cur is None:
                continue
            cur_uptime = self._last_uptime.get(_controller_key(cur.mac, cur.ip))
            rebooted = prev_uptime is not None and cur_uptime is not None and cur_uptime < prev_uptime
            if cur.online != prev_online or cur.ip != prev_ip or rebooted:
                changed = True
                break
        return changed

    async def _locked_liveness_loop(
        self,
        *,
        controller_ids_fn: Callable[[], Iterable[str]] | None = None,
        should_probe_fn: Callable[[], bool] | None = None,
        on_change: Callable[[], Awaitable[None] | None] | None = None,
    ) -> None:
        try:
            # Yield once so FastAPI lifespan/route completes before the initial startup probe runs.
            await asyncio.sleep(0)
            while not self._watching:
                if should_probe_fn is None or should_probe_fn():
                    ids = list(controller_ids_fn()) if controller_ids_fn is not None else None
                    changed = await self.probe_known_liveness_once(ids)
                    if changed and on_change is not None:
                        try:
                            res = on_change()
                            if inspect.isawaitable(res):
                                await res
                        except Exception as exc:
                            logger.debug("locked liveness on_change error: %r", exc)
                await asyncio.sleep(self.locked_liveness_interval_sec)
        except asyncio.CancelledError:
            pass

    async def _gossip_loop(self) -> None:
        try:
            # Tiny delay so mDNS can deliver first seeds on startup, then verify seeded controllers + gossip
            await asyncio.sleep(0.35)
            seeded = [c for c in list(self.controllers.values()) if not c.online]
            if seeded and self._watching:
                await asyncio.gather(
                    *(self.probe_ip(c.ip, hint_id=c.id, mark_offline_on_error=False) for c in seeded),
                    return_exceptions=True,
                )
            while self._watching:
                await self.poll_nodes_gossip_once()
                await asyncio.sleep(self.gossip_interval_sec)
        except asyncio.CancelledError:
            pass

    async def _heartbeat_loop(self) -> None:
        try:
            await asyncio.sleep(self.heartbeat_interval_sec)
            while self._watching:
                await self.heartbeat_known_once()
                await asyncio.sleep(self.heartbeat_interval_sec)
        except asyncio.CancelledError:
            pass

    async def refresh_all(self) -> list[WLEDController]:
        tasks = [self.probe_ip(c.ip, hint_id=c.id) for c in list(self.controllers.values())]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return self.list_controllers()

    def list_controllers(self) -> list[WLEDController]:
        return sorted(self.controllers.values(), key=lambda c: c.name.lower())

    def forget(self, controller_id: str, mac: str = "") -> None:
        """Delete a controller from the list and keep discovery from adding it again."""
        c = self.controllers.pop(controller_id, None)
        mac = (c.mac if c else "") or mac
        self.forgotten.add(_norm_mac(mac) or controller_id)
        self._online_keys.discard(_controller_key(mac, c.ip if c else ""))
        self._missed_checks.pop(controller_id, None)

    def set_selected(self, controller_id: str, selected: bool) -> WLEDController | None:
        c = self.controllers.get(controller_id)
        if c:
            c.selected = selected
        return c

    def set_bridge_only(self, controller_id: str, bridge_only: bool) -> WLEDController | None:
        c = self.controllers.get(controller_id)
        if c:
            c.bridge_only = bridge_only
            if bridge_only:
                c.selected = True
        return c

    def build_led_table(self, selected_only: bool = True) -> list[LEDDescriptor]:
        ctrls = [c for c in self.list_controllers() if (not selected_only or c.selected) and c.online]
        table: list[LEDDescriptor] = []
        gid = 0
        for c in ctrls:
            for idx in range(c.led_count):
                table.append(
                    LEDDescriptor(
                        global_id=gid,
                        controller_id=c.id,
                        controller_name=c.name,
                        led_index=idx,
                    )
                )
                gid += 1
        return table
