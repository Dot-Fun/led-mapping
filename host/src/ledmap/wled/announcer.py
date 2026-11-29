"""Terran Advisor voice announcer for newly discovered WLED controllers.

Matches the local Qwen3-TTS + bleep + tts-player audio pipeline when present,
and degrades gracefully to afplay / system speech / silent no-op on any host.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import socket
import tempfile
from pathlib import Path

import httpx

logger = logging.getLogger("ledmap.wled.announcer")

DEFAULT_TTS_URL = "http://127.0.0.1:5002/v1/text-to-speech/terran-advisor?format=wav"
DEFAULT_TTS_RATE = 1.5


def format_name_for_speech(name: str, hostname: str = "") -> str:
    """Turn controller names like AMMO6, PERL4, wled-ammo11 into natural speech."""
    clean = (name or "").strip()
    if not clean or clean.lower() == "wled":
        clean = (hostname or "").replace(".localdomain", "").replace(".local", "")
    clean = re.sub(r"^wled[-_\s]+", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[-_]+", " ", clean)
    # Split letters/digits: AMMO6 -> AMMO 6, Perl4 -> Perl 4
    clean = re.sub(r"([A-Za-z])(\d)", r"\1 \2", clean)
    clean = re.sub(r"(\d)([A-Za-z])", r"\1 \2", clean)

    # Normalize ALL-CAPS or all-lowercase words (>= 3 chars) to Title Case for clean speech & UI display
    def _norm_word(m: re.Match[str]) -> str:
        w = m.group(0)
        if (w.isupper() or w.islower()) and len(w) >= 3:
            return w.capitalize()
        return w

    clean = re.sub(r"[A-Za-z]+", _norm_word, clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean or "Unknown controller"


def _default_muted() -> bool:
    raw = os.environ.get("LEDMAP_MUTE_TTS", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return "PYTEST_CURRENT_TEST" in os.environ


class WLEDAnnouncer:
    """Serialized async TTS announcer with Terran Advisor bleep + local fallbacks."""

    def __init__(
        self,
        *,
        tts_url: str | None = None,
        bleep_path: str | None = None,
        player_sock: str | None = None,
        playback_rate: float | None = None,
        muted: bool | None = None,
    ) -> None:
        home = Path.home()
        self.tts_url = tts_url if tts_url is not None else os.environ.get("LEDMAP_TTS_URL", DEFAULT_TTS_URL)
        self.bleep_path = (
            bleep_path
            if bleep_path is not None
            else os.environ.get(
                "LEDMAP_TTS_BLEEP_PATH",
                str(home / ".claude" / "custom" / "sounds" / "terran_advisor_bleep.mp3"),
            )
        )
        self.player_sock = (
            player_sock
            if player_sock is not None
            else os.environ.get(
                "LEDMAP_TTS_PLAYER_SOCK",
                str(home / ".claude" / "custom" / "tts-player" / "player.sock"),
            )
        )
        if playback_rate is not None:
            self.playback_rate = float(playback_rate)
        else:
            try:
                self.playback_rate = float(os.environ.get("LEDMAP_TTS_RATE", str(DEFAULT_TTS_RATE)))
            except ValueError:
                self.playback_rate = DEFAULT_TTS_RATE
        self.muted = _default_muted() if muted is None else bool(muted)

        self._queue: asyncio.Queue[str] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        if self._running:
            return
        self._queue = asyncio.Queue()
        self._running = True
        active_loop = loop or asyncio.get_running_loop()
        self._worker_task = active_loop.create_task(self._worker(), name="wled-announcer")

    async def stop(self) -> None:
        self._running = False
        task = self._worker_task
        self._worker_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._queue = None

    def enqueue(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned or self.muted:
            return
        if self._queue is not None and self._running:
            self._queue.put_nowait(cleaned)

    def _resolve_spoken_name(self, name: str, ip: str = "", hostname: str = "") -> str:
        resolved_host = hostname
        if not resolved_host and ip and (not name or name.strip().lower() == "wled"):
            try:
                resolved_host = socket.gethostbyaddr(ip)[0]
            except Exception:
                resolved_host = ""
        return format_name_for_speech(name, resolved_host)

    def announce_controller(self, name: str, ip: str = "", hostname: str = "") -> str:
        spoken = self._resolve_spoken_name(name, ip=ip, hostname=hostname)
        self.enqueue(f"{spoken} online.")
        return spoken

    def announce_controller_offline(self, name: str, ip: str = "", hostname: str = "") -> str:
        spoken = self._resolve_spoken_name(name, ip=ip, hostname=hostname)
        self.enqueue(f"{spoken} offline.")
        return spoken

    async def _play_clip(self, path: str, volume: float = 1.0, rate: float = 1.0) -> bool:
        if self.player_sock and os.path.exists(self.player_sock):
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(self.player_sock), timeout=2.0
                )
                writer.write(f"{path}\t{volume}\t{rate}\n".encode("utf-8"))
                await writer.drain()
                reply = (
                    (await asyncio.wait_for(reader.readline(), timeout=2.0))
                    .decode("utf-8", errors="replace")
                    .strip()
                )
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
                if reply == "ok":
                    return True
                logger.debug("tts-player reply=%r; falling back to local audio player", reply)
            except Exception as exc:
                logger.debug("tts-player socket unavailable (%r); falling back to local audio player", exc)

        afplay = shutil.which("afplay")
        if afplay:
            cmd = [afplay, "-v", str(volume)]
            if abs(rate - 1.0) > 1e-3:
                cmd += ["--rate", str(rate)]
            cmd.append(path)
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
            )
            await proc.wait()
            return proc.returncode == 0

        for player in ("paplay", "aplay"):
            exe = shutil.which(player)
            if exe:
                proc = await asyncio.create_subprocess_exec(
                    exe, path, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
                )
                await proc.wait()
                return proc.returncode == 0
        return False

    async def _speak_system_fallback(self, text: str) -> bool:
        for cmd in (
            ("say", text),
            ("spd-say", text),
            ("espeak-ng", text),
            ("espeak", text),
        ):
            exe = shutil.which(cmd[0])
            if exe:
                proc = await asyncio.create_subprocess_exec(
                    exe, *cmd[1:], stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
                )
                await proc.wait()
                return proc.returncode == 0
        return False

    async def speak_once(self, text: str, client: httpx.AsyncClient | None = None) -> bool:
        if self.muted or not text.strip():
            return False

        wav_path: str | None = None
        try:
            if self.tts_url:
                if client is None:
                    async with httpx.AsyncClient(timeout=20.0) as tmp_client:
                        resp = await tmp_client.post(self.tts_url, json={"text": text})
                else:
                    resp = await client.post(self.tts_url, json={"text": text})
                resp.raise_for_status()
                if resp.content:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                        f.write(resp.content)
                        wav_path = f.name
                    if self.bleep_path and os.path.isfile(self.bleep_path):
                        await self._play_clip(self.bleep_path, volume=1.0, rate=1.0)
                    played = await self._play_clip(wav_path, volume=1.0, rate=self.playback_rate)
                    if played:
                        return True
        except Exception as exc:
            logger.debug("Local TTS unavailable (%r); falling back to system speech", exc)
        finally:
            if wav_path:
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

        return await self._speak_system_fallback(text)

    async def _worker(self) -> None:
        assert self._queue is not None
        async with httpx.AsyncClient(timeout=20.0) as client:
            while self._running:
                text = await self._queue.get()
                try:
                    logger.info("WLED voice announcement: %s", text)
                    await self.speak_once(text, client=client)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Announcement failed for %r: %r", text, exc)
                finally:
                    self._queue.task_done()
