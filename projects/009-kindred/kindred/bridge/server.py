"""WebSocket server that streams the avatar to game-engine clients.

It runs its own asyncio loop on a background thread, so the rest of the
system (capture threads, dialogue) can call ``publish`` from ordinary code.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import threading
from typing import Callable

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from kindred.avatar.animator import Animator
from kindred.bridge import protocol as P

log = logging.getLogger(__name__)


class EngineBridge:
    def __init__(self, animator: Animator, avatar_name: str, glb: bytes, blendshapes: list[str],
                 host: str = "127.0.0.1", port: int = 8765, rate_hz: int = 30,
                 on_message: Callable[[P.Message], None] | None = None):
        self.animator = animator
        self.host, self.port, self.rate_hz = host, port, rate_hz
        self.on_message = on_message
        self.hello = P.Hello(avatar=avatar_name, blendshapes=blendshapes, pose_rate_hz=rate_hz)
        self.asset = P.AvatarAsset(name=avatar_name, glb_base64=base64.b64encode(glb).decode("ascii"))
        self.clients: set[ServerConnection] = set()
        self.ready_clients: list[P.Ready] = []
        self._caption: P.Caption | None = None
        self._state = P.State()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._stop: asyncio.Event | None = None

    # ----------------------------------------------------------------- public API
    def start(self) -> "EngineBridge":
        self._thread = threading.Thread(target=self._run, name="engine-bridge", daemon=True)
        self._thread.start()
        if not self._started.wait(5):
            raise RuntimeError("engine bridge did not start")
        return self

    def stop(self) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=5)

    def publish(self, message: P.Message) -> None:
        if isinstance(message, P.Caption):
            self._caption = message
        elif isinstance(message, P.State):
            self._state = message
        if self._loop:
            self._loop.call_soon_threadsafe(lambda: self._loop.create_task(self._broadcast(message.encode())))

    def caption(self, speaker: str, text: str) -> None:
        self.publish(P.Caption(speaker=speaker, text=text))

    def state(self, state: str, mode: str = "companion") -> None:
        self.publish(P.State(state=state, mode=mode))

    @property
    def url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    # ----------------------------------------------------------------- internals
    def _run(self) -> None:
        asyncio.run(self._main())

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with serve(self._handle, self.host, self.port, max_size=2 ** 24):
            self._started.set()
            ticker = asyncio.create_task(self._pose_loop())
            await self._stop.wait()
            ticker.cancel()

    async def _handle(self, ws: ServerConnection) -> None:
        self.clients.add(ws)
        try:
            await ws.send(self.hello.encode())
            await ws.send(self.asset.encode())
            await ws.send(self._state.encode())
            if self._caption:
                await ws.send(self._caption.encode())
            async for raw in ws:
                try:
                    msg = P.decode(raw)
                except P.ProtocolError as exc:
                    log.warning("ignored message from engine: %s", exc)
                    continue
                if isinstance(msg, P.Ready):
                    self.ready_clients.append(msg)
                    log.info("engine ready: %s %s with %d morph targets", msg.engine, msg.version, msg.morph_targets)
                if self.on_message:
                    self.on_message(msg)
        except ConnectionClosed:
            pass
        finally:
            self.clients.discard(ws)

    async def _broadcast(self, text: str) -> None:
        for ws in list(self.clients):
            try:
                await ws.send(text)
            except ConnectionClosed:
                self.clients.discard(ws)

    async def _pose_loop(self) -> None:
        period = 1.0 / self.rate_hz
        while True:
            if self.clients:
                await self._broadcast(P.pose_message(self.animator.pose()).encode())
            await asyncio.sleep(period)
