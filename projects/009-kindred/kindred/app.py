"""A live session: camera, microphone, companion, avatar and engine bridge.

Threads:

- video: camera -> MediaPipe -> face features (and, in puppet mode, the avatar's face)
- audio: microphone -> voice activity detection -> queue of utterances
- dialogue: utterance -> Whisper -> analysis -> companion -> speech + lip-sync
- typed input (optional): keyboard lines stand in for speech
- main: the preview window (or a wait loop when headless)

The engine bridge runs alongside on its own asyncio thread, so a Godot,
Unity or Unreal client can connect at any time and render the same avatar.
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from datetime import timedelta

import cv2
import numpy as np

from kindred.avatar.animator import Animator
from kindred.avatar.gltf import export_glb
from kindred.avatar.render import render
from kindred.avatar.rig import FaceRig
from kindred.avatar.speech import Pyttsx3Speaker, TextOnlySpeaker
from kindred.bridge.server import EngineBridge
from kindred.capture.sources import CameraSource, MicrophoneSource
from kindred.capture.vad import Segmenter
from kindred.config import Settings
from kindred.dialogue.backends import choose
from kindred.dialogue.companion import Companion
from kindred.domain import Avatar, Mode, Person, utcnow
from kindred.perception.asr import ScriptedTranscriber, WhisperTranscriber
from kindred.pipeline import ConversationPipeline
from kindred.storage.store import MongoStore

log = logging.getLogger(__name__)


class LiveSession:
    def __init__(self, settings: Settings, store: MongoStore, resident: Person, rig: FaceRig, avatar: Avatar | None,
                 mode: Mode = Mode.COMPANION, camera: int | None = 0, microphone: int | str | None = None,
                 use_mic: bool = True, typed: bool = False, preview: bool = True, voice: bool = True):
        self.settings = settings
        self.store = store
        self.rig = rig
        self.mode = mode
        self.preview = preview
        self.typed = typed
        self.stop = threading.Event()
        self.animator = Animator()
        self.camera = CameraSource(camera) if camera is not None else None
        self.mic = MicrophoneSource(microphone, settings.sample_rate) if use_mic else None
        self.transcriber = WhisperTranscriber(settings.asr_model, settings.asr_device) if use_mic else ScriptedTranscriber()
        speaker = Pyttsx3Speaker() if voice else TextOnlySpeaker()
        backend = choose(settings.llm_backend, settings.llm_url, settings.llm_model, settings.llm_key)
        companion = Companion(resident, backend) if mode == Mode.COMPANION else None
        devices = {"camera": self.camera.describe() if self.camera else None,
                   "microphone": self.mic.describe() if self.mic else None}
        session = store.start_session(resident, avatar, mode, devices=devices,
                                      backend=backend.name if companion else "puppet")
        self.bridge = EngineBridge(self.animator, rig.name, export_glb(rig), rig.blendshape_names,
                                   settings.bridge_host, settings.bridge_port, settings.pose_rate_hz)
        self.pipeline = ConversationPipeline(store, session, companion, speaker, self.animator, self.transcriber,
                                             bridge=self.bridge, play_audio=voice, sample_rate=settings.sample_rate)
        self.segments: queue.Queue = queue.Queue()
        self.last_frame: np.ndarray | None = None
        self.last_activity = time.monotonic()

    # ------------------------------------------------------------------ threads
    def _video_loop(self) -> None:
        from kindred.perception.face import FaceAnalyzer

        with FaceAnalyzer(video=True) as analyzer:
            for frame, ms in self.camera:
                if self.stop.is_set():
                    break
                obs = analyzer.analyze(frame, ms)
                self.pipeline.handle_face(obs.to_frame(utcnow(), self.pipeline.session.id))
                if self.mode == Mode.PUPPET and obs.present:
                    self.animator.puppet(obs.rig_weights(), obs.head)
                self.last_frame = frame

    def _audio_loop(self) -> None:
        s = self.settings
        segmenter = Segmenter(s.sample_rate, s.vad_threshold_db, s.vad_hangover_ms, s.vad_min_speech_ms)
        t0 = utcnow()
        for block in self.mic.blocks():
            if self.stop.is_set():
                break
            # Do not listen to ourselves: mute while the avatar is talking.
            self.mic.muted = self.animator.speaking
            segment = segmenter.feed(block)
            if segment is not None:
                self.segments.put(("audio", segment.audio, t0 + timedelta(seconds=segment.start_s),
                                   t0 + timedelta(seconds=segment.end_s)))

    def _dialogue_loop(self) -> None:
        if self.pipeline.companion is not None:
            self.bridge.state("speaking")
            self.pipeline.greet()
        while not self.stop.is_set():
            try:
                item = self.segments.get(timeout=0.5)
            except queue.Empty:
                quiet = time.monotonic() - self.last_activity
                if (self.pipeline.companion is not None and quiet > self.settings.silence_prompt_s
                        and not self.animator.speaking):
                    self.pipeline.nudge()
                    self.last_activity = time.monotonic()
                elif not self.animator.speaking:
                    self.bridge.state("listening", self.mode.value)
                continue
            self.last_activity = time.monotonic()
            if item[0] == "text":
                record = self.pipeline.handle_text(item[1], utcnow())
            else:
                _, audio, start, end = item
                record = self.pipeline.handle_speech(audio, start, end)
            if record:
                print(f"\n  resident: {record.resident.text}")
                if record.reply:
                    print(f"  {self.pipeline.companion.name}: {record.reply.text}")
                if record.alert_kind:
                    print(f"  ! caregiver alert: {record.alert_kind}")

    def _typed_loop(self) -> None:
        print("Type what the resident says and press Enter (empty line or Ctrl+C to end).")
        for line in sys.stdin:
            if self.stop.is_set() or not line.strip():
                break
            self.segments.put(("text", line.strip()))
        self.stop.set()

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        self.bridge.start()
        print(f"Engine bridge listening on {self.bridge.url}")
        threads = [threading.Thread(target=self._dialogue_loop, daemon=True, name="dialogue")]
        if self.camera:
            threads.append(threading.Thread(target=self._video_loop, daemon=True, name="video"))
        if self.mic:
            threads.append(threading.Thread(target=self._audio_loop, daemon=True, name="audio"))
        if self.typed:
            threads.append(threading.Thread(target=self._typed_loop, daemon=True, name="typed"))
        for t in threads:
            t.start()
        try:
            if self.preview:
                self._preview_loop()
            else:
                while not self.stop.is_set():
                    time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def _preview_loop(self) -> None:
        title = "Kindred (q to end)"
        while not self.stop.is_set():
            pose = self.animator.pose()
            frame = cv2.cvtColor(render(self.rig, pose.weights, pose.head, size=(480, 540)), cv2.COLOR_RGB2BGR)
            if self.last_frame is not None:
                thumb = cv2.resize(self.last_frame, (160, 120))
                frame[-130:-10, -170:-10] = thumb
            cv2.imshow(title, frame)
            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                break
        self.stop.set()
        cv2.destroyAllWindows()

    def close(self) -> None:
        self.stop.set()
        summary = self.pipeline.finish()
        if self.camera:
            self.camera.close()
        if self.mic:
            self.mic.close()
        self.bridge.stop()
        print(f"\nSession saved: {self.pipeline.session.id} "
              f"({summary.resident_turns} resident turns, {summary.duration_s / 60:.1f} min)")
