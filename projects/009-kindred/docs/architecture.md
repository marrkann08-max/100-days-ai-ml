# Architecture

Kindred is split along one line: **Python owns perception, dialogue and storage; a real-time engine owns rendering.**
The two talk over a small WebSocket protocol ([protocol.md](protocol.md)), and the avatar travels as a standard glTF file,
so the renderer can be the bundled Godot client, Unity, Unreal, or the built-in OpenCV preview.

```mermaid
flowchart LR
    subgraph Devices
        cam[Camera]
        mic[Microphone]
        spk[Speaker]
    end
    subgraph Perception
        face[FaceAnalyzer<br/>MediaPipe: landmarks,<br/>52 blendshapes, head pose]
        vad[Segmenter<br/>voice activity]
        asr[Transcriber<br/>faster-whisper]
        voice[Voice features<br/>rate, pauses, pitch]
    end
    subgraph Understanding
        lang[Language markers<br/>fillers, vague words,<br/>repetition, MATTR]
        aff[Affect<br/>text + face valence,<br/>distress, help]
    end
    subgraph Dialogue
        comp[Companion<br/>policy + post-filter]
        llm[Language-model backend<br/>structured output]
        off[Offline backend<br/>life-story rules]
    end
    subgraph Avatar
        anim[Animator<br/>idle, mood, lip-sync,<br/>nod, puppet]
        tts[Speaker<br/>OS voices]
        rig[FaceRig<br/>468-vertex mesh,<br/>12 blendshapes]
    end
    subgraph Storage[MongoDB]
        col[(persons, consents,<br/>sessions, utterances,<br/>face_frames, alerts)]
        gfs[(GridFS media)]
    end
    engine[Game engine client<br/>Godot / Unity / Unreal]
    report[Caregiver report<br/>+ generated docs]

    cam --> face --> aff
    face -. puppet mode .-> anim
    mic --> vad --> asr --> lang --> comp
    vad --> voice
    aff --> comp
    comp <--> llm
    comp <--> off
    comp --> tts --> spk
    tts --> anim
    anim -- pose 30 Hz --> engine
    rig -- glTF --> engine
    face & voice & lang & aff & comp --> col
    vad --> gfs
    col --> report
```

## Layers and their seams

Every layer depends on an interface, never on a concrete device or service. That is what lets the
whole system run in tests, in the hardware-free demo, and live on a laptop with the same code.

| Interface | Implementations | Why the seam matters |
|---|---|---|
| `VideoSource` | `CameraSource`, `VideoFileSource` | replay recorded sessions for analysis |
| `AudioSource` | `MicrophoneSource`, `ArraySource` (WAV, synthetic) | deterministic tests of turn-taking |
| `Transcriber` | `WhisperTranscriber`, `ScriptedTranscriber` | swap models; run without a download |
| `ConversationBackend` | `LLMBackend`, `OfflineBackend` | the resident is never left in silence if the API fails |
| `Speaker` | `Pyttsx3Speaker`, `TextOnlySpeaker` | captions-only mode for noisy rooms |
| `Repository[T]` | one per collection | consent checks live in one place |

`ConversationPipeline` (`kindred/pipeline.py`) is the single place where these meet. Live sessions and the demo
both drive it; only where audio, video and time come from differs. Every timestamp is passed in explicitly, which
is what lets the demo simulate six weeks of sessions in under a minute.

## Live session threads

| Thread | Work | Rate |
|---|---|---|
| video | camera → MediaPipe → face features (and the avatar's face in puppet mode) | camera fps |
| audio | microphone → VAD → utterance queue; muted while the avatar speaks | 30 ms blocks |
| dialogue | utterance → Whisper → analysis → companion → speech, lip-sync, storage | per turn |
| engine bridge | asyncio WebSocket server; broadcasts poses, captions, state | 30 Hz |
| main | OpenCV preview window, or a wait loop when headless | ~30 fps |

The `Animator` is the only shared mutable state on the hot path; it is guarded by a lock and every input
(`speak`, `set_mood`, `nod`, `puppet`) is a short write.

## The digital human

**Geometry.** MediaPipe's face model gives 468 3D landmarks in a fixed topology. The same topology serves two
purposes: the canonical face model is the default avatar, and the landmarks found in a photo of a real person
are that person's face mesh. The photo becomes the texture, with UVs set to where each landmark was seen.

**Expressions.** Twelve blendshapes with ARKit names are computed from the neutral geometry alone
(`kindred/avatar/blendshapes.py`):

- the jaw is a rigid rotation about a hinge near the ears, masked to the lower face;
- everything else uses scattered-data interpolation: a few landmarks get an explicit offset, others are
  pinned at zero, and the offsets spread to nearby vertices with a Gaussian falloff.

ARKit naming means MediaPipe's own blendshape scores drive the avatar directly (puppet mode), and the
same weights work for any engine rig that follows the convention.

**Mouth interior.** The triangles between the inner lips are removed and replaced by a teeth band and a dark
cavity sitting behind the lips. They carry copies of the lip offsets, so they only show when the jaw opens.

**Lip-sync.** Driven from the audio itself: loudness opens the jaw, and the spectral centroid separates rounded
vowels from spread ones. It works with any voice, including a family member's live voice.

**Liveliness.** Blinks every 2.5 to 6 s (sometimes double), breathing and slow head drift, a gentle base smile,
a nod after the resident finishes speaking, and an expression that mirrors the mood with care rather than
copying it: sadness is met with concern, not sadness.

## Storage design

See [data-model.md](data-model.md) (generated from `kindred/storage/schemas.py`). Key choices:

- **Document model**: a session embeds its summary after analysis, so trend queries are one aggregation
  with no joins.
- **Time-series collection** for face features: compact storage, fast windowed aggregation, and built-in expiry.
- **GridFS** for audio clips, video clips and avatar rigs, with expiry metadata and a purge command.
- **Validators** on every regular collection; time-series schemas are enforced in the application
  because MongoDB does not accept validators there.
- **Field-level encryption** of transcripts with a key kept outside the database.
- **Consent snapshot** per session, checked by every repository before writing personal data.

## Documentation as code

`python -m kindred docs` regenerates [data-model.md](data-model.md), [protocol.md](protocol.md) and
[cli.md](cli.md) from the code. `--api` adds an HTML API reference from the docstrings (pdoc). A unit test and
the CI workflow fail when the committed docs differ from what the code generates.
