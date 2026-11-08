# Day 009: Kindred

A **digital-human conversation companion for people living with dementia**. A friendly face on a screen
listens, talks about the person's own life story, notices how they seem to feel, alerts staff when someone is
distressed, and keeps a private, consented record that the care team can learn from over weeks.

It is a working prototype of the whole loop:

- **camera and microphone capture** from locally connected devices;
- **AI analysis**: face tracking, speech recognition, voice, language and affect markers;
- **conversation** that follows dementia communication guidelines;
- a **digital human** that can be built from a photo of a real person, exported to glTF and driven live in a
  **game engine** (Godot client included; Unity and Unreal documented);
- **MongoDB** storage designed for later analysis, with consent, encryption and retention built in;
- **generated documentation and reports**.

![The companion during a demo conversation](docs/images/conversation.png)

## At a glance

- **Digital human from one photo.** MediaPipe finds 468 3D landmarks; they become the mesh, the photo becomes the
  texture, and 12 ARKit-named blendshapes are computed from the geometry. It exports as standard glTF with morph
  targets that Godot, Unity, Unreal and Blender all load.
- **Two ways to drive it.** *Companion mode*: the AI speaks, with lip-sync driven by the audio. *Puppet mode*: a
  real person's face, tracked by webcam, drives the avatar live.
- **Conversation that follows the guidelines.** Short sentences, one question at a time, never correcting or
  quizzing memory, patient answers to repeated questions, gentle orientation ("Today is Monday"), reminiscence from
  the life story. Enforced by a tested post-filter, not just a prompt.
- **Safety without the model.** Help requests, falls, pain and distress raise caregiver alerts through
  deterministic rules, so they work even if the language model is offline or wrong.
- **Storage built for research and for privacy.** Seven validated collections, a time-series collection for face
  features, GridFS for media, aggregation pipelines for weekly trends, per-scope consent checked on every write,
  encrypted transcripts, and automatic expiry.
- **Runs without hardware.** `python -m kindred demo` simulates six weeks of sessions in under a minute and writes
  a caregiver report and an avatar video. All demo data is synthetic and flagged.
- **74 automated tests**, including a real MongoDB, a real WebSocket engine session and a glTF round-trip.

![Twelve blendshapes computed from geometry](docs/images/expressions.png)

## How this maps to the role

| What the SMART Centre project needs | Where it lives |
|---|---|
| **Digital-human representation of a live person** | `kindred/avatar/rig.py`: `FaceRig.from_photo` reconstructs a person's face from one photo (needs their `likeness` consent); `FaceRig.canonical` is a stylised default. `blendshapes.py` computes 12 expressions from geometry. |
| **Collect camera and audio from the speaker** | `kindred/capture/`: device discovery (OpenCV, PortAudio), camera, microphone and file sources behind one interface, voice activity detection tuned for older speakers' pauses. `python -m kindred devices` lists hardware. |
| **Use the data for AI analysis and output** | `kindred/perception/` (MediaPipe face landmarks, blendshapes and head pose; faster-whisper speech recognition; pitch, pauses and rate), `kindred/analysis/` (fillers, word-finding, repetition, lexical diversity, text and facial affect, distress), `kindred/dialogue/` (any language model behind a chat-completions HTTP endpoint, with structured JSON output and an offline fallback), `kindred/avatar/speech.py` (speech and lip-sync). |
| **Storage of all collected data for later analysis** | `kindred/storage/`: schemas with validators, repositories, GridFS media, time-series face data, aggregation pipelines for trends and engagement, field encryption, TTL retention, consent gating, pseudonymous research export. |
| **Object-oriented programming** | Abstract interfaces with swappable implementations (`VideoSource`, `AudioSource`, `Transcriber`, `ConversationBackend`, `Speaker`), a generic `Repository[T]`, dataclass domain records with document mapping. See [architecture.md](docs/architecture.md#layers-and-their-seams). |
| **Python** | The whole system: typed, standard library `unittest`, one dependency per job. |
| **MongoDB and NoSQL** | [docs/data-model.md](docs/data-model.md), generated from `kindred/storage/schemas.py`. |
| **AI expertise** | Face tracking, speech recognition, affect fusion, an LLM with a JSON schema and server-side fallback, prompt caching, and safety rules that do not depend on the model. |
| **Technical documentation and generation** | `python -m kindred docs` generates the data model, protocol and CLI references (and an HTML API reference) from code, checked by CI. `kindred/reports.py` generates caregiver reports with charts from the database. Hand-written: [architecture](docs/architecture.md), [ethics and privacy](docs/ethics-and-privacy.md), [engine integration](docs/engine-integration.md). |
| **Real-time game engines** (nice to have) | `engine/godot/`: a Godot 4 client that loads the rig at runtime and animates morph targets from the 30 Hz WebSocket stream. Unity and Unreal steps in [engine-integration.md](docs/engine-integration.md). |
| **Video and audio from locally connected devices** (nice to have) | `CameraSource` (DirectShow / V4L2 / AVFoundation), `MicrophoneSource` (PortAudio callback with self-muting while the avatar speaks). |

## Run it

Needs Python 3.12+ and Docker (for MongoDB). On Windows:

```powershell
cd projects\009-kindred
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
docker compose up -d                                   # MongoDB on localhost only
.venv\Scripts\python -m kindred init-db
.venv\Scripts\python -m unittest discover -s . -p "test_*.py" -t .   # 82 tests
.venv\Scripts\python -m kindred doctor                  # checks packages, MongoDB, camera, mic, speaker and the model
```

**No hardware needed:**

```powershell
.venv\Scripts\python -m kindred demo        # 6 weeks of synthetic sessions -> output/ report, video, .glb
```

**Live, with a webcam and microphone:**

```powershell
.venv\Scripts\python -m kindred devices                                      # find your camera and mic
.venv\Scripts\python -m kindred enroll --name "Resident B" --life-story story.json `
    --granted-by "daughter, attorney for personal care" --scopes transcripts face_features analysis
.venv\Scripts\python -m kindred run --resident <id>                          # talk to the companion
.venv\Scripts\python -m kindred run --resident <id> --no-mic --type          # type instead of speaking
.venv\Scripts\python -m kindred run --resident <id> --mode puppet            # your face drives the avatar
.venv\Scripts\python -m kindred sessions --real-only                         # recent sessions: length, turns, mood, distress
.venv\Scripts\python -m kindred report <session id>
```

The first live run downloads the MediaPipe face model (4 MB) and the Whisper `base.en` model (about 140 MB).
Conversations use a language model when one is configured: set `KINDRED_LLM_URL` to any chat-completions
endpoint (a hosted model or a local server), plus `KINDRED_LLM_MODEL` and, if needed, `KINDRED_LLM_KEY`.
Without one, the offline backend answers.

**A real person's likeness** (only with their consent):

```powershell
.venv\Scripts\python -m kindred enroll --name "Family A" --role family --scopes likeness
.venv\Scripts\python -m kindred build-avatar --photo anna.jpg --person <id> --name anna --preview
.venv\Scripts\python -m kindred run --resident <id> --avatar <avatar id>
```

**In a game engine:** start a session (or `python -m kindred serve-avatar`), open `engine/godot` in Godot 4.3+
and press Play. See [engine-integration.md](docs/engine-integration.md).

## What the care team sees

`python -m kindred report` writes a Markdown report from the database: a plain-language summary, a measures table,
mood through the conversation, alerts, the transcript (if consented), weekly trends and the topics that tend to
bring a smile. These charts come from the synthetic demo:

![Mood and smile through one conversation (synthetic)](docs/images/report-mood.png)

![Week-by-week trends across six synthetic sessions](docs/images/report-trends.png)

## Design decisions

- **Engine-agnostic avatar.** Python streams weights; the engine renders. glTF morph targets with ARKit names
  are the most portable contract between the two, and the same names come out of MediaPipe, so puppeteering
  needs no retargeting.
- **Policy as code.** Prompts are suggestions; the post-filter is a guarantee. Each communication rule has a test.
- **Fail toward the person.** API errors, refusals and malformed replies fall back to the offline backend for
  that turn, so the resident always gets a warm answer.
- **Consent at the storage boundary.** Repositories check scopes themselves, so no caller can store data it is
  not allowed to.
- **Older speakers pause.** The voice-activity detector waits 700 ms of silence before ending a turn and adapts
  to room noise, so the companion does not interrupt someone finding their words.

## Limitations

This is a research prototype, not a medical device, and nothing here has been validated clinically. Whisper and
the affect lexicons are less accurate for older, softer or accented speech; reduced facial expression does not
mean low mood. The photo avatar is a 2.5D face mesh with a flat backdrop, convincing from the front but not from
the side. A photoreal next step is to drive a MetaHuman (Unreal) or a parametric head model such as FLAME
with the same ARKit weights. See [ethics-and-privacy.md](docs/ethics-and-privacy.md) for the open questions a
real deployment must answer first, including when it is acceptable to use a real person's likeness.

## Repository layout

```text
kindred/
├── capture/      devices, camera/mic/file sources, voice activity detection
├── perception/   MediaPipe face analysis, voice features, Whisper speech recognition
├── analysis/     language markers, affect and distress, session summaries
├── dialogue/     conversation policy, language-model and offline backends, companion
├── avatar/       rig from photo or canonical mesh, blendshapes, renderer, glTF export, animator, speech
├── bridge/       WebSocket protocol and server for engine clients
├── storage/      MongoDB schemas, repositories, GridFS, field encryption
├── pipeline.py   where perception, dialogue, avatar and storage meet
├── app.py        live session (threads, preview window)
├── demo.py       hardware-free synthetic sessions
├── reports.py    caregiver reports
├── docsgen.py    generated reference docs
└── cli.py        python -m kindred ...
engine/godot/     Godot 4 client
docs/             architecture, ethics, engine guide, generated references, images
tests/            74 tests (unit, MongoDB integration, WebSocket, glTF)
assets/           MediaPipe canonical face model (Apache 2.0)
```

The canonical face mesh in `assets/` is from Google's MediaPipe project, under the Apache License 2.0.
