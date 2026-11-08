"""Kindred: a digital-human conversation companion for people living with dementia.

The package is split by responsibility:

- `kindred.capture`: camera and microphone devices, file sources, voice activity detection
- `kindred.perception`: face tracking (MediaPipe), voice features, speech recognition
- `kindred.dialogue`: life-story profile, dementia-aware conversation policy, LLM backends
- `kindred.analysis`: language, affect and session-level markers
- `kindred.avatar`: photo-to-rig builder, blendshapes, glTF export, animation, speech output
- `kindred.bridge`: WebSocket protocol that drives a real-time game engine client
- `kindred.storage`: MongoDB schemas, repositories, GridFS media, field encryption
- `kindred.reports` / `kindred.docsgen`: generated caregiver reports and technical docs
"""

__version__ = "0.1.0"
