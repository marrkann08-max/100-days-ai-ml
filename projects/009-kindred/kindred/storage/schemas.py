"""MongoDB collection specifications: validators, indexes and retention.

This module is the single source of truth for the data model. `MongoStore.init`
applies it to the database, and `kindred.docsgen` renders it into
``docs/data-model.md``, so the documentation cannot drift from what the database
actually enforces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kindred.domain import Mode, Role, Scope, Speaker

OBJECT_ID = {"bsonType": "objectId"}
DATE = {"bsonType": "date"}


def _prop(bson_type, description, **extra):
    return {"bsonType": bson_type, "description": description, **extra}


@dataclass(frozen=True)
class Index:
    keys: tuple[tuple[str, int], ...]
    name: str
    purpose: str
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CollectionSpec:
    name: str
    purpose: str
    validator: dict | None = None
    indexes: tuple[Index, ...] = ()
    timeseries: dict | None = None
    retention_setting: str | None = None   # Settings field holding the TTL in days

    @property
    def enforced(self) -> bool:
        """Whether MongoDB enforces the validator. Time-series collections do not
        accept validators, so their schema is enforced by the application
        (`kindred.domain.FaceFrame`) and documented here."""
        return self.validator is not None and self.timeseries is None


PERSONS = CollectionSpec(
    name="persons",
    purpose="Residents, family members and caregivers. Names are pseudonyms; the life "
            "story holds the long-term memories the companion may talk about.",
    validator={"$jsonSchema": {
        "bsonType": "object",
        "required": ["role", "display_name", "created_at"],
        "properties": {
            "role": {"enum": [r.value for r in Role], "description": "resident, family or caregiver"},
            "display_name": _prop("string", "pseudonym used in reports and logs", minLength=1),
            "life_story": _prop("object", "reminiscence profile: hometown, occupation, family, "
                                          "interests, music, pets, topics to avoid"),
            "created_at": _prop("date", "when the record was created"),
        },
    }},
    indexes=(Index((("role", 1),), "by_role", "list residents for the caregiver dashboard"),),
)

CONSENTS = CollectionSpec(
    name="consents",
    purpose="Append-only consent decisions. Storage checks the latest active record "
            "before writing transcripts, audio, video or face features.",
    validator={"$jsonSchema": {
        "bsonType": "object",
        "required": ["person_id", "granted_by", "scopes", "granted_at"],
        "properties": {
            "person_id": {**OBJECT_ID, "description": "the person the decision is about"},
            "granted_by": _prop("string", "'self' or the substitute decision-maker's relationship"),
            "scopes": {"bsonType": "array", "description": "what is permitted",
                       "items": {"enum": [s.value for s in Scope]}, "uniqueItems": True},
            "granted_at": _prop("date", "when consent was given"),
            "expires_at": {"bsonType": ["date", "null"], "description": "optional end date for review"},
            "withdrawn_at": {"bsonType": ["date", "null"], "description": "set when consent is withdrawn"},
            "note": _prop("string", "free-text context, e.g. who witnessed it"),
        },
    }},
    indexes=(Index((("person_id", 1), ("granted_at", -1)), "latest_per_person",
                   "find the current decision for a person"),),
)

AVATARS = CollectionSpec(
    name="avatars",
    purpose="Digital-human rigs. The glTF binary lives in GridFS; a photo avatar must "
            "reference a person who granted the 'likeness' scope.",
    validator={"$jsonSchema": {
        "bsonType": "object",
        "required": ["name", "source", "glb_file_id", "blendshapes", "created_at"],
        "properties": {
            "name": _prop("string", "label shown to operators"),
            "source": {"enum": ["canonical", "photo"], "description": "built-in face or a real person's photo"},
            "person_id": {"bsonType": ["objectId", "null"], "description": "whose likeness this is"},
            "glb_file_id": {**OBJECT_ID, "description": "GridFS id of the .glb rig"},
            "blendshapes": {"bsonType": "array", "items": {"bsonType": "string"},
                            "description": "morph-target names, ARKit naming"},
            "photo_file_id": {"bsonType": ["objectId", "null"], "description": "GridFS id of the source photo"},
            "landmarks": {"bsonType": ["array", "null"], "description": "468 normalised landmarks of the photo"},
            "created_at": _prop("date", "build time"),
        },
    }},
)

SESSIONS = CollectionSpec(
    name="sessions",
    purpose="One conversation. Holds a snapshot of the consent scopes in force when it "
            "started and, after analysis, an embedded summary used for trends.",
    validator={"$jsonSchema": {
        "bsonType": "object",
        "required": ["resident_id", "mode", "started_at", "consent_scopes"],
        "properties": {
            "resident_id": {**OBJECT_ID, "description": "the resident"},
            "avatar_id": {"bsonType": ["objectId", "null"], "description": "avatar used"},
            "mode": {"enum": [m.value for m in Mode], "description": "companion (AI) or puppet (live person)"},
            "started_at": _prop("date", "start time"),
            "ended_at": {"bsonType": ["date", "null"], "description": "end time"},
            "consent_scopes": {"bsonType": "array", "items": {"enum": [s.value for s in Scope]},
                               "description": "scopes in force at the start"},
            "devices": _prop("object", "camera and microphone used"),
            "backend": _prop("string", "conversation backend: the language model's name, or offline"),
            "synthetic": _prop("bool", "true for generated demo data"),
            "summary": {"bsonType": ["object", "null"], "description": "SessionSummary after analysis"},
        },
    }},
    indexes=(Index((("resident_id", 1), ("started_at", -1)), "resident_timeline",
                   "a resident's sessions, newest first; feeds the trend pipeline"),),
)

UTTERANCES = CollectionSpec(
    name="utterances",
    purpose="Turns of speech with voice, language and affect features. The transcript "
            "is encrypted with a field key; features stay queryable.",
    validator={"$jsonSchema": {
        "bsonType": "object",
        "required": ["session_id", "speaker", "t_start", "t_end"],
        "properties": {
            "session_id": {**OBJECT_ID, "description": "parent session"},
            "speaker": {"enum": [s.value for s in Speaker], "description": "resident, avatar or operator"},
            "t_start": _prop("date", "speech start"),
            "t_end": _prop("date", "speech end"),
            "text_enc": {"bsonType": ["binData", "null"],
                         "description": "Fernet-encrypted transcript; null without the transcripts scope"},
            "voice": _prop("object", "duration, loudness, pitch, pause ratio, speech rate"),
            "language": _prop("object", "word count, type-token ratio, fillers, vague words, repetition"),
            "affect": _prop("object", "text valence, distress flag, facial smile during the turn"),
            "topic": _prop("string", "topic label from the conversation model"),
            "audio_file_id": {"bsonType": ["objectId", "null"], "description": "GridFS audio clip, if consented"},
            "expires_at": {"bsonType": ["date", "null"], "description": "TTL: deleted after this time"},
        },
    }},
    indexes=(
        Index((("session_id", 1), ("t_start", 1)), "session_order", "replay a session in order"),
        Index((("expires_at", 1),), "ttl", "retention: MongoDB deletes expired turns",
              {"expireAfterSeconds": 0}),
    ),
    retention_setting="transcript_retention_days",
)

FACE_FRAMES = CollectionSpec(
    name="face_frames",
    purpose="Facial features sampled from the camera (blendshapes, head pose, presence). "
            "A time-series collection: compact storage and fast windowed aggregation.",
    timeseries={"timeField": "ts", "metaField": "meta", "granularity": "seconds"},
    validator={"$jsonSchema": {
        "bsonType": "object",
        "required": ["ts", "meta", "present"],
        "properties": {
            "ts": _prop("date", "capture time"),
            "meta": {"bsonType": "object", "required": ["session_id"],
                     "description": "series key: {session_id}"},
            "present": _prop("bool", "a face was detected"),
            "bs": _prop("object", "selected ARKit blendshape weights, 0..1"),
            "head": {"bsonType": "array", "description": "yaw, pitch, roll in degrees"},
            "gaze": _prop("bool", "looking roughly at the screen"),
        },
    }},
    retention_setting="face_retention_days",
)

ALERTS = CollectionSpec(
    name="alerts",
    purpose="Events a caregiver should see: distress, explicit requests for help, or "
            "long unresponsiveness.",
    validator={"$jsonSchema": {
        "bsonType": "object",
        "required": ["session_id", "kind", "message", "ts", "acknowledged"],
        "properties": {
            "session_id": {**OBJECT_ID, "description": "session that raised it"},
            "kind": {"enum": ["distress", "help_request", "no_response"], "description": "category"},
            "message": _prop("string", "what happened, without the transcript"),
            "ts": _prop("date", "when"),
            "acknowledged": _prop("bool", "a caregiver has seen it"),
        },
    }},
    indexes=(Index((("acknowledged", 1), ("ts", -1)), "open_alerts", "unacknowledged alerts first",
                   {"partialFilterExpression": {"acknowledged": False}}),),
)

ALL = (PERSONS, CONSENTS, AVATARS, SESSIONS, UTTERANCES, FACE_FRAMES, ALERTS)

MEDIA_BUCKET = "media"
MEDIA_PURPOSE = ("GridFS bucket for binary media: audio clips (WAV), video clips (MP4) and "
                 "avatar rigs (GLB). Metadata records the session, kind and expiry; "
                 "`kindred retention` purges expired files.")
