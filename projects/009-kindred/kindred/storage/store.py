"""MongoDB persistence: one repository per collection, plus GridFS media.

Every write that involves personal data goes through a consent check. The rule
is simple: a session records the scopes in force when it starts, and a
repository refuses to store data of a kind that is not in that snapshot.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Generic, Iterable, TypeVar

import gridfs
from bson import ObjectId
from pymongo import ASCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import CollectionInvalid

from kindred.config import Settings
from kindred.domain import (Alert, Avatar, Consent, FaceFrame, Mode, Person, Record, Scope,
                            Session, SessionSummary, Utterance, encode, expiry, utcnow)
from kindred.storage import schemas
from kindred.storage.crypto import FieldCipher

log = logging.getLogger(__name__)
R = TypeVar("R", bound=Record)


class ConsentRequired(PermissionError):
    """Raised when an operation needs a consent scope that was not granted."""


class Repository(Generic[R]):
    """Typed CRUD over one collection."""

    model: type[R]

    def __init__(self, db: Database, model: type[R]):
        self.model = model
        self.col = db[model.collection]

    def insert(self, record: R) -> R:
        doc = record.to_doc()
        record.id = self.col.insert_one(doc).inserted_id
        return record

    def get(self, record_id: ObjectId) -> R | None:
        doc = self.col.find_one({"_id": record_id})
        return self.model.from_doc(doc) if doc else None

    def find(self, query: dict | None = None, sort=None, limit: int = 0) -> list[R]:
        cursor = self.col.find(query or {})
        if sort:
            cursor = cursor.sort(sort)
        if limit:
            cursor = cursor.limit(limit)
        return [self.model.from_doc(d) for d in cursor]

    def set(self, record_id: ObjectId, **values) -> None:
        self.col.update_one({"_id": record_id}, {"$set": values})


class ConsentRepository(Repository[Consent]):
    def current(self, person_id: ObjectId, at: datetime | None = None) -> Consent | None:
        """The newest consent decision that is still in force."""
        for consent in self.find({"person_id": person_id}, sort=[("granted_at", -1)]):
            return consent if consent.active(at) else None
        return None

    def scopes(self, person_id: ObjectId) -> list[Scope]:
        consent = self.current(person_id)
        return list(consent.scopes) if consent else []

    def withdraw(self, person_id: ObjectId) -> int:
        result = self.col.update_many({"person_id": person_id, "withdrawn_at": None},
                                      {"$set": {"withdrawn_at": utcnow()}})
        return result.modified_count


class SessionRepository(Repository[Session]):
    def finish(self, session: Session, summary: SessionSummary) -> None:
        session.ended_at = session.ended_at or utcnow()
        session.summary = summary
        self.set(session.id, ended_at=session.ended_at, summary=encode(summary))

    def trends(self, resident_id: ObjectId, unit: str = "week") -> list[dict]:
        """Weekly averages of the per-session summaries (an aggregation pipeline)."""
        pipeline = [
            {"$match": {"resident_id": resident_id, "summary": {"$ne": None}}},
            {"$group": {
                "_id": {"$dateTrunc": {"date": "$started_at", "unit": unit}},
                "sessions": {"$sum": 1},
                "minutes": {"$sum": {"$divide": ["$summary.duration_s", 60]}},
                "speech_rate_wpm": {"$avg": "$summary.speech_rate_wpm"},
                "pause_ratio": {"$avg": "$summary.pause_ratio"},
                "type_token_ratio": {"$avg": "$summary.type_token_ratio"},
                "filler_rate": {"$avg": "$summary.filler_rate"},
                "repetitions": {"$avg": "$summary.repetitions"},
                "mean_valence": {"$avg": "$summary.mean_valence"},
                "face_presence": {"$avg": "$summary.face_presence"},
                "distress_events": {"$sum": "$summary.distress_events"},
            }},
            {"$sort": {"_id": 1}},
        ]
        return list(self.col.aggregate(pipeline))

    def topic_effects(self, resident_id: ObjectId) -> list[dict]:
        """Which topics come up most often in sessions with a positive mood."""
        pipeline = [
            {"$match": {"resident_id": resident_id, "summary.positive_topics.0": {"$exists": True}}},
            {"$unwind": "$summary.positive_topics"},
            {"$group": {"_id": "$summary.positive_topics", "sessions": {"$sum": 1}}},
            {"$sort": {"sessions": -1, "_id": 1}},
        ]
        return list(self.col.aggregate(pipeline))


class UtteranceRepository(Repository[Utterance]):
    def __init__(self, db: Database, cipher: FieldCipher, retention_days: int):
        super().__init__(db, Utterance)
        self.cipher = cipher
        self.retention_days = retention_days

    def add(self, session: Session, utterance: Utterance) -> Utterance:
        utterance.session_id = session.id
        utterance.expires_at = expiry(self.retention_days, utterance.t_start)
        doc = utterance.to_doc()
        text = doc.pop("text")
        doc["text_enc"] = self.cipher.encrypt(text) if session.allows(Scope.TRANSCRIPTS) and text else None
        if not session.allows(Scope.ANALYSIS):
            doc["voice"], doc["language"], doc["affect"] = {}, {}, {}
        utterance.id = self.col.insert_one(doc).inserted_id
        return utterance

    def for_session(self, session_id: ObjectId) -> list[Utterance]:
        out = []
        for doc in self.col.find({"session_id": session_id}).sort("t_start", ASCENDING):
            utterance = Utterance.from_doc(doc)
            utterance.text = self.cipher.decrypt(doc.get("text_enc"))
            out.append(utterance)
        return out


class FaceFrameRepository:
    def __init__(self, db: Database):
        self.col = db[schemas.FACE_FRAMES.name]

    def add_many(self, session: Session, frames: Iterable[FaceFrame]) -> int:
        if not session.allows(Scope.FACE_FEATURES):
            return 0
        docs = [f.to_doc() for f in frames]
        if docs:
            self.col.insert_many(docs, ordered=False)
        return len(docs)

    def for_session(self, session_id: ObjectId) -> list[FaceFrame]:
        return [FaceFrame.from_doc(d) for d in
                self.col.find({"meta.session_id": session_id}).sort("ts", ASCENDING)]

    def engagement(self, session_id: ObjectId, bin_s: int = 10) -> list[dict]:
        """Presence, gaze and smile averaged over fixed windows."""
        smile = {"$avg": [{"$ifNull": ["$bs.mouthSmileLeft", 0]}, {"$ifNull": ["$bs.mouthSmileRight", 0]}]}
        pipeline = [
            {"$match": {"meta.session_id": session_id}},
            {"$group": {
                "_id": {"$dateTrunc": {"date": "$ts", "unit": "second", "binSize": bin_s}},
                "presence": {"$avg": {"$cond": ["$present", 1, 0]}},
                "gaze": {"$avg": {"$cond": ["$gaze", 1, 0]}},
                "smile": {"$avg": smile},
                "frames": {"$sum": 1},
            }},
            {"$sort": {"_id": 1}},
        ]
        return list(self.col.aggregate(pipeline))


class AlertRepository(Repository[Alert]):
    def raise_alert(self, session: Session, kind: str, message: str, ts: datetime | None = None) -> Alert:
        return self.insert(Alert(session_id=session.id, kind=kind, message=message, ts=ts or utcnow()))

    def open(self) -> list[Alert]:
        return self.find({"acknowledged": False}, sort=[("ts", -1)])

    def acknowledge(self, alert_id: ObjectId) -> None:
        self.set(alert_id, acknowledged=True)


class MediaStore:
    """Binary media in GridFS, gated by consent and tagged with an expiry date."""

    SCOPE_FOR_KIND = {"audio": Scope.AUDIO, "video": Scope.VIDEO}

    def __init__(self, db: Database, retention_days: int):
        self.fs = gridfs.GridFSBucket(db, bucket_name=schemas.MEDIA_BUCKET)
        self.files = db[f"{schemas.MEDIA_BUCKET}.files"]
        self.retention_days = retention_days

    def put(self, data: bytes, filename: str, kind: str, content_type: str,
            session: Session | None = None, keep: bool = False) -> ObjectId | None:
        scope = self.SCOPE_FOR_KIND.get(kind)
        if scope is not None and (session is None or not session.allows(scope)):
            return None
        metadata = {"kind": kind, "content_type": content_type,
                    "session_id": session.id if session else None,
                    "expires_at": None if keep else expiry(self.retention_days)}
        return self.fs.upload_from_stream(filename, data, metadata=metadata)

    def get(self, file_id: ObjectId) -> bytes:
        return self.fs.open_download_stream(file_id).read()

    def purge_expired(self, now: datetime | None = None) -> int:
        expired = self.files.find({"metadata.expires_at": {"$lt": now or utcnow()}}, {"_id": 1})
        count = 0
        for doc in expired:
            self.fs.delete(doc["_id"])
            count += 1
        return count


class MongoStore:
    """Entry point: owns the client and exposes one repository per collection."""

    def __init__(self, settings: Settings | None = None, client: MongoClient | None = None):
        self.settings = settings or Settings.from_env()
        self.client = client or MongoClient(self.settings.mongo_uri, serverSelectionTimeoutMS=3000,
                                            tz_aware=True)
        self.db = self.client[self.settings.database]
        self.cipher = FieldCipher.from_settings(self.settings.field_key, self.settings.key_file)
        s = self.settings
        self.persons = Repository(self.db, Person)
        self.consents = ConsentRepository(self.db, Consent)
        self.avatars = Repository(self.db, Avatar)
        self.sessions = SessionRepository(self.db, Session)
        self.utterances = UtteranceRepository(self.db, self.cipher, s.transcript_retention_days)
        self.faces = FaceFrameRepository(self.db)
        self.alerts = AlertRepository(self.db, Alert)
        self.media = MediaStore(self.db, s.media_retention_days)

    # -- lifecycle ---------------------------------------------------------
    def ping(self) -> bool:
        try:
            self.client.admin.command("ping")
            return True
        except Exception:  # noqa: BLE001 - any failure means "not reachable"
            return False

    def init(self) -> list[str]:
        """Create collections, validators, indexes and TTLs. Safe to run repeatedly."""
        done = []
        existing = set(self.db.list_collection_names())
        for spec in schemas.ALL:
            options = {}
            if spec.enforced:
                options["validator"] = spec.validator
                options["validationLevel"] = "strict"
                options["validationAction"] = "error"
            if spec.timeseries:
                options["timeseries"] = spec.timeseries
                if spec.retention_setting:
                    days = getattr(self.settings, spec.retention_setting)
                    options["expireAfterSeconds"] = int(days * 86400)
            if spec.name in existing:
                if spec.enforced:
                    self.db.command("collMod", spec.name, validator=spec.validator,
                                    validationLevel="strict", validationAction="error")
                done.append(f"updated {spec.name}")
            else:
                try:
                    self.db.create_collection(spec.name, **options)
                    done.append(f"created {spec.name}")
                except CollectionInvalid:
                    done.append(f"exists {spec.name}")
            for index in spec.indexes:
                self.db[spec.name].create_index(list(index.keys), name=index.name, **index.options)
        self.db[f"{schemas.MEDIA_BUCKET}.files"].create_index("metadata.expires_at", name="media_expiry")
        return done

    def drop(self) -> None:
        self.client.drop_database(self.settings.database)

    def close(self) -> None:
        self.client.close()

    # -- higher-level operations --------------------------------------------
    def enroll(self, person: Person, consent: Consent | None = None) -> Person:
        self.persons.insert(person)
        if consent is not None:
            consent.person_id = person.id
            self.consents.insert(consent)
        return person

    def start_session(self, resident: Person, avatar: Avatar | None, mode: Mode,
                      devices: dict | None = None, backend: str = "", synthetic: bool = False,
                      started_at: datetime | None = None) -> Session:
        session = Session(resident_id=resident.id, avatar_id=avatar.id if avatar else None, mode=mode,
                          consent_scopes=self.consents.scopes(resident.id), devices=devices or {},
                          backend=backend, synthetic=synthetic, started_at=started_at or utcnow())
        return self.sessions.insert(session)

    def save_avatar(self, name: str, glb: bytes, blendshapes: list[str], source: str,
                    person: Person | None = None, photo_jpg: bytes | None = None,
                    landmarks: list[list[float]] | None = None) -> Avatar:
        if source == "photo":
            if person is None or Scope.LIKENESS not in self.consents.scopes(person.id):
                raise ConsentRequired("a photo avatar needs the 'likeness' scope from the person shown")
        file_id = self.media.put(glb, f"{name}.glb", "avatar", "model/gltf-binary", keep=True)
        photo_id = self.media.put(photo_jpg, f"{name}-source.jpg", "avatar", "image/jpeg", keep=True) if photo_jpg else None
        avatar = Avatar(name=name, source=source, person_id=person.id if person else None,
                        glb_file_id=file_id, blendshapes=list(blendshapes), photo_file_id=photo_id,
                        landmarks=landmarks)
        return self.avatars.insert(avatar)
