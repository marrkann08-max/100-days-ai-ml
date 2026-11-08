"""Storage tests against a real MongoDB (skipped when none is reachable)."""

import unittest
from datetime import timedelta

from bson import ObjectId
from pymongo.errors import WriteError

from kindred.domain import (Consent, FaceFrame, LifeStory, Mode, Person, Role, Scope, SessionSummary, Utterance,
                            utcnow)
from kindred.storage.store import ConsentRequired
from tests.helpers import fresh_store, mongo_available


@unittest.skipUnless(mongo_available(), "MongoDB not reachable (set KINDRED_MONGO_URI or run docker compose up -d)")
class StorageTests(unittest.TestCase):
    def setUp(self):
        self.store = fresh_store()
        all_scopes = [Scope.TRANSCRIPTS, Scope.AUDIO, Scope.FACE_FEATURES, Scope.ANALYSIS]
        self.resident = self.store.enroll(Person(display_name="R", life_story=LifeStory(hometown="Elora")),
                                          Consent(granted_by="daughter", scopes=all_scopes))
        self.session = self.store.start_session(self.resident, None, Mode.COMPANION)

    def tearDown(self):
        self.store.drop()
        self.store.close()

    def test_init_is_idempotent_and_creates_everything(self):
        again = self.store.init()
        self.assertTrue(all(line.startswith(("updated", "exists")) for line in again))
        names = set(self.store.db.list_collection_names())
        self.assertTrue({"persons", "consents", "avatars", "sessions", "utterances", "face_frames", "alerts"} <= names)
        info = self.store.db.command("listCollections", filter={"name": "face_frames"})["cursor"]["firstBatch"][0]
        self.assertEqual(info["type"], "timeseries")
        self.assertEqual(info["options"]["expireAfterSeconds"], self.store.settings.face_retention_days * 86400)
        ttl = self.store.db.utterances.index_information()["ttl"]
        self.assertEqual(ttl["expireAfterSeconds"], 0)

    def test_validator_rejects_bad_documents(self):
        with self.assertRaises(WriteError):
            self.store.db.persons.insert_one({"role": "alien", "display_name": "x", "created_at": utcnow()})
        with self.assertRaises(WriteError):
            self.store.db.sessions.insert_one({"mode": "companion"})

    def test_round_trip_records(self):
        person = self.store.persons.get(self.resident.id)
        self.assertEqual(person.life_story.hometown, "Elora")
        self.assertEqual(person.role, Role.RESIDENT)
        self.assertEqual(set(self.session.consent_scopes),
                         {Scope.TRANSCRIPTS, Scope.AUDIO, Scope.FACE_FEATURES, Scope.ANALYSIS})

    def test_transcripts_are_encrypted_at_rest(self):
        self.store.utterances.add(self.session, Utterance(text="My garden had tomatoes"))
        raw = self.store.db.utterances.find_one()
        self.assertNotIn(b"tomatoes", bytes(raw["text_enc"]))
        self.assertNotIn("text", raw)
        self.assertEqual(self.store.utterances.for_session(self.session.id)[0].text, "My garden had tomatoes")

    def test_consent_gates_every_kind_of_data(self):
        limited = self.store.enroll(Person(display_name="L"), Consent(granted_by="self", scopes=[Scope.ANALYSIS]))
        session = self.store.start_session(limited, None, Mode.COMPANION)
        self.store.utterances.add(session, Utterance(text="private words", language={"words": 2}))
        raw = self.store.db.utterances.find_one({"session_id": session.id})
        self.assertIsNone(raw["text_enc"])
        self.assertEqual(raw["language"], {"words": 2})
        self.assertIsNone(self.store.media.put(b"RIFF", "a.wav", "audio", "audio/wav", session))
        self.assertEqual(self.store.faces.add_many(session, [FaceFrame(utcnow(), session.id, True)]), 0)

    def test_withdrawal_stops_recording(self):
        self.assertEqual(self.store.consents.withdraw(self.resident.id), 1)
        later = self.store.start_session(self.resident, None, Mode.COMPANION)
        self.assertEqual(later.consent_scopes, [])

    def test_photo_avatar_requires_likeness_consent(self):
        family = self.store.enroll(Person(role=Role.FAMILY, display_name="F"),
                                   Consent(granted_by="self", scopes=[Scope.ANALYSIS]))
        with self.assertRaises(ConsentRequired):
            self.store.save_avatar("anna", b"glTF", ["jawOpen"], "photo", family)
        self.store.consents.insert(Consent(person_id=family.id, granted_by="self", scopes=[Scope.LIKENESS]))
        avatar = self.store.save_avatar("anna", b"glTF", ["jawOpen"], "photo", family, b"jpg", [[0.5, 0.5, 0.0]])
        self.assertEqual(self.store.media.get(avatar.glb_file_id), b"glTF")
        self.assertEqual(self.store.avatars.get(avatar.id).landmarks, [[0.5, 0.5, 0.0]])

    def test_face_frames_and_engagement_pipeline(self):
        t0 = utcnow()
        frames = [FaceFrame(t0 + timedelta(seconds=i), self.session.id, i % 4 != 0,
                            {"mouthSmileLeft": 0.5, "mouthSmileRight": 0.3}, (0, 0, 0), True) for i in range(20)]
        self.assertEqual(self.store.faces.add_many(self.session, frames), 20)
        bins = self.store.faces.engagement(self.session.id, bin_s=10)
        self.assertGreaterEqual(len(bins), 2)
        self.assertEqual(sum(b["frames"] for b in bins), 20)
        self.assertAlmostEqual(sum(b["presence"] * b["frames"] for b in bins), 15, places=6)
        self.assertEqual(len(self.store.faces.for_session(self.session.id)), 20)

    def test_trend_and_topic_pipelines(self):
        t0 = utcnow()
        for week, rate in enumerate((120, 110, 100)):
            s = self.store.start_session(self.resident, None, Mode.COMPANION, started_at=t0 - timedelta(weeks=week))
            self.store.sessions.finish(s, SessionSummary(duration_s=600, speech_rate_wpm=rate,
                                                         positive_topics=["garden"] if week else ["garden", "dog"]))
        rows = self.store.sessions.trends(self.resident.id)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["speech_rate_wpm"] for r in rows], [100, 110, 120])   # oldest first
        topics = self.store.sessions.topic_effects(self.resident.id)
        self.assertEqual(topics[0], {"_id": "garden", "sessions": 3})

    def test_alerts(self):
        alert = self.store.alerts.raise_alert(self.session, "distress", "seemed upset")
        self.assertEqual([a.id for a in self.store.alerts.open()], [alert.id])
        self.store.alerts.acknowledge(alert.id)
        self.assertEqual(self.store.alerts.open(), [])

    def test_media_retention(self):
        fid = self.store.media.put(b"RIFF", "a.wav", "audio", "audio/wav", self.session)
        self.assertIsInstance(fid, ObjectId)
        self.assertEqual(self.store.media.purge_expired(), 0)
        self.assertEqual(self.store.media.purge_expired(now=utcnow() + timedelta(days=365)), 1)


if __name__ == "__main__":
    unittest.main()
