import random
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from kindred import demo, docsgen
from kindred.dialogue.backends import OfflineBackend
from kindred.domain import Scope, Speaker
from tests.helpers import fresh_store, mongo_available


@unittest.skipUnless(mongo_available(), "MongoDB not reachable")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.store = fresh_store()

    def tearDown(self):
        self.store.drop()
        self.store.close()

    def test_scripted_session_end_to_end(self):
        from kindred.avatar.rig import FaceRig
        from kindred.domain import utcnow
        from kindred.reports import session_report

        resident = demo.demo_resident(self.store)
        avatar = demo.demo_avatar(self.store, FaceRig.canonical())
        pipeline = demo.run_session(self.store, resident, avatar, utcnow() - timedelta(hours=1), random.Random(1),
                                    self.store.settings, demo.SCRIPT, backend=OfflineBackend())
        session = self.store.sessions.get(pipeline.session.id)
        s = session.summary
        self.assertTrue(session.synthetic)
        self.assertEqual(s.resident_turns, len(demo.SCRIPT))
        self.assertEqual(s.avatar_turns, len(demo.SCRIPT) + 1)          # greeting + one reply per turn
        self.assertEqual(s.repetitions, 1)                               # "Is it Sunday today?" twice
        self.assertEqual(s.distress_events, 1)
        self.assertGreater(s.speech_rate_wpm, 60)
        self.assertGreater(s.face_presence, 0.8)
        alerts = self.store.alerts.find({"session_id": session.id})
        self.assertEqual([a.kind for a in alerts], ["distress"])
        self.assertTrue(session.started_at <= alerts[0].ts <= session.ended_at)
        resident_turns = [u for u in self.store.utterances.for_session(session.id) if u.speaker == Speaker.RESIDENT]
        self.assertTrue(all(u.audio_file_id for u in resident_turns))   # audio consented -> stored
        self.assertTrue(session.allows(Scope.AUDIO))

        with tempfile.TemporaryDirectory() as tmp:
            path = session_report(self.store, session.id, Path(tmp))
            text = path.read_text(encoding="utf-8")
            self.assertIn("Synthetic demo data", text)
            self.assertIn("not a clinical assessment", text)
            self.assertIn("repeated question", text)
            self.assertTrue((Path(tmp) / f"{path.stem}-mood.png").exists())


class DocsTests(unittest.TestCase):
    def test_generated_docs_are_up_to_date(self):
        builders = dict(docsgen.GENERATED)
        if sys.version_info[:2] != (3, 14):
            builders.pop("cli.md")     # argparse output differs between Python versions
        for name, build in builders.items():
            committed = (docsgen.DOCS / name).read_text(encoding="utf-8")
            self.assertEqual(committed, build(), f"docs/{name} is stale: run python -m kindred docs")


if __name__ == "__main__":
    unittest.main()
