import unittest
from unittest import mock

from kindred import doctor
from kindred.capture.devices import Device
from kindred.config import Settings


class DoctorTests(unittest.TestCase):
    def test_all_good_is_ready(self):
        text, code = doctor.report([doctor.Check(True, "a", "fine"), doctor.Check(True, "b", "fine")])
        self.assertEqual(code, 0)
        self.assertIn("ready for a live session", text)

    def test_optional_failure_does_not_block(self):
        _, code = doctor.report([doctor.Check(False, "extra", "missing", required=False)])
        self.assertEqual(code, 0)

    def test_required_failure_blocks_and_is_counted(self):
        text, code = doctor.report([doctor.Check(False, "MongoDB", "down"), doctor.Check(False, "cameras", "0 found")])
        self.assertEqual(code, 1)
        self.assertIn("2 problem(s)", text)
        self.assertIn("!!  MongoDB", text)

    def test_language_model_is_optional_and_named(self):
        off = doctor.check_language_model(Settings())
        on = doctor.check_language_model(Settings(llm_url="http://localhost:8080/v1/chat/completions", llm_model="m"))
        self.assertTrue(off.ok and not off.required)
        self.assertIn("offline backend", off.detail)
        self.assertIn("m at http://localhost:8080", on.detail)

    def test_counts_devices_by_kind(self):
        found = [Device("camera", 0, "cam", ""), Device("microphone", 1, "mic", "")]
        with mock.patch("kindred.capture.devices.list_all", return_value=found):
            checks = {c.label: c for c in doctor.check_devices()}
        self.assertTrue(checks["cameras"].ok)
        self.assertTrue(checks["microphones"].ok)
        self.assertFalse(checks["speakers"].ok)

    def test_unreachable_mongo_fails_with_a_hint(self):
        with mock.patch("kindred.storage.store.MongoStore.ping", return_value=False):
            c = doctor.check_mongo(Settings(mongo_uri="mongodb://localhost:1"))
        self.assertFalse(c.ok)
        self.assertIn("docker compose up -d", c.detail)


if __name__ == "__main__":
    unittest.main()


class SessionListTests(unittest.TestCase):
    def test_finished_and_unfinished_rows(self):
        from datetime import datetime

        from bson import ObjectId

        from kindred.cli import session_header, session_row
        from kindred.domain import Mode, Session, SessionSummary

        done = Session(resident_id=ObjectId(), mode=Mode.COMPANION, started_at=datetime(2026, 11, 7, 14, 5), synthetic=True,
                       summary=SessionSummary(duration_s=1260, resident_turns=34, mean_valence=0.215, distress_events=1))
        done.id = ObjectId()
        live = Session(resident_id=ObjectId(), mode=Mode.PUPPET, started_at=datetime(2026, 11, 7, 15, 0))
        live.id = ObjectId()
        row = session_row(done, "Resident B with a long name")
        self.assertIn("2026-11-07 14:05", row)
        self.assertIn("Resident B wit ", row)          # names are cut to fit the column
        self.assertIn("21m", row)
        self.assertIn("+0.21", row)
        self.assertTrue(row.endswith("(demo)"))
        self.assertIn("puppet", session_row(live, "C"))
        self.assertEqual(len(session_header()), len(session_row(live, "C")))
