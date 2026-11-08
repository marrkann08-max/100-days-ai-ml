import unittest
from datetime import timedelta

from kindred.analysis import affect, language
from kindred.analysis.session import summarise
from kindred.domain import FaceFrame, Session, Speaker, Utterance, utcnow


class LanguageTests(unittest.TestCase):
    def test_fillers_and_vague_words(self):
        f = language.analyse("Um, I put the thing, you know, the stuff in the uh garden.")
        self.assertEqual(f.fillers, 3)          # um, uh, "you know"
        self.assertEqual(f.vague_words, 2)
        self.assertIn("word-finding (vague words)", f.cues)

    def test_repeated_question_is_detected_even_when_shorter(self):
        earlier = ["Oh hello dear. Is it Sunday today?", "I had a garden."]
        f = language.analyse("Is it Sunday today?", earlier)
        self.assertEqual(f.repeats_turn, 0)
        self.assertIn("repeated question", f.cues)

    def test_different_turns_are_not_repeats(self):
        f = language.analyse("Biscuit was a good dog.", ["I had a garden in Elora."])
        self.assertIsNone(f.repeats_turn)

    def test_mattr_does_not_punish_length(self):
        words = ("the cat sat on the mat " * 10).split()
        self.assertAlmostEqual(language.mattr(words, window=6), 5 / 6, places=3)
        self.assertEqual(language.mattr([]), 0.0)


class AffectTests(unittest.TestCase):
    def test_valence_and_negation(self):
        self.assertGreater(affect.text_valence("What a lovely, happy day"), 0.5)
        self.assertLess(affect.text_valence("I feel sad and lonely"), -0.5)
        self.assertLess(affect.text_valence("I am not happy"), 0)

    def test_distress_patterns(self):
        for text in ("I want to go home", "Where am I?", "I'm so scared", "Where is my mother?"):
            self.assertTrue(affect.read(text).distress, text)
        self.assertFalse(affect.read("I went home for Christmas").distress)

    def test_help_requests(self):
        for text in ("Help me please", "I've fallen", "Call the nurse", "It hurts"):
            self.assertTrue(affect.read(text).help_request, text)

    def test_face_is_fused_with_words(self):
        smiling = {"mouthSmileLeft": 0.7, "mouthSmileRight": 0.7}
        frowning = {"mouthFrownLeft": 0.6, "mouthFrownRight": 0.6, "browDownLeft": 0.5, "browDownRight": 0.5}
        self.assertGreater(affect.read("ok", smiling).valence, affect.read("ok", frowning).valence)
        self.assertLessEqual(affect.read("I want to go home", smiling).valence, -0.5)   # distress dominates


class SummaryTests(unittest.TestCase):
    def test_summary_counts_and_topics(self):
        t0 = utcnow()
        session = Session(started_at=t0, ended_at=t0 + timedelta(minutes=2))
        utts = [
            Utterance(speaker=Speaker.AVATAR, t_start=t0, t_end=t0 + timedelta(seconds=3),
                      text="Tell me about gardening.", topic="gardening"),
            Utterance(speaker=Speaker.RESIDENT, t_start=t0 + timedelta(seconds=5), t_end=t0 + timedelta(seconds=9),
                      text="I loved my garden", voice={"speech_rate_wpm": 100, "pause_ratio": 0.2},
                      language={"words": 4, "type_token_ratio": 1.0, "fillers": 0}, affect={"valence": 0.8}),
            Utterance(speaker=Speaker.RESIDENT, t_start=t0 + timedelta(seconds=20), t_end=t0 + timedelta(seconds=24),
                      text="I want to go home", voice={"speech_rate_wpm": 80, "pause_ratio": 0.4},
                      language={"words": 5, "type_token_ratio": 1.0, "fillers": 1, "repeats_turn": 0},
                      affect={"valence": -0.5, "distress": True}),
        ]
        faces = [FaceFrame(ts=t0, session_id=None, present=True,
                           blendshapes={"mouthSmileLeft": 0.4, "mouthSmileRight": 0.6}),
                 FaceFrame(ts=t0, session_id=None, present=False)]
        s = summarise(session, utts, faces)
        self.assertEqual((s.resident_turns, s.avatar_turns, s.words), (2, 1, 9))
        self.assertAlmostEqual(s.speech_rate_wpm, 90)
        self.assertEqual(s.repetitions, 1)
        self.assertEqual(s.distress_events, 1)
        self.assertEqual(s.positive_topics, ["gardening"])
        self.assertAlmostEqual(s.face_presence, 0.5)
        self.assertAlmostEqual(s.mean_smile, 0.5)
        self.assertAlmostEqual(s.duration_s, 120)


if __name__ == "__main__":
    unittest.main()
