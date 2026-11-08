import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from kindred.analysis import affect, language
from kindred.dialogue import policy
from kindred.dialogue.backends import REPLY_SCHEMA, ClaudeBackend, OfflineBackend, Turn
from kindred.dialogue.companion import Companion, clock_note
from kindred.domain import LifeStory, Person

EDITH = Person(display_name="Resident A", life_story=LifeStory(
    preferred_name="Edith", hometown="Elora, Ontario", occupation="teacher", family=["Anna (daughter)"],
    interests=["gardening"], pets=["Biscuit"], comforting_phrases=["Anna loves you"],
    avoid_topics=["hospital"]))


class PolicyTests(unittest.TestCase):
    def test_one_question_two_sentences(self):
        out = policy.apply("Hello Edith. How are you? What did you eat? Do you like tea? Lovely.")
        self.assertEqual(out.count("?"), 1)
        self.assertLessEqual(len([s for s in out.replace("?", ".").split(".") if s.strip()]), 2)

    def test_never_says_you_already_asked(self):
        out = policy.apply("You already asked me that. It is Monday today.")
        self.assertNotIn("already", out.lower())
        self.assertIn("Monday", out)

    def test_memory_quizzing_is_rephrased(self):
        out = policy.apply("Do you remember your garden in Elora?")
        self.assertNotIn("remember", out.lower())
        self.assertIn("garden", out)

    def test_no_correcting(self):
        out = policy.apply("Actually, that's not right, it is Monday.")
        self.assertNotIn("actually", out.lower())
        self.assertNotIn("not right", out.lower())

    def test_length_cap_and_fallback(self):
        self.assertLessEqual(len(policy.apply("word " * 80).split()), 30)
        self.assertEqual(policy.apply(""), "I'm right here with you.")

    def test_system_prompt_contains_life_story_and_rules(self):
        prompt = policy.system_prompt(EDITH, "Sam")
        for text in ("Edith", "Elora, Ontario", "Anna (daughter)", "Avoid these topics", "Never test their memory",
                     "computer companion"):
            self.assertIn(text, prompt)


class OfflineCompanionTests(unittest.TestCase):
    def setUp(self):
        self.companion = Companion(EDITH, OfflineBackend())

    def say(self, text, earlier=()):
        return self.companion.respond(text, affect.read(text), language.analyse(text, list(earlier)),
                                      now=datetime(2026, 11, 16, 15, 0, tzinfo=timezone.utc))

    def test_greeting_uses_name_and_life_story(self):
        turn = self.companion.greet()
        self.assertIn("Edith", turn.text)
        self.assertTrue(turn.topic)

    def test_help_request_raises_alert(self):
        turn = self.say("Help me, I've fallen")
        self.assertEqual(turn.alert[0], "help_request")
        self.assertIn("help", turn.text.lower())

    def test_distress_is_validated_and_alerted(self):
        turn = self.say("I want to go home. Where am I?")
        self.assertEqual(turn.alert[0], "distress")
        self.assertIn("Anna loves you", turn.text)

    def test_orientation_question_is_answered(self):
        turn = self.say("Is it Sunday today?")
        self.assertIn("Today is", turn.text)
        self.assertIsNone(turn.alert)

    def test_repeated_question_gets_a_patient_answer(self):
        first = self.say("Is it Sunday today?")
        again = self.say("Is it Sunday today?", earlier=["Is it Sunday today?"])
        self.assertIn("Today is", again.text)
        self.assertNotIn("already", again.text.lower())
        self.assertTrue(first.text)

    def test_family_mention_is_followed_up(self):
        turn = self.say("Anna came to see me")
        self.assertIn("Anna", turn.text)

    def test_every_reply_obeys_policy(self):
        for text in ("Hello", "I like gardening", "I feel sad", "", "Biscuit was my dog"):
            out = self.say(text).text
            self.assertLessEqual(out.count("?"), 1)
            self.assertLessEqual(len(out.split()), 30)

    def test_clock_note(self):
        note = clock_note(datetime(2026, 11, 16, 15, 0, tzinfo=timezone.utc))
        self.assertTrue(note.startswith("clock: it is "))
        self.assertIn("November 2026", note)


class FakeMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def fake_client(messages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def response(text, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, model="claude-opus-5-5",
                           content=[SimpleNamespace(type="thinking", thinking=""),
                                    SimpleNamespace(type="text", text=text)])


class ClaudeBackendTests(unittest.TestCase):
    def test_request_shape(self):
        messages = FakeMessages(response(json.dumps({"reply": "Hello Edith.", "emotion": "content",
                                                     "topic": "greeting", "needs_caregiver": False,
                                                     "caregiver_note": ""})))
        backend = ClaudeBackend(client=fake_client(messages))
        history = [Turn("companion", "Hi"), Turn("resident", "Is it Sunday?", ["face: smiling"])]
        reply = backend.respond("SYSTEM", history, EDITH)
        self.assertEqual(reply.reply, "Hello Edith.")
        req = messages.calls[0]
        self.assertEqual(req["model"], "claude-opus-5-5")
        self.assertEqual(req["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(req["output_config"]["format"]["schema"], REPLY_SCHEMA)
        self.assertEqual(req["output_config"]["effort"], "low")
        self.assertEqual(req["fallbacks"], "default")
        self.assertEqual(req["messages"][0]["role"], "user")             # must start with the user
        self.assertEqual(req["messages"][-1]["role"], "user")
        self.assertIn("[face: smiling]", req["messages"][-1]["content"])
        self.assertNotIn("temperature", req)

    def test_refusal_and_api_errors_fall_back_to_offline(self):
        import anthropic

        refused = ClaudeBackend(client=fake_client(FakeMessages(response("", "refusal"))))
        self.assertIn("offline (refusal)", refused.respond("S", [Turn("resident", "Hello")], EDITH).backend)

        error = anthropic.APIConnectionError(request=None)
        down = ClaudeBackend(client=fake_client(FakeMessages(error=error)))
        reply = down.respond("S", [Turn("resident", "Hello")], EDITH)
        self.assertIn("offline (api-error)", reply.backend)
        self.assertTrue(reply.reply)

    def test_bad_json_falls_back(self):
        backend = ClaudeBackend(client=fake_client(FakeMessages(response("not json"))))
        self.assertIn("bad-json", backend.respond("S", [Turn("resident", "Hi")], EDITH).backend)

    def test_model_can_raise_a_caregiver_check(self):
        payload = {"reply": "I'll let the staff know.", "emotion": "anxious", "topic": "help",
                   "needs_caregiver": True, "caregiver_note": "Mentioned chest discomfort."}
        companion = Companion(EDITH, ClaudeBackend(client=fake_client(FakeMessages(response(json.dumps(payload))))))
        turn = companion.respond("My chest feels funny")
        self.assertEqual(turn.alert, ("distress", "Mentioned chest discomfort."))


if __name__ == "__main__":
    unittest.main()
