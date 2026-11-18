"""Hand Duel. Run with python -m handduel  (or --demo to play with the keyboard, no camera)."""
import argparse
import sys
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from .learn import BEATS, MOVES, GestureReader, Opponent, result

ROOT = Path(__file__).resolve().parent.parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
GESTURES = ROOT / "gestures.json"
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]]
SAMPLES = 40
COUNTDOWN = 2.4                      # seconds of "rock... paper... scissors..." before "shoot"
W, H = 1280, 720
GOLD, WHITE, GREY, GREEN, RED = (90, 200, 255), (245, 245, 245), (150, 150, 160), (140, 230, 140), (110, 110, 255)


def model_path(path):
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    print("Downloading the hand tracking model from Google (first run only)...")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".download")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as src, tmp.open("wb") as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
    tmp.replace(path)
    return path


def text(img, s, pos, scale=0.8, colour=WHITE, thick=2):
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


class Game:
    def __init__(self, demo):
        self.demo = demo
        self.reader = GestureReader()
        if GESTURES.exists():
            self.reader.load(GESTURES)
        self.ai = Opponent()
        self.score = Counter()
        self.recording = None            # label being recorded
        self.recorded = 0
        self.round_start = None
        self.ai_move = None
        self.last = None                 # (human, ai, outcome)
        self.seen = deque(maxlen=8)      # recent gesture readings, for a stable answer

    def ready(self):
        return self.demo or all(m in self.reader.labels() for m in MOVES)

    def start_round(self):
        if self.ready() and self.round_start is None:
            self.ai_move = self.ai.choose()          # the AI commits before you throw
            self.guess = self.ai.predict_human()
            self.round_start = time.perf_counter()
            self.seen.clear()

    def finish(self, human):
        outcome = result(human, self.ai_move)
        self.score[outcome] += 1
        self.ai.observe(human, self.ai_move)
        self.last = (human, self.ai_move, outcome, self.guess)
        self.round_start = None

    def update(self, landmarks, left):
        reading = None
        if landmarks is not None:
            if self.recording:
                self.reader.add(landmarks, self.recording, left)
                self.recorded += 1
                if self.recorded >= SAMPLES:
                    self.reader.save(GESTURES)
                    self.recording = None
            elif self.reader.x:
                reading = self.reader.predict(landmarks, left)
                if reading[0] in MOVES and reading[1] > 0.6:
                    self.seen.append(reading[0])
        if self.round_start is not None and not self.demo:
            if time.perf_counter() - self.round_start >= COUNTDOWN:
                if self.seen:
                    self.finish(Counter(self.seen).most_common(1)[0][0])
                else:
                    self.round_start = None          # no hand seen: void round
                    self.last = None
        return reading

    def draw(self, frame, landmarks, reading):
        if landmarks is not None:
            pts = [(int(x * W), int(y * H)) for x, y in landmarks[:, :2]]
            for chain in CHAINS:
                for a, b in zip(chain, chain[1:]):
                    cv2.line(frame, pts[a], pts[b], GOLD, 3, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame, p, 5, WHITE, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (0, 0), (W, 70), (20, 18, 16), -1)
        text(frame, "HAND DUEL", (24, 46), 1.1, GOLD, 3)
        text(frame, f"you {self.score['win']}   ai {self.score['lose']}   draws {self.score['draw']}", (300, 46), 0.9)
        if reading and reading[0]:
            text(frame, f"I see: {reading[0]} ({reading[1]:.0%})", (W - 400, 46), 0.8, GREEN)
        y = H - 120
        if self.recording:
            text(frame, f"recording '{self.recording}': {self.recorded}/{SAMPLES} - move your hand around a bit", (24, y), 0.8, GOLD)
        elif not self.ready():
            missing = [m for m in MOVES if m not in self.reader.labels()]
            text(frame, "teach me first: hold up each gesture and press its key", (24, y), 0.8, GOLD)
            text(frame, "R = rock   P = paper   S = scissors      missing: " + ", ".join(missing), (24, y + 36), 0.7, GREY)
        elif self.round_start is not None:
            t = time.perf_counter() - self.round_start
            words = ["ROCK...", "PAPER...", "SCISSORS...", "SHOOT!"]
            text(frame, words[min(3, int(t / COUNTDOWN * 3))], (W // 2 - 140, H // 2), 2.2, GOLD, 5)
        else:
            text(frame, "SPACE = play a round" + ("   R/P/S = your throw" if self.demo else "   R/P/S = re-record"), (24, y + 36), 0.7, GREY)
        if self.last and self.round_start is None:
            human, ai, outcome, guess = self.last
            colour = {"win": GREEN, "lose": RED, "draw": WHITE}[outcome]
            text(frame, f"you: {human}   ai: {ai}   ->   {'YOU WIN' if outcome == 'win' else 'AI WINS' if outcome == 'lose' else 'DRAW'}",
                 (24, 120), 1.0, colour, 3)
            if guess:
                text(frame, f"the AI expected {guess}" + (" - it read you" if guess == human else ""), (24, 160), 0.7, GREY)
        played = sum(self.score.values())
        if played >= 5:
            text(frame, f"AI win rate {self.score['lose'] / played:.0%} over {played} rounds (random play = 33%)", (24, H - 30), 0.7, GREY)
        return frame


def main():
    ap = argparse.ArgumentParser(description="Rock-paper-scissors with your hand against an AI that learns your habits.")
    ap.add_argument("--demo", action="store_true", help="keyboard only, no camera")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", type=Path, default=ROOT / "assets" / "hand_landmarker.task")
    args = ap.parse_args()
    game = Game(args.demo)
    tracker = capture = None
    if not args.demo:
        import mediapipe as mp
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path(args.model))),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1)
        tracker = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        capture = cv2.VideoCapture(args.camera)
        if not capture.isOpened():
            raise RuntimeError("Camera unavailable. Try --camera 1, or --demo.")
    stamp = 0
    try:
        while True:
            landmarks, left = None, False
            if args.demo:
                frame = np.full((H, W, 3), (34, 28, 24), np.uint8)
            else:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Camera stopped delivering frames.")
                frame = cv2.resize(cv2.flip(frame, 1), (W, H))
                stamp = max(stamp + 1, int(time.perf_counter() * 1000))
                res = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), stamp)
                if res.hand_landmarks:
                    landmarks = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]])
                    left = res.handedness[0][0].category_name == "Right"     # the image is mirrored
            reading = game.update(landmarks, left)
            cv2.imshow("Hand Duel", game.draw(frame, landmarks, reading))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                game.start_round()
            elif key in (ord("r"), ord("p"), ord("s")):
                move = {"r": "rock", "p": "paper", "s": "scissors"}[chr(key)]
                if args.demo:
                    if game.round_start is None:
                        game.start_round()
                    game.finish(move)
                else:
                    game.reader.x = [x for x, y in zip(game.reader.x, game.reader.y) if y != move]
                    game.reader.y = [y for y in game.reader.y if y != move]
                    game.recording, game.recorded = move, 0
    finally:
        if capture is not None:
            capture.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ImportError) as error:
        print(f"Hand Duel: {error}", file=sys.stderr)
        sys.exit(1)
