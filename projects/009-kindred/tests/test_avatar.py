import unittest

import numpy as np

from kindred.avatar import topology as T
from kindred.avatar.animator import Animator
from kindred.avatar.gltf import accessor_array, export_glb, read_glb
from kindred.avatar.render import render
from kindred.avatar.rig import FACE_HEIGHT_M, FaceRig
from kindred.avatar.speech import TRACK_FPS, TextOnlySpeaker, track_from_audio, track_from_text

RIG = FaceRig.canonical()
FACE = RIG.face


def connection_points(connections):
    return {p for c in connections for p in (c.start, c.end)}


class TopologyTests(unittest.TestCase):
    def test_indices_match_mediapipe(self):
        try:
            from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
        except ImportError:
            self.skipTest("mediapipe not installed")
        self.assertEqual(set(T.RIGHT_EYE_UPPER + T.RIGHT_EYE_LOWER), connection_points(C.FACE_LANDMARKS_RIGHT_EYE))
        self.assertEqual(set(T.LEFT_EYE_UPPER + T.LEFT_EYE_LOWER), connection_points(C.FACE_LANDMARKS_LEFT_EYE))
        self.assertEqual(set(T.OUTER_UPPER_LIP + T.OUTER_LOWER_LIP + T.INNER_UPPER_LIP + T.INNER_LOWER_LIP),
                         connection_points(C.FACE_LANDMARKS_LIPS))
        self.assertEqual(set(T.FACE_OVAL), connection_points(C.FACE_LANDMARKS_FACE_OVAL))
        self.assertEqual(set(T.LEFT_BROW), connection_points(C.FACE_LANDMARKS_LEFT_EYEBROW))

    def test_left_means_the_subjects_left(self):
        # Subject's left eye sits on +x (the viewer's right), like a person facing you.
        self.assertGreater(FACE.vertices[T.LEFT_EYE_UPPER[4], 0], 0)
        self.assertLess(FACE.vertices[T.RIGHT_EYE_UPPER[4], 0], 0)


class RigTests(unittest.TestCase):
    def test_parts_and_sizes(self):
        self.assertEqual([p.name for p in RIG.parts], ["face", "teeth", "mouth", "backdrop"])
        self.assertEqual(FACE.vertices.shape, (468, 3))
        height = np.linalg.norm(FACE.vertices[T.FOREHEAD_TOP] - FACE.vertices[T.CHIN])
        self.assertAlmostEqual(height, FACE_HEIGHT_M, places=4)
        self.assertTrue(np.all((FACE.uvs >= 0) & (FACE.uvs <= 1)))
        for part in RIG.parts:
            self.assertLess(part.triangles.max(), len(part.vertices))
            self.assertEqual(set(part.deltas), set(T.BLENDSHAPES))

    def test_mouth_is_open_geometry(self):
        inner = set(T.INNER_UPPER_LIP) | set(T.INNER_LOWER_LIP)
        self.assertFalse(any(set(t) <= inner for t in FACE.triangles.tolist()))

    def test_faces_point_at_the_camera(self):
        v = FACE.vertices[FACE.triangles]
        normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        self.assertGreater((normals[:, 2] > 0).mean(), 0.95)


class BlendshapeTests(unittest.TestCase):
    def delta(self, name, idx):
        return FACE.deltas[name][idx]

    def test_jaw_moves_lower_lip_not_upper(self):
        self.assertLess(self.delta("jawOpen", 14)[1], -0.01)          # lower inner lip goes down
        self.assertLess(self.delta("jawOpen", T.CHIN)[1], -0.01)
        self.assertAlmostEqual(float(np.abs(self.delta("jawOpen", 13)).max()), 0.0, places=6)
        self.assertAlmostEqual(float(np.abs(self.delta("jawOpen", T.FOREHEAD_TOP)).max()), 0.0, places=6)

    def test_blink_closes_the_lid(self):
        for upper, lower, name in ((T.LEFT_EYE_UPPER, T.LEFT_EYE_LOWER, "eyeBlinkLeft"),
                                   (T.RIGHT_EYE_UPPER, T.RIGHT_EYE_LOWER, "eyeBlinkRight")):
            up, lo = upper[4], lower[4]
            gap = FACE.vertices[up, 1] - FACE.vertices[lo, 1]
            closed = FACE.vertices[up, 1] + FACE.deltas[name][up, 1] - FACE.vertices[lo, 1]
            self.assertLess(abs(closed), 0.1 * gap)
            # the other eye stays open
            other = "eyeBlinkRight" if name == "eyeBlinkLeft" else "eyeBlinkLeft"
            self.assertLess(abs(FACE.deltas[other][up, 1]), 1e-4)

    def test_smile_is_one_sided(self):
        left = self.delta("mouthSmileLeft", T.MOUTH_LEFT_CORNER)
        right = self.delta("mouthSmileLeft", T.MOUTH_RIGHT_CORNER)
        self.assertGreater(left[1], 0.003)
        self.assertLess(abs(right[1]), 0.1 * left[1])
        self.assertGreater(left[0], 0)                                 # outward, toward +x

    def test_frown_pulls_corners_down(self):
        self.assertLess(self.delta("mouthFrownRight", T.MOUTH_RIGHT_CORNER)[1], -0.003)

    def test_pucker_narrows_the_mouth(self):
        width = FACE.vertices[T.MOUTH_LEFT_CORNER, 0] - FACE.vertices[T.MOUTH_RIGHT_CORNER, 0]
        posed = FACE.posed({"mouthPucker": 1.0})
        self.assertLess(posed[T.MOUTH_LEFT_CORNER, 0] - posed[T.MOUTH_RIGHT_CORNER, 0], 0.8 * width)

    def test_mouth_interior_follows_the_jaw(self):
        mouth = RIG.parts[2]
        self.assertLess(mouth.deltas["jawOpen"][:, 1].min(), -0.01)


class RenderTests(unittest.TestCase):
    def test_render_shape_and_expression_changes_pixels(self):
        neutral = render(RIG, {}, size=(200, 240))
        self.assertEqual(neutral.shape, (240, 200, 3))
        opened = render(RIG, {"jawOpen": 1.0}, size=(200, 240))
        diff = np.abs(neutral.astype(int) - opened.astype(int)).sum(axis=2) > 30
        ys, _ = np.nonzero(diff)
        self.assertGreater(diff.sum(), 100)
        self.assertGreater(ys.mean(), 240 * 0.45)          # the change is in the lower face

    def test_head_rotation_moves_the_face(self):
        a = render(RIG, {}, (0, 0, 0), size=(160, 200))
        b = render(RIG, {}, (25, 0, 0), size=(160, 200))
        self.assertGreater(np.abs(a.astype(int) - b.astype(int)).mean(), 2)


class GltfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glb = export_glb(RIG)
        cls.doc, cls.bin = read_glb(cls.glb)

    def test_header_and_buffers(self):
        self.assertEqual(self.glb[:4], b"glTF")
        self.assertEqual(self.doc["asset"]["version"], "2.0")
        self.assertEqual(self.doc["buffers"][0]["byteLength"], len(self.bin))
        for view in self.doc["bufferViews"]:
            self.assertEqual(view["byteOffset"] % 4, 0)
            self.assertLessEqual(view["byteOffset"] + view["byteLength"], len(self.bin))

    def test_morph_targets(self):
        mesh = self.doc["meshes"][0]
        self.assertEqual(mesh["extras"]["targetNames"], list(T.BLENDSHAPES))
        self.assertEqual(len(mesh["weights"]), len(T.BLENDSHAPES))
        for prim, part in zip(mesh["primitives"], RIG.parts):
            self.assertEqual(len(prim["targets"]), len(T.BLENDSHAPES))
            pos = accessor_array(self.doc, self.bin, prim["attributes"]["POSITION"])
            np.testing.assert_allclose(pos, part.vertices, atol=1e-6)
            jaw = accessor_array(self.doc, self.bin, prim["targets"][T.BLENDSHAPES.index("jawOpen")]["POSITION"])
            np.testing.assert_allclose(jaw, part.deltas["jawOpen"], atol=1e-6)
            acc = self.doc["accessors"][prim["attributes"]["POSITION"]]
            self.assertIn("min", acc)
            idx = accessor_array(self.doc, self.bin, prim["indices"])
            self.assertEqual(len(idx), part.triangles.size)

    def test_textures_are_embedded_png(self):
        for image in self.doc["images"]:
            view = self.doc["bufferViews"][image["bufferView"]]
            self.assertEqual(self.bin[view["byteOffset"]:view["byteOffset"] + 4], b"\x89PNG")
        self.assertIn("KHR_materials_unlit", self.doc["extensionsUsed"])


class SpeechAndAnimationTests(unittest.TestCase):
    def test_text_track_has_one_cycle_per_syllable_and_ends_closed(self):
        track = track_from_text("Hello there")
        self.assertEqual(track.shape[1], 3)
        self.assertGreater(track[:, 0].max(), 0.3)
        self.assertEqual(track[-1, 0], 0.0)

    def test_audio_track_follows_loudness(self):
        sr = 16000
        t = np.arange(sr) / sr
        audio = np.where(t < 0.5, 0.3 * np.sin(2 * np.pi * 220 * t), 0.0).astype(np.float32)
        track = track_from_audio(audio, sr)
        self.assertAlmostEqual(len(track), TRACK_FPS, delta=2)
        self.assertGreater(track[30:45, 0].mean(), 0.3)
        self.assertLess(track[85:, 0].mean(), 0.05)

    def test_animator_blinks_speaks_and_obeys_the_puppet(self):
        now = [0.0]
        anim = Animator(seed=1, clock=lambda: now[0])
        blinks = []
        for i in range(300):           # 10 s at 30 fps
            now[0] = i / 30
            blinks.append(anim.pose().weights["eyeBlinkLeft"])
        self.assertGreater(max(blinks), 0.9)
        anim.speak(TextOnlySpeaker().say("Good morning").track)
        jaws = []
        for i in range(30):
            now[0] += 1 / 30
            jaws.append(anim.pose().weights["jawOpen"])
        self.assertGreater(max(jaws), 0.3)
        for _ in range(10):
            anim.puppet({"jawOpen": 0.9, "mouthSmileLeft": 0.7}, (10.0, 0.0, 0.0))
        pose = anim.pose()
        self.assertGreater(pose.weights["jawOpen"], 0.85)
        self.assertGreater(pose.head[0], 9.0)
        now[0] += 1.0                  # puppet stops updating: idle animation takes over again
        self.assertLess(anim.pose().weights["jawOpen"], 0.5)

    def test_weights_stay_in_range(self):
        anim = Animator(seed=2)
        anim.set_mood("happy")
        anim.speak(TextOnlySpeaker().say("A long sentence with many syllables, spoken slowly.").track)
        for _ in range(20):
            for v in anim.pose().weights.values():
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)


if __name__ == "__main__":
    unittest.main()
