import base64
import json
import socket
import time
import unittest

from kindred.avatar.animator import Animator
from kindred.avatar.gltf import export_glb, read_glb
from kindred.avatar.rig import FaceRig
from kindred.bridge import protocol as P
from kindred.bridge.server import EngineBridge


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ProtocolTests(unittest.TestCase):
    def test_round_trip_every_message(self):
        for cls in P.MESSAGES.values():
            msg = cls()
            back = P.decode(msg.encode())
            self.assertIsInstance(back, cls)
            self.assertEqual(back, msg)

    def test_unknown_and_malformed(self):
        with self.assertRaises(P.ProtocolError):
            P.decode('{"type": "teleport"}')
        with self.assertRaises(P.ProtocolError):
            P.decode("not json")

    def test_pose_frames_are_compact(self):
        frame = P.pose_message(Animator(seed=0).pose())
        self.assertTrue(all(v >= 0.001 for v in frame.w.values()))
        self.assertLess(len(frame.encode()), 400)


class BridgeTests(unittest.TestCase):
    def test_engine_session(self):
        from websockets.sync.client import connect

        rig = FaceRig.canonical()
        port = free_port()
        bridge = EngineBridge(Animator(seed=0), "companion", export_glb(rig), rig.blendshape_names,
                              port=port, rate_hz=30).start()
        try:
            with connect(f"ws://127.0.0.1:{port}", max_size=2 ** 24) as ws:
                hello = json.loads(ws.recv(timeout=5))
                self.assertEqual(hello["type"], "hello")
                self.assertEqual(hello["protocol"], P.PROTOCOL)
                avatar = json.loads(ws.recv(timeout=5))
                doc, _ = read_glb(base64.b64decode(avatar["glb_base64"]))
                self.assertEqual(doc["meshes"][0]["extras"]["targetNames"], rig.blendshape_names)
                ws.send(P.Ready(engine="test", version="1", morph_targets=12).encode())
                bridge.caption("avatar", "Hello Edith")
                kinds, poses = set(), 0
                deadline = time.time() + 3
                while time.time() < deadline and (poses < 5 or "caption" not in kinds):
                    msg = json.loads(ws.recv(timeout=2))
                    kinds.add(msg["type"])
                    poses += msg["type"] == "pose"
                self.assertGreaterEqual(poses, 5)
                self.assertIn("caption", kinds)
            for _ in range(20):
                if bridge.ready_clients:
                    break
                time.sleep(0.05)
            self.assertEqual(bridge.ready_clients[0].morph_targets, 12)
        finally:
            bridge.stop()


if __name__ == "__main__":
    unittest.main()
