"""Export a face rig as binary glTF 2.0 (.glb) with morph targets.

glTF is the interchange format every real-time engine reads: Godot loads it
at runtime, Unity through glTFast, Unreal through its glTF importer, Blender
natively. Blendshapes become morph targets whose names are stored in
``mesh.extras.targetNames``, the convention those importers use. Materials are
unlit (``KHR_materials_unlit``) because the photo texture already contains the
real lighting.
"""

from __future__ import annotations

import json
import struct

import cv2
import numpy as np

from kindred.avatar.rig import FaceRig

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
FLOAT, UINT32 = 5126, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def _srgb_to_linear(rgb) -> list[float]:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return [round(float(x), 5) for x in lin] + [1.0]


class _Builder:
    def __init__(self):
        self.bin = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def _view(self, data: bytes, target: int | None = None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.bin += data
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, array: np.ndarray, kind: str, target: int | None, minmax: bool = False) -> int:
        if array.dtype == np.uint32:
            component = UINT32
        else:
            array = array.astype(np.float32)
            component = FLOAT
        acc = {"bufferView": self._view(np.ascontiguousarray(array).tobytes(), target),
               "componentType": component, "count": int(array.shape[0]), "type": kind}
        if minmax:
            acc["min"] = [float(x) for x in array.min(axis=0)]
            acc["max"] = [float(x) for x in array.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def image(self, rgb: np.ndarray) -> int:
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        return self._view(png.tobytes())


def export_glb(rig: FaceRig) -> bytes:
    b = _Builder()
    names = rig.blendshape_names
    images, textures, materials, primitives = [], [], [], []

    for part in rig.parts:
        attributes = {"POSITION": b.accessor(part.vertices, "VEC3", ARRAY_BUFFER, minmax=True)}
        material = {"name": part.name, "extensions": {"KHR_materials_unlit": {}},
                    "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}
        if part.texture is not None:
            attributes["TEXCOORD_0"] = b.accessor(part.uvs, "VEC2", ARRAY_BUFFER)
            images.append({"bufferView": b.image(part.texture), "mimeType": "image/png", "name": part.name})
            textures.append({"source": len(images) - 1, "sampler": 0})
            material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(textures) - 1}
        else:
            material["pbrMetallicRoughness"]["baseColorFactor"] = _srgb_to_linear(part.color)
        if part.name == "backdrop":
            material["doubleSided"] = True
        materials.append(material)
        targets = [{"POSITION": b.accessor(part.deltas[n], "VEC3", ARRAY_BUFFER, minmax=True)} for n in names]
        indices = b.accessor(part.triangles.reshape(-1).astype(np.uint32), "SCALAR", ELEMENT_ARRAY_BUFFER)
        primitives.append({"attributes": attributes, "indices": indices, "material": len(materials) - 1,
                           "targets": targets, "mode": 4})

    doc = {
        "asset": {"version": "2.0", "generator": "kindred"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0,
        "scenes": [{"name": rig.name, "nodes": [0]}],
        "nodes": [{"name": "Kindred", "children": [1]},
                  {"name": "Head", "mesh": 0}],
        "meshes": [{"name": "Head", "primitives": primitives, "weights": [0.0] * len(names),
                    "extras": {"targetNames": names}}],
        "materials": materials,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "buffers": [{"byteLength": 0}],
        "bufferViews": b.views,
        "accessors": b.accessors,
        "extras": {"kindred": {"source": rig.source, "blendshapes": names}},
    }
    if images:
        doc["images"] = images
        doc["textures"] = textures
    while len(b.bin) % 4:
        b.bin.append(0)
    doc["buffers"][0]["byteLength"] = len(b.bin)

    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(b.bin)
    return (struct.pack("<III", GLB_MAGIC, 2, total)
            + struct.pack("<II", len(js), CHUNK_JSON) + js
            + struct.pack("<II", len(b.bin), CHUNK_BIN) + bytes(b.bin))


def read_glb(data: bytes) -> tuple[dict, bytes]:
    """Parse a .glb into its JSON document and binary chunk (used by tests and tools)."""
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or total != len(data):
        raise ValueError("not a glTF 2.0 binary")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != CHUNK_JSON:
        raise ValueError("first chunk must be JSON")
    doc = json.loads(data[20:20 + json_len])
    bin_len, bin_type = struct.unpack_from("<II", data, 20 + json_len)
    if bin_type != CHUNK_BIN:
        raise ValueError("second chunk must be BIN")
    start = 28 + json_len
    return doc, data[start:start + bin_len]


def accessor_array(doc: dict, binary: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    dtype = np.float32 if acc["componentType"] == FLOAT else np.uint32
    raw = np.frombuffer(binary, dtype=dtype, count=acc["count"] * width, offset=view["byteOffset"])
    return raw.reshape(acc["count"], width) if width > 1 else raw
