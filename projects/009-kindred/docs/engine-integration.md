# Rendering the avatar in a game engine

The avatar is a standard **binary glTF 2.0** file with **morph targets** named after ARKit blendshapes, plus a
**WebSocket stream** of weights and head angles ([protocol.md](protocol.md)). Any engine that can load glTF and
open a WebSocket can render it. The repository includes a complete Godot client; Unity and Unreal follow the
same three steps.

## What the engine receives

| | Contents |
|---|---|
| Rig (`avatar` message, or `output/<name>.glb`) | one mesh, four primitives: `face` (textured), `teeth`, `mouth` (cavity) and `backdrop` (hair, ears, neck); 12 morph targets on every primitive; unlit materials (`KHR_materials_unlit`); target names in `mesh.extras.targetNames` |
| Pose (`pose` message, 30 Hz) | `w`: weight per morph target (0..1, zeros omitted); `head`: yaw, pitch, roll in degrees, applied about the top of the neck (0, −0.11, −0.06) m |
| Captions and state | `caption` (speaker, text) and `state` (idle, listening, thinking, speaking) |

Coordinates are glTF's: metres, +Y up, the face looking toward +Z.

## Godot 4 (included)

```powershell
.venv\Scripts\python -m kindred serve-avatar --say "Hello Edith, shall we talk about your garden?"
```

Open `engine/godot` in Godot 4.3 or later and press **Play**. The client (`kindred_client.gd`):

1. connects and receives the rig as base64 glTF;
2. loads it at runtime with `GLTFDocument.append_from_buffer` and `generate_scene`;
3. maps names to indices with `MeshInstance3D.find_blend_shape_by_name` and applies smoothed weights each frame;
4. rotates a pivot node by the head angles (Godot's YXZ Euler order matches the Python renderer);
5. shows large captions and a small state light, and replies with `ready`.

It uses the Compatibility renderer so it runs on modest hardware. Command-line options after `--`:
`--server=ws://host:port`, `--glb=path` (offline preview with idle blinking), `--quit-after=seconds`,
`--screenshot=file.png`.

## Unity

- Load the rig with **glTFast** (`new GltfImport().LoadGltfBinary(bytes)`, then `InstantiateMainSceneAsync`);
  morph targets become `SkinnedMeshRenderer` blend shapes.
- Receive messages with any WebSocket client (e.g. NativeWebSocket) and parse with `JsonUtility` or Newtonsoft.
- Each frame: `renderer.SetBlendShapeWeight(mesh.GetBlendShapeIndex(name), weight * 100f)`. Unity uses 0..100.
- Head: Unity is left-handed, so negate yaw and roll when building the rotation from the angles.

## Unreal Engine

- Load the rig at runtime with the **glTFRuntime** plugin; morph targets become skeletal-mesh morph targets.
- Use the built-in **WebSockets** module (`FWebSocketsModule::Get().CreateWebSocket`).
- Each tick: `SkeletalMeshComponent->SetMorphTarget(FName(name), weight)`.
- Unreal uses centimetres and +Z up: scale by 100 and swap axes when placing the head.
- For photoreal results, the same ARKit-named weights can drive a **MetaHuman** face through Live Link, which is
  the natural next step beyond the photo-mesh avatar.

## Checking a rig without an engine

```powershell
.venv\Scripts\python -m kindred build-avatar --preview      # writes output/companion.glb and an expressions sheet
```

The `.glb` also opens directly in Blender, or in any web glTF viewer, with the morph targets listed by name.
