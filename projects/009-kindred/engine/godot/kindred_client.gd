extends Node3D
## Kindred engine client.
##
## Connects to the Python side over WebSocket (protocol "kindred/1", see
## docs/protocol.md), loads the avatar's glTF rig at runtime, and applies the
## streamed morph-target weights and head rotation every frame. Captions are
## shown large at the bottom of the screen.
##
## Command-line options (after `--`):
##   --server=ws://host:port     server to connect to (default ws://127.0.0.1:8765)
##   --glb=path                  load a local .glb instead (offline preview with idle blinking)
##   --screenshot=path.png       save a screenshot after --quit-after seconds, then quit
##   --quit-after=seconds        quit automatically (for automated checks)

const PROTOCOL := "kindred/1"
const PIVOT := Vector3(0.0, -0.11, -0.06)   # top of the neck, matches kindred/avatar/render.py
const SMOOTHING := 18.0                     # how quickly weights follow the stream (1/s)

var server_url := "ws://127.0.0.1:8765"
var socket := WebSocketPeer.new()
var connected := false
var retry_in := 0.0

var head_pivot: Node3D
var avatar: Node3D
var meshes: Array[MeshInstance3D] = []
var target_weights := {}
var current_weights := {}
var target_head := Vector3.ZERO
var current_head := Vector3.ZERO
var morph_count := 0
var offline := false
var clock := 0.0
var next_blink := 2.0

var caption_panel: PanelContainer
var caption_who: Label
var caption_text: Label
var caption_age := 0.0
var status_label: Label
var state_dot: ColorRect

var options := {}


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--") and "=" in arg:
			var kv := arg.substr(2).split("=", true, 1)
			options[kv[0]] = kv[1]
	server_url = options.get("server", server_url)
	_build_scene()
	_build_ui()
	if options.has("glb"):
		offline = true
		var bytes := FileAccess.get_file_as_bytes(options["glb"])
		_load_avatar(bytes, options["glb"].get_file())
		_set_status("offline preview: " + options["glb"].get_file())
	else:
		_connect()
	if options.has("quit-after"):
		var seconds := float(options["quit-after"])
		get_tree().create_timer(seconds).timeout.connect(_finish)


func _build_scene() -> void:
	var env := WorldEnvironment.new()
	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color8(236, 226, 214)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color.WHITE
	env.environment = environment
	add_child(env)

	var camera := Camera3D.new()
	camera.position = Vector3(0, -0.015, 0.62)
	camera.fov = 32.0
	add_child(camera)
	camera.make_current()

	head_pivot = Node3D.new()
	head_pivot.name = "HeadPivot"
	head_pivot.position = PIVOT
	add_child(head_pivot)


func _build_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)

	status_label = Label.new()
	status_label.position = Vector2(16, 12)
	status_label.add_theme_font_size_override("font_size", 14)
	status_label.add_theme_color_override("font_color", Color8(82, 81, 78))
	layer.add_child(status_label)

	state_dot = ColorRect.new()
	state_dot.size = Vector2(14, 14)
	state_dot.position = Vector2(get_viewport().get_visible_rect().size.x - 30, 16)
	state_dot.color = Color8(180, 180, 176)
	layer.add_child(state_dot)

	caption_panel = PanelContainer.new()
	caption_panel.anchor_left = 0.0
	caption_panel.anchor_right = 1.0
	caption_panel.anchor_top = 1.0
	caption_panel.anchor_bottom = 1.0
	caption_panel.offset_left = 20
	caption_panel.offset_right = -20
	caption_panel.offset_top = -190
	caption_panel.offset_bottom = -20
	var style := StyleBoxFlat.new()
	style.bg_color = Color(1, 1, 1, 0.92)
	style.set_corner_radius_all(14)
	style.content_margin_left = 22
	style.content_margin_right = 22
	style.content_margin_top = 14
	style.content_margin_bottom = 14
	caption_panel.add_theme_stylebox_override("panel", style)
	layer.add_child(caption_panel)

	var box := VBoxContainer.new()
	caption_panel.add_child(box)
	caption_who = Label.new()
	caption_who.add_theme_font_size_override("font_size", 18)
	caption_who.add_theme_color_override("font_color", Color8(82, 81, 78))
	box.add_child(caption_who)
	caption_text = Label.new()
	caption_text.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	caption_text.add_theme_font_size_override("font_size", 30)   # large: many residents have low vision
	caption_text.add_theme_color_override("font_color", Color8(11, 11, 11))
	box.add_child(caption_text)
	caption_panel.visible = false


# ---------------------------------------------------------------- networking
func _connect() -> void:
	socket = WebSocketPeer.new()
	socket.inbound_buffer_size = 1 << 24        # the avatar message carries the whole rig
	var err := socket.connect_to_url(server_url)
	_set_status("connecting to %s ..." % server_url if err == OK else "cannot connect: %s" % error_string(err))


func _poll_socket(delta: float) -> void:
	socket.poll()
	var state := socket.get_ready_state()
	if state == WebSocketPeer.STATE_OPEN:
		if not connected:
			connected = true
			_set_status("connected to " + server_url)
		while socket.get_available_packet_count() > 0:
			_handle(socket.get_packet().get_string_from_utf8())
	elif state == WebSocketPeer.STATE_CLOSED:
		if connected:
			connected = false
			_set_status("disconnected, retrying ...")
		retry_in -= delta
		if retry_in <= 0.0:
			retry_in = 2.0
			_connect()


func _send(message: Dictionary) -> void:
	if socket.get_ready_state() == WebSocketPeer.STATE_OPEN:
		socket.send_text(JSON.stringify(message))


func _handle(raw: String) -> void:
	var msg = JSON.parse_string(raw)
	if typeof(msg) != TYPE_DICTIONARY:
		return
	match msg.get("type", ""):
		"hello":
			if msg.get("protocol", "") != PROTOCOL:
				_set_status("protocol mismatch: server speaks %s" % msg.get("protocol", "?"))
		"avatar":
			_load_avatar(Marshalls.base64_to_raw(msg["glb_base64"]), msg.get("name", "avatar"))
			_send({"type": "ready", "engine": "Godot", "version": Engine.get_version_info()["string"],
				"morph_targets": morph_count})
		"pose":
			target_weights = msg.get("w", {})
			var h: Array = msg.get("head", [0, 0, 0])
			target_head = Vector3(h[1], h[0], h[2])     # pitch (x), yaw (y), roll (z)
		"caption":
			_show_caption(msg.get("speaker", ""), msg.get("text", ""))
		"state":
			_show_state(msg.get("state", "idle"))


# ---------------------------------------------------------------- avatar
func _load_avatar(bytes: PackedByteArray, label: String) -> void:
	var doc := GLTFDocument.new()
	var gltf_state := GLTFState.new()
	var err := doc.append_from_buffer(bytes, "", gltf_state)
	if err != OK:
		_set_status("could not load avatar: %s" % error_string(err))
		return
	if avatar:
		avatar.queue_free()
	avatar = doc.generate_scene(gltf_state)
	avatar.position = -PIVOT
	head_pivot.add_child(avatar)
	meshes.clear()
	_collect_meshes(avatar)
	morph_count = 0
	for m in meshes:
		morph_count = max(morph_count, m.mesh.get_blend_shape_count())
	_set_status("%s loaded: %d morph targets" % [label, morph_count])
	print("KINDRED avatar=%s morph_targets=%d meshes=%d" % [label, morph_count, meshes.size()])


func _collect_meshes(node: Node) -> void:
	if node is MeshInstance3D:
		meshes.append(node)
	for child in node.get_children():
		_collect_meshes(child)


func _apply_pose(delta: float) -> void:
	var k := 1.0 - exp(-delta * SMOOTHING)
	var names := {}
	for key in target_weights.keys():
		names[key] = true
	for key in current_weights.keys():
		names[key] = true
	for key in names.keys():
		var cur: float = current_weights.get(key, 0.0)
		var tgt: float = target_weights.get(key, 0.0)
		current_weights[key] = cur + (tgt - cur) * k
	current_head = current_head.lerp(target_head, k)
	head_pivot.rotation_degrees = current_head
	for m in meshes:
		for key in current_weights.keys():
			var idx := m.find_blend_shape_by_name(key)
			if idx >= 0:
				m.set_blend_shape_value(idx, current_weights[key])


func _offline_idle(delta: float) -> void:
	# Without a server: blink and breathe so the rig can be checked on its own.
	clock += delta
	var blink := 0.0
	if clock >= next_blink:
		var phase := (clock - next_blink) / 0.15
		if phase <= 1.0:
			blink = sin(PI * phase)
		else:
			next_blink = clock + randf_range(2.5, 6.0)
	target_weights = {"eyeBlinkLeft": blink, "eyeBlinkRight": blink,
		"mouthSmileLeft": 0.2, "mouthSmileRight": 0.2}
	target_head = Vector3(0.8 * sin(clock * 1.4), 2.5 * sin(clock * 0.31), 1.2 * sin(clock * 0.27))


# ---------------------------------------------------------------- UI
func _show_caption(who: String, text: String) -> void:
	caption_who.text = "You" if who == "resident" else ("Companion" if who == "avatar" else who)
	caption_text.text = text
	caption_panel.visible = text != ""
	caption_age = 0.0


func _show_state(state: String) -> void:
	var colors := {"listening": Color8(27, 175, 122), "thinking": Color8(237, 161, 0),
		"speaking": Color8(42, 120, 214), "idle": Color8(180, 180, 176)}
	state_dot.color = colors.get(state, colors["idle"])


func _set_status(text: String) -> void:
	if status_label:
		status_label.text = text


func _process(delta: float) -> void:
	if offline:
		_offline_idle(delta)
	else:
		_poll_socket(delta)
	if avatar:
		_apply_pose(delta)
	caption_age += delta
	if caption_panel.visible and caption_age > 12.0:
		caption_panel.visible = false


func _finish() -> void:
	if options.has("screenshot"):
		var image := get_viewport().get_texture().get_image()
		image.save_png(options["screenshot"])
		print("KINDRED screenshot=" + options["screenshot"])
	socket.close()
	get_tree().quit()
