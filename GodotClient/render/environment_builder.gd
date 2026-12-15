extends Node3D
## 实验室环境、灯光、HDRI、CC0 静态装饰道具、实验台框架与底座状态环（EnvironmentBuilder）。
##
## 支持 3 种一键切换的视觉环境风格（全部纯显示，零物理参与）：
##   - "studio"    : 深色工业风机器人实验室（默认，含墙面、信息屏、机柜与 CC0 道具）
##   - "white_cyc" : 科研白棚摄影室（浅中性棚拍背景，适合论文配图与模型展示）
##   - "minimal"   : 极简高帧率视口（仅网格地坪 + 实验台框架，隐藏墙面与装饰道具）

const HDRI_PATH := "res://assets/hdri/studio_small_08_1k.hdr"
const FLOOR_Y := -0.742
const WALL_LEFT_INNER_X := -1.24
const CABINET_TOP_Y := 0.111

const STYLE_LABELS := {
	"studio": "实验室",
	"white_cyc": "科研白棚",
	"minimal": "极简视口",
}

const PROP_DEFS: Array = [
	{"name": "LabShelf",
		"file": "res://assets/props/steel_frame_shelves_01/steel_frame_shelves_01_1k.gltf",
		"height_m": 1.80, "wall": "left", "z": -0.05, "yaw": 90.0, "anchor": "floor"},
	{"name": "Barrel",
		"file": "res://assets/props/Barrel_01/Barrel_01_1k.gltf",
		"height_m": 0.72, "x": -0.98, "z": 0.65, "yaw": 24.0, "anchor": "floor"},
	{"name": "WetFloorSign",
		"file": "res://assets/props/WetFloorSign_01/WetFloorSign_01_1k.gltf",
		"height_m": 0.62, "x": -0.28, "z": 0.82, "yaw": -32.0, "anchor": "floor"},
	{"name": "BenchVice",
		"file": "res://assets/props/bench_vice_01/bench_vice_01_1k.gltf",
		"height_m": 0.26, "x": 1.02, "z": 0.74, "yaw": 70.0, "anchor": "cabinet"},
	{"name": "BunsenBurner",
		"file": "res://assets/props/bunsen_burner/bunsen_burner_1k.gltf",
		"height_m": 0.17, "x": 1.13, "z": 0.65, "yaw": 0.0, "anchor": "cabinet"},
]

static var _floor_shader_res: Shader = null

var _env: Environment = null
var _hdri_tex: Texture2D = null
var _studio_sky: Sky = null
var _white_sky: Sky = null
var _key_light: DirectionalLight3D = null
var _fill_light: DirectionalLight3D = null
var _rim_light: DirectionalLight3D = null
var _bounce_light: DirectionalLight3D = null
var _task_lamp: OmniLight3D = null
var _edge_lamp: OmniLight3D = null
var _floor_mat: ShaderMaterial = null
var _room_root: Node3D = null
var _props_root: Node3D = null
var _table_root: Node3D = null
var _status_ring_mat: StandardMaterial3D = null
var _ring_phase: float = 0.0
var _ring_motion: bool = false
var _ring_mode: String = ""
var _style: String = "studio"


func _ready() -> void:
	_setup_environment()
	_setup_lights()
	_setup_floor()
	_setup_room()
	_setup_props()
	_setup_status_ring()


func get_environment() -> Environment:
	return _env


func get_key_light() -> DirectionalLight3D:
	return _key_light


func current_style() -> String:
	return _style


func set_style(style: String) -> void:
	if not STYLE_LABELS.has(style):
		style = "studio"
	_style = style
	var is_studio := style == "studio"
	var is_white := style == "white_cyc"
	if _room_root != null:
		_room_root.visible = is_studio
	if _props_root != null:
		_props_root.visible = is_studio
	if _env != null:
		if is_white:
			if _white_sky == null:
				_white_sky = _make_white_sky()
			_env.sky = _white_sky
			_env.background_energy_multiplier = 0.72
			_env.ambient_light_energy = 0.28
			_env.tonemap_exposure = 0.80
			_env.fog_enabled = true
			_env.fog_light_color = Color(0.76, 0.79, 0.84)
			_env.fog_density = 0.004
			_env.adjustment_brightness = 0.98
			_env.adjustment_contrast = 1.06
			_env.adjustment_saturation = 1.04
		else:
			_env.sky = _studio_sky
			_env.background_energy_multiplier = 0.42
			_env.ambient_light_energy = 0.24
			_env.tonemap_exposure = 0.88
			_env.fog_enabled = true
			_env.fog_light_color = Color(0.08, 0.11, 0.15)
			_env.fog_density = 0.012
			_env.adjustment_brightness = 0.98
			_env.adjustment_contrast = 1.10
			_env.adjustment_saturation = 1.08
	if _floor_mat != null:
		if is_white:
			_floor_mat.set_shader_parameter("base_color", Vector3(0.74, 0.77, 0.82))
			_floor_mat.set_shader_parameter("line_color", Vector3(0.56, 0.61, 0.68))
		else:
			_floor_mat.set_shader_parameter("base_color", Vector3(0.11, 0.13, 0.17))
			_floor_mat.set_shader_parameter("line_color", Vector3(0.19, 0.24, 0.31))
	if _key_light != null:
		_key_light.light_energy = 0.95 if is_white else 1.25
		_key_light.light_color = Color(1.0, 0.99, 0.97) if is_white else Color(1.0, 0.965, 0.92)
	if _fill_light != null:
		_fill_light.light_energy = 0.42 if is_white else 0.42
	if _rim_light != null:
		_rim_light.light_energy = 0.35 if is_white else 0.65
	if _task_lamp != null:
		_task_lamp.visible = not is_white
	if _edge_lamp != null:
		_edge_lamp.visible = not is_white


## 根据后端 scene.table 补齐纯视觉桌腿、金属包边与走线槽。
func build_table_frame(scene: Dictionary) -> void:
	if _table_root != null:
		_table_root.queue_free()
	_table_root = Node3D.new()
	_table_root.name = "TableFrame"
	add_child(_table_root)
	var t: Dictionary = scene.get("table", {})
	var c: Array = t.get("center", [0.3, 0.0, -0.02])
	var h: Array = t.get("half", [0.32, 0.3, 0.02])
	var gx := float(c[0])
	var gy := float(c[2])
	var gz := -float(c[1])
	var hx := float(h[0])
	var hz := float(h[1])
	var steel := _mat(Color(0.30, 0.32, 0.35), 0.68, 0.32)
	var steel_light := _mat(Color(0.46, 0.48, 0.51), 0.55, 0.38)
	var foot := _mat(Color(0.10, 0.11, 0.12), 0.2, 0.75)
	var leg_h := absf(gy - 0.02 - FLOOR_Y)
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 1.0]:
			var lx: float = gx + float(sx) * (hx - 0.055)
			var lz: float = gz + float(sz) * (hz - 0.055)
			_add_box(_table_root, Vector3(0.042, leg_h, 0.042),
				Vector3(lx, FLOOR_Y + leg_h * 0.5, lz), steel)
			_add_box(_table_root, Vector3(0.07, 0.014, 0.07),
				Vector3(lx, -0.735, lz), foot)
	_add_box(_table_root, Vector3(2.0 * hx - 0.11, 0.03, 0.03),
		Vector3(gx, FLOOR_Y + leg_h * 0.28, gz - (hz - 0.055)), steel_light)
	_add_box(_table_root, Vector3(2.0 * hx - 0.11, 0.03, 0.03),
		Vector3(gx, FLOOR_Y + leg_h * 0.28, gz + (hz - 0.055)), steel_light)
	_add_box(_table_root, Vector3(2.0 * hx + 0.012, 0.014, 0.012),
		Vector3(gx, gy - 0.004, gz - hz), steel_light)
	_add_box(_table_root, Vector3(2.0 * hx + 0.012, 0.014, 0.012),
		Vector3(gx, gy - 0.004, gz + hz), steel_light)
	_add_box(_table_root, Vector3(0.012, 0.014, 2.0 * hz),
		Vector3(gx - hx, gy - 0.004, gz), steel_light)
	_add_box(_table_root, Vector3(0.012, 0.014, 2.0 * hz),
		Vector3(gx + hx, gy - 0.004, gz), steel_light)
	_add_box(_table_root, Vector3(0.42, 0.035, 0.07),
		Vector3(gx + hx * 0.35, gy - 0.10, gz + hz * 0.55),
		_mat(Color(0.22, 0.24, 0.27), 0.3, 0.55))


## 更新机械臂底座 LED 状态环颜色（待机绿 / 运动亮青 / 暂停橙）。
func update_status_ring(state: Dictionary) -> void:
	if _status_ring_mat == null:
		return
	var motion: Dictionary = state.get("motion", {})
	var moving := bool(motion.get("active", false))
	var paused := bool(state.get("paused", false))
	var mode := "pause" if paused else ("move" if moving else "idle")
	if mode == _ring_mode:
		return
	_ring_mode = mode
	if paused:
		_ring_motion = false
		_status_ring_mat.emission = Color(1.0, 0.62, 0.15)
		_status_ring_mat.albedo_color = Color(0.95, 0.62, 0.18)
		_status_ring_mat.emission_energy_multiplier = 1.2
	elif moving:
		_ring_motion = true
		_status_ring_mat.emission = Color(0.15, 0.95, 0.72)
		_status_ring_mat.albedo_color = Color(0.25, 0.95, 0.70)
		_status_ring_mat.emission_energy_multiplier = 2.6
	else:
		_ring_motion = false
		_ring_phase = 0.0
		_status_ring_mat.emission = Color(0.15, 0.85, 0.50)
		_status_ring_mat.albedo_color = Color(0.20, 0.80, 0.52)
		_status_ring_mat.emission_energy_multiplier = 0.9


func tick(delta: float) -> void:
	if _ring_motion and _status_ring_mat != null:
		_ring_phase = wrapf(_ring_phase + delta * 7.0, 0.0, TAU)
		_status_ring_mat.emission_energy_multiplier = 2.6 + 0.5 * sin(_ring_phase)


# ------------------------------------------------------------------ 内部构建
func _setup_environment() -> void:
	var we := WorldEnvironment.new()
	we.name = "Environment"
	var env := Environment.new()
	_hdri_tex = null
	if OS.get_environment("EAI_NO_HDRI") != "1":
		_hdri_tex = _load_hdri()
	if _hdri_tex != null:
		_studio_sky = Sky.new()
		var pano := PanoramaSkyMaterial.new()
		pano.panorama = _hdri_tex
		pano.filter = true
		_studio_sky.sky_material = pano
		_studio_sky.radiance_size = Sky.RADIANCE_SIZE_256
	else:
		_studio_sky = _make_procedural_sky()
	env.background_mode = Environment.BG_SKY
	env.sky = _studio_sky
	env.background_energy_multiplier = 0.42
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_sky_contribution = 0.70
	env.ambient_light_energy = 0.24
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 0.88
	env.tonemap_white = 1.18
	env.fog_enabled = true
	env.fog_light_color = Color(0.08, 0.11, 0.15)
	env.fog_light_energy = 0.9
	env.fog_density = 0.012
	env.fog_sky_affect = 0.22
	env.adjustment_enabled = true
	env.adjustment_brightness = 0.98
	env.adjustment_contrast = 1.10
	env.adjustment_saturation = 1.08
	we.environment = env
	add_child(we)
	_env = env


func _setup_lights() -> void:
	_key_light = DirectionalLight3D.new()
	_key_light.name = "KeyLight"
	_key_light.rotation_degrees = Vector3(-64, -34, 0)
	_key_light.light_energy = 1.25
	_key_light.light_color = Color(1.0, 0.965, 0.92)
	_key_light.shadow_enabled = true
	_key_light.shadow_bias = 0.02
	_key_light.shadow_normal_bias = 0.8
	_key_light.directional_shadow_max_distance = 9.0
	_key_light.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	_key_light.directional_shadow_split_1 = 0.3
	_key_light.directional_shadow_split_2 = 1.0
	_key_light.directional_shadow_blend_splits = true
	add_child(_key_light)

	_fill_light = DirectionalLight3D.new()
	_fill_light.name = "FillLight"
	_fill_light.rotation_degrees = Vector3(-18, 150, 0)
	_fill_light.light_energy = 0.42
	_fill_light.light_color = Color(0.86, 0.90, 1.0)
	_fill_light.shadow_enabled = false
	add_child(_fill_light)

	_rim_light = DirectionalLight3D.new()
	_rim_light.name = "RimLight"
	_rim_light.rotation_degrees = Vector3(-70, 210, 0)
	_rim_light.light_energy = 0.65
	_rim_light.light_color = Color(0.75, 0.88, 1.0)
	_rim_light.shadow_enabled = false
	add_child(_rim_light)

	_bounce_light = DirectionalLight3D.new()
	_bounce_light.name = "BounceLight"
	_bounce_light.rotation_degrees = Vector3(60, 20, 0)
	_bounce_light.light_energy = 0.12
	_bounce_light.light_color = Color(0.95, 0.94, 0.92)
	_bounce_light.shadow_enabled = false
	add_child(_bounce_light)

	_task_lamp = OmniLight3D.new()
	_task_lamp.name = "TaskLight"
	_task_lamp.position = Vector3(0.34, 1.05, 0.10)
	_task_lamp.light_energy = 0.85
	_task_lamp.light_color = Color(1.0, 0.92, 0.80)
	_task_lamp.omni_range = 2.6
	_task_lamp.omni_attenuation = 1.6
	_task_lamp.shadow_enabled = false
	add_child(_task_lamp)

	_edge_lamp = OmniLight3D.new()
	_edge_lamp.name = "EdgeLight"
	_edge_lamp.position = Vector3(-0.55, 0.95, -0.55)
	_edge_lamp.light_energy = 0.38
	_edge_lamp.light_color = Color(0.66, 0.82, 1.0)
	_edge_lamp.omni_range = 2.2
	_edge_lamp.omni_attenuation = 1.5
	_edge_lamp.shadow_enabled = false
	add_child(_edge_lamp)


func _setup_status_ring() -> void:
	var mi := MeshInstance3D.new()
	mi.name = "StatusRing"
	var torus := TorusMesh.new()
	torus.inner_radius = 0.100
	torus.outer_radius = 0.113
	torus.rings = 32
	torus.ring_segments = 8
	mi.mesh = torus
	_status_ring_mat = _mat(Color(0.18, 0.85, 0.55), 0.2, 0.35,
		Color(0.15, 0.85, 0.50), 0.9)
	mi.material_override = _status_ring_mat
	mi.position = Vector3(0.0, 0.008, 0.0)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)


func _setup_floor() -> void:
	var floor_mi := MeshInstance3D.new()
	floor_mi.name = "Floor"
	var pm := PlaneMesh.new()
	pm.size = Vector2(10, 10)
	floor_mi.mesh = pm
	_floor_mat = ShaderMaterial.new()
	_floor_mat.shader = _floor_shader()
	floor_mi.material_override = _floor_mat
	floor_mi.position = Vector3(0.3, FLOOR_Y, 0.0)
	add_child(floor_mi)


func _setup_room() -> void:
	var root := Node3D.new()
	root.name = "LabRoom"
	add_child(root)
	_room_root = root
	var wall := _mat(Color(0.14, 0.17, 0.22), 0.0, 0.88)
	var wall_hi := _mat(Color(0.10, 0.125, 0.17), 0.0, 0.84)
	var trim := _mat(Color(0.08, 0.10, 0.13), 0.20, 0.55)
	var steel := _mat(Color(0.32, 0.36, 0.41), 0.65, 0.35)
	var rubber := _mat(Color(0.10, 0.115, 0.14), 0.0, 0.92)
	var safety := _mat(Color(0.82, 0.62, 0.14), 0.05, 0.55)
	var glass := _mat(Color(0.18, 0.28, 0.40), 0.45, 0.08, Color(0.12, 0.22, 0.34), 0.28)
	var panel_light := _mat(Color(0.95, 0.97, 1.0), 0.0, 0.4, Color(0.92, 0.96, 1.0), 1.1)

	_add_box(root, Vector3(5.4, 2.9, 0.08), Vector3(0.35, 0.70, 1.16), wall)
	_add_box(root, Vector3(0.08, 2.9, 3.6), Vector3(-1.28, 0.70, 0.0), wall_hi)
	_add_box(root, Vector3(5.4, 0.16, 0.05), Vector3(0.35, -0.66, 1.10), trim)
	_add_box(root, Vector3(0.05, 0.16, 3.6), Vector3(-1.22, -0.66, 0.0), trim)
	for i in 6:
		var x := -1.1 + 0.9 * i
		_add_box(root, Vector3(0.012, 2.55, 0.012), Vector3(x, 0.70, 1.112), wall_hi)
	_add_box(root, Vector3(3.9, 0.025, 0.012), Vector3(0.55, 1.05, 1.108),
		_mat(Color(0.06, 0.72, 0.50), 0.2, 0.35, Color(0.06, 0.72, 0.50), 0.8))
	_add_box(root, Vector3(1.26, 1.06, 0.03), Vector3(1.18, 0.62, 1.10), trim)
	_add_box(root, Vector3(1.16, 0.96, 0.02), Vector3(1.18, 0.62, 1.085), glass)
	_add_box(root, Vector3(0.035, 0.96, 0.035), Vector3(1.18, 0.62, 1.082), trim)
	_add_box(root, Vector3(1.16, 0.035, 0.035), Vector3(1.18, 0.62, 1.082), trim)
	for z in [0.55, -0.35]:
		_add_box(root, Vector3(1.55, 0.05, 0.42), Vector3(0.35, 1.90, float(z)), panel_light)
		_add_box(root, Vector3(1.62, 0.03, 0.48), Vector3(0.35, 1.935, float(z)), steel)
		var lamp := OmniLight3D.new()
		lamp.position = Vector3(0.35, 1.74, float(z))
		lamp.light_energy = 0.55
		lamp.light_color = Color(0.96, 0.98, 1.0)
		lamp.omni_range = 4.2
		lamp.shadow_enabled = false
		root.add_child(lamp)
	_add_box(root, Vector3(1.24, 0.008, 1.04), Vector3(0.30, -0.736, 0.0), rubber)
	for z in [-0.545, 0.545]:
		_add_box(root, Vector3(1.28, 0.004, 0.04), Vector3(0.30, -0.732, z), safety)
	for x in [-0.345, 0.945]:
		_add_box(root, Vector3(0.04, 0.004, 1.08), Vector3(x, -0.732, 0.0), safety)
	var screen := _mat(Color(0.04, 0.05, 0.07), 0.35, 0.22)
	_add_box(root, Vector3(1.18, 0.68, 0.04), Vector3(-0.55, 0.90, 1.10), screen)
	var glow_screen := _mat(Color(0.04, 0.11, 0.12), 0.12, 0.25, Color(0.04, 0.16, 0.14), 0.55)
	_add_box(root, Vector3(1.10, 0.60, 0.012), Vector3(-0.55, 0.90, 1.077), glow_screen)
	var t1 := Label3D.new()
	t1.text = "EAI LAB · 具身智能实验室"
	t1.font_size = 46
	t1.pixel_size = 0.0011
	t1.modulate = Color(0.92, 0.98, 0.96)
	t1.outline_size = 0
	t1.billboard = BaseMaterial3D.BILLBOARD_DISABLED
	t1.rotation_degrees = Vector3(0, 180, 0)
	t1.position = Vector3(-0.55, 0.97, 1.070)
	root.add_child(t1)
	var t2 := Label3D.new()
	t2.text = "MuJoCo 4  ·  RGB-D Vision  ·  Imitation & RL"
	t2.font_size = 22
	t2.pixel_size = 0.0011
	t2.modulate = Color(0.55, 0.88, 0.76)
	t2.outline_size = 0
	t2.rotation_degrees = Vector3(0, 180, 0)
	t2.position = Vector3(-0.55, 0.81, 1.070)
	root.add_child(t2)
	var cab := _mat(Color(0.20, 0.22, 0.25), 0.45, 0.42)
	var cab_hi := _mat(Color(0.33, 0.36, 0.40), 0.55, 0.36)
	_add_box(root, Vector3(0.42, 0.84, 0.34), Vector3(1.02, -0.322, 0.74), cab)
	for i in 3:
		_add_box(root, Vector3(0.40, 0.006, 0.02), Vector3(1.02, -0.50 + 0.22 * i, 0.565), cab_hi)
	_add_box(root, Vector3(0.03, 0.10, 0.02), Vector3(1.18, -0.30, 0.563), cab_hi)
	_add_box(root, Vector3(0.05, 0.012, 0.012), Vector3(0.90, 0.06, 0.565),
		_mat(Color(0.15, 0.9, 0.5), 0.0, 0.3, Color(0.10, 0.9, 0.45), 2.2))
	_add_box(root, Vector3(0.44, 0.02, 0.36), Vector3(1.02, 0.10, 0.74), cab_hi)


func _setup_props() -> void:
	if _props_root != null:
		return
	_props_root = Node3D.new()
	_props_root.name = "DecorProps"
	add_child(_props_root)
	if OS.get_environment("EAI_NO_PROPS") == "1":
		return
	for def in PROP_DEFS:
		_spawn_prop(def)


func _spawn_prop(def: Dictionary) -> void:
	var path := str(def.get("file", ""))
	if path == "" or not ResourceLoader.exists(path):
		return
	var res: Resource = load(path)
	if res == null or not (res is PackedScene):
		return
	var inst: Node = (res as PackedScene).instantiate()
	if inst == null or not (inst is Node3D):
		if inst != null:
			inst.free()
		return
	var raw := _node_aabb(inst)
	if raw.size.y <= 0.001:
		inst.free()
		return
	var target_h := float(def.get("height_m", 0.8))
	var s := target_h / raw.size.y
	var basis := Basis(Vector3.UP, deg_to_rad(float(def.get("yaw", 0.0)))) \
		* Basis.from_scale(Vector3.ONE * s)
	var box := _basis_aabb(raw, basis)
	var surface_y := CABINET_TOP_Y if str(def.get("anchor", "floor")) == "cabinet" else FLOOR_Y
	var gx := float(def.get("x", 0.0))
	var gz := float(def.get("z", 0.0))
	if str(def.get("wall", "")) == "left":
		gx = WALL_LEFT_INNER_X + box.size.x * 0.5 + float(def.get("gap", 0.025))
	var holder := Node3D.new()
	holder.name = str(def.get("name", "Prop"))
	holder.transform = Transform3D(basis, Vector3(
		gx - (box.position.x + box.size.x * 0.5),
		surface_y - box.position.y,
		gz - (box.position.z + box.size.z * 0.5)))
	holder.add_child(inst)
	_props_root.add_child(holder)


func _load_hdri() -> Texture2D:
	if not ResourceLoader.exists(HDRI_PATH):
		return null
	var res: Resource = load(HDRI_PATH)
	if res == null or not (res is Texture2D):
		return null
	return res as Texture2D


func _make_procedural_sky() -> Sky:
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.14, 0.17, 0.22)
	sky_mat.sky_horizon_color = Color(0.22, 0.26, 0.32)
	sky_mat.sky_curve = 0.15
	sky_mat.ground_bottom_color = Color(0.07, 0.08, 0.11)
	sky_mat.ground_horizon_color = Color(0.14, 0.16, 0.20)
	sky_mat.sun_angle_max = 45.0
	sky.sky_material = sky_mat
	return sky


func _make_white_sky() -> Sky:
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.70, 0.74, 0.80)
	sky_mat.sky_horizon_color = Color(0.80, 0.83, 0.87)
	sky_mat.sky_curve = 0.22
	sky_mat.ground_bottom_color = Color(0.68, 0.71, 0.76)
	sky_mat.ground_horizon_color = Color(0.78, 0.81, 0.85)
	sky_mat.sun_angle_max = 45.0
	sky.sky_material = sky_mat
	return sky


static func _floor_shader() -> Shader:
	if _floor_shader_res == null:
		var sh := Shader.new()
		sh.code = """
shader_type spatial;
uniform vec3 base_color : source_color = vec3(0.11, 0.13, 0.17);
uniform vec3 line_color : source_color = vec3(0.19, 0.24, 0.31);
uniform float fine = 0.25;
uniform float coarse = 1.0;
varying vec3 wpos;
void vertex() {
    wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}
void fragment() {
    vec2 f = abs(fract(wpos.xz / fine - 0.5) - 0.5);
    float fine_line = smoothstep(0.03, 0.0, min(f.x, f.y));
    vec2 c = abs(fract(wpos.xz / coarse - 0.5) - 0.5);
    float coarse_line = smoothstep(0.012, 0.0, min(c.x, c.y));
    float dist = length(wpos.xz - vec2(0.3, 0.0));
    float fade = 1.0 - smoothstep(3.0, 6.0, dist);
    vec3 col = mix(base_color, line_color, fine_line * 0.45 * fade);
    col = mix(col, line_color * 0.9, coarse_line * 0.55 * fade);
    col *= 1.0 - 0.18 * smoothstep(1.2, 4.2, dist);
    ALBEDO = col;
    ROUGHNESS = 0.34;
    METALLIC = 0.08;
}
"""
		_floor_shader_res = sh
	return _floor_shader_res


static func _mat(
	color: Color,
	metallic: float = 0.0,
	roughness: float = 0.6,
	emission: Color = Color.BLACK,
	emission_energy: float = 0.0
) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	m.metallic = metallic
	m.roughness = roughness
	if emission_energy > 0.0:
		m.emission_enabled = true
		m.emission = emission
		m.emission_energy_multiplier = emission_energy
	return m


static func _add_box(
	parent: Node3D,
	size: Vector3,
	pos: Vector3,
	mat: Material,
	rot_deg: Vector3 = Vector3.ZERO
) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = size
	mi.mesh = b
	mi.material_override = mat
	mi.position = pos
	mi.rotation_degrees = rot_deg
	parent.add_child(mi)
	return mi


func _node_aabb(node: Node) -> AABB:
	var acc: Array = []
	_accumulate_mesh_aabb(node, Transform3D.IDENTITY, acc)
	return AABB() if acc.is_empty() else (acc[0] as AABB)


func _accumulate_mesh_aabb(node: Node, xf: Transform3D, acc: Array) -> void:
	var t := xf
	var n3 := node as Node3D
	if n3 != null:
		t = xf * n3.transform
	var mi := node as MeshInstance3D
	if mi != null and mi.mesh != null:
		var b := _basis_aabb(mi.mesh.get_aabb(), t.basis)
		b.position += t.origin
		if acc.is_empty():
			acc.append(b)
		else:
			acc[0] = (acc[0] as AABB).merge(b)
	for c in node.get_children():
		_accumulate_mesh_aabb(c, t, acc)


static func _basis_aabb(a: AABB, b: Basis) -> AABB:
	var mn := Vector3(INF, INF, INF)
	var mx := Vector3(-INF, -INF, -INF)
	for i in 8:
		var c := a.position + Vector3(
			float(i & 1) * a.size.x,
			float((i >> 1) & 1) * a.size.y,
			float((i >> 2) & 1) * a.size.z)
		var w := b * c
		mn = mn.min(w)
		mx = mx.max(w)
	return AABB(mn, mx - mn)
