extends Node3D
## 3D 实验室显示：几何来自后端导出的 MuJoCo 模型（display.bodies），
## 每帧只把 state.bodies 的世界位姿套到节点上——本端不做任何物理计算。

const MJ_BASIS := Basis(Vector3(1, 0, 0), -PI / 2.0)  # MuJoCo(Z-up) -> Godot(Y-up)
# 常量基的逆也是常量：原先每个物体每帧都调用 .inverse() 重算，这里只算一次。
# 用同一表达式求值，保证数值逐位一致。
static var MJ_BASIS_INV: Basis = MJ_BASIS.inverse()

# ------------------------------------------------------------------ 真实感装饰资产
# 全部来自 Poly Haven（CC0 公共领域），只在客户端做静态视觉装饰：
# 不建碰撞体、不进物理、不参与 MuJoCo state 同步——MuJoCo 仍是唯一物理权威。
# 文件缺失或导入失败时 push_warning 并跳过，任何环境下都不会阻塞启动。
const HDRI_PATH := "res://assets/hdri/studio_small_08_1k.hdr"
const FLOOR_Y := -0.742          # 与 _setup_floor()/_build_table_frame() 一致的地面高度
const WALL_LEFT_INNER_X := -1.24 # 左墙内表面（_setup_room(): 中心 x=-1.28，厚 0.08）
const CABINET_TOP_Y := 0.111     # 右侧设备机柜顶面（机柜顶板 y=0.10、厚 0.02）
# 每条道具：file=glTF 资源路径；height_m=真实世界目标高度（米）；
# anchor=floor/cabinet（落地面）；wall=left 时按实测包围盒自动贴左墙；yaw=绕 Y 旋转（度）
const PROP_DEFS: Array = [
	# 落地金属货架：贴左墙，作为实验室储物背景
	{"name": "LabShelf",
		"file": "res://assets/props/steel_frame_shelves_01/steel_frame_shelves_01_1k.gltf",
		"height_m": 1.80, "wall": "left", "z": -0.05, "yaw": 90.0, "anchor": "floor"},
	# 工业油桶：收至左后方背景，保持前景机械臂与实验台清晰
	{"name": "Barrel",
		"file": "res://assets/props/Barrel_01/Barrel_01_1k.gltf",
		"height_m": 0.72, "x": -0.98, "z": 0.65, "yaw": 24.0, "anchor": "floor"},
	# 小心地滑警示牌：桌后偏左贴墙，安全标识
	{"name": "WetFloorSign",
		"file": "res://assets/props/WetFloorSign_01/WetFloorSign_01_1k.gltf",
		"height_m": 0.62, "x": -0.28, "z": 0.82, "yaw": -32.0, "anchor": "floor"},
	# 台钳 + 本生灯：放在右侧设备机柜顶面，远离机器人工作区、不遮挡实验台
	# 台钳旋转到长边沿 X，实测占地 0.402 x 0.295 m，才完全落在 0.44 x 0.36 m 的柜顶面内
	{"name": "BenchVice",
		"file": "res://assets/props/bench_vice_01/bench_vice_01_1k.gltf",
		"height_m": 0.26, "x": 1.02, "z": 0.74, "yaw": 70.0, "anchor": "cabinet"},
	{"name": "BunsenBurner",
		"file": "res://assets/props/bunsen_burner/bunsen_burner_1k.gltf",
		"height_m": 0.17, "x": 1.13, "z": 0.65, "yaw": 0.0, "anchor": "cabinet"},
]

const TRAIL_MAX_POINTS := 70  # TCP 彗尾最大点数，同时决定 MultiMesh 容量

# 软接触阴影（GL Compatibility 没有 SSAO，用一层柔和的圆形暗影把物体"压"在桌面上）。
# strength 用 instance uniform：每片阴影独立材质实例，才能按物体离桌高度各自淡出，
# 否则所有阴影共用一个材质，改一处会连底座阴影一起变。
const SHADOW_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled;
instance uniform float strength = 0.26;
void fragment() {
    vec2 p = UV - vec2(0.5);
    float d = length(p) * 2.0;
    float a = smoothstep(1.0, 0.05, d);
    ALBEDO = vec3(0.0);
    ALPHA = a * a * strength;
}
"""
static var _shadow_material: ShaderMaterial = null

# 轨迹小球着色器：COLOR 是 MultiMesh 逐实例颜色（use_colors=true），
# 亮度随颜色衰减、透明度随颜色淡出；不写 EMISSION（unshaded 下 EMISSION 会直接
# 加到输出上，旧点半透明时会残留亮斑），亮度全部由 ALBEDO + ALPHA 表达。
const TRAIL_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled;
void fragment() {
    ALBEDO = COLOR.rgb * 1.35;
    ALPHA = COLOR.a;
}
"""

var body_nodes: Dictionary = {}     # body name -> Node3D
var body_specs: Array = []
var camera: Camera3D
var wrist_cam: Camera3D
var cam_mode: String = "orbit"
var orbit_target := Vector3(0.30, 0.26, 0.0)   # Godot 坐标
var orbit_yaw: float = 2.32
var orbit_pitch: float = 0.36
var orbit_distance: float = 1.78
var _top_height: float = 1.55
var free_speed: float = 1.2
var _dragging := false
var _tcp_marker: MeshInstance3D
var _zone_root: Node3D
var _bodies_root: Node3D
var _trail_multi: MultiMeshInstance3D
var _trail_points: Array[Vector3] = []
var _shadow_root: Node3D
var _shadow_nodes: Dictionary = {}
var _shadow_radii: Dictionary = {}
var _link6: Node3D
var _built := false
var last_state: Dictionary = {}
var _table_root: Node3D
var _hdri_tex: Texture2D
var _props_root: Node3D
var _status_ring_mat: StandardMaterial3D
var _object_labels: Dictionary = {}
var _zone_labels: Array[Label3D] = []
var _label_root: Node3D
var show_labels := false
var _ring_phase := 0.0          # 状态环呼吸脉冲的相位（运动时累加）
var _ring_motion := false
var _ring_mode := ""            # 上一帧状态环模式，避免每帧重复写材质/分配 Color
var _debug_trail := false       # EAI_TRAIL_DEBUG 只在初始化时读一次

# ---- 真实光影（Godot 内置 SDFGI / 开源 Forward+ 实时全局光照）
# 0 = 关闭（Compatibility / 低配），1 = 均衡（默认），2 = 高画质。
var _gi_quality := 1
var _env: Environment
var _sun: DirectionalLight3D
var _low_end := false
var _contact_shadows_on := true   # 无 SSAO 时才需要软接触阴影；SSAO 开启时由它负责
var _last_scene: Dictionary = {}
var _geom_mat_cache: Dictionary = {}   # "材质名|rgba" -> StandardMaterial3D
var _props_disabled_env := false

func _ready() -> void:
	# 允许 EAI_GI=0/1/2 覆盖默认画质；默认均衡（1）。Compatibility 渲染器下自动降级。
	var eai_gi := OS.get_environment("EAI_GI")
	if eai_gi != "":
		_gi_quality = clampi(int(eai_gi), 0, 2)
	_debug_trail = OS.get_environment("EAI_TRAIL_DEBUG") != ""
	_props_disabled_env = OS.get_environment("EAI_NO_PROPS") == "1"
	_setup_environment()
	_setup_lights()
	_setup_camera()
	_setup_floor()
	_setup_room()
	_setup_props()
	_setup_trail()
	_setup_status_ring()
	_bodies_root = Node3D.new()
	_bodies_root.name = "Bodies"
	add_child(_bodies_root)
	_zone_root = Node3D.new()
	_zone_root.name = "Zones"
	add_child(_zone_root)
	_shadow_root = Node3D.new()
	_shadow_root.name = "ContactShadows"
	add_child(_shadow_root)
	_refresh_contact_shadow_flag()

func _setup_trail() -> void:
	# 末端轨迹：一串发光小球（MultiMesh 一次 draw call），让"机械臂在动"一眼可见。
	# use_colors 开启逐实例颜色：旧点渐暗渐小、新点亮而大，形成彗尾方向感。
	_trail_points.clear()
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	var sphere := SphereMesh.new()
	sphere.radius = 0.0055
	sphere.height = 0.011
	sphere.radial_segments = 8
	sphere.rings = 4
	mm.mesh = sphere
	mm.instance_count = TRAIL_MAX_POINTS
	mm.visible_instance_count = 0
	_trail_multi = MultiMeshInstance3D.new()
	_trail_multi.name = "TcpTrail"
	_trail_multi.multimesh = mm
	_trail_multi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	# 自定义 unshaded 着色器：实例颜色同时驱动亮度与透明度（StandardMaterial3D 的
	# emission 不随实例颜色衰减，旧点会一直亮着，彗尾效果出不来）。
	var sh := Shader.new()
	sh.code = TRAIL_SHADER
	var mat := ShaderMaterial.new()
	mat.shader = sh
	_trail_multi.material_override = mat
	# 实例分布在整个工作区，必须给一个足够大的包围盒，否则会被视锥剔除
	_trail_multi.custom_aabb = AABB(Vector3(-1.5, -0.2, -1.5), Vector3(3.5, 2.0, 3.5))
	add_child(_trail_multi)

func _update_trail(p: Vector3) -> void:
	if _trail_multi == null:
		return
	# 距离只算一次：原写法在同一次调用里对同一个末点算了两次 distance_to。
	var gap := INF
	if not _trail_points.is_empty():
		gap = p.distance_to(_trail_points[_trail_points.size() - 1])
	if gap > 0.25:  # 末端瞬移：清空旧彗尾
		_trail_points.clear()
	if _trail_points.is_empty() or gap > 0.0012:
		_trail_points.append(p)
		while _trail_points.size() > TRAIL_MAX_POINTS:
			_trail_points.pop_front()
		_redraw_trail()

func _redraw_trail() -> void:
	if _trail_multi == null:
		return
	var mm := _trail_multi.multimesh
	var n := _trail_points.size()
	mm.visible_instance_count = n
	for i in range(n):
		# t: 0→1 从最旧到最新；新点大而亮，旧点小而上透明，形成彗尾
		var t := float(i + 1) / float(n)
		var s := 0.45 + 0.55 * t
		mm.set_instance_transform(i, Transform3D(
			Basis.IDENTITY.scaled(Vector3.ONE * s), _trail_points[i]))
		mm.set_instance_color(i, Color(0.15, 1.0, 0.55, 0.06 + 0.94 * t * t))
	if _debug_trail:
		print("trail points=", n)

func _setup_status_ring() -> void:
	# 机械臂底座 LED 状态环：待机绿、运动中亮青、暂停橙——一眼看出仿真状态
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

func _set_ring_color(state: Dictionary) -> void:
	if _status_ring_mat == null:
		return
	var motion: Dictionary = state.get("motion", {})
	var moving := bool(motion.get("active", false))
	var paused := bool(state.get("paused", false))
	# 模式没变就跳过：原实现每个状态包都新建 2 个 Color 并重写 3 个材质属性。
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
		# 能量在 _process 里做呼吸脉冲（2.1..3.1），这里只定基色
		_status_ring_mat.emission_energy_multiplier = 2.6
	else:
		_ring_motion = false
		_ring_phase = 0.0
		_status_ring_mat.emission = Color(0.15, 0.85, 0.50)
		_status_ring_mat.albedo_color = Color(0.20, 0.80, 0.52)
		_status_ring_mat.emission_energy_multiplier = 0.9

func _build_table_frame(scene: Dictionary) -> void:
	# MuJoCo 只导出桌面；桌腿与金属包边在客户端补齐（纯显示，不参与物理）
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
				Vector3(lx, FLOOR_Y + leg_h / 2.0, lz), steel)
			_add_box(_table_root, Vector3(0.07, 0.014, 0.07),
				Vector3(lx, -0.735, lz), foot)
	# 下层横撑
	_add_box(_table_root, Vector3(2.0 * hx - 0.11, 0.03, 0.03),
		Vector3(gx, FLOOR_Y + leg_h * 0.28, gz - (hz - 0.055)), steel_light)
	_add_box(_table_root, Vector3(2.0 * hx - 0.11, 0.03, 0.03),
		Vector3(gx, FLOOR_Y + leg_h * 0.28, gz + (hz - 0.055)), steel_light)
	# 桌面金属包边
	_add_box(_table_root, Vector3(2.0 * hx + 0.012, 0.014, 0.012),
		Vector3(gx, gy - 0.004, gz - hz), steel_light)
	_add_box(_table_root, Vector3(2.0 * hx + 0.012, 0.014, 0.012),
		Vector3(gx, gy - 0.004, gz + hz), steel_light)
	_add_box(_table_root, Vector3(0.012, 0.014, 2.0 * hz),
		Vector3(gx - hx, gy - 0.004, gz), steel_light)
	_add_box(_table_root, Vector3(0.012, 0.014, 2.0 * hz),
		Vector3(gx + hx, gy - 0.004, gz), steel_light)
	# 桌下走线槽
	_add_box(_table_root, Vector3(0.42, 0.035, 0.07),
		Vector3(gx + hx * 0.35, gy - 0.10, gz + hz * 0.55),
		_mat(Color(0.22, 0.24, 0.27), 0.3, 0.55))

func _build_labels(scene: Dictionary) -> void:
	if _label_root == null:
		_label_root = Node3D.new()
		_label_root.name = "Labels"
		add_child(_label_root)
	for child in _label_root.get_children():
		child.queue_free()
	_object_labels.clear()
	_zone_labels.clear()
	for obj in scene.get("objects", []):
		var oid := str(obj.get("object_id", ""))
		var pos: Array = obj.get("pos", [0, 0, 0])
		var text := "%s%s" % [str(obj.get("color_zh", "")), str(obj.get("kind_zh", ""))]
		var lab := Label3D.new()
		lab.text = text
		lab.font_size = 18
		lab.pixel_size = 0.0007
		lab.outline_size = 5
		lab.outline_modulate = Color(0.05, 0.07, 0.10, 0.9)
		lab.modulate = _color_of(str(obj.get("color", "")))
		lab.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lab.position = MJ_BASIS * Vector3(float(pos[0]), float(pos[1]),
			float(pos[2]) + float(obj.get("size", 0.04)) * 0.5 + 0.055)
		lab.visible = show_labels
		_label_root.add_child(lab)
		_object_labels["obj_" + oid] = lab
	for zone in scene.get("zones", []):
		var pos: Array = zone.get("pos", [0, 0, 0])
		var lab := Label3D.new()
		lab.text = "目标区"
		lab.font_size = 18
		lab.pixel_size = 0.0007
		lab.outline_size = 4
		lab.outline_modulate = Color(0.04, 0.06, 0.08, 0.9)
		lab.modulate = Color(0.35, 0.95, 0.55)
		lab.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lab.position = MJ_BASIS * Vector3(float(pos[0]), float(pos[1]), float(pos[2]) + 0.03)
		lab.visible = show_labels
		_label_root.add_child(lab)
		_zone_labels.append(lab)

func set_labels_visible(on: bool) -> void:
	show_labels = on
	for lab in _object_labels.values():
		(lab as Label3D).visible = on
	for lab in _zone_labels:
		lab.visible = on

static func _color_of(color_key: String) -> Color:
	match color_key:
		"red": return Color(0.95, 0.28, 0.28)
		"green": return Color(0.30, 0.90, 0.40)
		"blue": return Color(0.30, 0.55, 0.98)
		"yellow": return Color(0.98, 0.86, 0.25)
		"orange": return Color(0.98, 0.55, 0.20)
		"purple": return Color(0.72, 0.40, 0.98)
		"cyan": return Color(0.25, 0.85, 0.90)
		_: return Color(0.85, 0.87, 0.90)

func _setup_room() -> void:
	# 现代化深色工业风机器人实验室：深蓝灰哑光墙面 + 深色踢脚线 + 窗 + 顶部灯带 + 地面安全垫
	var root := Node3D.new()
	root.name = "LabRoom"
	add_child(root)
	var wall := _mat(Color(0.14, 0.17, 0.22), 0.0, 0.88)
	var wall_hi := _mat(Color(0.10, 0.125, 0.17), 0.0, 0.84)
	var trim := _mat(Color(0.08, 0.10, 0.13), 0.20, 0.55)
	var steel := _mat(Color(0.32, 0.36, 0.41), 0.65, 0.35)
	var rubber := _mat(Color(0.10, 0.115, 0.14), 0.0, 0.92)
	var safety := _mat(Color(0.82, 0.62, 0.14), 0.05, 0.55)
	var glass := _mat(Color(0.18, 0.28, 0.40), 0.45, 0.08)
	glass.emission_enabled = true
	glass.emission = Color(0.12, 0.22, 0.34)
	glass.emission_energy_multiplier = 0.28
	var panel_light := _mat(Color(0.95, 0.97, 1.0), 0.0, 0.4,
		Color(0.92, 0.96, 1.0), 1.1)

	# 墙面
	_add_box(root, Vector3(5.4, 2.9, 0.08), Vector3(0.35, 0.70, 1.16), wall)
	_add_box(root, Vector3(0.08, 2.9, 3.6), Vector3(-1.28, 0.70, 0.0), wall_hi)
	# 踢脚线
	_add_box(root, Vector3(5.4, 0.16, 0.05), Vector3(0.35, -0.66, 1.10), trim)
	_add_box(root, Vector3(0.05, 0.16, 3.6), Vector3(-1.22, -0.66, 0.0), trim)
	# 墙板竖缝 + 翡翠绿横向装饰灯带
	for i in 6:
		var x := -1.1 + 0.9 * i
		_add_box(root, Vector3(0.012, 2.55, 0.012), Vector3(x, 0.70, 1.112), wall_hi)
	_add_box(root, Vector3(3.9, 0.025, 0.012), Vector3(0.55, 1.05, 1.108),
		_mat(Color(0.06, 0.72, 0.50), 0.2, 0.35, Color(0.06, 0.72, 0.50), 0.8))
	# 窗（深色窗框 + 蓝灰玻璃 + 竖向中梃）
	_add_box(root, Vector3(1.26, 1.06, 0.03), Vector3(1.18, 0.62, 1.10), trim)
	_add_box(root, Vector3(1.16, 0.96, 0.02), Vector3(1.18, 0.62, 1.085), glass)
	_add_box(root, Vector3(0.035, 0.96, 0.035), Vector3(1.18, 0.62, 1.082), trim)
	_add_box(root, Vector3(1.16, 0.035, 0.035), Vector3(1.18, 0.62, 1.082), trim)
	# 顶部灯带（发光面 + 灯下方柔光，不投影）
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
	# 地面防静电垫 + 黄色安全警示边
	_add_box(root, Vector3(1.24, 0.008, 1.04), Vector3(0.30, -0.736, 0.0), rubber)
	for z in [-0.545, 0.545]:
		_add_box(root, Vector3(1.28, 0.004, 0.04), Vector3(0.30, -0.732, z), safety)
	for x in [-0.345, 0.945]:
		_add_box(root, Vector3(0.04, 0.004, 1.08), Vector3(x, -0.732, 0.0), safety)
	# 墙面信息屏：黑曜石外框 + 深青玻璃屏 + 清晰高对比标题
	var screen := _mat(Color(0.04, 0.05, 0.07), 0.35, 0.22)
	_add_box(root, Vector3(1.18, 0.68, 0.04), Vector3(-0.55, 0.90, 1.10), screen)
	var glow_screen := _mat(Color(0.04, 0.11, 0.12), 0.12, 0.25,
		Color(0.04, 0.16, 0.14), 0.55)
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
	t2.text = "6-DOF Arm  ·  RGB-D Vision  ·  Imitation & RL"
	t2.font_size = 22
	t2.pixel_size = 0.0011
	t2.modulate = Color(0.55, 0.88, 0.76)
	t2.outline_size = 0
	t2.rotation_degrees = Vector3(0, 180, 0)
	t2.position = Vector3(-0.55, 0.81, 1.070)
	root.add_child(t2)
	# 右侧设备机柜（金属柜体 + 门缝 + 状态灯）
	var cab := _mat(Color(0.20, 0.22, 0.25), 0.45, 0.42)
	var cab_hi := _mat(Color(0.33, 0.36, 0.40), 0.55, 0.36)
	_add_box(root, Vector3(0.42, 0.84, 0.34), Vector3(1.02, -0.322, 0.74), cab)
	for i in 3:
		_add_box(root, Vector3(0.40, 0.006, 0.02), Vector3(1.02, -0.50 + 0.22 * i, 0.565), cab_hi)
	_add_box(root, Vector3(0.03, 0.10, 0.02), Vector3(1.18, -0.30, 0.563), cab_hi)
	_add_box(root, Vector3(0.05, 0.012, 0.012), Vector3(0.90, 0.06, 0.565),
		_mat(Color(0.15, 0.9, 0.5), 0.0, 0.3, Color(0.10, 0.9, 0.45), 2.2))
	_add_box(root, Vector3(0.44, 0.02, 0.36), Vector3(1.02, 0.10, 0.74), cab_hi)


# ------------------------------------------------------------ 装饰资产加载（纯视觉）
## 读取 HDRI 环境图；文件缺失/导入失败只警告并返回 null，由调用方回退程序化天空。
func _load_hdri() -> Texture2D:
	if not ResourceLoader.exists(HDRI_PATH):
		push_warning("HDRI 缺失，回退程序化天空: %s" % HDRI_PATH)
		return null
	var res: Resource = load(HDRI_PATH)
	if res == null or not (res is Texture2D):
		push_warning("HDRI 导入失败，回退程序化天空: %s" % HDRI_PATH)
		return null
	return res as Texture2D


## HDRI 不可用时的程序化保底天空（与深色工作室色调一致）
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


## 静态装饰道具（油桶/警示牌/货架/台钳/本生灯）：不建碰撞体、不参与物理。
func _setup_props() -> void:
	if _props_root != null:
		return
	_props_root = Node3D.new()
	_props_root.name = "DecorProps"
	add_child(_props_root)
	if _props_disabled_env:
		return
	for def in PROP_DEFS:
		_spawn_prop(def)


## 按真实世界米制高度缩放，并用实测包围盒把模型"坐"到地面/柜面上；缺文件即跳过。
func _spawn_prop(def: Dictionary) -> void:
	var path := str(def.get("file", ""))
	if path == "":
		return
	if not ResourceLoader.exists(path):
		push_warning("装饰道具缺失，跳过: %s" % path)
		return
	var res: Resource = load(path)
	if res == null or not (res is PackedScene):
		push_warning("装饰道具导入失败，跳过: %s" % path)
		return
	var inst: Node = (res as PackedScene).instantiate()
	if inst == null or not (inst is Node3D):
		push_warning("装饰道具实例化失败，跳过: %s" % path)
		if inst != null:
			inst.free()
		return
	var raw := _node_aabb(inst)
	if raw.size.y <= 0.001:
		push_warning("装饰道具包围盒异常，跳过: %s" % path)
		inst.free()
		return
	var target_h := float(def.get("height_m", 0.8))
	var s := target_h / raw.size.y
	var basis := Basis(Vector3.UP, deg_to_rad(float(def.get("yaw", 0.0)))) \
		* Basis.from_scale(Vector3.ONE * s)
	var box := _basis_aabb(raw, basis)
	var surface_y := FLOOR_Y
	if str(def.get("anchor", "floor")) == "cabinet":
		surface_y = CABINET_TOP_Y
	var gx := float(def.get("x", 0.0))
	var gz := float(def.get("z", 0.0))
	if str(def.get("wall", "")) == "left":
		# 贴左墙：用旋转后的真实占地宽度自动留缝，避免穿墙
		gx = WALL_LEFT_INNER_X + box.size.x * 0.5 + float(def.get("gap", 0.025))
	var holder := Node3D.new()
	holder.name = str(def.get("name", "Prop"))
	holder.transform = Transform3D(basis, Vector3(
		gx - (box.position.x + box.size.x * 0.5),
		surface_y - box.position.y,
		gz - (box.position.z + box.size.z * 0.5)))
	holder.add_child(inst)
	_props_root.add_child(holder)
	if OS.get_environment("EAI_PROPS_DEBUG") != "":
		var wa := AABB(holder.position + box.position, box.size)
		print("PROP %-14s h=%.3f m scale=%.4f world_aabb min(%.3f,%.3f,%.3f) max(%.3f,%.3f,%.3f)" % [
			str(def.get("name", "?")), target_h, s,
			wa.position.x, wa.position.y, wa.position.z,
			wa.end.x, wa.end.y, wa.end.z])


## 递归求节点（含自身变换）在父空间中的 AABB
func _node_aabb(node: Node) -> AABB:
	var acc: Array = []
	_accumulate_mesh_aabb(node, Transform3D.IDENTITY, acc)
	if acc.is_empty():
		return AABB()
	return acc[0] as AABB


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


## 把 AABB 的 8 个角点过一遍 basis，得到旋转/缩放后的保守包围盒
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


# ------------------------------------------------------------------ 构建
func build(display: Dictionary, scene: Dictionary) -> void:
	if _bodies_root == null:
		_bodies_root = Node3D.new()
		_bodies_root.name = "Bodies"
		add_child(_bodies_root)
	_trail_points.clear()
	if _trail_multi != null and _trail_multi.multimesh != null:
		_trail_multi.multimesh.visible_instance_count = 0
	for child in _bodies_root.get_children():
		child.queue_free()
	body_nodes.clear()
	body_specs = display.get("bodies", [])
	_last_scene = scene
	for spec in body_specs:
		var body_name := str(spec.get("name", ""))
		if body_name == "":
			continue
		var node := Node3D.new()
		node.name = body_name
		_bodies_root.add_child(node)
		body_nodes[body_name] = node
		for g in spec.get("geoms", []):
			var mi := _make_geom(g)
			if mi != null:
				node.add_child(mi)
		if body_name == "link6":
			_link6 = node
			_setup_wrist_camera(node)
	_build_zones(scene)
	_build_table_frame(scene)
	_build_labels(scene)
	_rebuild_contact_shadows(scene)
	if cam_mode == "wrist" and wrist_cam != null and is_instance_valid(wrist_cam):
		wrist_cam.current = true
	if _tcp_marker == null:
		_tcp_marker = MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = 0.009
		sm.height = 0.018
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.2, 0.95, 0.45)
		mat.emission_enabled = true
		mat.emission = Color(0.15, 0.8, 0.35)
		_tcp_marker.mesh = sm
		_tcp_marker.material_override = mat
		add_child(_tcp_marker)
	_built = true

func _make_geom(g: Dictionary) -> MeshInstance3D:
	var t := str(g.get("type", "box"))
	var size: Array = g.get("size", [0.01])
	var mesh: Mesh = null
	match t:
		"box":
			var b := BoxMesh.new()
			b.size = Vector3(float(size[0]) * 2.0, float(size[1]) * 2.0, float(size[2]) * 2.0)
			mesh = b
		"sphere":
			var s := SphereMesh.new()
			s.radius = float(size[0])
			s.height = float(size[0]) * 2.0
			s.radial_segments = 16
			s.rings = 8
			mesh = s
		"cylinder":
			var c := CylinderMesh.new()
			c.top_radius = float(size[0])
			c.bottom_radius = float(size[0])
			c.height = float(size[1]) * 2.0
			c.radial_segments = 16
			mesh = c
		"capsule":
			var cap := CapsuleMesh.new()
			cap.radius = float(size[0])
			cap.height = (float(size[1]) + float(size[0])) * 2.0
			cap.radial_segments = 12
			cap.rings = 4
			mesh = cap
		"plane":
			var p := PlaneMesh.new()
			p.size = Vector2(6, 6)
			mesh = p
		_:
			return null
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.name = str(g.get("name", "geom"))
	var rgba: Array = g.get("rgba", [0.8, 0.8, 0.8, 1.0])
	var mat_name := str(g.get("material", ""))
	# 材质外观只由（材质名, rgba）决定：相同组合共用一个实例，减少材质/着色器变体与显存。
	var mat_key := "%s|%s|%s|%s|%s" % [mat_name, str(rgba[0]), str(rgba[1]), str(rgba[2]), str(rgba[3])]
	var cached: StandardMaterial3D = _geom_mat_cache.get(mat_key, null)
	if cached != null:
		mi.material_override = cached
		_place_geom(mi, g, t)
		return mi
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
	mat.roughness = 0.55
	mat.metallic = 0.05
	if mat_name == "mat_arm":
		# 铝合金外壳：高金属度 + 清漆，深色背景下立体感明显
		mat.albedo_color = Color(0.84, 0.87, 0.91)
		mat.metallic = 0.78
		mat.roughness = 0.22
		mat.clearcoat_enabled = true
		mat.clearcoat = 0.45
		mat.clearcoat_roughness = 0.16
	elif mat_name == "mat_arm_dark":
		# 深色关节/底座：石墨色金属
		mat.albedo_color = Color(0.11, 0.13, 0.16)
		mat.metallic = 0.55
		mat.roughness = 0.34
	elif mat_name == "mat_finger":
		mat.albedo_color = Color(0.10, 0.105, 0.115)
		mat.metallic = 0.15
		mat.roughness = 0.68
	elif mat_name == "mat_table":
		mat.albedo_color = Color(0.22, 0.26, 0.32)
		mat.metallic = 0.45
		mat.roughness = 0.34
		mat.clearcoat_enabled = true
		mat.clearcoat = 0.25
	elif mat_name.begins_with("mat_"):
		# 实验物体：彩色塑料，带清漆高光
		mat.metallic = 0.05
		mat.roughness = 0.24
		mat.clearcoat_enabled = true
		mat.clearcoat = 0.5
		mat.clearcoat_roughness = 0.20
	if float(rgba[3]) < 0.99:
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_geom_mat_cache[mat_key] = mat
	mi.material_override = mat
	_place_geom(mi, g, t)
	return mi

func _place_geom(mi: MeshInstance3D, g: Dictionary, t: String) -> void:
	var p: Array = g.get("pos", [0, 0, 0])
	var q: Array = g.get("quat", [1, 0, 0, 0])
	var local_pos := Vector3(float(p[0]), float(p[1]), float(p[2]))
	var local_quat := Quaternion(float(q[1]), float(q[2]), float(q[3]), float(q[0]))
	# 网格顶点按 MuJoCo 轴系生成（x,y,z 半尺寸；圆柱/胶囊轴向为 z），
	# Godot 的圆柱/胶囊网格轴向是 y，因此先把它转到 z，再整体换到 Godot 世界轴。
	var mesh_to_mj := Basis.IDENTITY
	if t == "cylinder" or t == "capsule":
		mesh_to_mj = Basis(Vector3(1, 0, 0), PI / 2.0)
	var basis_g := MJ_BASIS * Basis(local_quat) * mesh_to_mj
	mi.transform = Transform3D(basis_g, MJ_BASIS * local_pos)

func _shadow_mat() -> ShaderMaterial:
	if _shadow_material == null:
		var sh := Shader.new()
		sh.code = SHADOW_SHADER
		_shadow_material = ShaderMaterial.new()
		_shadow_material.shader = sh
	return _shadow_material

func _make_shadow_quad(radius: float) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(2.0, 2.0)
	mi.mesh = q
	# 共用一个材质即可：strength 是 instance uniform，由每个
	# GeometryInstance3D 的 set_instance_shader_parameter 单独驱动
	mi.material_override = _shadow_mat()
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.rotation = Vector3(-PI / 2.0, 0, 0)
	mi.scale = Vector3(radius, 1.0, radius)
	return mi

func _rebuild_contact_shadows(scene: Dictionary) -> void:
	if _shadow_root == null:
		_shadow_root = Node3D.new()
		_shadow_root.name = "ContactShadows"
		add_child(_shadow_root)
	for child in _shadow_root.get_children():
		child.queue_free()
	_shadow_nodes.clear()
	_shadow_radii.clear()
	if not _contact_shadows_on:
		return
	# 机械臂底座固定阴影
	var base_shadow := _make_shadow_quad(0.14)
	base_shadow.position = Vector3(0.0, 0.0018, 0.0)
	_shadow_root.add_child(base_shadow)
	for obj in scene.get("objects", []):
		var oid := str(obj.get("object_id", ""))
		if oid == "":
			continue
		var size := float(obj.get("size", 0.04))
		var radius := size * 1.35
		var node := _make_shadow_quad(radius)
		node.position = Vector3(0.0, 0.0018, 0.0)
		_shadow_root.add_child(node)
		_shadow_nodes["obj_" + oid] = node
		_shadow_radii["obj_" + oid] = radius

func _update_contact_shadows(state: Dictionary) -> void:
	if not _contact_shadows_on or _shadow_nodes.is_empty():
		return
	for b in state.get("bodies", []):
		var bname := str(b.get("name", ""))
		var node: MeshInstance3D = _shadow_nodes.get(bname, null)
		if node == null:
			continue
		# 只需世界位置：姿态是单位四元数，直接变换坐标点即可，省去每帧构造 Transform3D/Basis。
		var pos: Array = b.get("pos", [0, 0, 0])
		var wp := MJ_BASIS * Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
		var h: float = maxf(0.0, wp.y)
		var radius: float = float(_shadow_radii.get(bname, 0.05))
		var shrink: float = clampf(1.0 - h * 3.0, 0.35, 1.0)
		node.position = Vector3(wp.x, 0.0018, wp.z)
		node.scale = Vector3(radius * shrink, 1.0, radius * shrink)
		# 离桌越高阴影越淡（接触阴影随距离迅速消失），0.30 m 以上完全隐去；
		# strength 是 instance uniform，只影响这一片阴影，不会动到共用的底座阴影。
		var fade := clampf(1.0 - h / 0.30, 0.0, 1.0)
		node.set_instance_shader_parameter("strength", 0.26 * fade * fade)
		node.visible = h < 0.30

func _build_zones(scene: Dictionary) -> void:
	if _zone_root == null:
		_zone_root = Node3D.new()
		_zone_root.name = "Zones"
		add_child(_zone_root)
	for child in _zone_root.get_children():
		child.queue_free()
	for zone in scene.get("zones", []):
		var pos: Array = zone.get("pos", [0, 0, 0])
		var radius := float(zone.get("radius", 0.06))
		var mi := MeshInstance3D.new()
		var cyl := CylinderMesh.new()
		cyl.top_radius = radius
		cyl.bottom_radius = radius
		cyl.height = 0.003
		cyl.radial_segments = 24
		mi.mesh = cyl
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.15, 0.8, 0.35, 0.35)
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mi.material_override = mat
		mi.position = MJ_BASIS * Vector3(float(pos[0]), float(pos[1]), float(pos[2]) + 0.002)
		_zone_root.add_child(mi)

# ------------------------------------------------------------------ 每帧
func apply_state(state: Dictionary) -> void:
	last_state = state
	for b in state.get("bodies", []):
		var bname := str(b.get("name", ""))
		var node: Node3D = body_nodes.get(bname, null)
		if node == null:
			continue
		node.transform = mj_transform(b.get("pos", [0, 0, 0]), b.get("quat", [1, 0, 0, 0]))
		var lab: Label3D = _object_labels.get(bname, null)
		if lab != null:
			lab.position = node.position + Vector3(0.0, 0.055, 0.0)
	_set_ring_color(state)
	if _tcp_marker != null:
		var tcp: Dictionary = state.get("tcp", {})
		var p: Array = tcp.get("pos", [0, 0, 0])
		var p3 := MJ_BASIS * Vector3(float(p[0]), float(p[1]), float(p[2]))
		_tcp_marker.position = p3
		_update_trail(p3)
	_update_contact_shadows(state)

static func mj_transform(pos: Array, quat: Array) -> Transform3D:
	var p := MJ_BASIS * Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
	var q := Quaternion(float(quat[1]), float(quat[2]), float(quat[3]), float(quat[0]))
	var basis := MJ_BASIS * Basis(q) * MJ_BASIS_INV
	return Transform3D(basis, p)

# ------------------------------------------------------------------ 相机
func set_camera_mode(mode: String) -> void:
	cam_mode = mode
	if camera == null:
		return
	match mode:
		"wrist":
			if wrist_cam != null:
				wrist_cam.current = true
		_:
			camera.current = true
			if mode == "top":
				camera.position = Vector3(0.34, _top_height, 0.0)
				camera.look_at(Vector3(0.34, 0.0, 0.02), Vector3(0, 0, -1))
			elif mode == "free":
				camera.position = Vector3(1.1, 0.9, 1.2)
				camera.look_at(Vector3(0.32, 0.2, 0.0))
			else:
				_update_orbit_camera()

func camera_mode_name() -> String:
	match cam_mode:
		"orbit": return "第三人称环绕"
		"top": return "俯视"
		"free": return "自由相机"
		"wrist": return "腕部第一人称"
		_: return cam_mode

func _setup_environment() -> void:
	var we := WorldEnvironment.new()
	we.name = "Environment"
	var env := Environment.new()
	# 环境光/反射：优先用 Poly Haven CC0 工作室 HDRI（真实柔光箱）做 IBL，
	# 金属机械臂与不锈钢桌面的高光反射会比程序化渐变自然得多；缺失时回退程序化天空。
	_hdri_tex = null
	if OS.get_environment("EAI_NO_HDRI") != "1":  # 诊断用：关掉 HDRI 做 A/B 对比
		_hdri_tex = _load_hdri()
	var sky: Sky
	if _hdri_tex != null:
		sky = Sky.new()
		var pano := PanoramaSkyMaterial.new()
		pano.panorama = _hdri_tex
		pano.filter = true
		sky.sky_material = pano
		# 1.78 m 尺度场景用 256 半径的辐照度图已足够平滑，兼顾显存与帧率
		sky.radiance_size = Sky.RADIANCE_SIZE_256
	else:
		sky = _make_procedural_sky()
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	if OS.get_environment("EAI_PROPS_DEBUG") != "":
		if _hdri_tex != null:
			print("HDRI loaded: %s (%dx%d)" % [HDRI_PATH,
				_hdri_tex.get_width(), _hdri_tex.get_height()])
		else:
			print("HDRI unavailable -> procedural sky fallback")
	env.background_energy_multiplier = 0.42
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_sky_contribution = 0.70
	env.ambient_light_energy = 0.22
	# 反射源明确设为天空（HDRI），金属/清漆件才有真实环境反射
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 0.86
	env.tonemap_white = 1.18
	# Forward+ 才有的画质项：环境光遮蔽让缝隙/物体底部有接触阴影，glow 让高光更自然
	env.ssao_enabled = true
	# 场景只有 ~2 m：采样半径收小，遮蔽集中在小物体接触处，不会把整张桌面压暗
	env.ssao_radius = 0.5
	env.ssao_intensity = 1.8
	env.ssao_power = 1.5
	env.ssao_detail = 0.7
	env.ssil_enabled = false
	env.glow_enabled = true
	env.glow_intensity = 0.45
	env.glow_bloom = 0.08
	env.glow_hdr_threshold = 0.95
	# 屏幕空间反射：金属桌面反射机械臂与物体，真实感提升明显（Forward+）
	env.ssr_enabled = true
	env.ssr_max_steps = 32
	env.ssr_fade_in = 0.10
	env.ssr_fade_out = 2.0
	env.ssr_depth_tolerance = 0.4
	# 深色深度雾：拉开深灰工作室墙面与前景机械臂的层次
	env.fog_enabled = true
	env.fog_light_color = Color(0.08, 0.11, 0.15)
	env.fog_light_energy = 0.9
	env.fog_density = 0.012
	env.fog_sky_affect = 0.22
	env.adjustment_enabled = true
	env.adjustment_brightness = 0.98
	env.adjustment_contrast = 1.12
	env.adjustment_saturation = 1.10
	we.environment = env
	add_child(we)
	_env = env
	_apply_gi_quality()


# ------------------------------------------------------------ 真实光影 / GI
## Godot 内置 SDFGI（Signed Distance Field Global Illumination，MIT 开源引擎自带的
## 实时全局光照）：让主光在墙面/桌面间真实反弹，机器人与物体不再只有直射光。
## 它是开源方案里对正向渲染场景最稳妥的一种 —— 不需要第三方插件、不需要烘焙、
## 且随物体移动实时更新；SSAO/SSR 负责局部接触与反射，SDFGI 负责大范围间接光。
## 只在 Forward+ 生效；Compatibility 渲染器下静默降级为原 SSAO/HDRI 方案。
func _apply_gi_quality() -> void:
	if _env == null:
		return
	# 画质档位：0 关；1 均衡（2 级联，y 50%）；2 高（4 级联，y 100%）。
	var sdfgi_on := _gi_quality >= 1
	_env.sdfgi_enabled = sdfgi_on
	_env.sdfgi_use_occlusion = sdfgi_on
	_env.sdfgi_read_sky_light = sdfgi_on
	_env.sdfgi_bounce_feedback = 1.0 if _gi_quality >= 2 else 0.6
	_env.sdfgi_cascades = 4 if _gi_quality >= 2 else 2
	# 默认 cascade0=12.8 m 是给大场景的；本实验室只有 ~2 m，把首级缩到 3 m
	# 让有限体素全落在工作区，机器人/物体的间接光细节更清晰（高画质 4 m）。
	_env.sdfgi_cascade0_distance = 4.0 if _gi_quality >= 2 else 3.0
	# 默认体素 0.2 m 对 5 cm 级连杆太粗：均衡 0.1 m、高画质 0.06 m。
	_env.sdfgi_min_cell_size = 0.06 if _gi_quality >= 2 else 0.1
	_env.sdfgi_max_distance = 12.0 if _gi_quality >= 2 else 8.0
	# y_scale 从属性提示读取：0=50%(Compact),1=75%(Balanced),2=100%(Sparse)
	_env.sdfgi_y_scale = 2 if _gi_quality >= 2 else 0
	_env.sdfgi_energy = 1.0
	# SSIL（屏幕空间间接光）补充 SDFGI 在小尺度接触处的细节，仅高画质开启：
	# 它对 2 m 小场景的收益有限且成本较高，默认关。
	_env.ssil_enabled = _gi_quality >= 2
	_env.ssil_radius = 0.35
	_env.ssil_intensity = 1.2
	# SSAO/SSR 保持开启，它们与 SDFGI 互补（近距离接触遮蔽 + 金属反射）。
	if OS.get_environment("EAI_PROPS_DEBUG") != "":
		print("GI quality=%d sdfgi=%s cascades=%d ssil=%s" % [_gi_quality,
			sdfgi_on, _env.sdfgi_cascades, _env.ssil_enabled])


## SSAO 真正生效（Forward+ 且 Environment 里开启）时，接触暗影由它负责，不再叠加软阴影面片。
func _ssao_active() -> bool:
	return _env != null and _env.ssao_enabled \
		and RenderingServer.get_current_rendering_method() == "forward_plus"


func _refresh_contact_shadow_flag() -> void:
	var want := not _ssao_active()
	if want == _contact_shadows_on:
		return
	_contact_shadows_on = want
	if _shadow_root == null:
		return
	if want:
		if not _last_scene.is_empty():
			_rebuild_contact_shadows(_last_scene)
			_update_contact_shadows(last_state)
	else:
		for child in _shadow_root.get_children():
			child.queue_free()
		_shadow_nodes.clear()
		_shadow_radii.clear()


func is_low_end() -> bool:
	return _low_end


## 按后端 low_end_mode 切换画质档位：低配关闭 SSAO/SSR/Glow/SDFGI/软阴影并缩小阴影贴图、
## 隐藏装饰道具；恢复时回到默认（SSAO/SSR/Glow 开，GI 均衡档，4096 阴影，PCSS）。
## 视口侧（MSAA / 刷新模式）由 main.gd 负责。
func apply_performance_profile(low_end: bool) -> void:
	_low_end = low_end
	if _env != null:
		_env.ssao_enabled = not low_end
		_env.ssr_enabled = not low_end
		_env.glow_enabled = not low_end
	# 环境变量 EAI_GI 只在启动时覆盖默认值，低配档强制关闭 GI，恢复时回到均衡档。
	if low_end:
		_gi_quality = 0
	else:
		var eai_gi := OS.get_environment("EAI_GI")
		_gi_quality = clampi(int(eai_gi), 0, 2) if eai_gi != "" else 1
	_apply_gi_quality()
	RenderingServer.directional_shadow_atlas_set_size(1024 if low_end else 4096, true)
	if _sun != null:
		_sun.set("light_angular_distance", 0.0 if low_end else 0.35)
	if _props_root != null:
		_props_root.visible = not low_end and not _props_disabled_env
	_refresh_contact_shadow_flag()


## 由 UI 的“光影画质”控件调用；返回当前档位。
func set_gi_quality(level: int) -> int:
	_gi_quality = clampi(level, 0, 2)
	_apply_gi_quality()
	return _gi_quality


func gi_quality() -> int:
	return _gi_quality


func _setup_lights() -> void:
	# 主光：柔和的白光，负责主要投影
	var sun := DirectionalLight3D.new()
	sun.name = "KeyLight"
	sun.rotation_degrees = Vector3(-64, -34, 0)
	sun.light_energy = 1.25
	sun.light_color = Color(1.0, 0.965, 0.92)
	sun.shadow_enabled = true
	# 场景只有 ~2 m：bias 调小避免阴影"脱离"物体（peter-panning），
	# normal_bias 保留一点防止桌面/臂身上的阴影痤疮
	sun.shadow_bias = 0.02
	sun.shadow_normal_bias = 0.8
	sun.directional_shadow_max_distance = 9.0
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	# 两段分割即可覆盖 9 m：近段（0..2.7 m）独占 4096 贴图的大半，
	# 桌面小物体的阴影边缘比三段分割更锐利
	sun.directional_shadow_split_1 = 0.3
	sun.directional_shadow_split_2 = 1.0
	sun.directional_shadow_blend_splits = true
	# PCSS 软阴影（Forward+）：光源有面积，阴影边缘更自然
	sun.set("light_angular_distance", 0.35)
	_sun = sun
	add_child(sun)
	# 补光：从相反方向压暗阴影，避免死黑
	var fill := DirectionalLight3D.new()
	fill.name = "FillLight"
	fill.rotation_degrees = Vector3(-18, 150, 0)
	fill.light_energy = 0.42
	fill.light_color = Color(0.86, 0.90, 1.0)
	fill.shadow_enabled = false
	add_child(fill)
	# 轮廓光：冷白从后上方勾边，让深色工作室里金属轮廓清晰分明
	var rim := DirectionalLight3D.new()
	rim.name = "RimLight"
	rim.rotation_degrees = Vector3(-70, 210, 0)
	rim.light_energy = 0.65
	rim.light_color = Color(0.75, 0.88, 1.0)
	rim.shadow_enabled = false
	add_child(rim)
	# 桌面反射补光（从下方微光，减少桌面下的死黑）
	var bounce := DirectionalLight3D.new()
	bounce.name = "BounceLight"
	bounce.rotation_degrees = Vector3(60, 20, 0)
	bounce.light_energy = 0.12
	bounce.light_color = Color(0.95, 0.94, 0.92)
	bounce.shadow_enabled = false
	add_child(bounce)
	# 桌面工作灯：暖白近距补光，给机械臂与物体一个明亮的视觉焦点（不投影，成本很低）。
	var task_lamp := OmniLight3D.new()
	task_lamp.name = "TaskLight"
	task_lamp.position = Vector3(0.34, 1.05, 0.10)
	task_lamp.light_energy = 0.85
	task_lamp.light_color = Color(1.0, 0.92, 0.80)
	task_lamp.omni_range = 2.6
	task_lamp.omni_attenuation = 1.6
	task_lamp.shadow_enabled = false
	add_child(task_lamp)
	# 冷色侧逆光：压出金属轮廓与背景层次，避免白墙前一片平。
	var edge_lamp := OmniLight3D.new()
	edge_lamp.name = "EdgeLight"
	edge_lamp.position = Vector3(-0.55, 0.95, -0.55)
	edge_lamp.light_energy = 0.38
	edge_lamp.light_color = Color(0.66, 0.82, 1.0)
	edge_lamp.omni_range = 2.2
	edge_lamp.omni_attenuation = 1.5
	edge_lamp.shadow_enabled = false
	add_child(edge_lamp)

func _setup_camera() -> void:
	camera = Camera3D.new()
	camera.name = "Camera3D"
	camera.fov = 48.0
	camera.near = 0.02
	camera.far = 30.0
	camera.current = true
	add_child(camera)
	_update_orbit_camera()

func _setup_wrist_camera(parent: Node3D) -> void:
	if wrist_cam != null and is_instance_valid(wrist_cam):
		wrist_cam.queue_free()
		wrist_cam = null
	wrist_cam = Camera3D.new()
	wrist_cam.name = "WristCamera"
	wrist_cam.fov = 52.0
	wrist_cam.near = 0.01
	wrist_cam.far = 10.0
	parent.add_child(wrist_cam)
	# 与 MuJoCo 中 wrist_cam 的安装位置一致：pos(0,-0.062,0.030)、绕 x 旋转 180°
	var local_pos := MJ_BASIS * Vector3(0.0, -0.062, 0.030)
	var local_basis := MJ_BASIS * Basis.from_euler(Vector3(PI, 0, 0)) * MJ_BASIS_INV
	wrist_cam.transform = Transform3D(local_basis, local_pos)

func _setup_floor() -> void:
	# 环氧地坪 + 细网格线：近处清晰、远处自然淡化，给实验室一个"地面尺度感"
	var floor_mi := MeshInstance3D.new()
	floor_mi.name = "Floor"
	var pm := PlaneMesh.new()
	pm.size = Vector2(10, 10)
	floor_mi.mesh = pm
	var mat := ShaderMaterial.new()
	mat.shader = _floor_shader()
	floor_mi.material_override = mat
	floor_mi.position = Vector3(0.3, FLOOR_Y, 0.0)
	add_child(floor_mi)

static var _floor_shader_res: Shader = null

func _floor_shader() -> Shader:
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
    // 轻微径向压暗：把视线收拢到工作台，避免整块地面亮度一致显得平。
    col *= 1.0 - 0.18 * smoothstep(1.2, 4.2, dist);
    ALBEDO = col;
    ROUGHNESS = 0.34;
    METALLIC = 0.08;
}
"""
		_floor_shader_res = sh
	return _floor_shader_res

func _mat(color: Color, metallic: float = 0.0, roughness: float = 0.6,
		emission: Color = Color.BLACK, emission_energy: float = 0.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	m.metallic = metallic
	m.roughness = roughness
	if emission_energy > 0.0:
		m.emission_enabled = true
		m.emission = emission
		m.emission_energy_multiplier = emission_energy
	return m

func _add_box(parent: Node3D, size: Vector3, pos: Vector3, mat: Material,
		rot_deg: Vector3 = Vector3.ZERO) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = size
	mi.mesh = b
	mi.material_override = mat
	mi.position = pos
	mi.rotation_degrees = rot_deg
	parent.add_child(mi)
	return mi

func _update_orbit_camera() -> void:
	if camera == null:
		return
	var dir := Vector3(
		sin(orbit_yaw) * cos(orbit_pitch),
		sin(orbit_pitch),
		cos(orbit_yaw) * cos(orbit_pitch)
	)
	camera.position = orbit_target + dir * orbit_distance
	camera.look_at(orbit_target, Vector3.UP)

## 在 IDE / 输入框里打字时不要顺带移动自由相机。
func _text_input_focused() -> bool:
	var focus := get_viewport().gui_get_focus_owner()
	if focus == null and get_tree() != null:
		focus = get_tree().root.gui_get_focus_owner()
	return focus is LineEdit or focus is TextEdit or focus is CodeEdit or focus is SpinBox


func _process(delta: float) -> void:
	# 状态环呼吸脉冲：运动时 LED 亮度缓慢起伏（约 1.1 Hz），一眼看出"正在动"
	if _ring_motion and _status_ring_mat != null:
		# wrapf 防止相位长时间累加导致精度下降（sin 以 TAU 为周期，视觉完全一致）
		_ring_phase = wrapf(_ring_phase + delta * 7.0, 0.0, TAU)
		_status_ring_mat.emission_energy_multiplier = 2.6 + 0.5 * sin(_ring_phase)
	if cam_mode == "free":
		var v := Vector3.ZERO
		if Input.is_key_pressed(KEY_W): v.z -= 1
		if Input.is_key_pressed(KEY_S): v.z += 1
		if Input.is_key_pressed(KEY_A): v.x -= 1
		if Input.is_key_pressed(KEY_D): v.x += 1
		if Input.is_key_pressed(KEY_E): v.y += 1
		if Input.is_key_pressed(KEY_Q): v.y -= 1
		# 只有真的按下移动键才查焦点：原来每帧做两次 focus_owner 查询，
		# 而绝大多数帧没有任何移动键按下。
		if v != Vector3.ZERO and not _text_input_focused():
			camera.position += camera.global_transform.basis * v.normalized() * free_speed * delta
	elif cam_mode == "orbit":
		_update_orbit_camera()

func _input(event: InputEvent) -> void:
	# 右键在 3D 视口外松开时也要结束拖拽，避免光标悬滞
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_RIGHT and not mb.pressed:
			_dragging = false

## 仅由 main.gd 左侧 3D 视口容器转发调用，确保右侧滑块/表格滚轮不误触相机。
func handle_viewport_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_RIGHT:
			_dragging = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			if cam_mode == "top" and camera != null:
				_top_height = maxf(0.65, _top_height * 0.9)
				camera.position.y = _top_height
			elif cam_mode == "orbit":
				orbit_distance = maxf(0.4, orbit_distance * 0.9)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			if cam_mode == "top" and camera != null:
				_top_height = minf(2.6, _top_height * 1.1)
				camera.position.y = _top_height
			elif cam_mode == "orbit":
				orbit_distance = minf(4.0, orbit_distance * 1.1)
	elif event is InputEventMouseMotion and _dragging:
		var mm := event as InputEventMouseMotion
		if cam_mode == "free":
			camera.rotate_y(-mm.relative.x * 0.006)
			camera.rotate_object_local(Vector3.RIGHT, -mm.relative.y * 0.006)
		elif cam_mode == "orbit":
			orbit_yaw -= mm.relative.x * 0.006
			orbit_pitch = clamp(orbit_pitch + mm.relative.y * 0.005, 0.05, 1.45)
