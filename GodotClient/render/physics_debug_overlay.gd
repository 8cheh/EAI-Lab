extends Node3D
## 物理可视化调试覆盖层（PhysicsDebugOverlay）。
##
## 全部为纯只读可视化（数据 100% 来自 MuJoCo 后端，不引入任何物理计算）：
## - 接触力矢量箭头（state.debug.contacts）：ImmediateMesh 一次 draw call 绘制接触点与力箭头；
## - 碰撞高亮脉冲（state.collision.pairs）：通过 material_overlay 在碰撞连杆/物体叠加红色边缘脉冲，
##   不污染缓存的共享 PBR 材质；
## - 坐标系三轴 Gizmo：世界原点 MuJoCo XYZ + 实时 TCP 局部 XYZ 三轴；
## - 规划轨迹 3D 预览：绘制 planning / debug_markers.trajectory 的发光折线与起终点；
## - RL / 视觉目标球：绘制 debug_markers.rl_target 发光目标球与 TCP 误差虚线。

const Coord = preload("res://render/coordinate_bridge.gd")

const _COLLISION_HIGHLIGHT_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, shadows_disabled;
uniform float pulse = 0.7;
void fragment() {
    float ndv = abs(dot(normalize(NORMAL), normalize(VIEW)));
    float rim = pow(clamp(1.0 - ndv, 0.0, 1.0), 1.4);
    ALBEDO = vec3(1.0, 0.16, 0.18) * (1.2 + 0.6 * pulse);
    ALPHA = clamp(0.18 + 0.68 * rim, 0.15, 0.86) * (0.65 + 0.35 * pulse);
}
"""

var show_contacts: bool = false
var show_collision_highlight: bool = true
var show_gizmos: bool = false
var show_trajectory: bool = true
var show_rl_target: bool = true

var _scene_graph: Node3D = null
var _line_mat: StandardMaterial3D = null
var _collision_hl_mat: ShaderMaterial = null

var _contacts_mesh: ImmediateMesh = null
var _contacts_mi: MeshInstance3D = null
var _gizmo_mesh: ImmediateMesh = null
var _gizmo_mi: MeshInstance3D = null
var _traj_mesh: ImmediateMesh = null
var _traj_mi: MeshInstance3D = null
var _traj_start: MeshInstance3D = null
var _traj_end: MeshInstance3D = null
var _rl_sphere: MeshInstance3D = null
var _rl_line_mesh: ImmediateMesh = null
var _rl_line_mi: MeshInstance3D = null

var _highlighted_meshes: Array[MeshInstance3D] = []
var _pulse_phase: float = 0.0
var _latest_tcp_pos: Vector3 = Vector3.ZERO
var _latest_tcp_basis: Basis = Basis.IDENTITY
var _has_tcp: bool = false
var _rl_target_pos: Vector3 = Vector3.ZERO
var _has_rl_target: bool = false
var _last_traj_points: Array = []


func _ready() -> void:
	_line_mat = StandardMaterial3D.new()
	_line_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_line_mat.vertex_color_use_as_albedo = true
	_line_mat.no_depth_test = false
	_line_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA

	var sh := Shader.new()
	sh.code = _COLLISION_HIGHLIGHT_SHADER
	_collision_hl_mat = ShaderMaterial.new()
	_collision_hl_mat.shader = sh

	_contacts_mesh = ImmediateMesh.new()
	_contacts_mi = _make_line_instance("ContactForces", _contacts_mesh)
	_contacts_mi.visible = show_contacts

	_gizmo_mesh = ImmediateMesh.new()
	_gizmo_mi = _make_line_instance("AxisGizmos", _gizmo_mesh)
	_gizmo_mi.visible = show_gizmos

	_traj_mesh = ImmediateMesh.new()
	_traj_mi = _make_line_instance("PlannedTrajectory", _traj_mesh)
	_traj_mi.visible = show_trajectory
	_traj_start = _make_marker_sphere("TrajStart", 0.008, Color(0.15, 0.85, 1.0))
	_traj_end = _make_marker_sphere("TrajEnd", 0.011, Color(1.0, 0.82, 0.18))
	_traj_start.visible = false
	_traj_end.visible = false

	_rl_sphere = _make_marker_sphere("RlTarget", 0.018, Color(1.0, 0.38, 0.82, 0.85), true)
	_rl_sphere.visible = false
	_rl_line_mesh = ImmediateMesh.new()
	_rl_line_mi = _make_line_instance("RlTargetError", _rl_line_mesh)
	_rl_line_mi.visible = false


func bind_scene_graph(sg: Node3D) -> void:
	_scene_graph = sg


func clear_scene_refs() -> void:
	_clear_collision_highlights()


func set_contacts_visible(on: bool) -> void:
	show_contacts = on
	if _contacts_mi != null:
		_contacts_mi.visible = on
		if not on and _contacts_mesh != null:
			_contacts_mesh.clear_surfaces()


func set_collision_highlight_enabled(on: bool) -> void:
	show_collision_highlight = on
	if not on:
		_clear_collision_highlights()


func set_gizmos_visible(on: bool) -> void:
	show_gizmos = on
	if _gizmo_mi != null:
		_gizmo_mi.visible = on
	if on:
		_redraw_gizmos()
	elif _gizmo_mesh != null:
		_gizmo_mesh.clear_surfaces()


func set_trajectory_visible(on: bool) -> void:
	show_trajectory = on
	if _traj_mi != null:
		_traj_mi.visible = on
	var has_pts := on and _last_traj_points.size() >= 2
	if _traj_start != null:
		_traj_start.visible = has_pts
	if _traj_end != null:
		_traj_end.visible = has_pts


func set_rl_target_visible(on: bool) -> void:
	show_rl_target = on
	if _rl_sphere != null:
		_rl_sphere.visible = on and _has_rl_target
	if _rl_line_mi != null:
		_rl_line_mi.visible = on and _has_rl_target


## 消费最新一帧 MuJoCo state：更新接触力、碰撞高亮与 TCP 坐标系。
func update_from_state(state: Dictionary) -> void:
	if state.is_empty():
		return
	var tcp_v = state.get("tcp", null)
	if typeof(tcp_v) == TYPE_DICTIONARY:
		var tcp: Dictionary = tcp_v
		if tcp.has("pos"):
			_latest_tcp_pos = Coord.mj_pos_to_godot(tcp.get("pos", [0.0, 0.0, 0.0]))
			_has_tcp = true
		if tcp.has("quat"):
			_latest_tcp_basis = Coord.mj_quat_to_godot_basis(tcp.get("quat", [1.0, 0.0, 0.0, 0.0]))
	if show_gizmos:
		_redraw_gizmos()
	if _has_rl_target and show_rl_target:
		_redraw_rl_error_line()

	# 碰撞高亮
	if show_collision_highlight:
		var coll: Dictionary = state.get("collision", {})
		var pairs: Array = coll.get("pairs", [])
		_update_collision_highlights(pairs)

	# 接触力矢量
	if show_contacts:
		var dbg_v = state.get("debug", null)
		var contacts: Array = []
		if typeof(dbg_v) == TYPE_DICTIONARY:
			var c_v = (dbg_v as Dictionary).get("contacts", [])
			if typeof(c_v) == TYPE_ARRAY:
				contacts = c_v
		_redraw_contacts(contacts)


## 更新调试标记（trajectory / rl_target）。
func set_debug_markers(markers: Dictionary) -> void:
	var traj_v = markers.get("trajectory", null)
	if typeof(traj_v) == TYPE_ARRAY and (traj_v as Array).size() >= 2:
		_last_traj_points = traj_v
		_redraw_trajectory(traj_v)
	elif not markers.has("trajectory"):
		_last_traj_points = []
		if _traj_mesh != null:
			_traj_mesh.clear_surfaces()
		if _traj_start != null:
			_traj_start.visible = false
		if _traj_end != null:
			_traj_end.visible = false

	var rlt_v = markers.get("rl_target", null)
	if typeof(rlt_v) == TYPE_ARRAY and (rlt_v as Array).size() >= 3:
		_rl_target_pos = Coord.mj_pos_to_godot(rlt_v)
		_has_rl_target = true
		if _rl_sphere != null:
			_rl_sphere.position = _rl_target_pos
			_rl_sphere.visible = show_rl_target
		if show_rl_target:
			_redraw_rl_error_line()
	else:
		_has_rl_target = false
		if _rl_sphere != null:
			_rl_sphere.visible = false
		if _rl_line_mi != null:
			_rl_line_mi.visible = false
		if _rl_line_mesh != null:
			_rl_line_mesh.clear_surfaces()


## 供外部（如 planning_tab.gd）直接设置规划轨迹预览。
func set_planned_trajectory(tcp_path_mj: Array) -> void:
	_last_traj_points = tcp_path_mj
	_redraw_trajectory(tcp_path_mj)


func tick(delta: float) -> void:
	if not _highlighted_meshes.is_empty() and _collision_hl_mat != null:
		_pulse_phase = wrapf(_pulse_phase + delta * 9.0, 0.0, TAU)
		_collision_hl_mat.set_shader_parameter("pulse", 0.5 + 0.5 * sin(_pulse_phase))
	if _has_rl_target and _rl_sphere != null and _rl_sphere.visible:
		var s := 1.0 + 0.12 * sin(Time.get_ticks_msec() * 0.006)
		_rl_sphere.scale = Vector3.ONE * s


# ------------------------------------------------------------------ 内部绘制
func _redraw_contacts(contacts: Array) -> void:
	if _contacts_mesh == null:
		return
	_contacts_mesh.clear_surfaces()
	if contacts.is_empty():
		return
	_contacts_mesh.surface_begin(Mesh.PRIMITIVE_LINES, _line_mat)
	for item in contacts:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var c: Dictionary = item
		var p := Coord.mj_pos_to_godot(c.get("pos", [0.0, 0.0, 0.0]))
		var fmag := maxf(0.0, float(c.get("force", 0.0)))
		var dir := Coord.mj_vec_to_godot(c.get("force_vec", c.get("normal", [0.0, 0.0, 1.0])))
		if dir.length_squared() < 1e-8:
			dir = Coord.mj_vec_to_godot(c.get("normal", [0.0, 0.0, 1.0]))
		if dir.length_squared() < 1e-8:
			dir = Vector3.UP
		dir = dir.normalized()
		var arrow_len := clampf(0.032 + 0.055 * log(1.0 + fmag), 0.03, 0.24)
		var tip := p + dir * arrow_len

		# 接触点十字标记（亮橙）
		var cross_col := Color(1.0, 0.65, 0.12, 0.95)
		var r := 0.008
		_add_seg(_contacts_mesh, p - Vector3(r, 0, 0), p + Vector3(r, 0, 0), cross_col)
		_add_seg(_contacts_mesh, p - Vector3(0, r, 0), p + Vector3(0, r, 0), cross_col)
		_add_seg(_contacts_mesh, p - Vector3(0, 0, r), p + Vector3(0, 0, r), cross_col)

		# 力矢量主干与箭头（按力大小从琥珀过渡到亮红）
		var t := clampf(fmag / 40.0, 0.0, 1.0)
		var arrow_col := Color(1.0, 0.72 * (1.0 - t) + 0.14 * t, 0.15, 0.96)
		_add_seg(_contacts_mesh, p, tip, arrow_col)
		var ref_up := Vector3.UP if absf(dir.dot(Vector3.UP)) < 0.9 else Vector3.RIGHT
		var side1 := dir.cross(ref_up).normalized()
		var side2 := dir.cross(side1).normalized()
		var head := minf(0.018, arrow_len * 0.30)
		var base := tip - dir * head
		_add_seg(_contacts_mesh, tip, base + side1 * (head * 0.45), arrow_col)
		_add_seg(_contacts_mesh, tip, base - side1 * (head * 0.45), arrow_col)
		_add_seg(_contacts_mesh, tip, base + side2 * (head * 0.45), arrow_col)
		_add_seg(_contacts_mesh, tip, base - side2 * (head * 0.45), arrow_col)
	_contacts_mesh.surface_end()


func _redraw_gizmos() -> void:
	if _gizmo_mesh == null:
		return
	_gizmo_mesh.clear_surfaces()
	_gizmo_mesh.surface_begin(Mesh.PRIMITIVE_LINES, _line_mat)
	# 1. 世界原点 MuJoCo XYZ 三轴（X 红 / Y 绿 / Z 蓝）
	_draw_frame(_gizmo_mesh, Vector3(0.0, 0.002, 0.0), Basis.IDENTITY, 0.14)
	# 2. TCP 局部 MuJoCo XYZ 三轴
	if _has_tcp:
		_draw_frame(_gizmo_mesh, _latest_tcp_pos, _latest_tcp_basis, 0.085)
	_gizmo_mesh.surface_end()


func _draw_frame(im: ImmediateMesh, origin: Vector3, basis_g: Basis, axis_len: float) -> void:
	# MuJoCo +X -> Godot +X; MuJoCo +Y -> Godot -Z; MuJoCo +Z -> Godot +Y
	var ax := basis_g * Vector3(1.0, 0.0, 0.0) * axis_len
	var ay := basis_g * Vector3(0.0, 0.0, -1.0) * axis_len
	var az := basis_g * Vector3(0.0, 1.0, 0.0) * axis_len
	_add_seg(im, origin, origin + ax, Color(0.98, 0.24, 0.24, 0.95))
	_add_seg(im, origin, origin + ay, Color(0.22, 0.92, 0.38, 0.95))
	_add_seg(im, origin, origin + az, Color(0.24, 0.56, 1.00, 0.95))


func _redraw_trajectory(points_mj: Array) -> void:
	if _traj_mesh == null:
		return
	_traj_mesh.clear_surfaces()
	if points_mj.size() < 2:
		if _traj_start != null: _traj_start.visible = false
		if _traj_end != null: _traj_end.visible = false
		return
	var pts: Array[Vector3] = []
	for p in points_mj:
		if typeof(p) == TYPE_ARRAY and (p as Array).size() >= 3:
			pts.append(Coord.mj_pos_to_godot(p))
	if pts.size() < 2:
		return
	_traj_mesh.surface_begin(Mesh.PRIMITIVE_LINES, _line_mat)
	var n := pts.size()
	for i in range(n - 1):
		var t := float(i) / float(maxi(1, n - 2))
		var col := Color(0.14, 0.85, 1.0, 0.92).lerp(Color(1.0, 0.84, 0.20, 0.96), t)
		_add_seg(_traj_mesh, pts[i], pts[i + 1], col)
	_traj_mesh.surface_end()
	if _traj_start != null:
		_traj_start.position = pts[0]
		_traj_start.visible = show_trajectory
	if _traj_end != null:
		_traj_end.position = pts[pts.size() - 1]
		_traj_end.visible = show_trajectory


func _redraw_rl_error_line() -> void:
	if _rl_line_mesh == null or not _has_rl_target or not _has_tcp:
		return
	_rl_line_mesh.clear_surfaces()
	_rl_line_mesh.surface_begin(Mesh.PRIMITIVE_LINES, _line_mat)
	var segs := 10
	var col := Color(1.0, 0.42, 0.82, 0.85)
	for i in range(0, segs, 2):
		var t0 := float(i) / float(segs)
		var t1 := float(i + 1) / float(segs)
		_add_seg(_rl_line_mesh,
			_latest_tcp_pos.lerp(_rl_target_pos, t0),
			_latest_tcp_pos.lerp(_rl_target_pos, t1), col)
	_rl_line_mesh.surface_end()
	if _rl_line_mi != null:
		_rl_line_mi.visible = show_rl_target


func _update_collision_highlights(pairs: Array) -> void:
	_clear_collision_highlights()
	if pairs.is_empty() or _scene_graph == null:
		return
	var seen: Dictionary = {}
	for p_v in pairs:
		if typeof(p_v) != TYPE_DICTIONARY:
			continue
		var p: Dictionary = p_v
		for key in ["a", "b"]:
			var gname := str(p.get(key, ""))
			if gname == "":
				continue
			var meshes: Array = _scene_graph.visual_meshes_for_geom(gname)
			for mi in meshes:
				if mi != null and is_instance_valid(mi) and not seen.has(mi.get_instance_id()):
					seen[mi.get_instance_id()] = true
					(mi as MeshInstance3D).material_overlay = _collision_hl_mat
					_highlighted_meshes.append(mi)


func _clear_collision_highlights() -> void:
	for mi in _highlighted_meshes:
		if mi != null and is_instance_valid(mi):
			mi.material_overlay = null
	_highlighted_meshes.clear()


func _make_line_instance(node_name: String, im: ImmediateMesh) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.name = node_name
	mi.mesh = im
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.custom_aabb = AABB(Vector3(-2.0, -1.0, -2.0), Vector3(4.0, 3.0, 4.0))
	add_child(mi)
	return mi


func _make_marker_sphere(
	node_name: String,
	radius: float,
	col: Color,
	translucent: bool = false
) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.name = node_name
	var s := SphereMesh.new()
	s.radius = radius
	s.height = radius * 2.0
	s.radial_segments = 16
	s.rings = 8
	var mat := StandardMaterial3D.new()
	mat.albedo_color = col
	mat.emission_enabled = true
	mat.emission = Color(col.r, col.g, col.b)
	mat.emission_energy_multiplier = 1.6
	if translucent:
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mi.mesh = s
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	return mi


static func _add_seg(im: ImmediateMesh, a: Vector3, b: Vector3, col: Color) -> void:
	im.surface_set_color(col)
	im.surface_add_vertex(a)
	im.surface_set_color(col)
	im.surface_add_vertex(b)
