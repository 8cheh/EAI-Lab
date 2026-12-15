extends Node3D
## 3D 视口直接交互器（ViewportInteraction）。
##
## 严守「Godot 零物理计算」红线：
## - 使用纯客户端射线-局部 AABB 求交拾取实验物体（不创建任何 PhysicsBody/Area3D）；
## - 左键点击拾取物体：高亮底部选中环并同步通知 AppState / SceneEditor；
## - 按住 Alt + 左键拖拽：在桌面水平面（保持物体 Z 高度）实时渲染半透明虚影，
##   松手后发送 POST /api/scene/object {op:"move"} 由 MuJoCo 零重编译热更新落位。

signal object_picked(object_id: String)
signal object_move_requested(object_id: String, pos_mj: Vector3)

const Coord = preload("res://render/coordinate_bridge.gd")

var _scene_graph: Node3D = null
var _camera_rig: Node3D = null
var _selected_id: String = ""
var _sel_ring: MeshInstance3D = null
var _ghost_mesh: MeshInstance3D = null

var _dragging_obj_id: String = ""
var _drag_plane_y: float = 0.025
var _drag_target_g: Vector3 = Vector3.ZERO
var _drag_moved: bool = false
var _table_bounds_mj := Rect2(-0.02, -0.28, 0.64, 0.56)  # x in [-0.02, 0.62], y in [-0.28, 0.28]


func _ready() -> void:
	_sel_ring = MeshInstance3D.new()
	_sel_ring.name = "SelectionRing"
	var torus := TorusMesh.new()
	torus.inner_radius = 0.036
	torus.outer_radius = 0.043
	torus.rings = 28
	torus.ring_segments = 8
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.18, 0.95, 0.72)
	mat.emission_enabled = true
	mat.emission = Color(0.12, 0.95, 0.72)
	mat.emission_energy_multiplier = 2.0
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_sel_ring.mesh = torus
	_sel_ring.material_override = mat
	_sel_ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_sel_ring.visible = false
	add_child(_sel_ring)

	_ghost_mesh = MeshInstance3D.new()
	_ghost_mesh.name = "DragGhost"
	var box := BoxMesh.new()
	box.size = Vector3(0.045, 0.045, 0.045)
	var gmat := StandardMaterial3D.new()
	gmat.albedo_color = Color(0.22, 0.85, 1.0, 0.45)
	gmat.emission_enabled = true
	gmat.emission = Color(0.15, 0.82, 1.0)
	gmat.emission_energy_multiplier = 1.2
	gmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	gmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_ghost_mesh.mesh = box
	_ghost_mesh.material_override = gmat
	_ghost_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_ghost_mesh.visible = false
	add_child(_ghost_mesh)


func bind(scene_graph: Node3D, camera_rig: Node3D) -> void:
	_scene_graph = scene_graph
	_camera_rig = camera_rig


func update_scene_bounds(scene: Dictionary) -> void:
	var t: Dictionary = scene.get("table", {})
	var c: Array = t.get("center", [0.3, 0.0, -0.02])
	var h: Array = t.get("half", [0.32, 0.30, 0.02])
	if c.size() >= 2 and h.size() >= 2:
		var margin := 0.03
		var cx := float(c[0])
		var cy := float(c[1])
		var hx := maxf(0.05, float(h[0]) - margin)
		var hy := maxf(0.05, float(h[1]) - margin)
		_table_bounds_mj = Rect2(cx - hx, cy - hy, hx * 2.0, hy * 2.0)


func selected_object_id() -> String:
	return _selected_id


func set_selected_object(object_id: String) -> void:
	_selected_id = object_id
	_update_selection_ring()


func selected_world_pos() -> Variant:
	if _selected_id == "" or _scene_graph == null:
		return null
	var node: Node3D = _scene_graph.body_for_object_id(_selected_id)
	if node == null or not is_instance_valid(node):
		return null
	return node.global_position


func tick(_delta: float) -> void:
	_update_selection_ring()


## 处理视口输入；返回 true 表示事件已被拾取/拖拽消费，不再传给相机。
func handle_viewport_input(event: InputEvent, container_size: Vector2) -> bool:
	if _scene_graph == null or _camera_rig == null:
		return false
	var cam: Camera3D = _camera_rig.active_camera()
	if cam == null:
		return false

	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index != MOUSE_BUTTON_LEFT:
			return false
		var vp_pos := _to_viewport_pos(mb.position, container_size)
		if mb.pressed:
			var hit_id := _raycast_object(cam, vp_pos)
			if mb.alt_pressed:
				var drag_id := hit_id if hit_id != "" else _selected_id
				if drag_id != "":
					_begin_drag(drag_id, cam, vp_pos)
					return true
				return false
			# 普通左键点击：拾取/切换选中物体
			if hit_id != _selected_id:
				_selected_id = hit_id
				_update_selection_ring()
				object_picked.emit(hit_id)
			return hit_id != ""
		else:
			if _dragging_obj_id != "":
				_end_drag()
				return true
	elif event is InputEventMouseMotion and _dragging_obj_id != "":
		var mm := event as InputEventMouseMotion
		var vp_pos := _to_viewport_pos(mm.position, container_size)
		_update_drag(cam, vp_pos)
		return true
	return false


func handle_global_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT and not mb.pressed and _dragging_obj_id != "":
			_end_drag()


func _to_viewport_pos(pos: Vector2, container_size: Vector2) -> Vector2:
	var vp := get_viewport()
	if vp == null or container_size.x <= 1.0 or container_size.y <= 1.0:
		return pos
	var vp_size := Vector2(vp.size)
	return Vector2(pos.x * vp_size.x / container_size.x, pos.y * vp_size.y / container_size.y)


## 纯客户端射线-包围盒拾取（无物理引擎参与）。
func _raycast_object(cam: Camera3D, screen_pos: Vector2) -> String:
	var ray_origin := cam.project_ray_origin(screen_pos)
	var ray_dir := cam.project_ray_normal(screen_pos)
	var best_id := ""
	var best_dist := INF
	var candidates: Array = _scene_graph.pickable_objects()
	for entry in candidates:
		var node: Node3D = entry["node"]
		var local_aabb: AABB = (entry["local_aabb"] as AABB).grow(0.012)
		var inv := node.global_transform.affine_inverse()
		var lo := inv * ray_origin
		var ld := (inv.basis * ray_dir).normalized()
		var hit = local_aabb.intersects_ray(lo, ld)
		if hit != null:
			var world_hit := node.global_transform * (hit as Vector3)
			var dist := ray_origin.distance_to(world_hit)
			if dist < best_dist:
				best_dist = dist
				best_id = str(entry["object_id"])
	return best_id


func _begin_drag(oid: String, cam: Camera3D, vp_pos: Vector2) -> void:
	var node: Node3D = _scene_graph.body_for_object_id(oid)
	if node == null or not is_instance_valid(node):
		return
	if _selected_id != oid:
		_selected_id = oid
		object_picked.emit(oid)
	_dragging_obj_id = oid
	_drag_plane_y = maxf(0.015, node.global_position.y)
	_drag_target_g = node.global_position
	_drag_moved = false
	if _ghost_mesh != null:
		_ghost_mesh.position = _drag_target_g
		_ghost_mesh.visible = true
	_update_drag(cam, vp_pos)


func _update_drag(cam: Camera3D, vp_pos: Vector2) -> void:
	var ray_origin := cam.project_ray_origin(vp_pos)
	var ray_dir := cam.project_ray_normal(vp_pos)
	var plane := Plane(Vector3.UP, _drag_plane_y)
	var hit = plane.intersects_ray(ray_origin, ray_dir)
	if hit == null:
		return
	var p_g: Vector3 = hit as Vector3
	var p_mj := Coord.godot_pos_to_mj(p_g)
	p_mj.x = clampf(p_mj.x, _table_bounds_mj.position.x, _table_bounds_mj.end.x)
	p_mj.y = clampf(p_mj.y, _table_bounds_mj.position.y, _table_bounds_mj.end.y)
	# 避开机械臂基座中心半径 0.13 m
	var base_dist := Vector2(p_mj.x, p_mj.y).length()
	if base_dist < 0.13:
		var push_dir := Vector2(p_mj.x, p_mj.y).normalized() if base_dist > 1e-4 else Vector2(1.0, 0.0)
		p_mj.x = push_dir.x * 0.13
		p_mj.y = push_dir.y * 0.13
	p_mj.z = _drag_plane_y
	_drag_target_g = Coord.mj_pos_to_godot(p_mj)
	_drag_moved = true
	if _ghost_mesh != null:
		_ghost_mesh.position = _drag_target_g
		_ghost_mesh.visible = true


func _end_drag() -> void:
	var oid := _dragging_obj_id
	_dragging_obj_id = ""
	if _ghost_mesh != null:
		_ghost_mesh.visible = false
	if oid == "" or not _drag_moved:
		return
	var pos_mj := Coord.godot_pos_to_mj(_drag_target_g)
	object_move_requested.emit(oid, pos_mj)
	_dispatch_move(oid, pos_mj)


func _dispatch_move(oid: String, pos_mj: Vector3) -> void:
	var r: Dictionary = await Api.post_json("/api/scene/object", {
		"op": "move",
		"object_id": oid,
		"pos": [pos_mj.x, pos_mj.y, pos_mj.z],
	})
	if not bool(r.get("ok", false)):
		push_warning("3D 拖拽移动物体失败: %s" % str(r.get("error", "")))


func _update_selection_ring() -> void:
	if _sel_ring == null:
		return
	if _selected_id == "" or _scene_graph == null:
		_sel_ring.visible = false
		return
	var node: Node3D = _scene_graph.body_for_object_id(_selected_id)
	if node == null or not is_instance_valid(node):
		_sel_ring.visible = false
		return
	_sel_ring.visible = true
	var p := node.global_position
	_sel_ring.position = Vector3(p.x, maxf(0.004, p.y - 0.018), p.z)
