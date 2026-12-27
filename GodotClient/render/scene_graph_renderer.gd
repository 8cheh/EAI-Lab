extends Node3D
## 3D 场景图渲染器（SceneGraphRenderer）。
##
## 负责把后端 DisplayModel v2（bodies / meshes / textures / cameras）与 SceneSpec
## 实例化为 Godot 3D 节点树：
## - 完整支持 box / sphere / capsule / cylinder / ellipsoid / plane / mesh；
## - 严格区分视觉层（is_visual）与碰撞线框层（is_collision），支持一键切换碰撞覆盖层；
## - 通过 AssetCache 复用基础网格、二进制 ArrayMesh、PNG 纹理与 PBR 材质；
## - 仅在极速档 / Compatibility 下启用接触阴影贴片，Forward+ 均衡及以上零空耗；
## - 维护每个可交互物体的本地包围盒与刚体元数据，供射线拾取与碰撞高亮使用。

const Coord = preload("res://render/coordinate_bridge.gd")
const AssetCacheScript = preload("res://render/asset_cache.gd")

const TRAIL_MAX_POINTS := 70

const _SHADOW_SHADER := """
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

const _TRAIL_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled;
void fragment() {
    ALBEDO = COLOR.rgb * 1.35;
    ALPHA = COLOR.a;
}
"""

static var _shadow_material: ShaderMaterial = null

var asset_cache: Node = null
var body_nodes: Dictionary = {}       # body_name -> Node3D
var body_meta: Dictionary = {}        # body_name -> {role, static, object_id, local_aabb}
var body_specs: Array = []
var display_cameras: Array = []
var scene_revision: int = -1
var robot_profile: String = ""
var show_labels: bool = false
var show_collision_wireframe: bool = false
var contact_shadows_enabled: bool = false

var _bodies_root: Node3D = null
var _zone_root: Node3D = null
var _label_root: Node3D = null
var _shadow_root: Node3D = null
var _tcp_marker: MeshInstance3D = null
var _trail_multi: MultiMeshInstance3D = null
var _trail_points: Array[Vector3] = []
var _visual_geoms: Array[MeshInstance3D] = []
var _collision_geoms: Array[MeshInstance3D] = []
var _geom_to_visual: Dictionary = {}   # geom_name -> MeshInstance3D
var _geom_to_body: Dictionary = {}     # geom_name -> body_name
var _body_visuals: Dictionary = {}     # body_name -> Array[MeshInstance3D]
var _object_labels: Dictionary = {}    # "obj_<id>" -> Label3D
var _zone_labels: Array[Label3D] = []
var _shadow_nodes: Dictionary = {}     # "obj_<id>" -> MeshInstance3D
var _shadow_radii: Dictionary = {}
var _debug_trail: bool = false


func _ready() -> void:
	_debug_trail = OS.get_environment("EAI_TRAIL_DEBUG") != ""
	asset_cache = AssetCacheScript.new()
	asset_cache.name = "AssetCache"
	add_child(asset_cache)

	_bodies_root = Node3D.new()
	_bodies_root.name = "Bodies"
	add_child(_bodies_root)

	_zone_root = Node3D.new()
	_zone_root.name = "Zones"
	add_child(_zone_root)

	_label_root = Node3D.new()
	_label_root.name = "Labels"
	add_child(_label_root)

	_shadow_root = Node3D.new()
	_shadow_root.name = "ContactShadows"
	add_child(_shadow_root)

	_setup_trail()
	_setup_tcp_marker()


func _ensure_roots() -> void:
	if asset_cache == null:
		asset_cache = AssetCacheScript.new()
		asset_cache.name = "AssetCache"
		add_child(asset_cache)
	if _bodies_root == null:
		_bodies_root = Node3D.new()
		_bodies_root.name = "Bodies"
		add_child(_bodies_root)
	if _zone_root == null:
		_zone_root = Node3D.new()
		_zone_root.name = "Zones"
		add_child(_zone_root)
	if _label_root == null:
		_label_root = Node3D.new()
		_label_root.name = "Labels"
		add_child(_label_root)
	if _shadow_root == null:
		_shadow_root = Node3D.new()
		_shadow_root.name = "ContactShadows"
		add_child(_shadow_root)
	if _trail_multi == null:
		_setup_trail()
	if _tcp_marker == null:
		_setup_tcp_marker()


## 按后端 DisplayModel v2（兼容 v1）与 SceneSpec 重建刚体与几何节点树。
func build(display: Dictionary, scene: Dictionary) -> void:
	_ensure_roots()
	asset_cache.clear_waiters()
	clear_trail()

	for child in _bodies_root.get_children():
		_bodies_root.remove_child(child)
		child.queue_free()

	body_nodes.clear()
	body_meta.clear()
	_visual_geoms.clear()
	_collision_geoms.clear()
	_geom_to_visual.clear()
	_geom_to_body.clear()
	_body_visuals.clear()

	scene_revision = int(display.get("scene_revision", scene_revision))
	robot_profile = str(display.get("robot_profile", ""))
	body_specs = display.get("bodies", [])
	display_cameras = display.get("cameras", [])
	var meshes_manifest: Dictionary = display.get("meshes", {})
	var textures_manifest: Dictionary = display.get("textures", {})
	var scene_zones_v = scene.get("zones", [])
	var has_scene_zones: bool = typeof(scene_zones_v) == TYPE_ARRAY and not (scene_zones_v as Array).is_empty()

	for spec_v in body_specs:
		if typeof(spec_v) != TYPE_DICTIONARY:
			continue
		var spec: Dictionary = spec_v
		var body_name := str(spec.get("name", ""))
		if body_name == "":
			continue
		# 目标区由 _build_zones(scene) 统一渲染（无光照、防桌面 Z-fighting、随 scene_model 同步），
		# 跳过 MuJoCo 导出的同名 zone_* 静态几何避免双层叠加发暗与闪烁。
		if has_scene_zones and body_name.begins_with("zone_"):
			continue
		var node := Node3D.new()
		node.name = body_name
		if spec.has("pos"):
			node.transform = Coord.mj_body_transform(
				spec.get("pos", [0.0, 0.0, 0.0]),
				spec.get("quat", [1.0, 0.0, 0.0, 0.0]))
		_bodies_root.add_child(node)
		body_nodes[body_name] = node
		var role := str(spec.get("role", "decor"))
		var is_static := bool(spec.get("static", false))
		var obj_id := body_name.substr(4) if body_name.begins_with("obj_") else ""
		var vis_list: Array[MeshInstance3D] = []
		var aabb_acc: Array = []

		for g_v in spec.get("geoms", []):
			if typeof(g_v) != TYPE_DICTIONARY:
				continue
			var g: Dictionary = g_v
			_build_geom(node, body_name, g, meshes_manifest, textures_manifest, vis_list, aabb_acc)

		_body_visuals[body_name] = vis_list
		body_meta[body_name] = {
			"role": role,
			"static": is_static,
			"object_id": obj_id,
			"local_aabb": AABB(Vector3(-0.03, -0.03, -0.03), Vector3(0.06, 0.06, 0.06)) \
				if aabb_acc.is_empty() else (aabb_acc[0] as AABB),
		}

	_build_zones(scene)
	_build_labels(scene)
	_rebuild_contact_shadows(scene)


func _build_geom(
	parent: Node3D,
	body_name: String,
	g: Dictionary,
	meshes_manifest: Dictionary,
	textures_manifest: Dictionary,
	vis_list: Array[MeshInstance3D],
	aabb_acc: Array
) -> void:
	var gtype := str(g.get("type", "box"))
	var gname := str(g.get("name", "geom"))
	var size: Array = g.get("size", [0.01])
	var is_visual := bool(g.get("is_visual", true))
	var is_collision := bool(g.get("is_collision", true))
	var mesh_hash_v = g.get("mesh_hash", null)
	var mesh_hash := "" if mesh_hash_v == null else str(mesh_hash_v)

	var mesh: Mesh = null
	if gtype != "mesh":
		mesh = asset_cache.get_primitive_mesh(gtype, size)
		if mesh == null:
			return
	elif mesh_hash == "":
		return

	var local_xf := Coord.mj_geom_local_transform(
		gtype, g.get("pos", [0.0, 0.0, 0.0]), g.get("quat", [1.0, 0.0, 0.0, 0.0]), size)

	var vis_mi: MeshInstance3D = null
	if is_visual:
		vis_mi = MeshInstance3D.new()
		vis_mi.name = gname
		vis_mi.transform = local_xf
		vis_mi.material_override = asset_cache.get_material(g, textures_manifest)
		if gtype != "mesh":
			vis_mi.mesh = mesh
		parent.add_child(vis_mi)
		_visual_geoms.append(vis_mi)
		vis_list.append(vis_mi)
		_geom_to_visual[gname] = vis_mi
		_geom_to_body[gname] = body_name

	var col_mi: MeshInstance3D = null
	if is_collision:
		col_mi = MeshInstance3D.new()
		col_mi.name = gname + "__col"
		col_mi.transform = local_xf
		col_mi.material_override = asset_cache.get_collision_material()
		col_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		col_mi.visible = show_collision_wireframe
		if gtype != "mesh":
			col_mi.mesh = mesh
		parent.add_child(col_mi)
		_collision_geoms.append(col_mi)
		if not _geom_to_body.has(gname):
			_geom_to_body[gname] = body_name

	if gtype == "mesh" and mesh_hash != "":
		var mesh_url := "/api/assets/mesh/%s" % mesh_hash
		if meshes_manifest.has(mesh_hash) and typeof(meshes_manifest[mesh_hash]) == TYPE_DICTIONARY:
			mesh_url = str((meshes_manifest[mesh_hash] as Dictionary).get("url", mesh_url))
		if vis_mi != null:
			asset_cache.attach_mesh(mesh_hash, mesh_url, vis_mi, col_mi)
		elif col_mi != null:
			asset_cache.attach_mesh(mesh_hash, mesh_url, col_mi, null)

	# 估算本几何在父刚体局部坐标系下的 AABB（用于 3D 视口拾取，不依赖物理引擎）
	var geom_aabb := _estimate_geom_aabb(gtype, size, local_xf)
	if aabb_acc.is_empty():
		aabb_acc.append(geom_aabb)
	else:
		aabb_acc[0] = (aabb_acc[0] as AABB).merge(geom_aabb)


static func _estimate_geom_aabb(gtype: String, size: Array, xf: Transform3D) -> AABB:
	var half := Vector3(0.03, 0.03, 0.03)
	match gtype:
		"box":
			half = Vector3(
				float(size[0]) if size.size() > 0 else 0.03,
				float(size[1]) if size.size() > 1 else 0.03,
				float(size[2]) if size.size() > 2 else 0.03)
		"sphere":
			var r := float(size[0]) if size.size() > 0 else 0.03
			half = Vector3(r, r, r)
		"cylinder":
			var r := float(size[0]) if size.size() > 0 else 0.03
			var hh := float(size[1]) if size.size() > 1 else 0.03
			half = Vector3(r, hh, r)
		"capsule":
			var r := float(size[0]) if size.size() > 0 else 0.03
			var hh := float(size[1]) if size.size() > 1 else 0.03
			half = Vector3(r, hh + r, r)
		"ellipsoid":
			half = Vector3.ONE
	var local_box := AABB(-half, half * 2.0)
	var mn := Vector3(INF, INF, INF)
	var mx := Vector3(-INF, -INF, -INF)
	for i in 8:
		var corner := local_box.position + Vector3(
			float(i & 1) * local_box.size.x,
			float((i >> 1) & 1) * local_box.size.y,
			float((i >> 2) & 1) * local_box.size.z)
		var w := xf * corner
		mn = mn.min(w)
		mx = mx.max(w)
	return AABB(mn, mx - mn)


## 套用已插值（或直通）的刚体 Godot 位姿字典（body_name -> {pos, quat}）。
func apply_poses(bodies_pose: Dictionary) -> void:
	for bname in bodies_pose.keys():
		var node: Node3D = body_nodes.get(bname, null)
		if node == null:
			continue
		var entry: Dictionary = bodies_pose[bname]
		var pos: Vector3 = entry["pos"]
		var quat: Quaternion = entry["quat"]
		node.transform = Transform3D(Basis(quat), pos)
		var lab: Label3D = _object_labels.get(bname, null)
		if lab != null:
			lab.position = pos + Vector3(0.0, 0.055, 0.0)
		if contact_shadows_enabled:
			_update_single_contact_shadow(bname, pos)


func update_tcp(pos_godot: Vector3) -> void:
	if _tcp_marker != null:
		_tcp_marker.position = pos_godot
	_update_trail(pos_godot)


func clear_trail() -> void:
	_trail_points.clear()
	if _trail_multi != null and _trail_multi.multimesh != null:
		_trail_multi.multimesh.visible_instance_count = 0


func set_labels_visible(on: bool) -> void:
	show_labels = on
	for lab in _object_labels.values():
		if is_instance_valid(lab):
			(lab as Label3D).visible = on
	for lab in _zone_labels:
		if is_instance_valid(lab):
			lab.visible = on


func set_collision_wireframe(on: bool) -> void:
	show_collision_wireframe = on
	for mi in _collision_geoms:
		if is_instance_valid(mi):
			mi.visible = on


func set_contact_shadows_enabled(on: bool) -> void:
	contact_shadows_enabled = on
	if _shadow_root != null:
		_shadow_root.visible = on


func visual_meshes_for_geom(geom_name: String) -> Array[MeshInstance3D]:
	if _geom_to_visual.has(geom_name):
		var mi: MeshInstance3D = _geom_to_visual[geom_name]
		if mi != null and is_instance_valid(mi):
			return [mi]
	var bname := str(_geom_to_body.get(geom_name, ""))
	if bname != "" and _body_visuals.has(bname):
		return _body_visuals[bname]
	return []


func body_for_object_id(object_id: String) -> Node3D:
	return body_nodes.get("obj_" + object_id, null)


func pickable_objects() -> Array[Dictionary]:
	var out: Array[Dictionary] = []
	for bname in body_meta.keys():
		var meta: Dictionary = body_meta[bname]
		if str(meta.get("role", "")) != "object" and not str(bname).begins_with("obj_"):
			continue
		var node: Node3D = body_nodes.get(bname, null)
		if node == null or not is_instance_valid(node):
			continue
		out.append({
			"body_name": bname,
			"object_id": str(meta.get("object_id", "")),
			"node": node,
			"local_aabb": meta.get("local_aabb", AABB()),
		})
	return out


func visual_geom_count() -> int:
	return _visual_geoms.size()


func collision_geom_count() -> int:
	return _collision_geoms.size()


# ------------------------------------------------------------------ 内部辅助
func _setup_tcp_marker() -> void:
	_tcp_marker = MeshInstance3D.new()
	_tcp_marker.name = "TcpMarker"
	var sm := SphereMesh.new()
	sm.radius = 0.0085
	sm.height = 0.017
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.2, 0.95, 0.45)
	mat.emission_enabled = true
	mat.emission = Color(0.15, 0.8, 0.35)
	_tcp_marker.mesh = sm
	_tcp_marker.material_override = mat
	_tcp_marker.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_tcp_marker)


func _setup_trail() -> void:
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
	var sh := Shader.new()
	sh.code = _TRAIL_SHADER
	var mat := ShaderMaterial.new()
	mat.shader = sh
	_trail_multi.material_override = mat
	_trail_multi.custom_aabb = AABB(Vector3(-1.5, -0.2, -1.5), Vector3(3.5, 2.0, 3.5))
	add_child(_trail_multi)


func _update_trail(p: Vector3) -> void:
	if _trail_multi == null:
		return
	var gap := INF
	if not _trail_points.is_empty():
		gap = p.distance_to(_trail_points[_trail_points.size() - 1])
	if gap > 0.25:
		_trail_points.clear()
	if _trail_points.is_empty() or gap > 0.0012:
		_trail_points.append(p)
		while _trail_points.size() > TRAIL_MAX_POINTS:
			_trail_points.pop_front()
		_redraw_trail()


func _redraw_trail() -> void:
	if _trail_multi == null or _trail_multi.multimesh == null:
		return
	var mm := _trail_multi.multimesh
	var n := _trail_points.size()
	mm.visible_instance_count = n
	for i in range(n):
		var t := float(i + 1) / float(n)
		var s := 0.45 + 0.55 * t
		mm.set_instance_transform(i, Transform3D(
			Basis.IDENTITY.scaled(Vector3.ONE * s), _trail_points[i]))
		mm.set_instance_color(i, Color(0.15, 1.0, 0.55, 0.06 + 0.94 * t * t))
	if _debug_trail:
		print("trail points=", n)


func _build_zones(scene: Dictionary) -> void:
	for child in _zone_root.get_children():
		child.queue_free()
	for zone_v in scene.get("zones", []):
		if typeof(zone_v) != TYPE_DICTIONARY:
			continue
		var zone: Dictionary = zone_v
		var pos: Array = zone.get("pos", [0.0, 0.0, 0.0])
		var radius := float(zone.get("radius", 0.06))
		var mi := MeshInstance3D.new()
		var cyl := CylinderMesh.new()
		cyl.top_radius = radius
		cyl.bottom_radius = radius
		cyl.height = 0.003
		cyl.radial_segments = 24
		mi.mesh = cyl
		var mat := StandardMaterial3D.new()
		var zc := _color_of(str(zone.get("color", "green")))
		mat.albedo_color = Color(zc.r, zc.g, zc.b, 0.35)
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mi.material_override = mat
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.position = Coord.mj_pos_to_godot([float(pos[0]), float(pos[1]), float(pos[2]) + 0.002])
		_zone_root.add_child(mi)


func _build_labels(scene: Dictionary) -> void:
	for child in _label_root.get_children():
		child.queue_free()
	_object_labels.clear()
	_zone_labels.clear()
	for obj_v in scene.get("objects", []):
		if typeof(obj_v) != TYPE_DICTIONARY:
			continue
		var obj: Dictionary = obj_v
		var oid := str(obj.get("object_id", ""))
		var pos: Array = obj.get("pos", [0.0, 0.0, 0.0])
		var text := "%s%s" % [str(obj.get("color_zh", "")), str(obj.get("kind_zh", ""))]
		var lab := Label3D.new()
		lab.text = text
		lab.font_size = 18
		lab.pixel_size = 0.0007
		lab.outline_size = 5
		lab.outline_modulate = Color(0.05, 0.07, 0.10, 0.9)
		lab.modulate = _color_of(str(obj.get("color", "")))
		lab.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lab.position = Coord.mj_pos_to_godot([
			float(pos[0]), float(pos[1]),
			float(pos[2]) + float(obj.get("size", 0.04)) * 0.5 + 0.055])
		lab.visible = show_labels
		_label_root.add_child(lab)
		_object_labels["obj_" + oid] = lab
	for zone_v in scene.get("zones", []):
		if typeof(zone_v) != TYPE_DICTIONARY:
			continue
		var zone: Dictionary = zone_v
		var pos: Array = zone.get("pos", [0.0, 0.0, 0.0])
		var lab := Label3D.new()
		var z_label := str(zone.get("label", "")).strip_edges()
		lab.text = z_label if z_label != "" else "目标区"
		lab.font_size = 18
		lab.pixel_size = 0.0007
		lab.outline_size = 4
		lab.outline_modulate = Color(0.04, 0.06, 0.08, 0.9)
		lab.modulate = _color_of(str(zone.get("color", "green")))
		lab.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lab.position = Coord.mj_pos_to_godot([float(pos[0]), float(pos[1]), float(pos[2]) + 0.03])
		lab.visible = show_labels
		_label_root.add_child(lab)
		_zone_labels.append(lab)


static func _shadow_mat() -> ShaderMaterial:
	if _shadow_material == null:
		var sh := Shader.new()
		sh.code = _SHADOW_SHADER
		_shadow_material = ShaderMaterial.new()
		_shadow_material.shader = sh
	return _shadow_material


func _make_shadow_quad(radius: float) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(2.0, 2.0)
	mi.mesh = q
	mi.material_override = _shadow_mat()
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.rotation = Vector3(-PI * 0.5, 0.0, 0.0)
	mi.scale = Vector3(radius, 1.0, radius)
	return mi


func _rebuild_contact_shadows(scene: Dictionary) -> void:
	for child in _shadow_root.get_children():
		child.queue_free()
	_shadow_nodes.clear()
	_shadow_radii.clear()
	_shadow_root.visible = contact_shadows_enabled
	var base_shadow := _make_shadow_quad(0.14)
	base_shadow.position = Vector3(0.0, 0.0018, 0.0)
	_shadow_root.add_child(base_shadow)
	for obj_v in scene.get("objects", []):
		if typeof(obj_v) != TYPE_DICTIONARY:
			continue
		var obj: Dictionary = obj_v
		var oid := str(obj.get("object_id", ""))
		if oid == "":
			continue
		var sz := float(obj.get("size", 0.04))
		var radius := sz * 1.35
		var node := _make_shadow_quad(radius)
		node.position = Vector3(0.0, 0.0018, 0.0)
		_shadow_root.add_child(node)
		_shadow_nodes["obj_" + oid] = node
		_shadow_radii["obj_" + oid] = radius


func _update_single_contact_shadow(bname: String, wp: Vector3) -> void:
	var node: MeshInstance3D = _shadow_nodes.get(bname, null)
	if node == null or not is_instance_valid(node):
		return
	var h := maxf(0.0, wp.y)
	var radius := float(_shadow_radii.get(bname, 0.05))
	var shrink := clampf(1.0 - h * 3.0, 0.35, 1.0)
	node.position = Vector3(wp.x, 0.0018, wp.z)
	node.scale = Vector3(radius * shrink, 1.0, radius * shrink)
	var fade := clampf(1.0 - h / 0.30, 0.0, 1.0)
	node.set_instance_shader_parameter("strength", 0.26 * fade * fade)
	node.visible = h < 0.30


static func _color_of(color_key: String) -> Color:
	match color_key:
		"red": return Color(0.95, 0.28, 0.28)
		"green": return Color(0.30, 0.90, 0.40)
		"blue": return Color(0.30, 0.55, 0.98)
		"yellow": return Color(0.98, 0.86, 0.25)
		"orange": return Color(0.98, 0.55, 0.20)
		"purple": return Color(0.72, 0.40, 0.98)
		"cyan": return Color(0.25, 0.85, 0.90)
		"gray": return Color(0.62, 0.65, 0.70)
		_: return Color(0.85, 0.87, 0.90)
