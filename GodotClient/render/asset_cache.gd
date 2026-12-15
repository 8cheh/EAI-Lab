extends Node
## 网格、纹理、基础几何与 PBR 材质资源池（AssetCache）。
##
## - 按内容哈希缓存后端 EAIM v1 二进制网格与 PNG 纹理，跨场景重建零重复下载；
## - 异步拉取未命中网格时先展示轻量 AABB 占位盒，完成后无缝替换；
## - 材质严格尊重 DisplayModel v2 的 geom.pbr（metallic / roughness / specular /
##   emission / tex_hash），仅对内置 EAI-A6 调色板叠加清漆高光，绝不暴力覆写外部模型材质。

signal mesh_ready(mesh_hash: String, mesh: ArrayMesh)
signal texture_ready(tex_hash: String, texture: ImageTexture)

const Coord = preload("res://render/coordinate_bridge.gd")

const EAIM_MAGIC := "EAIM"
const MESH_FLAG_NORMALS := 1
const MESH_FLAG_UV := 2

# 内置实验物体彩色材质名称（仅给这些内置材质加清漆高光，不干扰外部机器人）
const _BUILTIN_OBJECT_MATS := {
	"mat_red": true,
	"mat_green": true,
	"mat_blue": true,
	"mat_yellow": true,
	"mat_orange": true,
	"mat_purple": true,
	"mat_gray": true,
	"mat_cyan": true,
}

const _COLLISION_OVERLAY_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled;
uniform vec4 tint : source_color = vec4(0.12, 0.92, 1.0, 1.0);
void vertex() {
    VERTEX += NORMAL * 0.0009;
}
void fragment() {
    float ndv = abs(dot(normalize(NORMAL), normalize(VIEW)));
    float rim = pow(clamp(1.0 - ndv, 0.0, 1.0), 1.65);
    float grid = step(0.86, abs(sin((UV.x + UV.y) * 40.0)));
    ALBEDO = tint.rgb * (0.9 + 0.35 * rim);
    ALPHA = clamp(0.10 + 0.55 * rim + 0.10 * grid, 0.08, 0.72);
}
"""

var _meshes: Dictionary = {}          # mesh_hash -> ArrayMesh
var _textures: Dictionary = {}        # tex_hash -> ImageTexture
var _primitives: Dictionary = {}      # key -> PrimitiveMesh
var _materials: Dictionary = {}       # key -> StandardMaterial3D
var _mesh_inflight: Dictionary = {}   # mesh_hash -> true
var _tex_inflight: Dictionary = {}    # tex_hash -> true
var _mesh_waiters: Dictionary = {}    # mesh_hash -> Array[Dictionary{node, col_node}]
var _tex_waiters: Dictionary = {}     # tex_hash -> Array[StandardMaterial3D]
var _collision_mat: ShaderMaterial = null
var _placeholder_mesh: BoxMesh = null


func clear_waiters() -> void:
	_mesh_waiters.clear()


func has_mesh(mesh_hash: String) -> bool:
	return _meshes.has(mesh_hash)


func has_texture(tex_hash: String) -> bool:
	return _textures.has(tex_hash)


func cached_mesh_count() -> int:
	return _meshes.size()


func cached_texture_count() -> int:
	return _textures.size()


func cached_material_count() -> int:
	return _materials.size()


func get_collision_material() -> ShaderMaterial:
	if _collision_mat == null:
		var sh := Shader.new()
		sh.code = _COLLISION_OVERLAY_SHADER
		_collision_mat = ShaderMaterial.new()
		_collision_mat.shader = sh
	return _collision_mat


func _get_placeholder_mesh() -> BoxMesh:
	if _placeholder_mesh == null:
		_placeholder_mesh = BoxMesh.new()
		_placeholder_mesh.size = Vector3(0.06, 0.06, 0.06)
	return _placeholder_mesh


## 按类型与量化尺寸获取或创建复用基础网格。
func get_primitive_mesh(gtype: String, size: Array) -> Mesh:
	match gtype:
		"box":
			var sx := maxf(0.0005, float(size[0]) if size.size() > 0 else 0.01)
			var sy := maxf(0.0005, float(size[1]) if size.size() > 1 else sx)
			var sz := maxf(0.0005, float(size[2]) if size.size() > 2 else sx)
			var key := "box:%.4f,%.4f,%.4f" % [sx, sy, sz]
			if not _primitives.has(key):
				var b := BoxMesh.new()
				b.size = Vector3(sx * 2.0, sy * 2.0, sz * 2.0)
				_primitives[key] = b
			return _primitives[key]
		"sphere":
			var r := maxf(0.0005, float(size[0]) if size.size() > 0 else 0.01)
			var key := "sphere:%.4f" % r
			if not _primitives.has(key):
				var s := SphereMesh.new()
				s.radius = r
				s.height = r * 2.0
				s.radial_segments = 20
				s.rings = 10
				_primitives[key] = s
			return _primitives[key]
		"cylinder":
			var r := maxf(0.0005, float(size[0]) if size.size() > 0 else 0.01)
			var hh := maxf(0.0005, float(size[1]) if size.size() > 1 else 0.01)
			var key := "cyl:%.4f,%.4f" % [r, hh]
			if not _primitives.has(key):
				var c := CylinderMesh.new()
				c.top_radius = r
				c.bottom_radius = r
				c.height = hh * 2.0
				c.radial_segments = 20
				_primitives[key] = c
			return _primitives[key]
		"capsule":
			var r := maxf(0.0005, float(size[0]) if size.size() > 0 else 0.01)
			var hh := maxf(0.0, float(size[1]) if size.size() > 1 else 0.01)
			var key := "cap:%.4f,%.4f" % [r, hh]
			if not _primitives.has(key):
				var cap := CapsuleMesh.new()
				cap.radius = r
				cap.height = (hh + r) * 2.0
				cap.radial_segments = 16
				cap.rings = 6
				_primitives[key] = cap
			return _primitives[key]
		"ellipsoid":
			var key := "ellipsoid:unit"
			if not _primitives.has(key):
				var e := SphereMesh.new()
				e.radius = 1.0
				e.height = 2.0
				e.radial_segments = 20
				e.rings = 12
				_primitives[key] = e
			return _primitives[key]
		"plane":
			var hx := float(size[0]) if size.size() > 0 else 0.0
			var hy := float(size[1]) if size.size() > 1 else 0.0
			var w := hx * 2.0 if hx > 0.001 else 6.0
			var d := hy * 2.0 if hy > 0.001 else 6.0
			var key := "plane:%.3f,%.3f" % [w, d]
			if not _primitives.has(key):
				var p := PlaneMesh.new()
				p.size = Vector2(w, d)
				_primitives[key] = p
			return _primitives[key]
		_:
			return null


## 根据 DisplayModel v2 的 geom 字典构建或复用 PBR StandardMaterial3D。
func get_material(geom: Dictionary, textures_manifest: Dictionary = {}) -> StandardMaterial3D:
	var rgba: Array = geom.get("rgba", [0.8, 0.8, 0.8, 1.0])
	var r := float(rgba[0]) if rgba.size() > 0 else 0.8
	var g := float(rgba[1]) if rgba.size() > 1 else 0.8
	var b := float(rgba[2]) if rgba.size() > 2 else 0.8
	var a := float(rgba[3]) if rgba.size() > 3 else 1.0

	var mat_name := str(geom.get("material", ""))
	var pbr_v = geom.get("pbr", null)
	var pbr: Dictionary = pbr_v if typeof(pbr_v) == TYPE_DICTIONARY else {}
	var metallic := clampf(float(pbr.get("metallic", 0.05)), 0.0, 1.0)
	var roughness := clampf(float(pbr.get("roughness", 0.55)), 0.04, 1.0)
	var specular := clampf(float(pbr.get("specular", 0.5)), 0.0, 1.0)
	var emission := maxf(0.0, float(pbr.get("emission", 0.0)))
	var tex_hash_v = pbr.get("tex_hash", null)
	var tex_hash := "" if tex_hash_v == null else str(tex_hash_v)

	# 仅针对内置 EAI-A6 材质在保持原风格的基础上补充清漆，不覆写外部模型配色
	var clearcoat := 0.0
	var clearcoat_rough := 0.2
	if mat_name == "mat_arm":
		if pbr.is_empty():
			r = 0.84; g = 0.87; b = 0.91; metallic = 0.78; roughness = 0.22
		clearcoat = 0.45
		clearcoat_rough = 0.16
	elif mat_name == "mat_arm_dark":
		if pbr.is_empty():
			r = 0.11; g = 0.13; b = 0.16; metallic = 0.55; roughness = 0.34
	elif mat_name == "mat_finger":
		if pbr.is_empty():
			r = 0.10; g = 0.105; b = 0.115; metallic = 0.15; roughness = 0.68
	elif mat_name == "mat_table":
		# 后端 MuJoCo 用白桌面以利 HSV 视觉分割；Godot 3D 视口保持深灰蓝金属台面，
		# 让彩色实验物体、规划轨迹线、接触力箭头与三轴 Gizmo 在视口中清晰可读。
		r = 0.22; g = 0.26; b = 0.32
		metallic = 0.42; roughness = 0.34
		clearcoat = 0.25
		clearcoat_rough = 0.22
	elif _BUILTIN_OBJECT_MATS.has(mat_name):
		if pbr.is_empty():
			metallic = 0.05; roughness = 0.24
		clearcoat = 0.45
		clearcoat_rough = 0.20

	var key := "%s|%.3f,%.3f,%.3f,%.3f|%.2f,%.2f,%.2f,%.2f|%.2f|%s" % [
		mat_name, r, g, b, a, metallic, roughness, specular, emission, clearcoat, tex_hash]
	if _materials.has(key):
		return _materials[key]

	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(r, g, b, a)
	mat.metallic = metallic
	mat.roughness = roughness
	mat.metallic_specular = specular
	if clearcoat > 0.01:
		mat.clearcoat_enabled = true
		mat.clearcoat = clearcoat
		mat.clearcoat_roughness = clearcoat_rough
	if emission > 0.001:
		mat.emission_enabled = true
		mat.emission = Color(r, g, b)
		mat.emission_energy_multiplier = emission
	if a < 0.99:
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	if tex_hash != "":
		var tex_url := "/api/assets/texture/%s" % tex_hash
		if textures_manifest.has(tex_hash) and typeof(textures_manifest[tex_hash]) == TYPE_DICTIONARY:
			tex_url = str((textures_manifest[tex_hash] as Dictionary).get("url", tex_url))
		attach_texture(tex_hash, tex_url, mat)
	_materials[key] = mat
	return mat


## 为 MeshInstance3D 绑定指定哈希的后端网格；未缓存时先设占位盒并异步下载。
func attach_mesh(
	mesh_hash: String,
	url: String,
	target: MeshInstance3D,
	collision_target: MeshInstance3D = null
) -> void:
	if mesh_hash == "" or target == null:
		return
	if _meshes.has(mesh_hash):
		var m: ArrayMesh = _meshes[mesh_hash]
		target.mesh = m
		if collision_target != null and is_instance_valid(collision_target):
			collision_target.mesh = m
		return
	target.mesh = _get_placeholder_mesh()
	if collision_target != null and is_instance_valid(collision_target):
		collision_target.mesh = _get_placeholder_mesh()
	if not _mesh_waiters.has(mesh_hash):
		_mesh_waiters[mesh_hash] = []
	(_mesh_waiters[mesh_hash] as Array).append({"vis": target, "col": collision_target})
	if _mesh_inflight.has(mesh_hash):
		return
	_mesh_inflight[mesh_hash] = true
	var req_url := url if url != "" else "/api/assets/mesh/%s" % mesh_hash
	_fetch_bytes(req_url, func(ok: bool, raw: PackedByteArray) -> void:
		_mesh_inflight.erase(mesh_hash)
		if not ok or raw.is_empty():
			push_warning("AssetCache: 下载网格失败 hash=%s url=%s" % [mesh_hash, req_url])
			_mesh_waiters.erase(mesh_hash)
			return
		var built := parse_eaim_mesh(raw)
		if built == null:
			push_warning("AssetCache: 解析 EAIM 网格失败 hash=%s bytes=%d" % [mesh_hash, raw.size()])
			_mesh_waiters.erase(mesh_hash)
			return
		_meshes[mesh_hash] = built
		var waiters: Array = _mesh_waiters.get(mesh_hash, [])
		_mesh_waiters.erase(mesh_hash)
		for entry in waiters:
			var vis_node: MeshInstance3D = entry.get("vis", null)
			if vis_node != null and is_instance_valid(vis_node):
				vis_node.mesh = built
			var col_node: MeshInstance3D = entry.get("col", null)
			if col_node != null and is_instance_valid(col_node):
				col_node.mesh = built
		mesh_ready.emit(mesh_hash, built))


## 为材质绑定后端 PNG 纹理；未缓存时异步下载并自动挂载。
func attach_texture(tex_hash: String, url: String, mat: StandardMaterial3D) -> void:
	if tex_hash == "" or mat == null:
		return
	if _textures.has(tex_hash):
		mat.albedo_texture = _textures[tex_hash]
		return
	if not _tex_waiters.has(tex_hash):
		_tex_waiters[tex_hash] = []
	(_tex_waiters[tex_hash] as Array).append(mat)
	if _tex_inflight.has(tex_hash):
		return
	_tex_inflight[tex_hash] = true
	var req_url := url if url != "" else "/api/assets/texture/%s" % tex_hash
	_fetch_bytes(req_url, func(ok: bool, raw: PackedByteArray) -> void:
		_tex_inflight.erase(tex_hash)
		if not ok or raw.is_empty():
			push_warning("AssetCache: 下载纹理失败 hash=%s url=%s" % [tex_hash, req_url])
			_tex_waiters.erase(tex_hash)
			return
		var tex := decode_png_texture(raw)
		if tex == null:
			push_warning("AssetCache: 解码 PNG 纹理失败 hash=%s" % tex_hash)
			_tex_waiters.erase(tex_hash)
			return
		_textures[tex_hash] = tex
		var waiters: Array = _tex_waiters.get(tex_hash, [])
		_tex_waiters.erase(tex_hash)
		for m in waiters:
			if m != null:
				(m as StandardMaterial3D).albedo_texture = tex
		texture_ready.emit(tex_hash, tex))


## 手动注入已解码网格（供单元测试与离线验证使用）。
func put_mesh(mesh_hash: String, mesh: ArrayMesh) -> void:
	if mesh_hash != "" and mesh != null:
		_meshes[mesh_hash] = mesh


## 解码 EAIM v1 小端二进制网格 -> Godot Y-up ArrayMesh。
## 布局：4B "EAIM" + 5x uint32 (version, flags, v_count, i_count, reserved)
##       + float32[v*3] verts + optional float32[v*3] normals + optional float32[v*2] uvs
##       + int32[i] indices（MuJoCo/OBJ 为 CCW，转为 Godot 正面 CW：(i0, i2, i1)）。
static func parse_eaim_mesh(bytes: PackedByteArray) -> ArrayMesh:
	if bytes.size() < 24:
		return null
	if bytes[0] != 69 or bytes[1] != 65 or bytes[2] != 73 or bytes[3] != 77:
		return null
	var sp := StreamPeerBuffer.new()
	sp.big_endian = false
	sp.data_array = bytes
	sp.seek(4)
	var version := sp.get_u32()
	var flags := sp.get_u32()
	var v_count := sp.get_u32()
	var i_count := sp.get_u32()
	var _reserved := sp.get_u32()
	if version != 1 or v_count <= 0 or i_count < 3 or (i_count % 3) != 0:
		return null

	var has_normals := (flags & MESH_FLAG_NORMALS) != 0
	var has_uv := (flags & MESH_FLAG_UV) != 0
	var expected_bytes := 24 + v_count * 12 + (v_count * 12 if has_normals else 0) \
		+ (v_count * 8 if has_uv else 0) + i_count * 4
	if bytes.size() < expected_bytes:
		return null

	var verts := PackedVector3Array()
	verts.resize(v_count)
	for i in v_count:
		var x := sp.get_float()
		var y := sp.get_float()
		var z := sp.get_float()
		verts[i] = Vector3(x, z, -y)

	var normals := PackedVector3Array()
	if has_normals:
		normals.resize(v_count)
		for i in v_count:
			var nx := sp.get_float()
			var ny := sp.get_float()
			var nz := sp.get_float()
			var n := Vector3(nx, nz, -ny)
			normals[i] = n.normalized() if n.length_squared() > 1e-12 else Vector3.UP

	var uvs := PackedVector2Array()
	if has_uv:
		uvs.resize(v_count)
		for i in v_count:
			var u := sp.get_float()
			var v := sp.get_float()
			uvs[i] = Vector2(u, 1.0 - v)

	var indices := PackedInt32Array()
	indices.resize(i_count)
	var tri_count := i_count / 3
	for t in tri_count:
		var base := t * 3
		var i0 := sp.get_32()
		var i1 := sp.get_32()
		var i2 := sp.get_32()
		# MuJoCo/OBJ CCW -> Godot ArrayMesh CW 正面绕序
		indices[base] = i0
		indices[base + 1] = i2
		indices[base + 2] = i1

	if not has_normals:
		normals = _compute_vertex_normals(verts, indices)

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = normals
	if has_uv:
		arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = indices

	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh


## 为缺少法线的 CW 绕序三角形网格计算面积加权平滑顶点法线。
static func _compute_vertex_normals(
	verts: PackedVector3Array,
	indices: PackedInt32Array
) -> PackedVector3Array:
	var n := verts.size()
	var acc := PackedVector3Array()
	acc.resize(n)
	for i in n:
		acc[i] = Vector3.ZERO
	var tri_count := indices.size() / 3
	for t in tri_count:
		var a := indices[t * 3]
		var b := indices[t * 3 + 1]
		var c := indices[t * 3 + 2]
		if a < 0 or b < 0 or c < 0 or a >= n or b >= n or c >= n:
			continue
		# CW 正面外法线 = (v_c - v_a) x (v_b - v_a)
		var fn := (verts[c] - verts[a]).cross(verts[b] - verts[a])
		acc[a] += fn
		acc[b] += fn
		acc[c] += fn
	for i in n:
		var v := acc[i]
		acc[i] = v.normalized() if v.length_squared() > 1e-12 else Vector3.UP
	return acc


static func decode_png_texture(bytes: PackedByteArray) -> ImageTexture:
	var img := Image.new()
	var err := img.load_png_from_buffer(bytes)
	if err != OK:
		return null
	return ImageTexture.create_from_image(img)


func _fetch_bytes(path_or_url: String, on_done: Callable) -> void:
	if not is_inside_tree():
		on_done.call(false, PackedByteArray())
		return
	var full_url := path_or_url
	if path_or_url.begins_with("/"):
		full_url = Api.base_url + path_or_url
	var http := HTTPRequest.new()
	http.timeout = 20.0
	add_child(http)
	http.request_completed.connect(func(
		res: int,
		code: int,
		_headers: PackedStringArray,
		body: PackedByteArray
	) -> void:
		http.queue_free()
		var ok := res == HTTPRequest.RESULT_SUCCESS and code >= 200 and code < 300
		on_done.call(ok, body if ok else PackedByteArray()))
	var err := http.request(full_url, PackedStringArray(), HTTPClient.METHOD_GET)
	if err != OK:
		http.queue_free()
		on_done.call(false, PackedByteArray())
