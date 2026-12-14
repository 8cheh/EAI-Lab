extends RefCounted
## MuJoCo (右手 Z-up) <-> Godot (右手 Y-up) 严密坐标与几何变换核。
##
## 坐标映射（纯旋转，det = +1）：
##   MuJoCo (x, y, z) -> Godot (x, z, -y)   即绕 +X 轴旋转 -90° (MJ_BASIS)
##   Godot (x, y, z)  -> MuJoCo (x, -z, y)  即绕 +X 轴旋转 +90° (MJ_BASIS_INV)
##
## 几何局部变换推导：
##   父刚体世界基为 B_body = MJ_BASIS * R_body_mj * MJ_BASIS_INV；
##   子几何满足 B_geom_child * p_mesh_g = MJ_BASIS * R_geom_mj * p_geom_mj：
##   - box / sphere：网格直接按 MuJoCo 轴构建（p_geom_mj = p_mesh_g），
##     故 B_geom_child = MJ_BASIS * R_geom_mj；
##   - ellipsoid：单位 SphereMesh + MuJoCo 半轴缩放，
##     故 B_geom_child = MJ_BASIS * R_geom_mj * Scale(rx, ry, rz)；
##   - cylinder / capsule / plane：Godot 原生对称轴/法向为 +Y，需先经 MJ_BASIS_INV
##     对齐至 MuJoCo +Z，故 B_geom_child = MJ_BASIS * R_geom_mj * MJ_BASIS_INV；
##   - mesh：构建 ArrayMesh 时顶点与法线已预变换到 Godot 系（p_mesh_g = MJ_BASIS * p_geom_mj），
##     故 B_geom_child = MJ_BASIS * R_geom_mj * MJ_BASIS_INV；
##   - camera：MuJoCo 与 Godot 相机局部系均为（+X 右、+Y 上、-Z 前），
##     故 B_cam_child = MJ_BASIS * R_cam_mj（不乘 MJ_BASIS_INV）。

const MJ_BASIS := Basis(Vector3(1.0, 0.0, 0.0), -PI * 0.5)
const MJ_BASIS_INV := Basis(Vector3(1.0, 0.0, 0.0), PI * 0.5)


## MuJoCo 点坐标 (x, y, z) -> Godot 点坐标 (x, z, -y)。
static func mj_pos_to_godot(pos) -> Vector3:
	if pos is Vector3:
		var v: Vector3 = pos
		return Vector3(v.x, v.z, -v.y)
	if typeof(pos) == TYPE_ARRAY and (pos as Array).size() >= 3:
		var a: Array = pos
		return Vector3(float(a[0]), float(a[2]), -float(a[1]))
	return Vector3.ZERO


## Godot 点坐标 (gx, gy, gz) -> MuJoCo 点坐标 (gx, -gz, gy)。
static func godot_pos_to_mj(pos: Vector3) -> Vector3:
	return Vector3(pos.x, -pos.z, pos.y)


## MuJoCo 方向/法向/力矢量 -> Godot 矢量。
static func mj_vec_to_godot(vec) -> Vector3:
	return mj_pos_to_godot(vec)


## 将 MuJoCo [w, x, y, z] 四元数解包为 MuJoCo 空间下的 Godot Quaternion(x, y, z, w)。
static func mj_raw_quat(q_wxyz) -> Quaternion:
	if q_wxyz is Quaternion:
		var qq: Quaternion = q_wxyz
		return qq.normalized() if qq.length_squared() > 1e-12 else Quaternion.IDENTITY
	if typeof(q_wxyz) == TYPE_ARRAY and (q_wxyz as Array).size() >= 4:
		var a: Array = q_wxyz
		var q := Quaternion(float(a[1]), float(a[2]), float(a[3]), float(a[0]))
		return q.normalized() if q.length_squared() > 1e-12 else Quaternion.IDENTITY
	return Quaternion.IDENTITY


## MuJoCo [w, x, y, z] 四元数 -> 等价于 MJ_BASIS * R_mj * MJ_BASIS_INV 的 Godot 四元数。
## 数学恒等式：q_B * (qx, qy, qz, qw) * q_B^-1 = (qx, qz, -qy, qw)。
static func mj_quat_to_godot_quat(q_wxyz) -> Quaternion:
	var q := mj_raw_quat(q_wxyz)
	return Quaternion(q.x, q.z, -q.y, q.w).normalized()


## MuJoCo [w, x, y, z] 四元数 -> Godot 旋转基（MJ_BASIS * R_mj * MJ_BASIS_INV）。
static func mj_quat_to_godot_basis(q_wxyz) -> Basis:
	return Basis(mj_quat_to_godot_quat(q_wxyz))


## MuJoCo 刚体世界位姿 -> Godot Transform3D。
static func mj_body_transform(pos, quat_wxyz) -> Transform3D:
	return Transform3D(mj_quat_to_godot_basis(quat_wxyz), mj_pos_to_godot(pos))


## MuJoCo 几何相对父刚体的局部变换（修复原 plane 漏旋转并完整支持 ellipsoid 与 mesh）。
static func mj_geom_local_transform(
	gtype: String,
	pos,
	quat_wxyz,
	size: Array = []
) -> Transform3D:
	var origin := mj_pos_to_godot(pos)
	match gtype:
		"cylinder", "capsule", "plane", "mesh":
			return Transform3D(mj_quat_to_godot_basis(quat_wxyz), origin)
		"ellipsoid":
			var rx := maxf(0.0005, float(size[0]) if size.size() > 0 else 0.05)
			var ry := maxf(0.0005, float(size[1]) if size.size() > 1 else rx)
			var rz := maxf(0.0005, float(size[2]) if size.size() > 2 else rx)
			var b := MJ_BASIS * Basis(mj_raw_quat(quat_wxyz)) * Basis.from_scale(Vector3(rx, ry, rz))
			return Transform3D(b, origin)
		_:
			# box / sphere
			var b := MJ_BASIS * Basis(mj_raw_quat(quat_wxyz))
			return Transform3D(b, origin)


## MuJoCo 相机相对父刚体（或 world）的局部变换。
## 与 Godot Camera3D 一致（+X 右、+Y 上、-Z 前），不右乘 MJ_BASIS_INV。
static func mj_camera_local_transform(pos, quat_wxyz) -> Transform3D:
	var origin := mj_pos_to_godot(pos)
	var b := MJ_BASIS * Basis(mj_raw_quat(quat_wxyz))
	return Transform3D(b, origin)


## 将 MuJoCo 光照方向矢量映射为 Godot DirectionalLight3D 基（光源沿局部 -Z 照射）。
static func mj_light_dir_to_basis(dir_mj) -> Basis:
	var d := mj_vec_to_godot(dir_mj)
	if d.length_squared() < 1e-8:
		d = Vector3(0.0, -1.0, 0.0)
	else:
		d = d.normalized()
	var up := Vector3.UP if absf(d.dot(Vector3.UP)) < 0.98 else Vector3.FORWARD
	return Basis.looking_at(d, up)
