"""MuJoCo 3D 显示模型 v2 导出器与内容哈希资产仓库（DisplayExporter）。

导出与渲染引擎解耦的完整场景描述（``schema_version=2``，完全兼容 v1 ``bodies``）：
- 所有刚体与几何（box / sphere / capsule / cylinder / ellipsoid / plane / mesh）；
- 视觉/碰撞分层标注（``group`` / ``is_visual`` / ``is_collision`` / ``contype`` / ``conaffinity``）；
- 原生 PBR 材质属性（``metallic`` / ``roughness`` / ``specular`` / ``emission`` / ``tex_hash``）；
- Mesh 顶点/法线/UV/索引打包为紧凑小端二进制（``EAIM`` v1 格式），按内容 SHA-256 哈希去重缓存；
- Texture 编码为 PNG 字节，按内容哈希去重缓存；
- 动态导出全部 MuJoCo 相机（含局部 ``pos/quat/fovy/projection/intrinsics_320x240``）与灯光。
"""
from __future__ import annotations

import hashlib
import struct
import threading
import zlib
from typing import Any

import mujoco
import numpy as np

from .renderer import compute_camera_intrinsics
from .robot_profile import RobotBinding

MESH_MAGIC = b"EAIM"
MESH_BINARY_VERSION = 1
MESH_FLAG_NORMALS = 1 << 0
MESH_FLAG_UV = 1 << 1

_GEOM_TYPE_MAP: dict[int, str] = {
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}


class AssetRegistry:
    """线程安全的 Mesh 与 Texture 内容哈希内存仓库（跨场景重建复用）。"""

    def __init__(self, max_entries: int = 512) -> None:
        self._lock = threading.RLock()
        self._meshes: dict[str, bytes] = {}
        self._textures: dict[str, bytes] = {}
        self._max_entries = int(max_entries)

    def put_mesh(self, mesh_hash: str, payload: bytes) -> None:
        with self._lock:
            if len(self._meshes) >= self._max_entries and mesh_hash not in self._meshes:
                self._meshes.pop(next(iter(self._meshes)))
            self._meshes[mesh_hash] = payload

    def get_mesh(self, mesh_hash: str) -> bytes | None:
        with self._lock:
            return self._meshes.get(mesh_hash)

    def put_texture(self, tex_hash: str, payload: bytes) -> None:
        with self._lock:
            if len(self._textures) >= self._max_entries and tex_hash not in self._textures:
                self._textures.pop(next(iter(self._textures)))
            self._textures[tex_hash] = payload

    def get_texture(self, tex_hash: str) -> bytes | None:
        with self._lock:
            return self._textures.get(tex_hash)


def _encode_png_pure(img: np.ndarray) -> bytes:
    """纯 Python + zlib PNG 编码器（支持 RGB/RGBA/Gray，无需强制依赖 cv2）。"""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        color_type = 0
        raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    else:
        h, w, ch = arr.shape
        if ch == 1:
            color_type = 0
            raw = b"".join(b"\x00" + arr[y, :, 0].tobytes() for y in range(h))
        elif ch == 3:
            color_type = 2
            raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
        elif ch == 4:
            color_type = 6
            raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
        else:
            rgb = arr[:, :, :3]
            color_type = 2
            raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def pack_mesh_binary(model: mujoco.MjModel, mesh_id: int) -> tuple[bytes, dict[str, Any]]:
    """将 MuJoCo MjModel 中第 mesh_id 个网格打包为对齐的 EAIM v1 小端二进制。

    说明：MuJoCo 对顶点、法线与 UV 分别维护独立索引表（mesh_face / mesh_facenormal /
    mesh_facetexcoord），这里按唯一 ``(v, n, uv)`` 顶点组合展开对齐，客户端可直接零错位
    构建 Godot ``ArrayMesh`` / Three.js ``BufferGeometry``。
    """
    v_adr = int(model.mesh_vertadr[mesh_id])
    v_num = int(model.mesh_vertnum[mesh_id])
    f_adr = int(model.mesh_faceadr[mesh_id])
    f_num = int(model.mesh_facenum[mesh_id])
    n_adr = int(model.mesh_normaladr[mesh_id])
    n_num = int(model.mesh_normalnum[mesh_id])
    t_adr = int(model.mesh_texcoordadr[mesh_id])
    t_num = int(model.mesh_texcoordnum[mesh_id])

    verts_src = np.asarray(model.mesh_vert[v_adr:v_adr + v_num], dtype=np.float32)
    faces_v = np.asarray(model.mesh_face[f_adr:f_adr + f_num], dtype=np.int32)

    has_normals = n_num > 0 and hasattr(model, "mesh_facenormal")
    normals_src = np.asarray(model.mesh_normal[n_adr:n_adr + n_num], dtype=np.float32) if has_normals else None
    faces_n = np.asarray(model.mesh_facenormal[f_adr:f_adr + f_num], dtype=np.int32) if has_normals else None

    has_uv = t_num > 0 and hasattr(model, "mesh_facetexcoord")
    uvs_src = np.asarray(model.mesh_texcoord[t_adr:t_adr + t_num], dtype=np.float32) if has_uv else None
    faces_t = np.asarray(model.mesh_facetexcoord[f_adr:f_adr + f_num], dtype=np.int32) if has_uv else None
    if has_uv and faces_t is not None and int(np.max(faces_t)) < 0:
        has_uv = False

    # 快速路径：顶点/法线/UV 索引完全一致时零展开直接输出
    same_n = (not has_normals) or (faces_n is not None and n_num == v_num and np.array_equal(faces_v, faces_n))
    same_t = (not has_uv) or (faces_t is not None and t_num == v_num and np.array_equal(faces_v, faces_t))

    if same_n and same_t:
        out_verts = np.ascontiguousarray(verts_src, dtype="<f4")
        out_normals = np.ascontiguousarray(normals_src, dtype="<f4") if (has_normals and normals_src is not None) else None
        out_uvs = np.ascontiguousarray(uvs_src, dtype="<f4") if (has_uv and uvs_src is not None) else None
        out_indices = np.ascontiguousarray(faces_v.reshape(-1), dtype="<i4")
    else:
        # 通用路径：去重展开 (vi, ni, ti) 组合保证顶点属性一一对齐
        key_to_idx: dict[tuple[int, int, int], int] = {}
        v_list: list[np.ndarray] = []
        n_list: list[np.ndarray] = []
        t_list: list[np.ndarray] = []
        idx_list: list[int] = []
        for fi in range(f_num):
            for corner in range(3):
                vi = int(faces_v[fi, corner])
                ni = int(faces_n[fi, corner]) if (has_normals and faces_n is not None) else -1
                ti = int(faces_t[fi, corner]) if (has_uv and faces_t is not None) else -1
                key = (vi, ni, ti)
                mapped = key_to_idx.get(key)
                if mapped is None:
                    mapped = len(v_list)
                    key_to_idx[key] = mapped
                    v_list.append(verts_src[vi])
                    if has_normals and normals_src is not None:
                        n_list.append(normals_src[ni] if 0 <= ni < n_num else np.array([0.0, 0.0, 1.0], dtype=np.float32))
                    if has_uv and uvs_src is not None:
                        t_list.append(uvs_src[ti] if 0 <= ti < t_num else np.array([0.0, 0.0], dtype=np.float32))
                idx_list.append(mapped)
        out_verts = np.ascontiguousarray(np.vstack(v_list) if v_list else np.zeros((0, 3)), dtype="<f4")
        out_normals = (
            np.ascontiguousarray(np.vstack(n_list) if n_list else np.zeros((0, 3)), dtype="<f4")
            if has_normals
            else None
        )
        out_uvs = (
            np.ascontiguousarray(np.vstack(t_list) if t_list else np.zeros((0, 2)), dtype="<f4")
            if has_uv
            else None
        )
        out_indices = np.ascontiguousarray(np.asarray(idx_list, dtype="<i4"))

    flags = 0
    if out_normals is not None:
        flags |= MESH_FLAG_NORMALS
    if out_uvs is not None:
        flags |= MESH_FLAG_UV

    v_count = int(out_verts.shape[0])
    i_count = int(out_indices.shape[0])
    header = MESH_MAGIC + struct.pack("<IIIII", MESH_BINARY_VERSION, flags, v_count, i_count, 0)
    parts = [header, out_verts.tobytes()]
    if out_normals is not None:
        parts.append(out_normals.tobytes())
    if out_uvs is not None:
        parts.append(out_uvs.tobytes())
    parts.append(out_indices.tobytes())
    blob = b"".join(parts)

    mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or f"mesh_{mesh_id}"
    meta = {
        "name": mname,
        "vertex_count": v_count,
        "face_count": i_count // 3,
        "has_normals": out_normals is not None,
        "has_uv": out_uvs is not None,
        "byte_length": len(blob),
    }
    return blob, meta


def pack_texture_png(model: mujoco.MjModel, tex_id: int) -> tuple[bytes, dict[str, Any]]:
    """将 MuJoCo MjModel 中第 tex_id 张纹理编码为 PNG 字节。"""
    w = int(model.tex_width[tex_id])
    h = int(model.tex_height[tex_id])
    ch = int(model.tex_nchannel[tex_id])
    adr = int(model.tex_adr[tex_id])
    nbytes = w * h * ch
    raw = np.asarray(model.tex_data[adr:adr + nbytes], dtype=np.uint8).reshape(h, w, ch)
    png_bytes = _encode_png_pure(raw)
    tname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_id) or f"tex_{tex_id}"
    meta = {
        "name": tname,
        "width": w,
        "height": h,
        "nchannel": ch,
        "byte_length": len(png_bytes),
    }
    return png_bytes, meta


def _material_rgb_texid(model: mujoco.MjModel, matid: int) -> int:
    if matid < 0 or model.ntex <= 0:
        return -1
    tex_row = model.mat_texid[matid]
    if np.ndim(tex_row) == 0:
        return int(tex_row)
    rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    if rgb_role < len(tex_row) and int(tex_row[rgb_role]) >= 0:
        return int(tex_row[rgb_role])
    for tid in tex_row:
        if int(tid) >= 0:
            return int(tid)
    return -1


def export_display_model(
    model: mujoco.MjModel,
    binding: RobotBinding,
    *,
    data: mujoco.MjData | None = None,
    scene_revision: int = 0,
    registry: AssetRegistry | None = None,
) -> dict[str, Any]:
    """导出完整 DisplayModel v2（向后兼容 v1 ``bodies`` 字段）。"""
    meshes_manifest: dict[str, dict[str, Any]] = {}
    mesh_id_to_hash: dict[int, str] = {}
    for mid in range(model.nmesh):
        blob, meta = pack_mesh_binary(model, mid)
        mhash = hashlib.sha256(blob).hexdigest()[:12]
        mesh_id_to_hash[mid] = mhash
        if registry is not None:
            registry.put_mesh(mhash, blob)
        meshes_manifest[mhash] = {
            **meta,
            "url": f"/api/assets/mesh/{mhash}",
        }

    textures_manifest: dict[str, dict[str, Any]] = {}
    tex_id_to_hash: dict[int, str] = {}
    for tid in range(model.ntex):
        # 仅导出 2D 纹理（跳过 skybox / cube 贴图，除非被材质引用）
        png_bytes, meta = pack_texture_png(model, tid)
        thash = hashlib.sha256(png_bytes).hexdigest()[:12]
        tex_id_to_hash[tid] = thash
        if registry is not None:
            registry.put_texture(thash, png_bytes)
        textures_manifest[thash] = {
            **meta,
            "url": f"/api/assets/texture/{thash}",
        }

    # 按 body 预分组 geom，以精确区分「视觉/碰撞分离模型」与「合并几何模型」
    body_geoms: dict[int, list[int]] = {}
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        body_geoms.setdefault(bid, []).append(gid)

    bodies: list[dict[str, Any]] = []
    for bid in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body{bid}"
        parent = int(model.body_parentid[bid])
        role = binding.body_roles.get(bid, "decor")
        is_static = binding.body_is_static.get(bid, False)

        gids = body_geoms.get(bid, [])
        # 检查本刚体是否显式区分纯视觉几何（contype==0 且 conaffinity==0）与碰撞几何
        has_pure_visual = any(
            int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0
            for g in gids
        )
        has_collidable = any(
            int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0
            for g in gids
        )
        split_vis_col = has_pure_visual and has_collidable

        geoms_out: list[dict[str, Any]] = []
        for gid in gids:
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
            grole = binding.geom_roles.get(gid, role)
            if grole in ("floor", "decor") and gname.startswith(("floor", "leggeo_")):
                continue

            gtype_id = int(model.geom_type[gid])
            gtype = _GEOM_TYPE_MAP.get(gtype_id, "box")
            group = int(model.geom_group[gid])
            contype = int(model.geom_contype[gid])
            conaffinity = int(model.geom_conaffinity[gid])
            is_collision = (contype != 0) or (conaffinity != 0)

            if split_vis_col:
                # Menagerie/外部模型惯例：纯视觉几何用于显示，碰撞几何用于调试线框
                is_visual = (not is_collision) and (group != 3)
            elif group == 3 and is_collision:
                is_visual = False
            else:
                is_visual = True

            matid = int(model.geom_matid[gid])
            rgba = (
                model.mat_rgba[matid]
                if matid >= 0
                else model.geom_rgba[gid]
            )
            matname = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, matid) or ""
                if matid >= 0
                else ""
            )

            pbr: dict[str, Any]
            if matid >= 0:
                tid = _material_rgb_texid(model, matid)
                metallic_raw = float(model.mat_metallic[matid])
                roughness_raw = float(model.mat_roughness[matid])
                pbr = {
                    "metallic": max(0.0, min(1.0, metallic_raw)) if metallic_raw >= 0.0 else 0.05,
                    "roughness": max(0.04, min(1.0, roughness_raw)) if roughness_raw >= 0.0 else 0.55,
                    "specular": float(model.mat_specular[matid]),
                    "emission": float(model.mat_emission[matid]),
                    "tex_hash": tex_id_to_hash.get(tid) if tid >= 0 else None,
                }
            else:
                pbr = {
                    "metallic": 0.05,
                    "roughness": 0.55,
                    "specular": 0.25,
                    "emission": 0.0,
                    "tex_hash": None,
                }

            mesh_hash: str | None = None
            if gtype_id == int(mujoco.mjtGeom.mjGEOM_MESH):
                dataid = int(model.geom_dataid[gid])
                if dataid >= 0:
                    mesh_hash = mesh_id_to_hash.get(dataid)

            geoms_out.append({
                "id": int(gid),
                "name": gname,
                "type": gtype,
                "size": [float(v) for v in model.geom_size[gid]],
                "pos": [float(v) for v in model.geom_pos[gid]],
                "quat": [float(v) for v in model.geom_quat[gid]],
                "group": group,
                "is_visual": bool(is_visual),
                "is_collision": bool(is_collision),
                "contype": contype,
                "conaffinity": conaffinity,
                "rgba": [float(v) for v in rgba],
                "material": matname,
                "pbr": pbr,
                "mesh_hash": mesh_hash,
            })

        b_pos = data.xpos[bid] if data is not None else model.body_pos[bid]
        b_quat = data.xquat[bid] if data is not None else model.body_quat[bid]
        bodies.append({
            "id": int(bid),
            "name": bname,
            "parent": parent,
            "role": role,
            "static": bool(is_static),
            "pos": [float(v) for v in b_pos],
            "quat": [float(v) for v in b_quat],
            "geoms": geoms_out,
        })

    # 导出全部 MuJoCo 相机（消除客户端硬编码 wrist_cam 位姿与 FOV）
    cameras_out: list[dict[str, Any]] = []
    for cid in range(model.ncam):
        cname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam{cid}"
        cbid = int(model.cam_bodyid[cid])
        cbname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, cbid) or "world"
        intr320 = compute_camera_intrinsics(model, cid, 320, 240)
        cameras_out.append({
            "name": cname,
            "body": cbname,
            "pos": [float(v) for v in model.cam_pos[cid]],
            "quat": [float(v) for v in model.cam_quat[cid]],
            "fovy": float(model.cam_fovy[cid]),
            "projection": intr320["projection"],
            "intrinsics_320x240": {
                "fx": round(float(intr320["fx"]), 3),
                "fy": round(float(intr320["fy"]), 3),
                "cx": round(float(intr320["cx"]), 3),
                "cy": round(float(intr320["cy"]), 3),
            },
        })

    # 导出灯光
    lights_out: list[dict[str, Any]] = []
    for lid in range(model.nlight):
        lname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_LIGHT, lid) or f"light{lid}"
        lbid = int(model.light_bodyid[lid])
        lbname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, lbid) or "world"
        ltype = int(model.light_type[lid])
        lights_out.append({
            "name": lname,
            "body": lbname,
            "directional": ltype == int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL),
            "pos": [float(v) for v in model.light_pos[lid]],
            "dir": [float(v) for v in model.light_dir[lid]],
            "diffuse": [float(v) for v in model.light_diffuse[lid]],
            "ambient": [float(v) for v in model.light_ambient[lid]],
            "specular": [float(v) for v in model.light_specular[lid]],
            "cast_shadow": bool(model.light_castshadow[lid]),
        })

    return {
        "schema_version": 2,
        "scene_revision": int(scene_revision),
        "robot_profile": binding.profile.profile_id,
        "bodies": bodies,
        "meshes": meshes_manifest,
        "textures": textures_manifest,
        "cameras": cameras_out,
        "lights": lights_out,
    }
