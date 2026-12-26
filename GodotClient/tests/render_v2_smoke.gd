extends Node
## Phase 5/6 渲染子系统无头验证：
##   godot --headless --path GodotClient res://tests/render_v2_smoke.tscn
## 可选联动测试：设置 EAI_PORT=<port> 与 EAI_RENDER_INTEGRATION=1，验证后端 WS scene_model、
## eai_a7_mesh 二进制 EAIM 网格与 PNG 纹理下载、相机动态挂载与 dynamic_bodies_only。

const Coord = preload("res://render/coordinate_bridge.gd")
const AssetCacheScript = preload("res://render/asset_cache.gd")
const InterpolatorScript = preload("res://render/state_interpolator.gd")
const PipelineScript = preload("res://render/render_pipeline_manager.gd")
const LabViewScript = preload("res://lab_view.gd")

var failures: int = 0


func check(cond: bool, msg: String) -> void:
	if not cond:
		failures += 1
		push_error("RENDER_V2_SMOKE FAIL: " + msg)


func _ready() -> void:
	var integration := OS.get_environment("EAI_RENDER_INTEGRATION") == "1"
	if not integration:
		Api.set_process(false)
		Api._ws = null
	_test_coordinate_bridge()
	_test_eaim_mesh_parser()
	_test_state_interpolator()
	_test_pipeline_presets()
	_test_scene_graph_all_geoms()
	_test_phase6_camera_debug_picking()
	if integration:
		await _test_live_mesh_robot_integration()
	await get_tree().create_timer(0.15).timeout
	print("RENDER_V2_SMOKE integration=", integration, " failures=", failures)
	get_tree().quit(1 if failures > 0 else 0)


func _test_coordinate_bridge() -> void:
	# 1. 位置往返一致性
	var p_mj := Vector3(0.42, -0.18, 0.31)
	var p_g := Coord.mj_pos_to_godot(p_mj)
	check(p_g.is_equal_approx(Vector3(0.42, 0.31, 0.18)), "mj_pos_to_godot 映射错误")
	var back := Coord.godot_pos_to_mj(p_g)
	check(back.is_equal_approx(p_mj), "godot_pos_to_mj 往返不一致")

	# 2. 四元数快速共轭与 MJ_BASIS * Basis(q) * MJ_BASIS_INV 等价性
	var q_arr := [0.85, 0.25, -0.35, 0.30]
	var q_raw := Coord.mj_raw_quat(q_arr)
	var b_ref: Basis = Coord.MJ_BASIS * Basis(q_raw) * Coord.MJ_BASIS_INV
	var b_fast := Coord.mj_quat_to_godot_basis(q_arr)
	for v in [Vector3.RIGHT, Vector3.UP, Vector3.BACK]:
		check((b_ref * v).distance_to(b_fast * v) < 1e-4, "四元数快速共轭与矩阵基不一致")

	# 3. plane 几何：MuJoCo 水平面（+Z 法向）在 Godot 中必须保持 +Y 法向水平
	var xf_plane := Coord.mj_geom_local_transform("plane", [0, 0, 0], [1, 0, 0, 0])
	var plane_normal := (xf_plane.basis * Vector3.UP).normalized()
	check(plane_normal.distance_to(Vector3.UP) < 1e-4, "plane 法向未对齐 Godot +Y")

	# 4. ellipsoid 几何：MuJoCo (rx=0.1, ry=0.2, rz=0.3) -> Godot 半轴 (0.1, 0.3, 0.2)
	var xf_ell := Coord.mj_geom_local_transform("ellipsoid", [0, 0, 0], [1, 0, 0, 0], [0.1, 0.2, 0.3])
	var sx := (xf_ell.basis * Vector3.RIGHT).length()
	var sy := (xf_ell.basis * Vector3.UP).length()
	var sz := (xf_ell.basis * Vector3.BACK).length()
	check(absf(sx - 0.1) < 1e-4 and absf(sy - 0.2) < 1e-4 and absf(sz - 0.3) < 1e-4,
		"ellipsoid 局部半轴长度异常")
	# 检验世界投影方向：沿 MuJoCo +Z (局部 (0,0,1)) 经基变换后指向 Godot +Y 且长度为 0.3
	var tip_z := xf_ell.basis * Vector3(0, 0, 1)
	check(tip_z.distance_to(Vector3(0, 0.3, 0)) < 1e-4, "ellipsoid +Z 半轴未映射到 Godot +Y")

	# 5. 相机局部变换：top_cam(quat=[1,0,0,0]) 应朝 Godot -Y 俯视；wrist_cam(quat=[0,1,0,0]) 应朝 link +Y(MuJoCo +Z)
	var xf_top := Coord.mj_camera_local_transform([0.34, 0.0, 1.05], [1, 0, 0, 0])
	var top_fwd := (xf_top.basis * Vector3.FORWARD).normalized()
	check(top_fwd.distance_to(Vector3(0, -1, 0)) < 1e-4, "top_cam 朝向不是向下 (-Y): %s" % str(top_fwd))
	var xf_wrist := Coord.mj_camera_local_transform([0.0, -0.062, 0.03], [0, 1, 0, 0])
	var wrist_fwd := (xf_wrist.basis * Vector3.FORWARD).normalized()
	check(wrist_fwd.distance_to(Vector3(0, 1, 0)) < 1e-4, "wrist_cam 朝向不是沿连杆 +Z(Godot +Y): %s" % str(wrist_fwd))


func _test_eaim_mesh_parser() -> void:
	# 构造一个含 3 顶点、1 个 MuJoCo CCW 水平面三角形（+Z 朝上）的 EAIM v1 二进制
	var sp := StreamPeerBuffer.new()
	sp.big_endian = false
	sp.put_data("EAIM".to_utf8_buffer())
	sp.put_u32(1)  # version
	sp.put_u32(3)  # flags: normals + uv
	sp.put_u32(3)  # v_count
	sp.put_u32(3)  # i_count
	sp.put_u32(0)  # reserved
	# vertices (MuJoCo): (0,0,0), (1,0,0), (0,1,0) -> CCW 朝 +Z
	for v in [Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 1, 0)]:
		sp.put_float(v.x); sp.put_float(v.y); sp.put_float(v.z)
	# normals (MuJoCo +Z)
	for _i in 3:
		sp.put_float(0.0); sp.put_float(0.0); sp.put_float(1.0)
	# uvs
	for uv in [Vector2(0, 0), Vector2(1, 0), Vector2(0, 1)]:
		sp.put_float(uv.x); sp.put_float(uv.y)
	# indices: 0, 1, 2
	sp.put_32(0); sp.put_32(1); sp.put_32(2)

	var mesh := AssetCacheScript.parse_eaim_mesh(sp.data_array)
	check(mesh != null and mesh.get_surface_count() == 1, "EAIM v1 网格解析失败")
	if mesh == null:
		return
	var arrays := mesh.surface_get_arrays(0)
	var verts: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var norms: PackedVector3Array = arrays[Mesh.ARRAY_NORMAL]
	var idxs: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
	check(verts.size() == 3 and idxs.size() == 3, "EAIM 顶点/索引数不匹配")
	check(verts[2].distance_to(Vector3(0, 0, -1)) < 1e-3, "EAIM 顶点未转到 Godot Y-up: %s" % str(verts[2]))
	check(norms[0].distance_to(Vector3(0, 1, 0)) < 1e-3, "EAIM 法线未转到 Godot +Y: %s" % str(norms[0]))
	# 检验索引翻转为 Godot CW (0, 2, 1)
	check(idxs[0] == 0 and idxs[1] == 2 and idxs[2] == 1, "EAIM 三角形索引未翻转为 CW")
	# 检验 CW 正面法线方向 = (v[c]-v[a]) x (v[b]-v[a]) 朝 +Y
	var cw_n := (verts[idxs[2]] - verts[idxs[0]]).cross(verts[idxs[1]] - verts[idxs[0]]).normalized()
	check(cw_n.distance_to(Vector3.UP) < 1e-4, "EAIM CW 绕序法向错误: %s" % str(cw_n))


func _test_state_interpolator() -> void:
	var interp = InterpolatorScript.new()
	# 模拟 15 Hz 推送：t=0.0 -> x=0.0, t=0.066 -> x=1.0
	interp.push_state({
		"sim_time": 0.0, "scene_revision": 1, "paused": false,
		"bodies": [{"name": "link1", "pos": [0.0, 0.0, 0.0], "quat": [1, 0, 0, 0]}],
		"tcp": {"pos": [0.0, 0.0, 0.0]},
	}, 10.0)
	interp.push_state({
		"sim_time": 0.066, "scene_revision": 1, "paused": false,
		"bodies": [{"name": "link1", "pos": [1.0, 0.0, 0.0], "quat": [1, 0, 0, 0]}],
		"tcp": {"pos": [1.0, 0.0, 0.0]},
	}, 10.066)
	var mid: Dictionary = interp.sample(10.095)
	check(not mid.is_empty(), "插值采样返回空")
	if not mid.is_empty():
		var pos_x := float((mid["bodies"]["link1"]["pos"] as Vector3).x)
		check(pos_x > 0.05 and pos_x < 0.99, "15Hz 插值未产生中间平滑帧 pos_x=%.3f" % pos_x)

	# 跳变保护：sim_time 回退（sim.reset）必须立刻 Snap 无拖影
	interp.push_state({
		"sim_time": 0.0, "scene_revision": 1, "paused": false,
		"bodies": [{"name": "link1", "pos": [0.0, 0.0, 0.0], "quat": [1, 0, 0, 0]}],
		"tcp": {"pos": [0.0, 0.0, 0.0]},
	}, 10.12)
	check(interp.frame_count() == 1, "sim_time 回退未清空旧插值缓冲")
	var snapped: Dictionary = interp.sample(10.13)
	check(not snapped.is_empty() and absf((snapped["bodies"]["link1"]["pos"] as Vector3).x) < 1e-4,
		"reset 后未瞬间 Snap 到 0")


func _test_pipeline_presets() -> void:
	var vp := SubViewport.new()
	add_child(vp)
	var env := Environment.new()
	var light := DirectionalLight3D.new()
	add_child(light)
	var contact_shadow_state := [false]
	var pipe = PipelineScript.new()
	pipe.setup(vp, env, light, func(on: bool): contact_shadow_state[0] = on)

	# 逐档测试 0/1/2/3：MSAA 与 FXAA 绝不同时开启
	pipe.set_preset(0)
	check(vp.msaa_3d == Viewport.MSAA_DISABLED and vp.screen_space_aa == Viewport.SCREEN_SPACE_AA_FXAA,
		"极速档抗锯齿配置错误")
	check(contact_shadow_state[0] == true, "极速档应启用接触阴影")

	pipe.set_preset(1)
	check(vp.msaa_3d == Viewport.MSAA_2X and vp.screen_space_aa == Viewport.SCREEN_SPACE_AA_DISABLED,
		"均衡档抗锯齿配置错误（不应同时开 FXAA）")
	check(not env.sdfgi_enabled and env.ssao_enabled, "均衡档 GI/SSAO 配置错误")

	pipe.set_preset(2)
	check(vp.msaa_3d == Viewport.MSAA_4X and env.sdfgi_enabled and env.ssr_enabled and not env.ssil_enabled,
		"真实档配置错误")

	pipe.set_preset(3)
	check(env.sdfgi_enabled and env.ssil_enabled and env.sdfgi_cascades == 4, "影视档配置错误")

	# low_end_mode 联动
	pipe.sync_low_end_mode(true)
	check(pipe.preset() == 0, "low_end_mode=true 未联动到极速档")
	pipe.sync_low_end_mode(false)
	check(pipe.preset() == 1, "low_end_mode=false 未联动到均衡档")

	light.queue_free()
	vp.queue_free()


func _test_scene_graph_all_geoms() -> void:
	var lv = LabViewScript.new()
	add_child(lv)
	# 预注入一个内存网格测试 mesh 分支
	var sp := StreamPeerBuffer.new()
	sp.big_endian = false
	sp.put_data("EAIM".to_utf8_buffer())
	sp.put_u32(1); sp.put_u32(0); sp.put_u32(3); sp.put_u32(3); sp.put_u32(0)
	for v in [Vector3(0, 0, 0), Vector3(0.1, 0, 0), Vector3(0, 0.1, 0)]:
		sp.put_float(v.x); sp.put_float(v.y); sp.put_float(v.z)
	sp.put_32(0); sp.put_32(1); sp.put_32(2)
	lv.scene_graph.asset_cache.put_mesh("deadbeef0001", AssetCacheScript.parse_eaim_mesh(sp.data_array))

	var disp := {
		"schema_version": 2,
		"scene_revision": 7,
		"robot_profile": "test_all",
		"bodies": [
			{
				"name": "all_body", "role": "robot_arm", "static": false,
				"pos": [0.2, 0.1, 0.3], "quat": [1, 0, 0, 0],
				"geoms": [
					{"name": "g_box", "type": "box", "size": [0.04, 0.04, 0.04], "is_visual": true, "is_collision": true},
					{"name": "g_sph", "type": "sphere", "size": [0.03], "is_visual": true, "is_collision": false},
					{"name": "g_cyl", "type": "cylinder", "size": [0.02, 0.05], "is_visual": true, "is_collision": true},
					{"name": "g_cap", "type": "capsule", "size": [0.02, 0.05], "is_visual": true, "is_collision": true},
					{"name": "g_ell", "type": "ellipsoid", "size": [0.06, 0.04, 0.03], "is_visual": true, "is_collision": false},
					{"name": "g_pln", "type": "plane", "size": [1.0, 1.0, 0.1], "is_visual": true, "is_collision": false},
					{"name": "g_msh", "type": "mesh", "mesh_hash": "deadbeef0001", "is_visual": true, "is_collision": false},
					{"name": "g_col_only", "type": "box", "size": [0.05, 0.05, 0.05], "is_visual": false, "is_collision": true},
				],
			},
			{
				"name": "zone_0", "role": "decor", "static": true,
				"pos": [0.40, -0.14, 0.0015], "quat": [1, 0, 0, 0],
				"geoms": [
					{"name": "zone_0_geo", "type": "cylinder", "size": [0.06, 0.0015, 0.0], "is_visual": true, "is_collision": false},
				],
			},
		],
		"cameras": [
			{"name": "wrist_cam", "body": "all_body", "pos": [0, -0.05, 0.03], "quat": [0, 1, 0, 0], "fovy": 55.0},
			{"name": "top_cam", "body": "world", "pos": [0.34, 0.0, 1.05], "quat": [1, 0, 0, 0], "fovy": 45.0},
		],
	}
	lv.build(disp, {"objects": [], "zones": [{"name": "target_zone", "pos": [0.40, -0.14, 0.0], "radius": 0.06, "color": "green", "label": "目标区"}]})
	check(lv.body_nodes.has("all_body"), "all_body 未构建")
	check(not lv.body_nodes.has("zone_0"), "scene.zones 已存在时不应重复实例化 display.bodies 中的 zone_0")
	check(lv.scene_graph._zone_root.get_child_count() == 1, "scene.zones 目标区圆盘数量异常")
	check(lv.scene_graph.visual_geom_count() == 7, "7 种视觉几何数量异常: %d" % lv.scene_graph.visual_geom_count())
	check(lv.scene_graph.collision_geom_count() == 4, "碰撞几何分层数量异常: %d" % lv.scene_graph.collision_geom_count())
	check(lv.wrist_cam != null and absf(lv.wrist_cam.fov - 55.0) < 0.01, "wrist_cam 未从 display.cameras 动态挂载")

	# 检验初始位姿已在 build() 中落位（支持 dynamic_bodies_only）
	var bnode: Node3D = lv.body_nodes["all_body"]
	check(bnode.position.distance_to(Vector3(0.2, 0.3, -0.1)) < 1e-4, "静态/初始刚体位姿未从 display.bodies 落位")

	# 检验碰撞线框切换
	lv.set_collision_wireframe(true)
	check(lv.scene_graph.show_collision_wireframe, "碰撞线框开关未生效")
	lv.queue_free()


func _test_phase6_camera_debug_picking() -> void:
	var lv = LabViewScript.new()
	add_child(lv)
	var disp := {
		"schema_version": 2,
		"scene_revision": 10,
		"robot_profile": "eai_a6",
		"bodies": [
			{
				"name": "obj_red_cube_1", "role": "object", "static": false,
				"pos": [0.35, 0.0, 0.03], "quat": [1, 0, 0, 0],
				"geoms": [
					{"name": "obj_red_cube_1_geo", "type": "box", "size": [0.025, 0.025, 0.025],
						"is_visual": true, "is_collision": true},
				],
			}
		],
		"cameras": [
			{"name": "top_cam", "body": "world", "pos": [0.34, 0.0, 1.05], "quat": [1, 0, 0, 0], "fovy": 45.0},
			{"name": "side_cam", "body": "world", "pos": [0.34, -0.85, 0.55], "quat": [0.877, 0.479, 0, 0], "fovy": 45.0},
		],
	}
	lv.build(disp, {"objects": [], "zones": []})

	# 1. CameraRig 动态挂载与聚焦/复位
	var mcams: Array = lv.mujoco_camera_names()
	check(mcams.has("top_cam") and mcams.has("side_cam"), "CameraRig 未动态挂载 MuJoCo 相机")
	lv.focus_selected_or_workspace()
	lv.camera_rig.tick(0.5)
	lv.reset_camera_view()
	lv.camera_rig.tick(1.0)
	check(lv.cam_mode == "orbit", "复位视角后未回到 orbit 模式")

	# 2. PhysicsDebugOverlay：接触力、三轴 Gizmo、碰撞高亮、规划轨迹、RL 目标
	lv.set_debug_option("contacts", true)
	lv.set_debug_option("gizmos", true)
	lv.set_debug_option("trajectory", true)
	lv.set_debug_markers({
		"trajectory": [[0.2, 0.0, 0.3], [0.3, 0.1, 0.25], [0.4, 0.0, 0.15]],
		"rl_target": [0.42, 0.05, 0.12],
	})
	lv.apply_state({
		"sim_time": 0.1, "scene_revision": 10, "paused": false,
		"tcp": {"pos": [0.3, 0.0, 0.2], "quat": [1, 0, 0, 0]},
		"bodies": [{"name": "obj_red_cube_1", "pos": [0.35, 0.0, 0.03], "quat": [1, 0, 0, 0]}],
		"collision": {"count": 1, "pairs": [{"a": "obj_red_cube_1_geo", "b": "table_top", "force": 5.0}]},
		"debug": {"contacts": [{"pos": [0.35, 0.0, 0.0], "normal": [0, 0, 1], "force_vec": [0, 0, 8.0], "force": 8.0}]},
	}, true)
	check(lv.debug_overlay._contacts_mesh.get_surface_count() == 1, "接触力箭头未绘制")
	check(lv.debug_overlay._gizmo_mesh.get_surface_count() == 1, "三轴 Gizmo 未绘制")
	check(lv.debug_overlay._traj_mesh.get_surface_count() == 1, "规划轨迹 3D 预览未绘制")
	check(lv.debug_overlay._rl_sphere.visible, "RL 目标球未显示")
	check(lv.debug_overlay._highlighted_meshes.size() == 1, "碰撞高亮未叠加到视觉网格")

	# 3. ViewportInteraction 选中同步与无物理引擎射线拾取
	lv.select_object("red_cube_1")
	check(lv.interaction.selected_object_id() == "red_cube_1", "选中态未同步到 ViewportInteraction")
	check(lv.interaction._sel_ring.visible, "选中环未显示")
	lv.set_environment_style("white_cyc")
	check(lv.env_builder.current_style() == "white_cyc", "白棚环境风格未生效")
	lv.queue_free()


func _test_live_mesh_robot_integration() -> void:
	# 等待 WS hello 到达
	var deadline := Time.get_ticks_msec() + 5000
	while (not Api.connected or AppState.model.is_empty()) and Time.get_ticks_msec() < deadline:
		await get_tree().process_frame
	check(Api.connected and Api.protocol_v2, "未连上后端或未协商 v2 协议")
	if failures > 0:
		return

	var lv = LabViewScript.new()
	add_child(lv)
	var pushed_revs: Array[int] = []
	Api.scene_model_received.connect(func(m: Dictionary, rev: int):
		pushed_revs.append(rev)
		lv.build(m.get("display", {}), m.get("scene", {})))

	# 触发后端加载 eai_a7_mesh（5 个 OBJ 网格 + 1 张纹理 + ellipsoid + 视觉/碰撞分离）
	var r := await Api.post_json("/api/robot/load", {"profile_id": "eai_a7_mesh"})
	check(bool(r.get("ok", false)), "POST /api/robot/load(eai_a7_mesh) 失败")

	# 等待 WS 主动推送 scene_model 并下载全部 5 个 Mesh + 1 张纹理
	deadline = Time.get_ticks_msec() + 6000
	while (pushed_revs.is_empty()
			or lv.scene_graph.asset_cache.cached_mesh_count() < 5
			or lv.scene_graph.asset_cache.cached_texture_count() < 1) \
			and Time.get_ticks_msec() < deadline:
		await get_tree().process_frame

	check(not pushed_revs.is_empty(), "切换机器人后未收到 WS scene_model 主动推送")
	check(lv.scene_graph.asset_cache.cached_mesh_count() >= 5,
		"eai_a7_mesh 5 个 EAIM 二进制网格未全部下载解码: %d" % lv.scene_graph.asset_cache.cached_mesh_count())
	check(lv.scene_graph.asset_cache.cached_texture_count() >= 1,
		"eai_a7_mesh PNG 纹理未下载解码: %d" % lv.scene_graph.asset_cache.cached_texture_count())
	check(lv.body_nodes.has("a7_link7") and lv.wrist_cam != null, "eai_a7_mesh 节点或 wrist_cam 未挂载")

	# 切回内置 eai_a6 保持环境整洁
	await Api.post_json("/api/robot/load", {"profile_id": "eai_a6"})
	lv.queue_free()
